"""
Do frozen foundation-model embeddings generalise better than the shipped EfficientNet?   RUN ON COLAB (T4 is enough; only embeddings are computed).

For every encoder and each dataset (CT, histology) it measures, with the SAME leakage-safe folds / held-out test set as the shipped model:
  1. in-dataset quality        : 5-fold CV macro-F1 of a logistic-regression head on L2-normalised embeddings, then the held-out test set.
  2. robustness to image style : the head is trained on clean images and tested on the SAME held-out test images after realistic shifts
                                 (brightness/contrast "windowing", JPEG, blur, zoom, noise, squashed aspect ratio). Labels stay trustworthy, so this
                                 is a controlled proxy for the failure seen on outside images.
  3. outside images ("canary") : accuracy on the images YOU label in <DRIVE>/canary (labels.csv), compared with the shipped model.
  4. guard quality             : AUROC of a kNN-cosine distance for real test images vs the other modality and vs synthetic images.
The shipped EfficientNet is evaluated "as shipped" (its own head). Its in-dataset numbers are NOT comparable: it was trained on all dev images.

Encoders: shipped EfficientNet-B0 (baseline), DINOv2-base, BiomedCLIP, MedSigLIP-448 (gated: accept the terms on Hugging Face, add HF_TOKEN).
A failing/gated encoder is skipped with a message. Everything is cached on Drive, so a reconnect resumes where it stopped.
"""
import hashlib, io, json, os, time
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from train_cv import DEV, make_model, prep
from build_ood import synthetic_images

CANON_ALIASES = {"lung_aca": "adenocarcinoma", "lung_n": "normal", "lung_scc": "squamous_cell_carcinoma", "bengin": "benign", "malignant_cases": "malignant",
                 "normal_cases": "normal", "bengin_cases": "benign"}
ENCODER_NAMES = ["shipped", "dinov2", "biomedclip", "medsiglip"]
C_GRID = (0.1, 1.0, 10.0)
MIN_TEST_F1 = 0.85  # a candidate head must be usable in-dataset before robustness decides


def canon(label):
    s = str(label).strip().lower().replace(".", "_").replace(" ", "_").replace("-", "_")
    return CANON_ALIASES.get(s, s)


# ------------------------------------------------------------------ image-style shifts (label-preserving)
def _arr(im): return np.asarray(im.convert("RGB"), dtype=np.float32)
def _img(a): return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
def gamma(g): return lambda im: _img(255.0 * (_arr(im) / 255.0) ** g)
def brightness(d): return lambda im: _img(_arr(im) + d)
def stretch(im):
    a = _arr(im); lo, hi = np.percentile(a, 5), np.percentile(a, 95)
    return _img((a - lo) / max(hi - lo, 1.0) * 255.0)
def jpeg(q):
    def f(im):
        buf = io.BytesIO(); im.convert("RGB").save(buf, "JPEG", quality=q); buf.seek(0)
        return Image.open(buf).convert("RGB")
    return f
def blur(im):
    w, h = im.size; return im.convert("RGB").resize((max(8, w // 2), max(8, h // 2)), Image.BILINEAR).resize((w, h), Image.BILINEAR)
def zoom(im):
    w, h = im.size; dx, dy = int(w * 0.125), int(h * 0.125); return im.convert("RGB").crop((dx, dy, w - dx, h - dy))
def noise(im):
    a = _arr(im); return _img(a + np.random.RandomState(0).normal(0, 15, a.shape))
def squash(im):  # wide screenshots/crops get squashed to a square by the pipeline: simulate that distortion
    w, h = im.size; return im.convert("RGB").resize((w, max(8, int(h * 0.56))), Image.BILINEAR)

PERTURBATIONS = {"gamma 0.6": gamma(0.6), "gamma 1.6": gamma(1.6), "brighter +40": brightness(40), "contrast stretch": stretch,
                 "jpeg q25": jpeg(25), "blur": blur, "zoom 75%": zoom, "noise": noise, "squashed aspect": squash}


# ------------------------------------------------------------------ encoders
class Encoder:
    def __init__(self, key, embed, head=None, note=""):
        self.key, self.embed, self.head, self.note = key, embed, head, note   # head: embeddings -> logits (only for the shipped model)


def _amp():
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEV == "cuda"))


def load_encoder(name, dataset, weights_dir, token=None):
    if name == "shipped":
        meta = json.load(open(os.path.join(weights_dir, f"labels_{dataset}.json")))
        model = make_model(len(meta["classes"]), "efficientnet_b0")
        model.load_state_dict(torch.load(os.path.join(weights_dir, f"model_{dataset}.pt"), map_location=DEV, weights_only=True), strict=True); model.eval()

        @torch.inference_mode()
        def embed(ims):
            X = np.stack([np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR)) for im in ims])
            return model.avgpool(model.features(prep(X, False))).flatten(1).float().cpu().numpy()

        @torch.inference_mode()
        def head(F): return model.classifier(torch.from_numpy(F).to(DEV)).float().cpu().numpy()
        return Encoder(f"shipped_{dataset}", embed, head, "as shipped (trained on all dev images)")
    if name == "dinov2":
        from transformers import AutoImageProcessor, AutoModel
        proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base"); m = AutoModel.from_pretrained("facebook/dinov2-base").to(DEV).eval()

        @torch.inference_mode()
        def embed(ims):
            x = proc(images=ims, return_tensors="pt")["pixel_values"].to(DEV)
            with _amp(): h = m(pixel_values=x).last_hidden_state
            return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy()
        return Encoder("dinov2", embed, note="facebook/dinov2-base (general images)")
    if name == "biomedclip":
        import open_clip
        m, _, pre = open_clip.create_model_and_transforms("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
        m = m.to(DEV).eval()

        @torch.inference_mode()
        def embed(ims):
            x = torch.stack([pre(im) for im in ims]).to(DEV)
            with _amp(): f = m.encode_image(x)
            return f.float().cpu().numpy()
        return Encoder("biomedclip", embed, note="microsoft/BiomedCLIP (biomedical image-text)")
    if name == "medsiglip":
        from transformers import AutoModel, AutoProcessor
        proc = AutoProcessor.from_pretrained("google/medsiglip-448", token=token); m = AutoModel.from_pretrained("google/medsiglip-448", token=token).to(DEV).eval()

        @torch.inference_mode()
        def embed(ims):
            x = proc.image_processor(images=ims, return_tensors="pt")["pixel_values"].to(DEV)
            with _amp(): f = m.get_image_features(pixel_values=x)
            return f.float().cpu().numpy()
        return Encoder("medsiglip", embed, note="google/medsiglip-448 (medical, incl. CT + histology)")
    raise ValueError(name)


# ------------------------------------------------------------------ data + caching
class _DS(torch.utils.data.Dataset):
    def __init__(self, paths, tf): self.paths, self.tf = paths, tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB"); im.load()
        return self.tf(im) if self.tf else im


def _as_list(batch): return batch


def embed_paths(enc, paths, tf=None, bs=32):
    workers = 0 if os.name == "nt" else 2   # forked workers on Linux/Colab; Windows would need spawn-safe closures
    dl = torch.utils.data.DataLoader(_DS(paths, tf), batch_size=bs, num_workers=workers, collate_fn=_as_list)
    return np.concatenate([enc.embed(b) for b in dl]).astype(np.float32)


def cached_embed(drive, enc, imgset, tag, paths, tf=None):
    d = os.path.join(drive, "emb"); os.makedirs(d, exist_ok=True)
    stem = os.path.join(d, f"{enc.key}__{imgset}__{tag}".replace(" ", "_").replace("%", "pct").replace("+", "p"))
    sig = hashlib.md5("|".join(paths).encode()).hexdigest()
    if os.path.exists(stem + ".npy") and os.path.exists(stem + ".sig") and open(stem + ".sig").read() == sig:
        return np.load(stem + ".npy")
    E = embed_paths(enc, paths, tf); np.save(stem + ".npy", E); open(stem + ".sig", "w").write(sig); return E


def pick_rows(df, max_rows, seed=0):
    """Stratified (label x role) subsample so a big dataset does not burn the GPU quota."""
    if not max_rows or len(df) <= max_rows: return np.arange(len(df))
    rs, keep, frac = np.random.RandomState(seed), [], max_rows / len(df)
    for _, g in df.groupby(["label", "role"]):
        keep.extend(rs.choice(g.index.values, min(len(g), max(5, int(round(len(g) * frac)))), replace=False))
    return np.sort(np.array(keep))


def load_canary(folder):
    p = os.path.join(folder, "labels.csv")
    if not os.path.exists(p): return None
    c = pd.read_csv(p)
    missing = {"file", "label", "modality"} - set(c.columns)
    if missing: raise ValueError(f"canary/labels.csv needs the columns file,label,modality (missing {sorted(missing)})")
    c["path"] = [os.path.join(folder, str(f)) for f in c["file"]]
    ok = c.path.map(os.path.exists);
    if (~ok).any(): print(f"  canary: {int((~ok).sum())} listed files not found, ignored")
    c = c[ok].copy(); c["canon"] = c["label"].map(canon); c["modality"] = c["modality"].str.strip().str.lower()
    return c.reset_index(drop=True)


# ------------------------------------------------------------------ evaluation helpers
def head_factory(C): return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
def Z(E): return normalize(E.astype(np.float64))


def mets(y, p, n):
    return (float(f1_score(y, p, average="macro", labels=list(range(n)), zero_division=0)),
            recall_score(y, p, average=None, labels=list(range(n)), zero_division=0))


def knn_scores(ref, Q, k=5, chunk=2000):
    out = []
    for i in range(0, len(Q), chunk):
        s = np.sort(Q[i:i + chunk] @ ref.T, axis=1)[:, -k:]       # k highest cosine similarities
        out.append(1.0 - s.mean(1))
    return np.concatenate(out)


def auroc(neg, pos): return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def _softmax(l):
    e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def canary_signature(canary):
    """Identifies the current outside-image set, so cached results are recomputed (cheaply: embeddings are cached) when it changes."""
    if canary is None: return ""
    return hashlib.md5("|".join(sorted(f"{p}:{l}:{m}" for p, l, m in zip(canary.path, canary.canon, canary.modality))).encode()).hexdigest()


def evaluate(drive, enc, ds, df, classes, imgset_paths, pert_idx, other_paths, other_name, canary, dev_ref_cap=5000):
    """One encoder on one dataset. df = (sub-sampled) rows of folds csv with columns path,label,role,fold_seed0."""
    n = len(classes); cmap = {c: i for i, c in enumerate(classes)}
    y = df.label.map(cmap).values; dev = np.where(df.role.values == "dev")[0]; test = np.where(df.role.values == "test")[0]
    folds = df["fold_seed0"].values
    t0 = time.time()
    E = cached_embed(drive, enc, ds, "clean", imgset_paths); Zc = Z(E)
    res = dict(encoder=enc.key.split("_")[0], dataset=ds, dim=int(E.shape[1]), n_dev=len(dev), n_test=len(test))

    if enc.head is not None:                                                    # shipped model: its own classifier, no CV (it saw all dev images)
        predict = lambda Fz, Eraw: enc.head(Eraw).argmax(1)
        proba = lambda Fz, Eraw: _softmax(enc.head(Eraw))
        res.update(cv_f1=np.nan, best_C=np.nan)
    else:
        best, res["best_C"] = -1, None
        for C in C_GRID:
            oof = np.empty(len(dev), int)
            for k in sorted(set(folds[dev])):
                tr, va = dev[folds[dev] != k], dev[folds[dev] == k]
                oof[folds[dev] == k] = head_factory(C).fit(Zc[tr], y[tr]).predict(Zc[va])
            f1, _ = mets(y[dev], oof, n)
            if f1 > best: best, res["best_C"], res["cv_f1"] = f1, C, f1
        clf = head_factory(res["best_C"]).fit(Zc[dev], y[dev])
        predict = lambda Fz, Eraw: clf.predict(Fz)
        proba = lambda Fz, Eraw: clf.predict_proba(Fz)

    pred = predict(Zc[test], E[test]); f1, rec = mets(y[test], pred, n)
    res.update(test_f1=f1, min_recall=float(rec.min()))

    # 2) robustness: same held-out test images, shifted
    tp = [imgset_paths[i] for i in test[pert_idx]]; yt = y[test][pert_idx]
    clean_f1, _ = mets(yt, pred[pert_idx], n); res["robust_clean_f1"] = clean_f1
    per = {}
    for pname, fn in PERTURBATIONS.items():
        Ep = cached_embed(drive, enc, ds, "pert " + pname, tp, tf=fn)
        per[pname] = mets(yt, predict(Z(Ep), Ep), n)[0]
    res["robust_mean_f1"], res["robust_worst_f1"], res["perturbations"] = float(np.mean(list(per.values()))), float(min(per.values())), per

    # 4) guard quality (kNN cosine distance to the dev set)
    rs = np.random.RandomState(0); ref = Zc[rs.choice(dev, min(dev_ref_cap, len(dev)), replace=False)]
    s_test = knn_scores(ref, Zc[test])
    Eo = cached_embed(drive, enc, other_name, "other_sample", other_paths); res["ood_auc_other"] = auroc(s_test, knn_scores(ref, Z(Eo)))
    syn = synthetic_images(n=50); simgs = [Image.fromarray(a) for v in syn.values() for a in v]
    Es = np.concatenate([enc.embed(simgs[i:i + 32]) for i in range(0, len(simgs), 32)]); res["ood_auc_synth"] = auroc(s_test, knn_scores(ref, Z(Es)))

    # 3) outside images labelled by the user
    # `canary_n/acc/f1`: images labelled with one of this dataset's subtypes. `canary_bin_*`: normal vs malignant (any cancer subtype or the label
    # "malignant"; "benign" is left out), which is all that external sets such as IQ-OTH/NCCD provide.
    res.update(canary_n=0, canary_acc=np.nan, canary_f1=np.nan, canary_bin_n=0, canary_sens=np.nan, canary_spec=np.nan,
               canary_bal_acc=np.nan, canary_auc=np.nan, canary_sig=canary_signature(canary))
    if canary is not None:
        c = canary[(canary.modality == {"ct": "ct", "hist": "histology"}[ds])]
        if len(c):
            Ec = embed_paths(enc, c.path.tolist()); Zq = Z(Ec); pc = predict(Zq, Ec); pp = proba(Zq, Ec)
            lab = c.canon.values; known = {canon(k): v for k, v in cmap.items()}
            sub = np.array([l in known for l in lab])
            if sub.any():
                yc = np.array([known[l] for l in lab[sub]]); res.update(canary_n=int(sub.sum()), canary_acc=float((pc[sub] == yc).mean()), canary_f1=mets(yc, pc[sub], n)[0])
            ni = known.get("normal")
            cancer = (set(known) - {"normal"}) | {"malignant"}
            bm = np.array([(l == "normal") or (l in cancer) for l in lab])
            if bm.any() and ni is not None:
                yb = np.array([0 if l == "normal" else 1 for l in lab[bm]]); pb = (pc[bm] != ni).astype(int); sc = 1.0 - pp[bm][:, ni]
                sens = float(((pb == 1) & (yb == 1)).sum() / max((yb == 1).sum(), 1)) if (yb == 1).any() else np.nan
                spec = float(((pb == 0) & (yb == 0)).sum() / max((yb == 0).sum(), 1)) if (yb == 0).any() else np.nan
                res.update(canary_bin_n=int(bm.sum()), canary_sens=sens, canary_spec=spec, canary_bal_acc=float(np.nanmean([sens, spec])),
                           canary_auc=float(roc_auc_score(yb, sc)) if len(set(yb)) == 2 else np.nan)
            out = c[["file", "label"]].copy(); out["predicted"] = [classes[i] for i in pc]; out["p_normal"] = pp[:, ni] if ni is not None else np.nan
            out.to_csv(os.path.join(drive, "emb", f"canary_pred__{enc.key}.csv"), index=False)
    res["seconds"] = round(time.time() - t0)
    return res


def run_comparison(drive, ct_csv, hist_csv, weights_dir, encoders=ENCODER_NAMES, hist_max_rows=6000, pert_max=500, canary_dir=None, token=None, force=False):
    if drive.startswith("/content/drive") and not os.path.ismount("/content/drive"):
        raise RuntimeError("Google Drive is not mounted.")
    canary = load_canary(canary_dir or os.path.join(drive, "canary"))
    print("canary images:", "none (see the instructions cell; the outside-image test is skipped)" if canary is None else f"{len(canary)} labelled")
    data = {}
    for ds, csv in (("ct", ct_csv), ("hist", hist_csv)):
        full = pd.read_csv(csv); rows = pick_rows(full, hist_max_rows if ds == "hist" else None)
        df = full.iloc[rows].reset_index(drop=True); classes = sorted(full.label.unique())
        test = np.where(df.role.values == "test")[0]; pidx = np.sort(np.random.RandomState(1).choice(len(test), min(pert_max, len(test)), replace=False))
        data[ds] = dict(df=df, classes=classes, paths=df.path.tolist(), pidx=pidx)
        print(f"{ds}: {len(df)} images used ({len(full)} in csv) | test {len(test)} | perturbation subset {len(pidx)}")
    other = {"ct": "hist", "hist": "ct"}
    results = []
    for name in encoders:
        for ds in ("ct", "hist"):
            rp = os.path.join(drive, "emb", f"result__{name}__{ds}.json"); os.makedirs(os.path.dirname(rp), exist_ok=True)
            if os.path.exists(rp) and not force:
                cached = json.load(open(rp))
                if cached.get("canary_sig", "") == canary_signature(canary):
                    results.append(cached); print(f"[{name}/{ds}] cached result"); continue
                print(f"[{name}/{ds}] outside-image set changed: re-evaluating (embeddings are cached)")
            try:
                enc = load_encoder(name, ds, weights_dir, token)
                od = other[ds]; op = [data[od]["paths"][i] for i in np.sort(np.random.RandomState(2).choice(len(data[od]["paths"]), min(300, len(data[od]["paths"])), replace=False))]
                d = data[ds]; r = evaluate(drive, enc, ds, d["df"], d["classes"], d["paths"], d["pidx"], op, od, canary)
                json.dump(r, open(rp, "w"), default=float); results.append(r)
                print(f"[{name}/{ds}] done in {r['seconds']}s | test F1 {r['test_f1']:.3f} | robust worst {r['robust_worst_f1']:.3f} | canary {r['canary_acc']}")
            except Exception as e:  # a gated / missing / incompatible encoder must not kill the run
                print(f"[{name}/{ds}] SKIPPED: {type(e).__name__}: {str(e)[:200]}")
            finally:
                if "enc" in locals(): del enc
                torch.cuda.empty_cache()
    return results


def summarize(results, drive=None):
    if not results: print("no results"); return None
    df = pd.DataFrame(results)
    cols = ["cv_f1", "test_f1", "min_recall", "robust_clean_f1", "robust_mean_f1", "robust_worst_f1", "canary_n", "canary_acc", "canary_f1",
            "canary_bin_n", "canary_sens", "canary_spec", "canary_bal_acc", "canary_auc", "ood_auc_other", "ood_auc_synth"]
    for c_ in cols:
        if c_ not in df: df[c_] = np.nan
    for ds in ("ct", "hist"):
        d = df[df.dataset == ds]
        if d.empty: continue
        print(f"\n===== {ds.upper()} =====  (shipped: in-dataset numbers are optimistic, it was trained on all dev images; cv_f1 n/a)")
        print(d.set_index("encoder")[cols].round(3).to_string())
        print("\nF1 under each shift (held-out test images, head trained on clean images):")
        print(pd.DataFrame({r["encoder"]: r["perturbations"] for r in d.to_dict("records")}).round(3).to_string())
        if d.canary_bin_n.max() > 0: key, why = ["canary_bal_acc", "canary_auc"], "outside images (normal vs malignant)"
        elif d.canary_n.max() > 0: key, why = ["canary_f1", "canary_acc"], "outside images (subtypes)"
        else: key, why = ["robust_mean_f1", "robust_worst_f1"], "robustness only (no outside images yet; one noisy shift can dominate 'worst', so the MEAN comes first)"
        # usability floor, NOT relative to the shipped score (that one is inflated by dataset shortcuts)
        ok = d[(d.encoder == "shipped") | (d.test_f1 >= MIN_TEST_F1)]
        print(f"\nRanking by {why}: {' then '.join(key)}  (candidates need an in-dataset test F1 >= {MIN_TEST_F1}):")
        for i, (_, r) in enumerate(ok.sort_values(key, ascending=False, na_position="last").iterrows(), 1):
            print(f"  {i}. {r.encoder:12s} " + " | ".join(f"{k} {r[k]:.3f}" for k in key))
        if "robustness only" in why: print("  (no labelled outside images: this is NOT evidence of generalisation. Run the outside-image cells.)")
    if drive: df.drop(columns=["perturbations"]).to_csv(os.path.join(drive, "embedding_comparison.csv"), index=False)
    return df


def canary_table(drive):
    """Per-image predictions of every encoder side by side (open this to see WHICH outside images each one gets right)."""
    d = os.path.join(drive, "emb"); frames = []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.startswith("canary_pred__"):
            t = pd.read_csv(os.path.join(d, f)).rename(columns={"predicted": f[len("canary_pred__"):-4]}).drop(columns=["p_normal"], errors="ignore")
            frames.append(t.set_index(["file", "label"]))
    return pd.concat(frames, axis=1).reset_index() if frames else None
