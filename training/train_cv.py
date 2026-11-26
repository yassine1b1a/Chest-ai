"""
Cross-validated fine-tuning + stability gate + final held-out test.  RUN ON COLAB (Runtime > T4 GPU).
Paste into a cell, run, then:

    run_cv("/content/out/folds_ct.csv", "ct", epochs=15, seeds=3, bs=32)
    run_cv("/content/out/folds_hist_regrouped.csv", "hist", epochs=6, seeds=1, bs=64,
           prune_feats="/content/out/feats_hist.npy")

Design choices (to keep the numbers honest):
  * FIXED epoch count, we report the LAST epoch, never the best epoch (no selection on the validation fold).
  * class-weighted loss + label smoothing; selection/reporting by MACRO-F1 and PER-CLASS precision/recall.
  * train-vs-val macro-F1 gap per fold (overfitting) ; low absolute scores flag underfitting.
  * the held-out test set is touched ONCE, at the end, after the config is frozen.
  * images are cached once at 256px in RAM; augmentation runs on the GPU (flip/rot90/crop/brightness/contrast).
"""
import os, json, math, random, time, pickle
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1) * 255
GATE = dict(f1_mean=0.90, f1_std=0.03, per_class_pr=0.85, gap=0.05, ece=0.05)


# ------------------------------------------------------------------ data
def load_cache(df, name, size=256, cache_dir="/content/cache"):
    os.makedirs(cache_dir, exist_ok=True)
    fp = os.path.join(cache_dir, f"{name}_{size}.npy")
    if os.path.exists(fp):
        a = np.load(fp)
        if len(a) == len(df): return a
    a = np.zeros((len(df), size, size, 3), np.uint8)
    for i, p in enumerate(df.path):
        with Image.open(p) as im:
            a[i] = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR))
        if i % 2000 == 0: print(f"  caching {i}/{len(df)}", flush=True)
    np.save(fp, a); return a


def prep(xb, train, crop=224):
    x = torch.from_numpy(xb).to(DEV).permute(0, 3, 1, 2).float()
    n = x.shape[0]
    if train:
        i, j = random.randint(0, 256 - crop), random.randint(0, 256 - crop)
        x = x[:, :, i:i + crop, j:j + crop]
        x = torch.where((torch.rand(n, device=DEV) < .5).view(-1, 1, 1, 1), x.flip(3), x)
        x = torch.where((torch.rand(n, device=DEV) < .5).view(-1, 1, 1, 1), x.flip(2), x)
        x = torch.rot90(x, random.randint(0, 3), (2, 3))
        b = torch.rand(n, 1, 1, 1, device=DEV) * .4 + .8
        c = torch.rand(n, 1, 1, 1, device=DEV) * .4 + .8
        m = x.mean((1, 2, 3), keepdim=True)
        x = (((x - m) * c + m) * b).clamp(0, 255)
    else:
        o = (256 - crop) // 2
        x = x[:, :, o:o + crop, o:o + crop]
    return (x - MEAN) / STD


# ------------------------------------------------------------------ model
def make_model(n_classes, arch):
    if arch == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights="DEFAULT")
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    elif arch == "convnext_tiny":
        m = torchvision.models.convnext_tiny(weights="DEFAULT")
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_classes)
    else:
        raise ValueError(arch)
    return m.to(DEV)


def fit(X, y, n_classes, arch, epochs, bs, lr, seed):
    seed = int(seed); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = make_model(n_classes, arch)
    cnt = np.bincount(y, minlength=n_classes).clip(min=1)
    w = torch.tensor(len(y) / (n_classes * cnt), dtype=torch.float32, device=DEV)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * math.ceil(len(y) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=(DEV == "cuda"))
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(len(y)); tot = 0.0
        for k in range(0, len(y), bs):
            idx = np.sort(perm[k:k + bs])
            xb, yb = prep(X[idx], True), torch.from_numpy(y[idx]).to(DEV)
            with torch.autocast(device_type=DEV, dtype=torch.float16, enabled=(DEV == "cuda")):
                loss = crit(model(xb), yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss.detach()) * len(idx)
        print(f"    epoch {ep + 1}/{epochs} loss {tot / len(y):.4f}", flush=True)
    return model


@torch.inference_mode()
def predict(model, X, bs=128):
    model.eval(); out = []
    for k in range(0, len(X), bs):
        with torch.autocast(device_type=DEV, dtype=torch.float16, enabled=(DEV == "cuda")):
            out.append(model(prep(X[k:k + bs], False)).float().cpu())
    return torch.cat(out).numpy()


# ------------------------------------------------------------------ metrics
def softmax(l):
    e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1); acc = (pred == y).astype(float); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def metrics(logits, y, n):
    pred = logits.argmax(1)
    P, R, F, _ = precision_recall_fscore_support(y, pred, labels=list(range(n)), zero_division=0)
    return dict(P=P, R=R, F=F, macro_f1=float(F.mean()), acc=float((pred == y).mean()), ece=ece(softmax(logits), y))


def fit_temperature(logits, y):
    """Single-parameter calibration: find T minimising NLL of softmax(logits / T)."""
    l = torch.tensor(logits, dtype=torch.float32); t = torch.tensor(y, dtype=torch.long)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad(); loss = nn.functional.cross_entropy(l / logT.exp(), t); loss.backward(); return loss
    opt.step(closure)
    return float(logT.exp())


# ------------------------------------------------------------------ CV + final
def run_cv(csv, name, arch="efficientnet_b0", epochs=8, seeds=1, bs=64, lr=3e-4,
           out="/content/out", prune_feats=None, prune_thr=0.947, final=True):
    if out.startswith("/content/drive") and not os.path.ismount("/content/drive"):
        raise RuntimeError("Google Drive is not mounted: run drive.mount('/content/drive') first (otherwise results are lost on reset).")
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(csv); classes = sorted(df.label.unique()); n = len(classes)
    y = df.label.map({c: i for i, c in enumerate(classes)}).values
    print(f"device={DEV} arch={arch} classes={classes} images={len(df)}")
    X = load_cache(df, name)
    dev = np.where(df.role.values == "dev")[0]
    rows, oof_l, oof_y = [], [], []
    for s in range(seeds):
        fcol = df[f"fold_seed{s}"].values
        for k in sorted(int(v) for v in set(fcol[dev])):
            tr, va = dev[fcol[dev] != k], dev[fcol[dev] == k]
            # per-fold checkpoint on `out` (Drive): a disconnect / GPU-quota cut-off only loses the fold in progress
            ck = os.path.join(out, f"ckpt_{name}_{arch}_e{epochs}_bs{bs}_lr{lr:g}_s{s}_f{k}.pkl")
            if os.path.exists(ck):
                try:
                    r, lv, yv, sizes = pickle.load(open(ck, "rb"))
                    if sizes == (len(tr), len(va)):
                        rows.append(r); oof_l.append(lv); oof_y.append(yv)
                        print(f"== seed {s} fold {k}: resumed from checkpoint (val macro-F1 {r['val_macro_f1']:.3f})", flush=True); continue
                except Exception:
                    pass  # unreadable / stale checkpoint: recompute
            print(f"== seed {s} fold {k}: train {len(tr)} / val {len(va)}", flush=True)
            model = fit(X[tr], y[tr], n, arch, epochs, bs, lr, seed=s * 100 + k)
            lv = predict(model, X[va]); mv = metrics(lv, y[va], n); oof_l.append(lv); oof_y.append(y[va])
            sub = np.sort(np.random.RandomState(0).choice(tr, min(3000, len(tr)), replace=False))
            mt = metrics(predict(model, X[sub]), y[sub], n)
            r = dict(seed=s, fold=k, val_macro_f1=mv["macro_f1"], train_macro_f1=mt["macro_f1"],
                     gap=mt["macro_f1"] - mv["macro_f1"], val_acc=mv["acc"], ece=mv["ece"])
            for i, c in enumerate(classes):
                r[f"P_{c}"], r[f"R_{c}"], r[f"F1_{c}"] = mv["P"][i], mv["R"][i], mv["F"][i]
            rows.append(r); print(f"   val macro-F1 {r['val_macro_f1']:.3f} | train {r['train_macro_f1']:.3f} | ECE {r['ece']:.3f}")
            pickle.dump((r, lv, y[va], (len(tr), len(va))), open(ck + ".tmp", "wb")); os.replace(ck + ".tmp", ck)
            del model; torch.cuda.empty_cache()
    res = pd.DataFrame(rows); res.to_csv(os.path.join(out, f"cv_results_{name}.csv"), index=False)

    # ---- aggregate + stability gate
    pc = {c: dict(P=res[f"P_{c}"].mean(), R=res[f"R_{c}"].mean(), F1=res[f"F1_{c}"].mean(), F1_std=res[f"F1_{c}"].std()) for c in classes}
    summ = dict(macro_f1_mean=res.val_macro_f1.mean(), macro_f1_std=res.val_macro_f1.std(), gap_mean=res.gap.mean(),
                ece_mean=res.ece.mean(), per_class=pc, n_runs=len(res))
    checks = {
        f"macro-F1 mean >= {GATE['f1_mean']}": summ["macro_f1_mean"] >= GATE["f1_mean"],
        f"macro-F1 std <= {GATE['f1_std']}": summ["macro_f1_std"] <= GATE["f1_std"],
        f"every class precision & recall >= {GATE['per_class_pr']}": min(min(v["P"], v["R"]) for v in pc.values()) >= GATE["per_class_pr"],
        f"train-val gap <= {GATE['gap']}": summ["gap_mean"] <= GATE["gap"],
        f"ECE <= {GATE['ece']}": summ["ece_mean"] <= GATE["ece"],
    }
    print("\n=== CROSS-VALIDATION SUMMARY", name, "===")
    print(f"macro-F1 {summ['macro_f1_mean']:.3f} +- {summ['macro_f1_std']:.3f} over {len(res)} runs | gap {summ['gap_mean']:.3f} | ECE {summ['ece_mean']:.3f}")
    for c, v in pc.items(): print(f"  {c:28s} P {v['P']:.3f}  R {v['R']:.3f}  F1 {v['F1']:.3f} (+-{v['F1_std']:.3f})")
    for k_, ok in checks.items(): print(("  PASS  " if ok else "  FAIL  ") + k_)
    OL, OY = np.concatenate(oof_l), np.concatenate(oof_y)
    T = fit_temperature(OL, OY)
    print(f"temperature T={T:.2f}: pooled out-of-fold ECE {ece(softmax(OL), OY):.3f} -> {ece(softmax(OL / T), OY):.3f} (T fitted on the same data: mildly optimistic; the test ECE below is the honest number)")
    np.savez(os.path.join(out, f"oof_{name}.npz"), logits=OL, y=OY, T=T)
    summ["temperature"] = float(T)
    summ["gate"] = {k_: bool(v) for k_, v in checks.items()}
    json.dump(summ, open(os.path.join(out, f"cv_summary_{name}.json"), "w"), indent=2, default=float)
    if not final: return res

    # ---- final: train on ALL dev with the frozen config, evaluate on the held-out test ONCE
    te = np.where(df.role.values == "test")[0]
    if prune_feats:
        Fz = np.load(prune_feats); sim = (Fz[te] @ Fz[dev].T).max(1)
        print(f"pruning {(sim >= prune_thr).sum()} / {len(te)} test images that have a near-copy in dev (sim >= {prune_thr})")
        te = te[sim < prune_thr]
    print(f"\n== FINAL fit on {len(dev)} dev images, test on {len(te)}")
    model = fit(X[dev], y[dev], n, arch, epochs, bs, lr, seed=999)
    lg = predict(model, X[te]); mt = metrics(lg, y[te], n)
    print(f"TEST ECE raw {mt['ece']:.3f} -> after temperature scaling (T={T:.2f}, fitted on CV only) {ece(softmax(lg / T), y[te]):.3f}")
    print(f"TEST macro-F1 {mt['macro_f1']:.3f} | acc {mt['acc']:.3f} | ECE {mt['ece']:.3f}")
    for i, c in enumerate(classes): print(f"  {c:28s} P {mt['P'][i]:.3f}  R {mt['R'][i]:.3f}  F1 {mt['F'][i]:.3f}")
    print("confusion matrix (rows=true, cols=pred):\n", pd.DataFrame(confusion_matrix(y[te], lg.argmax(1), labels=list(range(n))), index=classes, columns=classes))
    print(f"CV macro-F1 {summ['macro_f1_mean']:.3f} +- {summ['macro_f1_std']:.3f}  ->  test within 1 std: "
          f"{abs(mt['macro_f1'] - summ['macro_f1_mean']) <= summ['macro_f1_std']}")
    torch.save(model.state_dict(), os.path.join(out, f"model_{name}.pt"))
    json.dump(dict(classes=classes, temperature=float(T), calibrated=True, arch=arch, input_size=224, resize=256, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
              open(os.path.join(out, f"labels_{name}.json"), "w"), indent=2)
    print("saved model + labels to", out)
    return res
