"""
Build the out-of-distribution (OOD) guard statistics used by the backend (backend/app/ood.py).
RUN ON COLAB (T4 GPU) AFTER train_cv.py, in the SAME notebook session:
  1. paste train_cv.py and run it  (defines make_model, prep, load_cache, DEV)
  2. paste this file and run it
  3. call (D = your Drive output folder that holds model_<name>.pt):

    D = "/content/drive/MyDrive/chest_ai"
    build_ood("ct",   "/content/out/folds_ct.csv",           D, out=D, other="hist", other_csv="/content/out/folds_hist_regrouped.csv")
    build_ood("hist", "/content/out/folds_hist_regrouped.csv", D, out=D, other="ct",   other_csv="/content/out/folds_ct.csv")

Method: take each model's 1280-d pooled feature vector (the input of the classification layer), fit class means and one
shared Ledoit-Wolf-shrunk covariance on the training ("dev") images, and score an image by its Mahalanobis distance to the
NEAREST class mean. The rejection threshold is a high percentile of OUT-OF-FOLD in-distribution scores (cross-fitting, so
the small CT set still gives a stable cut-off). The result is validated on data the guard has never seen:
  - the held-out test set (should be mostly accepted),
  - the OTHER modality's images (CT given to the histology model and vice versa),
  - synthetic images (noise, blobs, gradients, stripes, solid colours) and, if downloadable, natural photos (CIFAR-10).
Outputs: ood_<name>.npz (copy into Chest_ai/models/) and ood_eval_<name>.json.
"""
import json, os
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

try:  # as a module (notebook writes both files to /content/training); when pasted next to train_cv.py these are already globals
    from train_cv import make_model, prep, load_cache, DEV
except ImportError:
    pass


# ---------------------------------------------------------------- features
@torch.inference_mode()
def extract_features(model, X, bs=128):
    """Same preprocessing as serving (256 resize -> 224 centre crop -> normalise), fp32 like the CPU backend."""
    model.eval(); out = []
    for k in range(0, len(X), bs):
        f = model.avgpool(model.features(prep(X[k:k + bs], False))).flatten(1)
        out.append(f.float().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def fit_stats(F, y, n_classes, rank=None):
    """Class means + shared shrunk covariance. rank=r keeps only the r strongest directions of the covariance
    (strongest directions exact + residual at average variance, same 1280x1280 array in the .npz, so the backend is unchanged). Useful when the set is small
    (CT: ~870 images in 1280 dimensions) and the noisy weak directions make every score look equally normal."""
    means = np.stack([F[y == k].mean(0) for k in range(n_classes)])
    centred = F - means[y]
    lw = LedoitWolf(assume_centered=True).fit(centred)
    if rank is None: return means, lw.precision_, float(lw.shrinkage_)
    w_all, V_all = np.linalg.eigh(lw.covariance_); w, V = w_all[-rank:], V_all[:, -rank:]
    sigma2 = max(float(w_all[:-rank].mean()), 1e-12)                 # the dropped directions still count, at their average variance
    return means, (V / w) @ V.T + (np.eye(len(w_all)) - V @ V.T) / sigma2, float(lw.shrinkage_)


def mahalanobis(F, means, precision, chunk=1000):
    out = np.empty(len(F))
    for i in range(0, len(F), chunk):
        d = F[i:i + chunk, None, :] - means[None, :, :]                  # (n, K, D)
        out[i:i + chunk] = np.einsum("nkd,de,nke->nk", d, precision, d).min(1)
    return out


# ---------------------------------------------------------------- OOD probes
def synthetic_images(n=100, size=256, seed=0):
    rs = np.random.RandomState(seed); sets = {}
    sets["gaussian noise"] = rs.randint(0, 256, (n, size, size, 3), dtype=np.uint8)
    solid = np.zeros((n, size, size, 3), np.uint8); solid[:] = rs.randint(0, 256, (n, 1, 1, 3)); sets["solid colour"] = solid
    ramp = np.linspace(0, 255, size)[None, None, :] * rs.uniform(0.3, 1, (n, 1, 1)) + rs.uniform(0, 80, (n, 1, 1))  # (n, 1, size)
    sets["gradient"] = np.clip(np.broadcast_to(ramp, (n, size, size)), 0, 255)[..., None].repeat(3, 3).astype(np.uint8)
    stripes = np.zeros((n, size, size, 3), np.uint8)
    for i in range(n):
        w = rs.randint(4, 40); stripes[i, :, ((np.arange(size) // w) % 2 == 0), :] = rs.randint(60, 255, 3)
    sets["stripes"] = stripes
    blobs = np.zeros((n, size, size, 3), np.uint8); yy, xx = np.mgrid[:size, :size]
    for i in range(n):  # coloured circles, e.g. purple like stained tissue but with no cellular structure
        img = np.full((size, size, 3), 235, np.float32); hue = rs.uniform(0.5, 0.9, 3)
        for _ in range(60):
            cy, cx, r = rs.randint(0, size, 2).tolist() + [rs.randint(4, 20)]
            img[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = (hue * rs.uniform(120, 255)).astype(np.float32)
        blobs[i] = img.astype(np.uint8)
    sets["coloured blobs"] = blobs
    low = rs.rand(n, 8, 8, 3); sets["blurry noise"] = np.stack([np.asarray(Image.fromarray((l * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)) for l in low])
    return sets


def natural_images(n=500, size=256):
    try:
        import torchvision
        ds = torchvision.datasets.CIFAR10(root="/content/cifar", train=False, download=True)
        idx = np.random.RandomState(0).choice(len(ds.data), n, replace=False)
        return {"natural photos (CIFAR-10)": np.stack([np.asarray(Image.fromarray(ds.data[i]).resize((size, size), Image.BILINEAR)) for i in idx])}
    except Exception as e:  # offline or blocked: carry on without it
        print("  (CIFAR-10 unavailable, skipping natural photos:", repr(e)[:80], ")"); return {}


# ---------------------------------------------------------------- main
def _collect(name, csv, weights_dir, other, other_csv, arch):
    """Features of dev / test / every probe set, extracted ONCE (the slow part)."""
    df = pd.read_csv(csv); classes = sorted(df.label.unique()); n = len(classes)
    y = df.label.map({c: i for i, c in enumerate(classes)}).values
    model = make_model(n, arch)
    model.load_state_dict(torch.load(os.path.join(weights_dir, f"model_{name}.pt"), map_location=DEV, weights_only=True), strict=True)
    print(f"[{name}] extracting features for {len(df)} images ...")
    X = load_cache(df, name)
    dev, test = np.where(df.role.values == "dev")[0], np.where(df.role.values == "test")[0]
    probes = {}
    probes.update(synthetic_images()); probes.update(natural_images())
    if other and other_csv:
        d2 = pd.read_csv(other_csv); X2 = load_cache(d2, other)
        probes[f"other modality ({other})"] = X2[np.sort(np.random.RandomState(0).choice(len(d2), min(500, len(d2)), replace=False))]
    return dict(n=n, y_dev=y[dev], folds=df["fold_seed0"].values[dev], F_dev=extract_features(model, X[dev]),
                F_test=extract_features(model, X[test]), probes={k: extract_features(model, v) for k, v in probes.items()})


def _evaluate(C, percentile, rank):
    """Cross-fitted threshold + validation. Returns (means, precision, shrinkage, threshold, oof, rows)."""
    F_dev, y_dev, folds, n = C["F_dev"], C["y_dev"], C["folds"], C["n"]
    oof = np.empty(len(F_dev))
    for k in sorted(set(folds)):
        tr, va = folds != k, folds == k
        m, P, _ = fit_stats(F_dev[tr], y_dev[tr], n, rank); oof[va] = mahalanobis(F_dev[va], m, P)
    threshold = float(np.percentile(oof, percentile))
    means, precision, shrink = fit_stats(F_dev, y_dev, n, rank)      # final statistics on ALL dev images
    s_test = mahalanobis(C["F_test"], means, precision)
    rows = [("held-out test set (in-distribution)", float((s_test > threshold).mean()), None)]
    for label, F in C["probes"].items():
        s = mahalanobis(F, means, precision)
        rows.append((label, float((s > threshold).mean()), float(roc_auc_score(np.r_[np.zeros(len(s_test)), np.ones(len(s))], np.r_[s_test, s]))))
    return means, precision, shrink, threshold, oof, rows


def tune_ood(name, csv, weights_dir, other=None, other_csv=None, ranks=(None, 32, 64, 128), percentiles=(95, 97.5, 99), arch="efficientnet_b0"):
    """Sweep covariance rank x percentile on ONE feature extraction and print a compact table (nothing is saved).
    Pick the row with the fewest real images rejected that still flags the probes, then pass rank=/percentile= to build_ood."""
    C = _collect(name, csv, weights_dir, other, other_csv, arch)
    names = list(C["probes"])
    print(f"\n{'rank':>6s} {'pct':>5s} {'test%':>6s} " + " ".join(f"{k[:9]:>9s}" for k in names) + "   worst")
    for r in ranks:
        for p in percentiles:
            *_, rows = _evaluate(C, p, r)
            fl = [x[1] for x in rows[1:]]
            print(f"{str(r):>6s} {p:5g} {rows[0][1]:6.1%} " + " ".join(f"{v:9.0%}" for v in fl) + f"   {min(fl):.0%}")
    print("\ntest% = real held-out images rejected (want <= 3%); probe columns = share flagged (want >= 95%).")


def build_ood(name, csv, weights_dir, out="/content/out", other=None, other_csv=None, percentile=99.0, arch="efficientnet_b0", rank=None):
    if (out.startswith("/content/drive") or weights_dir.startswith("/content/drive")) and not os.path.ismount("/content/drive"):
        raise RuntimeError("Google Drive is not mounted: run drive.mount('/content/drive') first (otherwise results are lost on reset).")
    os.makedirs(out, exist_ok=True)
    C = _collect(name, csv, weights_dir, other, other_csv, arch)
    means, precision, shrink, threshold, oof, rows = _evaluate(C, percentile, rank)
    print(f"[{name}] shrinkage {shrink:.3f} | rank {rank} | OOF score percentiles 50/90/99/max = "
          f"{[round(float(np.percentile(oof, p)), 1) for p in (50, 90, 99, 100)]} | threshold (p{percentile:g}) = {threshold:.1f}")
    print(f"\n=== OOD guard validation: {name} (threshold = p{percentile:g} of out-of-fold scores, rank {rank}) ===")
    print(f"{'input set':42s} {'flagged OOD':>12s} {'AUROC vs test':>14s}")
    for label, flagged, auc in rows:
        print(f"{label:42s} {flagged:12.1%} {'' if auc is None else f'{auc:14.3f}'}")
    fpr = rows[0][1]; tprs = [r[1] for r in rows[1:]]
    print(f"\n  {'PASS' if fpr <= 0.03 else 'FAIL'}  real held-out images wrongly rejected <= 3%   (got {fpr:.1%})")
    print(f"  {'PASS' if min(tprs) >= 0.95 else 'FAIL'}  every OOD probe flagged >= 95%               (worst {min(tprs):.1%})")

    np.savez(os.path.join(out, f"ood_{name}.npz"), means=means.astype(np.float32), precision=precision.astype(np.float32),
             threshold=np.float64(threshold), percentile=np.float64(percentile), shrinkage=np.float64(shrink))
    json.dump({"threshold": threshold, "percentile": percentile, "rank": rank, "shrinkage": shrink,
               "rows": [{"set": a, "flagged": b, "auroc": c} for a, b, c in rows]},
              open(os.path.join(out, f"ood_eval_{name}.json"), "w"), indent=2)
    print(f"\nsaved ood_{name}.npz ({os.path.getsize(os.path.join(out, f'ood_{name}.npz')) / 1e6:.1f} MB) to {out}")

# ---------------------------------------------------------------- texture check (blank / smooth images)
def texture_score_array(rgb256):
    """Mean absolute Laplacian of the grey 256x256 image. MUST stay identical to backend/app/preprocess.py:texture_array_score."""
    a = np.asarray(rgb256, dtype=np.float32).mean(2)
    lap = np.abs(4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:])
    return float(lap.mean())


def texture_limits(csvs, out, safety=0.5):
    """csvs = {"ct": folds_ct.csv, "histology": folds_hist_regrouped.csv}. Limit = safety x the LOWEST texture score among all real
    images of that modality, so no known real image is rejected. Prints how far the synthetic blank/smooth probes fall below it.
    Writes input_limits.json (copy into Chest_ai/models/)."""
    if out.startswith("/content/drive") and not os.path.ismount("/content/drive"):
        raise RuntimeError("Google Drive is not mounted.")
    stems = {"ct": "ct", "histology": "hist"}
    probes = {k: v for k, v in synthetic_images().items() if k in ("solid colour", "gradient", "stripes", "blurry noise")}
    ps = {k: np.array([texture_score_array(a) for a in v]) for k, v in probes.items()}
    limits = {}
    for mod, csv in csvs.items():
        df = pd.read_csv(csv); X = load_cache(df, stems[mod])
        s = np.array([texture_score_array(a) for a in X]); lim = float(safety * s.min()); limits[mod] = lim
        print(f"\n[{mod}] real images: min {s.min():.3f} | 2nd lowest {np.sort(s)[1]:.3f} | p1 {np.percentile(s, 1):.3f} | median {np.median(s):.3f}  -> limit {lim:.3f}")
        for k, v in ps.items():
            print(f"    {k:14s} score max {v.max():8.3f} | rejected (below limit) {float((v < lim).mean()):6.1%}")
    limits["metric"] = "mean_abs_laplacian_grey_256"; limits["safety"] = safety
    os.makedirs(out, exist_ok=True)
    json.dump(limits, open(os.path.join(out, "input_limits.json"), "w"), indent=2)
    print("\nsaved input_limits.json to", out)
