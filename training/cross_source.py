"""
Leave-one-source-out study on FROZEN embeddings (RUN ON COLAB; only cached embeddings are used, GPU stays light).

Two sources:  A = Kaggle CT (normal vs the 3 cancers merged, ALL rows: the source is the unit, the old dev/test role is ignored)
              B = IQ-OTH/NCCD (normal vs malignant; benign slices are excluded from scoring), taken from <DRIVE>/canary (files iqoth_*).
For every encoder: train A -> test B, train B -> test A, plus in-source 5-fold CV and pooled A+B 5-fold CV as references.
Methods (the head is always a class-balanced logistic regression on L2-normalised embeddings):
  baseline   : StandardScaler fitted on the TRAIN source only.
  perdomain  : each source z-scored with ITS OWN mean/std (needs no target labels).
  coral      : perdomain + align target covariance to the source covariance (shrunk; optional).
  kshot      : threshold re-chosen on k labelled target cases (k = 0, 10, 20, 50), 20 resamples, balanced accuracy on the remaining target images.
Metrics: AUC, sensitivity at 90% specificity, balanced accuracy at the default threshold (score 0 = probability 0.5).

CAVEATS (printed with the results): slices of one case are near-copies and IQ-OTH/NCCD has no case ids in the files, so every interval and every
in-source CV number is OPTIMISTIC (effective sample size is about the ~110 cases, not the slices). Benign slices are excluded. Results come from two
sources only: they show whether a threshold/statistics shift is fixable, not clinical performance.
"""
import hashlib, json, os, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize

import embed_compare as ec

ENCODERS = ("dinov2", "biomedclip", "medsiglip")
KSHOTS = (0, 10, 20, 50)
N_RESAMPLES = 20
CORAL_SHRINK = 0.3      # cov = (1-a)*cov + a*I; with ~300 samples in 768+ dims the covariance is singular without it
CV_SEED = 0
CAVEAT = ("CAVEAT: slices of one case are near-copies (IQ-OTH/NCCD has no case ids in the files), so intervals and in-source CV numbers are OPTIMISTIC;\n"
          "         the effective sample size is ~110 cases, not the slices. Benign slices are excluded. Only two sources: this is evidence about\n"
          "         threshold/statistics shift, not clinical performance.")


# ------------------------------------------------------------------ metrics
def metrics(y, s, thr=0.0):
    """y in {0,1}, s = decision scores (higher = more malignant)."""
    y = np.asarray(y); s = np.asarray(s, float)
    out = dict(auc=np.nan, sens90=np.nan)
    if len(set(y.tolist())) == 2:
        out["auc"] = float(roc_auc_score(y, s))
        fpr, tpr, _ = roc_curve(y, s); out["sens90"] = float(tpr[fpr <= 0.10].max())
    p = s > thr
    sens = float(p[y == 1].mean()) if (y == 1).any() else np.nan
    spec = float((~p[y == 0]).mean()) if (y == 0).any() else np.nan
    out.update(sens=sens, spec=spec, bal_acc=float(np.nanmean([sens, spec])))
    return out


def best_threshold(s, y):
    """Threshold maximising balanced accuracy on a small labelled sample (ties: the median of the tied candidates)."""
    u = np.unique(s)
    cand = np.r_[u[0] - 1.0, (u[:-1] + u[1:]) / 2.0, u[-1] + 1.0]
    p = s[:, None] > cand[None, :]
    sens = p[y == 1].mean(0); spec = (~p[y == 0]).mean(0); ba = (sens + spec) / 2
    return float(np.median(cand[ba >= ba.max() - 1e-12]))


def kshot_eval(y, s, k, seeds, default_thr=0.0):
    """k labelled target cases (k//2 per class), threshold chosen on them, balanced accuracy on the REMAINING target images."""
    if k == 0:
        v = metrics(y, s, default_thr)["bal_acc"]; return dict(mean=v, lo=v, hi=v, n_eval=len(y))
    vals = []
    for sd in seeds:
        rs = np.random.RandomState(1000 + sd); idx = []
        for c in (0, 1):
            pool = np.where(y == c)[0]; idx.extend(rs.choice(pool, min(max(1, k // 2), len(pool) - 1), replace=False))
        idx = np.array(idx); rest = np.setdiff1d(np.arange(len(y)), idx)
        vals.append(metrics(y[rest], s[rest], best_threshold(s[idx], y[idx]))["bal_acc"])
    return dict(mean=float(np.mean(vals)), lo=float(np.percentile(vals, 5)), hi=float(np.percentile(vals, 95)), n_eval=len(y) - k)


# ------------------------------------------------------------------ features
def _zscore(X, mu=None, sd=None):
    mu = X.mean(0) if mu is None else mu; sd = X.std(0) if sd is None else sd
    sd = np.where(sd < 1e-8, 1.0, sd); return (X - mu) / sd, mu, sd


def _mpow(C, p):
    w, V = np.linalg.eigh(C); w = np.clip(w, 1e-8, None); return (V * w ** p) @ V.T


def coral_align(Xt, Xs, shrink=CORAL_SHRINK):
    """Re-colour the (already z-scored) target so its covariance matches the source: Xt Ct^-1/2 Cs^1/2 (shrunk covariances)."""
    d = Xs.shape[1]; I = np.eye(d)
    Cs = (1 - shrink) * np.cov(Xs, rowvar=False) + shrink * I; Ct = (1 - shrink) * np.cov(Xt, rowvar=False) + shrink * I
    return Xt @ _mpow(Ct, -0.5) @ _mpow(Cs, 0.5)


def features(Es, Et, mode):
    """-> (source features, target features) for mode in baseline | perdomain | coral. Only the source LABELS are ever needed."""
    Zs, Zt = normalize(np.asarray(Es, np.float64)), normalize(np.asarray(Et, np.float64))
    if mode == "baseline":
        Xs, mu, sd = _zscore(Zs); return Xs, _zscore(Zt, mu, sd)[0]
    if mode in ("perdomain", "coral"):
        Xs, Xt = _zscore(Zs)[0], _zscore(Zt)[0]
        return (Xs, coral_align(Xt, Xs)) if mode == "coral" else (Xs, Xt)
    raise ValueError(mode)


def head(C=1.0): return LogisticRegression(C=C, max_iter=3000, class_weight="balanced")


def transfer_scores(Es, ys, Et, mode):
    Xs, Xt = features(Es, Et, mode)
    return head().fit(Xs, ys).decision_function(Xt)


# ------------------------------------------------------------------ cross-validation references
def _folds(y, n_splits=5):
    out = np.zeros(len(y), int)
    for k, (_, te) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=CV_SEED).split(np.zeros(len(y)), y)): out[te] = k
    return out


def cv_in_source(E, y, n_splits=5):
    Z = normalize(np.asarray(E, np.float64)); f = _folds(y, n_splits); s = np.zeros(len(y))
    for k in range(n_splits):
        tr, te = f != k, f == k
        sc = StandardScaler().fit(Z[tr]); s[te] = head().fit(sc.transform(Z[tr]), y[tr]).decision_function(sc.transform(Z[te]))
    return s


def cv_pooled(EA, yA, EB, yB, perdomain, n_splits=5):
    """Train on A+B folds, score the held-out folds of each source. perdomain: z-score each source with its own statistics first."""
    ZA, ZB = normalize(np.asarray(EA, np.float64)), normalize(np.asarray(EB, np.float64))
    if perdomain: ZA, ZB = _zscore(ZA)[0], _zscore(ZB)[0]
    fA, fB = _folds(yA, n_splits), _folds(yB, n_splits); sA, sB = np.zeros(len(yA)), np.zeros(len(yB))
    for k in range(n_splits):
        Xtr = np.vstack([ZA[fA != k], ZB[fB != k]]); ytr = np.r_[yA[fA != k], yB[fB != k]]
        sc = None if perdomain else StandardScaler().fit(Xtr); t = (lambda X: X) if perdomain else sc.transform
        clf = head().fit(t(Xtr), ytr); sA[fA == k] = clf.decision_function(t(ZA[fA == k])); sB[fB == k] = clf.decision_function(t(ZB[fB == k]))
    return sA, sB


# ------------------------------------------------------------------ one encoder
def study(EA, yA, EB, yB, kshots=KSHOTS, n_resamples=N_RESAMPLES, coral=True):
    """Returns a list of flat result rows (kind = transfer | in_source | pooled | kshot) for one encoder's embeddings."""
    rows = []; seeds = range(n_resamples)
    src = {"A": (EA, yA, "Kaggle CT"), "B": (EB, yB, "IQ-OTH/NCCD")}
    methods = ["baseline", "perdomain"] + (["coral"] if coral else [])
    for tr, te in (("A", "B"), ("B", "A")):
        Es, ys, ns = src[tr]; Et, yt, nt = src[te]
        for m in methods:
            s = transfer_scores(Es, ys, Et, m)
            rows.append(dict(kind="transfer", setting=f"{tr}->{te}", method=m, n_train=len(ys), n_test=len(yt), **metrics(yt, s)))
            if m == "coral": continue
            for k in kshots:
                r = kshot_eval(yt, s, k, seeds); rows.append(dict(kind="kshot", setting=f"{tr}->{te}", method=m, k=k, bal_acc=r["mean"], lo=r["lo"], hi=r["hi"], n_eval=r["n_eval"]))
    for name, (E, y, _) in src.items():
        rows.append(dict(kind="in_source", setting=f"{name} CV", method="baseline", n_train=int(len(y) * 0.8), n_test=len(y), **metrics(y, cv_in_source(E, y))))
    for pd_ in (False, True):
        sA, sB = cv_pooled(EA, yA, EB, yB, pd_)
        for name, y, s in (("A", yA, sA), ("B", yB, sB)):
            rows.append(dict(kind="pooled", setting=f"A+B CV, scored on {name}", method="perdomain" if pd_ else "baseline", n_train=len(yA) + len(yB), n_test=len(y), **metrics(y, s)))
    return rows


# ------------------------------------------------------------------ data
def load_sources(drive, ct_csv, canary_dir=None):
    """-> dict(A=(paths, y), B=(paths_all, labels_all)). A: every CSV row, y = 1 for any cancer. B: iqoth_* canary files (all, incl. benign; scored later)."""
    a = pd.read_csv(ct_csv); lab = a.label.map(ec.canon)
    A = (a.path.tolist(), (lab != "normal").astype(int).values)
    c = ec.load_canary(canary_dir or os.path.join(drive, "canary"))
    if c is None: raise RuntimeError("canary/labels.csv not found: add the IQ-OTH/NCCD slices first (notebook cell 4b of the embedding notebook)")
    c = c[c.file.astype(str).str.startswith("iqoth_") & (c.modality == "ct")].reset_index(drop=True)
    if not len(c): raise RuntimeError("no iqoth_* rows in canary/labels.csv")
    return dict(A=A, B=(c.path.tolist(), c.canon.values))


def _sig(srcs, kshots, n_resamples, coral):
    h = hashlib.md5("|".join(srcs["A"][0] + srcs["B"][0]).encode()).hexdigest()
    return f"{h}:{kshots}:{n_resamples}:{coral}:{CORAL_SHRINK}:v1"


def run_cross_source(drive, ct_csv, weights_dir=None, encoders=ENCODERS, canary_dir=None, token=None, force=False, kshots=KSHOTS,
                     n_resamples=N_RESAMPLES, coral=True, loader=None):
    """Resumable: one json per encoder under <drive>/emb. `loader(name, dataset, weights_dir, token)` defaults to embed_compare.load_encoder."""
    if drive.startswith("/content/drive") and not os.path.ismount("/content/drive"): raise RuntimeError("Google Drive is not mounted.")
    loader = loader or ec.load_encoder
    S = load_sources(drive, ct_csv, canary_dir); pathsA, yA = S["A"]; pathsB, labB = S["B"]
    keep = np.isin(labB, ["normal", "malignant"]); yB = (labB[keep] == "malignant").astype(int)
    print(f"A Kaggle CT: {len(yA)} images, malignant fraction {yA.mean():.3f}\nB IQ-OTH/NCCD: {int(keep.sum())} scored slices "
          f"({int((labB == 'benign').sum())} benign excluded), malignant fraction {yB.mean():.3f}")
    print(f"prior shift (B - A malignant fraction): {yB.mean() - yA.mean():+.3f}\n" + CAVEAT)
    sig = _sig(S, kshots, n_resamples, coral); os.makedirs(os.path.join(drive, "emb"), exist_ok=True); rows = []
    for name in encoders:
        rp = os.path.join(drive, "emb", f"result__cross__{name}.json")
        if os.path.exists(rp) and not force:
            try:
                cached = json.load(open(rp))
                if cached.get("sig") == sig: rows += cached["rows"]; print(f"[{name}] cached result"); continue
            except Exception: pass
        t0 = time.time()
        try:
            enc = loader(name, "ct", weights_dir or drive, token)
            EA = ec.cached_embed(drive, enc, "ct", "clean", pathsA)
            EBall = ec.cached_embed(drive, enc, "iqoth", "clean", pathsB); EB = EBall[keep]
            r = study(EA, yA, EB, yB, kshots, n_resamples, coral)
            for x in r: x["encoder"] = name; x["dim"] = int(EA.shape[1])
            json.dump(dict(sig=sig, rows=r), open(rp, "w"), default=float); rows += r
            print(f"[{name}] done in {round(time.time() - t0)}s")
        except Exception as e:   # gated / missing / incompatible encoder must not kill the run
            print(f"[{name}] SKIPPED: {type(e).__name__}: {str(e)[:200]}")
        finally:
            enc = None
            try:
                import torch; torch.cuda.empty_cache()
            except Exception: pass
    return rows


# ------------------------------------------------------------------ report
def summarize(rows, drive=None):
    if not rows: print("no results"); return None
    df = pd.DataFrame(rows); pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    m = df[df.kind != "kshot"]
    cols = ["auc", "sens90", "bal_acc", "sens", "spec"]
    for enc, g in m.groupby("encoder", sort=False):
        print(f"\n===== {enc} =====  (AUC | sensitivity at 90% specificity | balanced accuracy / sens / spec at the default threshold)")
        print(g.set_index(["kind", "setting", "method"])[cols + ["n_train", "n_test"]].round(3).to_string())
    k = df[df.kind == "kshot"]
    if len(k):
        print("\n===== few-shot threshold recalibration: balanced accuracy on the remaining target images (mean [5%, 95%] over resamples) =====")
        k = k.assign(txt=[f"{r.bal_acc:.3f} [{r.lo:.3f},{r.hi:.3f}]" for r in k.itertuples()])
        print(k.pivot_table(index=["encoder", "setting", "method"], columns="k", values="txt", aggfunc="first").to_string())
        print("(k=0 is the default threshold; intervals are over random choices of the k labelled slices only, NOT over cases)")
    print("\n" + CAVEAT)
    if drive: df.to_csv(os.path.join(drive, "cross_source_results.csv"), index=False)
    return df
