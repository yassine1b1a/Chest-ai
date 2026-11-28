"""
Final CT candidate: frozen DINOv2 embeddings + a small linear head, malignant (any cancer) vs normal.            RUN ON COLAB (embeddings only; light on the GPU)

Evidence so far (cross_source.ipynb): trained on Kaggle only and tested on another hospital (IQ-OTH/NCCD, 300 slices) this recipe reached AUC 0.93,
balanced accuracy 0.83 at the DEFAULT threshold, against AUC 0.51 for the deployed EfficientNet. This module turns that into something shippable and
keeps the evaluation honest:

  1. leave-one-source-out (LOSO): A->B and B->A with the SAME head recipe, default threshold, plus the operating curve (clearly marked optimistic).
  2. robustness: the head trained on A is scored on B after realistic shifts (noise, JPEG, blur, ...): the shipped model collapsed under noise.
  3. final head trained on A+B with every (source, class) cell weighted equally. Its only valid evaluation is LOSO above; there is no held-out source for it.
  4. an out-of-distribution guard in THIS embedding space (kNN cosine distance), calibrated on cross-hospital distances, checked on other modality + synthetic images.
  5. optional third source (e.g. cancer-only slices from TCIA): sensitivity check at the fixed operating point.
  6. export: dino_head_ct.npz + dino_head_ct.json, a numpy-only head the backend can load. Parity with the sklearn head is checked.

Caveats that must travel with every number: ~110 independent cases in B, slices of a case are near-copies (intervals are optimistic), labels are per case,
benign slices are excluded, two sources only. Binary task only: tumor SUBTYPE is not addressed here.
"""
import hashlib, json, os, time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize

import embed_compare as ec

ENCODER = "dinov2"
HF_ID = "facebook/dinov2-base"
SPECS = (0.95, 0.90, 0.80)
CAVEAT = ("CAVEAT: ~110 independent cases in B (slices of a case are near-copies), per-case labels, benign excluded, two sources only; intervals are OPTIMISTIC.\n"
          "         Binary malignant-vs-normal only. Not a clinical performance estimate.")


def l2(E): return normalize(np.asarray(E, np.float64))


def cell_weights(y, groups=None):
    """Weight 1/(size of the (source, class) cell), rescaled to mean 1: every source and class contributes equally to the fit."""
    y = np.asarray(y); g = np.zeros(len(y), int) if groups is None else np.asarray(groups)
    cells = pd.Series(list(zip(g, y))); w = 1.0 / cells.map(cells.value_counts()).values
    return w * len(w) / w.sum()


class Head:
    """numpy-only linear head: score = ((l2(E) - mean) / scale) @ coef + intercept; malignant when score > threshold."""
    def __init__(self, mean, scale, coef, intercept, threshold=0.0):
        self.mean, self.scale, self.coef, self.intercept, self.threshold = (np.asarray(mean, np.float64), np.asarray(scale, np.float64),
                                                                            np.asarray(coef, np.float64), float(intercept), float(threshold))

    def score(self, E): return ((l2(E) - self.mean) / self.scale) @ self.coef + self.intercept
    def predict(self, E): return (self.score(E) > self.threshold).astype(int)


def fit_head(E, y, groups=None, C=1.0):
    Z = l2(E); mean = Z.mean(0); scale = Z.std(0); scale[scale < 1e-8] = 1.0
    clf = LogisticRegression(C=C, max_iter=5000).fit((Z - mean) / scale, np.asarray(y), sample_weight=cell_weights(y, groups))
    return Head(mean, scale, clf.coef_[0], clf.intercept_[0])


# ------------------------------------------------------------------ metrics
def binary_metrics(y, s, thr=0.0):
    y = np.asarray(y); s = np.asarray(s); pos, neg = s[y == 1], s[y == 0]
    out = dict(n=len(y), n_pos=int((y == 1).sum()), auc=float(roc_auc_score(y, s)), sens=float((pos > thr).mean()), spec=float((neg <= thr).mean()))
    out["bal_acc"] = (out["sens"] + out["spec"]) / 2
    for sp in SPECS:   # operating curve: threshold set on the evaluated negatives, therefore OPTIMISTIC; use it to see the trade-off, not as a result
        out[f"sens@spec{int(sp * 100)}"] = float((pos > np.quantile(neg, sp)).mean())
    return out


def bootstrap_auc(y, s, n=1000, seed=0):
    y = np.asarray(y); s = np.asarray(s); rs = np.random.RandomState(seed); out = []
    for _ in range(n):
        i = rs.randint(0, len(y), len(y))
        if len(set(y[i])) == 2: out.append(roc_auc_score(y[i], s[i]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def loso(EA, yA, EB, yB, C=1.0):
    """Head trained on one source, scored on the other at the DEFAULT threshold (0). Returns {'A->B': metrics, 'B->A': metrics, scores...}."""
    res = {}
    for name, (Es, ys, Et, yt) in {"A->B": (EA, yA, EB, yB), "B->A": (EB, yB, EA, yA)}.items():
        h = fit_head(Es, ys, None, C); s = h.score(Et); m = binary_metrics(yt, s); m["auc_ci95_optimistic"] = bootstrap_auc(yt, s); res[name] = m; res[name + " scores"] = s
    return res


def robustness(drive, enc, head, paths_B, yB, perturbations=None, imgset="iqoth"):
    """AUC of a head (trained on A) on source B after each image-style shift; the clean AUC is included as the reference."""
    perts = perturbations or ec.PERTURBATIONS; rows = {"clean": float(roc_auc_score(yB, head.score(ec.cached_embed(drive, enc, imgset, "clean", paths_B))))}
    for name, fn in perts.items():
        Ep = ec.cached_embed(drive, enc, imgset, "pert " + name, paths_B, tf=fn); rows[name] = float(roc_auc_score(yB, head.score(Ep)))
    return rows


# ------------------------------------------------------------------ out-of-distribution guard (kNN cosine distance in embedding space)
def fit_guard(EA, EB, percentile=99.0, k=5, cap=3000, seed=0):
    """Reference = A+B embeddings (capped). Threshold = percentile of CROSS-source distances (each source scored against the OTHER), so the normal
    spread between hospitals is accepted. Within-source distances are not used: near-copy slices would make them far too small."""
    ZA, ZB = l2(EA), l2(EB); rs = np.random.RandomState(seed)
    sub = lambda Z: Z[rs.choice(len(Z), min(cap, len(Z)), replace=False)]
    cross = np.r_[ec.knn_scores(sub(ZB), ZA, k), ec.knn_scores(sub(ZA), ZB, k)]
    ref = np.vstack([sub(ZA), sub(ZB)]).astype(np.float32)
    return dict(ref=ref, threshold=float(np.percentile(cross, percentile)), percentile=percentile, k=k)


def guard_scores(guard, E): return ec.knn_scores(guard["ref"].astype(np.float64), l2(E), guard["k"])


def guard_report(guard, probes, normals=None):
    """probes = {name: embeddings that SHOULD be rejected}. normals = {name: embeddings that should pass}. Prints/returns the flagged share for each."""
    rows = []
    for name, E in (normals or {}).items(): rows.append(dict(set=name, expect="pass", flagged=float((guard_scores(guard, E) > guard["threshold"]).mean()), n=len(E)))
    for name, E in probes.items(): rows.append(dict(set=name, expect="reject", flagged=float((guard_scores(guard, E) > guard["threshold"]).mean()), n=len(E)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ optional third source
def evaluate_third(enc, head, guard, folder, drive=None):
    """folder/labels.csv: file,label (malignant|normal),source. Sensitivity at the fixed operating point (+ specificity if normals are present)."""
    lab = pd.read_csv(os.path.join(folder, "labels.csv")); lab["path"] = [os.path.join(folder, str(f)) for f in lab.file]; lab = lab[lab.path.map(os.path.exists)]
    lab["label"] = lab.label.str.strip().str.lower(); lab = lab[lab.label.isin(["malignant", "normal"])]
    if "source" not in lab: lab["source"] = "third"
    E = ec.embed_paths(enc, lab.path.tolist()); s = head.score(E); flagged = guard_scores(guard, E) > guard["threshold"]; rows = []
    for src, g in lab.assign(score=s, flagged=flagged).groupby("source"):
        pos, neg = g[g.label == "malignant"], g[g.label == "normal"]
        rows.append(dict(source=src, n=len(g), n_malignant=len(pos), n_normal=len(neg),
                         sensitivity=float((pos.score > head.threshold).mean()) if len(pos) else np.nan,
                         specificity=float((neg.score <= head.threshold).mean()) if len(neg) else np.nan, guard_flagged=float(g.flagged.mean())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ export / load (the backend reads this)
def export(out_dir, head, guard, meta):
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "dino_head_ct.npz"), mean=head.mean, scale=head.scale, coef=head.coef, intercept=np.float64(head.intercept), threshold=np.float64(head.threshold),
             guard_ref=guard["ref"].astype(np.float16), guard_threshold=np.float64(guard["threshold"]), guard_k=np.int64(guard["k"]))
    meta = dict(meta, encoder=HF_ID, embedding="concat(CLS, mean of patch tokens) of last_hidden_state -> 1536-d, then L2-normalise",
                score="((l2(E) - mean) / scale) @ coef + intercept; malignant when score > threshold", classes=["normal", "malignant"],
                threshold=head.threshold, guard=dict(kind="kNN cosine distance", k=guard["k"], threshold=guard["threshold"], percentile=guard["percentile"]), caveat=CAVEAT)
    json.dump(meta, open(os.path.join(out_dir, "dino_head_ct.json"), "w"), indent=2, default=float)
    return out_dir


def load_export(out_dir):
    z = np.load(os.path.join(out_dir, "dino_head_ct.npz"))
    head = Head(z["mean"], z["scale"], z["coef"], float(z["intercept"]), float(z["threshold"]))
    guard = dict(ref=z["guard_ref"].astype(np.float32), threshold=float(z["guard_threshold"]), k=int(z["guard_k"]), percentile=None)
    return head, guard
