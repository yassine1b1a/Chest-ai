"""
CT subtype head on frozen DINOv2 embeddings: adenocarcinoma / large cell / squamous, trained on the CANCER slices of the Kaggle CT set only.
RUN ON COLAB with the embeddings cached by dino_final / cross_source (emb/dinov2__ct__clean.npy); only a small logistic regression is fitted.

HONEST SCOPE (it must travel with every number and every export):
  * It sits behind the malignancy detector (training/dino_final.py): it is only consulted when the detector flags a slice.
  * It can only be checked INSIDE the Kaggle dataset. No outside-hospital data with subtype labels exists in this project (IQ-OTH/NCCD is normal / benign /
    malignant), so its accuracy on other scans is UNKNOWN and may be near chance. The detector's outside-hospital evidence does not extend to it.
  * The Kaggle set has no patient ids. Folds are grouped by near-duplicate clusters (folds_ct.csv), which is better than random but not patient-level: scores are optimistic.
  * The temperature is fitted on out-of-fold in-dataset predictions only; the probabilities are NOT calibrated for any other source.
Export format read by backend/app/dino.py (load_subtype): dino_subtype_ct.npz {mean, scale, coef(3,D), intercept(3,)} + dino_subtype_ct.json {classes, temperature, provisional, ...}.
"""
import json, os
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import normalize

CLASSES = ("adenocarcinoma", "large_cell_carcinoma", "squamous_cell_carcinoma")
CAVEAT = ("CAVEAT: checked only inside the Kaggle CT dataset (no patient ids; near-duplicate-grouped folds). Never validated on another hospital: accuracy on other scans is unknown. "
          "A hint behind the malignancy detector, not a diagnosis. Histology gives the tumor type.")


def canon_label(label):
    s = str(label).strip().lower().replace(".", "_").replace(" ", "_").replace("-", "_")
    return s


def class_index(labels):
    """Map dataset labels ('adenocarcinoma', 'large.cell.carcinoma', ...) to 0..2; anything else (normal ...) -> -1."""
    idx = {c: i for i, c in enumerate(CLASSES)}
    return np.array([idx.get(canon_label(l), -1) for l in labels])


def l2(E): return normalize(np.asarray(E, np.float64))


class SubtypeModel:
    def __init__(self, mean, scale, coef, intercept, temperature=1.0):
        self.mean, self.scale, self.coef, self.intercept, self.temperature = (np.asarray(mean, np.float64), np.asarray(scale, np.float64),
                                                                              np.asarray(coef, np.float64), np.asarray(intercept, np.float64), float(temperature))

    def logits(self, E): return ((l2(E) - self.mean) / self.scale) @ self.coef.T + self.intercept

    def proba(self, E, temperature=None):
        z = self.logits(E) / (self.temperature if temperature is None else temperature); z = z - z.max(1, keepdims=True); e = np.exp(z)
        return e / e.sum(1, keepdims=True)


def _weights(y):
    cnt = np.bincount(y, minlength=len(CLASSES)).astype(float); w = len(y) / (len(CLASSES) * np.maximum(cnt, 1)); return w[y]


def fit_subtype(E, y, C=1.0):
    """y: class indices 0..2 (cancers only). Class-balanced multinomial logistic regression on L2-normalised, standardised embeddings."""
    Z = l2(E); mean = Z.mean(0); scale = Z.std(0); scale[scale < 1e-8] = 1.0
    clf = LogisticRegression(C=C, max_iter=5000).fit((Z - mean) / scale, y, sample_weight=_weights(np.asarray(y)))
    if list(clf.classes_) != [0, 1, 2]: raise ValueError(f"all three classes must be present, got {list(clf.classes_)}")
    return SubtypeModel(mean, scale, clf.coef_, clf.intercept_, 1.0)


def oof_logits(E, y, folds, C=1.0):
    """Group-aware out-of-fold logits: `folds` = fold id per row (rows of one near-duplicate cluster share a fold)."""
    out = np.zeros((len(y), len(CLASSES)))
    for k in sorted(set(folds)):
        tr, va = folds != k, folds == k
        out[va] = fit_subtype(E[tr], y[tr], C).logits(E[va])
    return out


def nll(logits, y, T):
    z = logits / T; z = z - z.max(1, keepdims=True); lp = z - np.log(np.exp(z).sum(1, keepdims=True)); return float(-lp[np.arange(len(y)), y].mean())


def fit_temperature(logits, y):
    return float(np.exp(minimize_scalar(lambda t: nll(logits, y, np.exp(t)), bounds=(-3, 3), method="bounded").x))


def ece(proba, y, bins=15):
    conf, pred = proba.max(1), proba.argmax(1); acc = (pred == y).astype(float); edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def report(y, proba):
    pred = proba.argmax(1); P, R, F, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    return dict(n=int(len(y)), macro_f1=float(F.mean()), acc=float((pred == y).mean()), per_class={c: dict(precision=float(P[i]), recall=float(R[i]), f1=float(F[i])) for i, c in enumerate(CLASSES)},
                confusion=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(), majority_baseline=float(np.bincount(y, minlength=3).max() / len(y)))


def evaluate(E, y, folds, test_mask=None, C=1.0):
    """In-dataset evidence: (1) group-aware CV on the dev rows, (2) temperature from those out-of-fold logits, (3) held-out test rows scored by a model fitted on dev only."""
    test_mask = np.zeros(len(y), bool) if test_mask is None else np.asarray(test_mask)
    dev = ~test_mask; res = {}
    oof = oof_logits(E[dev], y[dev], folds[dev], C); T = fit_temperature(oof, y[dev])
    res["cv"] = report(y[dev], np.exp(oof - oof.max(1, keepdims=True)) / np.exp(oof - oof.max(1, keepdims=True)).sum(1, keepdims=True))
    res["temperature"] = T
    sm = lambda L, t: (lambda z: np.exp(z) / np.exp(z).sum(1, keepdims=True))((L / t) - (L / t).max(1, keepdims=True))
    res["cv"]["ece_raw"], res["cv"]["ece_scaled"] = ece(sm(oof, 1.0), y[dev]), ece(sm(oof, T), y[dev])
    if test_mask.any():
        m = fit_subtype(E[dev], y[dev], C); res["held_out_test"] = report(y[test_mask], m.proba(E[test_mask], T)); res["held_out_test"]["ece_scaled"] = ece(m.proba(E[test_mask], T), y[test_mask])
    return res


SIMILARITY_THRESHOLDS = (0.97, 0.95, 0.92, 0.90)


def similarity_groups(E, thr):
    """Connected components of 'cosine similarity >= thr' between embeddings: near-copies AND look-alikes end up in one group, so a held-out group
    is by construction less similar to the training rows. A lower thr = bigger groups = a harder, more honest test."""
    Z = l2(E); n = len(Z); parent = np.arange(n)
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    ii, jj = np.nonzero(np.triu(Z @ Z.T >= thr, 1))
    for i, j in zip(ii, jj): parent[find(j)] = find(i)
    return np.array([find(i) for i in range(n)])


def similarity_curve(E, y, thresholds=SIMILARITY_THRESHOLDS, C=1.0, n_splits=5, seed=0):
    """How the score decays as held-out slices become less like the training slices. One row per similarity threshold (None metrics = the split was impossible,
    e.g. a training fold lost a class). This is the check that a random or near-duplicate-grouped CV cannot give: the Kaggle set has no patient ids."""
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.asarray(y); rows = []
    for thr in thresholds:
        g = similarity_groups(E, thr); row = dict(threshold=float(thr), groups=int(len(np.unique(g))), skipped=True)
        try:
            folds = np.zeros(len(y), int)
            for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(E, y, g)): folds[te] = k
            if all(len(set(y[folds != k])) == 3 for k in range(n_splits)):
                L = oof_logits(E, y, folds, C); P = L.argmax(1); rec = [float((P[y == c] == c).mean()) for c in range(3)]
                f1 = float(np.mean([f1_score(y == c, P == c) for c in range(3)]))
                row.update(skipped=False, macro_f1=f1, acc=float((P == y).mean()), majority_baseline=float(np.bincount(y, minlength=3).max() / len(y)),
                           recall=dict(zip(CLASSES, rec)), temperature=fit_temperature(L, y))
        except ValueError:
            pass
        rows.append(row)
    return rows


def export(out_dir, model, meta):
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "dino_subtype_ct.npz"), mean=model.mean, scale=model.scale, coef=model.coef, intercept=model.intercept)
    meta = dict(meta, classes=list(CLASSES), temperature=float(model.temperature), validation="in_dataset_only", caveat=CAVEAT,
                encoder="facebook/dinov2-base", embedding="concat(CLS, mean of patch tokens) -> 1536-d, then L2-normalise (same as dino_head_ct)",
                score="softmax((coef @ ((l2(E) - mean) / scale) + intercept) / temperature)")
    json.dump(meta, open(os.path.join(out_dir, "dino_subtype_ct.json"), "w"), indent=2, default=float)
    return out_dir


def load_export(out_dir):
    z = np.load(os.path.join(out_dir, "dino_subtype_ct.npz")); meta = json.load(open(os.path.join(out_dir, "dino_subtype_ct.json")))
    return SubtypeModel(z["mean"], z["scale"], z["coef"], z["intercept"], meta["temperature"]), meta
