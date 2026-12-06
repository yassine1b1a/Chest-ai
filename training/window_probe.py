"""
CT window probe: does an uploaded CT slice look like a LUNG-window rendering? A linear head on the SAME DINOv2 embedding the detector already computes (no second model).

Why (2026-12): the CT detector's output depends on the CT window, not on the tumor. At mediastinal or wide windows it clears almost everything ("No malignancy flagged") although
the same slices at a lung window are flagged. The Kaggle training set itself mixes windows (many of its NORMAL slices are mediastinal renders), so the head learned
"mediastinal look -> normal". Retraining did not fix it (training/window_robust.ipynb: gates failed), so the app warns instead.

Trained on the TCIA Lung-PET-CT-Dx multi-window set (training/tcia_window_set.py pack): the 4 lung windows are class 1, the 3 mediastinal + 1 wide windows class 0.
Evidence is patient-grouped CV on those 25 patients plus a look at the Kaggle test images; there is NO evaluation on other hospitals' data.

    python training/window_probe.py --window-set <window_set.npz> --out models [--kaggle-emb <npz with E and cls>]
Needs numpy and scikit-learn. Writes ct_window_probe.npz + ct_window_probe.json (numpy-only head, loaded by backend/app/dino.py).
"""
import argparse, json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

C = 0.05
l2 = lambda X: X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def build(path):
    z = np.load(path, allow_pickle=False); E, wins = z["E"].astype(np.float64), [str(w) for w in z["wins"]]
    X = np.vstack([l2(E[i]) for i in range(len(wins))]); y = np.concatenate([[w.startswith("lung")] * E.shape[1] for w in wins]).astype(int)
    return X, y, np.tile(z["patient"].astype(str), len(wins)), np.repeat(wins, E.shape[1])


def fit(X, y):
    mu, sd = X.mean(0), X.std(0); sd[sd < 1e-8] = 1.0
    clf = LogisticRegression(C=C, max_iter=5000).fit((X - mu) / sd, y)
    return mu, sd, clf.coef_[0], float(clf.intercept_[0])


def prob(h, E):
    mu, sd, w, b = h; return 1.0 / (1.0 + np.exp(-(((l2(np.asarray(E, np.float64)) - mu) / sd) @ w + b)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--window-set", required=True); ap.add_argument("--out", required=True); ap.add_argument("--kaggle-emb")
    a = ap.parse_args(); X, y, g, wv = build(a.window_set); oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        oof[te] = prob(fit(X[tr], y[tr]), X[te] * 1.0)        # prob() re-normalises: X is already L2, so this is a no-op
    cv = {w: float(np.mean(oof[wv == w] > 0.5)) for w in sorted(set(wv))}
    print("patient-grouped CV, share called 'lung window':"); [print(f"  {w:14s} {v:6.1%}") for w, v in cv.items()]
    h = fit(X, y); meta = dict(kind="ct_window_probe", encoder="same embedding as dino_head_ct", classes=["not_lung_window", "lung_window"], threshold=0.5,
                               trained_on="Lung-PET-CT-Dx (TCIA), 25 patients, lung windows vs mediastinal and wide windows", cv_share_called_lung_window=cv, C=C,
                               caveat="trained and checked on one source (25 patients); never evaluated on another hospital's CT; windows chosen by us")
    if a.kaggle_emb:
        k = np.load(a.kaggle_emb); p = prob(h, k["E"]); meta["kaggle_test_share_called_lung_window"] = {c: float(np.mean(p[k["cls"] == c] > 0.5)) for c in sorted(set(k["cls"]))}
        print("Kaggle test images called 'lung window':", meta["kaggle_test_share_called_lung_window"])
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "ct_window_probe.npz"), mean=h[0], scale=h[1], coef=h[2], intercept=np.float64(h[3]))
    json.dump(meta, open(os.path.join(a.out, "ct_window_probe.json"), "w"), indent=2); print("wrote", a.out)


if __name__ == "__main__":
    main()
