"""
Window-robust CT detector: frozen DINOv2 + linear head trained on Kaggle (all windows simulated) + real multi-window TCIA slices.        RUN ON COLAB

Why: on Lung-PET-CT-Dx the shipped head flagged ~80% of tumor-FREE slices at lung windows and almost nothing at mediastinal windows (AUC 0.41-0.48 for tumor vs tumor-free,
see the 2026-12 experiment). Its sensitivity depended on the window, not on the tumor. A head trained on several real windows reached AUC ~0.80 at every window (TCIA only).

This module compares three heads with PATIENT-GROUPED cross-validation over the TCIA slices, always with the full Kaggle data in training:
  H0  Kaggle clean                       (the shipped recipe)
  H1  Kaggle clean + TCIA real windows
  H2  Kaggle clean + Kaggle SIMULATED windows + TCIA real windows
IQ-OTH/NCCD (B) is NOT used for fitting any head here: it stays the outside check (clean and under simulated windows).

Simulated windows assume the Kaggle JPEGs are a lung window (-600/1500 HU). That is an assumption: the real window of those files is unknown.
Caveats that travel with every number: 25 TCIA patients (5 large cell), tumor-free negatives come from cancer patients, windows are chosen by us, ~110 cases in B.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import dino_final as dfin
import embed_compare as ec

WINDOWS = {"lung600_1500": (-600, 1500), "lung500_1400": (-500, 1400), "lung650_1200": (-650, 1200), "lung700_1700": (-700, 1700),
           "med40_400": (40, 400), "med50_350": (50, 350), "med30_450": (30, 450), "wide_0_1000": (0, 1000)}
HELD_OUT = ("lung650_1200", "med30_450", "wide_0_1000")      # windows never used for fitting in the CV: the "unseen window" test
ASSUMED_KAGGLE_WINDOW = (-600, 1500)
CLS_NAME = {"A": "adenocarcinoma", "G": "squamous", "E": "large cell"}


def simulate_window(dst, src=ASSUMED_KAGGLE_WINDOW):
    """PIL image assumed rendered with window `src` (level, width) -> the same pixels as if rendered with `dst`. Returns a transform for embed_compare.embed_paths."""
    from PIL import Image
    (ls, ws), (ld, wd) = src, dst
    def tf(im):
        g = np.asarray(im.convert("L"), np.float32) / 255.0
        hu = g * ws + (ls - ws / 2)
        out = np.clip((hu - (ld - wd / 2)) / wd, 0, 1) * 255
        return Image.fromarray(out.astype(np.uint8)).convert("RGB")
    return tf


def load_window_set(path):
    z = np.load(path, allow_pickle=False)
    return dict(E=z["E"].astype(np.float32), wins=[str(w) for w in z["wins"]], y=z["y"].astype(int), patient=z["patient"].astype(str), cls=z["cls"].astype(str))


def stack_windows(W, wins, idx=None):
    """-> (E, y, patient) for the given windows (rows = window-major), optionally restricted to slice indices idx."""
    idx = np.arange(len(W["y"])) if idx is None else np.asarray(idx); wi = [W["wins"].index(w) for w in wins]
    return (np.vstack([W["E"][i][idx] for i in wi]), np.tile(W["y"][idx], len(wi)), np.tile(W["patient"][idx], len(wi)))


def fit_mixture(kaggle, tcia, C=1.0):
    """kaggle / tcia = (E, y) or None. Each source counts equally, and inside a source both classes do (cell weights)."""
    parts = [(src, p) for src, p in enumerate((kaggle, tcia)) if p is not None and len(p[1])]
    E = np.vstack([p[0] for _, p in parts]); y = np.concatenate([p[1] for _, p in parts]); g = np.concatenate([np.full(len(p[1]), s) for s, p in parts])
    return dfin.fit_head(E, y, g, C)


def metrics_by_window(W, scores_by_window, thr=0.0, wins=None):
    """scores_by_window[w] = out-of-fold scores for every slice. -> DataFrame with sensitivity (all, per type), specificity on tumor-free slices, AUC."""
    y, cls, rows = W["y"], W["cls"], []
    for w in wins or W["wins"]:
        s = scores_by_window[w]; pos = y == 1
        r = dict(window=w, held_out=w in HELD_OUT, sens=float((s[pos] > thr).mean()), spec_tumor_free=float((s[~pos] <= thr).mean()), auc=float(roc_auc_score(y, s)))
        for c, n in CLS_NAME.items(): r["sens_" + n] = float((s[pos & (cls == c)] > thr).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def cv_tcia(W, kaggle_parts, mode, C=1.0, n_splits=5, train_windows=None):
    """Patient-grouped CV. mode: 'H0' (Kaggle clean only, no TCIA), 'H1' (+TCIA), 'H2' (+simulated Kaggle windows; pass them in kaggle_parts['synth']).
    kaggle_parts = dict(clean=(E, y), synth=(E, y) or None). Out-of-fold scores for every window (including the held-out ones)."""
    wins = W["wins"]; train_windows = train_windows or [w for w in wins if w not in HELD_OUT]; S = {w: np.zeros(len(W["y"])) for w in wins}
    kE, ky = kaggle_parts["clean"]
    if mode == "H2" and kaggle_parts.get("synth") is not None: kE, ky = np.vstack([kE, kaggle_parts["synth"][0]]), np.r_[ky, kaggle_parts["synth"][1]]
    for tr, te in GroupKFold(n_splits).split(W["y"], W["y"], W["patient"]):
        t = None if mode == "H0" else stack_windows(W, train_windows, tr)[:2]
        head = fit_mixture((kE, ky), t, C)
        for w in wins: S[w][te] = head.score(W["E"][wins.index(w)][te])
    return S


def eval_outside(head, EB, yB, EB_win=None):
    """IQ-OTH/NCCD: metrics at the default threshold, plus AUC under every simulated window (EB_win = {window: embeddings})."""
    m = dfin.binary_metrics(yB, head.score(EB))
    if EB_win: m["auc_by_window"] = {w: float(roc_auc_score(yB, head.score(E))) for w, E in EB_win.items()}
    return m


def fit_guard_multi(sources, percentile=99.0, k=5, cap=3000, seed=0):
    """Guard reference = capped embeddings of every source. Threshold = percentile of CROSS-source kNN distances (each source against all the others)."""
    rs = np.random.RandomState(seed); sub = lambda Z: Z[rs.choice(len(Z), min(cap, len(Z)), replace=False)]
    Z = {n: sub(dfin.l2(E)) for n, E in sources.items()}; cross = []
    for n in Z:
        others = np.vstack([Z[m] for m in Z if m != n]); cross.append(ec.knn_scores(others, Z[n], k))
    return dict(ref=np.vstack(list(Z.values())).astype(np.float32), threshold=float(np.percentile(np.concatenate(cross), percentile)), percentile=percentile, k=k)


def gates(outside, table):
    """PASS/FAIL list. Thresholds are proposals, not standards."""
    t = table; ho = t[t.held_out]
    g = [("IQ-OTH/NCCD (never fitted) sensitivity >= 0.85", outside["sens"] >= 0.85),
         ("IQ-OTH/NCCD specificity >= 0.70", outside["spec"] >= 0.70),
         ("IQ-OTH/NCCD AUC >= 0.88", outside["auc"] >= 0.88),
         ("TCIA, every window: sensitivity >= 0.55", bool((t.sens >= 0.55).all())),
         ("TCIA, every window: specificity on tumor-free slices >= 0.70", bool((t.spec_tumor_free >= 0.70).all())),
         ("TCIA, every window: AUC >= 0.75", bool((t.auc >= 0.75).all())),
         ("TCIA: sensitivity spread across windows <= 0.15", bool(t.sens.max() - t.sens.min() <= 0.15)),
         ("TCIA, windows never used in fitting: sensitivity >= 0.50", bool((ho.sens >= 0.50).all()) if len(ho) else False)]
    if outside.get("auc_by_window"): g.append(("IQ-OTH/NCCD under every simulated window: AUC >= 0.80", bool(min(outside["auc_by_window"].values()) >= 0.80)))
    return g
