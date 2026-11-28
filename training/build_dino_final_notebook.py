"""
Builds training/dino_final.ipynb from the real scripts in this folder (same approach as the other notebooks).
    python training/build_dino_final_notebook.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
read = lambda f: open(os.path.join(HERE, f), encoding="utf-8").read()
cells = []


def md(text): cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})
def code(text): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(True)})
def scripts(names):
    body = "import os\nos.makedirs('/content/training', exist_ok=True)\nFILES = {\n" + "".join(f"    {n!r}: {read(n)!r},\n" for n in names) + "}\n"
    body += "for n, s in FILES.items():\n    open('/content/training/' + n, 'w', encoding='utf-8').write(s)\nprint('written:', sorted(os.listdir('/content/training')))\n"
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body.splitlines(True)})


md("""
# Final CT candidate: frozen DINOv2 + linear head (malignant vs normal)
`cross_source.ipynb` showed that a frozen DINOv2 encoder with a small head, trained on Kaggle only, reaches **AUC 0.93 / balanced accuracy 0.83** on another hospital
(IQ-OTH/NCCD, 300 slices) at the DEFAULT threshold, where the deployed EfficientNet had AUC 0.51 / sensitivity 0.20. This notebook turns that into a candidate you can ship and keeps the
evaluation honest:

1. **Leave-one-source-out** with the final recipe (A->B and B->A), default threshold, with the operating curve marked as optimistic.
2. **Robustness**: the Kaggle-trained head scored on the outside hospital after noise, JPEG, blur, zoom, brightness... (the shipped model collapsed under noise).
3. **Final head** trained on both sources, every (source, class) cell weighted equally. It has NO held-out source: its only valid evidence is (1).
4. **Out-of-distribution guard** for this embedding space (kNN cosine distance), checked on histology images and synthetic images.
5. **Optional third source** (cancer-only slices, e.g. from TCIA): sensitivity at the fixed operating point.
6. **Export** `dino_head_ct.npz` + `dino_head_ct.json` (numpy-only head the backend can load) and a PASS/FAIL gate summary.

**Before you run:** `chest_ai/` on Drive needs `folds_ct.csv` and `canary/` with the `iqoth_*` slices + `labels.csv`; the cached embeddings from `cross_source.ipynb` make this fast.
T4 GPU recommended. Optional third source: a folder `chest_ai/third_source/` with images and `labels.csv` (`file,label,source`; label `malignant` or `normal`).
**Third-source warning:** use slices that actually contain the tumor (e.g. annotated slices). Whole series are mostly tumor-free and would make sensitivity look artificially low.

What this does NOT do: tumor subtype (histology stays the source for type), prospective validation, or any clinical claim. ~110 independent cases in the outside source, slices of one case are
near-copies, labels are per case: every interval here is optimistic. Research prototype, not a medical device.
""")

code("""
# ============ SETTINGS ============
DRIVE_DIR = "/content/drive/MyDrive/chest_ai"
C = 1.0                         # inverse L2 strength of the logistic head (kept fixed: with ~110 cases, tuning it would just overfit the evaluation)
GUARD_PERCENTILE = 99.0         # of cross-hospital kNN distances
THIRD_DIR = f"{DRIVE_DIR}/third_source"
""")

code("""
import os, sys, shutil, subprocess, json
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (CPU only: slow)")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle", "open_clip_torch", "transformers>=4.50", "huggingface_hub"], check=True)
""")

code("""
# ---- mount Drive (removes an empty stale /content/drive folder that would block the mount) ----
from google.colab import drive
p = "/content/drive"
if os.path.exists(p) and not os.path.ismount(p):
    left = [f for _, _, fs in os.walk(p) for f in fs]
    if not left: shutil.rmtree(p)
drive.mount(p)
assert os.path.ismount(p), "Drive is not mounted: approve the permission dialog and re-run this cell"
D = DRIVE_DIR; assert os.path.isdir(D), "chest_ai/ folder not found on this Drive"
print({f: os.path.exists(f"{D}/{f}") for f in ["folds_ct.csv", "canary/labels.csv", "emb/dinov2__ct__clean.npy", "emb/dinov2__iqoth__clean.npy", "emb/dinov2__hist__clean.npy"]})
""")

md("## 1. Scripts (identical to the repo's `training/` folder)")
scripts(("audit_and_cv.py", "regroup_hist.py", "train_cv.py", "build_ood.py", "embed_compare.py", "cross_source.py", "dino_final.py"))

code("""
sys.path.insert(0, "/content/training")
import importlib, numpy as np, pandas as pd
import train_cv, embed_compare as ec, cross_source as cs, dino_final as df_
for m in (train_cv, ec, cs, df_): importlib.reload(m)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("scripts loaded")
""")

md("## 2. Embeddings (cached on Drive; only computed when missing)")
code("""
ct_csv, CANARY = f"{D}/folds_ct.csv", f"{D}/canary"
if not os.path.exists(f"{D}/emb/dinov2__ct__clean.npy") and not os.path.isdir("/content/data/ct/Data"):      # Kaggle images only needed if the cache is missing
    from google.colab import userdata
    try: tok = userdata.get("KAGGLE_API_TOKEN")
    except Exception: tok = None
    if not tok:
        from getpass import getpass
        tok = getpass("Paste your Kaggle API token (used for this session only): ")
    os.environ["KAGGLE_API_TOKEN"] = tok.strip(); os.makedirs("/content/data/ct", exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", "mohamedhanyyy/chest-ctscan-images", "-p", "/content/data/ct", "--unzip"], check=True)
S = cs.load_sources(D, ct_csv, CANARY); pathsA, yA = S["A"]; pathsB, labB = S["B"]
enc = ec.load_encoder("dinov2", "ct", D, None)
EA = ec.cached_embed(D, enc, "ct", "clean", pathsA); EBall = ec.cached_embed(D, enc, "iqoth", "clean", pathsB)
keep = np.isin(labB, ["normal", "malignant"]); EB = EBall[keep]; yB = (labB[keep] == "malignant").astype(int); pathsB_scored = [p for p, k in zip(pathsB, keep) if k]
print(f"A Kaggle CT: {len(yA)} images (malignant {yA.mean():.1%}) | B IQ-OTH/NCCD: {len(yB)} scored slices (malignant {yB.mean():.1%}) | embedding dim {EA.shape[1]}")
""")

md("## 3. Leave-one-source-out (the evidence). Default threshold; the operating-curve columns are optimistic by construction")
code("""
R = df_.loso(EA, yA, EB, yB, C)
tab = pd.DataFrame({k: v for k, v in R.items() if not k.endswith("scores")}).T
print(tab[["n", "auc", "sens", "spec", "bal_acc", "sens@spec95", "sens@spec90", "sens@spec80"]].round(3).to_string())
print("95% bootstrap CI of the AUC over slices (OPTIMISTIC):", {k: tuple(round(x, 3) for x in R[k]["auc_ci95_optimistic"]) for k in ("A->B", "B->A")})
print("\\n" + df_.CAVEAT)
""")

md("## 4. Robustness to image-style shifts (head trained on A, scored on the outside hospital)")
code("""
head_A = df_.fit_head(EA, yA, None, C)
rob = df_.robustness(D, enc, head_A, [f"{p}" for p in pathsB_scored], yB)
print(pd.Series(rob).round(3).to_string()); print("worst shift:", min((v, k) for k, v in rob.items() if k != "clean")[::-1])
""")

md("## 5. Final head (A+B, every source/class cell weighted equally) and the out-of-distribution guard")
code("""
EAB = np.vstack([EA, EB]); yAB = np.r_[yA, yB]; src = np.r_[np.zeros(len(yA), int), np.ones(len(yB), int)]
final = df_.fit_head(EAB, yAB, src, C)
guard = df_.fit_guard(EA, EB, percentile=GUARD_PERCENTILE)
print("guard reference:", guard["ref"].shape, "| threshold (kNN cosine distance):", round(guard["threshold"], 4))
from build_ood import synthetic_images
from PIL import Image
syn = synthetic_images(n=50); simgs = [Image.fromarray(a) for v in syn.values() for a in v]
Esyn = np.concatenate([enc.embed(simgs[i:i + 32]) for i in range(0, len(simgs), 32)])
probes = {"synthetic images": Esyn}
hp = f"{D}/emb/dinov2__hist__clean.npy"
if os.path.exists(hp): probes["histology images (other modality)"] = np.load(hp)[:1000]
guard_tab = df_.guard_report(guard, probes, {"Kaggle CT (training)": EA, "IQ-OTH/NCCD (training)": EB})
print(guard_tab.round(3).to_string(index=False)); print("expect: ~0 flagged for CT sets, ~1 flagged for the probes")
""")

md("## 6. Optional third source")
code("""
third = None
if os.path.exists(f"{THIRD_DIR}/labels.csv"):
    third = df_.evaluate_third(enc, final, guard, THIRD_DIR); print(third.round(3).to_string(index=False))
    print("sensitivity = share of malignant slices flagged at the fixed threshold. It is only meaningful for slices that actually show the tumor.")
else:
    print("no third_source/labels.csv: skipped (this is the check that would add the most confidence; see the notebook header).")
""")

md("## 7. Gates and export")
code("""
a2b = R["A->B"]; gates = [
    ("transfer A->B AUC >= 0.85", a2b["auc"] >= 0.85),
    ("transfer A->B balanced accuracy at the default threshold >= 0.75", a2b["bal_acc"] >= 0.75),
    ("transfer A->B sensitivity >= 0.85 (cancers must not be missed)", a2b["sens"] >= 0.85),
    ("worst image-style shift keeps AUC >= 0.80", min(v for k, v in rob.items() if k != "clean") >= 0.80),
    ("guard flags >= 95% of every unrelated probe", bool((guard_tab[guard_tab.expect == "reject"].flagged >= 0.95).all())),
    ("guard passes >= 98% of the CT training sets", bool((guard_tab[guard_tab.expect == "pass"].flagged <= 0.02).all())),
]
if third is not None and third.n_malignant.sum() > 0: gates.append(("third source sensitivity >= 0.80", bool(third.sensitivity.min() >= 0.80)))
for name, ok in gates: print(("  PASS  " if ok else "  FAIL  ") + name)
print("\\nThese thresholds are proposals, not standards. Passing means 'worth integrating and validating further', never 'clinically valid'.")
meta = dict(trained_on=["Kaggle CT (1000 images, cancers merged)", "IQ-OTH/NCCD sample (300 scored slices, normal vs malignant)"], C=C,
            loso={k: {m: v for m, v in R[k].items()} for k in ("A->B", "B->A")}, robustness=rob, gates={n: bool(o) for n, o in gates},
            third_source=None if third is None else third.to_dict("records"), n_cases_note="~110 independent cases in the outside source")
out = df_.export(f"{D}/dino_ct_export", final, guard, meta)
json.dump(dict(meta, guard_report=guard_tab.to_dict("records")), open(f"{D}/dino_ct_metrics.json", "w"), indent=2, default=float)
print("exported to", out, sorted(os.listdir(out)))
h2, g2 = df_.load_export(out); assert np.allclose(h2.score(EB), final.score(EB)), "export does not reproduce the notebook scores"
print("export check OK: the saved head reproduces the notebook scores on the outside-hospital slices")
""")
code("""
# Optional: download the export (small) to your computer
import zipfile
from google.colab import files
z = "/content/dino_ct_export.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in os.listdir(f"{D}/dino_ct_export"): zf.write(f"{D}/dino_ct_export/{f}", f)
files.download(z)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(HERE, "dino_final.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out, f"({len(cells)} cells, {os.path.getsize(out) / 1e3:.0f} KB)")
