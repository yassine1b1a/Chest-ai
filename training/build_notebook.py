"""
Builds training/chest_ai_colab.ipynb from the real scripts in this folder, so the notebook and the repo can never drift apart.
    python training/build_notebook.py
The notebook is self-contained: upload it to any Google account's Colab and run all cells.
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
# Chest AI: full training pipeline (CT 4 classes + lung histology 3 classes)
Leakage-safe audit, repeated cross-validation, stability gate, temperature calibration, final held-out test, and the
out-of-distribution guard. Everything is saved to **your Google Drive** and every stage is **resumable**.

**How to use**
1. `Runtime > Change runtime type > T4 GPU` (the notebook also runs on CPU, just much slower).
2. Add your Kaggle token as a Colab secret named `KAGGLE_API_TOKEN` (key icon on the left, tick *Notebook access*), or paste it when asked.
3. `Runtime > Run all`. Approve the Google Drive prompt.
4. If the session dies or your GPU quota runs out: reconnect (or open the notebook on another account) and **Run all again**.
   Finished stages are skipped and cross-validation resumes from the last finished fold.

**Outputs** (in `MyDrive/chest_ai`): `model_ct.pt`, `labels_ct.json`, `ood_ct.npz`, `model_hist.pt`, `labels_hist.json`, `ood_hist.npz`, plus CV reports.
Copy all six into `Chest_ai/models/`. They are a matched set: never mix files from two different runs.

**Already have `model_*.pt` + `labels_*.json`?** Put them in `MyDrive/chest_ai` before running: training is skipped and only the guard is built.

Research prototype, public datasets, not a medical device.
""")

code("""
# ============ SETTINGS (the only cell you may want to edit) ============
DRIVE_DIR = "/content/drive/MyDrive/chest_ai"      # everything durable lives here
SKIP_TRAINING_IF_MODEL_EXISTS = True               # reuse model_<name>.pt already in DRIVE_DIR

CT   = dict(epochs=15, seeds=3, bs=32, lr=3e-4)    # ~850 dev images: cheap, 3 seeds x 5 folds
HIST = dict(epochs=6,  seeds=1, bs=64, lr=3e-4)    # ~12.7k dev images: 1 seed x 5 folds
RUN_CT, RUN_HIST = True, True
OOD = {"ct": dict(percentile=99.0, rank=None), "hist": dict(percentile=99.0, rank=None)}  # guard settings (see section 6b to tune)
REBUILD_OOD = False                                # True: rebuild the guard even if ood_<name>.npz exists
""")

code("""
import os, sys, shutil, subprocess, json
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (CPU only: very slow for training)")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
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
os.makedirs(DRIVE_DIR, exist_ok=True)
print("Drive OK ->", DRIVE_DIR, "| existing files:", sorted(os.listdir(DRIVE_DIR)))
""")

md("## 1. Scripts (written to /content/training; identical to the repo's `training/` folder)")
scripts(("audit_and_cv.py", "regroup_hist.py", "train_cv.py", "build_ood.py"))

code("""
sys.path.insert(0, "/content/training")
import importlib, audit_and_cv, regroup_hist, train_cv, build_ood
for m in (audit_and_cv, regroup_hist, train_cv, build_ood): importlib.reload(m)
print("scripts loaded")
""")

md("## 2. Download the datasets (Kaggle)")
code("""
from google.colab import userdata
try: tok = userdata.get("KAGGLE_API_TOKEN")
except Exception: tok = None
if not tok:
    from getpass import getpass
    tok = getpass("Paste your Kaggle API token (used for this session only): ")
os.environ["KAGGLE_API_TOKEN"] = tok.strip()

def fetch(slug, dest, expect):
    if os.path.isdir(os.path.join(dest, expect)):
        print("already downloaded:", dest); return
    os.makedirs(dest, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", dest, "--unzip"], check=True)
    print("downloaded:", dest, os.listdir(dest))

need_ct = RUN_CT or RUN_HIST          # the guard of each model also probes the other modality
fetch("mohamedhanyyy/chest-ctscan-images", "/content/data/ct", "Data")
fetch("andrewmvd/lung-and-colon-cancer-histopathological-images", "/content/data/hist", "lung_colon_image_set")
""")

md("## 3. Audit + leakage-safe folds (duplicate grouping, held-out test set, repeated stratified-group CV)")
code("""
D = DRIVE_DIR
ct_csv, hist_csv0 = f"{D}/folds_ct.csv", f"{D}/folds_hist.csv"
if not os.path.exists(ct_csv):
    audit_and_cv.main(["--name", "ct", "--root", "/content/data/ct", "--label_mode", "prefix", "--out", D])
else: print("CT folds already built:", ct_csv)
if not os.path.exists(hist_csv0) and not os.path.exists(f"{D}/folds_hist_regrouped.csv"):
    audit_and_cv.main(["--name", "hist", "--root", "/content/data/hist", "--only", "lung", "--out", D])
else: print("histology folds already built")
""")

md("## 4. Histology: regroup by feature similarity (hash grouping misses rotated/zoomed augmentations)")
code("""
hist_csv = f"{D}/folds_hist_regrouped.csv"
if not os.path.exists(hist_csv):
    regroup_hist.regroup(hist_csv0, out=D, k_per_class=250)
    regroup_hist.leak_probe(hist_csv, f"{D}/feats_hist.npy")
else: print("histology already regrouped:", hist_csv)
""")

md("## 5. Cross-validation, stability gate, calibration, final test, save weights")
code("""
def train(name, csv, cfg, **kw):
    if SKIP_TRAINING_IF_MODEL_EXISTS and os.path.exists(f"{D}/model_{name}.pt") and os.path.exists(f"{D}/labels_{name}.json"):
        print(f"[{name}] model_{name}.pt already in Drive: training skipped"); return
    train_cv.run_cv(csv, name, epochs=cfg["epochs"], seeds=cfg["seeds"], bs=cfg["bs"], lr=cfg["lr"], out=D, **kw)

if RUN_CT:   train("ct", ct_csv, CT)
""")
code("""
if RUN_HIST: train("hist", hist_csv, HIST, prune_feats=f"{D}/feats_hist.npy")
""")

md("## 6. Out-of-distribution guard (needs the weights from step 5)")
code("""
for name, csv, other, other_csv in (("ct", ct_csv, "hist", hist_csv), ("hist", hist_csv, "ct", ct_csv)):
    if (name == "ct" and not RUN_CT) or (name == "hist" and not RUN_HIST): continue
    if os.path.exists(f"{D}/ood_{name}.npz") and os.path.exists(f"{D}/ood_eval_{name}.json") and not REBUILD_OOD:
        print(f"[{name}] guard already built"); continue
    build_ood.build_ood(name, csv, D, out=D, other=other, other_csv=other_csv, **OOD[name])
""")

md("""
## 6b. (Optional) Tune the guard
If a guard fails its PASS lines, run this: it tries covariance rank x percentile on one feature extraction and prints a table.
Pick a row with `test%` <= 3% and the highest `worst`, put it in `OOD` in the settings cell (e.g. `"ct": dict(percentile=97.5, rank=64)`),
set `REBUILD_OOD = True`, and re-run section 6. Do not chase 100% on every probe at the price of rejecting real scans.
""")
code("""
TUNE = "ct"     # "ct" or "hist"
o = dict(ct=("hist", hist_csv), hist=("ct", ct_csv))[TUNE]
build_ood.tune_ood(TUNE, dict(ct=ct_csv, hist=hist_csv)[TUNE], D, other=o[0], other_csv=o[1])
""")

md("""
## 6c. Texture check limits (rejects blank / smooth images that the distance guard cannot see)
Measures an edge-detail score on every real training image, sets the limit at half of the lowest real score, and writes
`input_limits.json` (copy it into `Chest_ai/models/` together with the other files).
""")
code("""
build_ood.texture_limits({"ct": ct_csv, "histology": hist_csv}, out=D)
""")
md("## 7. Summary and download")
code("""
for name in ("ct", "hist"):
    f = f"{D}/cv_summary_{name}.json"
    if os.path.exists(f):
        s = json.load(open(f))
        print(f"[{name}] CV macro-F1 {s['macro_f1_mean']:.3f} +- {s['macro_f1_std']:.3f} | gap {s['gap_mean']:.3f} | ECE {s['ece_mean']:.3f} | T={s['temperature']:.2f}")
        for k, v in s["gate"].items(): print("   ", "PASS" if v else "FAIL", k)
    f = f"{D}/ood_eval_{name}.json"
    if os.path.exists(f):
        e = json.load(open(f)); print(f"[{name}] guard threshold {e['threshold']:.1f}")
        for r in e["rows"]: print(f"    {r['set']:42s} flagged {r['flagged']:.1%}")
need = [f"{k}_{n}.{x}" for n in ("ct", "hist") for k, x in (("model", "pt"), ("labels", "json"), ("ood", "npz"))] + ["input_limits.json"]
missing = [f for f in need if not os.path.exists(f"{D}/{f}")]
print("\\nDeliverables in", D, "->", "ALL SEVEN PRESENT" if not missing else f"MISSING: {missing}")
""")
code("""
# Optional: download the six files straight to your computer (otherwise take them from Drive)
import zipfile
from google.colab import files
if not missing:
    z = "/content/chest_ai_models.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in need: zf.write(f"{D}/{f}", f)
    files.download(z)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(HERE, "chest_ai_colab.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out, f"({len(cells)} cells, {os.path.getsize(out) / 1e3:.0f} KB)")


