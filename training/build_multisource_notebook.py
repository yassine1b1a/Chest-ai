"""
Builds training/multisource.ipynb from the real scripts in this folder (same approach as build_embed_notebook.py).
    python training/build_multisource_notebook.py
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
# Multi-source CT training: does it generalise to another hospital?
**This is an experiment, not a fix.** The shipped EfficientNet-B0 (one Kaggle CT set) scores ~0.99 in-dataset but fails on IQ-OTH/NCCD
(another hospital) and collapses under mild Gaussian noise. This notebook fine-tunes with a cross-site recipe (strong GPU augmentation: crop/aspect,
window-level, blur, noise up to sigma 25, JPEG simulation; source-balanced batches; class weights; label smoothing; optional GroupDRO) and judges it
**only on a source it did not train on**.

| run | trained on | valid evaluation |
|---|---|---|
| `A2B` | Kaggle CT (A) | all of IQ-OTH/NCCD (B) = the cross-site number |
| `B2A` | IQ-OTH/NCCD (B) | all of A |
| `AB`  | A + B | held-out `A.test` and `B.test` only |

Rules kept: fixed epochs and the **last** epoch is reported; temperature + threshold fitted on a source-internal split, never on the target;
the same image groups and metrics are used for the shipped weights (`compare_to_shipped`).

**Leakage caveat.** IQ-OTH/NCCD has no case IDs, so a random slice split leaks near-identical slices. `B` is split in **contiguous blocks of the
numerically sorted file names** (per class, with an embargo at the boundaries). This assumes neighbouring numbers are neighbouring slices of one case;
it is a pessimistic *proxy*, not a guarantee. `B.test` numbers (and the `AB` run) are therefore still optimistic if cases span block boundaries.
With ~110 cases, differences of a few points are noise: look at the seed std.

**GPU time (free T4, rough):** the data are small (~1000 images per source), so one run is about 2-6 minutes; the default 3 runs x 2 seeds is roughly
20-35 minutes including the robustness tables. Everything is saved under `DRIVE_DIR/multisource/`; finished runs are skipped and a run interrupted
mid-training resumes from its per-epoch checkpoint. Not medical software.
""")

code("""
# ============ SETTINGS ============
DRIVE_DIR = "/content/drive/MyDrive/chest_ai"
RUNS = ["A2B", "B2A", "AB"]      # remove names you do not want to run
SEEDS = [0, 1]                   # each seed = one more run of every entry in RUNS (use [0] for a quick look)
EPOCHS = 25                      # FIXED; the last epoch is reported
ARCH = "efficientnet_b0"         # or "convnext_tiny"
BATCH = 32
GROUPDRO_ETA = 0.0               # 0 = off; try 0.05 for GroupDRO-style worst-source weighting (a second experiment, not a default)
AUX4_W = 0.3                     # weight of the optional 4-class head (A only); 0 = off
ROBUST_N = 150                   # images per robustness shift and group
EXTERNAL_SLUG = None             # None = search Kaggle for IQ-OTH/NCCD; or "owner/dataset-name"
SKIP_SHIPPED = False             # True: skip the comparison with the shipped weights
""")

code("""
import os, sys, shutil, subprocess, json
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (CPU only: far too slow for efficientnet)")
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
OUT = f"{DRIVE_DIR}/multisource"; os.makedirs(OUT, exist_ok=True)
print("Drive OK ->", OUT, "| existing files:", sorted(os.listdir(OUT)))
""")

md("## 1. Scripts (identical to the repo's `training/` folder)")
scripts(("audit_and_cv.py", "regroup_hist.py", "train_cv.py", "build_ood.py", "embed_compare.py", "train_multisource.py"))

code("""
sys.path.insert(0, "/content/training")
import importlib, audit_and_cv, train_cv, build_ood, embed_compare, train_multisource as ms
for m in (audit_and_cv, train_cv, build_ood, embed_compare, ms): importlib.reload(m)
print("scripts loaded")
""")

md("## 2. Data: Kaggle CT (source A) with its leakage-safe folds, and IQ-OTH/NCCD (source B)")
code("""
D = DRIVE_DIR
ct_csv = f"{D}/folds_ct.csv"
def ensure_kaggle_token():
    if os.environ.get("KAGGLE_API_TOKEN"): return
    from google.colab import userdata
    try: tok = userdata.get("KAGGLE_API_TOKEN")
    except Exception: tok = None
    if not tok:
        from getpass import getpass
        tok = getpass("Paste your Kaggle API token (used for this session only): ")
    os.environ["KAGGLE_API_TOKEN"] = tok.strip()

def fetch(slug, dest, expect=None):
    if os.path.isdir(dest) and os.listdir(dest) and (expect is None or os.path.isdir(os.path.join(dest, expect))):
        print("already downloaded:", dest); return
    ensure_kaggle_token(); os.makedirs(dest, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", dest, "--unzip"], check=True)

fetch("mohamedhanyyy/chest-ctscan-images", "/content/data/ct", "Data")   # the csv points at /content/data/ct: needed in every new session
if not os.path.exists(ct_csv):
    print("folds_ct.csv missing on Drive -> rebuilding it (same leakage-safe procedure as the other notebooks)")
    audit_and_cv.main(["--name", "ct", "--root", "/content/data/ct", "--label_mode", "prefix", "--out", D])
assert os.path.exists(ct_csv)

slug = EXTERNAL_SLUG
if not slug and not (os.path.isdir("/content/data/iqoth") and os.listdir("/content/data/iqoth")):
    ensure_kaggle_token()
    r = subprocess.run(["kaggle", "datasets", "list", "-s", "IQ-OTH/NCCD", "--csv"], capture_output=True, text=True)
    cands = [l.split(",")[0] for l in r.stdout.splitlines()[1:] if "iqoth" in l.lower() or "nccd" in l.lower()]
    print("Kaggle candidates:", cands[:6] or r.stdout[:300] or r.stderr[:300]); slug = cands[0] if cands else None
if slug or os.path.isdir("/content/data/iqoth"):
    fetch(slug, "/content/data/iqoth") if slug else None
else:
    raise SystemExit("IQ-OTH/NCCD not found: set EXTERNAL_SLUG (search kaggle.com for IQ-OTH/NCCD) and re-run.")
manifest = ms.build_iqoth_manifest("/content/data/iqoth", f"{OUT}/iqoth_manifest.csv")   # ORIGINAL file names, natural order per class
print(manifest.groupby("label").size().to_dict(), "| manifest saved to", f"{OUT}/iqoth_manifest.csv")
print("first normal files:", manifest[manifest.label == "normal"].name.head(4).tolist(), "(blocks are cut along this numeric order)")
""")

md("""
## 3. Plan and GPU-time estimate
Prints the number of images per source/split and a rough T4 time before anything trains.
""")
code("""
CFG = dict(arch=ARCH, epochs=EPOCHS, bs=BATCH, groupdro_eta=GROUPDRO_ETA, aux4_w=AUX4_W)
srcs = ms.load_sources(ct_csv, "/content/data/iqoth", f"{OUT}/iqoth_manifest.csv")
c = {**ms.DEFAULT_CFG, **CFG}
tot = 0
for r in RUNS:
    spec = ms.RUNS[r]; n = sum(len(srcs[s].sel("train")) for s in spec["train"])
    m = ms.estimate_minutes(n, c, 1500, 3 * 10 * ROBUST_N); tot += m * len(SEEDS)
    print(f"{r:4s} trains on {spec['train']} ({n} images x {EPOCHS} epochs) ~ {m:.1f} min per seed")
print(f"TOTAL ~ {tot:.0f} min on a free T4 for {len(SEEDS)} seed(s)  (rough; assumes ~300 img/s training; finished runs are skipped)")
""")

md("## 4. Train + evaluate (resumable)")
code("""
summary = ms.run_all(OUT, ct_csv, iqoth_root="/content/data/iqoth", manifest_csv=f"{OUT}/iqoth_manifest.csv",
                     runs=RUNS, seeds=SEEDS, cfg=CFG, robust_n=ROBUST_N)
""")

md('''
## 5. Same table for the shipped weights
Needs `model_ct.pt` and `labels_ct.json` in `DRIVE_DIR`. The shipped model saw every Kaggle dev image, so it is only scored on `A.test` and on B.
Our models are scored on the groups they never trained on (the seed-0 model of each run is used here).
''')
code("""
if SKIP_SHIPPED or not os.path.exists(f"{DRIVE_DIR}/model_ct.pt"):
    print("shipped comparison skipped (SKIP_SHIPPED or no model_ct.pt on Drive)")
else:
    ours = [ms.load_scorer(OUT, f"{r}_s{SEEDS[0]}") for r in RUNS if os.path.exists(f"{OUT}/model_{r}_s{SEEDS[0]}.pt")]
    M, R = ms.compare_to_shipped(srcs, DRIVE_DIR, ours=ours, out_dir=OUT, robust_n=ROBUST_N)
""")

md('''
## 6. How to read it
- **Cross-site rows** (`A2B` on `B.all`, `B2A` on `A.all`) are the point. Compare AUC and `sens` / `spec` with the shipped model on `B.all`
  (AUC ~0.5, sens ~0.2 was the failure). Anything near the shipped numbers means the recipe did not help.
- `sens_at_spec90` picks its threshold on the evaluated set itself (optimistic); `sens` / `spec` / `bal_acc` use the threshold fitted on the
  training sources' own calibration split, which is what you could deploy.
- `AB` rows are valid only on `A.test` / `B.test`; `B.test` is a block-split proxy, expect it to be somewhat optimistic.
- Robustness: macro-F1 per shift (including noise sigma 15 and 25). The earlier collapse was F1 0.26 at sigma 15.
- Slices are labelled per case, so some "malignant" slices show no lesion: the ceiling on B is below 1.0 for any model.
- A better number here is evidence to investigate further, not proof of clinical performance.
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(HERE, "multisource.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out, f"({len(cells)} cells, {os.path.getsize(out) / 1e3:.0f} KB)")
