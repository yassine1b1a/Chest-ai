"""
Builds training/cross_source.ipynb from the real scripts in this folder (same approach as build_embed_notebook.py).
    python training/build_cross_source_notebook.py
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
# Leave-one-source-out: can frozen embeddings be fixed across hospitals?
Earlier result (normal vs malignant on IQ-OTH/NCCD, a different hospital): shipped EfficientNet AUC 0.51; frozen DINOv2 + logistic head AUC 0.80 but
sensitivity 0.99 / specificity 0.20. The class separation partly exists, the **decision threshold and feature statistics do not transfer**.
This notebook tests cheap fixes on **frozen, cached embeddings** (no GPU training):

- A = Kaggle CT (normal vs the 3 cancers merged), B = IQ-OTH/NCCD (normal vs malignant, benign excluded)
- train A -> test B and train B -> test A, with the in-source 5-fold CV and a pooled A+B CV as references
- `baseline` (scaler fitted on the train source) vs `perdomain` (each source z-scored with its OWN statistics, no target labels) vs `coral`
- few-shot threshold recalibration with k = 0, 10, 20, 50 labelled target cases (20 resamples)
- the malignant fraction of each source (prior shift)

**Before you run**: Runtime > T4 GPU (only needed if embeddings are not cached yet). `chest_ai/` on Drive must hold `folds_ct.csv` and
`canary/` with the `iqoth_*` slices + `labels.csv` (created by the embedding notebook, cell 4b). Colab secret `HF_TOKEN` is needed only for MedSigLIP.

**Caveat**: slices of one case are near-copies and IQ-OTH/NCCD has no case ids, so all intervals and in-source CV numbers are optimistic
(effective n is about 110 cases). Research prototype, not a medical device.
""")

code("""
# ============ SETTINGS ============
DRIVE_DIR = "/content/drive/MyDrive/chest_ai"
ENCODERS = ["dinov2", "biomedclip", "medsiglip"]   # unavailable ones are skipped with a message
KSHOTS = (0, 10, 20, 50)
N_RESAMPLES = 20
USE_CORAL = True
FORCE = False             # True: ignore cached results and recompute
""")

code("""
import os, sys, shutil, subprocess, json
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (CPU only: fine if embeddings are cached)")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "open_clip_torch", "transformers>=4.50", "huggingface_hub"], check=True)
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
print("Drive OK ->", DRIVE_DIR, "| files:", sorted(os.listdir(DRIVE_DIR)))
""")

md("## 1. Scripts (identical to the repo's `training/` folder)")
scripts(("audit_and_cv.py", "regroup_hist.py", "train_cv.py", "build_ood.py", "embed_compare.py", "cross_source.py"))

code("""
sys.path.insert(0, "/content/training")
import importlib, train_cv, build_ood, embed_compare, cross_source
for m in (train_cv, build_ood, embed_compare, cross_source): importlib.reload(m)
print("scripts loaded")
""")

md("## 2. Hugging Face access (for MedSigLIP; skipped if absent)")
code("""
from google.colab import userdata
try: HF_TOKEN = userdata.get("HF_TOKEN") or None
except Exception: HF_TOKEN = None
if HF_TOKEN: os.environ["HF_TOKEN"] = HF_TOKEN
print("HF token:", "found" if HF_TOKEN else "none (MedSigLIP will be skipped)")
""")

md("## 3. Check the inputs on Drive")
code("""
import pandas as pd
D = DRIVE_DIR; ct_csv = f"{D}/folds_ct.csv"; CANARY = f"{D}/canary"
assert os.path.exists(ct_csv), "folds_ct.csv missing: run the embedding notebook first"
lab = pd.read_csv(f"{CANARY}/labels.csv") if os.path.exists(f"{CANARY}/labels.csv") else None
assert lab is not None and lab.file.astype(str).str.startswith("iqoth_").any(), "no iqoth_* slices in canary/labels.csv: run cell 4b of the embedding notebook"
print(lab[lab.file.astype(str).str.startswith("iqoth_")].label.value_counts().to_dict())
cached = os.path.exists(f"{D}/emb/dinov2__ct__clean.npy")
print("Kaggle CT embeddings already cached:", cached)
if not cached and not os.path.isdir("/content/data/ct/Data"):
    print("images are needed to compute embeddings: run section 3 of the embedding notebook (Kaggle download) first")
""")

md("## 4. Run the study (resumable; one result file per encoder)")
code("""
rows = cross_source.run_cross_source(DRIVE_DIR, ct_csv, weights_dir=DRIVE_DIR, encoders=ENCODERS, canary_dir=CANARY, token=HF_TOKEN,
                                     force=FORCE, kshots=tuple(KSHOTS), n_resamples=N_RESAMPLES, coral=USE_CORAL)
""")

md('''
## 5. Results
- `transfer A->B` / `B->A`: train on one source, test on the other. Compare `baseline` with `perdomain` (and `coral`).
- `sens90`: sensitivity at 90% specificity (threshold-free in the sense that it is chosen on the target, an upper bound on what a fixed threshold gives).
  If AUC is fine but `bal_acc` at the default threshold is poor, the threshold did not transfer; `perdomain` or a few labelled cases may fix that.
- `in_source` / `pooled`: reference ceiling; optimistic because slices of one case leak between folds.
- few-shot table: balanced accuracy after choosing the threshold on k labelled target cases.
- A malignant fraction that differs between sources (prior shift) moves the optimal threshold even when features are fine.
''')
code("""
table = cross_source.summarize(rows, DRIVE_DIR)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(HERE, "cross_source.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out, f"({len(cells)} cells, {os.path.getsize(out) / 1e3:.0f} KB)")
