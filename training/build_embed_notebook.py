"""
Builds training/embedding_comparison.ipynb from the real scripts in this folder (same approach as build_notebook.py).
    python training/build_embed_notebook.py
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
# Do foundation-model features generalise better? (CT + lung histology)
The shipped EfficientNet learned its two Kaggle datasets and failed on outside CT images. This notebook tests whether **frozen embeddings from
pretrained models** (DINOv2, BiomedCLIP, MedSigLIP) plus a tiny classifier head generalise better. No images are generated or altered for training.

Four measurements per encoder and dataset, with the **same leakage-safe folds and held-out test set** as the shipped model:
1. in-dataset quality (5-fold CV, then the held-out test set)
2. **robustness**: the head is trained on clean images and tested on the *same* held-out test images after realistic shifts
   (brightness/contrast, JPEG, blur, zoom, noise, squashed aspect). Labels stay trustworthy, so this needs no outside data.
3. **your outside images** (`canary/`): the decisive test, compared with the shipped model
4. out-of-distribution guard quality (real vs other modality vs synthetic)

**Before you run** (see the cells below for details)
- Runtime > **T4 GPU**. Only embeddings are computed, so it is light; everything is cached on Drive and resumes after a disconnect.
- Colab secrets: `HF_TOKEN` (needed for MedSigLIP: accept the terms at huggingface.co/google/medsiglip-448 first) and `KAGGLE_API_TOKEN`
  (only if the datasets/folds are not already in your Drive).
- Put outside images with true labels in `MyDrive/chest_ai/canary/` plus `labels.csv` (cell 5). Without them the notebook still runs
  but can only rank by robustness.
- Use the Google account whose Drive already holds `chest_ai/` (folds + `model_*.pt`). If the shipped weights are missing, the
  `shipped` baseline is skipped and the other encoders still run.

Research prototype, public datasets, not a medical device. A better score here is evidence to investigate, not proof of clinical performance.
""")

code("""
# ============ SETTINGS ============
DRIVE_DIR = "/content/drive/MyDrive/chest_ai"
ENCODERS = ["shipped", "dinov2", "biomedclip", "medsiglip"]   # remove names you do not want to run
HIST_MAX_ROWS = 6000      # histology has 15,000 images; a stratified subset keeps the GPU time small (None = all)
PERT_MAX = 500            # held-out test images used per robustness shift
FORCE = False             # True: ignore cached results and recompute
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
os.makedirs(DRIVE_DIR, exist_ok=True)
print("Drive OK ->", DRIVE_DIR, "| files:", sorted(os.listdir(DRIVE_DIR)))
""")

md("## 1. Scripts (identical to the repo's `training/` folder)")
scripts(("audit_and_cv.py", "regroup_hist.py", "train_cv.py", "build_ood.py", "embed_compare.py"))

code("""
sys.path.insert(0, "/content/training")
import importlib, audit_and_cv, regroup_hist, train_cv, build_ood, embed_compare
for m in (audit_and_cv, regroup_hist, train_cv, build_ood, embed_compare): importlib.reload(m)
print("scripts loaded")
""")

md("## 2. Hugging Face access (for MedSigLIP)")
code("""
from google.colab import userdata
try: hf = userdata.get("HF_TOKEN")
except Exception: hf = None
if not hf:
    from getpass import getpass
    hf = getpass("Paste a Hugging Face READ token (blank to skip MedSigLIP): ").strip()
HF_TOKEN = hf or None
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    try:  # model_info() succeeds even for gated repos you were NOT approved for, so test a real file download instead
        from huggingface_hub import hf_hub_download
        hf_hub_download("google/medsiglip-448", "config.json", token=HF_TOKEN)
        print("MedSigLIP access OK (file download worked)")
    except Exception as e:
        print("MedSigLIP NOT accessible:", type(e).__name__)
        print("  1) open huggingface.co/google/medsiglip-448 while logged in as the account that OWNS this token and accept the terms;")
        print("  2) if the token is fine-grained, enable 'Read access to contents of all public gated repos you can access'; then re-run this cell.")
        print("  (the run continues without MedSigLIP)")
else:
    print("No token: MedSigLIP will be skipped.")
""")

md("## 3. Data and folds (skipped when they already exist on Drive)")
code("""
D = DRIVE_DIR
ct_csv, hist_csv0, hist_csv = f"{D}/folds_ct.csv", f"{D}/folds_hist.csv", f"{D}/folds_hist_regrouped.csv"
need = [f for f in (ct_csv, hist_csv) if not os.path.exists(f)]
print("folds on Drive:", "all present" if not need else f"missing {[os.path.basename(f) for f in need]} -> rebuilding")
# the images themselves are always needed (paths in the csv point to /content/data); the Kaggle token is only asked for when a download happens
def ensure_kaggle_token():
    if os.environ.get("KAGGLE_API_TOKEN"): return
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
    ensure_kaggle_token()
    os.makedirs(dest, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", dest, "--unzip"], check=True)

fetch("mohamedhanyyy/chest-ctscan-images", "/content/data/ct", "Data")
fetch("andrewmvd/lung-and-colon-cancer-histopathological-images", "/content/data/hist", "lung_colon_image_set")
if not os.path.exists(ct_csv):
    audit_and_cv.main(["--name", "ct", "--root", "/content/data/ct", "--label_mode", "prefix", "--out", D])
if not os.path.exists(hist_csv):
    if not os.path.exists(hist_csv0): audit_and_cv.main(["--name", "hist", "--root", "/content/data/hist", "--only", "lung", "--out", D])
    regroup_hist.regroup(hist_csv0, out=D, k_per_class=250)
print("folds ready")
""")

md('''
## 4. Your outside images (the decisive test)
Create the folder `MyDrive/chest_ai/canary/`, put the images in it, and write `labels.csv` next to them:
```
file,label,modality
patient1.jpg,adenocarcinoma,ct
slice7.png,normal,ct
patch3.png,squamous_cell_carcinoma,histology
```
- `label` is one of `adenocarcinoma`, `large_cell_carcinoma`, `normal`, `squamous_cell_carcinoma` (histology has no large cell class).
- `modality` is `ct` or `histology`. Only images whose true label you trust. 30 to 50 CT images from sources other than Kaggle is a useful size.
- Images from the **same patient or the same web page** count as one source: do not use many near-copies.
The next cell lists what it finds and writes a blank `labels_TEMPLATE.csv` to fill in.
''')
code("""
CANARY = f"{DRIVE_DIR}/canary"; os.makedirs(CANARY, exist_ok=True)
imgs = sorted(f for f in os.listdir(CANARY) if f.lower().endswith((".png", ".jpg", ".jpeg")))
print(f"{len(imgs)} images in {CANARY}")
if os.path.exists(f"{CANARY}/labels.csv"):
    import pandas as pd
    c = pd.read_csv(f"{CANARY}/labels.csv"); print(c.groupby(["modality", "label"]).size().to_string())
    unlabeled = sorted(set(imgs) - set(c.file)); print("images without a label row:", unlabeled[:10], "..." if len(unlabeled) > 10 else "")
else:
    import pandas as pd
    pd.DataFrame({"file": imgs, "label": "", "modality": ""}).to_csv(f"{CANARY}/labels_TEMPLATE.csv", index=False)
    print("no labels.csv yet: fill in labels_TEMPLATE.csv, save it as labels.csv, and re-run this cell (or continue without the outside-image test).")
""")

md('''
## 4b. Ready-made external CT set: IQ-OTH/NCCD (other hospital, other scanner)
Adds labelled CT slices from a **different hospital and scanner** (Iraq-Oncology Teaching Hospital / National Center for Cancer Diseases,
Siemens SOMATOM) to the outside-image folder: 110 cases, labels `normal`, `benign`, `malignant` (no subtypes), so it is scored as
**normal vs malignant** (sensitivity, specificity, AUC); benign slices are listed but not scored.
Honest limits: slices of one case are near-copies (about 110 independent cases), and labels are per case, so some "malignant" slices show no lesion
and will look like missed cancers. Treat the result as a strong signal, not a precise accuracy. Cite the dataset if you use it
(see the Mendeley Data record "The IQ-OTH/NCCD lung cancer dataset").
Skip this cell if you only want to use your own images.
''')
code("""
EXTERNAL_SLUG = None          # leave None to search Kaggle for "IQ-OTH/NCCD"; or paste the dataset slug, e.g. "owner/dataset-name"
EXTERNAL_PER_CLASS = 150      # normal / malignant slices kept (benign: a third of this); keeps the run light
import random, csv, glob
random.seed(0)
slug = EXTERNAL_SLUG
if not slug:
    ensure_kaggle_token()
    r = subprocess.run(["kaggle", "datasets", "list", "-s", "IQ-OTH/NCCD", "--csv"], capture_output=True, text=True)
    cands = [l.split(",")[0] for l in r.stdout.splitlines()[1:] if "iqoth" in l.lower() or "nccd" in l.lower()]
    print("Kaggle candidates:", cands[:6] or r.stdout[:300] or r.stderr[:300])
    slug = cands[0] if cands else None
if not slug:
    print("No dataset found: set EXTERNAL_SLUG yourself (search kaggle.com for IQ-OTH/NCCD) and re-run.")
else:
    ensure_kaggle_token(); dest = "/content/data/iqoth"
    if not os.path.isdir(dest) or not os.listdir(dest):
        os.makedirs(dest, exist_ok=True)
        subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", dest, "--unzip"], check=True)
    groups = {"normal": [], "malignant": [], "benign": []}
    for pth in glob.glob(dest + "/**/*", recursive=True):
        if not pth.lower().endswith((".jpg", ".jpeg", ".png")): continue
        folder = os.path.basename(os.path.dirname(pth)).lower()
        key = "normal" if "normal" in folder else "malignant" if "malig" in folder else "benign" if ("beng" in folder or "benig" in folder) else None
        if key: groups[key].append(pth)
    print({k: len(v) for k, v in groups.items()}, "slices found")
    CANARY = f"{DRIVE_DIR}/canary"; os.makedirs(CANARY, exist_ok=True)
    import pandas as pd
    old = pd.read_csv(f"{CANARY}/labels.csv") if os.path.exists(f"{CANARY}/labels.csv") else pd.DataFrame(columns=["file", "label", "modality"])
    old = old[~old.file.astype(str).str.startswith("iqoth_")]           # re-running replaces the previous sample
    rows = []
    for key, paths in groups.items():
        paths = sorted(paths); random.shuffle(paths)
        for i, pth in enumerate(paths[: EXTERNAL_PER_CLASS if key != "benign" else EXTERNAL_PER_CLASS // 3]):
            name = f"iqoth_{key}_{i}{os.path.splitext(pth)[1].lower()}"; shutil.copy(pth, f"{CANARY}/{name}")
            rows.append({"file": name, "label": key, "modality": "ct"})
    pd.concat([old, pd.DataFrame(rows)]).to_csv(f"{CANARY}/labels.csv", index=False)
    print(f"added {len(rows)} external CT slices to {CANARY}/labels.csv:", pd.DataFrame(rows).label.value_counts().to_dict())
""")

md("## 5. Run the comparison (resumable; each finished encoder/dataset is cached)")
code("""
results = embed_compare.run_comparison(DRIVE_DIR, ct_csv, hist_csv, weights_dir=DRIVE_DIR, encoders=ENCODERS,
                                       hist_max_rows=HIST_MAX_ROWS, pert_max=PERT_MAX, canary_dir=CANARY, token=HF_TOKEN, force=FORCE)
""")

md('''
## 6. Results
**How to read it**
- `shipped`: its in-dataset numbers are optimistic (it trained on all dev images); compare it on the **shift** and **outside-image** columns.
- `robust_worst_f1` / `robust_mean_f1`: F1 on held-out test images after realistic shifts (head trained on clean images). Higher and flatter is better.
- `canary_sens` / `canary_spec` / `canary_bal_acc` / `canary_auc`: normal vs malignant on outside images (sensitivity = cancers caught,
  specificity = normals cleared). **This is the number that matters most.** For the shipped model compare it with how well it does inside the
  Kaggle set (about 0.99); a big drop IS the generalisation gap. `canary_f1`/`canary_acc` are the same for subtype labels you supply yourself.
- With few images (or ~110 cases) treat small differences as noise.
- `ood_auc_*`: how well a kNN distance separates real test images from the other modality / synthetic images (1.0 = perfect).
- The ranking is advice, not a switch: it never changes the deployed model.
''')
code("""
table = embed_compare.summarize(results, DRIVE_DIR)
""")
code("""
# which outside images does each encoder get right? (rows = your images, columns = each encoder's prediction)
ct = embed_compare.canary_table(DRIVE_DIR)
import pandas as pd; pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
print(ct.to_string() if ct is not None else "no outside-image results (no canary/labels.csv)")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(HERE, "embedding_comparison.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out, f"({len(cells)} cells, {os.path.getsize(out) / 1e3:.0f} KB)")
