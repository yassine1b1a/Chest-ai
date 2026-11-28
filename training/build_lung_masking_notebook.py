"""
Builds training/lung_masking.ipynb from the real scripts in this folder (same approach as build_embed_notebook.py).
    python training/build_lung_masking_notebook.py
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
# What does the CT model look at, and does removing the surroundings help?
A local probe on the shipped CT model (Kaggle images) showed:

| the model sees | accuracy |
|---|---|
| whole image | 100% |
| everything OUTSIDE the patient removed | 98.7% |
| ONLY what is outside the patient (table, background, text, framing) | 14.6% (below chance) |

So the surroundings are **not** the shortcut on Kaggle data, and masking them is unlikely to fix the outside-hospital failure. This notebook checks that
on the data that matters and tests the remaining ideas:

1. **Mask quality** (cell 5): a contact sheet of the body outline (blue) and the lung hull (red). LOOK at it. The default region is the *body outline*, which can never
   cut a tumor. The lung hull is darkness-based and can cut a big bright mass (seen on real slices), so it is only used to measure.
2. **Probes on both sources** (cell 6): the shipped model on the held-out Kaggle test images AND on the outside-hospital slices (IQ-OTH/NCCD, normal vs malignant).
   The question: on the outside hospital, which part of the image drives its (wrong) answers?
3. **Frozen-encoder transfer with and without masking** (cells 7-8): does normalising what is in the frame (body mask / body crop) improve train-on-A/test-on-B AUC?

**Before you run:** `chest_ai/` on Drive must hold `folds_ct.csv`, `model_ct.pt`, `labels_ct.json` and `canary/` with the `iqoth_*` slices + `labels.csv`
(created by the embedding notebook, cell 4b). T4 GPU recommended; MedSigLIP needs the `HF_TOKEN` Colab secret and accepted terms. Everything is cached on Drive.

Masking is deterministic pre-processing (pixels outside the region set to 0, nothing generated). Any pre-processing becomes part of the system that must be validated.
Research prototype, not a medical device.
""")

code("""
# ============ SETTINGS ============
DRIVE_DIR = "/content/drive/MyDrive/chest_ai"
MODES = ("body_mask", "body_crop")          # variants written for the transfer test; add "thorax_mask" to compare the RISKY lung hull
ENCODERS = ["dinov2", "biomedclip", "medsiglip"]
QC_TILES = 20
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
need = ["folds_ct.csv", "model_ct.pt", "labels_ct.json", "canary/labels.csv"]
print({f: os.path.exists(f"{D}/{f}") for f in need})
""")

md("## 1. Scripts (identical to the repo's `training/` folder)")
scripts(("audit_and_cv.py", "regroup_hist.py", "train_cv.py", "build_ood.py", "embed_compare.py", "cross_source.py", "lung_mask.py", "shortcut_probe.py"))

code("""
sys.path.insert(0, "/content/training")
import importlib, numpy as np, pandas as pd
import train_cv, embed_compare, cross_source, lung_mask, shortcut_probe
for m in (train_cv, embed_compare, cross_source, lung_mask, shortcut_probe): importlib.reload(m)
from PIL import Image
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("scripts loaded")
""")

md("## 2. Kaggle images (needed because `folds_ct.csv` points at /content/data)")
code("""
def ensure_kaggle_token():
    if os.environ.get("KAGGLE_API_TOKEN"): return
    from google.colab import userdata
    try: tok = userdata.get("KAGGLE_API_TOKEN")
    except Exception: tok = None
    if not tok:
        from getpass import getpass
        tok = getpass("Paste your Kaggle API token (used for this session only): ")
    os.environ["KAGGLE_API_TOKEN"] = tok.strip()

if not os.path.isdir("/content/data/ct/Data"):
    ensure_kaggle_token(); os.makedirs("/content/data/ct", exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", "mohamedhanyyy/chest-ctscan-images", "-p", "/content/data/ct", "--unzip"], check=True)
ct_csv = f"{D}/folds_ct.csv"; CANARY = f"{D}/canary"
df = pd.read_csv(ct_csv); print(len(df), "Kaggle CT rows | roles:", df.role.value_counts().to_dict(), "| missing files:", int((~df.path.map(os.path.exists)).sum()))
lab = pd.read_csv(f"{CANARY}/labels.csv"); iq = lab[lab.file.astype(str).str.startswith("iqoth_") & (lab.modality == "ct")]
print(len(iq), "outside-hospital slices:", iq.label.value_counts().to_dict())
""")

md("## 3. Mask quality: LOOK at these sheets before trusting anything below")
code("""
from IPython.display import display
os.makedirs(f"{D}/lung_masked", exist_ok=True)
kag = df.path.tolist(); out = [lung_mask.qc_montage(kag, f"{D}/lung_masked/qc_kaggle.png", n=QC_TILES, seed=1, cols=5, tile=200)]
out.append(lung_mask.qc_montage([f"{CANARY}/{f}" for f in iq.file], f"{D}/lung_masked/qc_iqoth.png", n=QC_TILES, seed=1, cols=5, tile=200))
for p, name in zip(out, ("Kaggle CT", "IQ-OTH/NCCD (outside hospital)")):
    print(name, "-> BLUE = body region (default, safe), RED = lung hull (can cut big masses). border green = both ok, orange = body only, red = failed")
    display(Image.open(p))
for name, paths in (("Kaggle CT", kag), ("IQ-OTH/NCCD", [f"{CANARY}/{f}" for f in iq.file])):
    ok = [lung_mask.segment(Image.open(p))[1] for p in paths]
    print(f"{name}: body mask ok {np.mean([o['ok'] for o in ok]):.1%} | lung hull ok {np.mean([o['thorax_ok'] for o in ok]):.1%} | reasons {pd.Series([o['reason'] or 'ok' for o in ok]).value_counts().to_dict()}")
""")

md("""
## 4. Probes on the SHIPPED model
`original` is the reference. `body_inside` removes everything outside the patient, `body_outside` shows ONLY what is outside. A model that reads the disease keeps
working on `body_inside` and drops to chance on `body_outside`. `shuffled` / `blurred` show whether it needs global shape or fine texture.
For the outside hospital the task is binary (malignant vs normal): the 4-class output is collapsed to "not normal" = malignant.
""")
code("""
meta = json.load(open(f"{D}/labels_ct.json")); classes = meta["classes"]; normal_idx = [i for i, c in enumerate(classes) if embed_compare.canon(c) == "normal"][0]
model = train_cv.make_model(len(classes), "efficientnet_b0")
model.load_state_dict(torch.load(f"{D}/model_ct.pt", map_location=train_cv.DEV, weights_only=True), strict=True); model.eval()

@torch.inference_mode()
def predict4(ims):
    X = np.stack([np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR)) for im in ims])
    return model(train_cv.prep(X, False)).argmax(1).cpu().numpy()

cmap = {c: i for i, c in enumerate(classes)}
test = df[df.role == "test"]; dev = df[df.role == "dev"].sample(134, random_state=0)
for name, d in (("Kaggle HELD-OUT test (unseen by the model)", test), ("Kaggle dev sample (seen in training)", dev)):
    t, info = shortcut_probe.run(predict4, d.path.tolist(), d.label.map(cmap).values, len(classes)); shortcut_probe.print_table(t, info, "- " + name)
""")
code("""
keep = iq[iq.label.isin(["normal", "malignant"])]
predbin = lambda ims: (predict4(ims) != normal_idx).astype(int)
t, info = shortcut_probe.run(predbin, [f"{CANARY}/{f}" for f in keep.file], (keep.label == "malignant").astype(int).values, 2)
shortcut_probe.print_table(t, info, "- OUTSIDE hospital (IQ-OTH/NCCD), shipped model, class 0 = normal, class 1 = malignant")
print("Read recall_1 (cancers caught) and predicted_mix. If body_inside behaves like original and body_outside like chance, the surroundings are not the problem there either.")
""")

md("""
## 5. Does masking help frozen encoders cross hospitals?
Writes masked copies of both sources and re-runs the cross-source study (train on one source, test on the other) for each variant. Each variant uses its own embedding cache.
Compare the AUC column across variants: a gain of ~0.03 or less is within noise with ~110 cases.
""")
code("""
variants = {"original": (ct_csv, CANARY, D)}
masked_csv, rep = lung_mask.mask_dataset(ct_csv, f"{D}/lung_masked/kaggle", modes=MODES)
masked_can, rep2 = lung_mask.mask_canary(CANARY, f"{D}/lung_masked/iqoth", modes=MODES)
print("failure rates (the original pixels are kept when a mask fails):", rep["failure_rate"], rep2["failure_rate"])
for m in MODES: variants[m] = (masked_csv[m], masked_can[m], f"{D}/lung_masked/emb_{m}")
""")
code("""
HF_TOKEN = None
try:
    from google.colab import userdata; HF_TOKEN = userdata.get("HF_TOKEN")
except Exception: pass
rows_all = []
for name, (csv_, can_, drive_) in variants.items():
    os.makedirs(drive_, exist_ok=True)
    print(f"\\n########## variant: {name} ##########")
    r = cross_source.run_cross_source(drive_, csv_, weights_dir=D, encoders=ENCODERS, canary_dir=can_, token=HF_TOKEN)
    for x in r: x["variant"] = name
    rows_all += r
""")
code("""
res = pd.DataFrame(rows_all); t = res[(res.kind == "transfer") & res.method.isin(["baseline", "perdomain"])]
print("AUC (malignant vs normal), train on one source and test on the OTHER; 0.5 = chance")
print(t.pivot_table(index=["encoder", "setting", "method"], columns="variant", values="auc").round(3).to_string())
print("\\nbalanced accuracy at the default threshold")
print(t.pivot_table(index=["encoder", "setting", "method"], columns="variant", values="bal_acc").round(3).to_string())
res.to_csv(f"{D}/lung_masking_results.csv", index=False)
print("\\nsaved", f"{D}/lung_masking_results.csv", "| differences of ~0.03 AUC are noise with ~110 cases; slices of one case are near-copies, so every interval is optimistic")
""")

md('''
## 6. How to read the result
- **Probes (cell 4):** the shipped model should lose little on `body_inside` and be near chance on `body_outside` (it was on Kaggle). If the OUTSIDE-hospital table
  shows the same, masking the surroundings cannot explain or fix the failure: look inside the patient (scanner appearance, body habitus, label noise), not at the frame.
- **Transfer (cell 5):** if `body_mask` / `body_crop` do not raise the A->B AUC clearly above `original`, drop the idea. If they do, the next step is training with the same
  pre-processing in `multisource.ipynb` and re-checking on a source that was never used for training.
- **Never** use the lung-hull variant in a product: it was observed to cut through large masses.
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(HERE, "lung_masking.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out, f"({len(cells)} cells, {os.path.getsize(out) / 1e3:.0f} KB)")
