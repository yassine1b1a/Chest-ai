"""
Builds training/dino_subtype.ipynb from the real scripts in this folder (same approach as the other notebooks).
    python training/build_dino_subtype_notebook.py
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
# CT cancer-subtype hint: adenocarcinoma / large cell / squamous (frozen DINOv2 + linear head)
The CT detector (`dino_final.ipynb`) only says malignant vs normal. The product must report all classes, so this notebook trains a **subtype head** that sits BEHIND the detector:
it is only consulted when the detector flags a slice, and it only chooses among the three cancer types. It reuses the cached DINOv2 embeddings, so no GPU work is needed when
`emb/dinov2__ct__clean.npy` already exists on Drive (only a small logistic regression is fitted).

## Honest scope (read before looking at any number)
* **The subtype can only be checked inside the Kaggle CT dataset.** No outside-hospital data with subtype labels exists in this project (IQ-OTH/NCCD is normal / benign / malignant),
  so accuracy on other scans is **unknown and may be near chance**. The detector's cross-hospital evidence does not extend to this head.
* **The Kaggle set has no patient ids.** Folds are grouped by near-duplicate clusters (`folds_ct.csv`), which is better than random but not patient-level: every score here is **optimistic**.
* **The temperature** is fitted on out-of-fold in-dataset predictions only; the probabilities are not calibrated for any other source.
* This is **never a diagnosis**. Histology gives the tumor type; the head is at most a hint shown behind the detector. Research prototype, not a medical device.

**Before you run:** `chest_ai/` on Drive needs `folds_ct.csv` (columns `path,label,role,fold_seed0`); the cached embeddings from `dino_final.ipynb` / `cross_source.ipynb` make this fast.
Without the cache, the Kaggle CT images and a GPU are needed (they are then computed once and cached). No Hugging Face token is needed for the cached path.
""")

code("""
# ============ SETTINGS ============
DRIVE_DIR = "/content/drive/MyDrive/chest_ai"
C = 1.0            # inverse L2 strength of the logistic head (kept fixed: with a few hundred correlated slices, tuning it would only overfit the evaluation)
N_SHUFFLES = 5     # label-shuffle sanity probe repetitions
""")

code("""
import os, sys, shutil, subprocess, json
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (fine when the embeddings are cached on Drive)")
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
print({f: os.path.exists(f"{D}/{f}") for f in ["folds_ct.csv", "emb/dinov2__ct__clean.npy"]})
""")

md("## 1. Scripts (identical to the repo's `training/` folder)")
scripts(("audit_and_cv.py", "regroup_hist.py", "train_cv.py", "build_ood.py", "embed_compare.py", "cross_source.py", "dino_final.py", "dino_subtype.py"))

code("""
sys.path.insert(0, "/content/training")
import importlib, numpy as np, pandas as pd
import embed_compare as ec, dino_subtype as ds
for m in (ec, ds): importlib.reload(m)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("scripts loaded")
""")

md("## 2. Embeddings and labels (cached on Drive; only computed when missing) - cancer rows only")
code("""
ct_csv = f"{D}/folds_ct.csv"
df = pd.read_csv(ct_csv)
need = {"path", "label", "role", "fold_seed0"}; assert need <= set(df.columns), f"folds_ct.csv is missing columns {need - set(df.columns)}"
if not os.path.exists(f"{D}/emb/dinov2__ct__clean.npy") and not os.path.isdir("/content/data/ct/Data"):      # Kaggle images only needed if the cache is missing
    from google.colab import userdata
    try: tok = userdata.get("KAGGLE_API_TOKEN")
    except Exception: tok = None
    if not tok:
        from getpass import getpass
        tok = getpass("Paste your Kaggle API token (used for this session only): ")
    os.environ["KAGGLE_API_TOKEN"] = tok.strip(); os.makedirs("/content/data/ct", exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", "mohamedhanyyy/chest-ctscan-images", "-p", "/content/data/ct", "--unzip"], check=True)
paths = df.path.tolist()
enc = ec.load_encoder("dinov2", "ct", D, None)      # loads the frozen encoder (as the other notebooks do); cached_embed then reuses the saved array and runs it only for missing images
E_all = ec.cached_embed(D, enc, "ct", "clean", paths)
y_all = ds.class_index([ec.canon(l) for l in df.label])
cancer = y_all >= 0
E, y = E_all[cancer], y_all[cancer]
role = df.role.values[cancer]; folds = df.fold_seed0.values[cancer].astype(int); test_mask = role == "test"
print(f"embeddings {E_all.shape} | cancer rows kept: {cancer.sum()} of {len(df)} (normal rows dropped: {(~cancer).sum()})")
tab = pd.crosstab(pd.Series(np.array(ds.CLASSES)[y], name="class"), pd.Series(np.where(test_mask, "test", "dev"), name="role")); print(tab.to_string())
assert (folds[~test_mask] >= 0).all(), "dev rows must carry a fold id 0-4"
assert len(set(y[~test_mask])) == 3 and len(set(y[test_mask])) == 3, "every class must appear in dev and in test"
""")

md("""
## 3. Evidence inside the dataset: group-aware CV, temperature, held-out test
`evaluate()` runs 5-fold CV over the near-duplicate-grouped folds on the dev rows, fits the temperature on those out-of-fold logits, then scores the held-out test rows with a model fitted on dev only.
""")
code("""
R = ds.evaluate(E, y, folds, test_mask, C)
def show(name, r):
    print(f"\\n== {name}: n={r['n']}  macro-F1={r['macro_f1']:.3f}  accuracy={r['acc']:.3f}  majority-class baseline={r['majority_baseline']:.3f}")
    print(pd.DataFrame(r["per_class"]).T.round(3).to_string())
    print("confusion (rows = true, cols = predicted; order:", ", ".join(ds.CLASSES) + ")"); print(pd.DataFrame(r["confusion"], index=ds.CLASSES, columns=ds.CLASSES).to_string())
show("group-aware CV (dev rows, out-of-fold)", R["cv"])
print(f"\\ntemperature T = {R['temperature']:.3f} | ECE raw = {R['cv']['ece_raw']:.3f} -> after temperature = {R['cv']['ece_scaled']:.3f} (in-dataset, optimistic)")
show("held-out test rows (model fitted on dev only)", R["held_out_test"]); print(f"held-out test ECE after temperature = {R['held_out_test']['ece_scaled']:.3f}")
""")

md("""
## 3b. The generalisation curve: how the score decays when held-out slices are LESS like the training slices
The Kaggle set has no patient ids, so the folds above can still contain near-copies of the training slices and look good. Here held-out groups are built from **embedding similarity**:
slices whose cosine similarity is >= the threshold are kept together in one fold, so a lower threshold means held-out slices have fewer look-alikes in training.
A local test of a first (provisional) head showed exactly the failure this exposes: large cell recall ~78% at 0.95 but ~6% at 0.90, where it defaulted to the biggest class (adenocarcinoma),
and accuracy fell below the always-guess-adenocarcinoma baseline. **A head that only survives at the loose end has memorised look-alikes; it will not work on a new scanner or patient.**
""")
code("""
curve = ds.similarity_curve(E, y, C=C)
print(f"{'similarity':>10s} {'groups':>7s} {'macro-F1':>9s} {'acc':>6s} {'majority':>9s}   recall: " + " / ".join(c.split('_')[0] for c in ds.CLASSES) + "     T")
for r in curve:
    if r["skipped"]: print(f"{r['threshold']:10.2f} {r['groups']:7d}   (this split is impossible: a training fold would lose a class)"); continue
    rc = r["recall"]; print(f"{r['threshold']:10.2f} {r['groups']:7d} {r['macro_f1']:9.3f} {r['acc']:6.3f} {r['majority_baseline']:9.3f}      " + " / ".join(f"{rc[c]:.2f}" for c in ds.CLASSES) + f"   {r['temperature']:.2f}")
ok = [r for r in curve if not r["skipped"]]; strict = ok[-1] if ok else None
if strict: print(f"\\nstrictest feasible level: similarity >= {strict['threshold']} ({strict['groups']} groups): macro-F1 {strict['macro_f1']:.3f}, accuracy {strict['acc']:.3f} vs majority baseline {strict['majority_baseline']:.3f}")
else: print("\\nno feasible similarity split: do not trust this head")
""")

md("""
## 4. What these numbers do NOT mean
* They do **not** say the head works on another hospital, scanner or patient population: it was never tested there and nothing in this project can test it.
* Slices of one patient are near-copies and there are no patient ids, so CV folds can still share patients: scores are **optimistic**. The held-out test rows come from the same dataset and may share patients with dev rows too.
* Subtype is decided by histology. Even a high in-dataset score would not make this a diagnosis; it can only be shown as a hint, behind the detector, with the caveat attached.
* Probabilities are calibrated (temperature) against in-dataset out-of-fold predictions only.

**Sanity probe (cheap shortcut/leak check):** the same group-aware CV with the labels shuffled among dev rows. A leak (labels reachable through the folds or features) would show up as a macro-F1 far above chance (~0.33).
A clean result does NOT prove the real score is free of shortcuts such as scanner or acquisition artefacts that track the label inside Kaggle; it only rules out a mechanical leak in this pipeline.
""")
code("""
dev = ~test_mask; rng = np.random.RandomState(0); shuf = []
for i in range(N_SHUFFLES):
    ys = rng.permutation(y[dev]); oof = ds.oof_logits(E[dev], ys, folds[dev], C)
    shuf.append(ds.report(ys, np.exp(oof - oof.max(1, keepdims=True)) / np.exp(oof - oof.max(1, keepdims=True)).sum(1, keepdims=True))["macro_f1"])
shuf = np.array(shuf); real = R["cv"]["macro_f1"]
print(f"shuffled-label CV macro-F1: mean {shuf.mean():.3f}  (min {shuf.min():.3f}, max {shuf.max():.3f}; chance for 3 classes ~0.33)  vs real {real:.3f}")
if shuf.max() > 0.45: print("WARNING: shuffled labels score well above chance: look for a leak before trusting anything here.")
else: print("shuffled labels sit near chance: no mechanical leak seen (shortcut features inside Kaggle are NOT ruled out).")
""")

md("## 5. Final fit on ALL cancer rows and export (temperature from the STRICTEST feasible similarity split, so probabilities are not overconfident)")
code("""
T_strict = float(strict["temperature"]) if strict else float(R["temperature"])
final = ds.fit_subtype(E, y, C); final.temperature = max(float(R["temperature"]), T_strict)
print(f"temperature used: {final.temperature:.2f} (dataset-grouped CV gave {R['temperature']:.2f}, strictest similarity split gave {T_strict:.2f}; the larger one is used)")
meta = dict(provisional=False, trained_on=f"Kaggle CT cancer slices only: {len(y)} images ({', '.join(f'{c}={int((y == i).sum())}' for i, c in enumerate(ds.CLASSES))}); normal rows excluded; dev+test rows all used for this final fit",
            C=C, cv=R["cv"], held_out_test=R["held_out_test"], similarity_curve=curve, shuffled_label_cv_macro_f1=dict(mean=float(shuf.mean()), min=float(shuf.min()), max=float(shuf.max())),
            n_rows=int(len(y)), note="The final model was fitted on all rows, so the cv / held_out_test numbers describe the procedure (fitted without those rows), not this exact file.")
OUT = f"{D}/dino_subtype_export"
ds.export(OUT, final, meta)
m2, j2 = ds.load_export(OUT)
assert np.allclose(m2.proba(E), final.proba(E)), "export does not reproduce the notebook probabilities"
assert j2["provisional"] is False and j2["classes"] == list(ds.CLASSES)
print("exported to", OUT, sorted(os.listdir(OUT))); print("export check OK: the saved head reproduces the notebook probabilities on all", len(y), "cancer rows")
""")

md("## 6. Gates (proposals, not standards)")
code("""
cvr, tr = R["cv"], R["held_out_test"]
gates = [
    ("CV macro-F1 >= 0.80", cvr["macro_f1"] >= 0.80),
    ("every class recall >= 0.60 on the held-out test", all(v["recall"] >= 0.60 for v in tr["per_class"].values())),
    ("similarity >= 0.92 grouping: macro-F1 >= 0.60 (look-alikes removed: the check that exposed the provisional head)", any(r["threshold"] == 0.92 and not r["skipped"] and r["macro_f1"] >= 0.60 for r in curve)),
    ("strictest feasible similarity split still beats the always-guess-the-biggest-class accuracy", bool(strict) and strict["acc"] > strict["majority_baseline"]),
    ("temperature used in (0.3, 8)", 0.3 < final.temperature < 8),
    ("shuffled-label CV macro-F1 stays <= 0.45 (no mechanical leak)", shuf.max() <= 0.45),
]
for name, ok in gates: print(("  PASS  " if ok else "  FAIL  ") + name)
print("\\nThese thresholds are proposals. Passing means 'usable as a hint behind the detector', never 'validated': nothing here was checked outside the Kaggle dataset.")
json.dump(dict(meta, gates={n: bool(o) for n, o in gates}), open(f"{D}/dino_subtype_metrics.json", "w"), indent=2, default=float)
""")

code("""
# Optional: download the export (small) to your computer
import zipfile
from google.colab import files
z = "/content/dino_subtype_export.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in os.listdir(OUT): zf.write(f"{OUT}/{f}", f)
files.download(z)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(HERE, "dino_subtype.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out, f"({len(cells)} cells, {os.path.getsize(out) / 1e3:.0f} KB)")
