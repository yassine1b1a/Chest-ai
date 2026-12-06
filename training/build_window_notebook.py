"""
Builds training/window_robust.ipynb from the real scripts in this folder (same approach as the other notebooks).
    python training/build_window_notebook.py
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
# Window-robust CT detector (frozen DINOv2 + linear head)
**Problem (2026-12 experiment on Lung-PET-CT-Dx):** the shipped head flagged ~80% of tumor-FREE slices at lung windows and almost nothing at mediastinal windows
(AUC 0.41-0.48 for tumor vs tumor-free). Its output depended on the CT window, not on the tumor. A head trained on several real windows reached AUC ~0.80 at every window.

**This notebook** trains the candidate that combines everything we have and judges it honestly:
- **H0** Kaggle only (the shipped recipe) - **H1** Kaggle + real multi-window TCIA slices - **H2** H1 + Kaggle re-rendered at the 8 windows (simulated).
- Patient-grouped 5-fold CV over the 25 TCIA patients (Kaggle always in training), including three windows **never used for fitting**.
- **IQ-OTH/NCCD is never fitted**: it stays the outside check, clean and under simulated windows.
- Gates, an out-of-distribution guard that knows all three sources, and the export (`dino_head_ct.npz/.json`), same format the backend already loads.

**Before you run** (one-off, on your PC): `python training/tcia_window_set.py render|embed|pack` produces `window_set.npz` (embeddings only). Upload it to Drive as `chest_ai/window_set/window_set.npz`.
`chest_ai/` also needs what `dino_final.ipynb` needs (`folds_ct.csv`, `canary/` with the `iqoth_*` slices, cached embeddings). T4 GPU recommended.

**Honest limits:** 25 TCIA patients (5 large cell); the "tumor-free" negatives come from patients who have cancer (not true normals); windows are our choice; the Kaggle files' real window is unknown
(the simulation assumes lung -600/1500); ~110 independent cases in IQ-OTH/NCCD. Research prototype, never a clinical claim.
""")

code("""
# ============ SETTINGS ============
DRIVE_DIR = "/content/drive/MyDrive/chest_ai"
WINDOW_SET = f"{DRIVE_DIR}/window_set/window_set.npz"
C = 1.0                      # kept fixed: with 25 patients, tuning it would only overfit the evaluation
FINAL_MODE = "H2"            # which head to export: "H1" or "H2" (decide from section 4, NOT from section 5)
GUARD_PERCENTILE = 99.0
""")

code("""
import os, sys, shutil, subprocess, json
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (CPU only: slow)")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle", "open_clip_torch", "transformers>=4.50", "huggingface_hub"], check=True)
""")

code("""
from google.colab import drive
p = "/content/drive"
if os.path.exists(p) and not os.path.ismount(p):
    left = [f for _, _, fs in os.walk(p) for f in fs]
    if not left: shutil.rmtree(p)
drive.mount(p)
assert os.path.ismount(p), "Drive is not mounted: approve the permission dialog and re-run this cell"
D = DRIVE_DIR; assert os.path.isdir(D), "chest_ai/ folder not found on this Drive"
assert os.path.exists(WINDOW_SET), "window_set.npz not found: run training/tcia_window_set.py (render, embed, pack) on your PC and upload it"
print({f: os.path.exists(f"{D}/{f}") for f in ["folds_ct.csv", "canary/labels.csv", "emb/dinov2__ct__clean.npy", "emb/dinov2__iqoth__clean.npy"]})
""")

md("## 1. Scripts (identical to the repo's `training/` folder)")
scripts(("audit_and_cv.py", "regroup_hist.py", "train_cv.py", "build_ood.py", "embed_compare.py", "cross_source.py", "dino_final.py", "window_robust.py"))

code("""
sys.path.insert(0, "/content/training")
import importlib, numpy as np, pandas as pd
import train_cv, embed_compare as ec, cross_source as cs, dino_final as df_, window_robust as wr
for m in (train_cv, ec, cs, df_, wr): importlib.reload(m)
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40)
print("scripts loaded")
""")

md("## 2. Data: Kaggle (A), IQ-OTH/NCCD (B, outside only), TCIA multi-window (W)")
code("""
ct_csv, CANARY = f"{D}/folds_ct.csv", f"{D}/canary"
S = cs.load_sources(D, ct_csv, CANARY); pathsA, yA = S["A"]; pathsB, labB = S["B"]
if not all(os.path.exists(p) for p in pathsA[:50] + pathsA[-50:]):      # the cached embeddings are not enough here: the simulated windows re-read the Kaggle IMAGES
    from google.colab import userdata
    try: tok = userdata.get("KAGGLE_API_TOKEN")
    except Exception: tok = None
    if not tok:
        from getpass import getpass
        tok = getpass("Paste your Kaggle API token (used for this session only): ")
    os.environ["KAGGLE_API_TOKEN"] = tok.strip(); os.makedirs("/content/data/ct", exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", "mohamedhanyyy/chest-ctscan-images", "-p", "/content/data/ct", "--unzip"], check=True)
missing = [p for p in pathsA if not os.path.exists(p)]
assert not missing, f"{len(missing)} Kaggle images still missing after the download, e.g. {missing[:2]}"
enc = ec.load_encoder("dinov2", "ct", D, None)
EA = ec.cached_embed(D, enc, "ct", "clean", pathsA); EBall = ec.cached_embed(D, enc, "iqoth", "clean", pathsB)
keep = np.isin(labB, ["normal", "malignant"]); EB = EBall[keep]; yB = (labB[keep] == "malignant").astype(int); pathsB_scored = [p for p, k in zip(pathsB, keep) if k]
W = wr.load_window_set(WINDOW_SET)
print(f"A Kaggle: {len(yA)} images (malignant {yA.mean():.1%}) | B IQ-OTH/NCCD: {len(yB)} scored slices | "
      f"W TCIA: {W['y'].sum()} tumor + {(1 - W['y']).sum()} tumor-free slices, {len(set(W['patient']))} patients, windows {W['wins']}")
assert set(W["wins"]) == set(wr.WINDOWS), "window_set.npz was built with other windows than window_robust.WINDOWS"
""")

code("""
# Kaggle (A) and IQ-OTH/NCCD (B) re-rendered at every window (SIMULATED from the assumed lung window -600/1500). Cached on Drive.
EA_win = {w: ec.cached_embed(D, enc, "ct", f"winsim {w}", pathsA, tf=wr.simulate_window(v)) for w, v in wr.WINDOWS.items()}
EB_win = {w: ec.cached_embed(D, enc, "iqoth", f"winsim {w}", pathsB_scored, tf=wr.simulate_window(v)) for w, v in wr.WINDOWS.items()}
synthA = (np.vstack([EA_win[w] for w in wr.WINDOWS if w not in wr.HELD_OUT]), np.tile(yA, len(wr.WINDOWS) - len(wr.HELD_OUT)))
print("simulated windows embedded:", list(wr.WINDOWS))
""")

md("## 3. Sanity: the SHIPPED export on the same TCIA data (should reproduce the 2026-12 finding)")
code("""
shipped_dir = f"{D}/dino_ct_export"
if os.path.exists(f"{shipped_dir}/dino_head_ct.npz"):
    hs, _ = df_.load_export(shipped_dir)
    Ss = {w: hs.score(W["E"][i]) for i, w in enumerate(W["wins"])}
    print(wr.metrics_by_window(W, Ss).round(2).to_string(index=False))
else:
    print("no shipped export on Drive (dino_ct_export/): skipped")
""")

md("## 4. Patient-grouped CV on TCIA: H0 vs H1 vs H2 (decide the head from THIS table)")
code("""
kag = dict(clean=(EA, yA), synth=synthA)
CV = {m: wr.cv_tcia(W, kag, m, C) for m in ("H0", "H1", "H2")}
TAB = {m: wr.metrics_by_window(W, CV[m]) for m in CV}
for m in TAB:
    print(f"\\n=== {m} ===  (held_out=True: window never used for fitting)")
    print(TAB[m].round(2).to_string(index=False))
print("\\nspread of sensitivity across windows:", {m: round(float(TAB[m].sens.max() - TAB[m].sens.min()), 3) for m in TAB})
""")

md("## 5. Outside check on IQ-OTH/NCCD (never fitted), clean and under simulated windows")
code("""
heads = {"H0": wr.fit_mixture((EA, yA), None, C),
         "H1": wr.fit_mixture((EA, yA), wr.stack_windows(W, W["wins"])[:2], C),
         "H2": wr.fit_mixture((np.vstack([EA, synthA[0]]), np.r_[yA, synthA[1]]), wr.stack_windows(W, W["wins"])[:2], C)}
OUT = {m: wr.eval_outside(h, EB, yB, EB_win) for m, h in heads.items()}
rows = [dict(head=m, auc=o["auc"], sens=o["sens"], spec=o["spec"], worst_window_auc=min(o["auc_by_window"].values())) for m, o in OUT.items()]
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\\nIQ-OTH/NCCD AUC by simulated window:"); print(pd.DataFrame({m: o["auc_by_window"] for m, o in OUT.items()}).round(3).to_string())
print("\\nshipped reference (A+B head, clean): sensitivity 0.91, specificity 0.76, AUC 0.93; note H0-H2 never saw B, so a small drop is expected")
""")

md("## 6. Final head (all TCIA windows), out-of-distribution guard over all three sources, gates")
code("""
assert FINAL_MODE in ("H1", "H2")
final = heads[FINAL_MODE]
E_tcia_all = wr.stack_windows(W, W["wins"])[0]
guard = wr.fit_guard_multi({"Kaggle": EA, "IQ-OTH/NCCD": EB, "TCIA": E_tcia_all}, percentile=GUARD_PERCENTILE)
from build_ood import synthetic_images
from PIL import Image
syn = synthetic_images(n=50); simgs = [Image.fromarray(a) for v in syn.values() for a in v]
Esyn = np.concatenate([enc.embed(simgs[i:i + 32]) for i in range(0, len(simgs), 32)])
probes = {"synthetic images": Esyn}
hp = f"{D}/emb/dinov2__hist__clean.npy"
if os.path.exists(hp): probes["histology images (other modality)"] = np.load(hp)[:1000]
guard_tab = df_.guard_report(guard, probes, {"Kaggle CT": EA, "IQ-OTH/NCCD": EB, "TCIA (all windows)": E_tcia_all})
print(guard_tab.round(3).to_string(index=False)); print("expect: ~0 flagged for the CT sets, ~1 flagged for the probes")
G = wr.gates(OUT[FINAL_MODE], TAB[FINAL_MODE])
G += [("guard flags >= 95% of every unrelated probe", bool((guard_tab[guard_tab.expect == "reject"].flagged >= 0.95).all())),
      ("guard passes >= 98% of the CT sets", bool((guard_tab[guard_tab.expect == "pass"].flagged <= 0.02).all()))]
print()
for name, ok in G: print(("  PASS  " if ok else "  FAIL  ") + name)
print("\\nThese thresholds are proposals, not standards. Passing means 'worth integrating and validating further', never 'clinically valid'.")
""")

md("## 7. Export (only if the gates you care about pass)")
code("""
meta = dict(trained_on=["Kaggle CT (1000 images, cancers merged) + the same images re-rendered at 5 simulated CT windows (assumed source window -600/1500)",
                        "Lung-PET-CT-Dx (TCIA, CC BY 4.0): annotated tumor slices vs tumor-free lung slices of the SAME scans, 25 patients, 8 CT windows",
                        "IQ-OTH/NCCD is NOT used for fitting (outside check only)"], mode=FINAL_MODE, C=C, windows=wr.WINDOWS, held_out_windows_in_cv=list(wr.HELD_OUT),
            cv_tcia={m: TAB[m].to_dict("records") for m in TAB}, outside_iqoth={m: {k: v for k, v in o.items()} for m, o in OUT.items()},
            gates={n: bool(o) for n, o in G}, caveats="25 TCIA patients; tumor-free negatives come from cancer patients; windows chosen by us; Kaggle window assumed; ~110 cases in IQ-OTH/NCCD")
out = df_.export(f"{D}/dino_ct_export_windows", final, guard, meta)
json.dump(dict(meta, guard_report=guard_tab.to_dict("records")), open(f"{D}/dino_ct_windows_metrics.json", "w"), indent=2, default=float)
h2, g2 = df_.load_export(out); assert np.allclose(h2.score(EB), final.score(EB)), "export does not reproduce the notebook scores"
print("exported to", out, sorted(os.listdir(out)), "| export check OK")
""")
code("""
import zipfile
from google.colab import files
z = "/content/dino_ct_export_windows.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in os.listdir(f"{D}/dino_ct_export_windows"): zf.write(f"{D}/dino_ct_export_windows/{f}", f)
files.download(z)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(HERE, "window_robust.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out, f"({len(cells)} cells, {os.path.getsize(out) / 1e3:.0f} KB)")
