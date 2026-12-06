"""
Builds the multi-window evaluation/training set from Lung-PET-CT-Dx DICOM scans (TCIA / IDC, CC BY 4.0) with its bounding-box XML annotations.   RUN LOCALLY

  render : for every scan, the annotated tumor slices plus up to 25 lung-containing slices WITHOUT a tumor box (at least 40 mm from any annotated slice),
           each rendered at several CT windows -> PNG files (kept OUTSIDE the repo).
  embed  : frozen DINOv2 embeddings of every PNG with the SAME code the backend uses (backend/app/dino.py, pinned snapshot in models/dinov2-base).
  pack   : window_set.npz (embeddings only, float16: no images, no DICOM metadata) to upload to Drive for training/window_robust.ipynb.

Why same-scan tumor-free negatives: tumor slices from one source and normals from another would let the model learn the source instead of the tumor.
Caveat that must travel with every number: the negatives are slices from patients who HAVE cancer (not true normals), only ~25 patients, windows are chosen by us.

    python training/tcia_window_set.py render --dicom <folder with <patient>/<series>/*.dcm> --annotations <folder with <patient>/*.xml> --out <work folder>
    python training/tcia_window_set.py embed  --out <work folder>
    python training/tcia_window_set.py pack   --out <work folder>
render needs pydicom + pillow + numpy; embed needs the backend environment (torch, transformers).
Annotation XML file names are the SOPInstanceUID of the annotated slice (one folder per patient, e.g. A0001).
"""
import argparse, collections, json, pathlib, sys

import numpy as np

# (level, width) in HU. The first two are the "classic" lung and mediastinal windows, the others are plausible variants a radiologist or an export tool may use.
WINDOWS = {"lung600_1500": (-600, 1500), "lung500_1400": (-500, 1400), "lung650_1200": (-650, 1200), "lung700_1700": (-700, 1700),
           "med40_400": (40, 400), "med50_350": (50, 350), "med30_450": (30, 450), "wide_0_1000": (0, 1000)}
NEG_PER_SERIES, MIN_Z_DISTANCE_MM = 25, 40.0


def apply_window(hu, level, width):
    lo, hi = level - width / 2, level + width / 2
    return (np.clip((hu - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def to_hu(d):
    return d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1)) + float(getattr(d, "RescaleIntercept", 0))


def render(dicom, annotations, out, seed=0):
    import pydicom
    from PIL import Image
    dicom, annotations, out = pathlib.Path(dicom), pathlib.Path(annotations), pathlib.Path(out)
    want = {}                                          # SOPInstanceUID -> patient id (from the annotation file names)
    for pdir in dicom.iterdir():
        pid = pdir.name.replace("Lung_Dx-", "")
        for x in (annotations / pid).glob("*.xml"): want[x.stem] = pid
    series = collections.defaultdict(list)
    for f in dicom.rglob("*.dcm"):
        d = pydicom.dcmread(f)
        if "PixelData" in d: series[str(d.SeriesInstanceUID)].append((float(d.ImagePositionPatient[2]), f))
    rng = np.random.RandomState(seed); meta = []
    for items in series.values():
        items.sort(); ds = [(z, pydicom.dcmread(f)) for z, f in items]
        pats = {want[str(d.SOPInstanceUID)] for _, d in ds if str(d.SOPInstanceUID) in want}
        if not pats: continue                          # a series without any annotated slice is not used
        pat = pats.pop(); zs = np.array([z for z, _ in ds]); is_t = np.array([str(d.SOPInstanceUID) in want for _, d in ds]); zt = zs[is_t]
        cand = []
        for i, (z, d) in enumerate(ds):
            if is_t[i] or np.abs(zt - z).min() < MIN_Z_DISTANCE_MM: continue
            hu = to_hu(d)                              # lung-containing: enough lung-density pixels and a body (excludes neck, abdomen, air only)
            if (hu > -300).mean() > 0.15 and ((hu < -500) & (hu > -950)).mean() > 0.08: cand.append(i)
        neg = list(rng.choice(cand, min(len(cand), NEG_PER_SERIES), replace=False)) if cand else []
        for i in list(np.where(is_t)[0]) + neg:
            d = ds[i][1]; kind = "tumor" if is_t[i] else "free"; hu = to_hu(d); name = f"{pat}__{kind}__{d.SOPInstanceUID}"
            for w, (lv, wd) in WINDOWS.items():
                p = out / w; p.mkdir(parents=True, exist_ok=True)
                Image.fromarray(apply_window(hu, lv, wd)).convert("RGB").save(p / f"{name}.png")
            meta.append(dict(name=name, patient=pat, cls=pat[0], kind=kind))
        print(pat, "tumor", int(is_t.sum()), "tumor-free candidates", len(cand), "used", len(neg), flush=True)
    json.dump(meta, open(out / "meta.json", "w")); print("slices:", len(meta), "windows:", len(WINDOWS))


def embed(out, models=None):
    from PIL import Image
    here = pathlib.Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(here / "backend"))
    from app.dino import DinoEmbedder
    emb = DinoEmbedder(str(pathlib.Path(models or here / "models") / "dinov2-base"))
    out = pathlib.Path(out); meta = json.load(open(out / "meta.json")); wins = sorted(w for w in WINDOWS if (out / w).is_dir())
    E = np.zeros((len(wins), len(meta), 1536), np.float32)
    for wi, w in enumerate(wins):
        for i, m in enumerate(meta):
            E[wi, i] = emb(Image.open(out / w / f"{m['name']}.png").convert("RGB"))
            if i % 200 == 0: print(w, i, len(meta), flush=True)
    np.savez(out / "emb.npz", E=E, wins=np.array(wins)); print("embeddings", E.shape)


def pack(out):
    out = pathlib.Path(out); z = np.load(out / "emb.npz"); meta = json.load(open(out / "meta.json"))
    np.savez_compressed(out / "window_set.npz", E=z["E"].astype(np.float16), wins=z["wins"], y=np.array([m["kind"] == "tumor" for m in meta], np.int8),
                        patient=np.array([m["patient"] for m in meta]), cls=np.array([m["cls"] for m in meta]))
    print("wrote", out / "window_set.npz", f"{(out / 'window_set.npz').stat().st_size / 1e6:.0f} MB (embeddings only)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["render", "embed", "pack"]); ap.add_argument("--dicom"); ap.add_argument("--annotations")
    ap.add_argument("--out", required=True); ap.add_argument("--models"); a = ap.parse_args()
    if a.step == "render": render(a.dicom, a.annotations, a.out)
    elif a.step == "embed": embed(a.out, a.models)
    else: pack(a.out)
