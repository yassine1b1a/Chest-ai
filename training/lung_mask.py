"""
Label-free body / thorax masking for windowed CT slices (PNG/JPEG), numpy + scipy + Pillow only.

Why: a probe on the shipped CT model showed it classifies Kaggle slices at 77% accuracy from the image BORDER alone (centre blanked), i.e. it uses cues
outside the anatomy (framing, field of view, table, ...). Removing what is outside the patient removes those cues. This is a deterministic, documented
pre-processing step (no learned weights, no generated pixels): masked pixels are set to 0, nothing is invented or enhanced.

Two regions (a region is the part that is KEPT):
  body    the patient outline (largest tissue component, holes filled, eroded by ~1.5% to drop the skin edge). SAFE: it never cuts anatomy, so a large
          mass or consolidation cannot be masked out. It removes background, couch/table, text and the field-of-view framing. DEFAULT.
  thorax  convex hull of the two lungs (dark regions inside the body), dilated. TIGHTER but RISKY: lungs are found by darkness, so a big bright mass or
          consolidation is not "lung" and the hull can cut through it (seen on real Kaggle slices). Use it only to measure, never silently in a product.

Modes (prefix with the region, e.g. "body_mask"):
  inside   outside the region blanked, geometry kept      outside  the region blanked instead (probe: what does the model see OUTSIDE the anatomy?)
  crop     crop to the region's box, pad to a square       mask     inside + crop
  original (no region)
A failed segmentation returns the ORIGINAL image; failures are counted and reported. It is a heuristic: ALWAYS look at the QC montage.
"""
import json, os
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull

WORK = 384                          # segmentation resolution (longest side)
BODY_FRAC = (0.12, 0.97)            # plausible body area as a share of the image
LUNG_FRAC = (0.02, 0.60)            # plausible lung area as a share of the image (thorax region only)
BODY_ERODE = 0.015                  # share of the work width removed from the body outline (skin edge)
HULL_DILATE = 0.03
CROP_MARGIN = 0.04
REGIONS = ("body", "thorax")
KINDS = ("inside", "outside", "crop", "mask")


def _gray(im): return np.asarray(im.convert("L"), dtype=np.uint8)


def multi_otsu_low(a):
    """Lowest threshold of a 3-class Otsu split (air-like | tissue | bone-like)."""
    hist, _ = np.histogram(a, bins=256, range=(0, 256)); p = hist / max(hist.sum(), 1)
    P, S = np.cumsum(p), np.cumsum(p * np.arange(256)); mt = S[-1]
    i, j = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    w0, w1, w2 = P[i], P[j] - P[i], 1 - P[j]
    m0, m1, m2 = S[i] / np.maximum(w0, 1e-12), (S[j] - S[i]) / np.maximum(w1, 1e-12), (S[-1] - S[j]) / np.maximum(w2, 1e-12)
    sb = w0 * (m0 - mt) ** 2 + w1 * (m1 - mt) ** 2 + w2 * (m2 - mt) ** 2
    sb[(j <= i) | (w0 < 1e-6) | (w1 < 1e-6) | (w2 < 1e-6)] = -1
    return int(np.unravel_index(np.argmax(sb), sb.shape)[0])


def _otsu2(a):
    hist, _ = np.histogram(a, bins=256, range=(0, 256)); p = hist / max(hist.sum(), 1)
    w = np.cumsum(p); mu = np.cumsum(p * np.arange(256)); mt = mu[-1]
    sb = (mt * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12); sb[(w < 1e-6) | (w > 1 - 1e-6)] = -1
    return int(np.argmax(sb))


def _up(m, W, H): return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((W, H), Image.NEAREST)) > 0


def segment(im):
    """-> (masks, info). masks = {'body': bool HxW or None, 'thorax': bool HxW or None} at ORIGINAL size (None = that region failed).
    info = dict(ok=<body ok>, thorax_ok, reason, lung_frac, body_frac)."""
    g = _gray(im); H, W = g.shape; s = min(1.0, WORK / max(H, W))
    small = np.asarray(Image.fromarray(g).resize((max(8, int(W * s)), max(8, int(H * s))), Image.BILINEAR), dtype=np.float32)
    h, w = small.shape; sm = ndi.gaussian_filter(small, 1.0)
    info = dict(ok=False, thorax_ok=False, reason="", lung_frac=float("nan"), body_frac=float("nan"))
    t = multi_otsu_low(sm.astype(np.uint8)); tissue = ndi.binary_opening(sm >= t, iterations=1)
    lab, n = ndi.label(tissue)
    if n == 0: info["reason"] = "no tissue"; return dict(body=None, thorax=None), info
    body = ndi.binary_fill_holes(lab == (1 + int(np.argmax(ndi.sum(tissue, lab, range(1, n + 1))))))
    bf = float(body.mean()); info["body_frac"] = bf
    if not (BODY_FRAC[0] <= bf <= BODY_FRAC[1]): info["reason"] = f"implausible body area {bf:.2f}"; return dict(body=None, thorax=None), info
    body_in = ndi.binary_erosion(body, iterations=max(1, int(BODY_ERODE * w)))
    masks = dict(body=_up(body_in, W, H), thorax=None); info["ok"] = True

    inside = sm[body]
    if inside.size < 100: info["reason"] = "body too small for lungs"; return masks, info
    t2 = _otsu2(inside.astype(np.uint8))
    air = ndi.binary_opening(body & (sm < t2), iterations=2); lab2, n2 = ndi.label(air)
    if n2 == 0: info["reason"] = "no air inside the body"; return masks, info
    sizes = np.asarray(ndi.sum(air, lab2, range(1, n2 + 1))); order = np.argsort(-sizes)
    keep = [order[0]] + [k for k in order[1:2] if sizes[k] >= 0.2 * sizes[order[0]]]
    lungs = ndi.binary_fill_holes(np.isin(lab2, [k + 1 for k in keep])); frac = float(lungs.mean()); info["lung_frac"] = frac
    if not (LUNG_FRAC[0] <= frac <= LUNG_FRAC[1]): info["reason"] = f"implausible lung area {frac:.2f}"; return masks, info
    ys, xs = np.nonzero(lungs)
    if len(ys) > 4000: sel = np.random.RandomState(0).choice(len(ys), 4000, replace=False); ys, xs = ys[sel], xs[sel]
    try: pts = np.c_[xs, ys]; poly = [tuple(float(v) for v in pts[k]) for k in ConvexHull(pts).vertices]
    except Exception: info["reason"] = "hull failed"; return masks, info
    canvas = Image.new("L", (w, h), 0); ImageDraw.Draw(canvas).polygon(poly, fill=255)
    masks["thorax"] = _up(ndi.binary_dilation(np.asarray(canvas) > 0, iterations=max(1, int(HULL_DILATE * w))), W, H); info["thorax_ok"] = True
    return masks, info


def _bbox(mask, margin=CROP_MARGIN):
    ys, xs = np.nonzero(mask); H, W = mask.shape; my, mx = int(H * margin), int(W * margin)
    return max(0, xs.min() - mx), max(0, ys.min() - my), min(W, xs.max() + 1 + mx), min(H, ys.max() + 1 + my)


def _square(arr, size):
    h, w = arr.shape[:2]; side = max(h, w); canvas = np.zeros((side, side, 3), np.uint8)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = arr
    return Image.fromarray(canvas).resize((size, size), Image.BILINEAR)


def split_mode(mode):
    if mode == "original": return None, "original"
    region, _, kind = mode.partition("_")
    if region not in REGIONS or kind not in KINDS: raise ValueError(f"mode must be 'original' or <{'|'.join(REGIONS)}>_<{'|'.join(KINDS)}>, got {mode!r}")
    return region, kind


def apply(im, mode, masks=None, size=256):
    """Apply one mode, e.g. 'body_mask'. If the needed region failed, the ORIGINAL image is returned (check segment()'s info)."""
    rgb = im.convert("RGB"); region, kind = split_mode(mode)
    if region is None: return rgb
    if masks is None: masks, _ = segment(im)
    mask = masks.get(region)
    if mask is None or not mask.any(): return rgb
    a = np.asarray(rgb)
    if kind == "inside": return Image.fromarray(np.where(mask[..., None], a, 0).astype(np.uint8))
    if kind == "outside": return Image.fromarray(np.where(mask[..., None], 0, a).astype(np.uint8))
    x0, y0, x1, y1 = _bbox(mask)
    if kind == "crop": return _square(a[y0:y1, x0:x1], size)
    return _square(np.where(mask[..., None], a, 0).astype(np.uint8)[y0:y1, x0:x1], size)          # mask


def _region_ok(mode, info):
    region, _ = split_mode(mode)
    return True if region is None else bool(info["ok"] if region == "body" else info["thorax_ok"])


# ------------------------------------------------------------------ batch + QC
def mask_dataset(csv_in, out_dir, modes=("body_mask", "body_crop"), path_col="path", size=256):
    """Masked copies of every image in a csv -> ({mode: new_csv}, qc report). Failed segmentations keep the ORIGINAL pixels (column mask_ok says which)."""
    df = pd.read_csv(csv_in); os.makedirs(out_dir, exist_ok=True)
    for m in modes: os.makedirs(os.path.join(out_dir, m), exist_ok=True)
    paths = {m: [] for m in modes}; oks = {m: [] for m in modes}; why = []
    for i, p in enumerate(df[path_col]):
        with Image.open(p) as im:
            im.load(); masks, info = segment(im); why.append(info["reason"] or "ok")
            for m in modes:
                q = os.path.join(out_dir, m, f"{i:05d}_{os.path.splitext(os.path.basename(p))[0]}.png"); apply(im, m, masks, size).save(q); paths[m].append(q); oks[m].append(_region_ok(m, info))
    out = {}
    for m in modes:
        d = df.copy(); d[path_col] = paths[m]; d["mask_ok"] = oks[m]; out[m] = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(csv_in))[0]}_{m}.csv"); d.to_csv(out[m], index=False)
    rep = dict(n=len(df), failure_rate={m: float(1 - np.mean(oks[m])) for m in modes}, reasons=pd.Series(why).value_counts().to_dict())
    json.dump(rep, open(os.path.join(out_dir, "qc_report.json"), "w"), indent=2)
    return out, rep


def mask_canary(canary_dir, out_dir, modes=("body_mask", "body_crop"), prefix="iqoth_", size=256):
    """Masked copies of the outside-image set (same labels.csv rows, .png names) so cross_source / embed_compare can read each folder unchanged."""
    lab = pd.read_csv(os.path.join(canary_dir, "labels.csv")); lab = lab[lab.file.astype(str).str.startswith(prefix)].copy()
    for m in modes: os.makedirs(os.path.join(out_dir, m), exist_ok=True)
    oks = {m: [] for m in modes}
    for f in lab.file:
        with Image.open(os.path.join(canary_dir, str(f))) as im:
            im.load(); masks, info = segment(im)
            for m in modes: apply(im, m, masks, size).save(os.path.join(out_dir, m, os.path.splitext(str(f))[0] + ".png")); oks[m].append(_region_ok(m, info))
    res = {}
    for m in modes:
        d = lab.copy(); d["file"] = [os.path.splitext(str(f))[0] + ".png" for f in d.file]; d.to_csv(os.path.join(out_dir, m, "labels.csv"), index=False); res[m] = os.path.join(out_dir, m)
    return res, dict(n=len(lab), failure_rate={m: float(1 - np.mean(oks[m])) for m in modes})


def qc_montage(paths, out_png, n=16, seed=0, cols=4, tile=256):
    """Contact sheet: BLUE outline = body region, RED outline = thorax hull. Border colour: green = both ok, orange = body only, red = failed. LOOK AT IT."""
    rs = np.random.RandomState(seed); pick = [paths[i] for i in rs.choice(len(paths), min(n, len(paths)), replace=False)]
    rows = (len(pick) + cols - 1) // cols; sheet = Image.new("RGB", (cols * tile, rows * tile), (30, 30, 30))
    for k, p in enumerate(pick):
        with Image.open(p) as im:
            im.load(); masks, info = segment(im); a = np.asarray(im.convert("RGB").resize((tile, tile), Image.BILINEAR)).copy()
            for name, colour in (("body", (60, 120, 255)), ("thorax", (255, 40, 40))):
                if masks.get(name) is not None:
                    m = np.asarray(Image.fromarray((masks[name] * 255).astype(np.uint8)).resize((tile, tile), Image.NEAREST)) > 0
                    a[m & ~ndi.binary_erosion(m, iterations=2)] = colour
            c = (60, 200, 60) if info["thorax_ok"] else ((240, 160, 30) if info["ok"] else (230, 50, 50)); a[:3, :] = c; a[-3:, :] = c; a[:, :3] = c; a[:, -3:] = c
            sheet.paste(Image.fromarray(a), ((k % cols) * tile, (k // cols) * tile))
    sheet.save(out_png); return out_png
