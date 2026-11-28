"""
What does a CT classifier actually look at?  Occlusion probes (works for ANY model: pass a predict function).

Each probe shows the model only part of the slice and measures how much accuracy survives. A model that reads the disease should collapse to chance
when it only sees what is OUTSIDE the patient, and should keep working when it sees the whole body but none of the surroundings.

  original                 reference
  body_inside              everything outside the patient outline blanked        (anatomy kept, surroundings removed)
  body_outside             ONLY what is outside the patient outline              (table, background, text, framing). Should be ~chance.
  thorax_inside / outside  same for the lung hull (heuristic; can cut big masses, see lung_mask.py)
  centre_only / border_only  geometric 22% frame / centre, no segmentation needed
  shuffled                 8x8 patches scrambled: local texture kept, global shape destroyed
  blurred                  coarse shape kept, fine texture removed

Reading the table: `acc - majority` is the gain over always guessing the commonest class. Large gain on body_outside / border_only = shortcut learning.
"""
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

import lung_mask as lm

DEFAULT_PROBES = ("original", "body_inside", "body_outside", "thorax_inside", "thorax_outside", "centre_only", "border_only", "shuffled", "blurred")


def _sq(im): return im.convert("RGB").resize((256, 256), Image.BILINEAR)          # the squash every serving/training pipeline here applies first


def centre_only(im, keep=0.22):
    a = np.asarray(_sq(im)); m = int(256 * keep); out = np.zeros_like(a); out[m:256 - m, m:256 - m] = a[m:256 - m, m:256 - m]; return Image.fromarray(out)


def border_only(im, keep=0.22):
    a = np.asarray(_sq(im)).copy(); m = int(256 * keep); a[m:256 - m, m:256 - m] = 0; return Image.fromarray(a)


def shuffled(im, grid=8, seed=0):
    a = np.asarray(_sq(im)); s = 256 // grid; rs = np.random.RandomState(seed)
    tiles = [a[i * s:(i + 1) * s, j * s:(j + 1) * s] for i in range(grid) for j in range(grid)]; rs.shuffle(tiles); out = np.zeros_like(a)
    for k, t in enumerate(tiles): out[(k // grid) * s:(k // grid + 1) * s, (k % grid) * s:(k % grid + 1) * s] = t
    return Image.fromarray(out)


def blurred(im): return _sq(im).filter(ImageFilter.GaussianBlur(6))


def variant(im, name, masks):
    if name == "original": return im.convert("RGB")
    if name == "centre_only": return centre_only(im)
    if name == "border_only": return border_only(im)
    if name == "shuffled": return shuffled(im)
    if name == "blurred": return blurred(im)
    return lm.apply(im, name, masks)                       # body_inside, thorax_outside, ...


def run(predict, paths, y, n_classes, probes=DEFAULT_PROBES, chunk=64):
    """predict(list[PIL RGB]) -> int array of class indices (0..n_classes-1). y: true indices. Returns (table, mask_failures)."""
    y = np.asarray(y); preds = {p: [] for p in probes}; body_fail = thorax_fail = 0
    for s in range(0, len(paths), chunk):
        ims, ms = [], []
        for p in paths[s:s + chunk]:
            with Image.open(p) as im:
                im.load(); im = im.convert("RGB"); masks, info = lm.segment(im); body_fail += not info["ok"]; thorax_fail += not info["thorax_ok"]
                ims.append(im); ms.append(masks)
        for name in probes: preds[name].append(np.asarray(predict([variant(im, name, m) for im, m in zip(ims, ms)])))
    maj = float(np.bincount(y, minlength=n_classes).max() / len(y)); rows = []
    for name in probes:
        pr = np.concatenate(preds[name]); rec = [float((pr[y == c] == c).mean()) if (y == c).any() else np.nan for c in range(n_classes)]
        rows.append(dict(probe=name, acc=float((pr == y).mean()), bal_acc=float(np.nanmean(rec)), gain_vs_majority=float((pr == y).mean() - maj),
                         **{f"recall_{c}": rec[c] for c in range(n_classes)}, predicted_mix=np.round(np.bincount(pr, minlength=n_classes) / len(pr), 2).tolist()))
    return pd.DataFrame(rows), dict(body_failures=int(body_fail), thorax_failures=int(thorax_fail), n=len(paths), majority=maj)


def print_table(table, info, title=""):
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(f"\n=== shortcut probes {title} | n={info['n']} | majority-class accuracy {info['majority']:.3f} | mask failures: body {info['body_failures']}, thorax {info['thorax_failures']} ===")
    cols = [c for c in table.columns if c != "predicted_mix"]
    print(table[cols].round(3).to_string(index=False))
