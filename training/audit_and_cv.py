"""
Dataset audit + leakage-safe CV fold builder. RUN ON COLAB (or Kaggle), not locally.
Paste the whole file into a cell and run it, then in the next cell call main([...]):

    main(["--name","ct","--root","/content/data/ct","--label_mode","prefix"])
    main(["--name","hist","--root","/content/data/hist","--only","lung"])

--label_mode prefix : label = folder name up to the first '_'  (CT set: the test folders are
                      named 'adenocarcinoma' but train/valid use 'adenocarcinoma_left.lower...').
--only lung         : keep only class folders whose NAME starts with 'lung' (drops colon).
Outputs (--out, default /content/out): audit_<name>.json, folds_<name>.csv
Needs: pillow numpy pandas scikit-learn (preinstalled on Colab).
"""
import argparse, json, os, sys
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
SPLIT_NAMES = {"train", "valid", "val", "validation", "test"}


# ---------------------------------------------------------------- hashing
def thumb(img, n=32):
    return np.asarray(img.convert("L").resize((n, n), Image.BILINEAR), dtype=np.uint8)


def dihedral(a):
    """8 flips/90-degree rotations of a thumbnail (augmented copies are often flipped/rotated)."""
    out = []
    for k in range(4):
        r = np.rot90(a, k)
        out += [r, np.fliplr(r)]
    return out


def dhash_bits(a, size):
    g = np.asarray(Image.fromarray(np.ascontiguousarray(a)).resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def popcount(x):
    return bin(x).count("1")


# ---------------------------------------------------------------- scanning
def scan(root, only, label_mode):
    rows = []
    for dp, _, files in os.walk(root):
        folder = os.path.basename(dp)
        if only and not folder.lower().startswith(only.lower()):
            continue
        parts = [p.lower() for p in os.path.relpath(dp, root).split(os.sep)]
        split = next((p for p in parts if p in SPLIT_NAMES), "none")
        label = folder.split("_")[0] if label_mode == "prefix" else folder
        for f in files:
            if f.lower().endswith(EXTS):
                rows.append({"path": os.path.join(dp, f), "label": label, "split": split})
    return pd.DataFrame(rows)


def inspect(df, hash_size):
    base, variants, sizes, modes, bad = [], [], [], [], []
    for p in df.path:
        try:
            with Image.open(p) as im:
                im.load()
                t = thumb(im)
                vs = [dhash_bits(v, hash_size) for v in dihedral(t)]
                base.append(vs[0]); variants.append(vs); sizes.append(im.size); modes.append(im.mode)
        except Exception:
            bad.append(p); base.append(None); variants.append(None); sizes.append(None); modes.append(None)
    df = df.assign(hash=base, variants=variants, size=sizes, mode=modes)
    return df[df.hash.notna()].reset_index(drop=True), bad


def cluster_near_duplicates(df, hash_size, max_dist):
    """Union-find over flip/rotation-invariant dHash distance <= max_dist -> `group` id.
    Candidate search uses the pigeonhole principle: distance <= d  =>  at least one of d+1 chunks is identical."""
    n, nbits = len(df), hash_size * hash_size
    n_chunks = max_dist + 1
    w = -(-nbits // n_chunks); mask = (1 << w) - 1
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    buckets = defaultdict(set)
    for i, vs in enumerate(df.variants):
        for v in vs:
            for c in range(n_chunks):
                buckets[(c, (v >> (c * w)) & mask)].add(i)
    base, variants = df.hash.tolist(), df.variants.tolist()
    for i in range(n):
        cands = set()
        for c in range(n_chunks):
            cands |= buckets[(c, (base[i] >> (c * w)) & mask)]
        for j in cands:
            if j > i and find(i) != find(j) and any(popcount(base[i] ^ v) <= max_dist for v in variants[j]):
                parent[find(i)] = find(j)
    return df.assign(group=[find(i) for i in range(n)])


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--only", default=None, help="keep class folders whose name starts with this, e.g. 'lung'")
    ap.add_argument("--label_mode", choices=["folder", "prefix"], default="folder")
    ap.add_argument("--hash_size", type=int, default=16)
    ap.add_argument("--max_dist", type=int, default=10, help="Hamming distance on hash_size^2 bits")
    ap.add_argument("--out", default="/content/out")
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--test_frac", type=float, default=0.15)
    a = ap.parse_args(argv); os.makedirs(a.out, exist_ok=True)

    df = scan(a.root, a.only, a.label_mode)
    assert len(df), "no images found; check --root/--only"
    df, bad = inspect(df, a.hash_size)
    df = cluster_near_duplicates(df, a.hash_size, a.max_dist)

    gsize = df.groupby("group").size()
    span = df.groupby("group").split.nunique()
    leaking = span[span > 1].index.tolist()
    counts = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    per_class = df.label.value_counts()
    audit = {
        "total_images": len(df), "corrupt": bad,
        "existing_splits": sorted(df.split.unique().tolist()),
        "counts_by_split_and_class": counts.to_dict(),
        "class_totals": per_class.to_dict(),
        "imbalance_ratio_max_over_min": round(float(per_class.max() / per_class.min()), 2),
        "image_sizes_top5": Counter(map(str, df["size"])).most_common(5),
        "modes": dict(Counter(df["mode"])),
        "groups": {
            "n_groups": int(gsize.size), "singletons": int((gsize == 1).sum()),
            "largest_group_sizes_top5": gsize.sort_values(ascending=False).head(5).tolist(),
            "images_in_multi_image_groups": int(gsize[gsize > 1].sum()),
        },
        "groups_spanning_multiple_existing_splits(LEAKAGE)": len(leaking),
        "leak_examples": [df[df.group == g][["path", "split"]].head(4).values.tolist() for g in leaking[:3]],
        "params": {"hash_size": a.hash_size, "max_dist": a.max_dist, "label_mode": a.label_mode, "only": a.only},
    }
    if gsize.max() > 0.05 * len(df):
        audit["WARNING"] = "largest group > 5% of data: threshold probably over-merges; lower --max_dist"
    json.dump(audit, open(os.path.join(a.out, f"audit_{a.name}.json"), "w"), indent=2, default=str)
    print(json.dumps(audit, indent=2, default=str))

    # held-out test set first (group-aware, stratified), then repeated CV on the rest.
    # shipped train/valid/test splits are ignored on purpose: they leak.
    n_test = max(2, round(1 / a.test_frac))
    tr_idx, te_idx = next(StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=42).split(df, df.label, df.group))
    df["role"] = "dev"; df.loc[te_idx, "role"] = "test"
    dev = df.loc[tr_idx]
    for s in range(a.seeds):
        col = f"fold_seed{s}"; df[col] = -1
        for k, (_, va) in enumerate(StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=s).split(dev, dev.label, dev.group)):
            df.loc[dev.index[va], col] = k

    assert set(df[df.role == "test"].group).isdisjoint(set(dev.group)), "group leak test/dev"
    for s in range(a.seeds):
        t = pd.crosstab(df.loc[dev.index, f"fold_seed{s}"], dev.label)
        print(f"\nseed {s} class counts per fold:\n{t}")
        assert (t.values > 0).all(), f"seed {s}: a fold is missing a class"
    print("\nTest set:", df[df.role == "test"].label.value_counts().to_dict())
    df.drop(columns=["hash", "variants"]).to_csv(os.path.join(a.out, f"folds_{a.name}.csv"), index=False)
    print("Folds written. Test/dev disjoint by group; every fold has all classes.")


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
