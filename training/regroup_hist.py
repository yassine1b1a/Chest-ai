"""
Re-group the LC25000 lung images by FEATURE similarity (hash grouping misses rotated/zoomed augmentations)
and rebuild the leakage-safe test set + repeated CV folds.  RUN ON COLAB WITH A GPU (Runtime > T4).

Background (verify on the dataset page): each class was made from ~250 original photos, each augmented ~20x.
So we cluster each class into k_per_class=250 groups and keep every cluster in a single fold.

Paste into a cell, run, then:
    regroup(df_csv="/content/out/folds_hist.csv", out="/content/out", k_per_class=250)
    show_cluster("/content/out/folds_hist_regrouped.csv", 0)   # eyeball one cluster
"""
import os
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import StratifiedGroupKFold

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def extract_features(paths, bs=128):
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    m = torchvision.models.resnet50(weights=w); m.fc = torch.nn.Identity(); m.eval().to(DEV)
    tf = w.transforms()

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(paths)
        def __getitem__(self, i): return tf(Image.open(paths[i]).convert("RGB"))

    print(f"device = {DEV}" + ("" if DEV == "cuda" else "  <-- NO GPU: this will take very long. Runtime > Change runtime type > T4"))
    dl = torch.utils.data.DataLoader(DS(), batch_size=bs, num_workers=2)
    out, done = [], 0
    with torch.inference_mode(), torch.autocast(device_type=DEV, dtype=torch.float16, enabled=(DEV == "cuda")):
        for x in dl:
            out.append(torch.nn.functional.normalize(m(x.to(DEV)).float(), dim=1).cpu())
            done += len(x)
            if (done // bs) % 10 == 0:
                print(f"  features: {done}/{len(paths)}", flush=True)
    return torch.cat(out).numpy()


def regroup(df_csv, out="/content/out", k_per_class=250, folds=5, seeds=3, test_frac=0.15):
    df = pd.read_csv(df_csv)
    fp = os.path.join(out, "feats_hist.npy")
    if os.path.exists(fp) and len(np.load(fp)) == len(df):
        feats = np.load(fp); print("loaded cached features", feats.shape)
    else:
        feats = extract_features(df.path.tolist()); np.save(fp, feats)
    df["group"] = -1; off = 0
    for lab in sorted(df.label.unique()):
        idx = np.where(df.label.values == lab)[0]
        cl = AgglomerativeClustering(n_clusters=k_per_class, metric="cosine", linkage="average").fit_predict(feats[idx])
        df.loc[idx, "group"] = cl + off; off += k_per_class
        sz = np.bincount(cl)
        print(f"{lab}: {k_per_class} clusters, sizes min/median/max = {sz.min()}/{int(np.median(sz))}/{sz.max()}")

    n_test = max(2, round(1 / test_frac))
    tr, te = next(StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=42).split(df, df.label, df.group))
    df["role"] = "dev"; df.loc[te, "role"] = "test"
    dev = df.loc[tr]
    for s in range(seeds):
        col = f"fold_seed{s}"; df[col] = -1
        for k, (_, va) in enumerate(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=s).split(dev, dev.label, dev.group)):
            df.loc[dev.index[va], col] = k
        t = pd.crosstab(df.loc[dev.index, col], dev.label); print(f"\nseed {s}:\n{t}")
        assert (t.values > 0).all(), "a fold is missing a class"
    assert set(df[df.role == "test"].group).isdisjoint(set(dev.group))
    print("\nTest set:", df[df.role == "test"].label.value_counts().to_dict())
    p = os.path.join(out, "folds_hist_regrouped.csv"); df.to_csv(p, index=False); print("saved", p)
    return df


def leak_probe(csv="/content/out/folds_hist_regrouped.csv", feats="/content/out/feats_hist.npy"):
    """Is each TEST image about as close to some DEV image as true augmented copies are to each other?
    If yes, copies of the same photo still sit on both sides => leakage remains."""
    df = pd.read_csv(csv); F = np.load(feats)
    te = np.where(df.role.values == "test")[0]; dv = np.where(df.role.values == "dev")[0]
    s_te = (F[te] @ F[dv].T).max(1)                      # test -> nearest dev image
    # reference: nearest neighbour within the SAME group among dev (multi-image groups only)
    ref = []
    for g, idx in df.iloc[dv].groupby("group").indices.items():
        if len(idx) > 1:
            sub = F[dv[idx]]; m = sub @ sub.T; np.fill_diagonal(m, -1); ref.extend(m.max(1))
    ref = np.array(ref); thr = np.percentile(ref, 25)    # 'typical copy' similarity
    q = lambda a: {p: round(float(np.percentile(a, p)), 3) for p in (5, 25, 50, 75, 95)}
    print("same-group nearest-neighbour similarity:", q(ref))
    print("test -> nearest dev similarity         :", q(s_te))
    frac = float((s_te >= thr).mean())
    print(f"share of test images at least as close to a dev image as a typical copy (>= {thr:.3f}): {frac:.1%}")
    for lab in sorted(df.label.unique()):
        mk = df.label.values[te] == lab
        print(f"  {lab}: {float((s_te[mk] >= thr).mean()):.1%}")
    print("Interpretation: well under ~5% => clean split; large share => leakage, tighten the clustering.")


def show_cluster(csv, group_id, n=8):
    import matplotlib.pyplot as plt
    d = pd.read_csv(csv); d = d[d.group == group_id].head(n)
    fig, ax = plt.subplots(1, len(d), figsize=(2.5 * len(d), 3))
    for a, p in zip(np.atleast_1d(ax), d.path):
        a.imshow(Image.open(p)); a.axis("off")
    plt.suptitle(f"group {group_id} ({d.label.iloc[0]}): should look like copies of ONE photo"); plt.show()
