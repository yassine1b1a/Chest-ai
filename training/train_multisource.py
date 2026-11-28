"""
Multi-source fine-tuning for CROSS-SITE generalisation + an honest leave-one-source-out evaluation.   RUN ON COLAB (T4).

Problem: the shipped EfficientNet-B0 (one Kaggle CT set) scores ~0.99 F1 in-dataset but on another hospital's slices (IQ-OTH/NCCD,
malignant vs normal) it gets sensitivity 0.20 / specificity 0.93 / AUC 0.51, and it collapses under mild Gaussian noise (F1 0.26 at sigma 15).
This module is an EXPERIMENT, not a fix: it only counts if the numbers on the held-out SOURCE improve.

Sources
  A = Kaggle CT (4 classes -> primary task BINARY normal(0) vs malignant(1); an optional 4-class auxiliary head is trained on A only)
  B = IQ-OTH/NCCD (binary; the "benign" class is excluded)

Evaluation (leave-one-source-out)
  A2B  train on A  -> evaluate on ALL of B           (the cross-site number)
  B2A  train on B  -> evaluate on ALL of A
  AB   train on A+B -> evaluate on the held-out slice of EACH source. Only valid for these slices.
LEAKAGE CAVEAT: IQ-OTH/NCCD has NO case/patient IDs and every case contributes many near-identical slices, so a random slice split leaks.
We therefore split B in CONTIGUOUS BLOCKS of the numerically sorted filenames (per class), with an embargo of a few slices at each boundary.
This ASSUMES neighbouring file numbers are neighbouring slices of the same case; it is a pessimistic PROXY for a case-level split, not proof of one.
A is split with its own leakage-safe folds (folds_ct.csv: role=test is the held-out test set; fold_seed0==0 of dev is the calibration split).

Recipe (all GPU-side)
  random-resized-crop with aspect jitter / small rotation / flip, grayscale-to-3ch, window/level jitter (gamma + contrast stretch + brightness),
  Gaussian blur, Gaussian noise with random sigma up to 25, differentiable-free JPEG simulation (8x8 DCT quantisation, quality 25..95);
  source-balanced batches; class-weighted loss; label smoothing; optional GroupDRO-style worst-source weighting (eta>0);
  FIXED epochs and the LAST epoch is reported (no checkpoint selection on any target);
  temperature scaling + operating threshold fitted on a held-out SOURCE-internal split (never on the target).
Metrics: AUC, sensitivity at 90% specificity (threshold-free, optimistic by construction: threshold picked on the target), and sensitivity /
specificity / balanced accuracy at the threshold chosen on the source-internal calibration split (the number you could actually deploy),
plus the PERTURBATIONS table (embed_compare.PERTURBATIONS + a stronger noise) on the same images.
`compare_to_shipped` evaluates the shipped weights with the same metrics on the same image groups.
"""
import hashlib, json, math, os, random, re, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve, f1_score

import train_cv
from train_cv import DEV, MEAN, STD, fit_temperature, predict, ece

IMG_EXT = (".jpg", ".jpeg", ".png")
SIZE, CROP = 256, 224
DEFAULT_CFG = dict(arch="efficientnet_b0", pretrained=True, epochs=25, bs=32, lr=3e-4, wd=0.05, label_smoothing=0.1,
                   groupdro_eta=0.0,      # 0 = plain average of the (balanced) source losses; e.g. 0.05 turns on worst-source up-weighting
                   aux4_w=0.3,            # weight of the optional 4-class head (A only); 0 disables
                   seed=0, n_blocks=5, embargo=8,
                   aug=dict(crop_amin=0.45, rot_deg=12.0, p_flip=0.5, p_gray=0.5, p_window=0.8, p_blur=0.4, p_noise=0.6, noise_max=25.0,
                            p_jpeg=0.5, jpeg_q=(25, 95)))
RUNS = {   # valid = groups on which the model never saw (or tuned on) any image
    "A2B": dict(train=["A"], valid=["B.all", "B.test", "A.test"], robust=["B.all", "A.test"]),
    "B2A": dict(train=["B"], valid=["A.all", "A.test", "B.test"], robust=["A.all", "B.test"]),
    "AB": dict(train=["A", "B"], valid=["A.test", "B.test"], robust=["A.test", "B.test"]),
}


# ============================================================================ sources
class Source:
    """paths, binary labels (0 normal / 1 malignant), optional 4-class labels (-1 = none), split in {train, calib, test, gap}."""

    def __init__(self, name, paths, y, y4, split, classes4=()):
        self.name, self.paths = name, list(paths)
        self.y, self.y4 = np.asarray(y, int), np.asarray(y4, int)
        self.split, self.classes4 = np.asarray(split, object), list(classes4)
        self._X = None

    def sel(self, which):
        return np.arange(len(self.paths)) if which == "all" else np.where(self.split == which)[0]

    def X(self, cache_dir="/content/cache"):
        if self._X is None: self._X = cache_images(self.paths, f"ms_{self.name}", cache_dir)
        return self._X

    def group(self, which, cache_dir="/content/cache"):
        i = self.sel(which); return dict(paths=[self.paths[k] for k in i], y=self.y[i], X=self.X(cache_dir)[i])


def cache_images(paths, key, cache_dir="/content/cache", size=SIZE):
    """uint8 (n,size,size,3), resized exactly like train_cv.load_cache; cache file is keyed by a hash of the path list."""
    os.makedirs(cache_dir, exist_ok=True)
    sig = hashlib.md5("|".join(paths).encode()).hexdigest()[:10]
    fp = os.path.join(cache_dir, f"{key}_{sig}_{size}.npy")
    if os.path.exists(fp):
        a = np.load(fp)
        if len(a) == len(paths): return a
    a = np.zeros((len(paths), size, size, 3), np.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im: a[i] = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR))
    np.save(fp, a); return a


def _natkey(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def build_iqoth_manifest(root, out_csv=None):
    """Scan the raw IQ-OTH/NCCD folders (keeps ORIGINAL file names, unlike the shuffled canary copies) -> DataFrame path,label,order.
    `order` = position in the natural (numeric) filename order inside its class. benign is listed but excluded from training/evaluation."""
    rows = []
    for dp, _, fs in os.walk(root):
        folder = os.path.basename(dp).lower()
        key = "normal" if "normal" in folder else "malignant" if "malig" in folder else "benign" if ("beng" in folder or "benig" in folder) else None
        if key is None: continue
        rows += [dict(path=os.path.join(dp, f), label=key, name=f) for f in fs if f.lower().endswith(IMG_EXT)]
    df = pd.DataFrame(rows, columns=["path", "label", "name"])
    if df.empty: raise FileNotFoundError(f"no IQ-OTH/NCCD images found under {root}")
    parts = []
    for _, g in df.groupby("label"):
        g = g.iloc[sorted(range(len(g)), key=lambda i: _natkey(g.name.iloc[i]))].copy(); g["order"] = np.arange(len(g)); parts.append(g)
    df = pd.concat(parts).reset_index(drop=True)
    if out_csv: os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True); df.to_csv(out_csv, index=False)
    return df


def block_split(order, n_blocks=5, embargo=8):
    """order: position of every item within its (sorted) class. Contiguous blocks; last block = test, second last = calib, rest = train.
    Items within `embargo` positions of a boundary between different roles are dropped ('gap') so neighbouring slices do not straddle roles."""
    order = np.asarray(order); n = order.max() + 1 if len(order) else 0
    blk = np.minimum(order * n_blocks // max(n, 1), n_blocks - 1)
    role = np.where(blk == n_blocks - 1, "test", np.where(blk == n_blocks - 2, "calib", "train")).astype(object)
    by_pos = np.empty(n, object); by_pos[order] = role
    out = role.copy()
    for k, o in enumerate(order):
        lo, hi = max(0, o - embargo), min(n, o + embargo + 1)
        if (by_pos[lo:hi] != by_pos[o]).any(): out[k] = "gap"
    return out


def source_from_iqoth(manifest, n_blocks=5, embargo=8):
    df = manifest[manifest.label.isin(["normal", "malignant"])].reset_index(drop=True)
    split = np.empty(len(df), object)
    for lab, g in df.groupby("label"):
        pos = g["order"].values - g["order"].min()  # 0..n-1 within class (benign removal does not touch these)
        split[g.index.values] = block_split(pos, n_blocks, embargo)
    return Source("B", df.path.tolist(), (df.label == "malignant").astype(int).values, -np.ones(len(df), int), split)


def source_from_kaggle_ct(csv):
    """folds_ct.csv: path,label,role,fold_seed0. role=test -> held-out test; dev fold 0 -> calibration; the other dev folds -> train."""
    df = pd.read_csv(csv); classes = sorted(df.label.unique())
    y = (~df.label.astype(str).str.lower().str.contains("normal")).astype(int).values
    y4 = df.label.map({c: i for i, c in enumerate(classes)}).values
    split = np.where(df.role.values == "test", "test", np.where(df["fold_seed0"].values == 0, "calib", "train")).astype(object)
    return Source("A", df.path.tolist(), y, y4, split, classes)


def load_sources(ct_csv=None, iqoth_root=None, manifest_csv=None, n_blocks=5, embargo=8):
    srcs = {}
    if ct_csv: srcs["A"] = source_from_kaggle_ct(ct_csv)
    if iqoth_root or manifest_csv:
        man = pd.read_csv(manifest_csv) if manifest_csv and os.path.exists(manifest_csv) else build_iqoth_manifest(iqoth_root, manifest_csv)
        srcs["B"] = source_from_iqoth(man, n_blocks, embargo)
    for s in srcs.values():
        c = {k: int((s.split == k).sum()) for k in ("train", "calib", "test", "gap")}
        print(f"source {s.name}: {len(s.paths)} images | {c} | malignant {int(s.y.sum())}")
    return srcs


# ============================================================================ GPU augmentation
def _U(n, lo, hi): return torch.rand(n, device=DEV) * (hi - lo) + lo
def _P(n, p): return torch.rand(n, device=DEV) < p
def _v(t): return t.view(-1, 1, 1, 1)


def aug_geometric(x, a, out=CROP):
    """random resized crop (area fraction crop_amin..1, aspect 3/4..4/3) + small rotation + flip, in one affine grid_sample; black padding. x: (n,3,H,W) 0..255."""
    n = x.shape[0]
    area = _U(n, a["crop_amin"], 1.0); ar = torch.exp(_U(n, math.log(3 / 4), math.log(4 / 3)))
    w, h = (area * ar).sqrt().clamp(max=1.0), (area / ar).sqrt().clamp(max=1.0)
    phi = _U(n, -a["rot_deg"], a["rot_deg"]) * math.pi / 180
    flip = torch.where(_P(n, a["p_flip"]), -torch.ones(n, device=DEV), torch.ones(n, device=DEV))
    tx, ty = _U(n, -1, 1) * (1 - w), _U(n, -1, 1) * (1 - h)
    th = torch.zeros(n, 2, 3, device=DEV)
    th[:, 0, 0], th[:, 0, 1], th[:, 0, 2] = w * torch.cos(phi) * flip, -h * torch.sin(phi), tx
    th[:, 1, 0], th[:, 1, 1], th[:, 1, 2] = w * torch.sin(phi) * flip, h * torch.cos(phi), ty
    grid = F.affine_grid(th, (n, 3, out, out), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def aug_gray(x, a):
    g = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand(-1, 3, -1, -1)
    return torch.where(_v(_P(x.shape[0], a["p_gray"])), g, x)


def aug_window(x, a):
    """window/level jitter: contrast stretch [lo,hi] -> [0,1], gamma, brightness shift. identity for samples that are not selected."""
    n = x.shape[0]; m = _P(n, a["p_window"])
    one, zero = torch.ones(n, device=DEV), torch.zeros(n, device=DEV)
    lo = torch.where(m, _U(n, 0.0, 0.2), zero); hi = torch.where(m, _U(n, 0.8, 1.0), one)
    gam = torch.where(m, torch.exp(_U(n, -0.5, 0.5)), one); b = torch.where(m, _U(n, -0.12, 0.12), zero)
    v = ((x / 255.0 - _v(lo)) / _v(hi - lo)).clamp(0, 1) ** _v(gam) + _v(b)
    return v.clamp(0, 1) * 255.0


def aug_blur(x, a, k=7):
    n, c, H, W = x.shape; m = _P(n, a["p_blur"])
    sig = torch.where(m, _U(n, 0.4, 1.6), torch.full((n,), 1e-3, device=DEV))
    r = torch.arange(k, device=DEV).float() - k // 2
    ker = torch.exp(-(r.view(1, -1) ** 2) / (2 * sig.view(-1, 1) ** 2)); ker = ker / ker.sum(1, keepdim=True)   # (n,k)
    kk = ker.repeat_interleave(c, 0)                                                                         # (n*c,k)
    y = F.pad(x.reshape(1, n * c, H, W), (k // 2, k // 2, k // 2, k // 2), mode="reflect")
    y = F.conv2d(y, kk.view(n * c, 1, 1, k), groups=n * c)
    y = F.conv2d(y, kk.view(n * c, 1, k, 1), groups=n * c)
    return y.view(n, c, H, W)


def aug_noise(x, a):
    n = x.shape[0]; sig = torch.where(_P(n, a["p_noise"]), _U(n, 0.0, a["noise_max"]), torch.zeros(n, device=DEV))
    return x + torch.randn(n, 1, *x.shape[2:], device=DEV) * _v(sig)        # same noise on the 3 channels (CT is grey)


_LUMA = torch.tensor([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55], [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
                      [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92], [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)


def _dct_mat():
    k = torch.arange(8).float().view(-1, 1); nn_ = torch.arange(8).float().view(1, -1)
    D = torch.cos((2 * nn_ + 1) * k * math.pi / 16) * math.sqrt(2 / 8); D[0] /= math.sqrt(2); return D


def aug_jpeg(x, a):
    """JPEG simulation on GPU: 8x8 DCT, quantise with the standard luminance table scaled by a random quality, inverse DCT. Applied per channel."""
    n, c, H, W = x.shape; m = _P(n, a["p_jpeg"])
    if not bool(m.any()): return x
    ph, pw = (-H) % 8, (-W) % 8
    xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x
    Hp, Wp = xp.shape[2:]
    q = _U(n, a["jpeg_q"][0], a["jpeg_q"][1]); s = torch.where(q < 50, 5000 / q, 200 - 2 * q)
    Q = ((_LUMA.to(DEV).view(1, 8, 8) * s.view(-1, 1, 1) + 50) / 100).floor().clamp(min=1).view(n, 1, 1, 1, 8, 8)
    D = _dct_mat().to(DEV)
    blk = (xp - 128).view(n, c, Hp // 8, 8, Wp // 8, 8).permute(0, 1, 2, 4, 3, 5)
    co = D @ blk @ D.t()
    co = torch.round(co / Q) * Q
    rec = (D.t() @ co @ D).permute(0, 1, 2, 4, 3, 5).reshape(n, c, Hp, Wp)[:, :, :H, :W] + 128
    rec = rec.clamp(0, 255)                      # a real decoder clamps too
    return torch.where(_v(m), rec, x)


def augment(x, a):
    """x: (n,3,256,256) float 0..255 on DEV -> normalised (n,3,224,224). Order: geometry, grey, window/level, blur, noise, JPEG (as in real acquisition)."""
    with torch.no_grad():
        x = aug_geometric(x, a); x = aug_gray(x, a); x = aug_window(x, a); x = aug_blur(x, a); x = aug_noise(x, a); x = aug_jpeg(x, a)
        return (x.clamp(0, 255) - MEAN) / STD


def to_gpu(xb): return torch.from_numpy(xb).to(DEV).permute(0, 3, 1, 2).float()


# ============================================================================ sampler, model, training
def balanced_batches(src, bs, steps, rng):
    """`steps` index batches with ~equal numbers from every source. Each source is cycled through shuffled queues (sampling without replacement
    until exhausted), so a small source is repeated more often than a big one: that is the intended source balancing."""
    ids = sorted(set(src.tolist())); S = len(ids); base, extra = divmod(bs, S)
    pools = {s: np.where(src == s)[0] for s in ids}; queue = {s: [] for s in ids}
    out = []
    for _ in range(steps):
        b = []
        for j, s in enumerate(ids):
            need = base + (1 if j < extra else 0)
            while len(queue[s]) < need: queue[s] = queue[s] + list(rng.permutation(pools[s]))
            b += queue[s][:need]; queue[s] = queue[s][need:]
        out.append(np.sort(np.array(b)))
    return out


def make_net(arch, n_out, pretrained=True):
    import torchvision
    if arch == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights="DEFAULT" if pretrained else None); m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_out)
    elif arch == "convnext_tiny":
        m = torchvision.models.convnext_tiny(weights="DEFAULT" if pretrained else None); m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_out)
    elif arch == "tiny":   # for CPU tests only
        m = nn.Sequential(nn.Conv2d(3, 8, 3, 2, 1), nn.BatchNorm2d(8), nn.ReLU(), nn.Conv2d(8, 16, 3, 2, 1), nn.BatchNorm2d(16), nn.ReLU(),
                          nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, n_out))
    else:
        raise ValueError(arch)
    return m.to(DEV)


def class_weights(src, y, n_src):
    """binary class weights from the EXPECTED class mix under source-balanced sampling (each source contributes 1/S)."""
    p = np.zeros(2)
    for s in range(n_src):
        m = src == s; p += np.bincount(y[m], minlength=2) / max(m.sum(), 1) / n_src
    return torch.tensor(1.0 / (2 * np.clip(p, 1e-6, None)), dtype=torch.float32, device=DEV)


def fit_multisource(X, y, y4, src, n4, cfg, partial=None, log=print):
    """X uint8 (N,256,256,3); y binary; y4 4-class (-1 ignore); src source id per row. Returns (model, info). `partial`: path of a per-epoch resume file."""
    seed, epochs, bs, a = int(cfg["seed"]), int(cfg["epochs"]), int(cfg["bs"]), cfg["aug"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    n_src = int(src.max()) + 1; use4 = cfg["aux4_w"] > 0 and n4 > 0 and (y4 >= 0).any()
    model = make_net(cfg["arch"], 2 + (n4 if use4 else 0), cfg["pretrained"])
    w = class_weights(src, y, n_src); eta = float(cfg["groupdro_eta"]); spe = math.ceil(len(y) / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=epochs * spe, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=(DEV == "cuda"))
    q = torch.full((n_src,), 1.0 / n_src, device=DEV); ep0 = 0
    if partial and os.path.exists(partial):
        try:
            st = torch.load(partial, map_location=DEV, weights_only=False)
            if st["sig"] == (len(y), epochs, bs, cfg["arch"]):
                model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
                q, ep0 = st["q"].to(DEV), st["epoch"]; log(f"    resumed from epoch {ep0}/{epochs}")
        except Exception as e:
            log(f"    partial checkpoint unusable ({type(e).__name__}); restarting this run")
    yt, y4t, srct = torch.from_numpy(y).to(DEV), torch.from_numpy(y4).to(DEV), torch.from_numpy(src).to(DEV)
    for ep in range(ep0, epochs):
        torch.manual_seed(seed * 1000 + ep); rng = np.random.RandomState(seed * 1000 + ep); model.train(); tot = 0.0
        for idx in balanced_batches(src, bs, spe, rng):
            xb = augment(to_gpu(X[idx]), a); ib = torch.from_numpy(idx).to(DEV)
            yb, sb = yt[ib], srct[ib]
            with torch.autocast(device_type=DEV, dtype=torch.float16, enabled=(DEV == "cuda")):
                out = model(xb)
            out = out.float()
            ce = F.cross_entropy(out[:, :2], yb, reduction="none", label_smoothing=cfg["label_smoothing"]) * w[yb]
            terms, present = [], []
            for s in range(n_src):
                m = sb == s
                if bool(m.any()): terms.append(ce[m].sum() / w[yb[m]].sum()); present.append(s)
            L = torch.stack(terms); pi = torch.tensor(present, device=DEV)
            if eta > 0: q[pi] = q[pi] * torch.exp(eta * L.detach()); q = q / q.sum()
            qq = q[pi] / q[pi].sum(); loss = (qq * L).sum()
            if use4:
                v = y4t[ib] >= 0
                if bool(v.any()): loss = loss + cfg["aux4_w"] * F.cross_entropy(out[v][:, 2:], y4t[ib][v], label_smoothing=cfg["label_smoothing"])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss.detach())
        if ep % max(1, epochs // 10) == 0 or ep == epochs - 1:
            log(f"    epoch {ep + 1}/{epochs} loss {tot / spe:.4f}" + (f" q={np.round(q.cpu().numpy(), 3).tolist()}" if eta > 0 else ""))
        if partial:
            torch.save(dict(sig=(len(y), epochs, bs, cfg["arch"]), model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            scaler=scaler.state_dict(), q=q.cpu(), epoch=ep + 1), partial + ".tmp"); os.replace(partial + ".tmp", partial)
    return model, dict(n_out=2 + (n4 if use4 else 0), source_weights=q.cpu().numpy().tolist(), class_weights=w.cpu().numpy().tolist())


# ============================================================================ scoring + metrics
def softmax(l): e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


class Scorer:
    """fn(X uint8) -> (malignant score in [0,1], default 0/1 decision). thr=None keeps the model's own decision rule (used for the shipped model)."""

    def __init__(self, name, fn, thr=None, valid=()):
        self.name, self.fn, self.thr, self.valid = name, fn, thr, set(valid)

    def __call__(self, X):
        s, p0 = self.fn(X); return s, (p0 if self.thr is None else (s >= self.thr).astype(int))


def binary_metrics(score, y, pred=None):
    """threshold-free: auc, sens_at_spec90 (threshold picked ON THIS SET: optimistic). at the given decisions: sens/spec/bal_acc/f1_macro. ece of the score as a probability."""
    y = np.asarray(y); score = np.asarray(score, float)
    r = dict(n=int(len(y)), n_pos=int(y.sum()))
    if len(set(y.tolist())) == 2:
        r["auc"] = float(roc_auc_score(y, score)); fpr, tpr, _ = roc_curve(y, score); r["sens_at_spec90"] = float(tpr[fpr <= 0.10].max())
    else:
        r["auc"] = r["sens_at_spec90"] = float("nan")
    if pred is not None:
        pred = np.asarray(pred)
        sens = float(((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)) if (y == 1).any() else float("nan")
        spec = float(((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)) if (y == 0).any() else float("nan")
        r.update(sens=sens, spec=spec, bal_acc=float(np.nanmean([sens, spec])), f1_macro=float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)),
                 ece=float(ece(np.c_[1 - score, score], y)))
    return r


def score_in_batches(scorer, X, bs=128):
    s, p = zip(*[scorer(X[k:k + bs]) for k in range(0, len(X), bs)]); return np.concatenate(s), np.concatenate(p)


def evaluate_scorer(scorer, X, y):
    s, p = score_in_batches(scorer, X); return binary_metrics(s, y, p)


def pick_threshold(score, y):
    """operating point on a SOURCE-internal split: maximise balanced accuracy (Youden J). Falls back to 0.5 when a class is missing."""
    if len(set(np.asarray(y).tolist())) < 2: return 0.5
    fpr, tpr, thr = roc_curve(y, score); j = tpr - fpr; k = int(np.argmax(j))
    t = float(thr[k]); return 0.5 if not np.isfinite(t) else min(max(t, 1e-6), 1 - 1e-6)


def noise25(im):
    a = np.asarray(im.convert("RGB"), dtype=np.float32); return Image.fromarray(np.clip(a + np.random.RandomState(0).normal(0, 25, a.shape), 0, 255).astype(np.uint8))


def perturbations():
    from embed_compare import PERTURBATIONS
    d = dict(PERTURBATIONS); d["noise s25"] = noise25; return d


def _load_perturbed(paths, fn, size=SIZE):
    out = np.zeros((len(paths), size, size, 3), np.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            im = im.convert("RGB"); im.load()
        out[i] = np.asarray((fn(im) if fn else im).convert("RGB").resize((size, size), Image.BILINEAR))
    return out


def robustness(scorer, paths, y, n_max=150, seed=0, perts=None):
    """held-out images pushed through each shift (PIL, original resolution) -> macro-F1 / balanced accuracy / AUC at the scorer's fixed decision rule."""
    perts = perts or perturbations(); y = np.asarray(y); rs = np.random.RandomState(seed)
    idx = np.sort(np.concatenate([rs.choice(np.where(y == c)[0], min(int((y == c).sum()), n_max // 2), replace=False) for c in (0, 1) if (y == c).any()]))
    P, Y = [paths[i] for i in idx], y[idx]; res = {}
    for name, fn in [("clean", None)] + list(perts.items()):
        m = evaluate_scorer(scorer, _load_perturbed(P, fn), Y); res[name] = dict(f1=m["f1_macro"], bal_acc=m["bal_acc"], auc=m["auc"])
    f = [v["f1"] for k, v in res.items() if k != "clean"]
    res["_summary"] = dict(n=int(len(idx)), mean_f1=float(np.mean(f)), worst_f1=float(np.min(f)), clean_f1=res["clean"]["f1"])
    return res


# ============================================================================ one run
def estimate_minutes(n_train, cfg, n_eval, n_pert_images, train_ips=300, eval_ips=1200, pert_ips=120):
    """ROUGH T4 estimate (assumed throughput: ~300 img/s training incl. augmentation, ~1200 img/s inference, ~120 img/s PIL load+shift)."""
    return (n_train * cfg["epochs"] / train_ips + n_eval / eval_ips + n_pert_images / pert_ips + 40) / 60.0


def _sig(cfg, run, seed, sizes): return hashlib.md5(json.dumps([cfg, run, seed, sizes], sort_keys=True, default=str).encode()).hexdigest()


def run_experiment(run, sources, cfg, out_dir, cache_dir="/content/cache", robust_n=150, log=print):
    spec = RUNS[run]; cfg = json.loads(json.dumps(cfg))
    if any(s not in sources for s in spec["train"]) or any(g.split(".")[0] not in sources for g in spec["valid"]):
        log(f"[{run}] skipped: needs sources {sorted(set(spec['train']) | {g.split('.')[0] for g in spec['valid']})}"); return None
    os.makedirs(out_dir, exist_ok=True); tag = f"{run}_s{cfg['seed']}"
    rp = os.path.join(out_dir, f"result__{tag}.json")
    sizes = {s: len(sources[s].paths) for s in sources}; sig = _sig(cfg, run, cfg["seed"], sizes)
    if os.path.exists(rp):
        r = json.load(open(rp))
        if r.get("sig") == sig: log(f"[{tag}] cached result"); return r
    t0 = time.time()
    names = spec["train"]; Xs, ys, y4s, ss = [], [], [], []
    for k, nme in enumerate(names):
        S = sources[nme]; i = S.sel("train"); Xs.append(S.X(cache_dir)[i]); ys.append(S.y[i]); y4s.append(S.y4[i]); ss.append(np.full(len(i), k))
    X, y, y4, src = np.concatenate(Xs), np.concatenate(ys), np.concatenate(y4s), np.concatenate(ss)
    n4 = len(sources["A"].classes4) if "A" in names else 0
    log(f"[{tag}] train on {names}: {len(y)} images {np.bincount(src).tolist()} per source | est. ~{estimate_minutes(len(y), cfg, 1500, 3 * 10 * robust_n):.1f} GPU-min on a T4")
    model, info = fit_multisource(X, y, y4, src, n4, cfg, partial=os.path.join(out_dir, f"partial_{tag}.pt"), log=log)
    # ---- calibration + threshold on SOURCE-internal held-out split(s) of the training sources only
    cX = np.concatenate([sources[n].X(cache_dir)[sources[n].sel("calib")] for n in names]); cy = np.concatenate([sources[n].y[sources[n].sel("calib")] for n in names])
    cl = predict(model, cX)[:, :2]; T = float(np.clip(fit_temperature(cl, cy), 0.05, 20.0)); cs = softmax(cl / T)[:, 1]; thr = pick_threshold(cs, cy)
    log(f"    calibration split n={len(cy)}: T={T:.2f}, threshold={thr:.3f}  (fitted on the training sources' internal split, never on a target)")

    def fn(Xb, model=model, T=T):
        l = predict(model, Xb)[:, :2]; s = softmax(l / T)[:, 1]; return s, (s >= 0.5).astype(int)
    scorer = Scorer(f"ours_{run}", fn, thr=thr, valid=spec["valid"])
    gcache, res = {}, dict(run=run, seed=cfg["seed"], sig=sig, cfg=cfg, T=T, thr=thr, train_sources=names, n_train=int(len(y)), n_calib=int(len(cy)), groups={}, robust={}, info=info)

    def G(name):
        if name not in gcache: s, w = name.split("."); gcache[name] = sources[s].group(w, cache_dir)
        return gcache[name]
    for g in spec["valid"]:
        d = G(g); res["groups"][g] = evaluate_scorer(scorer, d["X"], d["y"])
        m = res["groups"][g]; log(f"    {g:7s} n={m['n']:4d} AUC {m['auc']:.3f} | sens@spec90 {m['sens_at_spec90']:.3f} | at calib thr: sens {m['sens']:.3f} spec {m['spec']:.3f} bal_acc {m['bal_acc']:.3f} | ECE {m['ece']:.3f}")
    perts = perturbations()
    for g in spec["robust"]:
        d = G(g); rr = res["robust"][g] = robustness(scorer, d["paths"], d["y"], robust_n, perts=perts); s = rr["_summary"]
        log(f"    robustness {g}: clean F1 {s['clean_f1']:.3f} | shifted mean {s['mean_f1']:.3f} worst {s['worst_f1']:.3f} (noise s15 {rr['noise']['f1']:.3f}, s25 {rr['noise s25']['f1']:.3f})")
    res["seconds"] = round(time.time() - t0)
    torch.save(model.state_dict(), os.path.join(out_dir, f"model_{tag}.pt"))
    json.dump(dict(arch=cfg["arch"], n_out=info["n_out"], T=T, thr=thr, run=run, valid=spec["valid"]), open(os.path.join(out_dir, f"labels_{tag}.json"), "w"), indent=2)
    json.dump(res, open(rp + ".tmp", "w"), indent=1, default=float); os.replace(rp + ".tmp", rp)
    try: os.remove(os.path.join(out_dir, f"partial_{tag}.pt"))
    except OSError: pass
    del model; torch.cuda.empty_cache(); log(f"[{tag}] done in {res['seconds']}s")
    return res


def load_scorer(out_dir, tag):
    meta = json.load(open(os.path.join(out_dir, f"labels_{tag}.json")))
    model = make_net(meta["arch"], meta["n_out"], False); model.load_state_dict(torch.load(os.path.join(out_dir, f"model_{tag}.pt"), map_location=DEV, weights_only=True)); model.eval()

    def fn(Xb):
        s = softmax(predict(model, Xb)[:, :2] / meta["T"])[:, 1]; return s, (s >= 0.5).astype(int)
    return Scorer(f"ours_{tag}", fn, thr=meta["thr"], valid=meta["valid"])


def run_all(out_dir, ct_csv, iqoth_root=None, manifest_csv=None, runs=("A2B", "B2A", "AB"), seeds=(0, 1), cfg=None, cache_dir="/content/cache", robust_n=150):
    """Everything under `out_dir` (put it on Drive: finished runs and per-epoch partials are resumed after a disconnect)."""
    if out_dir.startswith("/content/drive") and not os.path.ismount("/content/drive"):
        raise RuntimeError("Google Drive is not mounted: run drive.mount('/content/drive') first (otherwise results are lost on reset).")
    c = json.loads(json.dumps(DEFAULT_CFG)); c.update(cfg or {})
    srcs = load_sources(ct_csv, iqoth_root, manifest_csv, c["n_blocks"], c["embargo"])
    print(f"device={DEV} arch={c['arch']} epochs={c['epochs']} seeds={list(seeds)} runs={list(runs)}")
    tot = sum(estimate_minutes(sum(len(srcs[s].sel('train')) for s in RUNS[r]["train"] if s in srcs), c, 1500, 3 * 10 * robust_n) for r in runs if all(s in srcs for s in RUNS[r]["train"])) * len(seeds)
    print(f"ROUGH total GPU time estimate: ~{tot:.0f} min on a free T4 (assumes ~300 img/s training; finished runs are skipped)")
    results = []
    for sd in seeds:
        for r in runs:
            cc = json.loads(json.dumps(c)); cc["seed"] = int(sd)
            x = run_experiment(r, srcs, cc, out_dir, cache_dir, robust_n)
            if x: results.append(x)
    return summarize(out_dir)


def summarize(out_dir):
    rows = []
    for f in sorted(os.listdir(out_dir)):
        if f.startswith("result__") and f.endswith(".json"):
            r = json.load(open(os.path.join(out_dir, f)))
            for g, m in r["groups"].items():
                d = dict(run=r["run"], group=g, seed=r["seed"], **{k: m.get(k) for k in ("n", "auc", "sens_at_spec90", "sens", "spec", "bal_acc", "ece")})
                rb = r["robust"].get(g)
                if rb: d.update(clean_f1=rb["_summary"]["clean_f1"], shift_mean_f1=rb["_summary"]["mean_f1"], shift_worst_f1=rb["_summary"]["worst_f1"], noise25_f1=rb["noise s25"]["f1"])
                rows.append(d)
    if not rows: print("no results yet"); return None
    df = pd.DataFrame(rows); num = [c for c in df.columns if c not in ("run", "group", "seed", "n")]
    agg = df.groupby(["run", "group"]).agg({**{c: ["mean", "std"] for c in num}, "seed": "count"})
    agg.columns = [f"{a}_{b}" if b in ("mean", "std") else "n_seeds" for a, b in agg.columns]
    agg = agg.reset_index(); agg.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\n=== multi-source results (LAST epoch, mean over seeds; _std = seed std) ===")
    print("A2B/B2A rows on the OTHER source are the cross-site numbers. AB rows are only valid on the held-out A.test / B.test (B.test = block proxy).")
    print(agg.round(3).to_string(index=False)); return agg


# ============================================================================ shipped model on the same groups
def load_shipped(weights_dir, dataset="ct", use_temperature=True):
    meta = json.load(open(os.path.join(weights_dir, f"labels_{dataset}.json"))); classes = meta["classes"]
    ni = [i for i, c in enumerate(classes) if "normal" in str(c).lower()][0]
    model = make_net(meta.get("arch", "efficientnet_b0"), len(classes), False)
    model.load_state_dict(torch.load(os.path.join(weights_dir, f"model_{dataset}.pt"), map_location=DEV, weights_only=True), strict=True); model.eval()
    T = float(meta.get("temperature", 1.0)) if use_temperature and meta.get("calibrated") else 1.0

    def fn(Xb):
        p = softmax(predict(model, Xb) / T); return 1.0 - p[:, ni], (p.argmax(1) != ni).astype(int)   # decision = the shipped argmax rule (non-normal => positive)
    return Scorer("shipped", fn, thr=None)


def compare_to_shipped(sources, weights_dir, ours=(), out_dir=None, groups=("A.test", "B.all", "B.test"), robust_n=150, cache_dir="/content/cache", dataset="ct", log=print):
    """Same images, same metrics for the shipped model and for every `ours` Scorer (see load_scorer). A model is only scored on groups it never saw:
    shipped = A.test, B.* (its training used all A dev images, so A.all is excluded); ours = Scorer.valid. Returns (metrics_df, robustness_df)."""
    shipped = load_shipped(weights_dir, dataset); shipped.valid = {g for g in groups if not g.startswith("A") or g == "A.test"}
    rows, rob, gc = [], [], {}
    for sc in [shipped, *ours]:
        for g in groups:
            if g not in sc.valid or g.split(".")[0] not in sources: continue
            if g not in gc: s, w = g.split("."); gc[g] = sources[s].group(w, cache_dir)
            d = gc[g]; m = evaluate_scorer(sc, d["X"], d["y"]); rows.append(dict(model=sc.name, group=g, **m))
            r = robustness(sc, d["paths"], d["y"], robust_n); rob.append(dict(model=sc.name, group=g, **{k: v["f1"] for k, v in r.items() if k != "_summary"}, **{"shift_mean": r["_summary"]["mean_f1"], "shift_worst": r["_summary"]["worst_f1"]}))
    M, R = pd.DataFrame(rows), pd.DataFrame(rob)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    log("\n=== same images, same metrics (shipped = argmax rule; ours = threshold from the source-internal calibration split) ===")
    log(M.round(3).to_string(index=False)); log("\nmacro-F1 under each shift (fixed decision rule):"); log(R.round(3).to_string(index=False))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True); M.to_csv(os.path.join(out_dir, "compare_metrics.csv"), index=False); R.to_csv(os.path.join(out_dir, "compare_robustness.csv"), index=False)
    return M, R
