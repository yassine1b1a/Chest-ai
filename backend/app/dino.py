"""CT malignancy detector: frozen DINOv2 embeddings -> numpy-only linear head, plus a kNN out-of-distribution guard.

The head and the guard are exported by training/dino_final.ipynb (models/dino_head_ct.npz + .json). The embedding recipe MUST match training:
  AutoImageProcessor (resize 256, centre crop 224, ImageNet normalisation) -> DINOv2 last_hidden_state -> concat(CLS, mean of patch tokens) = 1536-d
  -> L2-normalise -> standardise with the training mean/scale -> linear score. malignant when score > threshold.
The score is a logit-like value, not a calibrated probability.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

EMBED_DIM = 1536


def _l2(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


@dataclass(frozen=True)
class LinearHead:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    threshold: float

    def score(self, embedding: np.ndarray) -> float:
        z = (_l2(np.asarray(embedding, dtype=np.float64)) - self.mean) / self.scale
        return float(z @ self.coef + self.intercept)


@dataclass(frozen=True)
class KnnGuard:
    """Distance to the k nearest training embeddings (1 - mean cosine similarity). Same interface as ood.OodStats (score / is_ood / threshold)."""
    ref: np.ndarray        # (N, D) L2-normalised float32
    k: int
    threshold: float

    def score(self, feature: np.ndarray) -> float:
        sims = self.ref @ _l2(np.asarray(feature, dtype=np.float32))
        return float(1.0 - np.partition(sims, -self.k)[-self.k:].mean())

    def is_ood(self, score: float) -> bool:
        return score > self.threshold


@dataclass(frozen=True)
class DetectorArtifacts:
    head: LinearHead
    guard: KnnGuard
    meta: dict
    version: str           # first 12 hex chars of the sha256 of dino_head_ct.npz


def load_artifacts(models_dir: Path, stem: str = "dino_head_ct") -> DetectorArtifacts:
    npz, meta_path = Path(models_dir) / f"{stem}.npz", Path(models_dir) / f"{stem}.json"
    if not npz.exists() or not meta_path.exists():
        raise FileNotFoundError(f"missing {npz.name} / {meta_path.name} in {models_dir} (export them from training/dino_final.ipynb)")
    z = np.load(npz)
    mean, scale, coef = (z[k].astype(np.float64) for k in ("mean", "scale", "coef"))
    for name, a in (("mean", mean), ("scale", scale), ("coef", coef)):
        if a.shape != (EMBED_DIM,) or not np.isfinite(a).all():
            raise ValueError(f"{npz.name}: '{name}' must be a finite vector of length {EMBED_DIM}")
    if (scale <= 0).any():
        raise ValueError(f"{npz.name}: 'scale' must be positive")
    intercept, threshold = float(z["intercept"]), float(z["threshold"])
    ref, g_thr, k = z["guard_ref"], float(z["guard_threshold"]), int(z["guard_k"])
    if ref.ndim != 2 or ref.shape[1] != EMBED_DIM or len(ref) <= k or not np.isfinite(ref.astype(np.float32)).all():
        raise ValueError(f"{npz.name}: malformed guard reference")
    if not (np.isfinite([intercept, threshold, g_thr]).all() and g_thr > 0 and k >= 1):
        raise ValueError(f"{npz.name}: malformed scalars")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("classes") != ["normal", "malignant"]:
        raise ValueError(f"{meta_path.name}: classes must be ['normal', 'malignant']")
    version = hashlib.sha256(npz.read_bytes()).hexdigest()[:12]
    return DetectorArtifacts(LinearHead(mean, scale, coef, intercept, threshold), KnnGuard(_l2(ref.astype(np.float32)), k, g_thr), meta, version)


def resolve_encoder_source(models_dir: Path, configured: str = "", hub_id: str = "facebook/dinov2-base") -> tuple[str, str]:
    """-> (source for from_pretrained, human-readable revision). Prefers a local pinned snapshot so a deployment never silently follows `main`."""
    for cand in (Path(configured) if configured else None, Path(models_dir) / "dinov2-base"):
        if cand is not None and (cand / "config.json").exists():
            rev = cand / "PINNED_REVISION.txt"
            return str(cand), rev.read_text().strip() if rev.exists() else "local"
    return hub_id, "hub:main (NOT pinned: bundle a local snapshot for deployment)"


class DinoEmbedder:
    def __init__(self, source: str):
        from transformers import AutoImageProcessor, AutoModel  # lazy: tests and the histology-only paths never need transformers

        self.processor = AutoImageProcessor.from_pretrained(source)
        self.model = AutoModel.from_pretrained(source).eval()

    def __call__(self, image: Image.Image) -> np.ndarray:
        import torch

        x = self.processor(images=[image.convert("RGB")], return_tensors="pt")["pixel_values"]
        with torch.inference_mode():
            h = self.model(pixel_values=x).last_hidden_state
            return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)[0].float().cpu().numpy()


CANCER_TYPES = ("adenocarcinoma", "large_cell_carcinoma", "squamous_cell_carcinoma")


@dataclass(frozen=True)
class SubtypeHead:
    """Multinomial linear head over the three cancer types, on the SAME DINOv2 embedding. Trained on the Kaggle CT cancers only (training/dino_subtype.py);
    never validated on another hospital. logits = coef @ ((l2(E) - mean) / scale) + intercept; probabilities = softmax(logits / temperature)."""
    classes: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray        # (K, D)
    intercept: np.ndarray   # (K,)
    temperature: float
    provisional: bool
    version: str

    def probs(self, embedding: np.ndarray) -> np.ndarray:
        z = (_l2(np.asarray(embedding, dtype=np.float64)) - self.mean) / self.scale
        logits = (self.coef @ z + self.intercept) / self.temperature
        e = np.exp(logits - logits.max())
        return e / e.sum()


def load_subtype(models_dir: Path, stem: str = "dino_subtype_ct") -> SubtypeHead | None:
    """Optional: returns None when the files are absent (the app then simply has no subtype hint). A malformed file raises."""
    npz, meta_path = Path(models_dir) / f"{stem}.npz", Path(models_dir) / f"{stem}.json"
    if not npz.exists() or not meta_path.exists():
        return None
    z, meta = np.load(npz), json.loads(meta_path.read_text(encoding="utf-8"))
    classes = tuple(meta.get("classes", ()))
    if classes != CANCER_TYPES:
        raise ValueError(f"{meta_path.name}: classes must be exactly {list(CANCER_TYPES)} in this order")
    mean, scale, coef, intercept = (z[k].astype(np.float64) for k in ("mean", "scale", "coef", "intercept"))
    if mean.shape != (EMBED_DIM,) or scale.shape != (EMBED_DIM,) or coef.shape != (3, EMBED_DIM) or intercept.shape != (3,):
        raise ValueError(f"{npz.name}: unexpected array shapes")
    if not all(np.isfinite(a).all() for a in (mean, scale, coef, intercept)) or (scale <= 0).any():
        raise ValueError(f"{npz.name}: non-finite values or non-positive scale")
    temperature = float(meta.get("temperature", 1.0))
    if not (np.isfinite(temperature) and temperature > 0):
        raise ValueError(f"{meta_path.name}: temperature must be positive")
    return SubtypeHead(classes, mean, scale, coef, intercept, temperature, bool(meta.get("provisional", False)), hashlib.sha256(npz.read_bytes()).hexdigest()[:12])


@dataclass(frozen=True)
class WindowProbe:
    """Does the slice look like a LUNG-window rendering? Linear head on the SAME embedding (training/window_probe.py). The detector's output depends on the CT window,
    so a mediastinal or wide-window slice must not be answered as if it were a lung-window one. Trained on one source (TCIA, 25 patients): a screen, not a measurement."""
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    threshold: float = 0.5   # probability of "lung window" below which the slice is called not_lung

    def probability(self, embedding: np.ndarray) -> float:
        z = (_l2(np.asarray(embedding, dtype=np.float64)) - self.mean) / self.scale
        return float(1.0 / (1.0 + np.exp(-(z @ self.coef + self.intercept))))


def load_window_probe(models_dir: Path, stem: str = "ct_window_probe") -> WindowProbe | None:
    """Optional: None when the files are absent (the response then says window = unchecked). A malformed file raises. deploy/build-space.ps1 requires it for deployments."""
    npz, meta_path = Path(models_dir) / f"{stem}.npz", Path(models_dir) / f"{stem}.json"
    if not npz.exists() or not meta_path.exists():
        return None
    z, meta = np.load(npz), json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("classes") != ["not_lung_window", "lung_window"]:
        raise ValueError(f"{meta_path.name}: classes must be ['not_lung_window', 'lung_window']")
    mean, scale, coef = (z[k].astype(np.float64) for k in ("mean", "scale", "coef"))
    intercept, threshold = float(z["intercept"]), float(meta.get("threshold", 0.5))
    if any(a.shape != (EMBED_DIM,) or not np.isfinite(a).all() for a in (mean, scale, coef)) or (scale <= 0).any():
        raise ValueError(f"{npz.name}: vectors must be finite, length {EMBED_DIM}, with positive scale")
    if not (np.isfinite(intercept) and 0.0 < threshold < 1.0):
        raise ValueError(f"{meta_path.name}: malformed scalars")
    return WindowProbe(mean, scale, coef, intercept, threshold)


class DinoDetector:
    def __init__(self, embed: Callable[[Image.Image], np.ndarray], artifacts: DetectorArtifacts, encoder_revision: str = "", subtype: SubtypeHead | None = None,
                 window_probe: WindowProbe | None = None):
        self.embed, self.head, self.guard, self.meta, self.version, self.encoder_revision = embed, artifacts.head, artifacts.guard, artifacts.meta, artifacts.version, encoder_revision
        self.subtype = subtype
        self.window_probe = window_probe

    def infer(self, image: Image.Image) -> tuple[float, np.ndarray]:
        feature = self.embed(image)
        if feature.shape != (EMBED_DIM,):
            raise ValueError(f"embedding has shape {feature.shape}, expected ({EMBED_DIM},)")
        return self.head.score(feature), feature
