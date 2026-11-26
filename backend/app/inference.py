"""Model registry (loads the EfficientNet-B0 classifiers) and conversion of logits -> validated Prediction."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from .config import CANONICAL_LABELS, DISPLAY_NAMES, MODALITY_ARTIFACTS, Settings
from .ood import OodStats, load_ood
from .preprocess import to_array
from .schemas import ClassProbability, InputCheck, ModelInfo, Prediction


@dataclass
class Inference:
    logits: np.ndarray
    input_check: InputCheck


class Registry(Protocol):
    def modalities(self) -> list[str]: ...
    def info(self, modality: str) -> ModelInfo: ...
    def infer(self, modality: str, image: Image.Image) -> Inference: ...


def softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def make_prediction(info: ModelInfo, logits: np.ndarray, settings: Settings) -> tuple[Prediction, list[str]]:
    """Calibrated probabilities -> contract object + review reasons. Pure function, easy to test."""
    if len(logits) != len(info.classes):
        raise ValueError(f"model produced {len(logits)} logits for {len(info.classes)} classes")
    probs = softmax(logits, info.temperature)
    order = np.argsort(-probs, kind="stable")
    ranked = [ClassProbability(label=info.classes[i], display_name=DISPLAY_NAMES[info.classes[i]],
                               probability=round(float(probs[i]), 6)) for i in order]
    top, second = ranked[0], ranked[1]
    pred = Prediction(label=top.label, display_name=top.display_name, confidence=top.probability,
                      margin=round(top.probability - second.probability, 6), probabilities=ranked)
    reasons: list[str] = []
    if pred.confidence < settings.review_threshold:
        reasons.append("low_confidence")
    if pred.margin < settings.ambiguity_margin:
        reasons.append("ambiguous_top_two")
    return pred, reasons


def check_input(ood: OodStats | None, feature: np.ndarray) -> InputCheck:
    if ood is None:
        return InputCheck(status="unchecked")
    score = ood.score(feature)
    return InputCheck(status="out_of_distribution" if ood.is_ood(score) else "in_distribution",
                      score=round(score, 4), threshold=round(ood.threshold, 4))


@dataclass
class _Bundle:
    info: ModelInfo
    module: Any
    resize: int
    crop: int
    mean: list[float]
    std: list[float]
    ood: OodStats | None = None


class ModelRegistry:
    def __init__(self, bundles: dict[str, _Bundle]):
        self._b = bundles

    def modalities(self) -> list[str]:
        return list(self._b)

    def info(self, modality: str) -> ModelInfo:
        return self._b[modality].info

    def infer(self, modality: str, image: Image.Image) -> Inference:
        import torch  # lazy: schemas/preprocess/tests never need torch
        b = self._b[modality]
        x = torch.from_numpy(to_array(image, b.resize, b.crop, b.mean, b.std)).unsqueeze(0)
        with torch.inference_mode():
            m = b.module  # same computation as torchvision's EfficientNet.forward, but we keep the pooled features
            feat = m.avgpool(m.features(x)).flatten(1)
            logits = m.classifier(feat)
        return Inference(logits[0].float().cpu().numpy(), check_input(b.ood, feat[0].float().cpu().numpy()))

    @classmethod
    def load(cls, settings: Settings) -> "ModelRegistry":
        import torch
        import torchvision

        torch.set_num_threads(settings.torch_threads)
        bundles: dict[str, _Bundle] = {}
        for modality, stem in MODALITY_ARTIFACTS.items():
            weights, meta_path = settings.models_dir / f"model_{stem}.pt", settings.models_dir / f"labels_{stem}.json"
            if not weights.exists() or not meta_path.exists():
                raise FileNotFoundError(f"missing {weights.name} / {meta_path.name} in {settings.models_dir}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta["arch"] != "efficientnet_b0":
                raise ValueError(f"{meta_path.name}: unsupported arch {meta['arch']!r}")
            canonical = [CANONICAL_LABELS[c] for c in meta["classes"]]
            m = torchvision.models.efficientnet_b0(weights=None)
            m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, len(canonical))
            m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
            m.eval()
            info = ModelInfo(
                modality=modality, name=f"onco-{stem}-effnet-b0", architecture=meta["arch"],
                version=_sha256_file(weights)[:12], classes=canonical,
                calibrated=bool(meta.get("calibrated", False)), temperature=float(meta.get("temperature", 1.0)),
            )
            ood = load_ood(settings.models_dir / f"ood_{stem}.npz")
            if ood is not None and ood.means.shape[1] != m.classifier[1].in_features:
                raise ValueError(f"ood_{stem}.npz has {ood.means.shape[1]} features, model has {m.classifier[1].in_features}")
            bundles[modality] = _Bundle(info, m, int(meta["resize"]), int(meta["input_size"]), meta["mean"], meta["std"], ood)
        return cls(bundles)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
