"""Model registry (loads the EfficientNet-B0 classifiers) and conversion of logits -> validated Prediction."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from .config import CANONICAL_LABELS, DINO_HEAD_STEM, DINO_HUB_ID, DISPLAY_NAMES, MODALITY_ARTIFACTS, Settings, display_name
from .dino import DinoDetector, DinoEmbedder, load_artifacts, load_subtype, load_window_probe, resolve_encoder_source
from .ood import OodStats, load_ood
from .preprocess import to_array
from .schemas import ClassProbability, DetectorInfo, InputCheck, ModelInfo, Prediction, SubtypeInfo


@dataclass
class Inference:
    logits: np.ndarray
    input_check: InputCheck
    detector: DetectorInfo | None = None   # only the CT detector reports a raw score
    subtype: SubtypeInfo | None = None     # CT: which cancer type it resembles; only when the detector flagged malignancy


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
    ranked = [ClassProbability(label=info.classes[i], display_name=display_name(info.modality, info.classes[i]),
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
    module: Any = None          # EfficientNet (histology); None for the CT detector
    resize: int = 0
    crop: int = 0
    mean: list[float] | None = None
    std: list[float] | None = None
    ood: Any = None             # OodStats or KnnGuard (same score / is_ood / threshold interface)
    detector: DinoDetector | None = None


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
        if b.detector is not None:   # CT: frozen DINOv2 -> linear score. logits = [0, score - threshold] so softmax gives sigmoid(score - threshold) for "malignant"
            score, feature = b.detector.infer(image)
            thr = b.detector.head.threshold
            check = check_input(b.detector.guard, feature)
            probe = b.detector.window_probe
            if probe is not None:
                p = probe.probability(feature)
                check = check.model_copy(update=dict(window="lung" if p >= probe.threshold else "not_lung", window_probability=round(p, 4), window_threshold=probe.threshold))
            return Inference(np.array([0.0, score - thr]), check,
                             DetectorInfo(score=round(score, 6), threshold=round(thr, 6)), _subtype_hint(b.detector, score, feature))
        x = torch.from_numpy(to_array(image, b.resize, b.crop, b.mean, b.std)).unsqueeze(0)
        with torch.inference_mode():
            m = b.module  # same computation as torchvision's EfficientNet.forward, but we keep the pooled features
            feat = m.avgpool(m.features(x)).flatten(1)
            logits = m.classifier(feat)
        return Inference(logits[0].float().cpu().numpy(), check_input(b.ood, feat[0].float().cpu().numpy()))

    @staticmethod
    def _load_ct(settings: Settings) -> _Bundle:
        art = load_artifacts(settings.models_dir, DINO_HEAD_STEM)          # raises when the export is missing: CT is never silently served by an old model
        source, revision = resolve_encoder_source(settings.models_dir, settings.dino_path, DINO_HUB_ID)
        det = DinoDetector(DinoEmbedder(source), art, revision, load_subtype(settings.models_dir), load_window_probe(settings.models_dir))   # subtype head and window probe are optional files
        info = ModelInfo(modality="ct", name="onco-ct-dinov2-linear", architecture="dinov2-base + linear head",
                         version=art.version, classes=["normal", "malignant"], calibrated=False, temperature=1.0)
        return _Bundle(info=info, ood=art.guard, detector=det)

    @classmethod
    def load(cls, settings: Settings) -> "ModelRegistry":
        import torch
        import torchvision

        torch.set_num_threads(settings.torch_threads)
        bundles: dict[str, _Bundle] = {"ct": cls._load_ct(settings)}      # CT first: it is the modality the app leads with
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


def _subtype_hint(det: DinoDetector, score: float, feature: np.ndarray) -> SubtypeInfo | None:
    """Only for a slice the detector flagged: which cancer type it resembles. Not validated outside the Kaggle dataset (see SubtypeInfo)."""
    if det.subtype is None or score <= det.head.threshold:
        return None
    p = det.subtype.probs(feature); order = np.argsort(-p, kind="stable")
    ranked = [ClassProbability(label=det.subtype.classes[i], display_name=DISPLAY_NAMES[det.subtype.classes[i]], probability=round(float(p[i]), 6)) for i in order]
    drift = 1.0 - sum(c.probability for c in ranked)
    ranked[0] = ranked[0].model_copy(update={"probability": round(ranked[0].probability + drift, 6)})   # rounding must not break the sum-to-1 invariant
    return SubtypeInfo(label=ranked[0].label, display_name=ranked[0].display_name, probabilities=ranked,
                       provisional=det.subtype.provisional, temperature=det.subtype.temperature)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
