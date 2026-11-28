import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.inference import Inference  # noqa: E402
from app.main import create_app  # noqa: E402
from app.schemas import DetectorInfo, InputCheck, ModelInfo  # noqa: E402

CT_CLASSES = ["normal", "malignant"]
HIST_CLASSES = ["adenocarcinoma", "normal", "squamous_cell_carcinoma"]


class FakeRegistry:
    """Deterministic stand-in for the real models: returns logits = log(probs) (so softmax(T=1) == probs).

    CT is a 2-class detector [normal, malignant]; like the real one it also reports a DetectorInfo
    (score = log-odds of "malignant", threshold 0, so sigmoid(score - threshold) == P(malignant)).
    Histology is a 3-class classifier [adenocarcinoma, normal, squamous_cell_carcinoma]."""

    def __init__(self, ct_probs=(0.10, 0.90), hist_probs=(0.05, 0.90, 0.05), input_check=None):
        self.probs = {"ct": np.array(ct_probs), "histology": np.array(hist_probs)}
        self.input_check = input_check or InputCheck(status="in_distribution", score=100.0, threshold=150.0)
        self.infos = {
            "ct": ModelInfo(modality="ct", name="fake-ct", architecture="dinov2-base + linear head", version="0" * 12,
                            classes=CT_CLASSES, calibrated=False, temperature=1.0),
            "histology": ModelInfo(modality="histology", name="fake-hist", architecture="efficientnet_b0", version="1" * 12,
                                   classes=HIST_CLASSES, calibrated=False, temperature=1.0),
        }

    def modalities(self):
        return ["ct", "histology"]

    def info(self, modality):
        return self.infos[modality]

    def infer(self, modality, image):
        p = self.probs[modality]
        detector = None
        if modality == "ct":
            detector = DetectorInfo(score=round(float(np.log(p[1] / p[0])), 6), threshold=0.0)
        return Inference(np.log(p), self.input_check, detector)


def png_bytes(size=(128, 128), mode="RGB", color=(120, 60, 200), fmt="PNG") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color if mode == "RGB" else 128).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def settings(tmp_path):
    # isolated models dir: the real models/ folder may hold input_limits.json, which would reject these flat-colour test images
    return Settings(max_upload_bytes=200_000, models_dir=tmp_path / "no_models")


@pytest.fixture()
def make_client(settings):
    from fastapi.testclient import TestClient

    def _make(registry=None):
        return TestClient(create_app(registry or FakeRegistry(), settings), raise_server_exceptions=False)
    return _make


@pytest.fixture()
def client(make_client):
    with make_client() as c:
        yield c
