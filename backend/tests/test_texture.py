"""Texture check: blank / smoothly shaded images are rejected before the model runs."""
import io
import json

import numpy as np
import pytest
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.preprocess import load_texture_limits, texture_score
from app.schemas import ErrorResponse

from conftest import FakeRegistry


def _png(arr) -> bytes:
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "PNG")
    return b.getvalue()


def _noisy(seed=0, size=300):
    return np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)


def _client(tmp_path, limits):
    (tmp_path / "input_limits.json").write_text(json.dumps(limits))
    from fastapi.testclient import TestClient
    return TestClient(create_app(FakeRegistry(), Settings(models_dir=tmp_path)), raise_server_exceptions=False)


def test_score_orders_blank_smooth_and_detailed_images():
    solid = Image.fromarray(np.full((300, 300, 3), 120, np.uint8))
    ramp = Image.fromarray(np.broadcast_to(np.linspace(0, 255, 300, dtype=np.uint8)[None, :, None], (300, 300, 3)).copy())
    assert texture_score(solid) == 0.0
    assert texture_score(ramp) < 1.0 < texture_score(Image.fromarray(_noisy()))


def test_blank_image_rejected_but_detailed_image_accepted(tmp_path):
    with _client(tmp_path, {"ct": 1.0, "histology": 1.0}) as c:
        blank = c.post("/v1/predict/ct", files={"file": ("a.png", _png(np.full((300, 300, 3), 120, np.uint8)), "image/png")})
        body = ErrorResponse.model_validate(blank.json())
        assert blank.status_code == 422 and body.error.code == "no_image_detail"
        ok = c.post("/v1/predict/ct", files={"file": ("a.png", _png(_noisy()), "image/png")})
        assert ok.status_code == 200
        # not overridable: allow_ood only relaxes the distance guard
        again = c.post("/v1/predict/ct?allow_ood=true", files={"file": ("a.png", _png(np.full((300, 300, 3), 120, np.uint8)), "image/png")})
        assert again.status_code == 422 and again.json()["error"]["code"] == "no_image_detail"


def test_limits_apply_per_modality(tmp_path):
    with _client(tmp_path, {"ct": 1.0}) as c:  # no histology limit => histology is not texture-checked
        flat = {"file": ("a.png", _png(np.full((300, 300, 3), 120, np.uint8)), "image/png")}
        assert c.post("/v1/predict/histology", files=flat).status_code == 200


def test_missing_limits_file_disables_the_check(tmp_path):
    assert load_texture_limits(tmp_path) == {}


@pytest.mark.parametrize("bad", [{"ct": 0}, {"ct": -1.0}, {"histology": float("nan")}])
def test_invalid_limits_are_refused(tmp_path, bad):
    (tmp_path / "input_limits.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_texture_limits(tmp_path)
