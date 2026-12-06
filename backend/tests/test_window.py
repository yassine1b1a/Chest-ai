"""CT window probe (schema 1.8): a slice that does not look like a lung-window rendering is not answered, because the detector's output depends on the CT window."""
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

torch = pytest.importorskip("torch")  # ModelRegistry.infer imports torch lazily

from app.config import Settings  # noqa: E402
from app.dino import EMBED_DIM, DetectorArtifacts, DinoDetector, KnnGuard, LinearHead, WindowProbe, load_window_probe  # noqa: E402
from app.inference import ModelRegistry, _Bundle  # noqa: E402
from app.main import create_app  # noqa: E402
from app.report import TemplateReporter  # noqa: E402
from app.schemas import CaseResponse, ErrorResponse, InputCheck, ModelInfo, PredictionResponse  # noqa: E402

from conftest import FakeRegistry, png_bytes  # noqa: E402

GOOD = dict(status="in_distribution", score=100.0, threshold=150.0)
NOT_LUNG = InputCheck(**GOOD, window="not_lung", window_probability=0.02, window_threshold=0.5)
LUNG = InputCheck(**GOOD, window="lung", window_probability=0.97, window_threshold=0.5)


class WindowFake(FakeRegistry):
    """CT carries the given window verdict; histology has no window concept (always unchecked)."""
    def infer(self, modality, image):
        inf = super().infer(modality, image)
        if modality == "histology":
            inf.input_check = InputCheck(status="in_distribution", score=100.0, threshold=150.0)
        return inf


# ---------------------------------------------------------------- contract
def test_window_fields_must_agree_with_the_verdict():
    assert InputCheck(**GOOD).window == "unchecked"
    for bad in (dict(window="lung", window_probability=0.2, window_threshold=0.5), dict(window="not_lung", window_probability=0.9, window_threshold=0.5),
                dict(window="lung"), dict(window="unchecked", window_probability=0.9), dict(window="lung", window_probability=1.4, window_threshold=0.5)):
        with pytest.raises(ValidationError):
            InputCheck(**GOOD, **bad)


# ---------------------------------------------------------------- the probe itself
def _probe(logit_at_e0: float) -> WindowProbe:
    coef = np.zeros(EMBED_DIM); coef[0] = 1.0
    return WindowProbe(np.zeros(EMBED_DIM), np.ones(EMBED_DIM), coef, intercept=logit_at_e0 - 1.0)


def test_probe_probability_is_a_sigmoid_of_the_linear_score():
    e = np.zeros(EMBED_DIM, np.float32); e[0] = 3.0                      # L2-normalised inside: z = e_0
    assert _probe(2.0).probability(e) == pytest.approx(1 / (1 + np.exp(-2.0)), abs=1e-9)
    assert _probe(-4.0).probability(e) < 0.02


def _registry(probe):
    emb = np.zeros(EMBED_DIM, np.float32); emb[0] = 1.0
    head = LinearHead(np.zeros(EMBED_DIM), np.ones(EMBED_DIM), np.eye(EMBED_DIM)[0], intercept=0.0, threshold=0.0)
    art = DetectorArtifacts(head, KnnGuard(np.tile(emb, (8, 1)), 3, 0.3), {"classes": ["normal", "malignant"]}, "a" * 12)
    info = ModelInfo(modality="ct", name="t", architecture="dinov2-base + linear head", version="a" * 12, classes=["normal", "malignant"], calibrated=False, temperature=1.0)
    return ModelRegistry({"ct": _Bundle(info=info, ood=art.guard, detector=DinoDetector(lambda im: emb, art, "t", None, probe))})


@pytest.mark.parametrize("logit,verdict", [(3.0, "lung"), (-3.0, "not_lung")])
def test_registry_reports_the_window_verdict(logit, verdict):
    ic = _registry(_probe(logit)).infer("ct", Image.new("RGB", (64, 64))).input_check
    assert ic.window == verdict and ic.window_threshold == 0.5 and 0 <= ic.window_probability <= 1


def test_without_a_probe_the_window_is_unchecked():
    ic = _registry(None).infer("ct", Image.new("RGB", (64, 64))).input_check
    assert ic.window == "unchecked" and ic.window_probability is None


# ---------------------------------------------------------------- loading
def _write(tmp_path, classes=("not_lung_window", "lung_window"), dim=EMBED_DIM, scale=1.0):
    np.savez(tmp_path / "ct_window_probe.npz", mean=np.zeros(dim), scale=np.full(dim, scale), coef=np.ones(dim), intercept=np.float64(0.0))
    (tmp_path / "ct_window_probe.json").write_text('{"classes": %s, "threshold": 0.5}' % str(list(classes)).replace("'", '"'), encoding="utf-8")


def test_loading_is_optional_but_strict(tmp_path):
    assert load_window_probe(tmp_path) is None                            # absent -> the response says "unchecked"
    _write(tmp_path); assert isinstance(load_window_probe(tmp_path), WindowProbe)
    for kw in (dict(classes=("a", "b")), dict(dim=10), dict(scale=0.0)):
        _write(tmp_path, **kw)
        with pytest.raises(ValueError):
            load_window_probe(tmp_path)


def test_the_real_probe_loads_when_present():
    p = Settings().models_dir
    if not (p / "ct_window_probe.npz").exists():
        pytest.skip("models/ct_window_probe.npz not present (export it with training/window_probe.py)")
    assert load_window_probe(p) is not None


# ---------------------------------------------------------------- API
def test_not_lung_window_is_refused_with_a_clear_message(make_client):
    with make_client(WindowFake(input_check=NOT_LUNG)) as c:
        r = c.post("/v1/predict/ct", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 422 and ErrorResponse.model_validate(r.json()).error.code == "unsuitable_window"
    m = r.json()["error"]["message"]
    assert "lung" in m and "window" in m and "no prediction was made" in m


def test_lung_window_passes_and_histology_is_never_window_checked(make_client):
    with make_client(WindowFake(input_check=LUNG)) as c:
        ct = PredictionResponse.model_validate(c.post("/v1/predict/ct", files={"file": ("a.png", png_bytes(), "image/png")}).json())
        h = PredictionResponse.model_validate(c.post("/v1/predict/histology", files={"file": ("a.png", png_bytes(), "image/png")}).json())
    assert ct.input_check.window == "lung" and "unsuitable_window" not in ct.review_reasons and h.input_check.window == "unchecked"


def test_override_returns_the_result_but_forces_review(make_client):
    with make_client(WindowFake(input_check=NOT_LUNG)) as c:
        r = c.post("/v1/predict/ct?allow_ood=true", files={"file": ("a.png", png_bytes(), "image/png")})
    body = PredictionResponse.model_validate(r.json())
    assert r.status_code == 200 and body.review_recommended and "unsuitable_window" in body.review_reasons and body.input_check.window == "not_lung"


def test_report_says_the_slice_is_not_a_lung_window(make_client):
    with make_client(WindowFake(input_check=NOT_LUNG)) as c:
        body = PredictionResponse.model_validate(c.post("/v1/predict/ct?allow_ood=true", files={"file": ("a.png", png_bytes(), "image/png")}).json())
    rep = TemplateReporter().generate(body, Image.new("RGB", (64, 64)))
    text = " ".join(rep.observations + rep.next_steps)
    assert "lung-window" in text and "unreliable" in text


def test_board_refuses_then_shows_a_failed_window_check_on_override(settings):
    noisy = png_bytes()
    with TestClient(create_app(WindowFake(input_check=NOT_LUNG), settings), raise_server_exceptions=False) as c:
        r = c.post("/v1/case", files={"ct": ("ct.png", noisy, "image/png"), "histology": ("h.png", noisy, "image/png")})
        assert r.status_code == 200
        first = CaseResponse.model_validate(r.json())
        assert any(o.status == "rejected" and o.rejection.code == "unsuitable_window" for o in first.opinions)   # CT excluded, histology still used
        r2 = c.post("/v1/case?allow_ood=true", files={"ct": ("ct.png", noisy, "image/png")})
        case = CaseResponse.model_validate(r2.json())
    assert "input_check_failed" in case.consensus.review_reasons
    assert any(ch.name == "radiology: CT window" and ch.status == "fail" for ch in case.quality.checks)
