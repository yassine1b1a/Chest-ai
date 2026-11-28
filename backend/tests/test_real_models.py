"""Loads the REAL artifacts from ../models (CT: pinned DINOv2 + dino_head_ct; histology: EfficientNet-B0).
Skipped cleanly when torch / torchvision / transformers, the models folder or the pinned encoder are missing."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("transformers")

from app.config import DEFAULT_MODELS_DIR, Settings  # noqa: E402
from app.dino import EMBED_DIM, DinoEmbedder, load_artifacts, resolve_encoder_source  # noqa: E402
from app.inference import ModelRegistry, make_prediction  # noqa: E402
from app.schemas import DetectorInfo, ModelInfo  # noqa: E402

REQUIRED = ["dino_head_ct.npz", "dino_head_ct.json", "model_hist.pt", "labels_hist.json"]
_missing = [n for n in REQUIRED if not (DEFAULT_MODELS_DIR / n).exists()]
_encoder_ok = (DEFAULT_MODELS_DIR / "dinov2-base" / "config.json").exists()

pytestmark = [
    pytest.mark.skipif(bool(_missing), reason=f"model files not found in {DEFAULT_MODELS_DIR}: {_missing}"),
    pytest.mark.skipif(not _encoder_ok, reason="pinned DINOv2 snapshot (models/dinov2-base) not found"),
]

# Optional local dataset (NOT in git). Override with CHEST_CT_ADENO_DIR; the parity test skips when the folder is absent.
DATASET_ADENO = Path(os.environ.get("CHEST_CT_ADENO_DIR") or Path(__file__).resolve().parents[2] / "test" / "adenocarcinoma")


@pytest.fixture(scope="module")
def registry():
    return ModelRegistry.load(Settings())


def _noise(seed=0, size=(300, 260)):
    from PIL import Image
    return Image.fromarray(np.random.default_rng(seed).integers(0, 255, (*size, 3), dtype=np.uint8))


def test_both_models_load_and_have_expected_classes(registry):
    assert set(registry.modalities()) == {"ct", "histology"}
    assert registry.info("histology").classes == ["adenocarcinoma", "normal", "squamous_cell_carcinoma"]
    hist = registry.info("histology")  # the flag must agree with the fitted T
    assert hist.temperature > 0 and (hist.calibrated == (hist.temperature != 1.0))
    meta = json.loads((DEFAULT_MODELS_DIR / "labels_hist.json").read_text(encoding="utf-8"))
    assert abs(hist.temperature - float(meta.get("temperature", 1.0))) < 1e-9   # served T is exactly the one in the file


def test_ct_model_info_describes_the_detector(registry):
    ct = registry.info("ct")
    assert isinstance(ct, ModelInfo)
    assert (ct.modality, ct.name, ct.architecture) == ("ct", "onco-ct-dinov2-linear", "dinov2-base + linear head")
    assert ct.classes == ["normal", "malignant"] and ct.calibrated is False and ct.temperature == 1.0
    assert ct.version == load_artifacts(DEFAULT_MODELS_DIR).version and len(ct.version) == 12
    assert registry.modalities()[0] == "ct"    # CT first: the modality the app leads with


def test_the_ct_detector_loads_with_the_pinned_encoder(registry):
    det = registry._b["ct"].detector
    assert det is not None and registry._b["ct"].module is None
    source, revision = resolve_encoder_source(DEFAULT_MODELS_DIR, "")
    assert Path(source) == DEFAULT_MODELS_DIR / "dinov2-base" and "NOT pinned" not in revision
    assert det.encoder_revision == revision
    assert det.head.coef.shape == (EMBED_DIM,) and det.guard.ref.shape[1] == EMBED_DIM
    assert det.meta["classes"] == ["normal", "malignant"]


def test_ct_end_to_end_inference_on_a_synthetic_image(registry):
    im = _noise(0)
    inf = registry.infer("ct", im)
    assert inf.logits.shape == (2,) and inf.logits[0] == 0.0 and np.isfinite(inf.logits).all()
    assert isinstance(inf.detector, DetectorInfo) and inf.detector.kind == "linear_score"
    assert inf.logits[1] == pytest.approx(inf.detector.score - inf.detector.threshold, abs=1e-5)
    assert inf.input_check.status in {"in_distribution", "out_of_distribution"}      # the guard really ran
    assert inf.input_check.score is not None and inf.input_check.threshold is not None
    pred, reasons = make_prediction(registry.info("ct"), inf.logits, Settings())
    assert abs(sum(p.probability for p in pred.probabilities) - 1) < 1e-3
    assert {p.label for p in pred.probabilities} == {"normal", "malignant"}
    assert pred.label == ("malignant" if inf.detector.score > inf.detector.threshold else "normal")
    again = registry.infer("ct", im)
    assert np.allclose(again.logits, inf.logits, atol=1e-4)                         # deterministic
    # random noise is nothing like a chest CT: the distance guard must say so
    assert inf.input_check.status == "out_of_distribution"


def test_the_real_ct_response_validates_against_the_contract(registry, tmp_path):
    import io
    from fastapi.testclient import TestClient
    from app.main import create_app
    from app.schemas import PredictionResponse
    buf = io.BytesIO(); _noise(1).save(buf, "PNG")
    cfg = Settings(models_dir=tmp_path)    # no texture limits file: only the guard decides
    with TestClient(create_app(registry, cfg), raise_server_exceptions=False) as c:
        r = c.post("/v1/predict/ct?allow_ood=true", files={"file": ("a.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200, r.text
    body = PredictionResponse.model_validate(r.json())
    assert body.detector is not None and body.input_check.status != "unchecked" and body.model.calibrated is False
    assert "uncalibrated_model" in body.warnings and "ood_guard_unavailable" not in body.warnings


def test_ct_embedding_parity_with_the_training_reference():
    """The serving embedding recipe must reproduce the training one: an image from the training data must find (almost) itself in the guard reference."""
    if not DATASET_ADENO.exists():
        pytest.skip(f"dataset folder {DATASET_ADENO} not present (it is not in git)")
    from PIL import Image
    files = sorted(p for p in DATASET_ADENO.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})[:3]
    if len(files) < 3:
        pytest.skip("fewer than 3 images in the dataset folder")
    art = load_artifacts(DEFAULT_MODELS_DIR)
    source, _ = resolve_encoder_source(DEFAULT_MODELS_DIR, "")
    embed = DinoEmbedder(source)
    for p in files:
        with Image.open(p) as im:
            e = embed(im.convert("RGB"))
        assert e.shape == (EMBED_DIM,) and np.isfinite(e).all()
        e = e / np.linalg.norm(e)
        best = float((art.guard.ref @ e.astype(np.float32)).max())
        assert best >= 0.999, f"{p.name}: best cosine similarity {best:.5f} < 0.999 (embedding recipe drifted from training)"


# ---------------------------------------------------------------- histology (EfficientNet) stays
def test_histology_feature_split_matches_standard_forward(registry):
    """infer() keeps the pooled features by splitting forward(); it must equal the model's own forward()."""
    from PIL import Image
    from app.preprocess import to_array
    b = registry._b["histology"]
    im = Image.fromarray(np.random.default_rng(3).integers(0, 255, (260, 300, 3), dtype=np.uint8))
    x = torch.from_numpy(to_array(im, b.resize, b.crop, b.mean, b.std)).unsqueeze(0)
    with torch.inference_mode():
        ref = b.module(x)[0].numpy()
    assert np.allclose(registry.infer("histology", im).logits, ref, atol=1e-5)


def test_histology_inference_gives_valid_prediction_and_is_deterministic(registry):
    im = _noise(0)
    ra, rb = registry.infer("histology", im), registry.infer("histology", im)
    assert np.allclose(ra.logits, rb.logits, atol=1e-5) and np.isfinite(ra.logits).all()
    assert ra.detector is None
    assert ra.input_check.status in {"in_distribution", "out_of_distribution", "unchecked"}
    pred, _ = make_prediction(registry.info("histology"), ra.logits, Settings())
    assert abs(sum(p.probability for p in pred.probabilities) - 1) < 1e-3
