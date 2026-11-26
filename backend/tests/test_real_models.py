"""Loads the REAL weights from ../models. Skipped automatically if torch or the files are missing."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from app.config import DEFAULT_MODELS_DIR, Settings  # noqa: E402
from app.inference import ModelRegistry, make_prediction  # noqa: E402

from conftest import png_bytes  # noqa: E402

pytestmark = pytest.mark.skipif(not (DEFAULT_MODELS_DIR / "model_ct.pt").exists(), reason="model files not found")


@pytest.fixture(scope="module")
def registry():
    return ModelRegistry.load(Settings())


def test_both_models_load_strictly_and_have_expected_classes(registry):
    assert set(registry.modalities()) == {"ct", "histology"}
    assert registry.info("ct").classes == ["adenocarcinoma", "large_cell_carcinoma", "normal", "squamous_cell_carcinoma"]
    assert registry.info("histology").classes == ["adenocarcinoma", "normal", "squamous_cell_carcinoma"]
    import json  # the served temperature must be exactly the one in the labels file (not a number frozen in this test)
    ct = registry.info("ct")
    assert ct.calibrated and abs(ct.temperature - json.load(open(DEFAULT_MODELS_DIR / "labels_ct.json"))["temperature"]) < 1e-9
    hist = registry.info("histology")
    assert hist.temperature > 0 and (hist.calibrated == (hist.temperature != 1.0))  # flag must agree with the fitted T


@pytest.mark.parametrize("modality", ["ct", "histology"])
def test_feature_split_matches_standard_forward(registry, modality):
    """infer() keeps the pooled features by splitting forward(); it must equal the model's own forward()."""
    from PIL import Image
    from app.preprocess import to_array
    b = registry._b[modality]
    im = Image.fromarray(np.random.default_rng(3).integers(0, 255, (260, 300, 3), dtype=np.uint8))
    x = torch.from_numpy(to_array(im, b.resize, b.crop, b.mean, b.std)).unsqueeze(0)
    with torch.inference_mode():
        ref = b.module(x)[0].numpy()
    assert np.allclose(registry.infer(modality, im).logits, ref, atol=1e-5)


@pytest.mark.parametrize("modality", ["ct", "histology"])
def test_real_inference_gives_valid_prediction_and_is_deterministic(registry, modality):
    import io
    from PIL import Image
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (300, 260, 3), dtype=np.uint8))
    ra, rb = registry.infer(modality, im), registry.infer(modality, im)
    a, b = ra.logits, rb.logits
    assert np.allclose(a, b, atol=1e-5) and np.isfinite(a).all()
    assert ra.input_check.status in {"in_distribution", "out_of_distribution", "unchecked"}
    pred, _ = make_prediction(registry.info(modality), a, Settings())
    assert abs(sum(p.probability for p in pred.probabilities) - 1) < 1e-3
