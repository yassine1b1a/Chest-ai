"""CT detector at the registry / prediction / contract level (fake embedder, no real weights)."""
import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

torch = pytest.importorskip("torch")  # ModelRegistry.infer imports torch lazily

from app.config import CT_DISPLAY_NAMES, DISPLAY_NAMES, Settings, display_name  # noqa: E402
from app.dino import EMBED_DIM, DetectorArtifacts, DinoDetector, KnnGuard, LinearHead  # noqa: E402
from app.inference import ModelRegistry, _Bundle, make_prediction, softmax  # noqa: E402
from app.schemas import DetectorInfo, ModelInfo, PredictionResponse, SCHEMA_VERSION  # noqa: E402

from conftest import FakeRegistry, png_bytes  # noqa: E402

CT_INFO = ModelInfo(modality="ct", name="onco-ct-dinov2-linear", architecture="dinov2-base + linear head", version="a" * 12,
                    classes=["normal", "malignant"], calibrated=False, temperature=1.0)
IM = Image.new("RGB", (64, 64), (5, 5, 5))


def _registry(score_target: float, threshold: float = 0.4, guard_threshold: float = 0.3, embedding=None):
    """A ModelRegistry whose CT detector produces `score_target` for any image: coef = e_0, mean 0, scale 1 on a one-hot embedding."""
    coef = np.zeros(EMBED_DIM); coef[0] = 1.0
    emb = np.zeros(EMBED_DIM, dtype=np.float32); emb[0] = 1.0                    # L2-normalised already: z = e_0 -> score = 1 + intercept
    head = LinearHead(np.zeros(EMBED_DIM), np.ones(EMBED_DIM), coef, intercept=score_target - 1.0, threshold=threshold)
    ref = np.tile(emb, (8, 1))                                                    # the query is identical to every reference -> guard distance 0
    art = DetectorArtifacts(head, KnnGuard(ref, 3, guard_threshold), {"classes": ["normal", "malignant"]}, "a" * 12)
    det = DinoDetector(lambda img: emb if embedding is None else embedding, art, "test")
    return ModelRegistry({"ct": _Bundle(info=CT_INFO, ood=art.guard, detector=det)})


# ---------------------------------------------------------------- registry inference
@pytest.mark.parametrize("score,thr", [(2.0, 0.4), (0.4, 0.4), (-1.5, 0.4), (0.0, 0.0), (3.0, -0.5)])
def test_infer_returns_logits_zero_and_score_minus_threshold(score, thr):
    inf = _registry(score, thr).infer("ct", IM)
    assert inf.logits.shape == (2,) and inf.logits[0] == 0.0
    assert inf.logits[1] == pytest.approx(score - thr, abs=1e-6)
    assert inf.detector == DetectorInfo(score=round(score, 6), threshold=round(thr, 6))
    assert inf.detector.kind == "linear_score"


def test_infer_reports_the_guard_result():
    near = _registry(1.0).infer("ct", IM)
    assert near.input_check.status == "in_distribution" and near.input_check.score == pytest.approx(0.0, abs=1e-3)
    far_emb = np.zeros(EMBED_DIM, dtype=np.float32); far_emb[1] = 1.0           # orthogonal to every reference -> distance 1.0 > 0.3
    far = _registry(1.0, embedding=far_emb).infer("ct", IM)
    assert far.input_check.status == "out_of_distribution" and far.input_check.score > far.input_check.threshold


@pytest.mark.parametrize("score,thr", [(2.0, 0.4), (-2.0, 0.4), (0.4, 0.4), (5.0, 0.0)])
def test_make_prediction_gives_sigmoid_probabilities_for_the_detector(score, thr):
    inf = _registry(score, thr).infer("ct", IM)
    pred, reasons = make_prediction(CT_INFO, inf.logits, Settings())
    p_mal = 1.0 / (1.0 + np.exp(-(score - thr)))
    by = {c.label: c.probability for c in pred.probabilities}
    assert by["malignant"] == pytest.approx(p_mal, abs=1e-5) and by["normal"] == pytest.approx(1 - p_mal, abs=1e-5)
    assert pred.label == ("malignant" if score > thr else "normal") or abs(score - thr) < 1e-9   # tie: either side, both 0.5
    assert sum(c.probability for c in pred.probabilities) == pytest.approx(1.0, abs=1e-5)
    assert pred.margin == pytest.approx(abs(2 * p_mal - 1), abs=1e-5)


def test_malignant_exactly_when_the_score_exceeds_the_threshold():
    s = Settings()
    above, _ = make_prediction(CT_INFO, _registry(0.5, 0.4).infer("ct", IM).logits, s)
    below, _ = make_prediction(CT_INFO, _registry(0.3, 0.4).infer("ct", IM).logits, s)
    assert above.label == "malignant" and below.label == "normal"


def test_ct_display_names_and_histology_display_names_differ():
    pred, _ = make_prediction(CT_INFO, np.array([0.0, 3.0]), Settings())
    assert (pred.label, pred.display_name) == ("malignant", "Suspicious for malignancy")
    assert [c.display_name for c in pred.probabilities] == ["Suspicious for malignancy", "No malignancy flagged"]
    assert display_name("ct", "normal") == "No malignancy flagged" and display_name("histology", "normal") == "Normal"
    assert display_name("histology", "adenocarcinoma") == "Adenocarcinoma"
    assert set(CT_DISPLAY_NAMES) == {"normal", "malignant"} and DISPLAY_NAMES["malignant"] == "Suspicious for malignancy"
    with pytest.raises(KeyError):
        display_name("ct", "adenocarcinoma")    # the detector can never name a tumor type


@pytest.mark.parametrize("score,reasons", [
    (4.0, []),                                         # sigmoid(4) = 0.982: confident
    (-4.0, []),                                        # confident "normal"
    (0.5, ["low_confidence"]),                         # 0.62 < 0.80 but margin 0.24 >= 0.20
    (0.2, ["low_confidence", "ambiguous_top_two"]),    # 0.55: low confidence and a margin of 0.10
    (1.6, []),                                         # 0.832 and margin 0.66
])
def test_review_flags_follow_the_probability_of_the_detector(score, reasons):
    pred, got = make_prediction(CT_INFO, np.array([0.0, score]), Settings())
    assert got == reasons
    assert pred.confidence == pytest.approx(float(softmax(np.array([0.0, score]), 1.0).max()), abs=1e-5)

# ---------------------------------------------------------------- contract
def _good_payload(client):
    r = client.post("/v1/predict/ct", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200, r.text
    return r.json()


def test_schema_version_is_1_6_everywhere(client):
    assert SCHEMA_VERSION == "1.8"
    body = _good_payload(client)
    assert body["schema_version"] == SCHEMA_VERSION and client.get("/health").json()["schema_version"] == SCHEMA_VERSION
    assert client.get("/v1/models").json()["schema_version"] == SCHEMA_VERSION
    assert body["subtype"] is None
    for old in ("1.4", "1.5"):
        with pytest.raises(ValidationError):
            PredictionResponse.model_validate({**body, "schema_version": old})


def test_ct_response_carries_a_detector_block_and_histology_has_null(client):
    ct = _good_payload(client)
    assert set(ct["detector"]) == {"kind", "score", "threshold"} and ct["detector"]["kind"] == "linear_score"
    assert ct["prediction"]["label"] == "malignant" and ct["model"]["calibrated"] is False and ct["model"]["temperature"] == 1.0
    assert ct["model"]["classes"] == ["normal", "malignant"]
    # consistency between the two blocks: probabilities are sigmoid(score - threshold)
    p_mal = 1 / (1 + np.exp(-(ct["detector"]["score"] - ct["detector"]["threshold"])))
    assert {p["label"]: p["probability"] for p in ct["prediction"]["probabilities"]}["malignant"] == pytest.approx(p_mal, abs=1e-5)
    h = client.post("/v1/predict/histology", files={"file": ("a.png", png_bytes(), "image/png")}).json()
    assert "detector" in h and h["detector"] is None


def test_detector_block_forbids_extra_fields_and_unknown_kinds():
    assert DetectorInfo(score=1.0, threshold=0.0).kind == "linear_score"
    with pytest.raises(ValidationError):
        DetectorInfo(score=1.0, threshold=0.0, extra="no")
    with pytest.raises(ValidationError):
        DetectorInfo(kind="softmax", score=1.0, threshold=0.0)
    with pytest.raises(ValidationError):
        DetectorInfo(score=1.0)                 # threshold is required
    with pytest.raises(ValidationError):
        DetectorInfo(score="high", threshold=0.0)


def test_prediction_response_forbids_extra_fields_and_requires_valid_detector(client):
    body = _good_payload(client)
    PredictionResponse.model_validate(body)
    with pytest.raises(ValidationError):
        PredictionResponse.model_validate({**body, "surprise": 1})
    with pytest.raises(ValidationError):
        PredictionResponse.model_validate({**body, "detector": {**body["detector"], "extra": 1}})
    no_det = {k: v for k, v in body.items() if k != "detector"}
    assert PredictionResponse.model_validate(no_det).detector is None      # optional, defaults to null


def test_fake_registry_ct_matches_the_real_detector_shape():
    fr = FakeRegistry(ct_probs=(0.2, 0.8))
    inf = fr.infer("ct", IM)
    assert fr.info("ct").classes == ["normal", "malignant"] and not fr.info("ct").calibrated
    assert inf.detector.score == pytest.approx(np.log(4.0), abs=1e-5) and inf.detector.threshold == 0.0
    assert fr.infer("histology", IM).detector is None
    assert softmax(inf.logits, 1.0)[1] == pytest.approx(0.8, abs=1e-9)


def test_registry_load_requires_the_detector_export(tmp_path):
    with pytest.raises(FileNotFoundError, match="dino_head_ct"):
        ModelRegistry.load(Settings(models_dir=tmp_path))   # CT is never silently served by an old model
