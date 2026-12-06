import hashlib

import pytest

from app.schemas import SCHEMA_VERSION, ErrorResponse, InputCheck, PredictionResponse

from conftest import FakeRegistry, png_bytes


def _post(client, modality, data, name="scan.png", ctype="image/png"):
    return client.post(f"/v1/predict/{modality}", files={"file": (name, data, ctype)})


def test_health_and_models(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and set(r.json()["models_loaded"]) == {"ct", "histology"}
    m = client.get("/v1/models").json()
    assert {x["modality"] for x in m["models"]} == {"ct", "histology"}


def test_predict_ct_returns_valid_contract(client):
    data = png_bytes()
    r = _post(client, "ct", data)
    assert r.status_code == 200
    body = PredictionResponse.model_validate(r.json())  # strict: extra/missing fields fail
    assert body.modality == "ct" and body.prediction.label == "malignant" and body.prediction.display_name == "Suspicious for malignancy"
    assert body.model.classes == ["normal", "malignant"] and body.model.calibrated is False
    assert body.detector is not None and body.detector.kind == "linear_score" and body.detector.score > body.detector.threshold
    assert abs(sum(p.probability for p in body.prediction.probabilities) - 1) < 1e-3
    assert body.image.sha256 == hashlib.sha256(data).hexdigest()
    assert body.review_recommended is False and body.warnings == ["uncalibrated_model"]  # the CT score is not a calibrated probability
    assert body.schema_version == SCHEMA_VERSION == "1.8"
    assert body.subtype is None   # the default FakeRegistry gives no subtype hint
    assert r.headers["X-Request-ID"] == body.request_id
    assert "not a diagnosis" in body.disclaimer.lower()


def test_histology_is_flagged_uncalibrated(client):
    body = PredictionResponse.model_validate(_post(client, "histology", png_bytes(fmt="JPEG"), "a.jpg", "image/jpeg").json())
    assert body.warnings == ["uncalibrated_model"] and body.prediction.label == "normal"
    assert body.detector is None and body.prediction.display_name == "Normal"  # only the CT detector reports a raw score


def test_low_confidence_recommends_review(make_client):
    with make_client(FakeRegistry(ct_probs=(0.45, 0.55))) as c:
        body = PredictionResponse.model_validate(_post(c, "ct", png_bytes()).json())
    assert body.review_recommended and set(body.review_reasons) == {"low_confidence", "ambiguous_top_two"}
    assert body.prediction.label == "malignant" and body.detector.score == pytest.approx(0.2007, abs=1e-3)


def _err(r, status, code):
    assert r.status_code == status, r.text
    e = ErrorResponse.model_validate(r.json())
    assert e.error.code == code
    return e


def test_unknown_modality_is_422_envelope(client):
    _err(_post(client, "mri", png_bytes()), 422, "invalid_request")


def test_missing_file_is_422_envelope(client):
    _err(client.post("/v1/predict/ct"), 422, "invalid_request")


def test_empty_file(client):
    _err(_post(client, "ct", b""), 400, "empty_file")


def test_not_an_image(client):
    _err(_post(client, "ct", b"this is not an image" * 50), 422, "invalid_image")


def test_truncated_image(client):
    _err(_post(client, "ct", png_bytes()[:60]), 422, "invalid_image")


def test_wrong_format_rejected_even_with_png_filename(client):
    _err(_post(client, "ct", png_bytes(fmt="BMP"), "scan.png", "image/png"), 415, "unsupported_media_type")


def test_too_small_image(client):
    _err(_post(client, "ct", png_bytes((16, 16))), 422, "image_too_small")


def test_too_large_upload(client):
    _err(_post(client, "ct", b"\x89PNG" + b"0" * 300_000), 413, "file_too_large")


def test_unknown_route_uses_envelope(client):
    _err(client.get("/nope"), 404, "http_error")


def test_request_id_is_sanitised(client):
    r = client.get("/health", headers={"X-Request-ID": "bad id\twith spaces"})
    assert r.headers["X-Request-ID"] != "bad id\twith spaces" and len(r.headers["X-Request-ID"]) == 32
    assert client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == "abc-123"


OOD = InputCheck(status="out_of_distribution", score=900.0, threshold=150.0)


def test_in_distribution_input_is_reported(client):
    body = PredictionResponse.model_validate(_post(client, "ct", png_bytes()).json())
    assert body.input_check.status == "in_distribution" and "out_of_distribution" not in body.review_reasons
    assert body.warnings == ["uncalibrated_model"]


def test_out_of_distribution_is_rejected_by_default(make_client):
    with make_client(FakeRegistry(input_check=OOD)) as c:
        e = _err(_post(c, "ct", png_bytes()), 422, "out_of_distribution")
    assert "chest CT" in e.error.message and "no prediction was made" in e.error.message


def test_out_of_distribution_can_be_overridden_explicitly_and_forces_review(make_client):
    with make_client(FakeRegistry(input_check=OOD)) as c:
        r = c.post("/v1/predict/histology?allow_ood=true", files={"file": ("a.png", png_bytes(), "image/png")})
    body = PredictionResponse.model_validate(r.json())
    assert r.status_code == 200 and body.input_check.status == "out_of_distribution"
    assert body.review_recommended and "out_of_distribution" in body.review_reasons


def test_missing_guard_is_surfaced_as_a_warning(make_client):
    with make_client(FakeRegistry(input_check=InputCheck(status="unchecked"))) as c:
        body = PredictionResponse.model_validate(_post(c, "ct", png_bytes()).json())
    assert body.input_check.status == "unchecked" and set(body.warnings) == {"uncalibrated_model", "ood_guard_unavailable"}


def test_internal_error_is_wrapped(make_client):
    class Boom(FakeRegistry):
        def infer(self, modality, image):
            raise RuntimeError("secret internal detail")

    with make_client(Boom()) as c:
        e = _err(_post(c, "ct", png_bytes()), 500, "internal_error")
    assert "secret" not in e.error.message
