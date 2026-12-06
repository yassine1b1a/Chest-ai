"""Report generation: template, MedGemma client (fake transport), validation, retry, fallback, API route."""
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.report import (MedGemmaReporter, ReportError, TemplateReporter, build_reporter, check_consistency, encode_image, parse_draft)
from app.schemas import ErrorResponse, InputCheck, PredictionResponse, ReportResponse

from conftest import FakeRegistry, png_bytes

GOOD = {"summary": "The slice appears to show symmetric lung fields without an obvious mass; the classifier output is Normal.",
        "observations": ["Both lungs appear aerated.", "No large focal opacity is evident on this single slice."],
        "limitations": ["Single 2D slice; no clinical context."]}


def _png(arr):
    b = io.BytesIO(); Image.fromarray(arr).save(b, "PNG"); return b.getvalue()


def _textured():
    return _png(np.random.default_rng(1).integers(0, 255, (200, 200, 3), dtype=np.uint8))


def _analysis(client, modality="ct", extra=""):
    r = client.post(f"/v1/predict/{modality}{extra}", files={"file": ("a.png", _textured(), "image/png")})
    assert r.status_code == 200, r.text
    return PredictionResponse.model_validate(r.json())


@pytest.fixture()
def normal_resp(settings):
    reg = FakeRegistry(ct_probs=(0.93, 0.07))   # CT detector: not flagged
    with TestClient(create_app(reg, settings)) as c:
        return _analysis(c)


IMG = Image.new("RGB", (64, 64), (10, 20, 30))


# ---------------------------------------------------------------- template
def test_template_report_is_valid_and_states_the_classifier_result(normal_resp):
    rep = TemplateReporter().generate(normal_resp, IMG)
    assert rep.source == "template" and "not flagged for malignancy" in rep.summary and "not a diagnosis" in rep.summary
    assert "not a calibrated probability" in rep.summary and "%" not in rep.summary   # the CT score is never shown as a percentage
    assert not any("%" in o for o in rep.observations if "not reassurance" not in o)   # only the evidence caution quotes a (measured) percentage
    assert any("not reassurance" in o for o in rep.observations) and "93%" not in " ".join(rep.observations).replace("up to 93% of tumor slices", "")   # the model's own 93% confidence is never shown (the evidence caution's "up to 93%" is a different number)
    assert any("radiologist" in s for s in rep.next_steps)


def test_template_report_for_a_flagged_ct_gives_score_and_no_tumor_type(settings):
    with TestClient(create_app(FakeRegistry(ct_probs=(0.05, 0.95)), settings)) as c:
        resp = _analysis(c)
    rep = TemplateReporter().generate(resp, IMG)
    assert "flagged as suspicious for malignancy" in rep.summary and f"{resp.detector.score:+.1f}" in rep.summary
    text = " ".join([rep.summary, *rep.observations, *rep.limitations])
    assert "only histology can" in text and "%" not in " ".join([rep.summary, *rep.observations])   # (limitations quote the measured sensitivity)
    assert not any("not reassurance" in o for o in rep.observations)   # the caution only applies to a normal CT


def test_template_report_for_histology_still_shows_calibrated_style_percentages(settings):
    with TestClient(create_app(FakeRegistry(), settings)) as c:
        resp = _analysis(c, modality="histology")
    rep = TemplateReporter().generate(resp, IMG)
    assert resp.detector is None and "Normal" in rep.summary and "%" in rep.summary


def test_template_report_for_ood_override_warns_loudly(settings):
    reg = FakeRegistry(input_check=InputCheck(status="out_of_distribution", score=900.0, threshold=150.0))
    with TestClient(create_app(reg, settings)) as c:
        resp = _analysis(c, extra="?allow_ood=true")
    rep = TemplateReporter().generate(resp, IMG)
    assert rep.next_steps[0].startswith("Do not rely") and any("FAILED" in o for o in rep.observations)


# ---------------------------------------------------------------- parsing + consistency
def test_parse_draft_accepts_code_fences_and_chatter():
    text = "Sure! ```json\n" + json.dumps(GOOD) + "\n``` hope this helps"
    assert parse_draft(text).summary == GOOD["summary"]


@pytest.mark.parametrize("text", ["no json here", "{not json}", json.dumps({"summary": "short"}),
                                  json.dumps({**GOOD, "observations": []}), json.dumps({**GOOD, "summary": "x" * 600})])
def test_parse_draft_rejects_bad_answers(text):
    with pytest.raises(ReportError):
        parse_draft(text)


def test_extra_keys_from_the_model_are_ignored():
    d = parse_draft(json.dumps({**GOOD, "diagnosis": "adenocarcinoma", "treatment": "chemo"}))
    assert not hasattr(d, "diagnosis") and not hasattr(d, "treatment")


def test_consistency_rejects_a_different_diagnosis_and_links(normal_resp):
    ok = parse_draft(json.dumps(GOOD)); check_consistency(ok, {"Normal"})
    bad = parse_draft(json.dumps({**GOOD, "summary": "The appearance is most consistent with squamous-cell carcinoma of the lung."}))
    check_consistency(bad, {"Squamous cell carcinoma"})  # allowed when an agent actually produced it
    with pytest.raises(ReportError, match="different diagnosis"):
        check_consistency(bad, {"Normal"})
    linked = parse_draft(json.dumps({**GOOD, "observations": ["See http://evil.example for details."]}))
    with pytest.raises(ReportError, match="link"):
        check_consistency(linked, {"Normal"})


# ---------------------------------------------------------------- MedGemma client (fake transport)
def _answer(text):
    return {"choices": [{"message": {"content": text}}]}


def _reporter(responses, calls=None):
    it = iter(responses)

    def post(url, headers, payload, timeout):
        if calls is not None: calls.append((url, headers, payload, timeout))
        r = next(it)
        if isinstance(r, Exception): raise r
        return r
    return MedGemmaReporter("https://x.example/v1/chat/completions", "tok", "google/medgemma-4b-it", 5.0, post=post)


def test_medgemma_success_sends_image_and_never_trusts_the_model_for_next_steps(normal_resp):
    calls = []
    rep = _reporter([_answer(json.dumps(GOOD))], calls).generate(normal_resp, IMG)
    assert rep.source == "medgemma" and rep.generator == "google/medgemma-4b-it" and rep.summary == GOOD["summary"]
    assert any("radiologist" in s for s in rep.next_steps)
    url, headers, payload, timeout = calls[0]
    assert headers["Authorization"] == "Bearer tok" and timeout == 5.0
    parts = payload["messages"][1]["content"]
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,") and "No malignancy flagged" in parts[1]["text"]
    assert "NOT a calibrated probability" in parts[1]["text"] and f"{normal_resp.detector.score:+.1f}" in parts[1]["text"]


def test_medgemma_repairs_once_then_succeeds(normal_resp):
    calls = []
    rep = _reporter([_answer("I cannot do JSON"), _answer(json.dumps(GOOD))], calls).generate(normal_resp, IMG)
    assert rep.source == "medgemma" and len(calls) == 2
    assert "rejected" in calls[1][2]["messages"][-1]["content"]  # the repair prompt tells the model why


def test_medgemma_gives_up_after_two_invalid_answers(normal_resp):
    calls = []
    with pytest.raises(ReportError):
        _reporter([_answer("nope"), _answer("still nope")], calls).generate(normal_resp, IMG)
    assert len(calls) == 2


def test_transport_failure_does_not_retry(normal_resp):
    calls = []
    with pytest.raises(ReportError):
        _reporter([ReportError("endpoint unreachable or invalid (URLError)")], calls).generate(normal_resp, IMG)
    assert len(calls) == 1


def test_wrong_diagnosis_from_the_model_is_rejected_then_repaired(normal_resp):
    wrong = {**GOOD, "summary": "Findings suggest adenocarcinoma in the right lung, which needs urgent treatment."}
    rep = _reporter([_answer(json.dumps(wrong)), _answer(json.dumps(GOOD))]).generate(normal_resp, IMG)
    assert "adenocarcinoma" not in rep.summary.lower()


def test_image_encoding_strips_metadata_and_limits_size():
    im = Image.new("RGB", (2000, 1000), (1, 2, 3)); exif = Image.Exif(); exif[0x010E] = "PATIENT NAME"
    buf = io.BytesIO(); im.save(buf, "JPEG", exif=exif); im = Image.open(io.BytesIO(buf.getvalue()))
    import base64
    out = Image.open(io.BytesIO(base64.b64decode(encode_image(im).split(",", 1)[1])))
    assert max(out.size) <= 896 and not out.getexif() and "PATIENT" not in str(out.info)


# ---------------------------------------------------------------- configuration
def test_build_reporter_validates_configuration():
    assert isinstance(build_reporter(Settings()), TemplateReporter)
    with pytest.raises(ValueError, match="template"):
        build_reporter(Settings(report_backend="gpt"))
    with pytest.raises(ValueError, match="https"):
        build_reporter(Settings(report_backend="medgemma", medgemma_url="http://example.com/x", medgemma_token="t"))
    with pytest.raises(ValueError, match="TOKEN"):
        build_reporter(Settings(report_backend="medgemma", medgemma_url="https://example.com/x"))
    assert isinstance(build_reporter(Settings(report_backend="medgemma", medgemma_url="http://localhost:8080/v1/chat/completions")), MedGemmaReporter)
    assert "secret" not in repr(Settings(medgemma_token="secret"))


# ---------------------------------------------------------------- API route
def test_report_route_default_is_template_and_matches_contract(settings):
    with TestClient(create_app(FakeRegistry(), settings)) as c:
        r = c.post("/v1/report/ct", files={"file": ("a.png", png_bytes(), "image/png")})
        body = ReportResponse.model_validate(r.json())
    assert r.status_code == 200 and body.report.source == "template" and body.report_warnings == []
    assert body.analysis.prediction.label == "malignant" and body.analysis.detector is not None and body.request_id == body.analysis.request_id
    assert "flagged as suspicious for malignancy" in body.report.summary


def test_report_route_falls_back_to_template_when_the_generator_fails(settings, normal_resp):
    failing = _reporter([_answer("nope"), _answer("nope")])
    with TestClient(create_app(FakeRegistry(), settings, reporter=failing)) as c:
        body = ReportResponse.model_validate(c.post("/v1/report/ct", files={"file": ("a.png", png_bytes(), "image/png")}).json())
    assert body.report.source == "template" and body.report_warnings == ["report_fallback"]


def test_report_route_uses_medgemma_when_valid(settings):
    ok = _reporter([_answer(json.dumps({**GOOD, "summary": "The detector output is Suspicious for malignancy; the image appears to show an irregular density."}))])
    with TestClient(create_app(FakeRegistry(), settings, reporter=ok)) as c:
        body = ReportResponse.model_validate(c.post("/v1/report/ct", files={"file": ("a.png", png_bytes(), "image/png")}).json())
    assert body.report.source == "medgemma" and body.report_warnings == []


def test_report_route_rejects_a_tumor_type_the_ct_detector_cannot_produce(settings):
    wrong = _reporter([_answer(json.dumps({**GOOD, "summary": "The image is most consistent with adenocarcinoma of the lung on this slice."}))] * 2)
    with TestClient(create_app(FakeRegistry(), settings, reporter=wrong)) as c:
        body = ReportResponse.model_validate(c.post("/v1/report/ct", files={"file": ("a.png", png_bytes(), "image/png")}).json())
    assert body.report.source == "template" and body.report_warnings == ["report_fallback"]


def test_check_consistency_ignores_normal_and_malignant_wording():
    d = parse_draft(json.dumps({**GOOD, "summary": "The detector flags this slice as suspicious for malignancy; elsewhere the lungs look normal."}))
    check_consistency(d, {"Suspicious for malignancy"})
    check_consistency(d, set())   # neither word is a tumour-type name, so it is never policed


def test_report_route_applies_the_same_guards_as_predict(settings):
    ood = InputCheck(status="out_of_distribution", score=900.0, threshold=150.0)
    with TestClient(create_app(FakeRegistry(input_check=ood), settings)) as c:
        r = c.post("/v1/report/ct", files={"file": ("a.png", png_bytes(), "image/png")})
        assert r.status_code == 422 and ErrorResponse.model_validate(r.json()).error.code == "out_of_distribution"
        assert c.post("/v1/report/ct?allow_ood=true", files={"file": ("a.png", png_bytes(), "image/png")}).status_code == 200
        assert c.post("/v1/report/ct", files={"file": ("a.png", b"", "image/png")}).status_code == 400
