"""Tumor board: agents, consensus rules, /v1/case."""
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from app.config import Settings
from app.main import create_app
from app.report import MedGemmaReporter
from app.schemas import CaseResponse, Consensus, ErrorResponse, InputCheck

from conftest import FakeRegistry

# FakeRegistry probabilities: CT order [normal, malignant] (a detector: it never names a tumor type); histology order [adeno, normal, scc]
CT_MAL, CT_NORMAL = (0.05, 0.95), (0.95, 0.05)
H_ADENO, H_NORMAL, H_SCC = (0.92, 0.04, 0.04), (0.04, 0.92, 0.04), (0.04, 0.04, 0.92)


def _png(arr) -> bytes:
    b = io.BytesIO(); Image.fromarray(arr).save(b, "PNG"); return b.getvalue()


NOISY = _png(np.random.default_rng(2).integers(0, 255, (200, 200, 3), dtype=np.uint8))
FLAT = _png(np.full((200, 200, 3), 120, np.uint8))


def _post(client, ct=None, hist=None, query=""):
    files = {}
    if ct is not None: files["ct"] = ("ct.png", ct, "image/png")
    if hist is not None: files["histology"] = ("h.png", hist, "image/png")
    return client.post(f"/v1/case{query}", files=files)


def _client(settings, reg, **kw):
    return TestClient(create_app(reg, settings, **kw), raise_server_exceptions=False)


def _case(r) -> CaseResponse:
    assert r.status_code == 200, r.text
    return CaseResponse.model_validate(r.json())


def test_concordant_modalities_give_the_lowest_confidence(settings):
    with _client(settings, FakeRegistry(ct_probs=(0.10, 0.90), hist_probs=H_ADENO)) as c:
        case = _case(_post(c, NOISY, NOISY))
    k = case.consensus
    assert k.label == "adenocarcinoma" and k.display_name == "Adenocarcinoma"   # CT malignant + histology cancer -> the HISTOLOGY type
    assert k.agreement == "concordant" and not k.review_required
    assert k.confidence == pytest.approx(0.90, abs=1e-3)  # min(0.90, 0.92), never an inflated "combined" number
    assert [o.agent for o in case.opinions] == ["radiology", "pathology"] and case.report.source == "template"


def test_discordant_modalities_refuse_to_pick_a_label(settings):
    with _client(settings, FakeRegistry(ct_probs=CT_NORMAL, hist_probs=H_ADENO)) as c:
        k = _case(_post(c, NOISY, NOISY)).consensus
    assert k.label == "indeterminate" and k.confidence is None and k.agreement == "discordant"
    assert k.review_required and "discordant_modalities" in k.review_reasons
    assert any("CT flags nothing" in r for r in k.rationale)


# Every CT x histology combination: (CT probs, histology probs) -> (label, display name, agreement, confidence)
MATRIX = [
    ("ct_normal+h_normal", CT_NORMAL, H_NORMAL, "normal", "No malignancy flagged", "concordant", 0.92),
    ("ct_normal+h_adeno", CT_NORMAL, H_ADENO, "indeterminate", "Indeterminate (modalities disagree)", "discordant", None),
    ("ct_normal+h_scc", CT_NORMAL, H_SCC, "indeterminate", "Indeterminate (modalities disagree)", "discordant", None),
    ("ct_mal+h_normal", CT_MAL, H_NORMAL, "indeterminate", "Indeterminate (modalities disagree)", "discordant", None),
    ("ct_mal+h_adeno", CT_MAL, H_ADENO, "adenocarcinoma", "Adenocarcinoma", "concordant", 0.92),
    ("ct_mal+h_scc", CT_MAL, H_SCC, "squamous_cell_carcinoma", "Squamous cell carcinoma", "concordant", 0.92),
]


@pytest.mark.parametrize("case_id,ct,hist,label,display,agreement,conf", MATRIX, ids=[m[0] for m in MATRIX])
def test_consensus_matrix_covers_every_ct_by_histology_combination(settings, case_id, ct, hist, label, display, agreement, conf):
    with _client(settings, FakeRegistry(ct_probs=ct, hist_probs=hist)) as c:
        case = _case(_post(c, NOISY, NOISY))
    k = case.consensus
    assert (k.label, k.display_name, k.agreement) == (label, display, agreement)
    if conf is None:
        assert k.confidence is None and k.review_required and "discordant_modalities" in k.review_reasons
    else:
        assert k.confidence == pytest.approx(conf, abs=1e-3) and not k.review_required
    assert [o.agent for o in case.opinions] == ["radiology", "pathology"]
    # the CT score is not a probability: it must not show up as a percentage anywhere the board speaks (the CT line shows the score)
    ct_line = next(r for r in k.rationale if r.startswith("Radiology agent"))
    assert "detector score" in ct_line and "not a probability" in ct_line and "%" not in ct_line
    ct_pct = f"{max(ct) * 100:.0f}%"
    assert ct_pct not in " ".join(k.rationale) and ct_pct not in case.report.summary
    assert "at 92%" not in case.report.summary   # no percentage in the case summary once a CT opinion is involved
    assert "CT" in case.report.summary or "not a calibrated" in case.report.summary


def test_a_concordant_normal_case_still_carries_the_ct_caution(settings):
    with _client(settings, FakeRegistry(ct_probs=CT_NORMAL, hist_probs=H_NORMAL)) as c:
        case = _case(_post(c, NOISY, NOISY))
    assert any("not reassurance" in r for r in case.consensus.rationale) and "not reassurance" in case.report.summary


def test_low_ct_score_strength_propagates_review_reasons_and_confidence(settings):
    with _client(settings, FakeRegistry(ct_probs=(0.45, 0.55), hist_probs=H_ADENO)) as c:
        k = _case(_post(c, NOISY, NOISY)).consensus
    assert k.label == "adenocarcinoma" and k.agreement == "concordant" and k.confidence == pytest.approx(0.55, abs=1e-3)
    assert k.review_required and {"low_confidence", "ambiguous_top_two"} <= set(k.review_reasons)


def test_histology_only_case_summary_does_show_its_calibrated_percentage(settings):
    with _client(settings, FakeRegistry(hist_probs=H_ADENO)) as c:
        case = _case(_post(c, None, NOISY))
    assert "at 92%" in case.report.summary and case.consensus.label == "adenocarcinoma"


@pytest.mark.parametrize("which,probs,label,display", [
    ("ct", dict(ct_probs=CT_MAL), "malignant", "Suspicious for malignancy"),
    ("ct", dict(ct_probs=CT_NORMAL), "normal", "No malignancy flagged"),
    ("histology", dict(hist_probs=H_SCC), "squamous_cell_carcinoma", "Squamous cell carcinoma"),
    ("histology", dict(hist_probs=H_NORMAL), "normal", "Normal"),
])
def test_single_modality_is_marked_single_source(settings, which, probs, label, display):
    with _client(settings, FakeRegistry(**probs)) as c:
        case = _case(_post(c, NOISY if which == "ct" else None, NOISY if which == "histology" else None))
    k = case.consensus
    assert k.agreement == "single_source" and len(case.opinions) == 1
    assert (k.label, k.display_name) == (label, display)   # that one opinion own label, no cross-check
    assert any("one modality" in r for r in k.rationale)
    if which == "ct" and label == "malignant":
        assert any("does not give a tumor type" in r for r in k.rationale)
        assert not any("%" in r for r in k.rationale)


def test_a_rejected_image_only_silences_its_own_agent(tmp_path):
    (tmp_path / "input_limits.json").write_text(json.dumps({"histology": 1.0}))
    with _client(Settings(max_upload_bytes=200_000, models_dir=tmp_path), FakeRegistry()) as c:
        case = _case(_post(c, NOISY, FLAT))
    by = {o.agent: o for o in case.opinions}
    assert by["radiology"].status == "ok" and by["pathology"].status == "rejected" and by["pathology"].rejection.code == "no_image_detail"
    assert case.consensus.agreement == "single_source" and case.consensus.label == "malignant"   # only the CT opinion remains
    assert any("was excluded" in r for r in case.consensus.rationale)
    assert any(ch.status == "fail" and ch.name.startswith("pathology") for ch in case.quality.checks)


def test_a_rejected_ct_leaves_the_histology_opinion_as_the_consensus(tmp_path):
    (tmp_path / "input_limits.json").write_text(json.dumps({"ct": 1.0}))
    with _client(Settings(max_upload_bytes=200_000, models_dir=tmp_path), FakeRegistry(hist_probs=H_SCC)) as c:
        case = _case(_post(c, FLAT, NOISY))
    by = {o.agent: o for o in case.opinions}
    assert by["radiology"].status == "rejected" and by["pathology"].status == "ok"
    k = case.consensus
    assert k.agreement == "single_source" and k.label == "squamous_cell_carcinoma" and any("Radiology agent" in r and "excluded" in r for r in k.rationale)


def test_all_images_rejected_is_a_clean_422(tmp_path):
    (tmp_path / "input_limits.json").write_text(json.dumps({"ct": 1.0, "histology": 1.0}))
    with _client(Settings(max_upload_bytes=200_000, models_dir=tmp_path), FakeRegistry()) as c:
        r = _post(c, FLAT, FLAT)
    assert r.status_code == 422 and ErrorResponse.model_validate(r.json()).error.code == "no_usable_input"


def test_no_files_and_corrupt_files(settings):
    with _client(settings, FakeRegistry()) as c:
        assert c.post("/v1/case").status_code == 422
        r = _post(c, b"not an image")
        assert r.status_code == 422 and r.json()["error"]["code"] == "no_usable_input"
        mixed = _case(_post(c, b"not an image", NOISY))
        assert mixed.opinions[0].rejection.code == "invalid_image" and mixed.opinions[1].status == "ok"


def test_ood_override_surfaces_in_the_consensus_and_quality(settings):
    ood = InputCheck(status="out_of_distribution", score=900.0, threshold=150.0)
    with _client(settings, FakeRegistry(input_check=ood)) as c:
        assert _post(c, NOISY).status_code == 422                       # rejected without the override
        case = _case(_post(c, NOISY, query="?allow_ood=true"))
    assert "input_check_failed" in case.consensus.review_reasons and case.consensus.review_required
    assert any(ch.status == "fail" for ch in case.quality.checks)


def test_quality_agent_flags_the_uncalibrated_ct_score(settings):
    with _client(settings, FakeRegistry()) as c:
        case = _case(_post(c, NOISY, None))
    cal = next(ch for ch in case.quality.checks if ch.name == "radiology: calibration")
    assert cal.status == "warn" and "not a calibrated probability" in cal.detail
    cert = next(ch for ch in case.quality.checks if ch.name == "radiology: certainty")
    assert cert.status == "warn"   # a strong CT score never reads as a pass


def test_quality_agent_always_states_the_evidence_level(settings):
    with _client(settings, FakeRegistry()) as c:
        case = _case(_post(c, NOISY, NOISY))
    assert case.quality.evidence_level == "internal_only" and any(ch.name.startswith("external validation") and ch.status == "warn" for ch in case.quality.checks)


def test_consensus_schema_refuses_inconsistent_values():
    base = dict(display_name="x", agreement="concordant", rationale=["Five chars at least."])
    with pytest.raises(ValidationError):
        Consensus(label="indeterminate", confidence=0.5, review_required=True, review_reasons=["discordant_modalities"], **{**base, "agreement": "discordant"})
    with pytest.raises(ValidationError):
        Consensus(label="normal", confidence=None, review_required=False, review_reasons=[], **base)
    with pytest.raises(ValidationError):
        Consensus(label="normal", confidence=0.9, review_required=False, review_reasons=["low_confidence"], **base)


# ---------------------------------------------------------------- report on a case
def _answer(text):
    return {"choices": [{"message": {"content": text}}]}


GOOD = {"summary": "Both images were reviewed; the classifier results are reported as the consensus without further diagnosis.",
        "observations": ["The CT slice shows aerated lungs on this single slice.", "The tissue patch shows glandular architecture."],
        "limitations": ["Single 2D images; no clinical context."]}


def _llm(responses, calls):
    it = iter(responses)

    def post(url, headers, payload, timeout):
        calls.append(payload); return next(it)
    return MedGemmaReporter("https://x.example/v1/chat/completions", "tok", "google/medgemma-4b-it", 5.0, post=post)


def test_case_report_with_medgemma_sends_every_image_and_keeps_next_steps_deterministic(settings):
    calls = []
    with _client(settings, FakeRegistry(ct_probs=CT_MAL, hist_probs=H_ADENO), reporter=_llm([_answer(json.dumps(GOOD))], calls)) as c:
        case = _case(_post(c, NOISY, NOISY))
    assert case.report.source == "medgemma" and case.report_warnings == []
    parts = calls[0]["messages"][1]["content"]
    assert sum(p["type"] == "image_url" for p in parts) == 2 and "Tumor board" in parts[-1]["text"]
    assert any("radiologist and pathologist" in s for s in case.report.next_steps)


def test_case_report_rejects_a_diagnosis_no_agent_produced_and_falls_back(settings):
    wrong = {**GOOD, "summary": "Both images are most consistent with squamous cell carcinoma, which should be treated urgently."}
    calls = []
    with _client(settings, FakeRegistry(ct_probs=CT_MAL, hist_probs=H_ADENO), reporter=_llm([_answer(json.dumps(wrong))] * 2, calls)) as c:
        case = _case(_post(c, NOISY, NOISY))
    assert len(calls) == 2 and case.report.source == "template" and case.report_warnings == ["report_fallback"]
