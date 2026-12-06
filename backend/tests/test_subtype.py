"""Optional CT subtype hint (schema 1.6): contract, loader, head maths, registry gating, board, report, API. No torch weights needed."""
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from app.agents import quality_review
from app.config import Settings
from app.dino import CANCER_TYPES, EMBED_DIM, DetectorArtifacts, DinoDetector, KnnGuard, LinearHead, SubtypeHead, load_subtype
from app.evidence import ct_subtype_detail, ct_subtype_short
from app.inference import _subtype_hint
from app.main import create_app
from app.report import MedGemmaReporter, ReportError, TemplateReporter, build_user_text, check_consistency, parse_draft
from app.schemas import CaseResponse, PredictionResponse, ReportResponse, SubtypeInfo

from conftest import FakeRegistry, make_subtype, png_bytes

IM = Image.new("RGB", (64, 64), (10, 20, 30))
CT_MAL, CT_NORMAL = (0.05, 0.95), (0.95, 0.05)
H_ADENO, H_NORMAL, H_SCC = (0.92, 0.04, 0.04), (0.04, 0.92, 0.04), (0.04, 0.04, 0.92)
ADENO_TOP = make_subtype((0.7, 0.2, 0.1))
SCC_TOP = make_subtype((0.1, 0.2, 0.7))
LCC_TOP = make_subtype((0.2, 0.6, 0.2))


# ---------------------------------------------------------------- SubtypeInfo validators
def _dump(**over):
    d = make_subtype().model_dump()
    d.update(over)
    return d


def test_subtype_info_valid_defaults():
    s = make_subtype((0.2, 0.5, 0.3), provisional=True, temperature=1.7)
    assert s.label == "large_cell_carcinoma" and s.display_name == "Large cell carcinoma"
    assert [p.label for p in s.probabilities] == ["large_cell_carcinoma", "squamous_cell_carcinoma", "adenocarcinoma"]
    assert s.validation == "in_dataset_only" and s.provisional is True and s.temperature == 1.7


def _probs(*pairs):
    return [{"label": l, "display_name": l, "probability": p} for l, p in pairs]


A, L, S = "adenocarcinoma", "large_cell_carcinoma", "squamous_cell_carcinoma"
BROKEN = {
    "does not sum to 1": dict(probabilities=_probs((A, 0.5), (L, 0.3), (S, 0.1))),
    "not sorted": dict(probabilities=_probs((A, 0.3), (L, 0.5), (S, 0.2))),
    "duplicate label": dict(probabilities=_probs((A, 0.5), (A, 0.3), (S, 0.2))),
    "foreign label": dict(probabilities=_probs((A, 0.5), ("malignant", 0.3), (S, 0.2))),
    "normal as a label": dict(probabilities=_probs((A, 0.5), ("normal", 0.3), (S, 0.2))),
    "only two": dict(probabilities=_probs((A, 0.6), (L, 0.4))),
    "four entries": dict(probabilities=_probs((A, 0.4), (L, 0.3), (S, 0.2), (A, 0.1))),
    "label is not the top": dict(label=S),
    "label outside the three types": dict(label="malignant"),
    "temperature zero": dict(temperature=0.0),
    "temperature negative": dict(temperature=-1.0),
    "other validation": dict(validation="externally_validated"),
    "missing provisional": dict(provisional=None),
}


@pytest.mark.parametrize("name", list(BROKEN))
def test_subtype_info_refuses_each_broken_invariant(name):
    base = _dump(probabilities=_probs((A, 0.5), (L, 0.3), (S, 0.2)), label=A, display_name="Adenocarcinoma")
    SubtypeInfo.model_validate(base)    # the baseline is valid
    with pytest.raises(ValidationError):
        SubtypeInfo.model_validate({**base, **BROKEN[name]})


def test_subtype_info_forbids_extra_fields_and_probability_out_of_range():
    with pytest.raises(ValidationError):
        SubtypeInfo.model_validate({**_dump(), "surprise": 1})
    with pytest.raises(ValidationError):
        SubtypeInfo.model_validate(_dump(probabilities=_probs((A, 1.5), (L, -0.3), (S, -0.2))))


# ---------------------------------------------------------------- PredictionResponse invariant
def _body(make_client, modality="ct", **reg):
    with make_client(FakeRegistry(**reg)) as c:
        r = c.post(f"/v1/predict/{modality}", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200, r.text
    return r.json()


def test_prediction_response_accepts_a_subtype_for_a_malignant_ct(make_client):
    body = _body(make_client)
    assert body["subtype"] is None
    ok = PredictionResponse.model_validate({**body, "subtype": ADENO_TOP.model_dump()})
    assert ok.subtype.label == "adenocarcinoma"


def test_prediction_response_refuses_a_subtype_for_a_normal_ct(make_client):
    body = _body(make_client, ct_probs=CT_NORMAL)
    assert body["prediction"]["label"] == "normal"
    with pytest.raises(ValidationError, match="malignant"):
        PredictionResponse.model_validate({**body, "subtype": ADENO_TOP.model_dump()})


def test_prediction_response_refuses_a_subtype_for_histology(make_client):
    body = _body(make_client, modality="histology", hist_probs=H_ADENO)
    with pytest.raises(ValidationError):
        PredictionResponse.model_validate({**body, "subtype": ADENO_TOP.model_dump()})


def test_prediction_response_refuses_a_subtype_without_a_detector(make_client):
    body = _body(make_client)
    with pytest.raises(ValidationError):
        PredictionResponse.model_validate({**body, "detector": None, "subtype": ADENO_TOP.model_dump()})
    assert PredictionResponse.model_validate({**body, "detector": None}).subtype is None


# ---------------------------------------------------------------- load_subtype
def _arrays(**over):
    r = np.random.default_rng(3)
    a = dict(mean=r.normal(0, 0.01, EMBED_DIM), scale=r.uniform(0.01, 0.05, EMBED_DIM),
             coef=r.normal(size=(3, EMBED_DIM)), intercept=np.array([0.1, -0.2, 0.3]))
    a.update(over)
    return a


def _write(tmp, meta=None, stem="dino_subtype_ct", skip_json=False, skip_npz=False, **over):
    if not skip_npz:
        np.savez(tmp / f"{stem}.npz", **_arrays(**over))
    if not skip_json:
        m = {"classes": list(CANCER_TYPES), "temperature": 1.5, "provisional": True} if meta is None else meta
        (tmp / f"{stem}.json").write_text(json.dumps(m), encoding="utf-8")
    return tmp


def test_load_subtype_is_none_when_the_files_are_absent(tmp_path):
    assert load_subtype(tmp_path) is None
    assert load_subtype(tmp_path / "does_not_exist") is None
    _write(tmp_path, skip_json=True)
    assert load_subtype(tmp_path) is None            # one file alone is also "absent"
    other = tmp_path / "b"; other.mkdir()
    _write(other, skip_npz=True)
    assert load_subtype(other) is None


def test_load_subtype_happy_path(tmp_path):
    import hashlib
    _write(tmp_path)
    h = load_subtype(tmp_path)
    assert isinstance(h, SubtypeHead) and h.classes == CANCER_TYPES == tuple(h.classes)
    assert h.coef.shape == (3, EMBED_DIM) and h.intercept.shape == (3,) and h.mean.shape == h.scale.shape == (EMBED_DIM,)
    assert h.temperature == 1.5 and h.provisional is True
    assert h.version == hashlib.sha256((tmp_path / "dino_subtype_ct.npz").read_bytes()).hexdigest()[:12]


def test_load_subtype_defaults_and_custom_stem(tmp_path):
    _write(tmp_path, meta={"classes": list(CANCER_TYPES)}, stem="alt")
    h = load_subtype(tmp_path, "alt")
    assert h.temperature == 1.0 and h.provisional is False
    assert load_subtype(tmp_path) is None             # default stem is not there


@pytest.mark.parametrize("classes", [
    ["large_cell_carcinoma", "adenocarcinoma", "squamous_cell_carcinoma"],   # right set, wrong order
    ["adenocarcinoma", "large_cell_carcinoma"], ["adenocarcinoma", "large_cell_carcinoma", "squamous_cell_carcinoma", "normal"],
    ["adenocarcinoma", "normal", "squamous_cell_carcinoma"], [],
])
def test_load_subtype_refuses_other_class_lists(tmp_path, classes):
    _write(tmp_path, meta={"classes": classes})
    with pytest.raises(ValueError, match="classes"):
        load_subtype(tmp_path)


def test_load_subtype_refuses_missing_classes_key(tmp_path):
    _write(tmp_path, meta={"temperature": 1.0})
    with pytest.raises(ValueError, match="classes"):
        load_subtype(tmp_path)


@pytest.mark.parametrize("over", [
    dict(mean=np.zeros(EMBED_DIM - 1)), dict(scale=np.ones(EMBED_DIM + 1)), dict(coef=np.zeros((2, EMBED_DIM))),
    dict(coef=np.zeros((3, EMBED_DIM - 1))), dict(coef=np.zeros(EMBED_DIM)), dict(intercept=np.zeros(2)),
], ids=["mean", "scale", "coef-rows", "coef-cols", "coef-1d", "intercept"])
def test_load_subtype_refuses_wrong_shapes(tmp_path, over):
    _write(tmp_path, **over)
    with pytest.raises(ValueError, match="shapes"):
        load_subtype(tmp_path)


@pytest.mark.parametrize("field", ["mean", "scale", "coef", "intercept"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_load_subtype_refuses_non_finite_values(tmp_path, field, bad):
    a = _arrays()[field].copy(); a.flat[1] = bad
    _write(tmp_path, **{field: a})
    with pytest.raises(ValueError, match="non-finite"):
        load_subtype(tmp_path)


@pytest.mark.parametrize("bad", [0.0, -0.5])
def test_load_subtype_refuses_a_non_positive_scale(tmp_path, bad):
    s = np.ones(EMBED_DIM); s[7] = bad
    _write(tmp_path, scale=s)
    with pytest.raises(ValueError, match="scale"):
        load_subtype(tmp_path)


@pytest.mark.parametrize("t", [0, -1.0, float("nan"), float("inf")])
def test_load_subtype_refuses_a_bad_temperature(tmp_path, t):
    _write(tmp_path, meta={"classes": list(CANCER_TYPES), "temperature": t})
    with pytest.raises(ValueError, match="temperature"):
        load_subtype(tmp_path)


# ---------------------------------------------------------------- SubtypeHead.probs
def _head(seed=1, temperature=1.0, provisional=False, scale_c=1.0):
    r = np.random.default_rng(seed)
    return SubtypeHead(CANCER_TYPES, r.normal(0, 0.01, EMBED_DIM), r.uniform(0.01, 0.05, EMBED_DIM), r.normal(size=(3, EMBED_DIM)) * scale_c,
                       r.normal(size=3), temperature, provisional, "v" * 12)


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.5])
def test_probs_equal_the_explicit_numpy_formula(temperature):
    h, e = _head(temperature=temperature), np.random.default_rng(9).normal(size=EMBED_DIM) * 4.0   # unnormalised on purpose
    z = (e / np.linalg.norm(e) - h.mean) / h.scale
    logits = (h.coef @ z + h.intercept) / temperature
    expected = np.exp(logits - logits.max()); expected /= expected.sum()
    p = h.probs(e)
    assert p.shape == (3,) and np.allclose(p, expected, atol=1e-12) and p.sum() == pytest.approx(1.0, abs=1e-12) and (p >= 0).all()


def test_probs_are_scale_invariant_and_temperature_softens():
    e = np.random.default_rng(4).normal(size=EMBED_DIM)
    assert np.allclose(_head().probs(e), _head().probs(e * 77.0), atol=1e-9)
    assert _head(temperature=5.0).probs(e).max() < _head(temperature=1.0).probs(e).max()


def test_probs_do_not_overflow_on_huge_logits():
    p = _head(scale_c=1e4).probs(np.random.default_rng(5).normal(size=EMBED_DIM))
    assert np.isfinite(p).all() and p.sum() == pytest.approx(1.0)


# ---------------------------------------------------------------- _subtype_hint gating
def _det(subtype, threshold=0.4):
    emb = np.zeros(EMBED_DIM, dtype=np.float32); emb[0] = 1.0
    head = LinearHead(np.zeros(EMBED_DIM), np.ones(EMBED_DIM), np.zeros(EMBED_DIM), 0.0, threshold)
    art = DetectorArtifacts(head, KnnGuard(np.tile(emb, (8, 1)), 3, 0.3), {"classes": ["normal", "malignant"]}, "a" * 12)
    return DinoDetector(lambda im: emb, art, "t", subtype), emb


def test_hint_is_none_without_a_subtype_head():
    det, emb = _det(None)
    assert _subtype_hint(det, 5.0, emb) is None


@pytest.mark.parametrize("score,expect", [(-3.0, False), (0.3999, False), (0.4, False), (0.4001, True), (7.0, True)])
def test_hint_only_above_the_detector_threshold(score, expect):
    det, emb = _det(_head())
    assert (_subtype_hint(det, score, emb) is not None) is expect


def test_hint_gating_follows_a_negative_threshold():
    det, emb = _det(_head(), threshold=-0.5)
    assert _subtype_hint(det, -0.5, emb) is None and _subtype_hint(det, -0.4, emb) is not None


@pytest.mark.parametrize("seed", range(25))
def test_hint_probabilities_are_sorted_and_sum_to_one_after_rounding(seed):
    det, _ = _det(_head(seed=seed, temperature=0.3 + seed * 0.1, scale_c=0.05 * (1 + seed % 4)))
    feat = np.random.default_rng(100 + seed).normal(size=EMBED_DIM)
    hint = _subtype_hint(det, 1.0, feat)
    ps = [c.probability for c in hint.probabilities]
    assert sum(ps) == pytest.approx(1.0, abs=1e-9) and ps == sorted(ps, reverse=True)
    assert hint.label == hint.probabilities[0].label and {c.label for c in hint.probabilities} == set(CANCER_TYPES)
    assert all(c.probability == round(c.probability, 6) for c in hint.probabilities)
    raw = det.subtype.probs(feat)
    assert max(abs(c.probability - raw[CANCER_TYPES.index(c.label)]) for c in hint.probabilities) < 2e-6


def test_hint_passes_provisional_temperature_and_names_through():
    for prov, t in [(True, 1.7), (False, 0.8)]:
        det, _ = _det(_head(seed=2, temperature=t, provisional=prov))
        hint = _subtype_hint(det, 1.0, np.random.default_rng(1).normal(size=EMBED_DIM))
        assert hint.provisional is prov and hint.temperature == t and hint.validation == "in_dataset_only"
        assert hint.display_name == {"adenocarcinoma": "Adenocarcinoma", "large_cell_carcinoma": "Large cell carcinoma",
                                     "squamous_cell_carcinoma": "Squamous cell carcinoma"}[hint.label]


# ---------------------------------------------------------------- API: predict / report / case
def _post_ct(c, path="/v1/predict/ct", q=""):
    return c.post(path + q, files={"file": ("a.png", png_bytes(), "image/png")})


def test_predict_ct_returns_the_subtype_hint_end_to_end(make_client):
    with make_client(FakeRegistry(subtype=LCC_TOP)) as c:
        r = _post_ct(c)
        hist = c.post("/v1/predict/histology", files={"file": ("a.png", png_bytes(), "image/png")})
    body = PredictionResponse.model_validate(r.json())
    assert body.schema_version == "1.7" and body.prediction.label == "malignant"
    assert body.subtype == LCC_TOP and r.json()["subtype"]["validation"] == "in_dataset_only"
    assert PredictionResponse.model_validate(hist.json()).subtype is None


def test_predict_ct_normal_never_carries_the_hint(make_client):
    with make_client(FakeRegistry(ct_probs=CT_NORMAL, subtype=LCC_TOP)) as c:
        body = PredictionResponse.model_validate(_post_ct(c).json())
    assert body.prediction.label == "normal" and body.subtype is None


def test_report_route_template_mentions_the_hint_and_limitations_stay_valid(make_client):
    with make_client(FakeRegistry(subtype=ADENO_TOP)) as c:
        body = ReportResponse.model_validate(_post_ct(c, "/v1/report/ct").json())
    rep = body.report
    assert any(o.startswith("Subtype hint (checked only inside the Kaggle dataset, not a diagnosis): Adenocarcinoma ranks first; histology gives the type.")
               for o in rep.observations)
    assert not any("only histology can" in o for o in rep.observations)       # replaced by the hint line
    assert len(rep.limitations) <= 4 and ct_subtype_short() in rep.limitations
    assert all(5 <= len(x) <= 300 for x in [*rep.observations, *rep.limitations])
    assert body.analysis.subtype == ADENO_TOP and "%" not in rep.summary


def test_report_without_a_hint_has_no_subtype_text(make_client):
    with make_client(FakeRegistry()) as c:
        rep = ReportResponse.model_validate(_post_ct(c, "/v1/report/ct").json()).report
    assert not any("Subtype" in x or "subtype" in x for x in [*rep.observations, *rep.limitations])
    assert any("only histology can" in o for o in rep.observations)


def test_evidence_texts_fit_the_schema_line_limits():
    assert 5 <= len(ct_subtype_short()) <= 300 and 5 <= len(ct_subtype_detail()) <= 300


def _case(c, ct=True, hist=True, query=""):
    files = {}
    if ct: files["ct"] = ("ct.png", png_bytes(), "image/png")
    if hist: files["histology"] = ("h.png", png_bytes(), "image/png")
    r = c.post(f"/v1/case{query}", files=files)
    assert r.status_code == 200, r.text
    return CaseResponse.model_validate(r.json())


@pytest.mark.parametrize("sub,hist,word,hist_name", [
    (ADENO_TOP, H_ADENO, "matches", "Adenocarcinoma"), (SCC_TOP, H_SCC, "matches", "Squamous cell carcinoma"),
    (SCC_TOP, H_ADENO, "differs from", "Adenocarcinoma"), (LCC_TOP, H_SCC, "differs from", "Squamous cell carcinoma"),
    (ADENO_TOP, H_SCC, "differs from", "Squamous cell carcinoma"),
])
def test_concordant_consensus_compares_the_hint_with_histology(settings, sub, hist, word, hist_name):
    with TestClient(create_app(FakeRegistry(ct_probs=CT_MAL, hist_probs=hist, subtype=sub), settings)) as c:
        case = _case(c)
    k = case.consensus
    line = next(r for r in k.rationale if r.startswith("CT subtype hint ("))
    assert line == f"CT subtype hint ({sub.display_name}) {word} histology ({hist_name}); histology decides the type."
    assert k.display_name == hist_name and k.agreement == "concordant"    # histology decides, whatever the hint says
    assert not any("the type comes from histology" in r for r in k.rationale)


@pytest.mark.parametrize("ct,hist", [(CT_MAL, H_ADENO), (CT_MAL, H_SCC), (CT_MAL, H_NORMAL), (CT_NORMAL, H_ADENO), (CT_NORMAL, H_NORMAL), (CT_MAL, None), (CT_NORMAL, None)])
def test_the_hint_never_changes_label_agreement_confidence_or_review(settings, ct, hist):
    def run(sub):
        with TestClient(create_app(FakeRegistry(ct_probs=ct, hist_probs=hist or H_ADENO, subtype=sub), settings)) as c:
            return _case(c, hist=hist is not None).consensus
    with_hint, without = run(SCC_TOP), run(None)
    for f in ("label", "display_name", "agreement", "confidence", "review_required", "review_reasons"):
        assert getattr(with_hint, f) == getattr(without, f), f


def test_without_a_hint_the_old_rationale_is_kept(settings):
    with TestClient(create_app(FakeRegistry(ct_probs=CT_MAL, hist_probs=H_ADENO), settings)) as c:
        both = _case(c).consensus
        ct_only = _case(c, hist=False).consensus
    assert any("the type comes from histology" in r for r in both.rationale) and not any("subtype" in r.lower() for r in both.rationale)
    assert any("does not give a tumor type" in r for r in ct_only.rationale) and not any("subtype" in r.lower() for r in ct_only.rationale)


def test_single_source_malignant_ct_names_the_hint(settings):
    with TestClient(create_app(FakeRegistry(ct_probs=CT_MAL, subtype=LCC_TOP), settings)) as c:
        k = _case(c, hist=False).consensus
    assert k.agreement == "single_source" and k.label == "malignant"
    assert "CT subtype hint (not validated outside its dataset): Large cell carcinoma; only histology gives the type." in k.rationale
    assert not any("does not give a tumor type" in r for r in k.rationale)


def test_a_rejected_histology_leaves_a_single_source_ct_with_the_hint(tmp_path):
    (tmp_path / "input_limits.json").write_text(json.dumps({"histology": 1.0}))
    noisy = io.BytesIO(); Image.fromarray(np.random.default_rng(2).integers(0, 255, (200, 200, 3), dtype=np.uint8)).save(noisy, "PNG")
    with TestClient(create_app(FakeRegistry(ct_probs=CT_MAL, subtype=ADENO_TOP), Settings(max_upload_bytes=200_000, models_dir=tmp_path))) as c:
        r = c.post("/v1/case", files={"ct": ("c.png", noisy.getvalue(), "image/png"), "histology": ("h.png", png_bytes(), "image/png")})
    case = CaseResponse.model_validate(r.json())
    assert {o.agent: o.status for o in case.opinions} == {"radiology": "ok", "pathology": "rejected"}
    assert case.consensus.agreement == "single_source" and any(x.startswith("CT subtype hint (not validated") for x in case.consensus.rationale)


def test_no_hint_line_for_a_normal_ct_or_histology_only_case(settings):
    with TestClient(create_app(FakeRegistry(ct_probs=CT_NORMAL, hist_probs=H_NORMAL, subtype=ADENO_TOP), settings)) as c:
        assert not any("subtype" in r.lower() for r in _case(c).consensus.rationale)
        assert not any("subtype" in r.lower() for r in _case(c, ct=False).consensus.rationale)


def test_quality_check_for_the_hint_exists_only_with_a_hint(settings):
    name = "external validation: ct subtype"
    with TestClient(create_app(FakeRegistry(subtype=ADENO_TOP), settings)) as c:
        with_hint = _case(c)
        hist_only = _case(c, ct=False)
    chk = [x for x in with_hint.quality.checks if x.name == name]
    assert len(chk) == 1 and chk[0].status == "warn" and chk[0].detail == ct_subtype_detail()
    assert not any(x.name == name for x in hist_only.quality.checks)
    with TestClient(create_app(FakeRegistry(), settings)) as c:
        assert not any(x.name == name for x in _case(c).quality.checks)
    with TestClient(create_app(FakeRegistry(ct_probs=CT_NORMAL, subtype=ADENO_TOP), settings)) as c:
        assert not any(x.name == name for x in _case(c).quality.checks)
    assert len(with_hint.quality.checks) <= 20 and quality_review(with_hint.opinions).checks == with_hint.quality.checks


def test_case_report_template_carries_the_hint_rationale(settings):
    with TestClient(create_app(FakeRegistry(ct_probs=CT_MAL, hist_probs=H_ADENO, subtype=SCC_TOP), settings)) as c:
        case = _case(c)
    assert any("differs from histology" in o for o in case.report.observations)
    assert len(case.report.limitations) <= 4 and all(5 <= len(x) <= 300 for x in case.report.limitations)


# ---------------------------------------------------------------- MedGemma consistency
GOOD = {"summary": "The detector output is Suspicious for malignancy; the image appears to show an irregular density.",
        "observations": ["The slice appears to show a focal density.", "Findings are limited to one slice."],
        "limitations": ["Single 2D slice; no clinical context."]}


def _answer(d):
    return {"choices": [{"message": {"content": json.dumps(d)}}]}


def _reporter(responses, calls=None):
    it = iter(responses)

    def post(url, headers, payload, timeout):
        if calls is not None: calls.append(payload)
        return next(it)
    return MedGemmaReporter("https://x.example/v1/chat/completions", "tok", "google/medgemma-4b-it", 5.0, post=post)


def _resp(make_client, sub=ADENO_TOP):
    with make_client(FakeRegistry(subtype=sub)) as c:
        return PredictionResponse.model_validate(_post_ct(c).json())


def test_check_consistency_allows_the_hint_name_but_not_another_type():
    named = parse_draft(json.dumps({**GOOD, "observations": ["The pattern is only a hint towards adenocarcinoma on this slice."]}))
    check_consistency(named, {"Suspicious for malignancy", "Adenocarcinoma"})
    with pytest.raises(ReportError, match="different diagnosis"):
        check_consistency(named, {"Suspicious for malignancy"})


def test_medgemma_single_image_accepts_the_hint_name_and_rejects_another_type(make_client):
    resp = _resp(make_client)
    ok = {**GOOD, "observations": ["Adenocarcinoma ranks first only as an unvalidated hint.", "Findings are limited to one slice."]}
    calls = []
    rep = _reporter([_answer(ok)], calls).generate(resp, IM)
    assert rep.source == "medgemma" and len(calls) == 1
    text = calls[0]["messages"][1]["content"][-1]["text"]
    assert "Subtype hint (NOT validated outside its dataset; never state it as a diagnosis): Adenocarcinoma." in text
    other = {**GOOD, "summary": "The slice is most consistent with squamous cell carcinoma of the lung on this image."}
    with pytest.raises(ReportError, match="different diagnosis"):
        _reporter([_answer(other)] * 2).generate(resp, IM)
    large = {**GOOD, "limitations": ["It could also be large cell carcinoma, which only histology can tell."]}
    with pytest.raises(ReportError, match="different diagnosis"):
        _reporter([_answer(large)] * 2).generate(resp, IM)


def test_user_text_mentions_the_hint_only_when_present(make_client):
    assert "Subtype hint" not in build_user_text(_resp(make_client, None))
    assert "NOT validated" in build_user_text(_resp(make_client))


def test_case_medgemma_allows_the_top_hint_name_only(settings):
    mention = {**GOOD, "observations": ["Large cell carcinoma is only an unvalidated hint from the CT slice.", "Findings are limited."]}
    with TestClient(create_app(FakeRegistry(ct_probs=CT_MAL, hist_probs=H_ADENO, subtype=LCC_TOP), settings, reporter=_reporter([_answer(mention)]))) as c:
        ok = _case(c)
    assert ok.report.source == "medgemma" and ok.report_warnings == []
    # the second-ranked name is not the hint a report may repeat
    sec = {**GOOD, "observations": ["Squamous cell carcinoma cannot be excluded on this slice.", "Findings are limited."]}
    with TestClient(create_app(FakeRegistry(ct_probs=CT_MAL, hist_probs=H_ADENO, subtype=LCC_TOP), settings, reporter=_reporter([_answer(sec)] * 2))) as c:
        bad = _case(c)
    assert bad.report.source == "template" and bad.report_warnings == ["report_fallback"]


def test_template_report_limitations_cap_at_four_with_a_hint(make_client):
    rep = TemplateReporter().generate(_resp(make_client), IM)
    assert len(rep.limitations) == 4 and rep.limitations[-1] == ct_subtype_short()
