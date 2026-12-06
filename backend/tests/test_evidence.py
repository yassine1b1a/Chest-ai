"""Evidence facts: helper strings obey schema limits and carry the measured numbers; CT normal is never reassuring."""
from app import evidence as ev
from app.agents import quality_review
from app.report import TemplateReporter
from app.schemas import QualityCheck


def _ok(s: str) -> bool:
    return 5 <= len(s) <= 300


def test_helper_strings_fit_schema_and_state_numbers():
    for m in ("ct", "histology"):
        assert _ok(ev.external_validation_detail(m))
        for line in ev.limitation_lines(m):
            assert _ok(line)
    d = ev.external_validation_detail("ct")
    assert "91%" in d and "76%" in d and "0.93" in d and "300" in d and "IQ-OTH/NCCD" in d and "2026-11" in d
    assert "Lung-PET-CT-Dx" in d and "598" in d and "25" in d and "7% to 92%" in d and "2026-12" in d       # the second outside source, stated as a range
    assert ev.CT_EXTERNAL_N_CASES == 110 and not hasattr(ev, "CT_INTERNAL_MACRO_F1")
    assert "no outside validation" in ev.external_validation_detail("histology")
    assert "not reassurance" in ev.ct_normal_caution() and "9%" in ev.ct_normal_caution()   # misses 1 - sensitivity of malignant slices
    assert "1 in 4" in ev.ct_external_detail() or "Two outside sources" in ev.ct_external_detail()
    assert "up to 93%" in ev.ct_normal_caution() and "image window" in ev.ct_normal_caution()   # 1 - the lowest second-source sensitivity (7%)
    assert "24" in ev.ct_subtype_short() and "no better than always guessing" in ev.ct_subtype_short()


def test_quality_review_builds_valid_checks_per_modality():
    for m in ("ct", "histology"):
        QualityCheck(name=f"external validation: {m}", status="warn", detail=ev.external_validation_detail(m))
    q = quality_review([])
    assert [c.name for c in q.checks] == ["external validation: ct", "external validation: histology"]


def test_ct_normal_report_has_caution(settings):
    from fastapi.testclient import TestClient
    from app.main import create_app
    from app.schemas import PredictionResponse
    from conftest import FakeRegistry
    from test_report import IMG, _textured
    with TestClient(create_app(FakeRegistry(ct_probs=(0.93, 0.07)), settings)) as c:
        r = c.post("/v1/predict/ct", files={"file": ("a.png", _textured(), "image/png")})
        resp = PredictionResponse.model_validate(r.json())
    rep = TemplateReporter().generate(resp, IMG)
    text = " ".join([*rep.observations, *rep.limitations])
    assert "not reassurance" in text and "9%" in text
    assert all(_ok(x) for x in rep.limitations)
