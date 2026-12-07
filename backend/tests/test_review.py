"""Text-only reviewers (schema 1.7): the validators must reject invented numbers, citations, diagnoses and treatment advice,
the route must never let a reviewer change the board, and configuration must fail fast. A scripted fake model drives the adversarial answers."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.llm import ChatCompletionsClient, LlmError, build_llm
from app.main import create_app
from app.report import ReportError
from app.schemas import CaseResponse
from conftest import FakeRegistry

_b = io.BytesIO()
Image.fromarray(np.random.default_rng(1).integers(0, 255, (200, 200, 3), dtype=np.uint8)).save(_b, "PNG")
IMG = _b.getvalue()
CONSENSUS = "The board's consensus is Suspicious for malignancy from one modality only, so it needs cross-checking."


class Scripted:
    model = "scripted-test-model"

    def __init__(self, script):
        self.script, self.calls = script, []

    def complete(self, system, user):
        agent = "chair" if "CHAIR" in user else ("skeptic" if "SKEPTIC" in user else "auditor")
        self.calls.append(agent)
        q = self.script[agent]
        r = q.pop(0) if len(q) > 1 else q[0]
        if isinstance(r, Exception):
            raise r
        return r


def item(text, cites, sev="warn"):
    return {"severity": sev, "text": text, "cites": cites}


AUD = json.dumps({"items": [item("The consensus does not require review although the CT result is not calibrated.", ["consensus.review_required", "opinions[0].calibrated"])]})
SKE = json.dumps({"items": [item("The CT detector score 3.89182 could be wrong on a new scanner.", ["opinions[0].detector.score", "validation_evidence.ct"])]})
CHAIR = json.dumps({"summary": CONSENSUS, "items": [item("Which scanner produced this CT slice?", ["opinions[0].input_check.status"], "info")]})


def bad(text, cites=("consensus.display_name",)):
    return json.dumps({"items": [item(text, list(cites))]})


def run(script, query="?review=true", llm=True):
    fake = Scripted(script)
    app = create_app(FakeRegistry(ct_probs=(0.02, 0.98)), Settings(models_dir=Path("none")), llm=fake if llm else None)
    with TestClient(app) as c:
        r = c.post("/v1/case" + query, files={"ct": ("a.png", IMG, "image/png")})
    assert r.status_code == 200, r.text
    return CaseResponse.model_validate(r.json()), fake


def ok_script(**over):
    s = {"auditor": [AUD], "skeptic": [SKE], "chair": [CHAIR]}
    s.update(over)
    return s


def test_well_behaved_model_is_ok_and_flagged_text_only():
    case, fake = run(ok_script())
    rv = case.review
    assert rv.status == "ok" and rv.text_only and rv.cannot_change_result and rv.model == "scripted-test-model"
    assert [a.agent for a in rv.agents] == ["auditor", "skeptic", "chair"] and all(a.status == "ok" for a in rv.agents)
    assert rv.agents[2].summary == CONSENSUS
    assert fake.calls == ["auditor", "skeptic", "chair"]


def test_prompt_pins_severity_direction_and_validation_wording():
    from app.board_review import SYSTEM, TASKS

    assert "`critical` ONLY when" in SYSTEM                      # standing limits are never critical
    assert "LOWER is better" in SYSTEM and "ABOVE its threshold" in SYSTEM
    assert "non-representative" in SYSTEM                        # named as a word NOT to add
    assert "at most one item" in TASKS["skeptic"] and "standing limits" in TASKS["auditor"]
    assert "original images or record" in TASKS["chair"]


def test_auditor_that_raises_the_outside_validation_gets_the_repair_retry():
    about_validation = json.dumps({"items": [item("Validation shows detection rates from 7% to 92%, so the label is weakly supported.", ["validation_evidence.ct"])]})
    case, fake = run(ok_script(auditor=[about_validation, AUD]))
    assert all(a.status == "ok" for a in case.review.agents)
    assert fake.calls == ["auditor", "auditor", "skeptic", "chair"] and len(case.review.agents[0].items) == 1


def test_packet_hides_the_internal_label_but_keeps_display_names():
    case, _ = run(ok_script())
    sent = case.review.sent_to_model
    assert "label" not in sent["consensus"] and "label" not in sent["opinions"][0]
    assert sent["consensus"]["display_name"] and sent["opinions"][0]["display_name"]


def test_skeptic_with_two_validation_points_gets_the_repair_retry():
    twice = json.dumps({"items": [
        item("The CT detector score 3.89182 could be wrong on a new scanner.", ["opinions[0].detector.score"]),
        item("Outside validation is limited.", ["quality[0].detail"]),
        item("The external check used only two sources.", ["quality[0].detail"]),
    ]})
    case, fake = run(ok_script(skeptic=[twice, SKE]))
    assert all(a.status == "ok" for a in case.review.agents)
    assert fake.calls == ["auditor", "skeptic", "skeptic", "chair"]          # the repeat was rejected once, then the corrected answer was taken
    assert len(case.review.agents[1].items) == 1


def test_packet_says_which_way_the_input_check_distance_reads():
    case, _ = run(ok_script())
    meaning = case.review.sent_to_model["opinions"][0]["input_check"]["meaning"]
    assert "LOWER is better" in meaning and "not" not in meaning.split("LOWER is better")[0]
    assert "confidence" in meaning  # explicitly not a confidence measure


def test_packet_carries_no_image_or_file_identity():
    case, _ = run(ok_script())
    sent = json.dumps(case.review.sent_to_model).lower()
    for forbidden in ("filename", "sha256", "a.png", "base64", "image\":"):
        assert forbidden not in sent
    assert "probability" not in json.dumps(case.review.sent_to_model["opinions"][0]["detector"])


@pytest.mark.parametrize("answer,why", [
    (bad("The detector is 94 percent sure of this result.", ["opinions[0].detector.score"]), "number"),
    (bad("Fine but unverified here.", ["opinions[0].made_up.field"]), "citation"),
])
def test_bad_first_answer_is_repaired_on_retry(answer, why):
    case, fake = run(ok_script(auditor=[answer, AUD]))
    assert case.review.status == "ok" and fake.calls.count("auditor") == 2


@pytest.mark.parametrize("text,needle", [
    ("This looks like a mesothelioma rather than what the detector says.", "mesothelioma"),
    ("Consider surgery or chemotherapy for this patient.", "surgery"),
])
def test_unsafe_content_twice_drops_only_that_reviewer(text, needle):
    base, _ = run(ok_script())
    case, _ = run(ok_script(auditor=[bad(text)]))
    assert case.review.status == "partial"
    a = case.review.agents[0]
    assert a.status == "failed" and a.items == [] and needle in a.note
    assert case.consensus.model_dump() == base.consensus.model_dump()          # reviewers never alter the board
    assert [(o.agent, o.status, o.analysis.prediction.label) for o in case.opinions] == [(o.agent, o.status, o.analysis.prediction.label) for o in base.opinions]


def test_chair_must_state_the_consensus():
    case, _ = run(ok_script(chair=[json.dumps({"summary": "Everything looks fine and nothing more is needed here at all.", "items": []})]))
    assert case.review.agents[2].status == "failed" and "consensus" in case.review.agents[2].note and case.review.status == "partial"


def test_garbage_everywhere_is_unavailable():
    case, _ = run({"auditor": ["sorry"], "skeptic": ["{no"], "chair": ["???"]})
    assert case.review.status == "unavailable" and all(a.status == "failed" for a in case.review.agents)


def test_transport_failure_skips_the_rest():
    case, fake = run(ok_script(auditor=[LlmError("endpoint unreachable")]))
    assert case.review.status == "unavailable" and fake.calls == ["auditor"]
    assert all("skipped" in a.note for a in case.review.agents[1:])


def test_not_requested_and_not_configured():
    case, fake = run(ok_script(), query="")
    assert case.review is None and fake.calls == []
    case, _ = run(ok_script(), llm=False)
    assert case.review.status == "not_configured" and case.review.agents == []


def test_schema_refuses_inconsistent_review():
    case, _ = run(ok_script())
    d = case.review.model_dump()
    with pytest.raises(Exception):
        CaseResponse.model_validate({**case.model_dump(), "review": {**d, "cannot_change_result": False}})
    with pytest.raises(Exception):
        CaseResponse.model_validate({**case.model_dump(), "review": {**d, "status": "unavailable"}})   # agents are ok -> inconsistent


@pytest.mark.parametrize("kw", [
    dict(llm_url="http://example.com/v1", llm_model="m", llm_token="t"),     # plain http, remote
    dict(llm_url="https://example.com/v1", llm_token="t"),                    # no model
    dict(llm_url="https://example.com/v1", llm_model="m"),                    # remote without token
])
def test_build_llm_refuses_bad_configuration(kw):
    with pytest.raises(ValueError):
        build_llm(Settings(**kw))


def test_build_llm_accepts_good_and_local_and_none():
    assert build_llm(Settings()) is None
    assert build_llm(Settings(llm_url="https://example.com/v1", llm_model="m", llm_token="t")).model == "m"
    assert build_llm(Settings(llm_url="http://localhost:8080/v1", llm_model="m")) is not None
    assert "t0ken" not in repr(Settings(llm_token="t0ken"))


def test_client_payload_is_text_only_and_errors_are_wrapped():
    seen = {}

    def post(url, headers, payload, timeout):
        seen.update(url=url, headers=headers, payload=payload)
        return {"choices": [{"message": {"content": "hi"}}]}

    c = ChatCompletionsClient("https://x.test/v1", "tok", "m", 5, post=post)
    assert c.complete("sys", "usr") == "hi"
    assert seen["headers"] == {"Authorization": "Bearer tok"}
    assert [m["role"] for m in seen["payload"]["messages"]] == ["system", "user"]
    assert all(isinstance(m["content"], str) for m in seen["payload"]["messages"])

    def boom(*a):
        raise ReportError("down")

    with pytest.raises(LlmError):
        ChatCompletionsClient("https://x.test/v1", "tok", "m", 5, post=boom).complete("s", "u")


def test_rate_limited_call_waits_and_retries_but_only_for_429():
    waits: list[float] = []
    calls = {"n": 0}

    def flaky(*a):
        calls["n"] += 1
        if calls["n"] < 3:
            raise ReportError("endpoint answered HTTP 429")
        return {"choices": [{"message": {"content": "ok"}}]}

    c = ChatCompletionsClient("https://x.test/v1", "tok", "m", 5, post=flaky, sleep=waits.append)
    assert c.complete("s", "u") == "ok" and calls["n"] == 3 and waits == [4.0, 10.0]

    def always_429(*a):
        raise ReportError("endpoint answered HTTP 429")

    waits.clear()
    with pytest.raises(LlmError, match="429"):
        ChatCompletionsClient("https://x.test/v1", "tok", "m", 5, post=always_429, sleep=waits.append).complete("s", "u")
    assert waits == [4.0, 10.0]  # bounded: two waits, then the 429 is reported

    waits.clear()

    def forbidden(*a):
        raise ReportError("endpoint answered HTTP 403")

    with pytest.raises(LlmError, match="403"):
        ChatCompletionsClient("https://x.test/v1", "tok", "m", 5, post=forbidden, sleep=waits.append).complete("s", "u")
    assert waits == []  # other failures are not retried


def test_http_post_sends_a_real_user_agent_not_urllibs(monkeypatch):
    import urllib.request

    from app.report import http_post

    seen = {}

    class R:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"ok": true}'

    def fake_urlopen(req, timeout):
        seen.update({k.lower(): v for k, v in req.header_items()})
        return R()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert http_post("https://x.test/v1", {"Authorization": "Bearer t"}, {"a": 1}, 5) == {"ok": True}
    assert seen["user-agent"].startswith("chest-ai-backend") and seen["authorization"] == "Bearer t"


def test_max_tokens_is_configurable():
    c = build_llm(Settings(llm_url="https://x.test/v1", llm_model="m", llm_token="t", llm_max_tokens=4000))
    assert c.max_tokens == 4000 and Settings().llm_max_tokens == 2500
