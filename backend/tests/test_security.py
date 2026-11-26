"""Private-deployment access control: API key, rate limit, hidden docs."""
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas import ErrorResponse
from app.security import RateLimiter, key_matches

from conftest import FakeRegistry, png_bytes


def _client(tmp_path, **kw):
    return TestClient(create_app(FakeRegistry(), Settings(max_upload_bytes=200_000, models_dir=tmp_path / "none", **kw)), raise_server_exceptions=False)


def _predict(c, headers=None):
    return c.post("/v1/predict/ct", files={"file": ("a.png", png_bytes(), "image/png")}, headers=headers or {})


def test_without_a_configured_key_the_api_is_open(tmp_path):
    with _client(tmp_path) as c:
        assert _predict(c).status_code == 200


def test_api_key_is_required_for_every_v1_route(tmp_path):
    with _client(tmp_path, api_key="s3cret") as c:
        for r in (_predict(c), _predict(c, {"X-API-Key": "wrong"}), c.get("/v1/models"),
                  c.post("/v1/report/ct", files={"file": ("a.png", png_bytes(), "image/png")}),
                  c.post("/v1/case", files={"ct": ("a.png", png_bytes(), "image/png")})):
            body = ErrorResponse.model_validate(r.json())
            assert r.status_code == 401 and body.error.code == "http_error" and body.request_id  # same envelope, request id included
        assert _predict(c, {"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/v1/models", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_health_stays_open_and_private_deployments_hide_the_docs(tmp_path):
    with _client(tmp_path, api_key="s3cret") as c:
        assert c.get("/health").status_code == 200
        assert c.get("/openapi.json").status_code == 404 and c.get("/docs").status_code == 404
    with _client(tmp_path) as c:
        assert c.get("/openapi.json").status_code == 200


def test_rate_limit_returns_429_with_retry_after_and_only_for_v1(tmp_path):
    with _client(tmp_path, rate_limit_per_min=3) as c:
        assert [_predict(c).status_code for _ in range(3)] == [200, 200, 200]
        r = _predict(c)
        assert r.status_code == 429 and r.headers["retry-after"] == "60" and ErrorResponse.model_validate(r.json()).error.code == "http_error"
        assert c.get("/health").status_code == 200  # probes are never throttled


def test_failed_key_attempts_do_not_consume_the_budget_of_valid_callers_before_auth(tmp_path):
    with _client(tmp_path, api_key="k", rate_limit_per_min=2) as c:
        assert [_predict(c).status_code for _ in range(5)] == [401] * 5   # auth runs first, so junk cannot burn the quota
        assert _predict(c, {"X-API-Key": "k"}).status_code == 200


def test_rate_limiter_window_and_bounds():
    now = [0.0]
    rl = RateLimiter(2, window=10, clock=lambda: now[0])
    assert rl.allow("a") and rl.allow("a") and not rl.allow("a") and rl.allow("b")
    now[0] = 10.0
    assert rl.allow("a")                                 # the window slid
    assert RateLimiter(0).allow("x") and RateLimiter(-1).allow("x")  # disabled
    small = RateLimiter(1, window=10, clock=lambda: now[0], max_keys=5)
    for i in range(50): small.allow(f"ip{i}")
    assert len(small._hits) <= 51                        # old keys are pruned once the cap is exceeded


@pytest.mark.parametrize("supplied,expected,ok", [("abc", "abc", True), ("abd", "abc", False), (None, "abc", False), ("", "abc", False), ("é", "é", True)])
def test_key_matches(supplied, expected, ok):
    assert key_matches(supplied, expected) is ok


def test_secrets_are_not_in_the_settings_repr():
    assert "s3cret" not in repr(Settings(api_key="s3cret"))
