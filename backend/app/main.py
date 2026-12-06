"""FastAPI app. Run:  uvicorn app.main:app --host 0.0.0.0 --port 8000   (from the backend/ folder)."""
from __future__ import annotations

import hashlib
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import Settings, load_settings
from .errors import ApiError
from .inference import ModelRegistry, Registry, make_prediction
from .preprocess import decode_image, load_texture_limits, texture_score
from .agents import AGENT_FOR, CaseContext, build_consensus, quality_review
from .board_review import not_configured_review, run_review
from .llm import LlmClient, build_llm
from .report import ReportError, Reporter, TemplateReporter, build_reporter
from .security import RateLimiter, key_matches
from .schemas import (AgentOpinion, CaseResponse, DISCLAIMER, ErrorDetail, ErrorResponse, HealthResponse, ImageInfo, Modality, ModelsResponse,
                      PredictionResponse, ReportResponse)

log = logging.getLogger("chest_ai")
MODALITY_LABELS = {"ct": "chest CT slice", "histology": "lung tissue (H&E) patch"}


def _error(request: Request, code: str, message: str, status: int) -> JSONResponse:
    body = ErrorResponse(request_id=getattr(request.state, "request_id", None), error=ErrorDetail(code=code, message=message))
    return JSONResponse(status_code=status, content=body.model_dump())


def create_app(registry: Registry | None = None, settings: Settings | None = None, reporter: Reporter | None = None, llm: LlmClient | None = None) -> FastAPI:
    """Pass a `registry` to skip loading real weights, a `reporter` to replace the configured report generator, and an `llm` to replace the configured
    text-only reviewer model (used by tests)."""
    settings = settings or load_settings()
    reporter = reporter or build_reporter(settings)  # fails fast on a bad CHEST_REPORT_BACKEND / MedGemma configuration
    llm = llm or build_llm(settings)                 # None unless CHEST_LLM_URL is set; fails fast on a bad configuration
    fallback_reporter = TemplateReporter()
    texture_limits = load_texture_limits(settings.models_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.registry = registry if registry is not None else ModelRegistry.load(settings)
        log.info("models loaded: %s", app.state.registry.modalities())
        yield

    private = bool(settings.api_key)  # a private deployment exposes no interactive docs / schema either
    app = FastAPI(title="Chest AI inference API", version="1.0.0", lifespan=lifespan,
                  docs_url=None if private else "/docs", redoc_url=None if private else "/redoc", openapi_url=None if private else "/openapi.json")
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST"], allow_headers=["*"],
                       expose_headers=["X-Request-ID"])

    limiter = RateLimiter(settings.rate_limit_per_min)

    @app.middleware("http")
    async def access_mw(request: Request, call_next):
        if request.url.path.startswith("/v1/") and request.method != "OPTIONS":
            if settings.api_key and not key_matches(request.headers.get("x-api-key"), settings.api_key):
                return _error(request, "http_error", "Missing or invalid API key.", 401)
            if not limiter.allow(request.client.host if request.client else "unknown"):
                resp = _error(request, "http_error", "Too many requests. Slow down and retry in a minute.", 429)
                resp.headers["Retry-After"] = "60"
                return resp
        return await call_next(request)

    @app.middleware("http")
    async def request_id_mw(request: Request, call_next):
        supplied = request.headers.get("x-request-id", "")
        request.state.request_id = supplied if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", supplied) else uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    # ---- every failure uses the same envelope
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        return _error(request, exc.code, exc.message, exc.status)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []))
        return _error(request, "invalid_request", f"Invalid request ({where}): {first.get('msg', 'validation error')}", 422)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        return _error(request, "http_error", str(exc.detail), exc.status_code)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        log.exception("unhandled error (request %s)", getattr(request.state, "request_id", "?"))
        return _error(request, "internal_error", "Internal server error.", 500)

    # ---- routes
    @app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        loaded = list(request.app.state.registry.modalities())
        return HealthResponse(status="ok" if loaded else "degraded", models_loaded=loaded)

    @app.get("/v1/models", response_model=ModelsResponse)
    def models(request: Request):
        reg = request.app.state.registry
        return ModelsResponse(models=[reg.info(m) for m in reg.modalities()])

    def analyse(modality: str, request: Request, file: UploadFile, allow_ood: bool, check_length: bool = True):
        """Shared by /v1/predict and /v1/report: upload checks, texture check, classifier, distance guard -> (response, image)."""
        t0 = time.perf_counter()
        reg: Registry = request.app.state.registry
        if modality not in reg.modalities():
            raise ApiError("model_unavailable", f"No model loaded for modality '{modality}'.", 503)
        declared = request.headers.get("content-length")
        if check_length and declared and declared.isdigit() and int(declared) > settings.max_upload_bytes + 64 * 1024:
            raise ApiError("file_too_large", f"Upload exceeds {settings.max_upload_bytes // (1024 * 1024)} MB.", 413)
        data = file.file.read(settings.max_upload_bytes + 1)
        if not data:
            raise ApiError("empty_file", "The uploaded file is empty.", 400)
        if len(data) > settings.max_upload_bytes:
            raise ApiError("file_too_large", f"Upload exceeds {settings.max_upload_bytes // (1024 * 1024)} MB.", 413)

        image = decode_image(data, settings)
        limit = texture_limits.get(modality)  # blank / smooth images look "typical" to the distance guard, so check detail first
        if limit is not None and (tex := texture_score(image)) < limit:
            log.info("rejected featureless %s image (texture %.3f < %.3f) req=%s", modality, tex, limit, request.state.request_id)
            raise ApiError("no_image_detail", f"The image has almost no detail (blank or smoothly shaded), so it cannot be a {MODALITY_LABELS[modality]}. "
                                              "No prediction was made.", 422)
        info = reg.info(modality)
        inf = reg.infer(modality, image)
        if inf.input_check.status == "out_of_distribution" and not allow_ood:
            log.info("rejected out-of-distribution %s image (score %.1f > %.1f) req=%s", modality,
                     inf.input_check.score, inf.input_check.threshold, request.state.request_id)
            raise ApiError("out_of_distribution",
                           f"This image does not look like a {MODALITY_LABELS[modality]} the model was trained on, so no prediction was made.", 422)
        if inf.input_check.window == "not_lung" and not allow_ood:
            log.info("rejected %s image: not a lung-window rendering (p=%.3f < %.3f) req=%s", modality, inf.input_check.window_probability,
                     inf.input_check.window_threshold, request.state.request_id)
            raise ApiError("unsuitable_window",
                           "This slice does not look like a lung-window CT rendering (it may use a mediastinal or wide window). The detector's answer depends on the "
                           "CT window, so it cannot be trusted here and no prediction was made. Export the slice with a lung window (about level -600, width 1500) and try again.", 422)
        prediction, reasons = make_prediction(info, inf.logits, settings)
        warnings: list[str] = []
        if not info.calibrated:
            warnings.append("uncalibrated_model")
        if inf.input_check.status == "unchecked":
            warnings.append("ood_guard_unavailable")
        if inf.input_check.status == "out_of_distribution":  # only reachable with allow_ood=true
            reasons.append("out_of_distribution")
        if inf.input_check.window == "not_lung":              # only reachable with allow_ood=true
            reasons.append("unsuitable_window")
        resp = PredictionResponse(
            request_id=request.state.request_id, modality=modality, model=info,
            image=ImageInfo(width=image.width, height=image.height, sha256=hashlib.sha256(data).hexdigest()),
            input_check=inf.input_check, prediction=prediction, detector=inf.detector, subtype=inf.subtype, review_recommended=bool(reasons), review_reasons=reasons,
            warnings=warnings,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2), disclaimer=DISCLAIMER,
        )
        log.info("predict %s -> %s (%.3f) %sms req=%s", modality, prediction.label, prediction.confidence, resp.latency_ms, resp.request_id)
        return resp, image

    @app.post("/v1/predict/{modality}", response_model=PredictionResponse)
    def predict(modality: Modality, request: Request, file: UploadFile = File(...), allow_ood: bool = False):
        return analyse(modality, request, file, allow_ood)[0]

    @app.post("/v1/report/{modality}", response_model=ReportResponse)
    def report(modality: Modality, request: Request, file: UploadFile = File(...), allow_ood: bool = False):
        """Same upload + guards as /predict, then a written report. Never fails because the language model did: it falls back to the template."""
        resp, image = analyse(modality, request, file, allow_ood)
        t0 = time.perf_counter()
        warnings: list[str] = []
        try:
            rep = reporter.generate(resp, image)
        except ReportError as e:
            log.warning("report generator %s failed (%s); using template req=%s", reporter.name, e, request.state.request_id)
            rep, warnings = fallback_reporter.generate(resp, image), ["report_fallback"]
        return ReportResponse(request_id=request.state.request_id, analysis=resp, report=rep, report_warnings=warnings,
                              report_latency_ms=round((time.perf_counter() - t0) * 1000, 2))

    @app.post("/v1/case", response_model=CaseResponse)
    def case(request: Request, ct: UploadFile | None = File(None), histology: UploadFile | None = File(None), allow_ood: bool = False, review: bool = False):
        """Tumor board: a CT image, a histology image, or both. Each specialist agent runs its classifier behind the usual guards (a rejected
        image only silences that agent); the chair builds a consensus with fixed rules; the reporter writes the case report.
        `review=true` adds TEXT-ONLY language-model reviewers (auditor, skeptic, chair) that see the evidence packet, never an image, and cannot change the result."""
        t0 = time.perf_counter()
        uploads = {m: f for m, f in (("ct", ct), ("histology", histology)) if f is not None and f.filename != ""}
        if not uploads:
            raise ApiError("invalid_request", "Send at least one image: field `ct` and/or `histology`.", 422)
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > len(uploads) * settings.max_upload_bytes + 128 * 1024:
            raise ApiError("file_too_large", f"Each upload must be at most {settings.max_upload_bytes // (1024 * 1024)} MB.", 413)
        opinions: list[AgentOpinion] = []
        images = {}
        for modality, f in uploads.items():
            agent = AGENT_FOR[modality]
            try:
                resp, image = analyse(modality, request, f, allow_ood, check_length=False)
                opinions.append(AgentOpinion(agent=agent, modality=modality, status="ok", analysis=resp))
                images[modality] = image
            except ApiError as e:
                log.info("agent %s rejected its input: %s req=%s", agent, e.code, request.state.request_id)
                opinions.append(AgentOpinion(agent=agent, modality=modality, status="rejected", rejection=ErrorDetail(code=e.code, message=e.message)))
        if not images:
            raise ApiError("no_usable_input", "No image could be analysed. " + " ".join(f"{AGENT_FOR[o.modality]}: {o.rejection.message}" for o in opinions), 422)
        ctx = CaseContext(opinions, quality_review(opinions), build_consensus(opinions), images)
        warnings: list[str] = []
        try:
            rep = reporter.generate_case(ctx)
        except ReportError as e:
            log.warning("report generator %s failed on a case (%s); using template req=%s", reporter.name, e, request.state.request_id)
            rep, warnings = fallback_reporter.generate_case(ctx), ["report_fallback"]
        board_review = None
        if review:   # opt-in: the caller decides to spend the calls and to send the (text-only) packet to the configured provider
            board_review = run_review(ctx, llm) if llm is not None else not_configured_review()
        return CaseResponse(request_id=request.state.request_id, opinions=opinions, quality=ctx.quality, consensus=ctx.consensus, report=rep,
                            report_warnings=warnings, review=board_review, latency_ms=round((time.perf_counter() - t0) * 1000, 2))

    return app


# Cheap to build: weights are only loaded when the server starts (lifespan), not at import.
app = create_app()
