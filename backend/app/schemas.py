"""The JSON contract (single source of truth). Every response is validated against these models.

Bump SCHEMA_VERSION on any breaking change; the frontend should check it.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

SCHEMA_VERSION = "1.8"  # 1.8: CT `input_check.window` (lung-window probe) + error/review code `unsuitable_window`; 1.7: optional text-only LLM `review` of a tumor-board case (auditor / skeptic / chair); 1.6: optional CT `subtype` hint (3 cancer types, not validated outside its dataset); 1.1: input_check (OOD guard); 1.2: no_image_detail; 1.3: /v1/report + Report; 1.4: /v1/case (tumor board) + no_usable_input; 1.5: CT = malignant-vs-normal detector (label "malignant", `detector` block)

Modality = Literal["ct", "histology"]
CanonicalLabel = Literal["adenocarcinoma", "large_cell_carcinoma", "malignant", "normal", "squamous_cell_carcinoma"]  # "malignant" = the CT detector's positive class
ErrorCode = Literal[
    "invalid_request", "empty_file", "file_too_large", "unsupported_media_type", "invalid_image",
    "image_too_small", "image_too_large", "no_image_detail", "no_usable_input", "out_of_distribution", "unsuitable_window", "model_unavailable", "http_error", "internal_error",
]
ReviewReason = Literal["low_confidence", "ambiguous_top_two", "out_of_distribution", "unsuitable_window"]
WarningCode = Literal["uncalibrated_model", "ood_guard_unavailable"]

DISCLAIMER = (
    "Research prototype for decision support only. Not a medical device and not a diagnosis. "
    "Results must be reviewed by a qualified clinician."
)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClassProbability(Strict):
    label: CanonicalLabel
    display_name: str
    probability: float = Field(ge=0.0, le=1.0)


class ModelInfo(Strict):
    modality: Modality
    name: str
    architecture: str
    version: str = Field(description="first 12 hex chars of the weight file's sha256")
    classes: list[CanonicalLabel] = Field(min_length=2)
    calibrated: bool
    temperature: float = Field(gt=0.0)


class ImageInfo(Strict):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Prediction(Strict):
    label: CanonicalLabel
    display_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    margin: float = Field(ge=0.0, le=1.0, description="top-1 minus top-2 probability")
    probabilities: list[ClassProbability] = Field(min_length=2)

    @model_validator(mode="after")
    def _consistent(self) -> "Prediction":
        ps = [p.probability for p in self.probabilities]
        if abs(sum(ps) - 1.0) > 1e-3:
            raise ValueError(f"probabilities must sum to 1 (got {sum(ps):.6f})")
        if ps != sorted(ps, reverse=True):
            raise ValueError("probabilities must be sorted in descending order")
        if len({p.label for p in self.probabilities}) != len(ps):
            raise ValueError("duplicate labels in probabilities")
        top = self.probabilities[0]
        if top.label != self.label or abs(top.probability - self.confidence) > 1e-6:
            raise ValueError("label/confidence must match the top probability")
        if abs((ps[0] - ps[1]) - self.margin) > 1e-6:
            raise ValueError("margin must equal top-1 minus top-2")
        return self


class InputCheck(Strict):
    """Result of the out-of-distribution guard: does the image look like the images the model was trained on?"""
    status: Literal["in_distribution", "out_of_distribution", "unchecked"]
    score: float | None = Field(default=None, ge=0.0)
    threshold: float | None = Field(default=None, gt=0.0)
    # CT only: does the slice look like a LUNG-window rendering? The detector's output depends on the CT window (2026-12), so a mediastinal or wide-window slice
    # is not answered. "unchecked" for histology and when the probe file is absent. A screen trained on one source, not a measurement.
    window: Literal["lung", "not_lung", "unchecked"] = "unchecked"
    window_probability: float | None = Field(default=None, ge=0.0, le=1.0, description="probability that the slice is a lung-window rendering")
    window_threshold: float | None = Field(default=None, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _consistent(self) -> "InputCheck":
        if self.status == "unchecked":
            if self.score is not None or self.threshold is not None:
                raise ValueError("unchecked inputs must not carry a score or threshold")
        else:
            if self.score is None or self.threshold is None:
                raise ValueError("score and threshold are required when the guard ran")
            if (self.score <= self.threshold) != (self.status == "in_distribution"):
                raise ValueError("status must agree with score <= threshold")
        if self.window == "unchecked":
            if self.window_probability is not None or self.window_threshold is not None:
                raise ValueError("an unchecked window must not carry a probability or threshold")
        else:
            if self.window_probability is None or self.window_threshold is None:
                raise ValueError("window_probability and window_threshold are required when the window was checked")
            if (self.window_probability >= self.window_threshold) != (self.window == "lung"):
                raise ValueError("window must agree with window_probability >= window_threshold")
        return self


class DetectorInfo(Strict):
    """Raw output of a linear-score detector (the CT model). `score` is a logit-like value, NOT a calibrated probability: the
    probabilities in `prediction` are sigmoid(score - threshold) and the model is flagged `calibrated: false`."""
    kind: Literal["linear_score"] = "linear_score"
    score: float
    threshold: float


CancerType = Literal["adenocarcinoma", "large_cell_carcinoma", "squamous_cell_carcinoma"]


class SubtypeInfo(Strict):
    """Which of the three cancer types of the Kaggle CT dataset the slice resembles. Only given when the detector flags malignancy.
    NOT validated outside that dataset (no outside-hospital data with subtype labels exists in this project): a hint, never a diagnosis.
    The probabilities are temperature-scaled on in-dataset out-of-fold predictions only, so they are optimistic for any other source."""
    label: CancerType
    display_name: str
    probabilities: list[ClassProbability] = Field(min_length=3, max_length=3)
    validation: Literal["in_dataset_only"] = "in_dataset_only"
    provisional: bool = Field(description="true when the head was trained on a small local sample instead of the full dataset export")
    temperature: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _consistent(self) -> "SubtypeInfo":
        ps = [p.probability for p in self.probabilities]
        if abs(sum(ps) - 1.0) > 1e-3 or ps != sorted(ps, reverse=True):
            raise ValueError("subtype probabilities must sum to 1 and be sorted in descending order")
        if {p.label for p in self.probabilities} != {"adenocarcinoma", "large_cell_carcinoma", "squamous_cell_carcinoma"}:
            raise ValueError("subtype probabilities must cover exactly the three cancer types")
        if self.probabilities[0].label != self.label:
            raise ValueError("label must be the top subtype probability")
        return self


class PredictionResponse(Strict):
    schema_version: Literal["1.8"] = "1.8"
    request_id: str
    modality: Modality
    model: ModelInfo
    image: ImageInfo
    input_check: InputCheck
    prediction: Prediction
    detector: DetectorInfo | None = None
    subtype: SubtypeInfo | None = None   # CT only, and only when the detector flagged malignancy
    review_recommended: bool
    review_reasons: list[ReviewReason]
    warnings: list[WarningCode]
    latency_ms: float = Field(ge=0.0)
    disclaimer: str = DISCLAIMER

    @model_validator(mode="after")
    def _subtype_only_when_malignant(self) -> "PredictionResponse":
        if self.subtype is not None and not (self.detector is not None and self.prediction.label == "malignant"):
            raise ValueError("a subtype hint exists only for a CT result that the detector flagged as malignant")
        return self


class ErrorDetail(Strict):
    code: ErrorCode
    message: str


class ErrorResponse(Strict):
    schema_version: Literal["1.8"] = "1.8"
    request_id: str | None = None
    error: ErrorDetail


class HealthResponse(Strict):
    schema_version: Literal["1.8"] = "1.8"
    status: Literal["ok", "degraded"]
    models_loaded: list[Modality]


class ModelsResponse(Strict):
    schema_version: Literal["1.8"] = "1.8"
    models: list[ModelInfo]

# ---- report (schema 1.3)
ReportSource = Literal["medgemma", "template"]
ReportWarning = Literal["report_fallback"]
Line = Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=300)]


class Report(Strict):
    """Written for a clinician. Facts (class, probabilities, review flags) always come from the classifier, never from the language model;
    the model only drafts `summary`, `observations` and `limitations`. `next_steps` is always deterministic."""
    source: ReportSource
    generator: str = Field(min_length=1, max_length=80, description="e.g. 'google/medgemma-4b-it' or 'template-v1'")
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=20, max_length=500)]
    observations: list[Line] = Field(min_length=1, max_length=5)
    limitations: list[Line] = Field(min_length=1, max_length=4)
    next_steps: list[Line] = Field(min_length=1, max_length=4)


class ReportResponse(Strict):
    schema_version: Literal["1.8"] = "1.8"
    request_id: str
    analysis: PredictionResponse
    report: Report
    report_warnings: list[ReportWarning]
    report_latency_ms: float = Field(ge=0.0)

# ---- tumor board (schema 1.4)
AgentName = Literal["radiology", "pathology"]
ConsensusLabel = Literal["adenocarcinoma", "large_cell_carcinoma", "malignant", "normal", "squamous_cell_carcinoma", "indeterminate"]
Agreement = Literal["single_source", "concordant", "discordant"]
BoardReason = Literal["discordant_modalities", "low_confidence", "ambiguous_top_two", "input_check_failed"]


class AgentOpinion(Strict):
    """One specialist agent: runs its modality's classifier behind the same guards as /predict, or says why it could not."""
    agent: AgentName
    modality: Modality
    status: Literal["ok", "rejected"]
    analysis: PredictionResponse | None = None
    rejection: ErrorDetail | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "AgentOpinion":
        if (self.status == "ok") != (self.analysis is not None) or (self.status == "rejected") != (self.rejection is not None):
            raise ValueError("ok opinions carry an analysis, rejected opinions carry a rejection (and never both)")
        if self.analysis is not None and self.analysis.modality != self.modality:
            raise ValueError("analysis modality mismatch")
        return self


class QualityCheck(Strict):
    name: str = Field(min_length=1, max_length=60)
    status: Literal["pass", "warn", "fail"]
    detail: Annotated[str, StringConstraints(min_length=5, max_length=300)]


class QualityReview(Strict):
    checks: list[QualityCheck] = Field(min_length=1, max_length=20)
    evidence_level: Literal["internal_only"] = "internal_only"  # validated on one public dataset only; no external validation yet


class Consensus(Strict):
    label: ConsensusLabel
    display_name: str
    agreement: Agreement
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, description="the LOWEST confidence among agreeing agents; null when indeterminate")
    review_required: bool
    review_reasons: list[BoardReason]
    rationale: list[Annotated[str, StringConstraints(min_length=5, max_length=300)]] = Field(min_length=1, max_length=6)

    @model_validator(mode="after")
    def _consistent(self) -> "Consensus":
        if (self.label == "indeterminate") != (self.confidence is None):
            raise ValueError("confidence is null exactly when the label is indeterminate")
        if self.label == "indeterminate" and not (self.review_required and self.agreement == "discordant"):
            raise ValueError("an indeterminate consensus is discordant and requires review")
        if self.review_required != bool(self.review_reasons):
            raise ValueError("review_required must match review_reasons")
        return self


ReviewAgentName = Literal["auditor", "skeptic", "chair"]
ReviewSeverity = Literal["info", "warn", "critical"]
ReviewStatus = Literal["ok", "partial", "unavailable", "not_configured"]
Cite = Annotated[str, StringConstraints(min_length=3, max_length=80)]


class ReviewItem(Strict):
    """One point from a language-model reviewer. It must cite the evidence-packet fields it is based on (each path is checked to exist)."""
    severity: ReviewSeverity
    text: Line
    cites: list[Cite] = Field(min_length=1, max_length=4)


class AgentReview(Strict):
    agent: ReviewAgentName
    status: Literal["ok", "failed"]
    items: list[ReviewItem] = Field(max_length=6)
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=20, max_length=500)] | None = None   # chair only
    note: Annotated[str, StringConstraints(max_length=200)] | None = None                                              # why it failed

    @model_validator(mode="after")
    def _consistent(self) -> "AgentReview":
        if self.status == "failed" and (self.items or self.summary is not None or not self.note):
            raise ValueError("a failed reviewer has no items or summary and says why")
        if self.status == "ok" and self.note is not None:
            raise ValueError("an ok reviewer has no failure note")
        if self.summary is not None and self.agent != "chair":
            raise ValueError("only the chair writes a summary")
        if self.agent == "chair" and self.status == "ok" and self.summary is None:
            raise ValueError("the chair's review needs a summary")
        return self


class BoardReview(Strict):
    """Optional review of a tumor-board case by language-model agents. TEXT ONLY: they receive `sent_to_model` (scores, labels, flags, validation text), never an
    image, filename or patient data. They run AFTER the deterministic board and cannot change its opinions, quality checks, consensus or report."""
    status: ReviewStatus
    model: str = Field(max_length=80)
    text_only: Literal[True] = True
    cannot_change_result: Literal[True] = True
    sent_to_model: dict[str, Any]
    agents: list[AgentReview] = Field(max_length=3)

    @model_validator(mode="after")
    def _consistent(self) -> "BoardReview":
        oks = [a.status == "ok" for a in self.agents]
        if len({a.agent for a in self.agents}) != len(self.agents):
            raise ValueError("duplicate reviewer")
        if self.status == "not_configured" and (self.agents or self.sent_to_model):
            raise ValueError("not_configured means nothing was sent and nobody reviewed")
        if self.status == "ok" and not (len(oks) == 3 and all(oks)):
            raise ValueError("status ok needs all three reviewers ok")
        if self.status == "partial" and not (any(oks) and not all(oks)):
            raise ValueError("status partial needs some, but not all, reviewers ok")
        if self.status == "unavailable" and any(oks):
            raise ValueError("status unavailable means no reviewer succeeded")
        return self


class CaseResponse(Strict):
    schema_version: Literal["1.8"] = "1.8"
    request_id: str
    opinions: list[AgentOpinion] = Field(min_length=1, max_length=2)
    quality: QualityReview
    consensus: Consensus
    report: Report
    report_warnings: list[ReportWarning]
    review: BoardReview | None = None     # only when requested (?review=true)
    latency_ms: float = Field(ge=0.0)
    disclaimer: str = DISCLAIMER

    @model_validator(mode="after")
    def _consistent(self) -> "CaseResponse":
        if len({o.agent for o in self.opinions}) != len(self.opinions):
            raise ValueError("duplicate agent")
        if not any(o.status == "ok" for o in self.opinions):
            raise ValueError("a case needs at least one usable opinion")
        return self
