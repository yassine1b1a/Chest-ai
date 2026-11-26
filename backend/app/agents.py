"""Tumor board: specialist agents + a chair that builds the consensus. Pure, deterministic functions (no model calls), so the rules are
testable and auditable. Each agent wraps one classifier; the chair never invents confidence: it takes the LOWEST confidence among agreeing
agents and refuses to pick a label when the modalities disagree.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image

from .config import DISPLAY_NAMES
from .schemas import AgentOpinion, Consensus, QualityCheck, QualityReview

AGENT_FOR = {"ct": "radiology", "histology": "pathology"}
AGENT_TITLE = {"radiology": "Radiology agent (CT)", "pathology": "Pathology agent (histology)"}
INDETERMINATE = "Indeterminate (modalities disagree)"


@dataclass
class CaseContext:
    opinions: list[AgentOpinion]
    quality: QualityReview
    consensus: Consensus
    images: dict[str, Image.Image] = field(default_factory=dict)  # modality -> decoded image (only for usable opinions)


def _cut(s: str, n: int = 300) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def quality_review(opinions: list[AgentOpinion]) -> QualityReview:
    checks: list[QualityCheck] = []
    for o in opinions:
        who = AGENT_TITLE[o.agent]
        if o.status == "rejected":
            checks.append(QualityCheck(name=f"{o.agent}: input", status="fail", detail=_cut(f"{who} could not use its image: {o.rejection.message}")))
            continue
        a = o.analysis
        ic = a.input_check
        if ic.status == "in_distribution":
            checks.append(QualityCheck(name=f"{o.agent}: input check", status="pass", detail=f"The image resembles the {o.modality} training data."))
        elif ic.status == "unchecked":
            checks.append(QualityCheck(name=f"{o.agent}: input check", status="warn", detail="The out-of-distribution guard was not available for this model."))
        else:
            checks.append(QualityCheck(name=f"{o.agent}: input check", status="fail", detail="The image does not resemble the training data (analysed by explicit override); treat this opinion as unreliable."))
        checks.append(QualityCheck(name=f"{o.agent}: calibration", status="pass" if a.model.calibrated else "warn",
                                   detail="Probabilities are temperature-calibrated." if a.model.calibrated else "Probabilities are not calibrated."))
        weak = [r for r in a.review_reasons if r in ("low_confidence", "ambiguous_top_two")]
        checks.append(QualityCheck(name=f"{o.agent}: certainty", status="warn" if weak else "pass",
                                   detail="Low confidence or two close classes." if weak else "Confidence and class separation are above the review thresholds."))
    checks.append(QualityCheck(name="external validation", status="warn",
                               detail="Both models were validated on one public dataset each only. Their accuracy on images from other sources is unknown and may be much lower."))
    return QualityReview(checks=checks)


def build_consensus(opinions: list[AgentOpinion]) -> Consensus:
    ok = [o for o in opinions if o.status == "ok"]
    if not ok:
        raise ValueError("no usable opinion")
    reasons: list[str] = []
    for o in ok:
        for r in o.analysis.review_reasons:
            mapped = {"low_confidence": "low_confidence", "ambiguous_top_two": "ambiguous_top_two", "out_of_distribution": "input_check_failed"}[r]
            if mapped not in reasons:
                reasons.append(mapped)
    rationale = [_cut(f"{AGENT_TITLE[o.agent]}: {o.analysis.prediction.display_name} at {o.analysis.prediction.confidence * 100:.0f}% (calibrated).") for o in ok]
    for o in opinions:
        if o.status == "rejected":
            rationale.append(_cut(f"{AGENT_TITLE[o.agent]} was excluded: {o.rejection.message}"))

    if len(ok) == 1:
        p = ok[0].analysis.prediction
        rationale.append("Only one modality was usable, so there is no cross-check: treat this as a single opinion.")
        return Consensus(label=p.label, display_name=p.display_name, agreement="single_source", confidence=p.confidence,
                         review_required=bool(reasons), review_reasons=reasons, rationale=rationale[:6])

    a, b = ok[0].analysis.prediction, ok[1].analysis.prediction
    if a.label == b.label:
        rationale.append("CT and histology agree.")
        return Consensus(label=a.label, display_name=a.display_name, agreement="concordant", confidence=round(min(a.confidence, b.confidence), 6),
                         review_required=bool(reasons), review_reasons=reasons, rationale=rationale[:6])

    if "large_cell_carcinoma" in (a.label, b.label):
        rationale.append("The histology model has no large cell class, so it cannot confirm or exclude that CT result.")
    rationale.append("CT and histology disagree: no consensus label is given.")
    return Consensus(label="indeterminate", display_name=INDETERMINATE, agreement="discordant", confidence=None, review_required=True,
                     review_reasons=["discordant_modalities", *reasons], rationale=rationale[:6])


def label_names(ctx: CaseContext) -> set[str]:
    """Diagnosis names a report may mention: the ones the agents actually produced."""
    names: set[str] = set()
    for o in ctx.opinions:
        if o.analysis:
            names.add(o.analysis.prediction.display_name)
    if ctx.consensus.label in DISPLAY_NAMES:
        names.add(DISPLAY_NAMES[ctx.consensus.label])
    return names
