"""Tumor board: specialist agents + a chair that builds the consensus. Pure, deterministic functions (no model calls), so the rules are
testable and auditable.

Division of labour (what each model can legitimately say):
  * Radiology agent = the CT DETECTOR: "suspicious for malignancy" vs "no malignancy flagged". It never names a tumor type.
  * Pathology agent = the histology classifier: adenocarcinoma / squamous cell carcinoma / normal tissue. The tumor TYPE comes only from here.
The chair compares them on the one question both can answer (cancer vs no cancer), takes the LOWEST confidence among agreeing agents, never
invents a combined score, and refuses to pick a label when they disagree.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image

from .config import DISPLAY_NAMES
from .evidence import ct_normal_caution, ct_subtype_detail, external_validation_detail
from .schemas import AgentOpinion, Consensus, QualityCheck, QualityReview

AGENT_FOR = {"ct": "radiology", "histology": "pathology"}
AGENT_TITLE = {"radiology": "Radiology agent (CT)", "pathology": "Pathology agent (histology)"}
INDETERMINATE = "Indeterminate (modalities disagree)"
NO_FLAG = "No malignancy flagged"   # the consensus never says just "Normal": CT cannot rule cancer out


@dataclass
class CaseContext:
    opinions: list[AgentOpinion]
    quality: QualityReview
    consensus: Consensus
    images: dict[str, Image.Image] = field(default_factory=dict)  # modality -> decoded image (only for usable opinions)


def _cut(s: str, n: int = 300) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def _family(label: str) -> str:
    return "normal" if label == "normal" else "cancer"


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
        if o.modality == "ct":
            if ic.window == "lung":
                checks.append(QualityCheck(name=f"{o.agent}: CT window", status="pass", detail="The slice looks like a lung-window rendering, the window the detector is meant for."))
            elif ic.window == "not_lung":
                checks.append(QualityCheck(name=f"{o.agent}: CT window", status="fail", detail="The slice does not look like a lung-window rendering (analysed by explicit override): the detector's answer depends on the CT window, so treat it as unreliable."))
            else:
                checks.append(QualityCheck(name=f"{o.agent}: CT window", status="warn", detail="The CT window was not checked: the detector's answer depends on it and is only meaningful for lung-window renderings."))
        checks.append(QualityCheck(name=f"{o.agent}: calibration", status="pass" if a.model.calibrated else "warn",
                                   detail="Probabilities are temperature-calibrated." if a.model.calibrated
                                   else "The score is not a calibrated probability: treat the percentage as a rough strength of evidence, not a chance of being right."))
        weak = [r for r in a.review_reasons if r in ("low_confidence", "ambiguous_top_two")]
        if weak:
            certainty = "Low confidence or two close classes."
        elif o.modality == "ct":
            certainty = "A strong score does not show the detector is right on another hospital's scans: it was checked on two outside sources only, and caught as few as 7% of tumor slices on one."
        else:
            certainty = "Confidence and class separation are above the review thresholds."
        checks.append(QualityCheck(name=f"{o.agent}: certainty", status="warn" if weak or o.modality == "ct" else "pass", detail=certainty))
    seen: list[str] = []
    for o in opinions:
        if o.status == "ok" and o.modality not in seen:
            seen.append(o.modality)
    for m in seen or ["ct", "histology"]:
        checks.append(QualityCheck(name=f"external validation: {m}", status="warn", detail=external_validation_detail(m)))
    if any(o.status == "ok" and o.analysis.subtype is not None for o in opinions):
        checks.append(QualityCheck(name="external validation: ct subtype", status="warn", detail=ct_subtype_detail()))
    return QualityReview(checks=checks)


def _line(o: AgentOpinion) -> str:
    p, d = o.analysis.prediction, o.analysis.detector
    if d is not None:   # the detector's score is not a probability: never show it as a percentage
        return _cut(f"{AGENT_TITLE[o.agent]}: {p.display_name} (detector score {d.score:+.1f} vs threshold {d.threshold:+.1f}; not a probability).")
    return _cut(f"{AGENT_TITLE[o.agent]}: {p.display_name} at {p.confidence * 100:.0f}% (calibrated).")


def build_consensus(opinions: list[AgentOpinion]) -> Consensus:
    ok = [o for o in opinions if o.status == "ok"]
    if not ok:
        raise ValueError("no usable opinion")
    reasons: list[str] = []
    for o in ok:
        for r in o.analysis.review_reasons:
            mapped = {"low_confidence": "low_confidence", "ambiguous_top_two": "ambiguous_top_two", "out_of_distribution": "input_check_failed", "unsuitable_window": "input_check_failed"}[r]
            if mapped not in reasons:
                reasons.append(mapped)
    rationale = [_line(o) for o in ok]
    for o in opinions:
        if o.status == "rejected":
            rationale.append(_cut(f"{AGENT_TITLE[o.agent]} was excluded: {o.rejection.message}"))

    if any(o.modality == "ct" and o.analysis.prediction.label == "normal" for o in ok):
        rationale.append(ct_normal_caution())

    if len(ok) == 1:
        p = ok[0].analysis.prediction
        rationale.append("Only one modality was usable, so there is no cross-check: treat this as a single opinion.")
        if ok[0].modality == "ct" and p.label == "malignant":
            sub = ok[0].analysis.subtype
            rationale.append(f"CT subtype hint (not validated outside its dataset): {sub.display_name}; only histology gives the type." if sub is not None
                             else "The CT detector does not give a tumor type: only histology can.")
        return Consensus(label=p.label, display_name=p.display_name, agreement="single_source", confidence=p.confidence,
                         review_required=bool(reasons), review_reasons=reasons, rationale=rationale[:6])

    ct = next(o for o in ok if o.modality == "ct").analysis.prediction
    hi = next(o for o in ok if o.modality == "histology").analysis.prediction
    if _family(ct.label) == _family(hi.label):
        conf = round(min(ct.confidence, hi.confidence), 6)
        if hi.label == "normal":
            rationale.append("CT flags nothing and histology shows normal tissue.")
            return Consensus(label="normal", display_name=NO_FLAG, agreement="concordant", confidence=conf, review_required=bool(reasons),
                             review_reasons=reasons, rationale=rationale[:6])
        sub = next(o for o in ok if o.modality == "ct").analysis.subtype
        if sub is not None:
            same = sub.label == hi.label
            rationale.append(f"CT subtype hint ({sub.display_name}) {'matches' if same else 'differs from'} histology ({hi.display_name}); histology decides the type.")
        else:
            rationale.append(f"CT is suspicious and histology indicates {hi.display_name.lower()}: the type comes from histology.")
        return Consensus(label=hi.label, display_name=hi.display_name, agreement="concordant", confidence=conf, review_required=bool(reasons),
                         review_reasons=reasons, rationale=rationale[:6])

    rationale.append("CT is suspicious but histology shows normal tissue." if ct.label == "malignant" else f"CT flags nothing but histology indicates {hi.display_name.lower()}.")
    rationale.append("CT and histology disagree: no consensus label is given.")
    return Consensus(label="indeterminate", display_name=INDETERMINATE, agreement="discordant", confidence=None, review_required=True,
                     review_reasons=["discordant_modalities", *reasons], rationale=rationale[:6])


def label_names(ctx: CaseContext) -> set[str]:
    """Diagnosis names a report may mention: the ones the agents actually produced."""
    names: set[str] = set()
    for o in ctx.opinions:
        if o.analysis:
            names.add(o.analysis.prediction.display_name)
            if o.analysis.subtype is not None:
                names.update(c.display_name for c in o.analysis.subtype.probabilities[:1])   # the hint a report may repeat (the top one)
    if ctx.consensus.label in DISPLAY_NAMES:
        names.add(DISPLAY_NAMES[ctx.consensus.label])
    return names
