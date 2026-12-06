"""Single source of truth for the validation facts shown to users (quality agent, reports). Update ONLY here after a new experiment,
and mirror the numbers in frontend/src/lib/evidence.ts. All helper strings stay within the 5..300 char schema line limits.
"""
from __future__ import annotations

# --- CT: malignancy detector (frozen DINOv2 + linear head), trained on Kaggle only, tested on another hospital ------------------
CT_TRAIN_DATASET = "Kaggle chest CT cancer dataset"
CT_EXTERNAL_DATASET = "IQ-OTH/NCCD"  # different hospital and scanner
CT_EXTERNAL_N_SLICES = 300           # normal vs malignant slices (150 each); benign excluded
CT_EXTERNAL_N_CASES = 110            # independent cases behind those slices (approximate: slices of one case are near-copies)
CT_EXTERNAL_SENSITIVITY = 0.91       # share of malignant slices flagged (measured 0.907 at the default threshold)
CT_EXTERNAL_SPECIFICITY = 0.76       # share of normal slices cleared (measured 0.760)
CT_EXTERNAL_AUC = 0.93               # measured 0.929; optimistic 95% CI 0.90-0.96; 0.50 = chance
EVIDENCE_DATE = "2026-11"
# CT subtype hint: only checked INSIDE the Kaggle dataset. Set from training/dino_subtype.ipynb (group-aware cross-validation); None = not measured yet.
CT_SUBTYPE_INDATASET_MACRO_F1: float | None = None

# --- Histology -------------------------------------------------------------------------------------------------------------------
HISTOLOGY_DATASET = "LC25000"
HISTOLOGY_EXTERNAL_VALIDATED = False


def _p(x: float) -> str:
    return f"{x * 100:.0f}%"


def ct_external_short() -> str:
    return (f"Outside-hospital test ({CT_EXTERNAL_DATASET}, {CT_EXTERNAL_N_SLICES} slices, {EVIDENCE_DATE}): the CT detector flagged "
            f"{_p(CT_EXTERNAL_SENSITIVITY)} of malignant slices and cleared {_p(CT_EXTERNAL_SPECIFICITY)} of normal ones (AUC {CT_EXTERNAL_AUC:.2f}); one hospital only.")


def ct_external_detail() -> str:
    return (f"CT detector: {_p(CT_EXTERNAL_SENSITIVITY)} sensitivity, {_p(CT_EXTERNAL_SPECIFICITY)} specificity, AUC {CT_EXTERNAL_AUC:.2f} on {CT_EXTERNAL_N_SLICES} "
            f"{CT_EXTERNAL_DATASET} slices from another hospital ({EVIDENCE_DATE}), trained on Kaggle only. One outside source (about {CT_EXTERNAL_N_CASES} cases): "
            f"roughly 1 in 4 normal slices is flagged. Research use only.")


def ct_subtype_short() -> str:
    return ("CT subtype hint (adenocarcinoma / large cell / squamous): checked only inside the Kaggle dataset, never on another hospital. "
            "In a small local test it mostly guessed adenocarcinoma on slices unlike its training data. A hint, not a diagnosis; histology gives the type.")


def ct_subtype_detail() -> str:
    # Measured on the provisional head (261 local slices, near-copies grouped by embedding similarity): large cell recall ~78% when held-out slices had
    # close look-alikes in training (similarity >= 0.95) but ~6% when they did not (>= 0.90 grouping): it defaulted to the biggest class, adenocarcinoma.
    measured = "" if CT_SUBTYPE_INDATASET_MACRO_F1 is None else f" (macro-F1 {CT_SUBTYPE_INDATASET_MACRO_F1:.2f}, optimistic)"
    return (f"CT subtype hint, checked only inside the Kaggle dataset{measured}. In a small local test it caught large cell slices ~80% of the time with "
            "look-alikes in training but under 10% without (it defaulted to adenocarcinoma). Accuracy elsewhere unknown; histology gives the type.")


def histology_detail() -> str:
    return (f"Histology model: no outside validation. It was tested only on {HISTOLOGY_DATASET}, a dataset known to be easy and heavily augmented, "
            "so its accuracy on other slides is unknown.")


def ct_normal_caution() -> str:
    return (f"No malignancy flagged is not reassurance: on the outside-hospital test the detector missed {_p(1 - CT_EXTERNAL_SENSITIVITY)} of malignant slices, "
            "and that was one hospital only.")


def external_validation_detail(modality: str) -> str:
    """Detail for the quality agent's per-modality 'external validation' check (always 5..300 chars)."""
    text = ct_external_detail() if modality == "ct" else histology_detail()
    return text if len(text) <= 300 else text[:299] + "…"


def limitation_lines(modality: str) -> list[str]:
    if modality == "ct":
        return [ct_external_short(), ct_normal_caution()]
    return [histology_detail()]
