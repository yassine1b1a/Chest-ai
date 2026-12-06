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
# Second outside source (2026-12): Lung-PET-CT-Dx DICOM scans (TCIA, CC BY 4.0), tumor-bearing slices only (every slice has a tumor box), so this measures
# sensitivity per slice and nothing about normal slices. Each slice was windowed two ways chosen by us (lung, mediastinal); whole slices, no crop.
# Measured on the provisional pipeline: lung window 45% (adenocarcinoma), 58% (squamous), 92% (large cell); mediastinal window 7%, 9%, 36%.
CT_SECOND_DATASET = "Lung-PET-CT-Dx"
CT_SECOND_DATE = "2026-12"
CT_SECOND_N_SLICES = 598
CT_SECOND_N_PATIENTS = 25
CT_SECOND_SENS_LOW = 0.07            # lowest per-class, per-window share of tumor slices flagged
CT_SECOND_SENS_HIGH = 0.92           # highest (large cell, lung window; only 5 patients)
# CT subtype hint: set from the outside test on the same 25 patients (adenocarcinoma 10, squamous 10, large cell 5): it named adenocarcinoma for 24 of 25 patients,
# macro recall 35.7% vs 33.3% for always guessing adenocarcinoma. In-dataset (Kaggle) macro-F1 from training/dino_subtype.ipynb; None = not measured yet.
CT_SUBTYPE_OUTSIDE_PATIENTS = 25
CT_SUBTYPE_OUTSIDE_ADENO_PATIENTS = 24
CT_SUBTYPE_INDATASET_MACRO_F1: float | None = None

# --- Histology -------------------------------------------------------------------------------------------------------------------
HISTOLOGY_DATASET = "LC25000"
HISTOLOGY_EXTERNAL_VALIDATED = False


def _p(x: float) -> str:
    return f"{x * 100:.0f}%"


def _second_range() -> str:
    return f"{_p(CT_SECOND_SENS_LOW)} to {_p(CT_SECOND_SENS_HIGH)}"


def ct_external_short() -> str:
    return (f"Outside tests: on {CT_EXTERNAL_DATASET} ({CT_EXTERNAL_N_SLICES} slices, {EVIDENCE_DATE}) the CT detector flagged {_p(CT_EXTERNAL_SENSITIVITY)} of malignant "
            f"slices and cleared {_p(CT_EXTERNAL_SPECIFICITY)} of normal ones (AUC {CT_EXTERNAL_AUC:.2f}); on {CT_SECOND_N_SLICES} tumor slices from {CT_SECOND_N_PATIENTS} "
            f"{CT_SECOND_DATASET} patients ({CT_SECOND_DATE}) it flagged only {_second_range()}, by tumor type and image window.")


def ct_external_detail() -> str:
    return (f"CT detector: {_p(CT_EXTERNAL_SENSITIVITY)} sensitivity, {_p(CT_EXTERNAL_SPECIFICITY)} specificity, AUC {CT_EXTERNAL_AUC:.2f} on {CT_EXTERNAL_N_SLICES} "
            f"{CT_EXTERNAL_DATASET} slices ({EVIDENCE_DATE}), trained on Kaggle only. On {CT_SECOND_N_SLICES} tumor slices from {CT_SECOND_N_PATIENTS} {CT_SECOND_DATASET} "
            f"patients ({CT_SECOND_DATE}) it flagged {_second_range()}, by tumor type and image window. Two outside sources, small samples. Research use only.")


def ct_subtype_short() -> str:
    return (f"CT subtype hint (adenocarcinoma / large cell / squamous): in an outside test on {CT_SUBTYPE_OUTSIDE_PATIENTS} patients it named adenocarcinoma for "
            f"{CT_SUBTYPE_OUTSIDE_ADENO_PATIENTS} and did no better than always guessing it. Not validated; a hint, never a diagnosis; histology gives the type.")


def ct_subtype_detail() -> str:
    # Outside test (see the constants above): macro recall 35.7% vs 33.3% for always guessing adenocarcinoma.
    measured = "" if CT_SUBTYPE_INDATASET_MACRO_F1 is None else f" (macro-F1 {CT_SUBTYPE_INDATASET_MACRO_F1:.2f}, optimistic)"
    return (f"CT subtype hint, checked inside the Kaggle dataset{measured}. On {CT_SUBTYPE_OUTSIDE_PATIENTS} patients from another hospital it said adenocarcinoma "
            f"for {CT_SUBTYPE_OUTSIDE_ADENO_PATIENTS} and scored 36% macro recall, near the 33% of always guessing it. Not validated; histology gives the type.")


def histology_detail() -> str:
    return (f"Histology model: no outside validation. It was tested only on {HISTOLOGY_DATASET}, a dataset known to be easy and heavily augmented, "
            "so its accuracy on other slides is unknown.")


def ct_normal_caution() -> str:
    return (f"No malignancy flagged is not reassurance: the detector missed {_p(1 - CT_EXTERNAL_SENSITIVITY)} of malignant slices at one outside hospital "
            f"and up to {_p(1 - CT_SECOND_SENS_LOW)} of tumor slices on another source, depending on image window.")


def external_validation_detail(modality: str) -> str:
    """Detail for the quality agent's per-modality 'external validation' check (always 5..300 chars)."""
    text = ct_external_detail() if modality == "ct" else histology_detail()
    return text if len(text) <= 300 else text[:299] + "…"


def limitation_lines(modality: str) -> list[str]:
    if modality == "ct":
        return [ct_external_short(), ct_normal_caution()]
    return [histology_detail()]
