import type { Modality } from "./contract";

/** Mirrors backend/app/evidence.py (source of truth). Update both together after a new experiment. */
export const EVIDENCE = {
  date: "2026-11",
  ct: {
    trainDataset: "Kaggle chest CT cancer dataset",
    externalDataset: "IQ-OTH/NCCD", // different hospital and scanner
    externalSlices: 300, // normal vs malignant slices (150 each); benign excluded
    externalCases: 110, // approximate: slices of one case are near-copies
    sensitivity: 0.91, // share of malignant slices flagged (measured 0.907)
    specificity: 0.76, // share of normal slices cleared (measured 0.760)
    auc: 0.93, // measured 0.929; optimistic 95% CI 0.90-0.96; 0.50 = chance
    subtypeInDatasetMacroF1: null as number | null, // null = not measured yet: no number appears in the text
    // Second outside source (2026-12): tumor-bearing slices only, windowed two ways chosen by us. Range = per tumor type and window.
    secondDataset: "Lung-PET-CT-Dx",
    secondDate: "2026-12",
    secondSlices: 598,
    secondPatients: 25,
    secondSensLow: 0.07,
    secondSensHigh: 0.92,
    subtypeOutsidePatients: 25,
    subtypeOutsideAdenoPatients: 24,
  },
  histology: { dataset: "LC25000", externallyValidated: false },
} as const;

const p0 = (x: number) => `${Math.round(x * 100)}%`;
const e = EVIDENCE.ct;

const range = `${p0(e.secondSensLow)} to ${p0(e.secondSensHigh)}`;

/** Short outside-test summary (backend ct_external_short). */
export const CT_EVIDENCE_TEXT =
  `Outside tests: on ${e.externalDataset} (${e.externalSlices} slices, ${EVIDENCE.date}) the CT detector flagged ${p0(e.sensitivity)} of malignant ` +
  `slices and cleared ${p0(e.specificity)} of normal ones (AUC ${e.auc.toFixed(2)}); on ${e.secondSlices} tumor slices from ${e.secondPatients} ` +
  `${e.secondDataset} patients (${e.secondDate}) it flagged only ${range}, by tumor type and image window.`;

/** Longer version (backend ct_external_detail). */
export const CT_EVIDENCE_DETAIL =
  `CT detector: ${p0(e.sensitivity)} sensitivity, ${p0(e.specificity)} specificity, AUC ${e.auc.toFixed(2)} on ${e.externalSlices} ` +
  `${e.externalDataset} slices (${EVIDENCE.date}), trained on Kaggle only. On ${e.secondSlices} tumor slices from ${e.secondPatients} ${e.secondDataset} ` +
  `patients (${e.secondDate}) it flagged ${range}, by tumor type and image window. Two outside sources, small samples. Research use only.`;

/** Backend ct_subtype_short. */
export const CT_SUBTYPE_SHORT =
  `CT subtype hint (adenocarcinoma / large cell / squamous): in an outside test on ${e.subtypeOutsidePatients} patients it named adenocarcinoma for ` +
  `${e.subtypeOutsideAdenoPatients} and did no better than always guessing it. Not validated; a hint, never a diagnosis; histology gives the type.`;

/** Backend ct_subtype_detail (macro-F1 is mentioned only when measured). */
export function ctSubtypeDetail(macroF1: number | null = e.subtypeInDatasetMacroF1): string {
  const measured = macroF1 === null ? "" : ` (macro-F1 ${macroF1.toFixed(2)}, optimistic)`;
  return (
    `CT subtype hint, checked inside the Kaggle dataset${measured}. On ${e.subtypeOutsidePatients} patients from another hospital it said adenocarcinoma ` +
    `for ${e.subtypeOutsideAdenoPatients} and scored 36% macro recall, near the 33% of always guessing it. Not validated; histology gives the type.`
  );
}
export const CT_SUBTYPE_DETAIL = ctSubtypeDetail();

/** Backend histology_detail. */
export const HISTOLOGY_EVIDENCE_TEXT =
  `Histology model: no outside validation. It was tested only on ${EVIDENCE.histology.dataset}, a dataset known to be easy and heavily augmented, ` +
  `so its accuracy on other slides is unknown.`;

/** Backend ct_normal_caution. */
export const CT_NORMAL_CAUTION =
  `No malignancy flagged is not reassurance: the detector missed ${p0(1 - e.sensitivity)} of malignant slices at one outside hospital ` +
  `and up to ${p0(1 - e.secondSensLow)} of tumor slices on another source, depending on image window.`;

export type BannerVariant = "ct" | "histology" | "both";

/** Which evidence banner applies to the modalities present in a result (empty = nothing analysed yet, show both). */
export function bannerVariant(modalities: readonly Modality[]): BannerVariant {
  const ct = modalities.includes("ct");
  const h = modalities.includes("histology");
  if (ct && h) return "both";
  if (ct) return "ct";
  if (h) return "histology";
  return "both";
}

/** CT "normal" is the label id for "No malignancy flagged". */
export const needsNormalCaution = (modality: Modality, label: string) => modality === "ct" && label === "normal";
