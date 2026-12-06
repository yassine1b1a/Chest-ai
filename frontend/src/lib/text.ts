import type { Consensus, Modality, PredictionResponse } from "./contract";

export const MODALITY_INFO: Record<Modality, { name: string; blurb: string; hint: string }> = {
  ct: { name: "Chest CT", blurb: "Malignant vs normal", hint: "A single axial chest CT slice (PNG or JPEG). Checked for malignancy; a flagged slice may also get a tumor-type hint, which is not a diagnosis." },
  histology: { name: "Histology", blurb: "3 classes", hint: "An H&E-stained lung tissue patch (PNG or JPEG)." },
};

export const REVIEW_TEXT: Record<PredictionResponse["review_reasons"][number], string> = {
  low_confidence: "The model's confidence is below the review threshold.",
  ambiguous_top_two: "The two most likely classes are close together.",
  out_of_distribution: "The image does not look like the data this model was trained on, so the prediction is unreliable.",
  unsuitable_window: "The slice is not a lung-window rendering, and the detector's answer depends on the CT window, so the result is unreliable.",
};

export const WARNING_TEXT: Record<PredictionResponse["warnings"][number], string> = {
  uncalibrated_model: "This model's confidence scores have not been calibrated.",
  ood_guard_unavailable: "The input-validity check is not active, so the model may label images that are not of this type.",
};

export const BOARD_REASON_TEXT: Record<Consensus["review_reasons"][number], string> = {
  discordant_modalities: "CT and histology disagree, so the board gives no consensus label.",
  low_confidence: "At least one agent is below the confidence threshold.",
  ambiguous_top_two: "At least one agent sees two classes as close.",
  input_check_failed: "An image failed the input check (analysed only by override), so that opinion is unreliable.",
};

export const AGREEMENT_TEXT: Record<Consensus["agreement"], string> = {
  concordant: "CT and histology agree",
  discordant: "CT and histology disagree",
  single_source: "One modality only (no cross-check)",
};

/** CT output is a raw detector score, not a probability: never present it as a percentage. */
export const detectorLine = (d: { score: number; threshold: number }) =>
  `Detector score ${signed(d.score)} (flag threshold ${Number(d.threshold.toFixed(2))})`;
export const DETECTOR_NOT_PROBABILITY = "This score is not a probability and not a confidence percentage; higher means more suspicious.";
export const signed = (v: number, digits = 1) => `${v >= 0 ? "+" : "-"}${Math.abs(v).toFixed(digits)}`;

export const SUBTYPE_TITLE = "Subtype hint (not validated outside its dataset)";
export const SUBTYPE_PROVISIONAL = "provisional head, trained on a small local sample";

const ORDINALS = ["1st", "2nd", "3rd"] as const;
export type RankedType = { rank: (typeof ORDINALS)[number]; label: string; name: string; bar: number };

/**
 * Subtype types as a ranked list for display. Probabilities from the head are extreme (1.00 / 0.00) and are not a confidence, so only
 * the order and a bar relative to the top entry are shown: never a number.
 */
export function rankSubtype(s: { probabilities: readonly { label: string; display_name: string; probability: number }[] }): RankedType[] {
  const sorted = [...s.probabilities].sort((a, b) => b.probability - a.probability).slice(0, 3);
  const top = sorted[0]?.probability ?? 0;
  return sorted.map((c, i) => ({
    rank: ORDINALS[i],
    label: c.label,
    name: c.display_name,
    bar: top > 0 ? Math.min(1, Math.max(c.probability / top, 0.03)) : 0.03,
  }));
}

export const pct =(p: number) => `${(p * 100).toFixed(1)}%`;
export const shortHash = (h: string) => `${h.slice(0, 8)}…${h.slice(-6)}`;



