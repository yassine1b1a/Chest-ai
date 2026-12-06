import { describe, expect, it } from "vitest";
import {
  CT_EVIDENCE_DETAIL, CT_EVIDENCE_TEXT, CT_NORMAL_CAUTION, CT_SUBTYPE_DETAIL, CT_SUBTYPE_SHORT, HISTOLOGY_EVIDENCE_TEXT, bannerVariant, ctSubtypeDetail, needsNormalCaution,
} from "@/lib/evidence";
import { rankSubtype } from "@/lib/text";

describe("evidence banner logic", () => {
  it("picks the variant from the modalities present", () => {
    expect(bannerVariant(["ct"])).toBe("ct");
    expect(bannerVariant(["histology"])).toBe("histology");
    expect(bannerVariant(["histology", "ct"])).toBe("both");
    expect(bannerVariant([])).toBe("both");
  });

  it("flags a CT normal only", () => {
    expect(needsNormalCaution("ct", "normal")).toBe(true);
    expect(needsNormalCaution("ct", "malignant")).toBe(false);
    expect(needsNormalCaution("histology", "normal")).toBe(false);
  });

  it("mirrors the backend wording and numbers verbatim", () => {
    expect(CT_EVIDENCE_TEXT).toBe(
      "Outside tests: on IQ-OTH/NCCD (300 slices, 2026-11) the CT detector flagged 91% of malignant slices and cleared 76% of normal ones (AUC 0.93); on 598 tumor slices from 25 Lung-PET-CT-Dx patients (2026-12) it flagged only 7% to 92%, by tumor type and image window.",
    );
    expect(CT_EVIDENCE_DETAIL).toContain("Two outside sources, small samples");
    expect(CT_EVIDENCE_DETAIL.length).toBeLessThanOrEqual(300);
    expect(CT_NORMAL_CAUTION).toBe(
      "No malignancy flagged is not reassurance: the detector missed 9% of malignant slices at one outside hospital and up to 93% of tumor slices on another source, depending on image window.",
    );
    expect(HISTOLOGY_EVIDENCE_TEXT).toContain("no outside validation");
  });

  it("mirrors the backend subtype wording; macro-F1 appears only when measured", () => {
    expect(CT_SUBTYPE_SHORT).toBe(
      "CT subtype hint (adenocarcinoma / large cell / squamous): in an outside test on 25 patients it named adenocarcinoma for 24 and did no better than always guessing it. Not validated; a hint, never a diagnosis; histology gives the type.",
    );
    expect(CT_SUBTYPE_DETAIL).toBe(
      "CT subtype hint, checked inside the Kaggle dataset. On 25 patients from another hospital it said adenocarcinoma for 24 and scored 36% macro recall, near the 33% of always guessing it. Not validated; histology gives the type.",
    );
    expect(CT_SUBTYPE_DETAIL).not.toMatch(/F1/);
    expect(ctSubtypeDetail(0.8123)).toContain("checked inside the Kaggle dataset (macro-F1 0.81, optimistic). On 25 patients");
    expect(CT_SUBTYPE_SHORT.length).toBeLessThanOrEqual(300);
    expect(CT_SUBTYPE_DETAIL.length).toBeLessThanOrEqual(300);
    expect(ctSubtypeDetail(0.8123).length).toBeLessThanOrEqual(300); // the backend schema limit: the text must still fit once a macro-F1 is measured
  });
});

describe("subtype ranking", () => {
  const probs = [
    { label: "squamous_cell_carcinoma", display_name: "Squamous cell carcinoma", probability: 0.7 },
    { label: "adenocarcinoma", display_name: "Adenocarcinoma", probability: 0.3 },
    { label: "large_cell_carcinoma", display_name: "Large cell carcinoma", probability: 0 },
  ];
  it("ranks 1st/2nd/3rd with bars relative to the top, and exposes no probability", () => {
    const r = rankSubtype({ probabilities: [...probs].reverse() });
    expect(r.map((x) => x.rank)).toEqual(["1st", "2nd", "3rd"]);
    expect(r.map((x) => x.name)).toEqual(["Squamous cell carcinoma", "Adenocarcinoma", "Large cell carcinoma"]);
    expect(r[0].bar).toBe(1);
    expect(r[1].bar).toBeCloseTo(0.3 / 0.7);
    expect(r[2].bar).toBeGreaterThan(0); // never an invisible bar
    expect(Object.keys(r[0])).not.toContain("probability");
  });
  it("copes with extreme 1.00 / 0.00 values", () => {
    const r = rankSubtype({ probabilities: probs.map((p, i) => ({ ...p, probability: i === 0 ? 1 : 0 })) });
    expect(r[0].bar).toBe(1);
    expect(r[1].bar).toBeLessThan(0.1);
  });
});
