import { describe, expect, it } from "vitest";
import { CT_EVIDENCE_DETAIL, CT_EVIDENCE_TEXT, CT_NORMAL_CAUTION, HISTOLOGY_EVIDENCE_TEXT, bannerVariant, needsNormalCaution } from "@/lib/evidence";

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
      "Outside-hospital test (IQ-OTH/NCCD, 300 slices, 2026-11): the CT detector flagged 91% of malignant slices and cleared 76% of normal ones (AUC 0.93); one hospital only.",
    );
    expect(CT_EVIDENCE_DETAIL).toContain("about 110 cases");
    expect(CT_NORMAL_CAUTION).toBe(
      "No malignancy flagged is not reassurance: on the outside-hospital test the detector missed 9% of malignant slices, and that was one hospital only.",
    );
    expect(HISTOLOGY_EVIDENCE_TEXT).toContain("no outside validation");
  });
});
