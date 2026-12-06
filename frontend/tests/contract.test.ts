import { describe, expect, it } from "vitest";
import { CaseResponseSchema, ErrorResponseSchema, HealthSchema, PredictionResponseSchema, ReportResponseSchema } from "@/lib/contract";
import caseSingle from "./fixtures/case_single_source.json";
import caseOverride from "./fixtures/case_with_override.json";
import report from "./fixtures/report_template.json";
import ct from "./fixtures/predict_ct.json";
import hist from "./fixtures/predict_histology.json";
import errInvalid from "./fixtures/error_invalid_image.json";
import health from "./fixtures/health.json";
import inDist from "./fixtures/predict_in_distribution.json";
import oodOverride from "./fixtures/predict_ood_override.json";
import errOod from "./fixtures/error_out_of_distribution.json";
import errWindow from "./fixtures/error_unsuitable_window.json";

// The fixtures are real responses captured from the Python backend (see backend tests), so these tests
// fail whenever the two contracts drift apart.
const clone = <T,>(v: T): T => structuredClone(v);

describe("backend contract", () => {
  it("accepts real prediction responses for both modalities", () => {
    expect(PredictionResponseSchema.parse(ct).prediction.label).toBe("malignant");
    expect(PredictionResponseSchema.safeParse(ct).success).toBe(true);
    expect(PredictionResponseSchema.safeParse(hist).success).toBe(true);
  });
  it("accepts the real error envelope and health payload", () => {
    const e = ErrorResponseSchema.parse(errInvalid);
    expect(e.error.code).toBe("invalid_image");
    expect(HealthSchema.parse(health).models_loaded).toEqual(expect.arrayContaining(["ct", "histology"]));
  });
  it("rejects extra fields (strict)", () => {
    expect(PredictionResponseSchema.safeParse({ ...clone(ct), surprise: 1 }).success).toBe(false);
  });
  it("rejects a different schema version", () => {
    expect(PredictionResponseSchema.safeParse({ ...clone(ct), schema_version: "2.0" }).success).toBe(false);
  });
  it("rejects probabilities that do not sum to 1", () => {
    const bad = clone(ct);
    bad.prediction.probabilities[0].probability = 0.2;
    expect(PredictionResponseSchema.safeParse(bad).success).toBe(false);
  });
  it("rejects unsorted probabilities and a label that is not the top class", () => {
    const swapped = clone(ct);
    swapped.prediction.probabilities.reverse();
    expect(PredictionResponseSchema.safeParse(swapped).success).toBe(false);
    const wrongLabel = clone(ct);
    wrongLabel.prediction.label = "normal";
    expect(PredictionResponseSchema.safeParse(wrongLabel).success).toBe(false);
  });
  it("rejects unknown labels, bad hashes and negative latency", () => {
    const a = clone(ct);
    (a.prediction.probabilities[0] as { label: string }).label = "benign";
    expect(PredictionResponseSchema.safeParse(a).success).toBe(false);
    expect(PredictionResponseSchema.safeParse({ ...clone(ct), image: { ...ct.image, sha256: "xyz" } }).success).toBe(false);
    expect(PredictionResponseSchema.safeParse({ ...clone(ct), latency_ms: -1 }).success).toBe(false);
  });
  it("accepts the guard outcomes the backend can produce", () => {
    expect(PredictionResponseSchema.parse(inDist).input_check.status).toBe("in_distribution");
    expect(PredictionResponseSchema.parse(ct).input_check.status).toBe("in_distribution");
    const o = PredictionResponseSchema.parse(oodOverride);
    expect(o.input_check.status).toBe("out_of_distribution");
    expect(o.review_recommended && o.review_reasons.includes("out_of_distribution")).toBe(true);
    expect(ErrorResponseSchema.parse(errOod).error.code).toBe("out_of_distribution");
  });
  it("rejects a guard result that contradicts itself", () => {
    const bad = clone(inDist);
    bad.input_check.status = "out_of_distribution"; // score 100 <= threshold 150 but status says OOD
    expect(PredictionResponseSchema.safeParse(bad).success).toBe(false);
    expect(PredictionResponseSchema.safeParse({ ...clone(ct), input_check: { status: "unchecked", score: 1, threshold: 2 } }).success).toBe(false);
    expect(PredictionResponseSchema.safeParse({ ...clone(ct), input_check: undefined }).success).toBe(false);
  });
  it("accepts the CT window verdict and the window refusal, and rejects a verdict that contradicts itself", () => {
    const p = PredictionResponseSchema.parse(ct);
    expect(p.input_check.window).toBe("lung");
    expect(PredictionResponseSchema.parse(hist).input_check.window).toBe("unchecked"); // histology has no window concept
    expect(ErrorResponseSchema.parse(errWindow).error.code).toBe("unsuitable_window");
    const withCheck = (base: object, patch: object) => ({ ...clone(base), input_check: { ...(base as { input_check: object }).input_check, ...patch } });
    // 0.02 < 0.5 but the verdict still says "lung"
    expect(PredictionResponseSchema.safeParse(withCheck(ct, { window_probability: 0.02 })).success).toBe(false);
    expect(PredictionResponseSchema.safeParse(withCheck(ct, { window_threshold: null })).success).toBe(false);
    // an unchecked window must not carry a probability
    expect(PredictionResponseSchema.safeParse(withCheck(hist, { window_probability: 0.9 })).success).toBe(false);
    // the explicit-override result
    const flagged = { ...withCheck(ct, { window: "not_lung", window_probability: 0.02 }), review_recommended: true, review_reasons: ["unsuitable_window"] };
    expect(PredictionResponseSchema.safeParse(flagged).success).toBe(true);
  });
  it("rejects unknown error codes", () => {
    expect(ErrorResponseSchema.safeParse({ ...clone(errInvalid), error: { code: "nope", message: "x" } }).success).toBe(false);
  });
});

describe("report contract", () => {
  it("accepts a real report response from the backend (analysis + report)", () => {
    const r = ReportResponseSchema.parse(report);
    expect(r.report.source).toBe("template");
    expect(r.analysis.prediction.label).toBe("normal");
    expect(r.report_warnings).toEqual([]);
  });
  it("rejects a report that is too short, has no next steps, or carries extra fields", () => {
    const bad = (mut: (r: typeof report) => void) => {
      const c = structuredClone(report);
      mut(c);
      return ReportResponseSchema.safeParse(c).success;
    };
    expect(bad((r) => { r.report.summary = "too short"; })).toBe(false);
    expect(bad((r) => { r.report.next_steps = []; })).toBe(false);
    expect(bad((r) => { (r.report as Record<string, unknown>).diagnosis = "x"; })).toBe(false);
    expect(bad((r) => { (r.report as Record<string, unknown>).source = "gpt"; })).toBe(false);
  });
});

describe("tumor board contract", () => {
  it("accepts real case responses (single CT source; discordant after an override)", () => {
    const single = CaseResponseSchema.parse(caseSingle);
    expect(single.consensus.agreement).toBe("single_source");
    expect(single.opinions.map((o) => o.status)).toEqual(["ok"]);
    expect(single.consensus.label).toBe("malignant");
    const mixed = CaseResponseSchema.parse(caseOverride);
    expect(mixed.consensus.label).toBe("indeterminate");
    expect(mixed.consensus.confidence).toBeNull();
    expect(mixed.consensus.review_reasons).toContain("discordant_modalities");
  });
  it("enforces the consensus invariants", () => {
    const bad = (mut: (c: typeof caseOverride) => void) => {
      const c = structuredClone(caseOverride);
      mut(c);
      return CaseResponseSchema.safeParse(c).success;
    };
    expect(bad((c) => { c.consensus.confidence = 0.9 as unknown as null; })).toBe(false); // indeterminate must have null confidence
    expect(bad((c) => { c.consensus.review_required = false; })).toBe(false); // must match review_reasons
    expect(bad((c) => { c.opinions[1].agent = c.opinions[0].agent; })).toBe(false); // duplicate agent
    expect(bad((c) => { c.opinions[0].status = "rejected"; })).toBe(false); // rejected opinion cannot carry an analysis
    expect(bad((c) => { (c as Record<string, unknown>).extra = 1; })).toBe(false);
  });
  it("rejects a case whose evidence level is anything but internal_only", () => {
    const c = structuredClone(caseSingle);
    (c.quality as { evidence_level: string }).evidence_level = "validated";
    expect(CaseResponseSchema.safeParse(c).success).toBe(false);
  });
});

describe("CT subtype hint (schema 1.6)", () => {
  type Mut = (r: Record<string, any>) => void; // eslint-disable-line @typescript-eslint/no-explicit-any
  const ok = (base: unknown, mut: Mut) => {
    const c = structuredClone(base) as Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
    mut(c);
    return PredictionResponseSchema.safeParse(c).success;
  };

  it("accepts the real subtype from a malignant CT, also inside a case", () => {
    const r = PredictionResponseSchema.parse(ct);
    expect(r.subtype).not.toBeNull();
    expect(r.subtype?.validation).toBe("in_dataset_only");
    expect(r.subtype?.probabilities).toHaveLength(3);
    expect(r.subtype?.label).toBe(r.subtype?.probabilities[0].label);
    const single = CaseResponseSchema.parse(caseSingle);
    expect(single.opinions[0].analysis?.subtype).not.toBeNull();
  });
  it("is null for a normal CT and for histology", () => {
    expect(PredictionResponseSchema.parse(inDist).subtype).toBeNull();
    expect(PredictionResponseSchema.parse(hist).subtype).toBeNull();
  });
  it("requires the key (nullable, not optional) and is strict", () => {
    expect(ok(ct, (r) => { delete r.subtype; })).toBe(false);
    expect(ok(ct, (r) => { r.subtype = null; })).toBe(true);
    expect(ok(ct, (r) => { r.subtype.extra = 1; })).toBe(false);
    expect(ok(ct, (r) => { r.subtype.probabilities[0].extra = 1; })).toBe(false);
    expect(ok(ct, (r) => { r.subtype.validation = "external"; })).toBe(false);
  });
  it("rejects each violated invariant", () => {
    expect(ok(ct, (r) => { r.subtype.probabilities[0].probability = 0.5; })).toBe(false); // sum != 1
    expect(ok(ct, (r) => { r.subtype.probabilities.reverse(); })).toBe(false); // not sorted descending (and label not top)
    expect(ok(ct, (r) => { r.subtype.probabilities[1].label = r.subtype.probabilities[0].label; })).toBe(false); // duplicate types
    expect(ok(ct, (r) => { r.subtype.probabilities[2].label = "malignant"; })).toBe(false); // not one of the three types
    expect(ok(ct, (r) => { r.subtype.probabilities.pop(); })).toBe(false); // not exactly three
    expect(ok(ct, (r) => { r.subtype.label = r.subtype.probabilities[1].label; })).toBe(false); // label is not the top one
    expect(ok(ct, (r) => { r.subtype.temperature = 0; })).toBe(false);
    expect(ok(ct, (r) => { r.subtype.provisional = "yes"; })).toBe(false);
  });
  it("is only allowed on a malignant CT with a detector", () => {
    const sub = structuredClone(ct.subtype);
    expect(ok(inDist, (r) => { r.subtype = structuredClone(sub); })).toBe(false); // normal CT
    expect(ok(hist, (r) => { r.subtype = structuredClone(sub); })).toBe(false); // histology
    expect(ok(ct, (r) => { r.detector = null; })).toBe(false); // no detector
    expect(ok(ct, (r) => { r.prediction.label = "normal"; })).toBe(false);
  });
});

describe("CT detector block (schema 1.5+)", () => {
  it("is present for CT and null for histology", () => {
    const c = PredictionResponseSchema.parse(ct);
    expect(c.schema_version).toBe("1.8");
    expect(c.detector).toMatchObject({ kind: "linear_score", threshold: 0 });
    expect(c.model.calibrated).toBe(false);
    expect(PredictionResponseSchema.parse(hist).detector).toBeNull();
  });
  it("is required (nullable, not optional) and strict", () => {
    const noKey = clone(ct) as Record<string, unknown>;
    delete noKey.detector;
    expect(PredictionResponseSchema.safeParse(noKey).success).toBe(false);
    expect(PredictionResponseSchema.safeParse({ ...clone(ct), detector: { kind: "linear_score", score: 1, threshold: 0, extra: 1 } }).success).toBe(false);
    expect(PredictionResponseSchema.safeParse({ ...clone(ct), detector: { kind: "other", score: 1, threshold: 0 } }).success).toBe(false);
    expect(PredictionResponseSchema.safeParse({ ...clone(ct), detector: { kind: "linear_score", score: "1", threshold: 0 } }).success).toBe(false);
  });
  it("accepts the malignant/normal consensus labels and still rejects unknown ones", () => {
    const withLabel = (label: string) => {
      const c = structuredClone(caseSingle);
      (c.consensus as { label: string }).label = label;
      return CaseResponseSchema.safeParse(c).success;
    };
    expect(withLabel("malignant")).toBe(true);
    expect(withLabel("normal")).toBe(true);
    expect(withLabel("benign")).toBe(false);
  });
});
// Review fixtures: real backend responses whose language model was a SCRIPTED fake (no provider was called); they prove the contract, not model quality.
import withReview from "./fixtures/case_with_review.json";
import reviewPartial from "./fixtures/case_review_partial.json";
import reviewNone from "./fixtures/case_review_not_configured.json";

describe("text-only AI reviewers (schema 1.7)", () => {
  it("accepts ok, partial and not_configured reviews, and a case without one", () => {
    expect(CaseResponseSchema.parse(withReview).review?.status).toBe("ok");
    expect(CaseResponseSchema.parse(reviewPartial).review?.status).toBe("partial");
    expect(CaseResponseSchema.parse(reviewNone).review?.status).toBe("not_configured");
    expect(CaseResponseSchema.parse(caseSingle).review ?? null).toBeNull();
  });
  it("always says text-only and cannot-change-result", () => {
    const r = CaseResponseSchema.parse(withReview).review!;
    expect(r.text_only).toBe(true);
    expect(r.cannot_change_result).toBe(true);
    for (const flag of ["text_only", "cannot_change_result"] as const) {
      const bad = clone(withReview) as { review: Record<string, unknown> };
      bad.review[flag] = false;
      expect(CaseResponseSchema.safeParse(bad).success).toBe(false);
    }
  });
  it("rejects inconsistent or loose reviews", () => {
    const mut = (f: (r: { status: string; agents: { status: string; items: unknown[]; note?: string | null }[]; [k: string]: unknown }) => void) => {
      const c = clone(withReview) as unknown as { review: Parameters<typeof f>[0] };
      f(c.review);
      return CaseResponseSchema.safeParse(c).success;
    };
    expect(mut((r) => { r.status = "unavailable"; })).toBe(false); // agents are ok
    expect(mut((r) => { r.surprise = 1; })).toBe(false); // strict
    expect(mut((r) => { r.agents[0].items = []; r.agents[0].status = "failed"; })).toBe(false); // failed needs a note and makes status ok inconsistent
    expect(mut((r) => { r.status = "not_configured"; })).toBe(false); // agents present
  });
  it("the partial fixture shows a failed reviewer with a note and no items", () => {
    const a = CaseResponseSchema.parse(reviewPartial).review!.agents.find((x) => x.status === "failed")!;
    expect(a.items).toEqual([]);
    expect(a.note).toBeTruthy();
  });
});
