/**
 * Mirror of backend/app/schemas.py (schema version 1.8). Strict on purpose: if the backend
 * adds/removes a field, parsing fails loudly instead of the UI silently showing wrong data.
 */
import { z } from "zod";

export const SCHEMA_VERSION = "1.8" as const;

export const MODALITIES = ["ct", "histology"] as const;
export type Modality = (typeof MODALITIES)[number];
export const isModality = (v: string): v is Modality => (MODALITIES as readonly string[]).includes(v);

export const CanonicalLabel = z.enum(["adenocarcinoma", "large_cell_carcinoma", "malignant", "normal", "squamous_cell_carcinoma"]);
export type CanonicalLabel = z.infer<typeof CanonicalLabel>;

const ModalitySchema = z.enum(MODALITIES);

export const ClassProbabilitySchema = z
  .object({ label: CanonicalLabel, display_name: z.string(), probability: z.number().min(0).max(1) })
  .strict();

export const ModelInfoSchema = z
  .object({
    modality: ModalitySchema,
    name: z.string(),
    architecture: z.string(),
    version: z.string(),
    classes: z.array(CanonicalLabel).min(2),
    calibrated: z.boolean(),
    temperature: z.number().positive(),
  })
  .strict();

export const ImageInfoSchema = z
  .object({ width: z.number().int().positive(), height: z.number().int().positive(), sha256: z.string().regex(/^[0-9a-f]{64}$/) })
  .strict();

export const PredictionSchema = z
  .object({
    label: CanonicalLabel,
    display_name: z.string(),
    confidence: z.number().min(0).max(1),
    margin: z.number().min(0).max(1),
    probabilities: z.array(ClassProbabilitySchema).min(2),
  })
  .strict()
  .superRefine((p, ctx) => {
    const ps = p.probabilities.map((x) => x.probability);
    const fail = (message: string) => ctx.addIssue({ code: "custom", message });
    if (Math.abs(ps.reduce((a, b) => a + b, 0) - 1) > 1e-3) fail("probabilities must sum to 1");
    if (ps.some((v, i) => i > 0 && v > ps[i - 1])) fail("probabilities must be sorted descending");
    if (new Set(p.probabilities.map((x) => x.label)).size !== ps.length) fail("duplicate labels");
    if (p.probabilities[0].label !== p.label || Math.abs(ps[0] - p.confidence) > 1e-6) fail("label/confidence must match the top probability");
    if (Math.abs(ps[0] - ps[1] - p.margin) > 1e-6) fail("margin must equal top-1 minus top-2");
  });

export const ReviewReason = z.enum(["low_confidence", "ambiguous_top_two", "out_of_distribution", "unsuitable_window"]);
export const WarningCode = z.enum(["uncalibrated_model", "ood_guard_unavailable"]);

/** Out-of-distribution guard: does the image look like the images the model was trained on? */
export const InputCheckSchema = z
  .object({
    status: z.enum(["in_distribution", "out_of_distribution", "unchecked"]),
    score: z.number().min(0).nullable(),
    threshold: z.number().positive().nullable(),
    // CT only (schema 1.8): does the slice look like a LUNG-window rendering? "unchecked" for histology and when the backend has no probe.
    window: z.enum(["lung", "not_lung", "unchecked"]),
    window_probability: z.number().min(0).max(1).nullable(),
    window_threshold: z.number().gt(0).lt(1).nullable(),
  })
  .strict()
  .superRefine((c, ctx) => {
    const fail = (message: string) => ctx.addIssue({ code: "custom", message });
    if (c.status === "unchecked") {
      if (c.score !== null || c.threshold !== null) fail("unchecked inputs must not carry a score or threshold");
    } else if (c.score === null || c.threshold === null) {
      fail("score and threshold are required when the guard ran");
    } else if (c.score <= c.threshold !== (c.status === "in_distribution")) {
      fail("status must agree with score <= threshold");
    }
    if (c.window === "unchecked") {
      if (c.window_probability !== null || c.window_threshold !== null) fail("an unchecked window must not carry a probability or threshold");
    } else if (c.window_probability === null || c.window_threshold === null) {
      fail("window_probability and window_threshold are required when the window was checked");
    } else if (c.window_probability >= c.window_threshold !== (c.window === "lung")) {
      fail("window must agree with window_probability >= window_threshold");
    }
  });
export type InputCheck = z.infer<typeof InputCheckSchema>;

/** Raw output of a linear-score detector (the CT model). `score` is logit-like, NOT a probability: prediction.* is sigmoid(score - threshold) and the model is uncalibrated. */
export const DetectorSchema = z.object({ kind: z.literal("linear_score"), score: z.number(), threshold: z.number() }).strict();
export type Detector = z.infer<typeof DetectorSchema>;

/** The three cancer types of the Kaggle CT dataset. */
export const CancerType = z.enum(["adenocarcinoma", "large_cell_carcinoma", "squamous_cell_carcinoma"]);
export type CancerType = z.infer<typeof CancerType>;

/**
 * CT subtype hint (schema 1.6): which cancer type the slice resembles. Only given when the detector flags malignancy.
 * Checked ONLY inside the Kaggle dataset; its accuracy elsewhere is unknown. The probabilities are extreme and are not a confidence.
 */
export const SubtypeSchema = z
  .object({
    label: CancerType,
    display_name: z.string(),
    probabilities: z
      .array(z.object({ label: CancerType, display_name: z.string(), probability: z.number().min(0).max(1) }).strict())
      .length(3),
    validation: z.literal("in_dataset_only"),
    provisional: z.boolean(),
    temperature: z.number().positive(),
  })
  .strict()
  .superRefine((s, ctx) => {
    const fail = (message: string) => ctx.addIssue({ code: "custom", message });
    const ps = s.probabilities.map((x) => x.probability);
    if (Math.abs(ps.reduce((a, b) => a + b, 0) - 1) > 1e-3 || ps.some((v, i) => i > 0 && v > ps[i - 1])) {
      fail("subtype probabilities must sum to 1 and be sorted in descending order");
    }
    if (new Set(s.probabilities.map((x) => x.label)).size !== 3) fail("subtype probabilities must cover exactly the three cancer types");
    if (s.probabilities[0].label !== s.label) fail("label must be the top subtype probability");
  });
export type Subtype = z.infer<typeof SubtypeSchema>;

export const PredictionResponseSchema = z
  .object({
    schema_version: z.literal(SCHEMA_VERSION),
    request_id: z.string(),
    modality: ModalitySchema,
    model: ModelInfoSchema,
    image: ImageInfoSchema,
    input_check: InputCheckSchema,
    prediction: PredictionSchema,
    detector: DetectorSchema.nullable(),
    subtype: SubtypeSchema.nullable(),
    review_recommended: z.boolean(),
    review_reasons: z.array(ReviewReason),
    warnings: z.array(WarningCode),
    latency_ms: z.number().min(0),
    disclaimer: z.string(),
  })
  .strict()
  .superRefine((r, ctx) => {
    if (r.subtype !== null && !(r.detector !== null && r.prediction.label === "malignant")) {
      ctx.addIssue({ code: "custom", message: "a subtype hint exists only for a CT result that the detector flagged as malignant" });
    }
  });
export type PredictionResponse = z.infer<typeof PredictionResponseSchema>;

/** Written report (schema 1.3). Facts come from the classifier; a language model, when used, only drafts summary/observations/limitations. */
const ReportLine = z.string().min(5).max(300);
export const ReportSchema = z
  .object({
    source: z.enum(["medgemma", "template"]),
    generator: z.string().min(1).max(80),
    summary: z.string().min(20).max(500),
    observations: z.array(ReportLine).min(1).max(5),
    limitations: z.array(ReportLine).min(1).max(4),
    next_steps: z.array(ReportLine).min(1).max(4),
  })
  .strict();
export type Report = z.infer<typeof ReportSchema>;

export const ReportResponseSchema = z
  .object({
    schema_version: z.literal(SCHEMA_VERSION),
    request_id: z.string(),
    analysis: PredictionResponseSchema,
    report: ReportSchema,
    report_warnings: z.array(z.enum(["report_fallback"])),
    report_latency_ms: z.number().min(0),
  })
  .strict();
export type ReportResponse = z.infer<typeof ReportResponseSchema>;

/** Codes the Python backend can send, plus three that only the Next.js proxy/client can produce. */
export const ErrorCode = z.enum([
  "invalid_request", "empty_file", "file_too_large", "unsupported_media_type", "invalid_image", "image_too_small",
  "image_too_large", "no_image_detail", "no_usable_input", "out_of_distribution", "unsuitable_window", "model_unavailable", "http_error", "internal_error",
  "backend_unreachable", "bad_gateway", "timeout",
]);
export type ErrorCode = z.infer<typeof ErrorCode>;

export const ErrorResponseSchema = z
  .object({
    schema_version: z.literal(SCHEMA_VERSION),
    request_id: z.string().nullable(),
    error: z.object({ code: ErrorCode, message: z.string() }).strict(),
  })
  .strict();
export type ErrorResponse = z.infer<typeof ErrorResponseSchema>;

export const HealthSchema = z
  .object({ schema_version: z.literal(SCHEMA_VERSION), status: z.enum(["ok", "degraded"]), models_loaded: z.array(ModalitySchema) })
  .strict();
export type Health = z.infer<typeof HealthSchema>;

/** What the browser's status pill shows (adds "offline" for when the backend cannot be reached). */
export type BackendStatus = { state: "ok" | "degraded" | "offline"; modelsLoaded: Modality[]; reason?: string };

/** Tumor board (schema 1.4): specialist agents + a chair that builds the consensus. */
export const AgentName = z.enum(["radiology", "pathology"]);
export type AgentName = z.infer<typeof AgentName>;

export const AgentOpinionSchema = z
  .object({
    agent: AgentName,
    modality: ModalitySchema,
    status: z.enum(["ok", "rejected"]),
    analysis: PredictionResponseSchema.nullable(),
    rejection: z.object({ code: ErrorCode, message: z.string() }).strict().nullable(),
  })
  .strict()
  .superRefine((o, ctx) => {
    if ((o.status === "ok") !== (o.analysis !== null) || (o.status === "rejected") !== (o.rejection !== null)) {
      ctx.addIssue({ code: "custom", message: "ok opinions carry an analysis, rejected opinions carry a rejection" });
    }
  });
export type AgentOpinion = z.infer<typeof AgentOpinionSchema>;

export const QualityReviewSchema = z
  .object({
    checks: z.array(z.object({ name: z.string().min(1).max(60), status: z.enum(["pass", "warn", "fail"]), detail: z.string().min(5).max(300) }).strict()).min(1).max(20),
    evidence_level: z.literal("internal_only"),
  })
  .strict();

export const BoardReason = z.enum(["discordant_modalities", "low_confidence", "ambiguous_top_two", "input_check_failed"]);
export const ConsensusSchema = z
  .object({
    label: z.enum(["adenocarcinoma", "large_cell_carcinoma", "malignant", "normal", "squamous_cell_carcinoma", "indeterminate"]),
    display_name: z.string(),
    agreement: z.enum(["single_source", "concordant", "discordant"]),
    confidence: z.number().min(0).max(1).nullable(),
    review_required: z.boolean(),
    review_reasons: z.array(BoardReason),
    rationale: z.array(z.string().min(5).max(300)).min(1).max(6),
  })
  .strict()
  .superRefine((c, ctx) => {
    const fail = (message: string) => ctx.addIssue({ code: "custom", message });
    if ((c.label === "indeterminate") !== (c.confidence === null)) fail("confidence is null exactly when the label is indeterminate");
    if (c.label === "indeterminate" && !(c.review_required && c.agreement === "discordant")) fail("indeterminate means discordant and review required");
    if (c.review_required !== c.review_reasons.length > 0) fail("review_required must match review_reasons");
  });
export type Consensus = z.infer<typeof ConsensusSchema>;

/** Optional TEXT-ONLY language-model reviewers (schema 1.7). They run after the deterministic board and cannot change its result. */
export const ReviewItemSchema = z
  .object({
    severity: z.enum(["info", "warn", "critical"]),
    text: z.string().min(5).max(300),
    cites: z.array(z.string().min(3).max(80)).min(1).max(4),
  })
  .strict();
export const AgentReviewSchema = z
  .object({
    agent: z.enum(["auditor", "skeptic", "chair"]),
    status: z.enum(["ok", "failed"]),
    items: z.array(ReviewItemSchema).max(6),
    summary: z.string().min(20).max(500).nullable().optional(),
    note: z.string().max(200).nullable().optional(),
  })
  .strict()
  .superRefine((a, ctx) => {
    const fail = (message: string) => ctx.addIssue({ code: "custom", message });
    if (a.status === "failed" && (a.items.length > 0 || a.summary != null || !a.note)) fail("a failed reviewer has no items or summary and says why");
    if (a.status === "ok" && a.note != null) fail("an ok reviewer has no failure note");
    if (a.summary != null && a.agent !== "chair") fail("only the chair writes a summary");
  });
export const BoardReviewSchema = z
  .object({
    status: z.enum(["ok", "partial", "unavailable", "not_configured"]),
    model: z.string().max(80),
    text_only: z.literal(true),
    cannot_change_result: z.literal(true),
    sent_to_model: z.record(z.string(), z.unknown()),
    agents: z.array(AgentReviewSchema).max(3),
  })
  .strict()
  .superRefine((r, ctx) => {
    const oks = r.agents.map((a) => a.status === "ok");
    const fail = (message: string) => ctx.addIssue({ code: "custom", message });
    if (r.status === "not_configured" && (r.agents.length > 0 || Object.keys(r.sent_to_model).length > 0)) fail("not_configured means nothing was sent and nobody reviewed");
    if (r.status === "ok" && !(oks.length === 3 && oks.every(Boolean))) fail("status ok needs all three reviewers ok");
    if (r.status === "partial" && !(oks.some(Boolean) && !oks.every(Boolean))) fail("status partial needs some, but not all, reviewers ok");
    if (r.status === "unavailable" && oks.some(Boolean)) fail("status unavailable means no reviewer succeeded");
  });
export type BoardReview = z.infer<typeof BoardReviewSchema>;

export const CaseResponseSchema = z
  .object({
    schema_version: z.literal(SCHEMA_VERSION),
    request_id: z.string(),
    opinions: z.array(AgentOpinionSchema).min(1).max(2),
    quality: QualityReviewSchema,
    consensus: ConsensusSchema,
    report: ReportSchema,
    report_warnings: z.array(z.enum(["report_fallback"])),
    review: BoardReviewSchema.nullable().optional(),
    latency_ms: z.number().min(0),
    disclaimer: z.string(),
  })
  .strict()
  .superRefine((r, ctx) => {
    if (new Set(r.opinions.map((o) => o.agent)).size !== r.opinions.length) ctx.addIssue({ code: "custom", message: "duplicate agent" });
    if (!r.opinions.some((o) => o.status === "ok")) ctx.addIssue({ code: "custom", message: "a case needs at least one usable opinion" });
  });
export type CaseResponse = z.infer<typeof CaseResponseSchema>;

