/**
 * Mirror of backend/app/schemas.py (schema version 1.5). Strict on purpose: if the backend
 * adds/removes a field, parsing fails loudly instead of the UI silently showing wrong data.
 */
import { z } from "zod";

export const SCHEMA_VERSION = "1.5" as const;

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

export const ReviewReason = z.enum(["low_confidence", "ambiguous_top_two", "out_of_distribution"]);
export const WarningCode = z.enum(["uncalibrated_model", "ood_guard_unavailable"]);

/** Out-of-distribution guard: does the image look like the images the model was trained on? */
export const InputCheckSchema = z
  .object({
    status: z.enum(["in_distribution", "out_of_distribution", "unchecked"]),
    score: z.number().min(0).nullable(),
    threshold: z.number().positive().nullable(),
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
  });
export type InputCheck = z.infer<typeof InputCheckSchema>;

/** Raw output of a linear-score detector (the CT model). `score` is logit-like, NOT a probability: prediction.* is sigmoid(score - threshold) and the model is uncalibrated. */
export const DetectorSchema = z.object({ kind: z.literal("linear_score"), score: z.number(), threshold: z.number() }).strict();
export type Detector = z.infer<typeof DetectorSchema>;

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
    review_recommended: z.boolean(),
    review_reasons: z.array(ReviewReason),
    warnings: z.array(WarningCode),
    latency_ms: z.number().min(0),
    disclaimer: z.string(),
  })
  .strict();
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
  "image_too_large", "no_image_detail", "no_usable_input", "out_of_distribution", "model_unavailable", "http_error", "internal_error",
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
export type BackendStatus = { state: "ok" | "degraded" | "offline"; modelsLoaded: Modality[] };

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

export const CaseResponseSchema = z
  .object({
    schema_version: z.literal(SCHEMA_VERSION),
    request_id: z.string(),
    opinions: z.array(AgentOpinionSchema).min(1).max(2),
    quality: QualityReviewSchema,
    consensus: ConsensusSchema,
    report: ReportSchema,
    report_warnings: z.array(z.enum(["report_fallback"])),
    latency_ms: z.number().min(0),
    disclaimer: z.string(),
  })
  .strict()
  .superRefine((r, ctx) => {
    if (new Set(r.opinions.map((o) => o.agent)).size !== r.opinions.length) ctx.addIssue({ code: "custom", message: "duplicate agent" });
    if (!r.opinions.some((o) => o.status === "ok")) ctx.addIssue({ code: "custom", message: "a case needs at least one usable opinion" });
  });
export type CaseResponse = z.infer<typeof CaseResponseSchema>;

