import type { ZodType } from "zod";
import { CaseResponseSchema, ErrorResponseSchema, PredictionResponseSchema, ReportResponseSchema, type CaseResponse, type ErrorCode, type Modality, type PredictionResponse, type ReportResponse } from "./contract";

export type ApiFailure = { code: ErrorCode; message: string; requestId: string | null; status: number };
export type Outcome<T> = { ok: true; data: T } | { ok: false; error: ApiFailure };
export type AnalyzeOutcome = Outcome<PredictionResponse>;
export type ReportOutcome = Outcome<ReportResponse>;

/** Friendly wording for each machine-readable code (the server message is kept as a detail). */
export const ERROR_TITLES: Record<ErrorCode, string> = {
  invalid_request: "The request was not valid",
  empty_file: "The file is empty",
  file_too_large: "The file is too large",
  unsupported_media_type: "Unsupported file type",
  invalid_image: "This isn't a readable image",
  image_too_small: "The image is too small",
  image_too_large: "The image is too large",
  no_usable_input: "None of the images could be analysed",
  no_image_detail: "This image is blank or has no detail",
  out_of_distribution: "This doesn't look like the right kind of image",
  unsuitable_window: "This CT is not in a lung window",
  model_unavailable: "The model isn't available",
  http_error: "The service returned an error",
  internal_error: "Something went wrong on the server",
  backend_unreachable: "The analysis service is offline",
  bad_gateway: "The analysis service sent an unexpected answer",
  timeout: "The analysis took too long",
};

export type AnalyzeOptions = { signal?: AbortSignal; allowOod?: boolean };

async function post<T>(url: string, form: FormData, schema: ZodType<T>, signal?: AbortSignal): Promise<Outcome<T>> {
  let res: Response;
  try {
    res = await fetch(url, { method: "POST", body: form, signal });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    return { ok: false, error: { code: "backend_unreachable", message: "Could not reach the app server. Check your connection.", requestId: null, status: 0 } };
  }
  let json: unknown = null;
  try {
    json = await res.json();
  } catch {
    /* handled below */
  }
  if (res.ok) {
    const parsed = schema.safeParse(json);
    if (parsed.success) return { ok: true, data: parsed.data };
    return { ok: false, error: { code: "bad_gateway", message: "The response did not match the expected format.", requestId: null, status: res.status } };
  }
  const err = ErrorResponseSchema.safeParse(json);
  if (err.success) return { ok: false, error: { code: err.data.error.code, message: err.data.error.message, requestId: err.data.request_id, status: res.status } };
  return { ok: false, error: { code: "bad_gateway", message: `Unexpected response (HTTP ${res.status}).`, requestId: null, status: res.status } };
}

function upload<T>(path: "predict" | "report", schema: ZodType<T>, modality: Modality, file: File, { signal, allowOod = false }: AnalyzeOptions): Promise<Outcome<T>> {
  const form = new FormData();
  form.set("file", file, file.name);
  return post(`/api/${path}/${modality}${allowOod ? "?allow_ood=1" : ""}`, form, schema, signal);
}

export const analyze = (modality: Modality, file: File, opts: AnalyzeOptions = {}) => upload("predict", PredictionResponseSchema, modality, file, opts);
/** Same upload and guards as `analyze`, then a written report (template, or MedGemma when the backend enables it). */
export const fetchReport = (modality: Modality, file: File, opts: AnalyzeOptions = {}) => upload("report", ReportResponseSchema, modality, file, opts);
/** Tumor board: a CT image, a histology image, or both. */
export type CaseOutcome = Outcome<CaseResponse>;
export function analyzeCase(files: { ct?: File | null; histology?: File | null }, { signal, allowOod = false, review = false }: AnalyzeOptions & { review?: boolean } = {}): Promise<CaseOutcome> {
  const form = new FormData();
  if (files.ct) form.set("ct", files.ct, files.ct.name);
  if (files.histology) form.set("histology", files.histology, files.histology.name);
  const q = [allowOod ? "allow_ood=1" : "", review ? "review=1" : ""].filter(Boolean).join("&");
  return post(`/api/case${q ? `?${q}` : ""}`, form, CaseResponseSchema, signal);
}
