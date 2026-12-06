import "server-only";
import type { NextRequest } from "next/server";
import type { ZodType } from "zod";
import { ErrorResponseSchema, isModality } from "./contract";
import { BACKEND_URL, MAX_UPLOAD_BYTES, backendHeaders, errorResponse, newRequestId } from "./server";

/**
 * Browser -> Next.js -> Python backend for the upload endpoints (predict, report, case).
 * Validates both directions so the UI only ever sees contract-shaped JSON; the backend URL never reaches the browser.
 */
type Checked = { file: File } | { response: Response };

function checkFile(entry: FormDataEntryValue | null, requestId: string): Checked {
  if (!(entry instanceof File)) return { response: errorResponse("invalid_request", "Missing or invalid image field.", 422, requestId) };
  if (entry.size === 0) return { response: errorResponse("empty_file", "The uploaded file is empty.", 400, requestId) };
  if (entry.size > MAX_UPLOAD_BYTES) {
    return { response: errorResponse("file_too_large", `Upload exceeds ${Math.round(MAX_UPLOAD_BYTES / 1024 / 1024)} MB.`, 413, requestId) };
  }
  return { file: entry };
}

async function readForm(req: NextRequest, requestId: string): Promise<FormData | Response> {
  try {
    return await req.formData();
  } catch {
    return errorResponse("invalid_request", "Expected a multipart/form-data upload.", 422, requestId);
  }
}

async function forward(path: string, form: FormData, requestId: string, schema: ZodType, timeoutMs: number): Promise<Response> {
  let upstream: Response;
  try {
    upstream = await fetch(`${BACKEND_URL}${path}`, {
      method: "POST",
      body: form,
      headers: backendHeaders(requestId),
      cache: "no-store",
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (e) {
    if (e instanceof DOMException && (e.name === "TimeoutError" || e.name === "AbortError")) {
      return errorResponse("timeout", "The analysis service took too long to respond.", 504, requestId);
    }
    return errorResponse("backend_unreachable", "The analysis service is not reachable.", 502, requestId);
  }

  let json: unknown = null;
  try {
    json = await upstream.json();
  } catch {
    /* non-JSON upstream body handled below */
  }

  if (upstream.ok) {
    const parsed = schema.safeParse(json);
    if (!parsed.success) {
      console.error(`[${path}] backend response violated the contract`, requestId, parsed.error.issues.slice(0, 3));
      return errorResponse("bad_gateway", "The analysis service returned an unexpected response.", 502, requestId);
    }
    return Response.json(parsed.data, { headers: { "Cache-Control": "no-store", "X-Request-ID": requestId } });
  }

  const err = ErrorResponseSchema.safeParse(json);
  if (err.success) return Response.json({ ...err.data, request_id: err.data.request_id ?? requestId }, { status: upstream.status, headers: { "Cache-Control": "no-store" } });
  return errorResponse("bad_gateway", "The analysis service returned an unexpected error.", 502, requestId);
}

const ood = (req: NextRequest) => (req.nextUrl.searchParams.get("allow_ood") === "1" ? "?allow_ood=true" : ""); // explicit, per-request research override

export async function proxyUpload(req: NextRequest, modality: string, path: "predict" | "report", schema: ZodType, timeoutMs: number): Promise<Response> {
  const requestId = newRequestId();
  if (!isModality(modality)) return errorResponse("invalid_request", `Unknown modality '${modality}'. Use 'ct' or 'histology'.`, 422, requestId);
  const body = await readForm(req, requestId);
  if (body instanceof Response) return body;
  const checked = checkFile(body.get("file"), requestId);
  if ("response" in checked) return checked.response;
  const form = new FormData();
  form.set("file", checked.file, checked.file.name);
  return forward(`/v1/${path}/${modality}${ood(req)}`, form, requestId, schema, timeoutMs);
}

/** Tumor board: optional `ct` and/or `histology` images, at least one. */
export async function proxyCase(req: NextRequest, schema: ZodType, timeoutMs: number): Promise<Response> {
  const requestId = newRequestId();
  const body = await readForm(req, requestId);
  if (body instanceof Response) return body;
  const form = new FormData();
  for (const key of ["ct", "histology"] as const) {
    const entry = body.get(key);
    if (entry === null) continue;
    const checked = checkFile(entry, requestId);
    if ("response" in checked) return checked.response;
    form.set(key, checked.file, checked.file.name);
  }
  if (![...form.keys()].length) return errorResponse("invalid_request", "Send at least one image: `ct` and/or `histology`.", 422, requestId);
  const q = new URLSearchParams();
  if (ood(req)) q.set("allow_ood", "true");
  if (req.nextUrl.searchParams.get("review") === "1") q.set("review", "true"); // explicit opt-in: text-only reviewers
  return forward(`/v1/case${q.size ? `?${q}` : ""}`, form, requestId, schema, timeoutMs);
}
