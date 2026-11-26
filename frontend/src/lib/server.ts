import "server-only";
import { type ErrorCode, type ErrorResponse, SCHEMA_VERSION } from "./contract";

/** Python backend base URL. Server-side only: the browser never learns it. */
export const BACKEND_URL = (process.env.BACKEND_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
export const MAX_UPLOAD_BYTES = Number(process.env.MAX_UPLOAD_MB ?? "10") * 1024 * 1024;
export const UPSTREAM_TIMEOUT_MS = Number(process.env.UPSTREAM_TIMEOUT_MS ?? "60000");
export const REPORT_TIMEOUT_MS = Number(process.env.REPORT_TIMEOUT_MS ?? "90000"); // a hosted language model can be slow (cold start)

/** Credentials for the private backend. Server-side only: HF_TOKEN opens a private Hugging Face Space, BACKEND_API_KEY is the app's own shared key. */
export function backendHeaders(requestId?: string): Record<string, string> {
  const h: Record<string, string> = {};
  if (requestId) h["X-Request-ID"] = requestId;
  if (process.env.BACKEND_API_KEY) h["X-API-Key"] = process.env.BACKEND_API_KEY;
  if (process.env.HF_TOKEN) h["Authorization"] = `Bearer ${process.env.HF_TOKEN}`;
  return h;
}

export function newRequestId(): string {
  return crypto.randomUUID().replaceAll("-", ""); // 32 hex chars: accepted by the backend's request-id check
}

export function errorResponse(code: ErrorCode, message: string, status: number, requestId: string | null = null): Response {
  const body: ErrorResponse = { schema_version: SCHEMA_VERSION, request_id: requestId, error: { code, message } };
  return Response.json(body, { status, headers: { "Cache-Control": "no-store", ...(requestId ? { "X-Request-ID": requestId } : {}) } });
}
