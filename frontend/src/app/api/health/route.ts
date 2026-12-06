import { HealthSchema, SCHEMA_VERSION, type BackendStatus } from "@/lib/contract";
import { BACKEND_URL, backendHeaders } from "@/lib/server";

const NO_STORE = { "Cache-Control": "no-store" };
const offline = (reason: string): Response => Response.json({ state: "offline", modelsLoaded: [], reason } satisfies BackendStatus, { headers: NO_STORE });

// Dynamic by nature: it performs a network request to the backend on every call (see Next.js route handler docs).
// When it cannot report "ok" it says why (no secrets, just the failure kind), so a mismatch is visible instead of a bare "offline".
export async function GET() {
  try {
    const res = await fetch(`${BACKEND_URL}/health`, { cache: "no-store", headers: backendHeaders(), signal: AbortSignal.timeout(8000) });
    if (!res.ok) return offline(`backend answered HTTP ${res.status}`);
    const body: unknown = await res.json().catch(() => null);
    const parsed = HealthSchema.safeParse(body);
    if (!parsed.success) {
      const v = body && typeof body === "object" && "schema_version" in body ? String((body as { schema_version: unknown }).schema_version) : "unknown";
      return offline(v !== SCHEMA_VERSION ? `backend speaks schema ${v}, this site needs ${SCHEMA_VERSION}` : "backend health answer was not understood");
    }
    const status: BackendStatus = { state: parsed.data.status, modelsLoaded: parsed.data.models_loaded };
    return Response.json(status, { headers: NO_STORE });
  } catch (e) {
    return offline(e instanceof Error && e.name === "TimeoutError" ? "backend did not answer in time" : "backend not reachable");
  }
}
