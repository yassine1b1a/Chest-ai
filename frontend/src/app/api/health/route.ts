import { HealthSchema, type BackendStatus } from "@/lib/contract";
import { BACKEND_URL, backendHeaders } from "@/lib/server";

// Dynamic by nature: it performs a network request to the backend on every call (see Next.js route handler docs).
export async function GET() {
  const offline: BackendStatus = { state: "offline", modelsLoaded: [] };
  try {
    const res = await fetch(`${BACKEND_URL}/health`, { cache: "no-store", headers: backendHeaders(), signal: AbortSignal.timeout(3000) });
    const parsed = HealthSchema.safeParse(await res.json());
    if (!res.ok || !parsed.success) return Response.json(offline, { headers: { "Cache-Control": "no-store" } });
    const status: BackendStatus = { state: parsed.data.status, modelsLoaded: parsed.data.models_loaded };
    return Response.json(status, { headers: { "Cache-Control": "no-store" } });
  } catch {
    return Response.json(offline, { headers: { "Cache-Control": "no-store" } });
  }
}
