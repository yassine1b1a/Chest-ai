/**
 * Site password gate (HTTP Basic). Pure functions so they are unit-testable; used by src/proxy.ts.
 * Fails CLOSED: in production, with no password configured, nobody gets in.
 */

const enc = new TextEncoder();

/** Constant-time string comparison on SHA-256 digests (equal length, no early exit). Works on any runtime with Web Crypto. */
export async function safeEqual(a: string, b: string): Promise<boolean> {
  const [da, db] = await Promise.all([crypto.subtle.digest("SHA-256", enc.encode(a)), crypto.subtle.digest("SHA-256", enc.encode(b))]);
  const x = new Uint8Array(da);
  const y = new Uint8Array(db);
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= x[i] ^ y[i];
  return diff === 0;
}

export function parseBasic(header: string | null): { user: string; password: string } | null {
  if (!header || !header.startsWith("Basic ")) return null;
  try {
    const decoded = new TextDecoder().decode(Uint8Array.from(atob(header.slice(6).trim()), (c) => c.charCodeAt(0)));
    const i = decoded.indexOf(":");
    return i < 0 ? null : { user: decoded.slice(0, i), password: decoded.slice(i + 1) };
  } catch {
    return null;
  }
}

export type GateEnv = { SITE_USER?: string; SITE_PASSWORD?: string; NODE_ENV?: string };
export type GateDecision = "allow" | "challenge" | "misconfigured";

export async function gate(authHeader: string | null, env: GateEnv): Promise<GateDecision> {
  const password = env.SITE_PASSWORD ?? "";
  if (!password) return env.NODE_ENV === "production" ? "misconfigured" : "allow"; // open only in local development
  const got = parseBasic(authHeader);
  if (!got) return "challenge";
  const userOk = await safeEqual(got.user, env.SITE_USER || "board");
  const passOk = await safeEqual(got.password, password);
  return userOk && passOk ? "allow" : "challenge";
}
