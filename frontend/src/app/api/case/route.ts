import type { NextRequest } from "next/server";
import { CaseResponseSchema } from "@/lib/contract";
import { proxyCase } from "@/lib/proxy";
import { REPORT_TIMEOUT_MS } from "@/lib/server";

export async function POST(req: NextRequest) {
  return proxyCase(req, CaseResponseSchema, REPORT_TIMEOUT_MS);
}
