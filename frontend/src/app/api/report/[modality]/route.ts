import type { NextRequest } from "next/server";
import { ReportResponseSchema } from "@/lib/contract";
import { proxyUpload } from "@/lib/proxy";
import { REPORT_TIMEOUT_MS } from "@/lib/server";

export async function POST(req: NextRequest, ctx: RouteContext<"/api/report/[modality]">) {
  const { modality } = await ctx.params;
  return proxyUpload(req, modality, "report", ReportResponseSchema, REPORT_TIMEOUT_MS);
}
