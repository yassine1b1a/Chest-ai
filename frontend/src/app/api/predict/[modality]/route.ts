import type { NextRequest } from "next/server";
import { PredictionResponseSchema } from "@/lib/contract";
import { proxyUpload } from "@/lib/proxy";
import { UPSTREAM_TIMEOUT_MS } from "@/lib/server";

export async function POST(req: NextRequest, ctx: RouteContext<"/api/predict/[modality]">) {
  const { modality } = await ctx.params;
  return proxyUpload(req, modality, "predict", PredictionResponseSchema, UPSTREAM_TIMEOUT_MS);
}
