import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";
import { gate } from "@/lib/auth";

/** Private deployment: every page AND every /api route sits behind the site password. Static build assets are excluded by the matcher. */
export async function proxy(request: NextRequest) {
  const decision = await gate(request.headers.get("authorization"), {
    SITE_USER: process.env.SITE_USER,
    SITE_PASSWORD: process.env.SITE_PASSWORD,
    NODE_ENV: process.env.NODE_ENV,
  });
  if (decision === "allow") return NextResponse.next();
  if (decision === "misconfigured") {
    return new NextResponse("Access control is not configured (set SITE_PASSWORD). The site is closed.", { status: 503, headers: { "Cache-Control": "no-store" } });
  }
  return new NextResponse("Authentication required.", {
    status: 401,
    headers: { "WWW-Authenticate": 'Basic realm="Chest AI (private research prototype)", charset="UTF-8"', "Cache-Control": "no-store" },
  });
}

export const config = {
  matcher: ["/((?!_next/static|_next/image|favicon.ico).*)"],
};
