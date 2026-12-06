"use client";

import { useEffect, useState } from "react";
import type { BackendStatus } from "@/lib/contract";

const LOOK = {
  ok: { dot: "bg-ok", ring: "bg-ok/40", text: "Online" },
  degraded: { dot: "bg-warn", ring: "bg-warn/40", text: "Degraded" },
  offline: { dot: "bg-danger", ring: "bg-danger/40", text: "Offline" },
} as const;

export function BackendStatusPill() {
  const [status, setStatus] = useState<BackendStatus | null>(null);

  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const res = await fetch("/api/health", { cache: "no-store" });
        const json = (await res.json()) as BackendStatus;
        if (alive) setStatus(json);
      } catch {
        if (alive) setStatus({ state: "offline", modelsLoaded: [] });
      }
    };
    void poll();
    const timer = setInterval(poll, 15000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, []);

  const look = status ? LOOK[status.state] : null;
  return (
    <span role="status" aria-live="polite" title={look ? `Analysis service: ${look.text.toLowerCase()}${status?.reason ? ` (${status.reason})` : ""}` : "Checking the analysis service"} className="inline-flex h-9 items-center gap-2 whitespace-nowrap rounded-md border border-line bg-surface px-3 text-xs">
      <span aria-hidden className="relative grid size-2.5 place-items-center">
        {look && status?.state === "ok" && <span className={`absolute size-2.5 animate-ping rounded-full ${look.ring}`} />}
        <span className={`relative size-2 rounded-full ${look ? look.dot : "bg-muted"}`} />
      </span>
      <span className="text-muted">{look ? `Service ${look.text.toLowerCase()}` : "Checking…"}</span>
    </span>
  );
}
