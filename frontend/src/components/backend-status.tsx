"use client";

import { useEffect, useState } from "react";
import type { BackendStatus } from "@/lib/contract";

const LOOK = {
  ok: { dot: "bg-ok", text: "Service online" },
  degraded: { dot: "bg-warn", text: "Service degraded" },
  offline: { dot: "bg-danger", text: "Service offline" },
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
    <span role="status" aria-live="polite" className="inline-flex items-center gap-2 rounded-full border border-line bg-surface px-3 py-1 text-xs">
      <span aria-hidden className={`size-2 rounded-full ${look ? look.dot : "bg-muted"}`} />
      <span className="text-muted">{look ? look.text : "Checking service…"}</span>
    </span>
  );
}
