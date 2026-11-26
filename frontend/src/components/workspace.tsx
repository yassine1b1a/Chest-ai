"use client";

import { useState } from "react";
import { Analyzer } from "./analyzer";
import { Board } from "./board";

const VIEWS = [
  { id: "single", label: "Single image", blurb: "One image, one model" },
  { id: "board", label: "Tumor board", blurb: "CT + histology, consensus" },
] as const;

/** Both views stay mounted so switching tabs never loses an in-progress analysis. */
export function Workspace() {
  const [view, setView] = useState<(typeof VIEWS)[number]["id"]>("single");
  return (
    <div className="space-y-6">
      <div role="tablist" aria-label="Mode" className="inline-flex rounded-xl bg-surface-2 p-1">
        {VIEWS.map((v) => (
          <button
            key={v.id}
            type="button"
            role="tab"
            id={`tab-${v.id}`}
            aria-selected={view === v.id}
            aria-controls={`panel-${v.id}`}
            onClick={() => setView(v.id)}
            className={`rounded-lg px-4 py-2 text-left text-sm transition-colors ${view === v.id ? "bg-surface font-semibold shadow-sm" : "text-muted hover:text-fg"}`}
          >
            {v.label}
            <span className="hidden text-xs font-normal text-muted sm:block">{v.blurb}</span>
          </button>
        ))}
      </div>
      <div role="tabpanel" id="panel-single" aria-labelledby="tab-single" hidden={view !== "single"}>
        <Analyzer />
      </div>
      <div role="tabpanel" id="panel-board" aria-labelledby="tab-board" hidden={view !== "board"}>
        <Board />
      </div>
    </div>
  );
}
