"use client";

import { useState } from "react";
import { Analyzer } from "./analyzer";
import { Board } from "./board";
import { Icon, type IconName } from "./ui";

const VIEWS: { id: "single" | "board"; label: string; blurb: string; icon: IconName }[] = [
  { id: "single", label: "Single image", blurb: "One image, one model", icon: "lung" },
  { id: "board", label: "Tumor board", blurb: "CT + histology, consensus", icon: "users" },
];

/** Both views stay mounted so switching tabs never loses an in-progress analysis. */
export function Workspace() {
  const [view, setView] = useState<(typeof VIEWS)[number]["id"]>("single");
  return (
    <div className="space-y-6">
      <div role="tablist" aria-label="Mode" className="inline-flex gap-1 rounded-2xl border border-line bg-surface p-1 shadow-[var(--shadow)]">
        {VIEWS.map((v) => {
          const on = view === v.id;
          return (
            <button
              key={v.id}
              type="button"
              role="tab"
              id={`tab-${v.id}`}
              aria-selected={on}
              aria-controls={`panel-${v.id}`}
              onClick={() => setView(v.id)}
              className={`flex items-center gap-2.5 rounded-xl px-4 py-2.5 text-left text-sm transition ${on ? "bg-accent text-accent-fg shadow-[0_6px_16px_-8px_var(--accent)]" : "text-muted hover:text-fg"}`}
            >
              <Icon name={v.icon} className="size-[18px]" />
              <span>
                <span className="block font-semibold leading-tight">{v.label}</span>
                <span className={`hidden text-[11px] font-normal sm:block ${on ? "opacity-80" : ""}`}>{v.blurb}</span>
              </span>
            </button>
          );
        })}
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
