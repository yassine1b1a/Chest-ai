"use client";

import { useEffect, useRef, useState } from "react";
import { ERROR_TITLES, fetchReport, type ApiFailure } from "@/lib/api-client";
import type { Modality, PredictionResponse, ReportResponse } from "@/lib/contract";
import { Button, Eyebrow } from "./ui";

type State = { kind: "idle" } | { kind: "loading" } | { kind: "done"; data: ReportResponse } | { kind: "error"; error: ApiFailure };

/** On-demand written report for the analysed image. Explicit click, because a hosted language model receives the image. */
export function ReportPanel({ modality, file, analysis }: { modality: Modality; file: File; analysis: PredictionResponse }) {
  const [state, setState] = useState<State>({ kind: "idle" });
  const abortRef = useRef<AbortController | null>(null);
  useEffect(() => () => abortRef.current?.abort(), []);

  const run = async () => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setState({ kind: "loading" });
    try {
      const out = await fetchReport(modality, file, { signal: ctrl.signal, allowOod: analysis.input_check.status === "out_of_distribution" || analysis.input_check.window === "not_lung" });
      if (ctrl.signal.aborted) return;
      setState(out.ok ? { kind: "done", data: out.data } : { kind: "error", error: out.error });
    } catch {
      /* aborted by a newer action */
    }
  };

  return (
    <section aria-label="Written report" className="rounded-2xl border border-line p-4 text-sm">
      <div className="flex items-center justify-between gap-3">
        <div>
          <Eyebrow>Optional</Eyebrow>
          <h3 className="mt-0.5 font-semibold">Written report</h3>
        </div>
        {state.kind !== "loading" && (
          <Button onClick={run} icon="flag">{state.kind === "idle" ? "Generate report" : "Regenerate"}</Button>
        )}
      </div>

      {state.kind === "idle" && <p className="mt-2 text-xs leading-relaxed text-muted">A short, cautious note for a clinician. It repeats the classifier result and never replaces a diagnosis.</p>}
      {state.kind === "loading" && (
        <div role="status" aria-label="Writing report" className="mt-3 space-y-2">
          <div className="skeleton h-3 w-full rounded" />
          <div className="skeleton h-3 w-5/6 rounded" />
          <div className="skeleton h-3 w-2/3 rounded" />
        </div>
      )}
      {state.kind === "error" && (
        <p role="alert" className="mt-2 text-sm text-danger">
          {ERROR_TITLES[state.error.code]}. {state.error.message}
        </p>
      )}
      {state.kind === "done" && <ReportBody data={state.data} />}
    </section>
  );
}

export function ReportBody({ data }: { data: { report: ReportResponse["report"]; report_warnings: ReportResponse["report_warnings"] } }) {
  const { report } = data;
  const fallback = data.report_warnings.includes("report_fallback");
  return (
    <div className="mt-3 space-y-4">
      <p className="text-xs text-muted">
        {report.source === "medgemma" ? `Drafted by ${report.generator} from the image and the classifier result` : "Standard template built from the classifier result"}
        {fallback ? " (the language model's answer was unusable, so the template was used)" : ""}
      </p>
      <p className="font-display text-xl leading-snug">{report.summary}</p>
      <ReportList title="Observations" items={report.observations} />
      <ReportList title="Limitations" items={report.limitations} />
      <ReportList title="Suggested next steps" items={report.next_steps} />
    </div>
  );
}

function ReportList({ title, items }: { title: string; items: string[] }) {
  return (
    <div>
      <Eyebrow>{title}</Eyebrow>
      <ul className="mt-1.5 list-disc space-y-1 pl-5 leading-relaxed">
        {items.map((s) => (
          <li key={s}>{s}</li>
        ))}
      </ul>
    </div>
  );
}
