"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ERROR_TITLES, analyze, type ApiFailure } from "@/lib/api-client";
import { MODALITIES, type Modality, type PredictionResponse } from "@/lib/contract";
import { MODALITY_INFO, pct, signed } from "@/lib/text";
import { validateImageFile } from "@/lib/validate";
import { Dropzone } from "./dropzone";
import { EvidenceBanner } from "./evidence-banner";
import { ReportPanel } from "./report-panel";
import { ResultCard } from "./result-card";
import { Button, Eyebrow, Icon, type IconName } from "./ui";

type Phase =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "done"; data: PredictionResponse; file: File }
  | { kind: "error"; error: ApiFailure };

type HistoryItem = { id: string; at: Date; file: File; data: PredictionResponse };

const MODALITY_ICON: Record<Modality, IconName> = { ct: "lung", histology: "cells" };

export function Analyzer() {
  const [modality, setModality] = useState<Modality>("ct");
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const abortRef = useRef<AbortController | null>(null);
  const previewRef = useRef<string | null>(null);

  const setPreview = useCallback((url: string | null) => {
    if (previewRef.current) URL.revokeObjectURL(previewRef.current);
    previewRef.current = url;
    setPreviewUrl(url);
  }, []);

  useEffect(() => () => {
    abortRef.current?.abort();
    if (previewRef.current) URL.revokeObjectURL(previewRef.current);
  }, []);

  const onSelect = async (f: File) => {
    const found = await validateImageFile(f);
    setPhase({ kind: "idle" });
    if (found) {
      setProblem(found.message);
      setFile(null);
      setPreview(null);
      return;
    }
    setProblem(null);
    setFile(f);
    setPreview(URL.createObjectURL(f));
  };

  const onClear = () => {
    abortRef.current?.abort();
    setFile(null);
    setPreview(null);
    setProblem(null);
    setPhase({ kind: "idle" });
  };

  const onModality = (m: Modality) => {
    if (m === modality) return;
    abortRef.current?.abort();
    setModality(m);
    setPhase({ kind: "idle" });
  };

  const run = async (allowOod = false) => {
    if (!file) return;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setPhase({ kind: "loading" });
    try {
      const out = await analyze(modality, file, { signal: ctrl.signal, allowOod });
      if (ctrl.signal.aborted) return;
      if (out.ok) {
        setPhase({ kind: "done", data: out.data, file });
        setHistory((h) => [{ id: out.data.request_id, at: new Date(), file, data: out.data }, ...h].slice(0, 8));
      } else {
        setPhase({ kind: "error", error: out.error });
      }
    } catch {
      /* aborted by a newer action: nothing to show */
    }
  };

  const loading = phase.kind === "loading";

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] items-start gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
      <section aria-labelledby="analyze-heading" className="card p-5 sm:p-6">
        <Eyebrow>Step 1</Eyebrow>
        <h2 id="analyze-heading" className="mt-1 font-display text-3xl">New analysis</h2>

        <div role="radiogroup" aria-label="Image type" className="mt-5 grid grid-cols-2 gap-2">
          {MODALITIES.map((m) => {
            const active = m === modality;
            return (
              <button
                key={m}
                type="button"
                role="radio"
                aria-checked={active}
                disabled={loading}
                onClick={() => onModality(m)}
                className={`flex items-center gap-3 rounded-xl border px-3.5 py-3 text-left transition disabled:cursor-not-allowed ${active ? "border-accent bg-accent-soft text-accent" : "border-line bg-surface hover:border-accent/50"}`}
              >
                <Icon name={MODALITY_ICON[m]} className="size-6 shrink-0" />
                <span>
                  <span className="block text-sm font-semibold leading-tight">{MODALITY_INFO[m].name}</span>
                  <span className={`block text-xs ${active ? "opacity-80" : "text-muted"}`}>{MODALITY_INFO[m].blurb}</span>
                </span>
              </button>
            );
          })}
        </div>

        <div className="mt-4">
          <Dropzone fileName={file?.name ?? null} previewUrl={previewUrl} hint={MODALITY_INFO[modality].hint} problem={problem} disabled={loading} scanning={loading} onSelect={onSelect} onClear={onClear} />
        </div>

        <Button variant="primary" onClick={() => run()} disabled={!file || loading} className="mt-4 w-full">
          {loading ? "Analysing…" : "Analyse image"}
        </Button>
      </section>

      <section aria-labelledby="result-heading" aria-live="polite" aria-busy={loading} className="card p-5 sm:p-6">
        <h2 id="result-heading" className="sr-only">Result</h2>
        {phase.kind === "idle" && <EmptyState />}
        {phase.kind === "loading" && <LoadingState />}
        {phase.kind === "error" && (
          <ErrorState error={phase.error} modality={modality} onRetry={file ? () => run() : undefined} onOverride={file ? () => run(true) : undefined} />
        )}
        {phase.kind === "done" && (
          <div className="rise space-y-5">
            <ResultCard data={phase.data} />
            <ReportPanel key={phase.data.request_id} modality={phase.data.modality} file={phase.file} analysis={phase.data} />
          </div>
        )}
      </section>

      {history.length > 0 && (
        <section aria-labelledby="history-heading" className="card p-5 lg:col-span-2">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 id="history-heading" className="text-sm font-semibold">This session</h2>
            <p className="text-xs text-muted">Kept in this tab only; cleared on refresh.</p>
          </div>
          <ul className="mt-3 grid gap-2 sm:grid-cols-2">
            {history.map((h) => (
              <li key={h.id}>
                <button type="button" onClick={() => setPhase({ kind: "done", data: h.data, file: h.file })} className="flex w-full items-center justify-between gap-3 rounded-xl border border-line px-3 py-2 text-left text-sm transition hover:border-accent/60 hover:bg-surface-2">
                  <span className="flex min-w-0 items-center gap-2.5">
                    <Icon name={MODALITY_ICON[h.data.modality]} className="size-4 shrink-0 text-muted" />
                    <span className="min-w-0 truncate">
                      <span className="font-medium">{h.data.prediction.display_name}</span>
                      <span className="text-muted"> · {h.file.name}</span>
                    </span>
                  </span>
                  <span className="shrink-0 font-mono text-xs tabular-nums text-muted">{h.data.detector ? signed(h.data.detector.score) : pct(h.data.prediction.confidence)} · {h.at.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

const WILL_SHOW = [
  ["flag", "A flag, not a diagnosis", "CT: whether the detector flags the slice. Histology: the most likely class."],
  ["users", "When a human must look", "Low confidence or a bad input raises a review flag."],
  ["shield", "How little it is tested", "Every result carries its validation limits."],
] as const;

function EmptyState() {
  return (
    <div className="flex min-h-96 flex-col justify-center">
      <Eyebrow>Step 2</Eyebrow>
      <h2 className="mt-1 font-display text-3xl">Result appears here</h2>
      <ul className="mt-5 space-y-4">
        {WILL_SHOW.map(([icon, title, text]) => (
          <li key={title} className="flex gap-3.5">
            <span aria-hidden className="grid size-9 shrink-0 place-items-center rounded-xl border border-line bg-surface-2 text-accent"><Icon name={icon} className="size-[18px]" /></span>
            <span>
              <span className="block text-sm font-semibold">{title}</span>
              <span className="block text-sm leading-relaxed text-muted">{text}</span>
            </span>
          </li>
        ))}
      </ul>
      <div className="mt-6"><EvidenceBanner modalities={[]} /></div>
    </div>
  );
}

function LoadingState() {
  return (
    <div className="space-y-5" role="status" aria-label="Analysing image">
      <div className="skeleton h-3 w-32 rounded" />
      <div className="skeleton h-12 w-4/5 rounded-lg" />
      <div className="skeleton h-3 w-full rounded-full" />
      <div className="skeleton h-20 w-full rounded-xl" />
      <div className="skeleton h-11 w-full rounded-xl" />
    </div>
  );
}

function ErrorState({ error, modality, onRetry, onOverride }: { error: ApiFailure; modality: Modality; onRetry?: () => void; onOverride?: () => void }) {
  const notRightImage = error.code === "out_of_distribution" || error.code === "unsuitable_window";
  const wrongWindow = error.code === "unsuitable_window";
  return (
    <div role="alert" className="rise rounded-2xl border border-danger/40 bg-danger-soft p-5">
      <div className="flex items-start gap-3">
        <Icon name="alert" className="mt-0.5 size-6 shrink-0 text-danger" />
        <div>
          <p className="font-display text-2xl text-danger">{ERROR_TITLES[error.code]}</p>
          <p className="mt-2 text-sm leading-relaxed">{error.message}</p>
          {wrongWindow ? (
            <p className="mt-2 text-sm text-muted">
              Export the slice again with a lung window (about level −600, width 1500). The same slice in a mediastinal or wide window gets a different answer from this detector.
            </p>
          ) : notRightImage && (
            <p className="mt-2 text-sm text-muted">
              Check that you chose the right image type ({MODALITY_INFO[modality].name}) and that the file is the image itself, not a screenshot or photo of a screen.
            </p>
          )}
          {error.requestId && <p className="mt-3 font-mono text-xs text-muted">Request ID: {error.requestId}</p>}
          <div className="mt-4 flex flex-wrap gap-2">
            {onRetry && !notRightImage && <Button onClick={onRetry}>Try again</Button>}
            {notRightImage && onOverride && <Button onClick={onOverride}>Analyse anyway (research use only)</Button>}
          </div>
        </div>
      </div>
    </div>
  );
}
