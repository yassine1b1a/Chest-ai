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

type Phase =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "done"; data: PredictionResponse; file: File }
  | { kind: "error"; error: ApiFailure };

type HistoryItem = { id: string; at: Date; file: File; data: PredictionResponse };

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
    <div className="grid gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
      <section aria-labelledby="analyze-heading" className="rounded-2xl border border-line bg-surface p-5">
        <h2 id="analyze-heading" className="text-lg font-semibold">New analysis</h2>
        <p className="mt-1 text-sm text-muted">Choose the image type, add an image, and run the model.</p>

        <div role="radiogroup" aria-label="Image type" className="mt-4 grid grid-cols-2 gap-2 rounded-xl bg-surface-2 p-1">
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
                className={`rounded-lg border px-3 py-2 text-left transition-colors disabled:cursor-not-allowed ${active ? "border-accent bg-surface shadow-sm" : "border-line hover:bg-surface/60"}`}
              >
                <span className="block text-sm font-medium">{MODALITY_INFO[m].name}</span>
                <span className="block text-xs text-muted">{MODALITY_INFO[m].blurb}</span>
              </button>
            );
          })}
        </div>

        <div className="mt-4">
          <Dropzone fileName={file?.name ?? null} previewUrl={previewUrl} hint={MODALITY_INFO[modality].hint} problem={problem} disabled={loading} onSelect={onSelect} onClear={onClear} />
        </div>

        <button
          type="button"
          onClick={() => run()}
          disabled={!file || loading}
          className="mt-4 w-full rounded-xl bg-accent px-4 py-3 text-sm font-semibold text-accent-fg transition-opacity disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? "Analysing…" : "Analyse image"}
        </button>
      </section>

      <section aria-labelledby="result-heading" aria-live="polite" aria-busy={loading} className="rounded-2xl border border-line bg-surface p-5">
        <h2 id="result-heading" className="sr-only">Result</h2>
        {phase.kind === "idle" && <EmptyState />}
        {phase.kind === "loading" && <LoadingState />}
        {phase.kind === "error" && (
          <ErrorState error={phase.error} modality={modality} onRetry={file ? () => run() : undefined} onOverride={file ? () => run(true) : undefined} />
        )}
        {phase.kind === "done" && (
          <div className="space-y-5">
            <ResultCard data={phase.data} />
            <ReportPanel key={phase.data.request_id} modality={phase.data.modality} file={phase.file} analysis={phase.data} />
          </div>
        )}
      </section>

      {history.length > 0 && (
        <section aria-labelledby="history-heading" className="rounded-2xl border border-line bg-surface p-5 lg:col-span-2">
          <h2 id="history-heading" className="text-sm font-semibold">This session</h2>
          <p className="text-xs text-muted">Kept in this browser tab only. Cleared when you close or refresh the page.</p>
          <ul className="mt-3 divide-y divide-line">
            {history.map((h) => (
              <li key={h.id}>
                <button type="button" onClick={() => setPhase({ kind: "done", data: h.data, file: h.file })} className="flex w-full items-center justify-between gap-3 py-2 text-left text-sm hover:text-accent">
                  <span className="min-w-0 truncate">
                    <span className="font-medium">{h.data.prediction.display_name}</span>
                    <span className="text-muted"> · {MODALITY_INFO[h.data.modality].name} · {h.file.name}</span>
                  </span>
                  <span className="shrink-0 tabular-nums text-muted">{h.data.detector ? `score ${signed(h.data.detector.score)}` : pct(h.data.prediction.confidence)} · {h.at.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

function EmptyState() {
  return (
    <div className="grid min-h-80 place-items-center text-center">
      <div className="max-w-sm">
        <p className="text-base font-medium">No result yet</p>
        <p className="mt-2 text-sm leading-relaxed text-muted">
          You&apos;ll see the result (for CT, the raw detector score against its flag threshold; for histology, calibrated class probabilities) and a flag when the result should go to a human reviewer.
        </p>
        <div className="mt-4 text-left"><EvidenceBanner modalities={[]} /></div>
        <p className="mt-4 text-xs leading-relaxed text-muted">Treat every output as a research aid.</p>
      </div>
    </div>
  );
}

function LoadingState() {
  return (
    <div className="space-y-4" role="status" aria-label="Analysing image">
      <div className="skeleton h-4 w-40 rounded" />
      <div className="skeleton h-9 w-64 rounded" />
      <div className="skeleton h-14 w-full rounded-lg" />
      {[0, 1, 2].map((i) => (
        <div key={i} className="space-y-1.5">
          <div className="skeleton h-3 w-32 rounded" />
          <div className="skeleton h-2 w-full rounded-full" />
        </div>
      ))}
    </div>
  );
}

function ErrorState({ error, modality, onRetry, onOverride }: { error: ApiFailure; modality: Modality; onRetry?: () => void; onOverride?: () => void }) {
  const notRightImage = error.code === "out_of_distribution" || error.code === "unsuitable_window";
  const wrongWindow = error.code === "unsuitable_window";
  return (
    <div role="alert" className="rounded-xl border border-danger/40 bg-danger-soft p-4">
      <p className="font-semibold text-danger">{ERROR_TITLES[error.code]}</p>
      <p className="mt-1 text-sm">{error.message}</p>
      {wrongWindow ? (
        <p className="mt-2 text-sm text-muted">
          Export the slice again with a lung window (about level −600, width 1500). The same slice in a mediastinal or wide window gets a different answer from this detector.
        </p>
      ) : notRightImage && (
        <p className="mt-2 text-sm text-muted">
          Check that you chose the right image type ({MODALITY_INFO[modality].name}) and that the file is the image itself, not a screenshot or photo of a screen.
        </p>
      )}
      {error.requestId && <p className="mt-2 font-mono text-xs text-muted">Request ID: {error.requestId}</p>}
      <div className="mt-3 flex flex-wrap gap-2">
        {onRetry && !notRightImage && (
          <button type="button" onClick={onRetry} className="rounded-lg border border-danger/40 px-3 py-1.5 text-sm font-medium hover:bg-surface/50">
            Try again
          </button>
        )}
        {notRightImage && onOverride && (
          <button type="button" onClick={onOverride} className="rounded-lg border border-danger/40 px-3 py-1.5 text-sm font-medium hover:bg-surface/50">
            Analyse anyway (research use only)
          </button>
        )}
      </div>
    </div>
  );
}


