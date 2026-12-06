"use client";

import { useState } from "react";
import type { PredictionResponse } from "@/lib/contract";
import { CT_NORMAL_CAUTION, needsNormalCaution } from "@/lib/evidence";
import { EvidenceBanner, NeutralNote } from "./evidence-banner";
import { SubtypeHint } from "./subtype-hint";
import { DETECTOR_NOT_PROBABILITY, MODALITY_INFO, REVIEW_TEXT, WARNING_TEXT, detectorLine, pct, shortHash } from "@/lib/text";

export function ResultCard({ data }: { data: PredictionResponse }) {
  const { prediction: p, model } = data;
  const [copied, setCopied] = useState(false);
  const json = JSON.stringify(data, null, 2);
  const det = data.detector; // present for CT: a raw score, never a probability
  const unreliable = data.input_check.status === "out_of_distribution" || data.input_check.window === "not_lung"; // shown only after an explicit override

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(json);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable: the download button still works */
    }
  };
  const download = () => {
    const url = URL.createObjectURL(new Blob([json], { type: "application/json" }));
    const a = Object.assign(document.createElement("a"), { href: url, download: `chest-ai-${data.modality}-${data.request_id.slice(0, 8)}.json` });
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <article aria-label="Analysis result" className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-muted">
            {MODALITY_INFO[data.modality].name} · {unreliable ? "unreliable output (input check failed)" : det ? "detector result" : "most likely class"}
          </p>
          <h2 className={`mt-1 text-2xl font-semibold tracking-tight ${unreliable ? "text-muted line-through decoration-warn/60" : ""}`}>{p.display_name}</h2>
        </div>
        {det ? (
          <div className="text-right">
            <p className={`text-xl font-semibold tabular-nums ${unreliable ? "text-muted line-through decoration-warn/60" : ""}`}>{detectorLine(det)}</p>
            <p className="max-w-xs text-xs text-muted">{unreliable ? "not meaningful for this image" : DETECTOR_NOT_PROBABILITY}</p>
          </div>
        ) : (
          <div className="text-right">
            <p className={`text-3xl font-semibold tabular-nums ${unreliable ? "text-muted line-through decoration-warn/60" : ""}`}>{pct(p.confidence)}</p>
            <p className="text-xs text-muted">
              {unreliable ? "not meaningful for this image" : model.calibrated ? "calibrated confidence" : "uncalibrated confidence"}
            </p>
          </div>
        )}
      </div>

      {data.subtype !== null && <SubtypeHint subtype={data.subtype} />}

      {data.review_recommended ? (
        <div role="alert" className="rounded-lg border border-warn/40 bg-warn-soft p-3 text-sm text-warn">
          <p className="font-semibold">Human review recommended</p>
          <ul className="mt-1 list-disc pl-5">
            {data.review_reasons.map((r) => (
              <li key={r}>{REVIEW_TEXT[r]}</li>
            ))}
          </ul>
        </div>
      ) : data.modality === "ct" ? (
        <NeutralNote>No review flag was raised, but a detector score is not a measure of correctness, and this model has been tested on only two outside sources, with weak results on one. A clinician must review every result.</NeutralNote>
      ) : (
        <p className="rounded-lg bg-accent-soft px-3 py-2 text-sm text-accent">
          Confidence and class separation are above the review thresholds. A clinician should still review every result.
        </p>
      )}

      {needsNormalCaution(data.modality, p.label) && (
        <p role="alert" className="rounded-lg border border-warn/40 bg-warn-soft p-3 text-sm font-semibold text-warn">{CT_NORMAL_CAUTION}</p>
      )}

      <EvidenceBanner modalities={[data.modality]} />

      {data.warnings.length > 0 && (
        <ul className="space-y-1 text-sm text-warn">
          {data.warnings.map((w) => (
            <li key={w}>⚠ {WARNING_TEXT[w]}</li>
          ))}
        </ul>
      )}

      {!det && (
        <section aria-label="Class probabilities">
          <h3 className="mb-2 text-sm font-medium">Class probabilities</h3>
          <ul className="space-y-2">
            {p.probabilities.map((c, i) => (
              <li key={c.label}>
                <div className="mb-1 flex justify-between text-sm">
                  <span className={i === 0 ? "font-medium" : "text-muted"}>{c.display_name}</span>
                  <span className="tabular-nums text-muted">{pct(c.probability)}</span>
                </div>
                <div role="meter" aria-label={c.display_name} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(c.probability * 100)} className="h-2 overflow-hidden rounded-full bg-surface-2">
                  <div className={`h-full rounded-full transition-[width] duration-500 ${i === 0 ? "bg-accent" : "bg-muted/50"}`} style={{ width: `${Math.max(c.probability * 100, 0.5)}%` }} />
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}

      <details className="rounded-lg border border-line text-sm">
        <summary className="cursor-pointer select-none px-3 py-2 font-medium">Technical details</summary>
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 border-t border-line px-3 py-3 text-xs">
          <dt className="text-muted">Model</dt><dd className="font-mono">{model.name}</dd>
          <dt className="text-muted">Weights version</dt><dd className="font-mono">{model.version}</dd>
          {det ? (
            <>
              <dt className="text-muted">Detector score</dt><dd className="font-mono">{det.score.toFixed(3)} (threshold {det.threshold}, uncalibrated; not a probability)</dd>
            </>
          ) : (
            <>
              <dt className="text-muted">Temperature</dt><dd className="font-mono">{model.temperature.toFixed(3)}</dd>
            </>
          )}
          {data.subtype && (
            <>
              <dt className="text-muted">Subtype head</dt>
              <dd className="font-mono">
                validation: in-dataset only · provisional: {data.subtype.provisional ? "yes" : "no"} · temperature {data.subtype.temperature.toFixed(3)}
              </dd>
            </>
          )}
          <dt className="text-muted">Calibration</dt><dd className="font-mono">{model.calibrated ? "calibrated" : "uncalibrated"}</dd>
          <dt className="text-muted">Image</dt><dd className="font-mono">{data.image.width}×{data.image.height}px · {shortHash(data.image.sha256)}</dd>
          <dt className="text-muted">Input check</dt>
          <dd className="font-mono">
            {data.input_check.status === "unchecked"
              ? "not run"
              : `${data.input_check.status === "in_distribution" ? "passed" : "FAILED"} · distance ${data.input_check.score} (limit ${data.input_check.threshold})`}
          </dd>
          <dt className="text-muted">Latency</dt><dd className="font-mono">{data.latency_ms.toFixed(0)} ms</dd>
          <dt className="text-muted">Request ID</dt><dd className="break-all font-mono">{data.request_id}</dd>
          <dt className="text-muted">Schema</dt><dd className="font-mono">v{data.schema_version}</dd>
        </dl>
      </details>

      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={copy} className="rounded-lg border border-line px-3 py-1.5 text-sm font-medium hover:bg-surface-2">
          {copied ? "Copied" : "Copy JSON"}
        </button>
        <button type="button" onClick={download} className="rounded-lg border border-line px-3 py-1.5 text-sm font-medium hover:bg-surface-2">
          Download JSON
        </button>
      </div>

      <p className="text-xs leading-relaxed text-muted">{data.disclaimer}</p>
    </article>
  );
}

