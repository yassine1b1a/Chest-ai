"use client";

import { useState } from "react";
import type { PredictionResponse } from "@/lib/contract";
import { CT_NORMAL_CAUTION, needsNormalCaution } from "@/lib/evidence";
import { EvidenceBanner, NeutralNote } from "./evidence-banner";
import { SubtypeHint } from "./subtype-hint";
import { Button, Chip, Disclosure, Eyebrow, Gauge, Icon } from "./ui";
import { DETECTOR_NOT_PROBABILITY, MODALITY_INFO, REVIEW_TEXT, WARNING_TEXT, pct, shortHash, signed } from "@/lib/text";

export function ResultCard({ data }: { data: PredictionResponse }) {
  const { prediction: p, model } = data;
  const [copied, setCopied] = useState(false);
  const json = JSON.stringify(data, null, 2);
  const det = data.detector; // present for CT: a raw score, never a probability
  const unreliable = data.input_check.status === "out_of_distribution" || data.input_check.window === "not_lung"; // shown only after an explicit override
  const flagged = p.label !== "normal";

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
      <header>
        <div className="flex flex-wrap items-center gap-2">
          <Eyebrow>{MODALITY_INFO[data.modality].name} · {det ? "detector result" : "most likely class"}</Eyebrow>
          {unreliable ? <Chip tone="danger" icon="alert">Unreliable output</Chip> : flagged ? <Chip tone="warn" icon="flag">Flagged</Chip> : <Chip icon="info">Not flagged</Chip>}
        </div>
        <h2 className={`mt-2 font-display text-4xl leading-tight sm:text-[2.6rem] ${unreliable ? "text-muted line-through decoration-danger/60" : ""}`}>{p.display_name}</h2>
      </header>

      {det ? (
        <section aria-label="Detector score" className="rounded-2xl border border-line bg-surface-2/60 p-4">
          <div className="mb-4 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
            <p className={`font-mono text-2xl font-semibold tabular-nums ${unreliable ? "text-muted line-through" : ""}`}>{signed(det.score)}</p>
            <p className="text-xs text-muted">{unreliable ? "not meaningful for this image" : DETECTOR_NOT_PROBABILITY}</p>
          </div>
          <Gauge score={det.score} threshold={det.threshold} unreliable={unreliable} />
        </section>
      ) : (
        <section aria-label="Class probabilities" className="rounded-2xl border border-line bg-surface-2/60 p-4">
          <div className="mb-3 flex items-baseline justify-between gap-3">
            <p className={`font-mono text-3xl font-semibold tabular-nums ${unreliable ? "text-muted line-through" : ""}`}>{pct(p.confidence)}</p>
            <p className="text-xs text-muted">{unreliable ? "not meaningful for this image" : model.calibrated ? "calibrated confidence" : "uncalibrated confidence"}</p>
          </div>
          <ul className="space-y-2.5">
            {p.probabilities.map((c, i) => (
              <li key={c.label}>
                <div className="mb-1 flex justify-between text-sm">
                  <span className={i === 0 ? "font-medium" : "text-muted"}>{c.display_name}</span>
                  <span className="font-mono tabular-nums text-muted">{pct(c.probability)}</span>
                </div>
                <div role="meter" aria-label={c.display_name} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(c.probability * 100)} className="h-2 overflow-hidden rounded-full bg-surface">
                  <div className={`h-full rounded-full transition-[width] duration-700 ${i === 0 ? "bg-accent" : "bg-muted/45"}`} style={{ width: `${Math.max(c.probability * 100, 0.5)}%` }} />
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}

      <div className="flex flex-wrap gap-2" aria-label="Input checks">
        {data.input_check.status === "in_distribution" && <Chip tone="accent" icon="check">Input check passed</Chip>}
        {data.input_check.status === "out_of_distribution" && <Chip tone="danger" icon="alert">Input check failed</Chip>}
        {data.input_check.status === "unchecked" && <Chip tone="warn" icon="alert">Input not checked</Chip>}
        {data.input_check.window === "lung" && <Chip tone="accent" icon="check">Lung window</Chip>}
        {data.input_check.window === "not_lung" && <Chip tone="danger" icon="alert">Not a lung window</Chip>}
      </div>

      {data.subtype !== null && <SubtypeHint subtype={data.subtype} />}

      {data.review_recommended ? (
        <div role="alert" className="rounded-2xl border border-warn/40 bg-warn-soft p-4 text-sm text-warn">
          <p className="flex items-center gap-2 font-semibold"><Icon name="users" className="size-4" /> Human review recommended</p>
          <ul className="mt-2 list-disc space-y-0.5 pl-6">
            {data.review_reasons.map((r) => (
              <li key={r}>{REVIEW_TEXT[r]}</li>
            ))}
          </ul>
        </div>
      ) : data.modality === "ct" ? (
        <NeutralNote>No review flag was raised, but a detector score is not a measure of correctness, and this model has been tested on only two outside sources, with weak results on one. A clinician must review every result.</NeutralNote>
      ) : (
        <NeutralNote>Confidence and class separation are above the review thresholds. A clinician should still review every result.</NeutralNote>
      )}

      {needsNormalCaution(data.modality, p.label) && (
        <p role="alert" className="flex gap-2.5 rounded-2xl border border-warn/40 bg-warn-soft p-4 text-sm font-semibold leading-relaxed text-warn">
          <Icon name="alert" className="mt-0.5 size-4 shrink-0" />
          <span>{CT_NORMAL_CAUTION}</span>
        </p>
      )}

      <EvidenceBanner modalities={[data.modality]} />

      {data.warnings.length > 0 && (
        <ul className="space-y-1 text-sm text-warn">
          {data.warnings.map((w) => (
            <li key={w} className="flex gap-2"><Icon name="alert" className="mt-0.5 size-4 shrink-0" />{WARNING_TEXT[w]}</li>
          ))}
        </ul>
      )}

      <Disclosure title="Technical details" hint={`v${data.schema_version}`}>
        <dl className="grid grid-cols-[auto_1fr] gap-x-5 gap-y-1.5 text-xs">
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
          {data.input_check.window !== "unchecked" && (
            <>
              <dt className="text-muted">CT window</dt>
              <dd className="font-mono">{data.input_check.window === "lung" ? "lung window" : "NOT a lung window"} · probability {data.input_check.window_probability} (limit {data.input_check.window_threshold})</dd>
            </>
          )}
          <dt className="text-muted">Latency</dt><dd className="font-mono">{data.latency_ms.toFixed(0)} ms</dd>
          <dt className="text-muted">Request ID</dt><dd className="break-all font-mono">{data.request_id}</dd>
          <dt className="text-muted">Schema</dt><dd className="font-mono">v{data.schema_version}</dd>
        </dl>
      </Disclosure>

      <div className="flex flex-wrap gap-2">
        <Button onClick={copy} icon="copy">{copied ? "Copied" : "Copy JSON"}</Button>
        <Button onClick={download} icon="download">Download JSON</Button>
      </div>

      <p className="text-xs leading-relaxed text-muted">{data.disclaimer}</p>
    </article>
  );
}
