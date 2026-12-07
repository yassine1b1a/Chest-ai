"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ERROR_TITLES, analyzeCase, type ApiFailure } from "@/lib/api-client";
import type { AgentOpinion, CaseResponse, Modality } from "@/lib/contract";
import { AGREEMENT_TEXT, BOARD_REASON_TEXT, DETECTOR_NOT_PROBABILITY, MODALITY_INFO, pct, signed } from "@/lib/text";
import { validateImageFile } from "@/lib/validate";
import { CT_NORMAL_CAUTION, needsNormalCaution } from "@/lib/evidence";
import { Dropzone } from "./dropzone";
import { EvidenceBanner, NeutralNote } from "./evidence-banner";
import { ReportBody } from "./report-panel";
import { SubtypeHint } from "./subtype-hint";
import { Button, Chip, Disclosure, Eyebrow, Gauge, Icon, type IconName } from "./ui";

type Slot = { file: File | null; previewUrl: string | null; problem: string | null };
const EMPTY: Slot = { file: null, previewUrl: null, problem: null };
type Phase = { kind: "idle" } | { kind: "loading" } | { kind: "done"; data: CaseResponse } | { kind: "error"; error: ApiFailure };
const AGENT_TITLE = { radiology: "Radiology agent", pathology: "Pathology agent" } as const;
const AGENT_ICON: Record<Modality, IconName> = { ct: "lung", histology: "cells" };

/** Tumor board: a CT image, a histology image, or both. Specialist agents answer separately; the chair builds the consensus with fixed rules. */
export function Board() {
  const [slots, setSlots] = useState<Record<Modality, Slot>>({ ct: EMPTY, histology: EMPTY });
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [review, setReview] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const urlsRef = useRef<Record<Modality, string | null>>({ ct: null, histology: null });

  const setPreview = useCallback((m: Modality, url: string | null) => {
    const old = urlsRef.current[m];
    if (old) URL.revokeObjectURL(old);
    urlsRef.current[m] = url;
  }, []);
  useEffect(() => () => {
    abortRef.current?.abort();
    for (const u of Object.values(urlsRef.current)) if (u) URL.revokeObjectURL(u);
  }, []);

  const onSelect = (m: Modality) => async (f: File) => {
    const found = await validateImageFile(f);
    setPhase({ kind: "idle" });
    if (found) {
      setPreview(m, null);
      setSlots((s) => ({ ...s, [m]: { file: null, previewUrl: null, problem: found.message } }));
      return;
    }
    const url = URL.createObjectURL(f);
    setPreview(m, url);
    setSlots((s) => ({ ...s, [m]: { file: f, previewUrl: url, problem: null } }));
  };
  const onClear = (m: Modality) => () => {
    setPreview(m, null);
    setSlots((s) => ({ ...s, [m]: EMPTY }));
    setPhase({ kind: "idle" });
  };

  const run = async (allowOod = false) => {
    if (!slots.ct.file && !slots.histology.file) return;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setPhase({ kind: "loading" });
    try {
      const out = await analyzeCase({ ct: slots.ct.file, histology: slots.histology.file }, { signal: ctrl.signal, allowOod, review });
      if (ctrl.signal.aborted) return;
      setPhase(out.ok ? { kind: "done", data: out.data } : { kind: "error", error: out.error });
    } catch {
      /* aborted by a newer action */
    }
  };

  const loading = phase.kind === "loading";
  const has = Boolean(slots.ct.file || slots.histology.file);

  return (
    <div className="space-y-6">
      <section aria-labelledby="board-heading" className="card p-5 sm:p-6">
        <Eyebrow>Step 1</Eyebrow>
        <h2 id="board-heading" className="mt-1 font-display text-xl">Tumor board</h2>
        <p className="mt-2 max-w-2xl text-sm leading-relaxed text-muted">
          Add a CT image, a histology image, or both. Each agent reviews its own image, then the chair combines them with fixed rules. Disagreement is reported, never averaged away.
        </p>
        <div className="mt-5 grid grid-cols-[minmax(0,1fr)] gap-5 md:grid-cols-2">
          {(["ct", "histology"] as const).map((m) => (
            <div key={m}>
              <p className="mb-2 flex items-center gap-2 text-sm font-semibold">
                <Icon name={AGENT_ICON[m]} className="size-[18px] text-accent" />
                {AGENT_TITLE[m === "ct" ? "radiology" : "pathology"]}
                <span className="font-normal text-muted">· {MODALITY_INFO[m].name}</span>
              </p>
              <Dropzone fileName={slots[m].file?.name ?? null} previewUrl={slots[m].previewUrl} hint={MODALITY_INFO[m].hint} problem={slots[m].problem} disabled={loading} scanning={loading && Boolean(slots[m].file)} onSelect={onSelect(m)} onClear={onClear(m)} />
            </div>
          ))}
        </div>
        <label className={`mt-5 flex cursor-pointer items-start gap-3 rounded-md border p-3.5 text-sm transition ${review ? "border-accent bg-accent-soft" : "border-line hover:border-accent/50"}`}>
          <input type="checkbox" checked={review} disabled={loading} onChange={(e) => setReview(e.target.checked)} className="mt-1 size-4 accent-[var(--accent)]" />
          <span>
            <span className="font-semibold">Add AI reviewers (text only)</span>
            <span className="mt-0.5 block text-xs leading-relaxed text-muted">They read a text summary, never an image, and can only comment. Needs a language-model provider configured on the server.</span>
          </span>
        </label>
        <Button variant="primary" onClick={() => run()} disabled={!has || loading} className="mt-4 w-full">
          {loading ? "The board is meeting…" : "Convene the board"}
        </Button>
      </section>

      <section aria-label="Board result" aria-live="polite" aria-busy={loading} className="card p-5 sm:p-6">
        {phase.kind === "idle" && (
          <div className="space-y-5 py-4">
            <div>
              <Eyebrow>Step 2</Eyebrow>
              <h2 className="mt-1 font-display text-xl">The consensus appears here</h2>
              <p className="mt-2 max-w-xl text-sm leading-relaxed text-muted">The chair&apos;s verdict, each agent&apos;s opinion, quality checks and a written report.</p>
            </div>
            <EvidenceBanner modalities={[]} />
          </div>
        )}
        {phase.kind === "loading" && (
          <div role="status" aria-label="Board in session" className="space-y-4">
            <div className="skeleton h-3 w-40 rounded" />
            <div className="skeleton h-12 w-3/5 rounded-lg" />
            <div className="skeleton h-16 w-full rounded-md" />
            <div className="grid gap-3 md:grid-cols-2"><div className="skeleton h-32 rounded-md" /><div className="skeleton h-32 rounded-md" /></div>
          </div>
        )}
        {phase.kind === "error" && (
          <div role="alert" className="rise rounded-lg border border-danger/40 bg-danger-soft p-5">
            <div className="flex items-start gap-3">
              <Icon name="alert" className="mt-0.5 size-6 shrink-0 text-danger" />
              <div>
                <p className="font-display text-xl text-danger">{ERROR_TITLES[phase.error.code]}</p>
                <p className="mt-2 text-sm leading-relaxed">{phase.error.message}</p>
                {phase.error.requestId && <p className="mt-3 font-mono text-xs text-muted">Request ID: {phase.error.requestId}</p>}
              </div>
            </div>
          </div>
        )}
        {phase.kind === "done" && <CaseView data={phase.data} onOverride={() => run(true)} />}
      </section>
    </div>
  );
}

function CaseView({ data, onOverride }: { data: CaseResponse; onOverride: () => void }) {
  const k = data.consensus;
  const indeterminate = k.label === "indeterminate";
  const usable = data.opinions.filter((o) => o.status === "ok");
  const usedModalities: Modality[] = (usable.length ? usable : data.opinions).map((o) => o.modality);
  const ctNormal = usable.some((o) => o.analysis && needsNormalCaution(o.modality, o.analysis.prediction.label));
  const overridable = data.opinions.some((o) => o.status === "rejected" && (o.rejection?.code === "out_of_distribution" || o.rejection?.code === "unsuitable_window"));
  const [copied, setCopied] = useState(false);
  const json = JSON.stringify(data, null, 2);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(json);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable */
    }
  };
  const counts = { pass: 0, warn: 0, fail: 0 };
  for (const c of data.quality.checks) counts[c.status] += 1;

  return (
    <article aria-label="Tumor board result" className="rise space-y-5">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Eyebrow>Consensus</Eyebrow>
            <Chip tone={k.agreement === "discordant" ? "warn" : "neutral"} icon="users">{AGREEMENT_TEXT[k.agreement]}</Chip>
          </div>
          <h2 className={`mt-2 font-display text-3xl leading-tight ${indeterminate ? "text-warn" : ""}`}>{k.display_name}</h2>
        </div>
        {k.confidence !== null && !usedModalities.includes("ct") && (
          <div className="text-right">
            <p className="font-mono text-3xl font-semibold tabular-nums">{pct(k.confidence)}</p>
            <p className="text-xs text-muted">lowest agent confidence</p>
          </div>
        )}
      </header>

      {k.review_required ? (
        <div role="alert" className="rounded-lg border border-warn/40 bg-warn-soft p-4 text-sm text-warn">
          <p className="flex items-center gap-2 font-semibold"><Icon name="users" className="size-4" /> Human review required</p>
          <ul className="mt-2 list-disc space-y-0.5 pl-6">
            {k.review_reasons.map((r) => (
              <li key={r}>{BOARD_REASON_TEXT[r]}</li>
            ))}
          </ul>
        </div>
      ) : usedModalities.includes("ct") ? (
        <NeutralNote>
          No review flag was raised, but the CT detector has been tested on only two outside sources, with weak results on one, and its score is not a probability, so agreement is not confirmation. A clinician must review every case.
        </NeutralNote>
      ) : (
        <NeutralNote>
          {k.agreement === "single_source"
            ? "The single usable opinion is above the review thresholds, but there was no second modality to cross-check it. A clinician should still review every case."
            : "The agents agree and are above the review thresholds. A clinician should still review every case."}
        </NeutralNote>
      )}

      {ctNormal && (
        <p role="alert" className="flex gap-2.5 rounded-lg border border-warn/40 bg-warn-soft p-4 text-sm font-semibold leading-relaxed text-warn">
          <Icon name="alert" className="mt-0.5 size-4 shrink-0" />
          <span>{CT_NORMAL_CAUTION}</span>
        </p>
      )}

      <EvidenceBanner modalities={usedModalities} />

      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 md:grid-cols-2">
        {data.opinions.map((o) => (
          <AgentCard key={o.agent} opinion={o} />
        ))}
      </div>

      {overridable && <Button onClick={onOverride}>Analyse anyway (research use only)</Button>}

      <Disclosure title="Why the chair decided this" hint={`${k.rationale.length} points`}>
        <ul className="list-disc space-y-1 pl-5 leading-relaxed">
          {k.rationale.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      </Disclosure>

      <Disclosure
        title={<><Icon name="shield" className="size-4" /> Quality agent</>}
        hint={`${counts.pass} pass · ${counts.warn} warn · ${counts.fail} fail`}
        defaultOpen={counts.fail > 0}
      >
        <ul className="space-y-2">
          {data.quality.checks.map((c) => (
            <li key={c.name} className="flex gap-2.5">
              <span aria-label={c.status} className={`mt-0.5 w-11 shrink-0 text-[11px] font-bold tracking-wide ${c.status === "pass" ? "text-accent" : c.status === "warn" ? "text-warn" : "text-danger"}`}>
                {c.status === "pass" ? "PASS" : c.status === "warn" ? "WARN" : "FAIL"}
              </span>
              <span className="leading-relaxed">
                <span className="font-medium">{c.name}</span> <span className="text-muted">{c.detail}</span>
              </span>
            </li>
          ))}
        </ul>
      </Disclosure>

      {data.review && <ReviewPanel review={data.review} />}

      <Disclosure title="Case report" hint="written note" defaultOpen>
        <ReportBody data={data} />
      </Disclosure>

      <div className="flex flex-wrap gap-2">
        <Button onClick={copy} icon="copy">{copied ? "Copied" : "Copy JSON"}</Button>
      </div>
      <p className="text-xs leading-relaxed text-muted">{data.disclaimer}</p>
    </article>
  );
}

const REVIEW_TITLE = { auditor: "Auditor", skeptic: "Skeptic", chair: "Chair" } as const;
const SEVERITY = { info: ["INFO", "text-muted"], warn: ["WARN", "text-warn"], critical: ["CRITICAL", "text-danger"] } as const;
const REVIEW_STATUS_TEXT = {
  ok: "All three reviewers answered.",
  partial: "Some reviewers answered; the others were rejected by the safety checks or failed.",
  unavailable: "No reviewer produced an accepted answer.",
  not_configured: "No language-model provider is configured on this server, so nothing was sent and nobody reviewed.",
} as const;

/** Text-only language-model reviewers. Shown apart from the board result on purpose: they comment, they never decide. */
function ReviewPanel({ review: r }: { review: NonNullable<CaseResponse["review"]> }) {
  const asked = r.status !== "not_configured";
  return (
    <section aria-label="AI reviewers" className="rounded-lg border border-dashed border-line p-4 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="font-semibold">AI reviewers</h3>
        <Chip>text only · cannot change the result</Chip>
      </div>
      <p className="mt-2 text-xs leading-relaxed text-muted">
        {REVIEW_STATUS_TEXT[r.status]}{r.model ? ` Model: ${r.model}.` : ""}
        {asked && " They saw only the text below, no image. Their points are checked by software (numbers and fields must exist in the evidence; no new diagnoses; no treatment advice), but they are still language-model output: verify before relying on them."}
      </p>
      {r.agents.map((a) => (
        <div key={a.agent} className="mt-4">
          <Eyebrow>{REVIEW_TITLE[a.agent]}</Eyebrow>
          {a.status === "failed" ? (
            <p className="mt-1 text-muted">No accepted answer{a.note ? `: ${a.note}` : "."}</p>
          ) : (
            <>
              {a.summary && <p className="mt-1 leading-relaxed">{a.summary}</p>}
              {a.items.length === 0 && !a.summary && <p className="mt-1 text-muted">Answered, and raised no points: it found nothing to flag in the evidence.</p>}
              <ul className="mt-2 space-y-2">
                {a.items.map((it) => (
                  <li key={it.text} className="flex gap-2.5" title={`Based on: ${it.cites.join(", ")}`}>
                    <span className={`mt-0.5 w-14 shrink-0 text-[11px] font-bold tracking-wide ${SEVERITY[it.severity][1]}`}>{SEVERITY[it.severity][0]}</span>
                    <span className="leading-relaxed">
                      {it.text}
                    </span>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      ))}
      {asked && (
        <details className="mt-4 text-xs">
          <summary className="cursor-pointer text-muted">Exactly what was sent to the model</summary>
          <pre className="mt-2 max-h-64 overflow-auto rounded-lg bg-surface-2 p-3 font-mono">{JSON.stringify(r.sent_to_model, null, 2)}</pre>
        </details>
      )}
    </section>
  );
}

function AgentCard({ opinion: o }: { opinion: AgentOpinion }) {
  const rejected = o.status === "rejected" && o.rejection;
  return (
    <section aria-label={AGENT_TITLE[o.agent]} className={`rounded-lg border p-4 text-sm ${rejected ? "border-danger/40 bg-danger-soft" : "border-line bg-surface-2/50"}`}>
      <p className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.14em] text-muted">
        <Icon name={AGENT_ICON[o.modality]} className="size-4 text-accent" />
        {AGENT_TITLE[o.agent]} · {MODALITY_INFO[o.modality].name}
      </p>
      {rejected && o.rejection ? (
        <div className="mt-3">
          <p className="font-display text-xl text-danger">Image not usable</p>
          <p className="mt-1 leading-relaxed text-muted">{o.rejection.message}</p>
        </div>
      ) : o.analysis ? (
        <div className="mt-3 space-y-3">
          {o.analysis.detector ? (
            <div>
              <p className="font-display text-xl leading-tight">{o.analysis.prediction.display_name}</p>
              <p className="mt-0.5 font-mono tabular-nums text-muted">{signed(o.analysis.detector.score)} <span className="text-xs">vs {o.analysis.detector.threshold}</span></p>
              <div className="mt-3"><Gauge score={o.analysis.detector.score} threshold={o.analysis.detector.threshold} /></div>
              <p className="mt-2 text-xs text-muted">{DETECTOR_NOT_PROBABILITY}</p>
              {o.analysis.subtype !== null && <div className="mt-3"><SubtypeHint subtype={o.analysis.subtype} compact /></div>}
            </div>
          ) : (
            <>
              <div className="flex items-baseline justify-between gap-2">
                <p className="font-display text-xl leading-tight">{o.analysis.prediction.display_name}</p>
                <p className="font-mono tabular-nums text-muted">{pct(o.analysis.prediction.confidence)}</p>
              </div>
              <ul className="space-y-1.5">
                {o.analysis.prediction.probabilities.map((c, i) => (
                  <li key={c.label}>
                    <div className="flex justify-between text-xs">
                      <span className={i === 0 ? "font-medium" : "text-muted"}>{c.display_name}</span>
                      <span className="font-mono tabular-nums text-muted">{pct(c.probability)}</span>
                    </div>
                    <div role="meter" aria-label={c.display_name} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(c.probability * 100)} className="mt-0.5 h-1.5 overflow-hidden rounded-full bg-surface">
                      <div className={`h-full rounded-full ${i === 0 ? "bg-accent" : "bg-muted/45"}`} style={{ width: `${Math.max(c.probability * 100, 0.5)}%` }} />
                    </div>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      ) : null}
    </section>
  );
}
