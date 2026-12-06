"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ERROR_TITLES, analyzeCase, type ApiFailure } from "@/lib/api-client";
import type { AgentOpinion, CaseResponse, Modality } from "@/lib/contract";
import { AGREEMENT_TEXT, BOARD_REASON_TEXT, DETECTOR_NOT_PROBABILITY, MODALITY_INFO, detectorLine, pct } from "@/lib/text";
import { validateImageFile } from "@/lib/validate";
import { CT_NORMAL_CAUTION, needsNormalCaution } from "@/lib/evidence";
import { Dropzone } from "./dropzone";
import { EvidenceBanner, NeutralNote } from "./evidence-banner";
import { ReportBody } from "./report-panel";
import { SubtypeHint } from "./subtype-hint";

type Slot = { file: File | null; previewUrl: string | null; problem: string | null };
const EMPTY: Slot = { file: null, previewUrl: null, problem: null };
type Phase = { kind: "idle" } | { kind: "loading" } | { kind: "done"; data: CaseResponse } | { kind: "error"; error: ApiFailure };
const AGENT_TITLE = { radiology: "Radiology agent", pathology: "Pathology agent" } as const;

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
      <section aria-labelledby="board-heading" className="rounded-2xl border border-line bg-surface p-5">
        <h2 id="board-heading" className="text-lg font-semibold">Tumor board</h2>
        <p className="mt-1 text-sm text-muted">
          Add a CT image, a histology image, or both. Each specialist agent reviews its own image, then the chair combines them with fixed rules. Disagreement is reported, never averaged away.
        </p>
        <div className="mt-4 grid gap-4 md:grid-cols-2">
          {(["ct", "histology"] as const).map((m) => (
            <div key={m}>
              <p className="mb-2 text-sm font-medium">{AGENT_TITLE[m === "ct" ? "radiology" : "pathology"]} · {MODALITY_INFO[m].name}</p>
              <Dropzone fileName={slots[m].file?.name ?? null} previewUrl={slots[m].previewUrl} hint={MODALITY_INFO[m].hint} problem={slots[m].problem} disabled={loading} onSelect={onSelect(m)} onClear={onClear(m)} />
            </div>
          ))}
        </div>
        <label className="mt-4 flex items-start gap-2 text-sm">
          <input type="checkbox" checked={review} disabled={loading} onChange={(e) => setReview(e.target.checked)} className="mt-1" />
          <span>
            Add AI reviewers (text only)
            <span className="block text-xs text-muted">Language models read a text summary of the results, never an image. They can only comment; they cannot change the result. Needs a provider configured on the server.</span>
          </span>
        </label>
        <button type="button" onClick={() => run()} disabled={!has || loading} className="mt-4 w-full rounded-xl bg-accent px-4 py-3 text-sm font-semibold text-accent-fg transition-opacity disabled:cursor-not-allowed disabled:opacity-50">
          {loading ? "The board is meeting…" : "Convene the board"}
        </button>
      </section>

      <section aria-label="Board result" aria-live="polite" aria-busy={loading} className="rounded-2xl border border-line bg-surface p-5">
        {phase.kind === "idle" && (
          <div className="space-y-4 py-6">
            <p className="text-center text-sm text-muted">No case yet. The consensus, each agent&apos;s opinion, quality checks and a written report will appear here.</p>
            <EvidenceBanner modalities={[]} />
          </div>
        )}
        {phase.kind === "loading" && (
          <div role="status" aria-label="Board in session" className="space-y-3">
            <div className="skeleton h-8 w-72 rounded" />
            <div className="skeleton h-16 w-full rounded-lg" />
            <div className="skeleton h-24 w-full rounded-lg" />
          </div>
        )}
        {phase.kind === "error" && (
          <div role="alert" className="rounded-xl border border-danger/40 bg-danger-soft p-4">
            <p className="font-semibold text-danger">{ERROR_TITLES[phase.error.code]}</p>
            <p className="mt-1 text-sm">{phase.error.message}</p>
            {phase.error.requestId && <p className="mt-2 font-mono text-xs text-muted">Request ID: {phase.error.requestId}</p>}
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
  const overridable =data.opinions.some((o) => o.status === "rejected" && (o.rejection?.code === "out_of_distribution" || o.rejection?.code === "unsuitable_window"));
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

  return (
    <article aria-label="Tumor board result" className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-muted">Consensus · {AGREEMENT_TEXT[k.agreement]}</p>
          <h2 className={`mt-1 text-2xl font-semibold tracking-tight ${indeterminate ? "text-warn" : ""}`}>{k.display_name}</h2>
        </div>
        {k.confidence !== null && !usedModalities.includes("ct") && (
          <div className="text-right">
            <p className="text-3xl font-semibold tabular-nums">{pct(k.confidence)}</p>
            <p className="text-xs text-muted">lowest agent confidence</p>
          </div>
        )}
      </div>

      {k.review_required ? (
        <div role="alert" className="rounded-lg border border-warn/40 bg-warn-soft p-3 text-sm text-warn">
          <p className="font-semibold">Human review required</p>
          <ul className="mt-1 list-disc pl-5">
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
        <p className="rounded-lg bg-accent-soft px-3 py-2 text-sm text-accent">
          {k.agreement === "single_source"
            ? "The single usable opinion is above the review thresholds, but there was no second modality to cross-check it. A clinician should still review every case."
            : "The agents agree and are above the review thresholds. A clinician should still review every case."}
        </p>
      )}

      {ctNormal && (
        <p role="alert" className="rounded-lg border border-warn/40 bg-warn-soft p-3 text-sm font-semibold text-warn">{CT_NORMAL_CAUTION}</p>
      )}

      <EvidenceBanner modalities={usedModalities} />

      <ul className="list-disc space-y-0.5 pl-5 text-sm">
        {k.rationale.map((r) => (
          <li key={r}>{r}</li>
        ))}
      </ul>

      <div className="grid gap-4 md:grid-cols-2">
        {data.opinions.map((o) => (
          <AgentCard key={o.agent} opinion={o} />
        ))}
      </div>

      {overridable && (
        <button type="button" onClick={onOverride} className="rounded-lg border border-line px-3 py-1.5 text-sm font-medium hover:bg-surface-2">
          Analyse anyway (research use only)
        </button>
      )}

      <section aria-label="Quality review" className="rounded-lg border border-line p-3 text-sm">
        <h3 className="font-medium">Quality agent</h3>
        <ul className="mt-2 space-y-1.5">
          {data.quality.checks.map((c) => (
            <li key={c.name} className="flex gap-2">
              <span aria-label={c.status} className={`mt-0.5 shrink-0 text-xs font-semibold ${c.status === "pass" ? "text-accent" : c.status === "warn" ? "text-warn" : "text-danger"}`}>
                {c.status === "pass" ? "PASS" : c.status === "warn" ? "WARN" : "FAIL"}
              </span>
              <span>
                <span className="font-medium">{c.name}</span> <span className="text-muted">{c.detail}</span>
              </span>
            </li>
          ))}
        </ul>
      </section>

      {data.review && <ReviewPanel review={data.review} />}

      <section aria-label="Case report" className="rounded-lg border border-line p-3 text-sm">
        <h3 className="font-medium">Case report</h3>
        <ReportBody data={data} />
      </section>

      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={copy} className="rounded-lg border border-line px-3 py-1.5 text-sm font-medium hover:bg-surface-2">
          {copied ? "Copied" : "Copy JSON"}
        </button>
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
  return (
    <section aria-label="AI reviewers" className="rounded-lg border border-dashed border-line p-3 text-sm">
      <h3 className="font-medium">AI reviewers <span className="font-normal text-muted">(text only, cannot change the result)</span></h3>
      <p className="mt-1 text-xs text-muted">{REVIEW_STATUS_TEXT[r.status]}{r.model ? ` Model: ${r.model}.` : ""} They saw only the text below, no image. Their points are checked by software (numbers and fields must exist in the evidence; no new diagnoses; no treatment advice), but they are still language-model output: verify before relying on them.</p>
      {r.agents.map((a) => (
        <div key={a.agent} className="mt-3">
          <p className="text-xs font-medium uppercase tracking-wide text-muted">{REVIEW_TITLE[a.agent]}</p>
          {a.status === "failed" ? (
            <p className="mt-1 text-muted">No accepted answer{a.note ? `: ${a.note}` : "."}</p>
          ) : (
            <>
              {a.summary && <p className="mt-1">{a.summary}</p>}
              <ul className="mt-1 space-y-1.5">
                {a.items.map((it) => (
                  <li key={it.text} className="flex gap-2">
                    <span className={`mt-0.5 shrink-0 text-xs font-semibold ${SEVERITY[it.severity][1]}`}>{SEVERITY[it.severity][0]}</span>
                    <span>
                      {it.text} <span className="font-mono text-xs text-muted">[{it.cites.join(", ")}]</span>
                    </span>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      ))}
      {r.status !== "not_configured" && (
        <details className="mt-3 text-xs">
          <summary className="cursor-pointer text-muted">Exactly what was sent to the model</summary>
          <pre className="mt-2 max-h-64 overflow-auto rounded bg-surface-2 p-2">{JSON.stringify(r.sent_to_model, null, 2)}</pre>
        </details>
      )}
    </section>
  );
}

function AgentCard({ opinion: o }: { opinion: AgentOpinion }) {
  return (
    <section aria-label={AGENT_TITLE[o.agent]} className="rounded-lg border border-line p-3 text-sm">
      <p className="text-xs font-medium uppercase tracking-wide text-muted">{AGENT_TITLE[o.agent]} · {MODALITY_INFO[o.modality].name}</p>
      {o.status === "rejected" && o.rejection ? (
        <div className="mt-2">
          <p className="font-medium text-danger">Image not usable</p>
          <p className="mt-1 text-muted">{o.rejection.message}</p>
        </div>
      ) : o.analysis ? (
        <div className="mt-2 space-y-2">
          {o.analysis.detector ? (
            <div>
              <p className="text-lg font-semibold">{o.analysis.prediction.display_name}</p>
              <p className="tabular-nums text-muted">{detectorLine(o.analysis.detector)}</p>
              <p className="mt-1 text-xs text-muted">{DETECTOR_NOT_PROBABILITY}</p>
              {o.analysis.subtype !== null && <div className="mt-2"><SubtypeHint subtype={o.analysis.subtype} compact /></div>}
            </div>
          ) : (
            <div className="flex items-baseline justify-between gap-2">
              <p className="text-lg font-semibold">{o.analysis.prediction.display_name}</p>
              <p className="tabular-nums text-muted">{pct(o.analysis.prediction.confidence)}</p>
            </div>
          )}
          {!o.analysis.detector && <ul className="space-y-1">
            {o.analysis.prediction.probabilities.map((c, i) => (
              <li key={c.label}>
                <div className="flex justify-between text-xs">
                  <span className={i === 0 ? "font-medium" : "text-muted"}>{c.display_name}</span>
                  <span className="tabular-nums text-muted">{pct(c.probability)}</span>
                </div>
                <div role="meter" aria-label={c.display_name} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(c.probability * 100)} className="h-1.5 overflow-hidden rounded-full bg-surface-2">
                  <div className={`h-full rounded-full ${i === 0 ? "bg-accent" : "bg-muted/50"}`} style={{ width: `${Math.max(c.probability * 100, 0.5)}%` }} />
                </div>
              </li>
            ))}
          </ul>}
        </div>
      ) : null}
    </section>
  );
}
