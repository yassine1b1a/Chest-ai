import type { Subtype } from "@/lib/contract";
import { ctSubtypeDetail } from "@/lib/evidence";
import { SUBTYPE_PROVISIONAL, SUBTYPE_TITLE, rankSubtype } from "@/lib/text";
import { Chip, Disclosure } from "./ui";

/**
 * CT subtype hint: ranked names with relative bars, never numbers or a "confidence" (the head's probabilities are extreme and only
 * ever checked inside the Kaggle dataset). Rank is spelled out in text, so the order never relies on colour or bar length alone.
 */
export function SubtypeHint({ subtype, compact = false }: { subtype: Subtype; compact?: boolean }) {
  const ranked = rankSubtype(subtype);
  return (
    <section aria-label={SUBTYPE_TITLE} className={`rounded-2xl border border-line bg-surface-2/60 ${compact ? "p-3" : "p-4"}`}>
      <div className="flex flex-wrap items-center gap-2">
        <h3 className={compact ? "text-xs font-semibold" : "text-sm font-semibold"}>{SUBTYPE_TITLE}</h3>
        {subtype.provisional && <Chip tone="warn">{SUBTYPE_PROVISIONAL}</Chip>}
      </div>
      <ol aria-label="Tumor types, ranked by the hint" className={`mt-3 ${compact ? "space-y-1.5" : "space-y-2.5"}`}>
        {ranked.map((r, i) => (
          <li key={r.label}>
            <div className={`flex items-baseline gap-2 ${compact ? "text-xs" : "text-sm"}`}>
              <span className="w-8 shrink-0 font-mono tabular-nums text-muted">{r.rank}</span>
              <span className={i === 0 ? "font-medium" : "text-muted"}>{r.name}</span>
            </div>
            <div aria-hidden="true" className={`mt-1 overflow-hidden rounded-full bg-surface ${compact ? "h-1" : "h-1.5"}`}>
              <div className={`h-full rounded-full ${i === 0 ? "bg-accent" : "bg-muted/45"}`} style={{ width: `${r.bar * 100}%` }} />
            </div>
          </li>
        ))}
      </ol>
      {!compact && <div className="mt-3"><Disclosure title="How far to trust this hint"><p className="text-xs leading-relaxed text-muted">{ctSubtypeDetail()}</p></Disclosure></div>}
      {compact && <p className="mt-2 text-xs leading-relaxed text-muted">Not validated; histology gives the type.</p>}
    </section>
  );
}
