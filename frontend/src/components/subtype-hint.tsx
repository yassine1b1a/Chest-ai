import type { Subtype } from "@/lib/contract";
import { ctSubtypeDetail } from "@/lib/evidence";
import { SUBTYPE_PROVISIONAL, SUBTYPE_TITLE, rankSubtype } from "@/lib/text";

/**
 * CT subtype hint: ranked names with relative bars, never numbers or a "confidence" (the head's probabilities are extreme and only
 * ever checked inside the Kaggle dataset). Rank is spelled out in text, so the order never relies on colour or bar length alone.
 */
export function SubtypeHint({ subtype, compact = false }: { subtype: Subtype; compact?: boolean }) {
  const ranked = rankSubtype(subtype);
  return (
    <section aria-label={SUBTYPE_TITLE} className={`rounded-lg border border-line bg-surface-2/40 ${compact ? "p-2.5" : "p-3"}`}>
      <div className="flex flex-wrap items-center gap-2">
        <h3 className={compact ? "text-xs font-medium" : "text-sm font-medium"}>{SUBTYPE_TITLE}</h3>
        {subtype.provisional && (
          <span className="rounded-full border border-warn/40 bg-warn-soft px-2 py-0.5 text-xs text-warn">{SUBTYPE_PROVISIONAL}</span>
        )}
      </div>
      <ol aria-label="Tumor types, ranked by the hint" className={`mt-2 ${compact ? "space-y-1" : "space-y-2"}`}>
        {ranked.map((r, i) => (
          <li key={r.label}>
            <div className={`flex items-baseline gap-2 ${compact ? "text-xs" : "text-sm"}`}>
              <span className="w-8 shrink-0 tabular-nums text-muted">{r.rank}</span>
              <span className={i === 0 ? "font-medium" : "text-muted"}>{r.name}</span>
            </div>
            <div aria-hidden="true" className={`mt-1 overflow-hidden rounded-full bg-surface-2 ${compact ? "h-1" : "h-1.5"}`}>
              <div className={`h-full rounded-full ${i === 0 ? "bg-accent" : "bg-muted/50"}`} style={{ width: `${r.bar * 100}%` }} />
            </div>
          </li>
        ))}
      </ol>
      <p className={`mt-2 leading-relaxed text-muted text-xs`}>{ctSubtypeDetail()}</p>
    </section>
  );
}
