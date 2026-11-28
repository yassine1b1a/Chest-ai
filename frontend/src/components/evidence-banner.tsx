import type { Modality } from "@/lib/contract";
import { CT_EVIDENCE_TEXT, HISTOLOGY_EVIDENCE_TEXT, bannerVariant } from "@/lib/evidence";

/** Non-dismissable validation-evidence notice. Text carries the meaning (not colour alone); role=note keeps it out of live-region noise. */
export function EvidenceBanner({ modalities }: { modalities: readonly Modality[] }) {
  const v = bannerVariant(modalities);
  return (
    <aside role="note" aria-label="Validation evidence" className="rounded-lg border border-warn/40 bg-warn-soft p-3 text-sm text-warn">
      <p className="font-semibold">{v === "histology" ? "Not validated outside its own dataset" : "Limited evidence: not validated for clinical use"}</p>
      {v !== "histology" && <p className="mt-1">{CT_EVIDENCE_TEXT}</p>}
      {v !== "ct" && <p className="mt-1">{HISTOLOGY_EVIDENCE_TEXT}</p>}
    </aside>
  );
}

/** Replaces the green success box: neutral wording, no reassurance. */
export function NeutralNote({ children }: { children: React.ReactNode }) {
  return <p className="rounded-lg border border-line bg-surface px-3 py-2 text-sm text-fg">{children}</p>;
}
