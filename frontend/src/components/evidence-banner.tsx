import type { Modality } from "@/lib/contract";
import { CT_EVIDENCE_TEXT, HISTOLOGY_EVIDENCE_TEXT, bannerVariant } from "@/lib/evidence";
import { Disclosure, Icon } from "./ui";

/**
 * Validation-evidence notice. Always present, never dismissable. The headline is visible at all times and carries the meaning on its own;
 * the full numbers are one click away (text and icon, not colour alone). role=note keeps it out of live-region noise.
 */
export function EvidenceBanner({ modalities }: { modalities: readonly Modality[] }) {
  const v = bannerVariant(modalities);
  return (
    <aside role="note" aria-label="Validation evidence">
      <Disclosure
        tone="warn"
        title={
          <>
            <Icon name="shield" className="size-4 shrink-0" />
            <span className="leading-snug">{v === "histology" ? "Not validated outside its own dataset" : "Limited evidence: not validated for clinical use"}</span>
          </>
        }
        hint="the numbers"
      >
        <div className="space-y-2 text-warn">
          {v !== "histology" && <p>{CT_EVIDENCE_TEXT}</p>}
          {v !== "ct" && <p>{HISTOLOGY_EVIDENCE_TEXT}</p>}
        </div>
      </Disclosure>
    </aside>
  );
}

/** Replaces the green success box: neutral wording, no reassurance. */
export function NeutralNote({ children }: { children: React.ReactNode }) {
  return (
    <p className="flex gap-2.5 rounded-md border border-line bg-surface px-3.5 py-3 text-sm leading-relaxed">
      <Icon name="info" className="mt-0.5 size-4 shrink-0 text-muted" />
      <span>{children}</span>
    </p>
  );
}
