import { BackendStatusPill } from "@/components/backend-status";
import { Workspace } from "@/components/workspace";

export default function Home() {
  return (
    <>
      <header className="border-b border-line bg-surface">
        <div className="mx-auto flex w-full max-w-6xl items-center justify-between gap-4 px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <span aria-hidden className="grid size-9 place-items-center rounded-lg bg-accent text-accent-fg">
              <svg viewBox="0 0 24 24" className="size-5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 3v8m0 0c-1.5 1-3 1.5-4.5 1.5C5 12.5 3.5 14 3.5 17c0 2 1 3.5 3 3.5 2.5 0 5.5-2 5.5-6m0-3.5c1.5 1 3 1.5 4.5 1.5 2.5 0 4 1.5 4 4.5 0 2-1 3.5-3 3.5-2.5 0-5.5-2-5.5-6" />
              </svg>
            </span>
            <div>
              <h1 className="text-base font-semibold leading-tight">Chest AI</h1>
              <p className="text-xs text-muted">Lung CT &amp; histology analysis</p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <span className="hidden rounded-full border border-line px-2.5 py-1 text-xs text-muted sm:inline">Research prototype</span>
            <BackendStatusPill />
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6 sm:py-8">
        <Workspace />
      </main>

      <footer className="border-t border-line bg-surface">
        <p className="mx-auto w-full max-w-6xl px-4 py-4 text-xs leading-relaxed text-muted sm:px-6">
          Research prototype for decision support only. Not a medical device and not a diagnosis. Results must be reviewed by a qualified
          clinician. Uploaded images are analysed in memory and are not stored.
        </p>
      </footer>
    </>
  );
}
