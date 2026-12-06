import { BackendStatusPill } from "@/components/backend-status";
import { ThemeToggle } from "@/components/theme-toggle";
import { Icon } from "@/components/ui";
import { Workspace } from "@/components/workspace";

const STEPS = ["Add an image", "Run the analysis", "Review the flags"] as const;

export default function Home() {
  return (
    <>
      <header className="sticky top-0 z-20 border-b border-line/80 bg-bg/80 backdrop-blur-md">
        <div className="mx-auto flex w-full max-w-6xl items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <span aria-hidden className="grid size-10 place-items-center rounded-xl bg-accent text-accent-fg shadow-[0_8px_20px_-10px_var(--accent)]">
              <Icon name="lung" className="size-6" />
            </span>
            <div className="leading-tight">
              <p className="text-[15px] font-semibold tracking-tight">Chest AI</p>
              <p className="text-xs text-muted">Lung CT &amp; histology</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <BackendStatusPill />
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 pb-14 pt-10 sm:px-6 sm:pt-14">
        <section aria-labelledby="hero" className="mb-10 max-w-3xl">
          <p className="mb-4 inline-flex items-center gap-2 rounded-full border border-warn/35 bg-warn-soft px-3 py-1 text-xs font-semibold text-warn">
            <Icon name="alert" className="size-3.5" /> Research prototype, not a medical device
          </p>
          <h1 id="hero" className="font-display text-5xl leading-[1.05] sm:text-6xl">
            A careful second look <span className="text-accent">at the chest.</span>
          </h1>
          <p className="mt-4 max-w-xl text-base leading-relaxed text-muted">
            Flags images for a human to review. It never diagnoses, and every result says how little it has been tested.
          </p>
          <ol className="mt-6 flex flex-wrap gap-x-6 gap-y-2 text-sm text-muted">
            {STEPS.map((s, i) => (
              <li key={s} className="flex items-center gap-2">
                <span className="grid size-6 place-items-center rounded-full border border-line bg-surface text-xs font-semibold text-fg">{i + 1}</span>
                {s}
              </li>
            ))}
          </ol>
        </section>

        <Workspace />
      </main>

      <footer className="border-t border-line/80">
        <p className="mx-auto w-full max-w-6xl px-4 py-5 text-xs leading-relaxed text-muted sm:px-6">
          Research prototype for decision support only. Not a medical device and not a diagnosis. Results must be reviewed by a qualified
          clinician. Uploaded images are analysed in memory and are not stored.
        </p>
      </footer>
    </>
  );
}
