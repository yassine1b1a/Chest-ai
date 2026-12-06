import Link from "next/link";
import { BackendStatusPill } from "@/components/backend-status";
import { ThemeToggle } from "@/components/theme-toggle";
import { Icon, Logo } from "@/components/ui";
import { Workspace } from "@/components/workspace";

const STEPS = [
  ["01", "Add an image", "A CT slice or an H&E patch"],
  ["02", "Run the analysis", "Detector or classifier, with input checks"],
  ["03", "Review the flags", "Every result lists its limits"],
] as const;

export default function Home() {
  return (
    <>
      <div className="border-b border-warn/25 bg-warn-soft">
        <p className="mx-auto flex w-full max-w-6xl items-center gap-2 px-4 py-1.5 text-xs text-warn sm:px-6">
          <Icon name="alert" className="size-3.5 shrink-0" />
          <span><strong className="font-semibold">Research prototype, not a medical device.</strong> Results flag images for human review and are never a diagnosis.</span>
        </p>
      </div>

      <header className="sticky top-0 z-20 border-b border-line bg-surface/90 backdrop-blur">
        <div className="mx-auto flex w-full max-w-6xl items-center justify-between gap-4 px-4 py-2.5 sm:px-6">
          <Link href="/" className="flex items-center gap-3" aria-label="Chest AI home">
            <Logo className="size-9 shrink-0" />
            <span className="leading-none">
              <span className="block text-base font-semibold tracking-tight">Chest<span className="text-accent">AI</span></span>
              <span className="mt-1 hidden font-mono sm:block text-[10px] uppercase tracking-[0.14em] text-muted">Imaging review workbench</span>
            </span>
          </Link>
          <div className="flex items-center gap-2">
            <BackendStatusPill />
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 pb-14 pt-8 sm:px-6 sm:pt-10">
        <section aria-labelledby="hero" className="mb-8 grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)] lg:items-end">
          <div>
            <h1 id="hero" className="text-3xl font-semibold leading-tight tracking-tight sm:text-4xl">
              A second look at chest imaging, with the limits shown.
            </h1>
            <p className="mt-3 max-w-xl text-[15px] leading-relaxed text-muted">
              Lung CT malignancy flagging and histology classification for research. Each result carries its input check, its validation evidence and a human-review flag.
            </p>
          </div>
          <ol className="grid grid-cols-1 divide-y divide-line rounded-lg border border-line bg-surface sm:grid-cols-3 sm:divide-x sm:divide-y-0">
            {STEPS.map(([n, title, text]) => (
              <li key={n} className="px-4 py-3">
                <p className="font-mono text-[11px] text-accent">{n}</p>
                <p className="mt-1 text-sm font-semibold">{title}</p>
                <p className="mt-0.5 text-xs leading-snug text-muted">{text}</p>
              </li>
            ))}
          </ol>
        </section>

        <Workspace />
      </main>

      <footer className="border-t border-line">
        <p className="mx-auto w-full max-w-6xl px-4 py-5 text-xs leading-relaxed text-muted sm:px-6">
          Research prototype for decision support only. Not a medical device and not a diagnosis. Results must be reviewed by a qualified
          clinician. Uploaded images are analysed in memory and are not stored.
        </p>
      </footer>
    </>
  );
}
