import type { ReactNode } from "react";

/* Small shared building blocks: icons, chips, the detector gauge and a disclosure. No state, usable from server and client components. */

const PATHS = {
  lung: "M12 3v8m0 0c-1.5 1-3 1.5-4.5 1.5C5 12.5 3.5 14 3.5 17c0 2 1 3.5 3 3.5 2.5 0 5.5-2 5.5-6m0-3.5c1.5 1 3 1.5 4.5 1.5 2.5 0 4 1.5 4 4.5 0 2-1 3.5-3 3.5-2.5 0-5.5-2-5.5-6",
  cells: "M8 8.5a3.5 3.5 0 1 0 0-.01M17 6.5a2.5 2.5 0 1 0 0-.01M15.5 16a4 4 0 1 0 0-.01M6.5 17.5a2 2 0 1 0 0-.01",
  sun: "M12 3v2m0 14v2M3 12h2m14 0h2M5.6 5.6l1.4 1.4m10 10 1.4 1.4m0-12.8L17 7M7 17l-1.4 1.4M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8Z",
  moon: "M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5Z",
  upload: "M12 16V5m0 0 4 4m-4-4L8 9M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2",
  alert: "M12 8v5m0 3.5v.01M10.3 4.2 2.9 17a2 2 0 0 0 1.7 3h14.8a2 2 0 0 0 1.7-3L13.7 4.2a2 2 0 0 0-3.4 0Z",
  info: "M12 11v5m0-8.5v.01M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18Z",
  check: "m5 12.5 4.5 4.5L19 7.5",
  chevron: "m7 10 5 5 5-5",
  flag: "M5 21V4m0 0h11l-2 4 2 4H5",
  shield: "M12 3 4.5 6v5.5c0 4.5 3 8 7.5 9.5 4.5-1.5 7.5-5 7.5-9.5V6L12 3Z",
  copy: "M9 9h9a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H9a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1Zm-3 6H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1h9a1 1 0 0 1 1 1v1",
  download: "M12 4v11m0 0 4-4m-4 4-4-4M5 20h14",
  users: "M16 19v-1.5a3.5 3.5 0 0 0-3.5-3.5h-5A3.5 3.5 0 0 0 4 17.5V19m16 0v-1.5a3.5 3.5 0 0 0-2.5-3.35M14.5 4.2a3.5 3.5 0 0 1 0 6.6M10 10.5a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7Z",
  x: "m6 6 12 12M18 6 6 18",
} as const;
export type IconName = keyof typeof PATHS;

export function Icon({ name, className = "size-5" }: { name: IconName; className?: string }) {
  return (
    <svg aria-hidden viewBox="0 0 24 24" className={className} fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
      <path d={PATHS[name]} />
    </svg>
  );
}

/**
 * The Chest AI mark: two lobes either side of a trachea, with the bronchi cut out as negative space, on a rounded tile.
 * Colours come from the theme tokens, so it follows light and dark. The favicon (app/icon.svg) is the same drawing with fixed colours.
 */
export function Logo({ className = "size-9" }: { className?: string }) {
  return (
    <svg aria-hidden viewBox="0 0 32 32" className={className}>
      <rect width="32" height="32" rx="7" fill="var(--accent)" />
      <path d="M14 9.5C9.2 9.7 6 15 6 21.2 6 24 7.6 25.6 9.7 25.6c2.4 0 4.3-1.7 4.3-4.5Z" fill="var(--accent-fg)" />
      <path d="M18 9.5c4.8.2 8 5.5 8 11.7 0 2.8-1.6 4.4-3.7 4.4-2.4 0-4.3-1.7-4.3-4.5Z" fill="var(--accent-fg)" />
      <path d="M16 5v9.5" stroke="var(--accent-fg)" strokeWidth="2" strokeLinecap="round" />
      <path d="M15.2 13.4c-2.2 1-3.6 3-4.2 6.4M12.4 16.8l-2.8.7M15.2 13.4" stroke="var(--accent)" strokeWidth="1.3" strokeLinecap="round" fill="none" />
      <path d="M16.8 13.4c2.2 1 3.6 3 4.2 6.4M19.6 16.8l2.8.7" stroke="var(--accent)" strokeWidth="1.3" strokeLinecap="round" fill="none" />
    </svg>
  );
}

type Tone = "neutral" | "accent" | "warn" | "danger";
const TONE: Record<Tone, string> = {
  neutral: "border-line bg-surface-2 text-muted",
  accent: "border-accent/30 bg-accent-soft text-accent",
  warn: "border-warn/35 bg-warn-soft text-warn",
  danger: "border-danger/35 bg-danger-soft text-danger",
};

export function Chip({ tone = "neutral", icon, children }: { tone?: Tone; icon?: IconName; children: ReactNode }) {
  return (
    <span className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-xs font-medium ${TONE[tone]}`}>
      {icon && <Icon name={icon} className="size-3.5" />}
      {children}
    </span>
  );
}

export function Eyebrow({ children }: { children: ReactNode }) {
  return <p className="font-mono text-[11px] font-medium uppercase tracking-[0.12em] text-muted">{children}</p>;
}

/**
 * The CT detector score on a scale centred on its flag threshold. The scale is illustrative (a soft squeeze so any score fits); the exact numbers are always printed.
 * It is a position relative to the threshold, NOT a probability, and says so.
 */
export function Gauge({ score, threshold, unreliable = false }: { score: number; threshold: number; unreliable?: boolean }) {
  const d = score - threshold;
  const pos = Math.min(96, Math.max(4, 50 + 50 * Math.tanh(d / 4)));
  const above = d > 0;
  return (
    <div role="img" aria-label={`Detector score ${score.toFixed(1)}, flag threshold ${threshold.toFixed(1)}: ${above ? "above" : "at or below"} the threshold`} className={unreliable ? "opacity-45" : ""}>
      <div className="gauge-track">
        <span aria-hidden className="absolute inset-y-[-4px] left-1/2 w-px bg-fg/60" />
        <span
          aria-hidden
          className={`absolute top-1/2 h-5 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-[2px] border border-surface transition-[left] duration-700 ${above ? "bg-warn" : "bg-fg"}`}
          style={{ left: `${pos}%` }}
        />
      </div>
      <div className="mt-2 flex justify-between text-[11px] text-muted">
        <span>not flagged</span>
        <span className="font-mono">threshold {threshold.toFixed(1)}</span>
        <span>flagged</span>
      </div>
    </div>
  );
}

/** Collapsed by default: keeps the page short while every detail stays one click away. */
export function Disclosure({ title, hint, children, defaultOpen = false, tone = "neutral" }: { title: ReactNode; hint?: ReactNode; children: ReactNode; defaultOpen?: boolean; tone?: Tone }) {
  return (
    <details open={defaultOpen} className={`group rounded-md border ${tone === "warn" ? "border-warn/35 bg-warn-soft" : "border-line bg-surface"}`}>
      <summary className="flex cursor-pointer select-none items-center justify-between gap-3 px-4 py-3 text-sm font-medium">
        <span className={`flex min-w-0 items-center gap-2 ${tone === "warn" ? "text-warn" : ""}`}>{title}</span>
        <span className="flex shrink-0 items-center gap-2 text-xs font-normal text-muted">
          {hint}
          <Icon name="chevron" className="size-4 transition-transform group-open:rotate-180" />
        </span>
      </summary>
      <div className="border-t border-line/70 px-4 py-3 text-sm">{children}</div>
    </details>
  );
}

export function Button({ children, onClick, disabled, variant = "ghost", icon, type = "button", className = "" }: {
  children: ReactNode; onClick?: () => void; disabled?: boolean; variant?: "primary" | "ghost"; icon?: IconName; type?: "button" | "submit"; className?: string;
}) {
  const base = "inline-flex items-center justify-center gap-2 rounded-md text-sm font-semibold transition disabled:cursor-not-allowed disabled:opacity-45";
  const look = variant === "primary"
    ? "bg-accent px-5 py-2.5 text-accent-fg hover:brightness-110 active:translate-y-px"
    : "border border-line bg-surface px-3.5 py-2 hover:bg-surface-2";
  return (
    <button type={type} onClick={onClick} disabled={disabled} className={`${base} ${look} ${className}`}>
      {icon && <Icon name={icon} className="size-4" />}
      {children}
    </button>
  );
}
