"use client";

import { useSyncExternalStore } from "react";
import { Icon } from "./ui";

const subscribe = (cb: () => void) => {
  const mo = new MutationObserver(cb);
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  mq.addEventListener("change", cb);
  return () => { mo.disconnect(); mq.removeEventListener("change", cb); };
};
/** What is actually shown: the explicit choice on <html>, else the OS setting. */
const current = (): "light" | "dark" => {
  const t = document.documentElement.getAttribute("data-theme");
  return t === "light" || t === "dark" ? t : window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
};

export function ThemeToggle() {
  const theme = useSyncExternalStore(subscribe, current, () => "light" as const);
  const next = theme === "dark" ? "light" : "dark";
  const flip = () => {
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("theme", next); } catch { /* private window: the choice just is not remembered */ }
  };
  return (
    <button type="button" onClick={flip} aria-label={`Switch to ${next} theme`} title={`Switch to ${next} theme`} suppressHydrationWarning
      className="grid size-9 place-items-center rounded-full border border-line bg-surface text-muted transition hover:text-fg">
      <Icon name={theme === "dark" ? "sun" : "moon"} className="size-4" />
    </button>
  );
}
