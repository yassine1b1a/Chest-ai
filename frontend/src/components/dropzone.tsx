"use client";

import { useId, useState } from "react";
import { ACCEPTED_TYPES, MAX_MB } from "@/lib/validate";
import { Icon } from "./ui";

type Props = {
  fileName: string | null;
  previewUrl: string | null;
  hint: string;
  problem: string | null;
  disabled: boolean;
  scanning?: boolean;
  onSelect: (file: File) => void;
  onClear: () => void;
};

export function Dropzone({ fileName, previewUrl, hint, problem, disabled, scanning = false, onSelect, onClear }: Props) {
  const inputId = useId();
  const [dragging, setDragging] = useState(false);

  const pick = (files: FileList | null) => {
    const f = files?.[0];
    if (f) onSelect(f);
  };

  return (
    <div>
      <label
        htmlFor={inputId}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          if (!disabled) pick(e.dataTransfer.files);
        }}
        className={[
          "frame relative flex min-h-72 cursor-pointer flex-col items-center justify-center gap-3 overflow-hidden p-6 text-center transition",
          "has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-accent",
          scanning ? "scanning" : "",
          dragging ? "ring-2 ring-accent" : problem ? "ring-2 ring-danger/60" : "hover:ring-1 hover:ring-accent/50",
          disabled ? "pointer-events-none" : "",
        ].join(" ")}
      >
        <span className="corner-bl" aria-hidden />
        <span className="corner-br" aria-hidden />
        <input
          id={inputId}
          type="file"
          accept={ACCEPTED_TYPES.join(",")}
          disabled={disabled}
          className="sr-only"
          onChange={(e) => {
            pick(e.target.files);
            e.target.value = ""; // allow re-selecting the same file
          }}
        />
        {previewUrl ? (
          // eslint-disable-next-line @next/next/no-img-element -- blob: preview of a local file, nothing to optimise
          <img src={previewUrl} alt="Preview of the selected image" className="max-h-72 w-auto max-w-full rounded-lg object-contain" />
        ) : (
          <>
            <span aria-hidden className="grid size-14 place-items-center rounded-2xl border border-line bg-surface text-accent shadow-[var(--shadow)]">
              <Icon name="upload" className="size-6" />
            </span>
            <div>
              <p className="text-[15px] font-semibold">Drop an image, or click to browse</p>
              <p className="mx-auto mt-1.5 max-w-xs text-xs leading-relaxed text-muted">{hint}</p>
              <p className="mt-2 font-mono text-[11px] text-muted">PNG · JPEG · up to {MAX_MB} MB · 64 px min</p>
            </div>
          </>
        )}
      </label>

      <div className="mt-2 flex min-h-6 items-center justify-between gap-3 text-xs">
        {problem ? (
          <p role="alert" className="flex items-center gap-1.5 font-medium text-danger"><Icon name="alert" className="size-3.5" />{problem}</p>
        ) : fileName ? (
          <p className="truncate font-mono text-muted" title={fileName}>{fileName}</p>
        ) : (
          <span />
        )}
        {fileName && !disabled ? (
          <button type="button" onClick={onClear} className="inline-flex shrink-0 items-center gap-1 rounded px-1 font-medium text-accent underline-offset-2 hover:underline">
            <Icon name="x" className="size-3" /> Remove
          </button>
        ) : null}
      </div>
    </div>
  );
}
