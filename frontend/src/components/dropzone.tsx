"use client";

import { useId, useState } from "react";
import { ACCEPTED_TYPES, MAX_MB } from "@/lib/validate";

type Props = {
  fileName: string | null;
  previewUrl: string | null;
  hint: string;
  problem: string | null;
  disabled: boolean;
  onSelect: (file: File) => void;
  onClear: () => void;
};

export function Dropzone({ fileName, previewUrl, hint, problem, disabled, onSelect, onClear }: Props) {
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
          "relative flex min-h-64 cursor-pointer flex-col items-center justify-center gap-3 overflow-hidden rounded-xl border-2 border-dashed p-4 text-center transition-colors",
          "has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-accent",
          dragging ? "border-accent bg-accent-soft" : problem ? "border-danger bg-danger-soft" : "border-line bg-surface-2 hover:border-accent",
          disabled ? "pointer-events-none opacity-60" : "",
        ].join(" ")}
      >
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
            <svg aria-hidden viewBox="0 0 24 24" className="size-10 text-muted" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 16V4m0 0 4 4m-4-4L8 8M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
            </svg>
            <div>
              <p className="text-sm font-medium">Drop an image here, or click to browse</p>
              <p className="mt-1 text-xs text-muted">{hint}</p>
              <p className="mt-1 text-xs text-muted">PNG or JPEG · up to {MAX_MB} MB · at least 64 px per side</p>
            </div>
          </>
        )}
      </label>

      <div className="mt-2 flex min-h-6 items-center justify-between gap-3 text-xs">
        {problem ? (
          <p role="alert" className="font-medium text-danger">{problem}</p>
        ) : fileName ? (
          <p className="truncate text-muted" title={fileName}>{fileName}</p>
        ) : (
          <span />
        )}
        {fileName && !disabled ? (
          <button type="button" onClick={onClear} className="shrink-0 rounded px-1 font-medium text-accent underline-offset-2 hover:underline">
            Remove
          </button>
        ) : null}
      </div>
    </div>
  );
}
