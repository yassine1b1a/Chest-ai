/** Client-side pre-checks, mirroring the backend limits so users get instant feedback (the backend still enforces them). */
/** Browser-side limit, inlined at build time. Must be <= the server limit (MAX_UPLOAD_MB) and, on Vercel, small enough for its ~4.5 MB request cap. */
export const MAX_MB = Number(process.env.NEXT_PUBLIC_MAX_UPLOAD_MB ?? "10");
export const MAX_BYTES = MAX_MB * 1024 * 1024;
export const MIN_SIDE = 64;
export const MAX_SIDE = 8192;
export const ACCEPTED_TYPES = ["image/png", "image/jpeg"] as const;

export type ImageProblem = { message: string } | null;

export function checkBasics(file: { type: string; size: number }): ImageProblem {
  if (!(ACCEPTED_TYPES as readonly string[]).includes(file.type)) return { message: "Only PNG and JPEG images are supported." };
  if (file.size === 0) return { message: "This file is empty." };
  if (file.size > MAX_BYTES) return { message: `This file is ${(file.size / 1024 / 1024).toFixed(1)} MB. The limit is ${MAX_BYTES / 1024 / 1024} MB.` };
  return null;
}

export function checkDimensions(width: number, height: number): ImageProblem {
  if (Math.min(width, height) < MIN_SIDE) return { message: `The image is ${width}×${height}px. Each side must be at least ${MIN_SIDE}px.` };
  if (Math.max(width, height) > MAX_SIDE) return { message: `The image is ${width}×${height}px. Each side must be at most ${MAX_SIDE}px.` };
  return null;
}

/** Full check in the browser (type, size, and decoded dimensions). */
export async function validateImageFile(file: File): Promise<ImageProblem> {
  const basic = checkBasics(file);
  if (basic) return basic;
  try {
    const bmp = await createImageBitmap(file);
    const problem = checkDimensions(bmp.width, bmp.height);
    bmp.close();
    return problem;
  } catch {
    return { message: "This file could not be read as an image." };
  }
}
