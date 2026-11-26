import { afterEach, describe, expect, it, vi } from "vitest";
import { analyze } from "@/lib/api-client";
import { checkBasics, checkDimensions } from "@/lib/validate";
import ct from "./fixtures/predict_ct.json";
import errInvalid from "./fixtures/error_invalid_image.json";
import errOod from "./fixtures/error_out_of_distribution.json";

const file = new File([new Uint8Array([1, 2, 3])], "x.png", { type: "image/png" });
const reply = (body: unknown, status = 200) => vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status }));

afterEach(() => vi.unstubAllGlobals());

describe("analyze()", () => {
  it("returns validated data on success", async () => {
    vi.stubGlobal("fetch", reply(ct));
    const out = await analyze("ct", file);
    expect(out.ok && out.data.prediction.label).toBeTruthy();
  });
  it("only asks the backend to skip the guard when explicitly told to", async () => {
    const f = reply(ct);
    vi.stubGlobal("fetch", f);
    await analyze("ct", file);
    await analyze("ct", file, { allowOod: true });
    expect(f.mock.calls[0][0]).toBe("/api/predict/ct");
    expect(f.mock.calls[1][0]).toBe("/api/predict/ct?allow_ood=1");
  });
  it("surfaces the out-of-distribution rejection with its code", async () => {
    vi.stubGlobal("fetch", reply(errOod, 422));
    expect(await analyze("ct", file)).toMatchObject({ ok: false, error: { code: "out_of_distribution", status: 422 } });
  });
  it("maps the backend error envelope", async () => {
    vi.stubGlobal("fetch", reply(errInvalid, 422));
    const out = await analyze("ct", file);
    expect(out).toMatchObject({ ok: false, error: { code: "invalid_image", status: 422 } });
  });
  it("turns a malformed 200 into bad_gateway instead of showing wrong data", async () => {
    vi.stubGlobal("fetch", reply({ hello: "world" }));
    expect(await analyze("ct", file)).toMatchObject({ ok: false, error: { code: "bad_gateway" } });
  });
  it("turns a non-JSON error into bad_gateway", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("<html>boom</html>", { status: 500 })));
    expect(await analyze("ct", file)).toMatchObject({ ok: false, error: { code: "bad_gateway", status: 500 } });
  });
  it("reports an unreachable server", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fetch failed")));
    expect(await analyze("ct", file)).toMatchObject({ ok: false, error: { code: "backend_unreachable" } });
  });
});

describe("client-side validation", () => {
  it("accepts png/jpeg within the size limit", () => {
    expect(checkBasics({ type: "image/png", size: 1000 })).toBeNull();
    expect(checkBasics({ type: "image/jpeg", size: 10 * 1024 * 1024 })).toBeNull();
  });
  it("rejects other types, empty and oversized files", () => {
    expect(checkBasics({ type: "image/gif", size: 10 })?.message).toMatch(/PNG and JPEG/);
    expect(checkBasics({ type: "image/png", size: 0 })?.message).toMatch(/empty/);
    expect(checkBasics({ type: "image/png", size: 10 * 1024 * 1024 + 1 })?.message).toMatch(/limit/);
  });
  it("enforces the dimension limits used by the backend", () => {
    expect(checkDimensions(64, 64)).toBeNull();
    expect(checkDimensions(63, 500)?.message).toMatch(/at least 64/);
    expect(checkDimensions(9000, 500)?.message).toMatch(/at most 8192/);
  });
});
