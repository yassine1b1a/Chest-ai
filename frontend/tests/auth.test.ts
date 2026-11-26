import { describe, expect, it } from "vitest";
import { gate, parseBasic, safeEqual } from "@/lib/auth";

const basic = (user: string, pass: string) => "Basic " + btoa(`${user}:${pass}`);
const prod = { NODE_ENV: "production", SITE_USER: "board", SITE_PASSWORD: "s3cret pass:word" };

describe("site password gate", () => {
  it("allows the right credentials, including a password that contains a colon and spaces", async () => {
    expect(await gate(basic("board", "s3cret pass:word"), prod)).toBe("allow");
  });
  it("challenges missing, malformed, wrong-user and wrong-password attempts", async () => {
    for (const h of [null, "", "Bearer abc", "Basic !!!notbase64", basic("board", "nope"), basic("admin", "s3cret pass:word"), basic("board", ""), basic("board", "s3cret pass:wor")]) {
      expect(await gate(h, prod)).toBe("challenge");
    }
  });
  it("defaults the user name to 'board'", async () => {
    expect(await gate(basic("board", "pw"), { NODE_ENV: "production", SITE_PASSWORD: "pw" })).toBe("allow");
  });
  it("fails closed in production when no password is configured, and is open only in development", async () => {
    expect(await gate(null, { NODE_ENV: "production" })).toBe("misconfigured");
    expect(await gate(basic("x", "y"), { NODE_ENV: "production", SITE_PASSWORD: "" })).toBe("misconfigured");
    expect(await gate(null, { NODE_ENV: "development" })).toBe("allow");
  });
  it("parses non-ASCII credentials and rejects headers without a colon", async () => {
    const utf8 = "Basic " + btoa(String.fromCharCode(...new TextEncoder().encode("board:pässwörd")));
    expect(parseBasic(utf8)).toEqual({ user: "board", password: "pässwörd" });
    expect(parseBasic("Basic " + btoa("nocolon"))).toBeNull();
  });
  it("safeEqual compares by value", async () => {
    expect(await safeEqual("a", "a")).toBe(true);
    expect(await safeEqual("a", "b")).toBe(false);
    expect(await safeEqual("a", "aa")).toBe(false);
  });
});
