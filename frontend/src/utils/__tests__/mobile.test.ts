import { describe, expect, it } from "vitest";
import { isPhoneLike } from "../mobile";

describe("isPhoneLike", () => {
  it("detects a phone (coarse pointer, narrow viewport)", () => {
    expect(isPhoneLike({ coarsePointer: true, viewportWidth: 393 })).toBe(true);
    expect(isPhoneLike({ coarsePointer: true, viewportWidth: 820 })).toBe(true);
  });

  it("keeps desktop on Quick (fine pointer, wide viewport)", () => {
    expect(isPhoneLike({ coarsePointer: false, viewportWidth: 1440 })).toBe(false);
    // Touchscreen laptop: fine primary pointer, wide window.
    expect(isPhoneLike({ coarsePointer: false, viewportWidth: 1280 })).toBe(false);
  });

  it("keeps a large tablet / coarse-pointer desktop on Quick", () => {
    expect(isPhoneLike({ coarsePointer: true, viewportWidth: 1180 })).toBe(false);
  });

  it("treats a very narrow viewport as phone-like regardless of pointer", () => {
    expect(isPhoneLike({ coarsePointer: false, viewportWidth: 400 })).toBe(true);
    expect(isPhoneLike({ coarsePointer: false, viewportWidth: 481 })).toBe(false);
  });
});
