import { describe, expect, it } from "vitest";
import { isDesktopClass, memoryBudgets } from "../device";

describe("device memory budgets", () => {
  it("desktop gets raised caps", () => {
    const b = memoryBudgets({ hardwareConcurrency: 16, deviceMemoryGiB: 8, mobile: false });
    expect(b.femTetsThreaded).toBe(600_000);
    expect(b.femTetsSingle).toBe(700_000);
    expect(b.femSharedMemoryMaxPages).toBe(49_152);
    expect(b.fdtdMaxCells).toBe(64_000_000);
  });
  it("mobile keeps phone-fast caps", () => {
    const b = memoryBudgets({ hardwareConcurrency: 8, deviceMemoryGiB: 8, mobile: true });
    expect(b.femTetsThreaded).toBe(250_000);
    expect(b.fdtdMaxCells).toBe(16_000_000);
  });
  it("unknown deviceMemory falls back to core count", () => {
    expect(isDesktopClass({ hardwareConcurrency: 8, mobile: false })).toBe(true);
    expect(isDesktopClass({ hardwareConcurrency: 2, mobile: false })).toBe(false);
    expect(isDesktopClass({ hardwareConcurrency: 16, deviceMemoryGiB: 2, mobile: false })).toBe(false);
  });
});
