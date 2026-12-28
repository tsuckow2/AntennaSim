import { describe, expect, it } from "vitest";
import {
  SNYDER_FDTD_CELLS,
  SNYDER_FDTD_CELLS_FAR_FIELD,
  SNYDER_FDTD_PRESET,
} from "../fdtd";
import {
  estimateFdtdSeconds,
  fdtdCappedRecordNote,
  fdtdCpuStepBudget,
  fdtdEngineLabel,
  formatFdtdDuration,
  planFdtdCpuRun,
} from "../fdtd-fallback";

describe("fdtd fallback policy (slice 4)", () => {
  it("estimates CPU time at ~3 steps/s on the Snyder grid", () => {
    const seconds = estimateFdtdSeconds(SNYDER_FDTD_CELLS, 30000, "fdtd-wasm");
    // 30k steps at ~3.16 steps/s ≈ 2.6 h — the overnight trap the
    // budget exists to prevent.
    expect(seconds).toBeGreaterThan(2 * 3600);
    expect(seconds).toBeLessThan(3 * 3600);
    expect(formatFdtdDuration(seconds)).toBe("2.6 h");
  });

  it("estimates WebGPU time orders of magnitude faster", () => {
    const seconds = estimateFdtdSeconds(SNYDER_FDTD_CELLS, 170000, "fdtd-webgpu");
    expect(seconds).toBeGreaterThan(600);
    expect(seconds).toBeLessThan(1000);
  });

  it("preset default is the settled 170k record; far-field estimate is honest", () => {
    expect(SNYDER_FDTD_PRESET.steps).toBe(170000);
    // Widened grid + derated NTFF rate: ~20 min, not the old
    // "~2 min" copy that ignored both.
    const ff = estimateFdtdSeconds(
      SNYDER_FDTD_CELLS_FAR_FIELD,
      SNYDER_FDTD_PRESET.steps,
      "fdtd-webgpu",
      true,
    );
    expect(ff).toBeGreaterThan(15 * 60);
    expect(ff).toBeLessThan(25 * 60);
    expect(formatFdtdDuration(ff)).toBe("20 min");
    // Same record without far-field on the plain grid: ~14 min.
    const plain = estimateFdtdSeconds(
      SNYDER_FDTD_CELLS,
      SNYDER_FDTD_PRESET.steps,
      "fdtd-webgpu",
    );
    expect(plain).toBeLessThan(ff);
    // CPU fallback still caps the 170k default, against the
    // widened grid when far-field is on.
    const cpuPlan = planFdtdCpuRun({
      cells: SNYDER_FDTD_CELLS_FAR_FIELD,
      requestedSteps: SNYDER_FDTD_PRESET.steps,
    });
    expect(cpuPlan.capped).toBe(true);
    expect(cpuPlan.steps).toBe(fdtdCpuStepBudget(SNYDER_FDTD_CELLS_FAR_FIELD));
    expect(cpuPlan.steps).toBeLessThan(fdtdCpuStepBudget(SNYDER_FDTD_CELLS));
    expect(cpuPlan.estimatedSeconds).toBeLessThanOrEqual(30 * 60);
  });

  it("caps the Snyder record to the ~30 min CPU budget", () => {
    const budget = fdtdCpuStepBudget(SNYDER_FDTD_CELLS);
    expect(budget).toBe(5688);
    const plan = planFdtdCpuRun({ cells: SNYDER_FDTD_CELLS, requestedSteps: 30000 });
    expect(plan.capped).toBe(true);
    expect(plan.steps).toBe(budget);
    expect(plan.requestedSteps).toBe(30000);
    expect(plan.estimatedSeconds).toBeLessThanOrEqual(30 * 60);
    expect(plan.requestedEstimatedSeconds).toBeGreaterThan(2 * 3600);
  });

  it("does not cap records that fit, small grids, or explicit overrides", () => {
    expect(
      planFdtdCpuRun({ cells: SNYDER_FDTD_CELLS, requestedSteps: 5000 }).capped,
    ).toBe(false);
    expect(planFdtdCpuRun({ cells: 1000, requestedSteps: 100000 }).capped).toBe(false);
    const override = planFdtdCpuRun({
      cells: SNYDER_FDTD_CELLS,
      requestedSteps: 30000,
      allowLongRun: true,
    });
    expect(override.capped).toBe(false);
    expect(override.steps).toBe(30000);
  });

  it("never caps below the minimum step floor", () => {
    expect(fdtdCpuStepBudget(16_000_000)).toBe(2250);
    expect(fdtdCpuStepBudget(1_000_000_000)).toBe(500);
    expect(fdtdCpuStepBudget(Number.NaN)).toBe(500);
  });

  it("formats durations compactly", () => {
    expect(formatFdtdDuration(45)).toBe("45 s");
    expect(formatFdtdDuration(12 * 60)).toBe("12 min");
    expect(formatFdtdDuration(2.5 * 3600)).toBe("2.5 h");
    expect(formatFdtdDuration(30 * 3600)).toBe("30 h");
    expect(formatFdtdDuration(3.1 * 86400)).toBe("3.1 days");
    expect(formatFdtdDuration(Number.NaN)).toBe("unknown");
  });

  it("labels engines and explains capped records", () => {
    expect(fdtdEngineLabel("fdtd-webgpu")).toBe("WebGPU");
    expect(fdtdEngineLabel("fdtd-wasm")).toBe("CPU WASM");
    const note = fdtdCappedRecordNote(
      planFdtdCpuRun({ cells: SNYDER_FDTD_CELLS, requestedSteps: 30000 }),
    );
    expect(note).toContain("capped the record at 5,688 of 30,000");
    expect(note).toContain("approximate");
  });
});
