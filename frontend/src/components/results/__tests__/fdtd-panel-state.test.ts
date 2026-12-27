import { describe, expect, it } from "vitest";

import type { FDTDSimulationResult } from "../../../engine/fdtd";
import {
  applyFdtdProgress,
  cancelFdtdRun,
  failFdtdRun,
  finalResultWarning,
  provisionalGuidance,
  type FdtdPanelRun,
} from "../fdtd-panel-state";

function result(steps: number, tailRatio = 0.05): FDTDSimulationResult {
  return {
    engine: "fdtd-webgpu",
    points: [],
    resonant_frequency_mhz: 2400,
    rin_ohms: 38,
    s11min_db: -22,
    bandwidth_mhz: 64,
    tail_ratio: tailRatio,
    cells: 6328080,
    steps,
    dt_s: 4.1e-14,
  };
}

describe("fdtd panel state (live provisional snapshots)", () => {
  it("running: progress without a snapshot keeps the last provisional", () => {
    let run: FdtdPanelRun = { status: "running", progress: null };
    run = applyFdtdProgress(run, { stepsDone: 64, stepsTotal: 30000, stage: "solving" });
    expect(run).toMatchObject({ status: "running", provisional: undefined });

    const snap = result(128);
    run = applyFdtdProgress(run, {
      stepsDone: 128,
      stepsTotal: 30000,
      stage: "solving",
      provisional: snap,
    });
    expect(run).toMatchObject({ status: "running", provisional: snap });

    // Throttled updates carry no snapshot; the provisional stays.
    run = applyFdtdProgress(run, { stepsDone: 192, stepsTotal: 30000, stage: "solving" });
    expect(run).toMatchObject({ status: "running", provisional: snap });
    if (run.status === "running") {
      expect(run.progress?.stepsDone).toBe(192);
    }
  });

  it("running → cancelled keeps the last provisional visible", () => {
    let run: FdtdPanelRun = { status: "running", progress: null };
    const snap = result(5000);
    run = applyFdtdProgress(run, {
      stepsDone: 5000,
      stepsTotal: 30000,
      stage: "solving",
      provisional: snap,
    });
    const cancelled = cancelFdtdRun(run);
    expect(cancelled.status).toBe("cancelled");
    if (cancelled.status === "cancelled") {
      expect(cancelled.provisional).toBe(snap);
      expect(cancelled.progress?.stepsDone).toBe(5000);
    }
    // Late progress after cancel does not resurrect the run.
    expect(
      applyFdtdProgress(cancelled, { stepsDone: 6000, stepsTotal: 30000, stage: "solving" }),
    ).toBe(cancelled);
  });

  it("cancel before any snapshot has no provisional to show", () => {
    const cancelled = cancelFdtdRun({ status: "running", progress: null });
    expect(cancelled).toEqual({
      status: "cancelled",
      provisional: undefined,
      progress: null,
      notice: undefined,
    });
  });

  it("running → error keeps the last provisional", () => {
    const snap = result(64);
    const run: FdtdPanelRun = {
      status: "running",
      progress: { stepsDone: 64, stepsTotal: 30000, stage: "solving", provisional: snap },
      provisional: snap,
    };
    expect(failFdtdRun(run, "device lost")).toEqual({
      status: "error",
      message: "device lost",
      provisional: snap,
      notice: undefined,
    });
  });

  it("notice sticks through progress/cancel; error carries stage + retry flag", () => {
    let run: FdtdPanelRun = { status: "running", progress: null };
    run = applyFdtdProgress(run, {
      stepsDone: 0,
      stepsTotal: 5688,
      stage: "solving",
      notice: "Auto fell back to CPU WASM.",
    });
    run = applyFdtdProgress(run, { stepsDone: 100, stepsTotal: 5688, stage: "solving" });
    expect(run).toMatchObject({ notice: "Auto fell back to CPU WASM." });
    expect(cancelFdtdRun(run)).toMatchObject({ notice: "Auto fell back to CPU WASM." });
    expect(
      failFdtdRun(run, "device lost", { stage: "solving", retryOnCpu: true }),
    ).toMatchObject({
      status: "error",
      stage: "solving",
      retryOnCpu: true,
      notice: "Auto fell back to CPU WASM.",
    });
  });

  it("guidance follows the tail ratio and stays provisional", () => {
    expect(provisionalGuidance(result(100, 0.2))).toContain("still settling");
    expect(provisionalGuidance(result(100, 0.005))).toContain("approaching settled");
    expect(provisionalGuidance(result(100, 0.0001))).toContain("still provisional");
  });

  it("final warning: settled record is clean, short record is flagged", () => {
    expect(finalResultWarning(result(170000, 0.002))).toBeNull();
    const short = finalResultWarning(result(30000, 0.209));
    expect(short).toContain("Short record");
    expect(short).toContain("2.09e-1");
    expect(short).not.toContain("Far-field gain");
    // No resonance alone also warns, even with a decayed tail.
    const noRes = { ...result(170000, 0.002), resonant_frequency_mhz: null };
    expect(finalResultWarning(noRes)).toContain("no resonance found");
  });

  it("final warning caveats far-field gain/efficiency on short records", () => {
    const withFf: FDTDSimulationResult = {
      ...result(30000, 0.209),
      resonant_frequency_mhz: null,
      far_field: {
        available: true,
        frequency_mhz: 2400,
        theta_deg: [],
        phi_deg: [],
        gain_dbi: [],
        directivity_dbi: [],
        max_gain_dbi: -1.85,
        max_gain_theta_deg: 5,
        max_gain_phi_deg: 180,
        max_directivity_dbi: 7.12,
        radiated_power_w: null,
        accepted_power_w: null,
        radiation_efficiency: 0.127,
        box_flux_w: null,
        flux_ratio: 0.987,
        ntff_samples: 210408,
      },
    };
    const warning = finalResultWarning(withFf);
    expect(warning).toContain("gain and efficiency");
    expect(warning).toContain("artifacts");
    expect(warning).toContain("Dmax");
    // Settled record with far-field: no warning.
    expect(
      finalResultWarning({ ...withFf, tail_ratio: 0.002, resonant_frequency_mhz: 2400 }),
    ).toBeNull();
  });
});
