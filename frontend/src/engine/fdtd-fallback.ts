/**
 * FDTD fallback policy (slice 4): CPU budget caps, duration
 * estimates, and engine labelling, as pure functions so the worker
 * (which enforces the cap) and the panels (which show estimates
 * before a run starts) share one set of numbers.
 *
 * Measured rates behind the constants:
 * - CPU WASM: ~3.3 steps/s on the 6,328,080-cell Snyder grid
 *   (slice 1), i.e. ~21 Mcell/s. The estimate uses 20 Mcell/s.
 * - WebGPU: ~1,332 Mcell/s on Tom's desktop Chrome (170k-step
 *   Snyder record, 2026-12-20). GPU estimates are order-of-magnitude
 *   only — hardware varies far more than the CPU path.
 * - WebGPU with NTFF far-field: the accumulate dispatch adds a
 *   gather over the Huygens box every step. Its cost after the
 *   read-only-binding fix is unmeasured on real hardware, so the
 *   estimate derates the GPU rate (see
 *   FDTD_GPU_FAR_FIELD_CELLS_PER_SECOND) rather than pretending
 *   far-field is free — the pre-fix kernel ran ~9x slower per
 *   step, which is exactly the surprise this avoids repeating.
 *
 * The CPU budget caps a single run at ~30 estimated minutes unless
 * the user explicitly allows a long run. An uncapped default record
 * (170k Snyder steps, 100k builder steps) would otherwise run for
 * hours on the fallback path. A capped record is shorter than
 * requested, so its ringdown tail is larger and S11 depth /
 * bandwidth are approximate — the worker labels that on the result
 * (`fallback_notice`), never silently.
 */

/** Estimated CPU WASM throughput, cells per second. */
export const FDTD_CPU_CELLS_PER_SECOND = 20_000_000;

/** Estimated WebGPU throughput, cells per second (desktop-class). */
export const FDTD_GPU_CELLS_PER_SECOND = 1_300_000_000;

/**
 * Estimated WebGPU throughput with NTFF far-field accumulation,
 * cells per second. A deliberate derate of the plain rate: the
 * per-step Huygens-box gather is real work, and its post-fix cost
 * is unmeasured, so estimates err long. (CPU accumulation measured
 * ~5.8 ms/step at 210k samples against a ~300 ms CPU solver step —
 * negligible there, so the CPU rate is not derated.)
 */
export const FDTD_GPU_FAR_FIELD_CELLS_PER_SECOND = 1_100_000_000;

/** Default CPU run budget: estimated seconds before the cap bites. */
export const FDTD_CPU_BUDGET_SECONDS = 30 * 60;

/** Never cap below this many steps, however large the grid. */
export const FDTD_CPU_MIN_STEPS = 500;

export type FDTDEngineId = "fdtd-wasm" | "fdtd-webgpu";

/** Human label for the engine that ran / will run. */
export function fdtdEngineLabel(engine: FDTDEngineId): string {
  return engine === "fdtd-webgpu" ? "WebGPU" : "CPU WASM";
}

/**
 * Estimated wall seconds for `steps` steps on a `cells`-cell grid.
 * `farField` derates the WebGPU rate for NTFF accumulation; the
 * caller must also pass the far-field (widened) cell count where
 * the grid grows for the Huygens box.
 */
export function estimateFdtdSeconds(
  cells: number,
  steps: number,
  engine: FDTDEngineId,
  farField = false,
): number {
  if (!Number.isFinite(cells) || !Number.isFinite(steps) || cells <= 0 || steps <= 0) {
    return Number.NaN;
  }
  const rate =
    engine === "fdtd-webgpu"
      ? farField
        ? FDTD_GPU_FAR_FIELD_CELLS_PER_SECOND
        : FDTD_GPU_CELLS_PER_SECOND
      : FDTD_CPU_CELLS_PER_SECOND;
  return (cells * steps) / rate;
}

/** Steps that fit the CPU budget on a `cells`-cell grid. */
export function fdtdCpuStepBudget(cells: number): number {
  if (!Number.isFinite(cells) || cells <= 0) return FDTD_CPU_MIN_STEPS;
  const steps = Math.floor((FDTD_CPU_BUDGET_SECONDS * FDTD_CPU_CELLS_PER_SECOND) / cells);
  return Math.max(FDTD_CPU_MIN_STEPS, steps);
}

export interface FDTDCpuRunPlan {
  /** Steps that will actually run. */
  steps: number;
  /** Steps the user asked for. */
  requestedSteps: number;
  /** True when the budget shortened the record. */
  capped: boolean;
  /** Estimated seconds for the planned record. */
  estimatedSeconds: number;
  /** Estimated seconds for the requested record. */
  requestedEstimatedSeconds: number;
}

/**
 * Plan a CPU run against the budget. `allowLongRun` is the user's
 * explicit override (panel button); without it the record is
 * shortened to the budget and `capped` says so.
 */
export function planFdtdCpuRun(args: {
  cells: number;
  requestedSteps: number;
  allowLongRun?: boolean;
}): FDTDCpuRunPlan {
  const { cells, requestedSteps } = args;
  const budget = fdtdCpuStepBudget(cells);
  const capped = !args.allowLongRun && requestedSteps > budget;
  const steps = capped ? budget : requestedSteps;
  return {
    steps,
    requestedSteps,
    capped,
    estimatedSeconds: estimateFdtdSeconds(cells, steps, "fdtd-wasm"),
    requestedEstimatedSeconds: estimateFdtdSeconds(cells, requestedSteps, "fdtd-wasm"),
  };
}

/** Compact human duration: "45 s", "12 min", "2.5 h", "3.1 days". */
export function formatFdtdDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "unknown";
  if (seconds < 90) return `${Math.max(1, Math.round(seconds))} s`;
  if (seconds < 90 * 60) return `${Math.round(seconds / 60)} min`;
  if (seconds < 48 * 3600) {
    const hours = seconds / 3600;
    return `${hours >= 10 ? Math.round(hours) : hours.toFixed(1)} h`;
  }
  return `${(seconds / 86400).toFixed(1)} days`;
}

/**
 * Accuracy note for a budget-capped record. Short records settle
 * f0/Rin early; S11 depth and bandwidth keep moving until the
 * ringdown decays, so those are the approximate numbers.
 */
export function fdtdCappedRecordNote(plan: FDTDCpuRunPlan): string {
  return (
    `CPU budget capped the record at ${plan.steps.toLocaleString()} of ` +
    `${plan.requestedSteps.toLocaleString()} requested steps ` +
    `(~${formatFdtdDuration(plan.estimatedSeconds)} estimated; the full record ` +
    `would take ~${formatFdtdDuration(plan.requestedEstimatedSeconds)} on CPU). ` +
    "Short-record result: f0/Rin settle first; S11 depth and bandwidth are approximate."
  );
}
