/**
 * Pure state transitions for the FDTD panel, split out of
 * FdtdPanel.tsx so the running → done / running → cancelled
 * behaviour (including live provisional snapshots) is unit-testable
 * without a DOM.
 */

import type { FDTDProgressInfo } from "../../engine/wasm";
import type { FDTDSimulationResult } from "../../engine/fdtd";

export type FdtdPanelRun =
  | { status: "idle" }
  | {
      status: "running";
      progress: FDTDProgressInfo | null;
      /** Latest live snapshot, if one has arrived yet. */
      provisional?: FDTDSimulationResult;
      /** Earlier snapshots, for the convergence delta display. */
      provisionalHistory?: FDTDSimulationResult[];
      /** Fallback/budget notice from the worker, once known. */
      notice?: string;
    }
  | { status: "done"; result: FDTDSimulationResult; elapsedMs: number }
  | {
      status: "cancelled";
      /** Last provisional snapshot before the cancel, kept visible. */
      provisional?: FDTDSimulationResult;
      provisionalHistory?: FDTDSimulationResult[];
      progress: FDTDProgressInfo | null;
      notice?: string;
    }
  | {
      status: "error";
      message: string;
      provisional?: FDTDSimulationResult;
      provisionalHistory?: FDTDSimulationResult[];
      /** Stage the run failed at, when the worker reported one. */
      stage?: string;
      /** Offer a user-clicked retry on CPU (GPU failure). */
      retryOnCpu?: boolean;
      notice?: string;
    };

/**
 * Fold a progress update into the running state. A progress update
 * without a snapshot keeps the previous provisional visible (the
 * worker throttles snapshots, so most updates carry none).
 */
export function applyFdtdProgress(
  run: FdtdPanelRun,
  progress: FDTDProgressInfo,
): FdtdPanelRun {
  if (run.status !== "running") return run;
  return {
    status: "running",
    progress,
    provisional: progress.provisional ?? run.provisional,
    provisionalHistory: appendSnapshot(run.provisionalHistory, progress.provisional),
    notice: progress.notice ?? run.notice,
  };
}

/** Cancel keeps the last provisional snapshot visible, labelled. */
export function cancelFdtdRun(run: FdtdPanelRun): FdtdPanelRun {
  if (run.status !== "running") return run;
  return {
    status: "cancelled",
    provisional: run.provisional,
    provisionalHistory: run.provisionalHistory,
    progress: run.progress,
    notice: run.notice,
  };
}

/** An error keeps the last provisional snapshot visible too. */
export function failFdtdRun(
  run: FdtdPanelRun,
  message: string,
  options: { stage?: string; retryOnCpu?: boolean } = {},
): FdtdPanelRun {
  return {
    status: "error",
    message,
    provisional: run.status === "running" ? run.provisional : undefined,
    provisionalHistory:
      run.status === "running" ? run.provisionalHistory : undefined,
    notice: run.status === "running" ? run.notice : undefined,
    ...(options.stage ? { stage: options.stage } : {}),
    ...(options.retryOnCpu ? { retryOnCpu: true } : {}),
  };
}

/**
 * Settling guidance for a provisional snapshot, from its tail
 * ratio (residual ringdown amplitude relative to peak). f0/Rin
 * settle early; S11 depth and bandwidth keep moving until the
 * tail is well down, so the wording stays provisional throughout.
 */
/**
 * Short-record warning for a FINAL result, or null when the record
 * settled. A run that ends with tail > ~0.01 (or never finds a
 * resonance) has not rung down: S11 depth/bandwidth are
 * understated, and far-field gain/efficiency — which divide by
 * accepted power from the same truncated record — are artifacts,
 * even though Dmax and the flux-ratio self-check stay sound.
 * Provisional snapshots carry provisionalGuidance instead; this is
 * the final-result equivalent so a 30k-step run no longer presents
 * artifact numbers clean.
 */
export function finalResultWarning(result: FDTDSimulationResult): string | null {
  const tail = result.tail_ratio;
  const noResonance = result.resonant_frequency_mhz == null;
  if (Number.isFinite(tail) && tail <= 0.01 && !noResonance) return null;
  const reasons: string[] = [];
  if (!Number.isFinite(tail) || tail > 0.01) {
    reasons.push(
      `ringdown tail ${Number.isFinite(tail) ? tail.toExponential(2) : "unknown"} ` +
        "(settled is ≲0.01)",
    );
  }
  if (noResonance) reasons.push("no resonance found in band");
  let warning =
    `Short record: ${reasons.join("; ")}. ` +
    "S11 depth and bandwidth are understated — run more steps for settled values.";
  if (result.far_field?.available) {
    warning +=
      " Far-field gain and efficiency divide by accepted power from this " +
      "truncated record and are artifacts here; Dmax, peak direction and " +
      "the flux-ratio self-check remain trustworthy.";
  }
  return warning;
}

export function provisionalGuidance(result: FDTDSimulationResult): string {
  const tail = result.tail_ratio;
  if (!Number.isFinite(tail) || tail > 0.01) {
    return "NOT CONVERGED — the partial-record DFT makes R/SWR move (often wildly) until the ringdown tail decays to ≲0.01";
  }
  if (tail > 0.001) {
    return "approaching settled — S11 depth and bandwidth may still move a little";
  }
  return "ringdown nearly decayed — close to the final values, still provisional until the run completes";
}

/**
 * Append a snapshot to the convergence history. Snapshots arrive at
 * ~4/s, so the history is decimated (every other entry dropped)
 * past 80 entries to keep an early baseline available for the
 * delta/estimate without unbounded growth on long GPU runs.
 */
export function appendSnapshot(
  history: FDTDSimulationResult[] | undefined,
  snapshot: FDTDSimulationResult | undefined,
): FDTDSimulationResult[] | undefined {
  if (!snapshot) return history;
  const last = history?.[history.length - 1];
  if (last && snapshot.steps <= last.steps) return history;
  let next = [...(history ?? []), snapshot];
  if (next.length > 80) {
    next = next.filter((_, i) => i % 2 === 0 || i === next.length - 1);
  }
  return next;
}

export interface ConvergenceInfo {
  /** Physical record length so far, ns (steps × dt). */
  recordNs: number | null;
  /** Steps between the baseline snapshot and the current one. */
  intervalSteps: number | null;
  deltaRinOhms: number | null;
  deltaS11MinDb: number | null;
  deltaF0Mhz: number | null;
  /**
   * Estimated additional steps for the tail to decay to 1e-3,
   * extrapolating the exponential decay rate measured between the
   * baseline and current snapshots. Null when the tail is not
   * measurably decaying or is already there.
   */
  estStepsToTail1e3: number | null;
}

/**
 * Convergence metrics for a provisional snapshot against an earlier
 * one (~10% of the run back, at least 2000 steps). The live Zin is
 * a DFT ratio over the partial record: while the ringdown tail is
 * still large its truncation error oscillates as steps accumulate,
 * so R/SWR moving is expected — these numbers say how much, and
 * how much longer the record needs to be.
 */
export function convergenceInfo(
  result: FDTDSimulationResult,
  history: FDTDSimulationResult[] | undefined,
  stepsTotal: number | null,
): ConvergenceInfo {
  const recordNs =
    Number.isFinite(result.dt_s) && result.dt_s > 0
      ? result.steps * result.dt_s * 1e9
      : null;
  const interval = Math.max(
    2000,
    Math.round(0.1 * (stepsTotal ?? result.steps)),
  );
  const baseline = [...(history ?? [])]
    .reverse()
    .find((snap) => snap.steps <= result.steps - interval);
  if (!baseline) {
    return {
      recordNs,
      intervalSteps: null,
      deltaRinOhms: null,
      deltaS11MinDb: null,
      deltaF0Mhz: null,
      estStepsToTail1e3: null,
    };
  }
  const delta = (a: number | null, b: number | null) =>
    a != null && b != null && Number.isFinite(a) && Number.isFinite(b)
      ? a - b
      : null;
  let estStepsToTail1e3: number | null = null;
  const tailNow = result.tail_ratio;
  const tailBase = baseline.tail_ratio;
  const span = result.steps - baseline.steps;
  if (
    Number.isFinite(tailNow) &&
    Number.isFinite(tailBase) &&
    tailNow > 0.001 &&
    tailBase > tailNow &&
    span > 0
  ) {
    // Exponential decay: tail ∝ exp(-rate·steps).
    const rate = Math.log(tailBase / tailNow) / span;
    if (rate > 0) {
      estStepsToTail1e3 = Math.ceil(Math.log(tailNow / 0.001) / rate);
    }
  }
  return {
    recordNs,
    intervalSteps: span,
    deltaRinOhms: delta(result.rin_ohms, baseline.rin_ohms),
    deltaS11MinDb: delta(result.s11min_db, baseline.s11min_db),
    deltaF0Mhz: delta(result.resonant_frequency_mhz, baseline.resonant_frequency_mhz),
    estStepsToTail1e3,
  };
}

/** One-line convergence summary for the provisional detail line. */
export function formatConvergence(
  result: FDTDSimulationResult,
  history: FDTDSimulationResult[] | undefined,
  stepsTotal: number | null,
): string {
  const info = convergenceInfo(result, history, stepsTotal);
  const parts: string[] = [];
  if (info.recordNs != null) {
    parts.push(`record ${info.recordNs.toFixed(1)} ns`);
  }
  if (info.intervalSteps != null) {
    const deltas: string[] = [];
    const signed = (v: number, digits: number, unit: string) =>
      `${v >= 0 ? "+" : ""}${v.toFixed(digits)}${unit}`;
    if (info.deltaRinOhms != null) deltas.push(`ΔRin ${signed(info.deltaRinOhms, 1, "Ω")}`);
    if (info.deltaS11MinDb != null) deltas.push(`ΔS11min ${signed(info.deltaS11MinDb, 1, "dB")}`);
    if (info.deltaF0Mhz != null) deltas.push(`Δf0 ${signed(info.deltaF0Mhz, 1, "MHz")}`);
    if (deltas.length > 0) {
      parts.push(
        `${deltas.join(" ")} over last ${info.intervalSteps.toLocaleString()} steps`,
      );
    }
  }
  if (info.estStepsToTail1e3 != null) {
    parts.push(
      `est. ~${info.estStepsToTail1e3.toLocaleString()} more steps to tail 1e-3 at current decay`,
    );
  }
  return parts.join(" · ");
}
