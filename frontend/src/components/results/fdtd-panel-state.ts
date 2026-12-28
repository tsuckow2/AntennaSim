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
      /** Fallback/budget notice from the worker, once known. */
      notice?: string;
    }
  | { status: "done"; result: FDTDSimulationResult; elapsedMs: number }
  | {
      status: "cancelled";
      /** Last provisional snapshot before the cancel, kept visible. */
      provisional?: FDTDSimulationResult;
      progress: FDTDProgressInfo | null;
      notice?: string;
    }
  | {
      status: "error";
      message: string;
      provisional?: FDTDSimulationResult;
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
    notice: progress.notice ?? run.notice,
  };
}

/** Cancel keeps the last provisional snapshot visible, labelled. */
export function cancelFdtdRun(run: FdtdPanelRun): FdtdPanelRun {
  if (run.status !== "running") return run;
  return {
    status: "cancelled",
    provisional: run.provisional,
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
    return "still settling — f0/Rin settle first; S11 depth and bandwidth keep moving until the ringdown decays";
  }
  if (tail > 0.001) {
    return "approaching settled — S11 depth and bandwidth may still move a little";
  }
  return "ringdown nearly decayed — close to the final values, still provisional until the run completes";
}
