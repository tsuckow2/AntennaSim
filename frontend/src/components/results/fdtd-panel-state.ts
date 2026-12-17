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
    }
  | { status: "done"; result: FDTDSimulationResult; elapsedMs: number }
  | {
      status: "cancelled";
      /** Last provisional snapshot before the cancel, kept visible. */
      provisional?: FDTDSimulationResult;
      progress: FDTDProgressInfo | null;
    }
  | {
      status: "error";
      message: string;
      provisional?: FDTDSimulationResult;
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
  };
}

/** Cancel keeps the last provisional snapshot visible, labelled. */
export function cancelFdtdRun(run: FdtdPanelRun): FdtdPanelRun {
  if (run.status !== "running") return run;
  return {
    status: "cancelled",
    provisional: run.provisional,
    progress: run.progress,
  };
}

/** An error keeps the last provisional snapshot visible too. */
export function failFdtdRun(run: FdtdPanelRun, message: string): FdtdPanelRun {
  return {
    status: "error",
    message,
    provisional: run.status === "running" ? run.provisional : undefined,
  };
}

/**
 * Settling guidance for a provisional snapshot, from its tail
 * ratio (residual ringdown amplitude relative to peak). f0/Rin
 * settle early; S11 depth and bandwidth keep moving until the
 * tail is well down, so the wording stays provisional throughout.
 */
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
