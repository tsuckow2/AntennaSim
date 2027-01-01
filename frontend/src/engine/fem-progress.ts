/**
 * FEM run progress: the shape the worker reports, how the UI labels a
 * run in flight, and what the watchdog says when it fires.
 *
 * A single frequency point is one blocking WASM call — the worker can
 * only post progress before and after it — so on a large mesh the UI
 * sits on one stage for a long time. The label therefore carries the
 * stage, the point, the tet count, and a ticking elapsed timer (the
 * timer runs on the main thread, so it keeps moving while the worker
 * is blocked in the solve), and the watchdog allowance is sized for a
 * legitimately long point rather than a hung worker.
 */

/**
 * Watchdog: maximum time without a progress message from the FEM
 * worker before the run is treated as hung. Progress (meshing done,
 * each point starting/finishing) resets the timer, so this bounds a
 * single frequency point. Large admitted meshes (400k+ tets, e.g. the
 * 918.5 MHz air-gapped example at 475k graded tets) can legitimately
 * take tens of minutes per point in the browser; the old 15-minute
 * allowance killed such runs mid-solve (2027-01-01). 60 minutes still
 * catches a genuinely wedged worker, just later — Cancel is always
 * available in the meantime.
 */
export const FEM_POINT_TIMEOUT_MS = 60 * 60 * 1000;

/** Above this tet count the UI warns a point may take tens of minutes. */
export const FEM_LARGE_MESH_TETS = 400_000;

/** Progress update from the FEM worker for a single in-flight run. */
export interface FEMProgressInfo {
  /**
   * Points fully solved so far. The worker posts `pointIndex: i`
   * immediately before solving point i (0-based) and `i + 1` after,
   * so while a point is in flight the current point is
   * `min(pointIndex + 1, pointsTotal)` — including the first point,
   * which the old label hid (`pointIndex > 0` gate).
   */
  pointIndex: number;
  pointsTotal: number;
  stage: "meshing" | "loading-native" | "solving";
  /**
   * Tet count estimate from the worker's axis planes (exact for the
   * tensor mesh it then builds). Absent until meshing estimates it.
   */
  tetCount?: number;
}

function stageLabel(progress: FEMProgressInfo): string {
  switch (progress.stage) {
    case "loading-native":
      return "loading solver";
    case "meshing":
      return "meshing";
    case "solving": {
      if (progress.pointsTotal <= 0) return "solving";
      const current = Math.min(progress.pointIndex + 1, progress.pointsTotal);
      return `solving point ${current} of ${progress.pointsTotal}`;
    }
  }
}

/** Elapsed wall time as m:ss, or h:mm:ss past an hour. */
export function formatFEMElapsed(elapsedMs: number): string {
  const totalSeconds = Math.max(0, Math.floor(elapsedMs / 1000));
  const seconds = totalSeconds % 60;
  const minutes = Math.floor(totalSeconds / 60) % 60;
  const hours = Math.floor(totalSeconds / 3600);
  const mm = hours > 0 ? String(minutes).padStart(2, "0") : String(minutes);
  const ss = String(seconds).padStart(2, "0");
  return hours > 0 ? `${hours}:${mm}:${ss}` : `${mm}:${ss}`;
}

/**
 * Running-label detail, e.g.
 * "solving point 1 of 1 · 475,068 tets · elapsed 12:34 · large mesh —
 * a point may take tens of minutes". Callers prefix their own
 * "FEM run in progress — " (or similar).
 */
export function formatFEMProgressDetail(
  progress: FEMProgressInfo | null,
  elapsedMs?: number,
): string {
  const parts: string[] = [progress ? stageLabel(progress) : "starting"];
  if (progress?.tetCount !== undefined) {
    parts.push(`${progress.tetCount.toLocaleString("en-US")} tets`);
  }
  if (elapsedMs !== undefined) {
    parts.push(`elapsed ${formatFEMElapsed(elapsedMs)}`);
  }
  if (progress?.tetCount !== undefined && progress.tetCount > FEM_LARGE_MESH_TETS) {
    parts.push("large mesh — a point may take tens of minutes");
  }
  return parts.join(" · ");
}

/**
 * Watchdog timeout message, naming the last reported stage/point and
 * tet count so a killed long solve is distinguishable from a hang.
 */
export function femTimeoutMessage(
  timeoutMs: number,
  lastProgress: FEMProgressInfo | null | undefined,
): string {
  const minutes = Math.round(timeoutMs / 60000);
  const last = lastProgress
    ? `last stage: ${stageLabel(lastProgress)}` +
      (lastProgress.tetCount !== undefined
        ? `, ${lastProgress.tetCount.toLocaleString("en-US")} tets`
        : "")
    : "no progress was reported";
  return (
    `FEM run timed out after ${minutes} minutes without progress (${last}). ` +
    "A single frequency point is one blocking solve, so a large mesh can " +
    "legitimately run this long; choose a coarser mesh for a faster run."
  );
}
