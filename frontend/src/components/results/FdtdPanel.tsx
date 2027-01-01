/**
 * Minimal FDTD panel: Snyder preset, editable step count, engine
 * selector (Auto/WebGPU/CPU WASM), run/cancel with progress, live
 * provisional snapshots while stepping, and a result summary +
 * Zin/S11 table. Runs through runBrowserFDTD → FDTD worker → Rust
 * fdtd_solver.wasm (+ WebGPU driver when chosen or auto-selected).
 * The result header labels the engine that ran. Provisional
 * snapshots are labelled with their step count and tail ratio and
 * are superseded by the final result; cancelling keeps the last
 * provisional visible, labelled cancelled/provisional.
 */

import { useCallback, useRef, useState } from "react";
import { cancelBrowserFDTD, runBrowserFDTD } from "../../engine/wasm";
import type { FDTDProgressInfo } from "../../engine/wasm";
import {
  FDTDRunAbortedError,
  FDTDRunError,
  SNYDER_FDTD_CELLS,
  SNYDER_FDTD_CELLS_FAR_FIELD,
  SNYDER_FDTD_PRESET,
  fdtdFarFieldToNecPattern,
  type FDTDEngineChoice,
  type FDTDSimulationResult,
} from "../../engine/fdtd";
import { PatternColorScale } from "../ui/ColorScale";
import {
  estimateFdtdSeconds,
  fdtdEngineLabel,
  formatFdtdDuration,
  planFdtdCpuRun,
} from "../../engine/fdtd-fallback";
import {
  applyFdtdProgress,
  cancelFdtdRun,
  failFdtdRun,
  finalResultWarning,
  formatConvergence,
  provisionalGuidance,
  type FdtdPanelRun,
} from "./fdtd-panel-state";

function progressText(progress: FDTDProgressInfo | null): string {
  if (!progress) return "Starting…";
  if (progress.stage === "validating") return "Validating…";
  if (progress.stage === "loading-native") return "Loading solver…";
  const pct = progress.stepsTotal > 0
    ? Math.round((100 * progress.stepsDone) / progress.stepsTotal)
    : 0;
  return `Stepping ${progress.stepsDone.toLocaleString()} / ${progress.stepsTotal.toLocaleString()} (${pct}%)…`;
}

function fmt(value: number | null, digits: number, unit: string): string {
  return value == null || !Number.isFinite(value) ? "—" : `${value.toFixed(digits)} ${unit}`;
}

export function ResultSummary({
  result,
  heading,
  detail,
  final = false,
}: {
  result: FDTDSimulationResult;
  heading: string;
  detail: string;
  /** Final (completed) result: show the short-record warning when
   * the ringdown had not settled. Provisional snapshots carry
   * their own guidance in `detail` instead. */
  final?: boolean;
}) {
  const warning = final ? finalResultWarning(result) : null;
  return (
    <div className="mt-4">
      <div className="flex flex-wrap items-center gap-3 mb-2">
        <h3 className="text-sm font-medium text-text-primary">{heading}</h3>
        <span className="text-xs text-text-secondary">{detail}</span>
      </div>
      {warning && <p className="text-xs text-swr-warning mb-3">{warning}</p>}
      <dl className="text-sm grid grid-cols-2 md:grid-cols-4 gap-2 mb-3">
        {(
          [
            ["Resonant frequency", fmt(result.resonant_frequency_mhz, 1, "MHz")],
            ["Rin at resonance", fmt(result.rin_ohms, 1, "Ω")],
            ["S11 min", fmt(result.s11min_db, 1, "dB")],
            ["−10 dB bandwidth", fmt(result.bandwidth_mhz, 1, "MHz")],
          ] as [string, string][]
        ).map(([label, value]) => (
          <div key={label}>
            <dt className="text-text-secondary">{label}</dt>
            <dd className="text-text-primary">{value}</dd>
          </div>
        ))}
      </dl>
      <FarFieldSummary result={result} />
      <details>
        <summary className="text-sm text-text-secondary cursor-pointer">
          Zin / S11 table ({result.points.length} points)
        </summary>
        <table className="w-full text-sm mt-2">
          <thead>
            <tr className="text-left text-text-secondary">
              <th className="font-medium pr-2">MHz</th>
              <th className="font-medium pr-2">Re(Z) Ω</th>
              <th className="font-medium pr-2">Im(Z) Ω</th>
              <th className="font-medium">S11 dB</th>
            </tr>
          </thead>
          <tbody>
            {result.points.map((point) => (
              <tr key={point.frequency_mhz} className="text-text-primary">
                <td className="pr-2">{point.frequency_mhz.toFixed(1)}</td>
                <td className="pr-2">{point.impedance_real_ohms.toFixed(2)}</td>
                <td className="pr-2">{point.impedance_imag_ohms.toFixed(2)}</td>
                <td>{point.s11_db.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}

/** NTFF far-field numbers (slice 6); pattern itself overlays the
 * 3D view where one exists (parametric builder). */
function FarFieldSummary({ result }: { result: FDTDSimulationResult }) {
  const ff = result.far_field;
  if (!ff) return null;
  if (!ff.available) {
    return (
      <p className="text-sm text-text-secondary mb-3">
        Far-field pattern unavailable: {ff.message ?? "no reason given"}
      </p>
    );
  }
  const pattern = fdtdFarFieldToNecPattern(ff);
  const rows: [string, string][] = [
    ["Max gain", fmt(ff.max_gain_dbi, 2, "dBi")],
    ["Directivity (Dmax)", fmt(ff.max_directivity_dbi, 2, "dBi")],
    [
      "Radiation efficiency",
      ff.radiation_efficiency == null
        ? "—"
        : `${(100 * ff.radiation_efficiency).toFixed(1)} %`,
    ],
    [
      "Peak direction",
      ff.max_gain_theta_deg == null || ff.max_gain_phi_deg == null
        ? "—"
        : `θ ${ff.max_gain_theta_deg.toFixed(0)}°, φ ${ff.max_gain_phi_deg.toFixed(0)}°`,
    ],
  ];
  return (
    <div className="mb-3">
      <div className="flex flex-wrap items-center gap-3 mb-2">
        <h4 className="text-sm font-medium text-text-primary">
          Far field (NTFF) at {ff.frequency_mhz.toFixed(1)} MHz
        </h4>
        {pattern && <PatternColorScale pattern={pattern} />}
      </div>
      <dl className="text-sm grid grid-cols-2 md:grid-cols-4 gap-2">
        {rows.map(([label, value]) => (
          <div key={label}>
            <dt className="text-text-secondary">{label}</dt>
            <dd className="text-text-primary">{value}</dd>
          </div>
        ))}
      </dl>
      {ff.warning && (
        <p className="text-xs text-swr-warning mt-1">{ff.warning}</p>
      )}
      <p className="text-xs text-text-secondary mt-1">
        Gain is IEEE gain (accepted power). NTFF self-check: Huygens-box
        flux / sphere-integrated radiated power ={" "}
        {ff.flux_ratio == null ? "—" : ff.flux_ratio.toFixed(3)} (1.000 is
        exact; the pattern is integrated from the box fields either way).
      </p>
    </div>
  );
}

export function ProvisionalSummary({
  result,
  stepsTotal,
  cancelled,
  history,
}: {
  result: FDTDSimulationResult;
  stepsTotal: number | null;
  cancelled?: boolean;
  /** Earlier snapshots for the convergence delta/estimate line. */
  history?: FDTDSimulationResult[];
}) {
  const ofTotal = stepsTotal ? ` of ${stepsTotal.toLocaleString()}` : "";
  const convergence = formatConvergence(result, history, stepsTotal);
  return (
    <ResultSummary
      result={result}
      heading={cancelled ? "Provisional (cancelled)" : "Provisional (live)"}
      detail={
        `${fdtdEngineLabel(result.engine)} · ${result.steps.toLocaleString()}${ofTotal} steps · ` +
        `tail ${result.tail_ratio.toExponential(2)} — ${provisionalGuidance(result)}` +
        (convergence ? ` · ${convergence}` : "")
      }
    />
  );
}

export function FdtdPanel() {
  const [steps, setSteps] = useState(SNYDER_FDTD_PRESET.steps);
  const [engine, setEngine] = useState<FDTDEngineChoice>("auto");
  const [farField, setFarField] = useState(true);
  const webgpuAvailable = typeof navigator !== "undefined" && "gpu" in navigator;
  const [run, setRun] = useState<FdtdPanelRun>({ status: "idle" });
  const cancelRequestedRef = useRef(false);

  const runSnyder = useCallback(async (overrides?: {
    engine?: FDTDEngineChoice;
    allowLongCpuRun?: boolean;
  }) => {
    cancelRequestedRef.current = false;
    setRun({ status: "running", progress: null });
    const startedAt = performance.now();
    try {
      const result = await runBrowserFDTD(
        {
          ...SNYDER_FDTD_PRESET,
          steps,
          engine: overrides?.engine ?? engine,
          ...(overrides?.allowLongCpuRun ? { allow_long_cpu_run: true } : {}),
          ...(farField ? { far_field: {} } : {}),
        },
        (progress) => {
          setRun((prev) => applyFdtdProgress(prev, progress));
        },
      );
      setRun({ status: "done", result, elapsedMs: performance.now() - startedAt });
    } catch (error) {
      if (cancelRequestedRef.current || error instanceof FDTDRunAbortedError) {
        setRun((prev) => cancelFdtdRun(prev));
        return;
      }
      const message = error instanceof Error ? error.message : String(error);
      setRun((prev) =>
        failFdtdRun(prev, message, {
          stage: error instanceof FDTDRunError ? error.stage : undefined,
          retryOnCpu: error instanceof FDTDRunError && error.retryOnCpu,
        }),
      );
    }
  }, [steps, engine, farField]);

  const cancel = useCallback(() => {
    cancelRequestedRef.current = true;
    cancelBrowserFDTD();
  }, []);

  const running = run.status === "running";
  const headerEngine =
    run.status === "done"
      ? fdtdEngineLabel(run.result.engine)
      : (run.status === "running" || run.status === "cancelled" || run.status === "error") &&
          run.provisional
        ? fdtdEngineLabel(run.provisional.engine)
        : "fdtd";
  const onCpu = engine === "wasm" || (engine === "auto" && !webgpuAvailable);
  // Far-field widens the grid for the NTFF box; estimates and the
  // CPU budget preview must use the widened count (the worker caps
  // against the actual grid either way).
  const estimateCells = farField ? SNYDER_FDTD_CELLS_FAR_FIELD : SNYDER_FDTD_CELLS;
  const cpuPlan = planFdtdCpuRun({ cells: estimateCells, requestedSteps: steps });
  const estimateText = onCpu
    ? cpuPlan.capped
      ? `Estimated CPU time for ${steps.toLocaleString()} steps is ~${formatFdtdDuration(cpuPlan.requestedEstimatedSeconds)}, ` +
        `so the CPU budget will cap the record at ${cpuPlan.steps.toLocaleString()} steps ` +
        `(~${formatFdtdDuration(cpuPlan.estimatedSeconds)}); short-record S11/bandwidth are approximate. ` +
        "After a capped run you can re-run uncapped explicitly."
      : `Estimated CPU time: ~${formatFdtdDuration(cpuPlan.estimatedSeconds)} for ${steps.toLocaleString()} steps.`
    : `Estimated WebGPU time: ~${formatFdtdDuration(estimateFdtdSeconds(estimateCells, steps, "fdtd-webgpu", farField))} ` +
      `for ${steps.toLocaleString()} steps on a desktop-class GPU (hardware varies` +
      `${farField ? "; includes far-field accumulation on the widened grid" : ""}).`;

  return (
    <section className="rounded-lg border border-border bg-surface p-4 mb-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-1">
        <h2 className="text-lg font-semibold text-text-primary">FDTD — Snyder patch</h2>
        <span className="text-xs font-medium text-text-secondary">{headerEngine}</span>
      </div>
      <p className="text-xs text-text-secondary mb-3">
        Time-domain solve of the Snyder preset (28.2084 × 37.5789 mm patch on
        1.575 mm FR-4, εr 4.4) in your browser,{" "}
        {SNYDER_FDTD_PRESET.f_start_mhz}–{SNYDER_FDTD_PRESET.f_stop_mhz} MHz.
        HFSS reference: 2437 MHz, 50 Ω, 54 MHz bandwidth.{" "}
        {estimateText}{" "}
        Provisional results update live while stepping; cancel any time and
        the last provisional stays visible.
        {engine === "auto" && !webgpuAvailable
          ? " This browser does not expose WebGPU, so Auto falls back to the CPU path (labelled on the result)."
          : ""}
      </p>

      <div className="flex flex-wrap items-center gap-3">
        <label className="text-sm text-text-secondary flex items-center gap-2">
          Steps
          <input
            type="number"
            min={1}
            step={1000}
            value={steps}
            onChange={(event) => setSteps(Number(event.target.value))}
            disabled={running}
            className="w-28 bg-surface border border-border rounded px-2 py-1 text-sm text-text-primary"
          />
        </label>
        <label className="text-sm text-text-secondary flex items-center gap-2">
          Engine
          <select
            value={engine}
            onChange={(event) => setEngine(event.target.value as FDTDEngineChoice)}
            disabled={running}
            className="bg-surface border border-border rounded px-2 py-1 text-sm text-text-primary"
          >
            <option value="auto">Auto (WebGPU, else CPU)</option>
            <option value="webgpu">WebGPU only</option>
            <option value="wasm">CPU WASM only</option>
          </select>
        </label>
        <label className="text-sm text-text-secondary flex items-center gap-2">
          <input
            type="checkbox"
            checked={farField}
            onChange={(event) => setFarField(event.target.checked)}
            disabled={running}
          />
          Far-field pattern
        </label>
        <button
          type="button"
          onClick={() => void runSnyder()}
          disabled={running || !Number.isInteger(steps) || steps < 1}
          className="rounded-md border border-accent/40 bg-accent/10 px-3 py-1.5 text-sm font-medium text-accent disabled:opacity-50"
        >
          Run Snyder preset
        </button>
        {running && (
          <>
            <button
              type="button"
              onClick={cancel}
              className="rounded-md border border-border px-3 py-1.5 text-sm text-text-secondary hover:text-text-primary"
            >
              Cancel
            </button>
            <span className="text-sm text-text-secondary">{progressText(run.progress)}</span>
          </>
        )}
        {run.status === "cancelled" && (
          <span className="text-sm text-text-secondary">
            Cancelled{run.progress ? ` at ${run.progress.stepsDone.toLocaleString()} / ${run.progress.stepsTotal.toLocaleString()} steps` : ""}.
          </span>
        )}
        {run.status === "error" && (
          <span className="text-sm text-bad">
            {run.stage ? `[${run.stage}] ` : ""}{run.message}
          </span>
        )}
        {run.status === "error" && run.retryOnCpu && (
          <button
            type="button"
            onClick={() => void runSnyder({ engine: "wasm" })}
            className="rounded-md border border-accent/40 bg-accent/10 px-3 py-1.5 text-sm font-medium text-accent"
          >
            Retry on CPU
          </button>
        )}
      </div>
      {(run.status === "running" || run.status === "cancelled" || run.status === "error") &&
        run.notice && (
          <p className="text-xs text-swr-warning mt-2">{run.notice}</p>
        )}

      {run.status === "running" && run.provisional && (
        <ProvisionalSummary
          result={run.provisional}
          stepsTotal={run.progress?.stepsTotal ?? null}
          history={run.provisionalHistory}
        />
      )}
      {run.status === "cancelled" && run.provisional && (
        <ProvisionalSummary
          result={run.provisional}
          stepsTotal={run.progress?.stepsTotal ?? null}
          history={run.provisionalHistory}
          cancelled
        />
      )}
      {run.status === "error" && run.provisional && (
        <ProvisionalSummary result={run.provisional} stepsTotal={null} history={run.provisionalHistory} />
      )}

      {run.status === "done" && run.result.fallback_notice && (
        <p className="text-xs text-swr-warning mt-2">{run.result.fallback_notice}</p>
      )}
      {run.status === "done" && run.result.requested_steps && (
        <button
          type="button"
          onClick={() => void runSnyder({ engine: "wasm", allowLongCpuRun: true })}
          className="mt-2 rounded-md border border-border px-3 py-1.5 text-sm text-text-secondary hover:text-text-primary"
        >
          Re-run uncapped on CPU ({run.result.requested_steps.toLocaleString()} steps, hours)
        </button>
      )}
      {run.status === "done" && (
        <ResultSummary
          result={run.result}
          final
          heading="Measured (this run)"
          detail={
            `${fdtdEngineLabel(run.result.engine)} (${run.result.engine}) · ${(run.elapsedMs / 1000).toFixed(1)} s · ` +
            `${run.result.cells.toLocaleString()} cells · ` +
            `${run.result.steps.toLocaleString()} steps · tail ` +
            `${run.result.tail_ratio.toExponential(2)}`
          }
        />
      )}
    </section>
  );
}
