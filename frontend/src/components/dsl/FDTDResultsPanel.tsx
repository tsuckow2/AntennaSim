/**
 * FDTDResultsPanel — FDTD outcome under the 3D preview on the
 * parametric builder page, mirroring FEMResultsPanel. While a run is
 * stepping, the latest provisional snapshot (from worker progress)
 * is shown labelled provisional with its step count and tail ratio;
 * cancelling or an error keeps that snapshot visible. A completed
 * run supersedes it with the final result.
 */

import { ImpedanceChart } from "../results/ImpedanceChart";
import { SWRChart } from "../results/SWRChart";
import { ProvisionalSummary, ResultSummary } from "../results/FdtdPanel";
import { useDslStore } from "../../stores/dslStore";
import {
  fdtdResultToFrequencyResults,
  type FDTDSimulationResult,
} from "../../engine/fdtd";
import { fdtdEngineLabel } from "../../engine/fdtd-fallback";
import type { FDTDProgressInfo } from "../../engine/wasm";

function progressText(progress: FDTDProgressInfo | null): string {
  if (!progress) return "starting";
  if (progress.stage === "validating") return "validating";
  if (progress.stage === "loading-native") return "loading solver";
  const pct =
    progress.stepsTotal > 0
      ? Math.round((100 * progress.stepsDone) / progress.stepsTotal)
      : 0;
  return `stepping ${progress.stepsDone.toLocaleString()} / ${progress.stepsTotal.toLocaleString()} (${pct}%)`;
}

function headerText(result: FDTDSimulationResult): string {
  // reference_impedance_ohms is absent on pre-contract results.
  const z0 = result.reference_impedance_ohms ?? 50;
  return (
    `${fdtdEngineLabel(result.engine)} (${result.engine}) · ${result.cells.toLocaleString()} cells · ` +
    `${result.steps.toLocaleString()} steps · ` +
    `tail ${result.tail_ratio.toExponential(2)} · Z0 = ${z0} ohms`
  );
}

export function FDTDResultsPanel() {
  const fdtdStatus = useDslStore((state) => state.fdtdStatus);
  const fdtdResult = useDslStore((state) => state.fdtdResult);
  const fdtdError = useDslStore((state) => state.fdtdError);
  const fdtdProgress = useDslStore((state) => state.fdtdProgress);
  const fdtdProvisional = useDslStore((state) => state.fdtdProvisional);
  const fdtdProvisionalHistory = useDslStore((state) => state.fdtdProvisionalHistory);
  const fdtdNotice = useDslStore((state) => state.fdtdNotice);
  const fdtdErrorStage = useDslStore((state) => state.fdtdErrorStage);
  const fdtdRetryOnCpu = useDslStore((state) => state.fdtdRetryOnCpu);
  const retryFDTDOnCpu = useDslStore((state) => state.retryFDTDOnCpu);

  if (fdtdStatus === "idle" && !fdtdResult && !fdtdProvisional) return null;
  if (fdtdStatus === "running" && !fdtdProvisional) {
    return (
      <div className="p-3 text-xs text-text-secondary">
        FDTD run in progress — {progressText(fdtdProgress)}...
        {fdtdNotice && <p className="text-swr-warning mt-1">{fdtdNotice}</p>}
      </div>
    );
  }
  if (fdtdStatus === "error" && !fdtdResult && !fdtdProvisional) {
    return (
      <div className="p-3 text-xs text-swr-bad">
        FDTD run failed{fdtdErrorStage ? ` [${fdtdErrorStage}]` : ""}: {fdtdError}
        {fdtdRetryOnCpu && (
          <button
            type="button"
            onClick={() => void retryFDTDOnCpu()}
            className="ml-2 rounded border border-accent/40 bg-accent/10 px-2 py-0.5 text-accent"
          >
            Retry on CPU
          </button>
        )}
      </div>
    );
  }

  // A live/last provisional snapshot wins over any older final result
  // until the current run completes and replaces it.
  const provisional = fdtdStatus !== "success" ? fdtdProvisional : null;
  const display = provisional ?? fdtdResult;
  if (!display) return null;
  const data = fdtdResultToFrequencyResults(display);

  return (
    <section className="border-t border-border bg-surface p-3 overflow-y-auto max-h-[48%]">
      <h2 className="text-xs font-semibold text-text-primary">
        FDTD results{" "}
        <span className="font-normal text-text-secondary">
          · {headerText(display)}
          {provisional ? " · provisional" : ""}
        </span>
      </h2>
      {fdtdStatus === "running" && (
        <p className="text-[11px] text-text-secondary mt-1">
          FDTD run in progress — {progressText(fdtdProgress)}...
        </p>
      )}
      {fdtdStatus === "error" && fdtdError && (
        <p className="text-[11px] text-swr-bad mt-1">
          FDTD run failed{fdtdErrorStage ? ` [${fdtdErrorStage}]` : ""}: {fdtdError}
          {fdtdRetryOnCpu && (
            <button
              type="button"
              onClick={() => void retryFDTDOnCpu()}
              className="ml-2 rounded border border-accent/40 bg-accent/10 px-2 py-0.5 text-accent"
            >
              Retry on CPU
            </button>
          )}
        </p>
      )}
      {fdtdNotice && (
        <p className="text-[11px] text-swr-warning mt-1">{fdtdNotice}</p>
      )}
      {fdtdStatus === "success" && display.requested_steps && (
        <button
          type="button"
          onClick={() => void retryFDTDOnCpu(true)}
          className="mt-1 rounded border border-border px-2 py-0.5 text-[11px] text-text-secondary hover:text-text-primary"
        >
          Re-run uncapped on CPU ({display.requested_steps.toLocaleString()} steps, hours)
        </button>
      )}
      {fdtdStatus === "cancelled" && (
        <p className="text-[11px] text-text-secondary mt-1">
          FDTD run cancelled
          {fdtdProgress
            ? ` at ${fdtdProgress.stepsDone.toLocaleString()} / ${fdtdProgress.stepsTotal.toLocaleString()} steps`
            : ""}
          ; {provisional ? "showing the last provisional snapshot" : "previous result is stale"}.
        </p>
      )}
      {provisional ? (
        <ProvisionalSummary
          result={provisional}
          stepsTotal={fdtdProgress?.stepsTotal ?? null}
          cancelled={fdtdStatus === "cancelled"}
          history={fdtdProvisionalHistory}
        />
      ) : (
        <ResultSummary result={display} final heading="Measured (this run)" detail="" />
      )}
      {data.length > 0 && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-3 mt-3">
          <ImpedanceChart data={data} heightClass="h-48" />
          <SWRChart data={data} heightClass="h-48" />
        </div>
      )}
    </section>
  );
}
