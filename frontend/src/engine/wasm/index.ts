/**
 * WasmEngine — SimulationEngine implementation using nec2c compiled to WebAssembly.
 *
 * Runs simulations entirely in the browser via Web Workers:
 * - `simulate` / `simulateAdvanced` → worker.ts
 * - `optimize` → worker-optimizer.ts
 * - `simulateFEM` → worker-fem.ts, `simulateFDTD` → worker-fdtd.ts
 * - `importFile` / `exportFile` → inline (no WASM needed, pure TS parsers)
 *
 * Used when VITE_ENGINE=wasm (GitHub Pages / static deployment).
 */

import type { SimulationResult } from "../../api/nec";
import type {
  SimulationEngine,
  SimulateRequest,
  SimulateAdvancedRequest,
  ImportResult,
  ExportData,
  OptimizationRequest,
  OptimizationProgress,
  OptimizationResult,
} from "../types";
import { parseNecFile } from "../parsers/nec-file";
import { parseMaa } from "../parsers/maa-import";
import { exportMaa } from "../parsers/maa-export";
import { buildCardDeck } from "../parsers/nec-input";
import { FEMRunAbortedError, createStatusOnlyFEMResult, type FEMSimulationRequest, type FEMSimulationResult } from "../fem";
import type { FEMWorkerMessage, FEMWorkerResponse } from "./worker-fem";
import { FDTDRunAbortedError, FDTDRunError, type FDTDSimulationRequest, type FDTDSimulationResult } from "../fdtd";
import type { FDTDWorkerMessage, FDTDWorkerResponse } from "./worker-fdtd";
import type {
  WorkerRequest,
  WorkerResponse,
} from "./worker";
import type {
  OptimizerWorkerRequest,
  OptimizerWorkerResponse,
} from "./worker-optimizer";
import {
  assertSupportedFrequencyMhz,
  assertSupportedFrequencyRange,
} from "../limits";
import {
  FEM_POINT_TIMEOUT_MS,
  femTimeoutMessage,
  type FEMProgressInfo,
} from "../fem-progress";

export { FEM_POINT_TIMEOUT_MS, type FEMProgressInfo };

/**
 * Watchdog for the FDTD worker: maximum time without a progress message
 * before the run is treated as hung. The worker posts progress every
 * chunk of steps, so this only fires on a genuinely stuck solve.
 */
const FDTD_PROGRESS_TIMEOUT_MS = 15 * 60 * 1000;

/** Progress update from the FDTD worker for a single in-flight run. */
export interface FDTDProgressInfo {
  stepsDone: number;
  stepsTotal: number;
  stage: "validating" | "loading-native" | "solving";
  /**
   * Provisional result computed from the partial record so far
   * (live snapshot, throttled to ~4/s by the worker). Present only
   * on some solving updates; `provisional.steps` is the step count
   * it was computed from and its `tail_ratio` shows how far the
   * ringdown has decayed. The resolved final result supersedes it.
   */
  provisional?: FDTDSimulationResult;
  /**
   * Fallback/budget explanation from the worker (Auto fell back
   * to CPU and/or the CPU budget capped the record). Present from
   * the first solving update; also on the final result as
   * `fallback_notice`.
   */
  notice?: string;
}

// ---------------------------------------------------------------------------
// Worker pool (single worker per type, lazy-initialized)
// ---------------------------------------------------------------------------

let simWorker: Worker | null = null;
let optWorker: Worker | null = null;
let femWorker: Worker | null = null;
let femWorkerGeneration = 0;
let fdtdWorker: Worker | null = null;
let fdtdWorkerGeneration = 0;

function getSimWorker(): Worker {
  if (!simWorker) {
    simWorker = new Worker(
      new URL("./worker.ts", import.meta.url),
      { type: "module" },
    );
  }
  return simWorker;
}

function getOptWorker(): Worker {
  if (!optWorker) {
    optWorker = new Worker(
      new URL("./worker-optimizer.ts", import.meta.url),
      { type: "module" },
    );
  }
  return optWorker;
}

function getFemWorker(): Worker {
  if (!femWorker) {
    femWorker = new Worker(new URL("./worker-fem.ts", import.meta.url), { type: "module" });
    femWorkerGeneration += 1;
  }
  return femWorker;
}

function resetFemWorker(): void {
  femWorker?.terminate();
  femWorker = null;
  femWorkerListenerAttached = false;
  getFemWorker();
}

function getFdtdWorker(): Worker {
  if (!fdtdWorker) {
    fdtdWorker = new Worker(new URL("./worker-fdtd.ts", import.meta.url), { type: "module" });
    fdtdWorkerGeneration += 1;
  }
  return fdtdWorker;
}

function resetFdtdWorker(): void {
  fdtdWorker?.terminate();
  fdtdWorker = null;
  fdtdWorkerListenerAttached = false;
  getFdtdWorker();
}

// ---------------------------------------------------------------------------
// Pending request tracking
// ---------------------------------------------------------------------------

/** Map from request ID to { resolve, reject } for pending simulation requests. */
const pendingRequests = new Map<
  string,
  { resolve: (r: SimulationResult) => void; reject: (e: Error) => void }
>();

/** Counter for generating unique request IDs */
let nextRequestId = 0;

function generateId(): string {
  return `req-${++nextRequestId}-${Date.now().toString(36)}`;
}

const pendingFEMRequests = new Map<string, {
  generation: number;
  request: FEMSimulationRequest;
  resolve: (result: FEMSimulationResult) => void;
  reject: (error: Error) => void;
  timeoutId: ReturnType<typeof setTimeout>;
  onProgress?: (progress: FEMProgressInfo) => void;
  /** Last progress seen, so the watchdog message can name where the
   * run was (stage/point/tet count) when it fired. */
  lastProgress?: FEMProgressInfo;
}>();
let femWorkerListenerAttached = false;

function ensureFEMWorkerListener(): void {
  if (femWorkerListenerAttached) return;
  femWorkerListenerAttached = true;
  getFemWorker().addEventListener("message", (event: MessageEvent<FEMWorkerResponse>) => {
    if (event.data.generation !== femWorkerGeneration) return;
    const data = event.data;
    if (data.type === "progress") {
      const pending = pendingFEMRequests.get(data.id);
      if (!pending) return;
      resetFemWatchdog(data.id);
      const progress: FEMProgressInfo = {
        pointIndex: data.point_index,
        pointsTotal: data.points_total,
        stage: data.stage,
        ...(data.tet_count !== undefined ? { tetCount: data.tet_count } : {}),
      };
      pending.lastProgress = progress;
      pending.onProgress?.(progress);
      return;
    }
    const pending = pendingFEMRequests.get(data.id);
    if (!pending) return;
    clearTimeout(pending.timeoutId);
    pendingFEMRequests.delete(data.id);
    if (data.type === "success") pending.resolve(data.result);
    else pending.reject(new Error(data.message));
  });
  getFemWorker().addEventListener("error", (event) => {
    const error = new Error(`FEM worker error: ${event.message}`);
    for (const [id, pending] of pendingFEMRequests) {
      clearTimeout(pending.timeoutId);
      pending.reject(error);
      pendingFEMRequests.delete(id);
    }
    resetFemWorker();
  });
}

function rejectPendingFemRequestsAsAborted(
  kind: "cancelled" | "timeout",
  message: string | ((pending: { lastProgress?: FEMProgressInfo }) => string),
): void {
  for (const [id, pending] of pendingFEMRequests) {
    clearTimeout(pending.timeoutId);
    const text = typeof message === "function" ? message(pending) : message;
    pending.reject(new FEMRunAbortedError(kind, text, createStatusOnlyFEMResult(pending.request, kind, text)));
    pendingFEMRequests.delete(id);
  }
}

/** Start (or restart) the hung-worker watchdog for a pending FEM request. */
function createFemWatchdog(id: string): ReturnType<typeof setTimeout> {
  return setTimeout(() => {
    const pending = pendingFEMRequests.get(id);
    if (!pending || pending.generation !== femWorkerGeneration) return;
    rejectPendingFemRequestsAsAborted(
      "timeout",
      (p) => femTimeoutMessage(FEM_POINT_TIMEOUT_MS, p.lastProgress),
    );
    resetFemWorker();
  }, FEM_POINT_TIMEOUT_MS);
}

function resetFemWatchdog(id: string): void {
  const pending = pendingFEMRequests.get(id);
  if (!pending || pending.generation !== femWorkerGeneration) return;
  clearTimeout(pending.timeoutId);
  pending.timeoutId = createFemWatchdog(id);
}

const pendingFDTDRequests = new Map<string, {
  generation: number;
  request: FDTDSimulationRequest;
  resolve: (result: FDTDSimulationResult) => void;
  reject: (error: Error) => void;
  timeoutId: ReturnType<typeof setTimeout>;
  onProgress?: (progress: FDTDProgressInfo) => void;
}>();
let fdtdWorkerListenerAttached = false;

function ensureFDTDWorkerListener(): void {
  if (fdtdWorkerListenerAttached) return;
  fdtdWorkerListenerAttached = true;
  getFdtdWorker().addEventListener("message", (event: MessageEvent<FDTDWorkerResponse>) => {
    if (event.data.generation !== fdtdWorkerGeneration) return;
    const data = event.data;
    if (data.type === "progress") {
      const pending = pendingFDTDRequests.get(data.id);
      if (!pending) return;
      resetFdtdWatchdog(data.id);
      pending.onProgress?.({
        stepsDone: data.steps_done,
        stepsTotal: data.steps_total,
        stage: data.stage,
        ...(data.snapshot ? { provisional: data.snapshot } : {}),
        ...(data.notice ? { notice: data.notice } : {}),
      });
      return;
    }
    const pending = pendingFDTDRequests.get(data.id);
    if (!pending) return;
    clearTimeout(pending.timeoutId);
    pendingFDTDRequests.delete(data.id);
    if (data.type === "success") pending.resolve(data.result);
    else {
      pending.reject(
        new FDTDRunError(data.stage, data.message, data.retry_on_cpu ?? false),
      );
    }
  });
  getFdtdWorker().addEventListener("error", (event) => {
    const error = new Error(`FDTD worker error: ${event.message}`);
    for (const [id, pending] of pendingFDTDRequests) {
      clearTimeout(pending.timeoutId);
      pending.reject(error);
      pendingFDTDRequests.delete(id);
    }
    resetFdtdWorker();
  });
}

function rejectPendingFdtdRequestsAsAborted(kind: "cancelled" | "timeout", message: string): void {
  for (const [id, pending] of pendingFDTDRequests) {
    clearTimeout(pending.timeoutId);
    pending.reject(new FDTDRunAbortedError(kind, message));
    pendingFDTDRequests.delete(id);
  }
}

/** Start (or restart) the hung-worker watchdog for a pending FDTD request. */
function createFdtdWatchdog(id: string): ReturnType<typeof setTimeout> {
  return setTimeout(() => {
    const pending = pendingFDTDRequests.get(id);
    if (!pending || pending.generation !== fdtdWorkerGeneration) return;
    rejectPendingFdtdRequestsAsAborted(
      "timeout",
      `FDTD run timed out after ${FDTD_PROGRESS_TIMEOUT_MS / 60000} minutes without progress`,
    );
    resetFdtdWorker();
  }, FDTD_PROGRESS_TIMEOUT_MS);
}

function resetFdtdWatchdog(id: string): void {
  const pending = pendingFDTDRequests.get(id);
  if (!pending || pending.generation !== fdtdWorkerGeneration) return;
  clearTimeout(pending.timeoutId);
  pending.timeoutId = createFdtdWatchdog(id);
}

// ---------------------------------------------------------------------------
// Worker message handlers (set up lazily)
// ---------------------------------------------------------------------------

let simWorkerListenerAttached = false;

function ensureSimWorkerListener(): void {
  if (simWorkerListenerAttached) return;
  simWorkerListenerAttached = true;

  getSimWorker().addEventListener("message", (event: MessageEvent<WorkerResponse>) => {
    const msg = event.data;
    const pending = pendingRequests.get(msg.id);
    if (!pending) return;

    pendingRequests.delete(msg.id);

    if (msg.type === "success") {
      pending.resolve(msg.result);
    } else {
      pending.reject(new Error(msg.message));
    }
  });

  getSimWorker().addEventListener("error", (event) => {
    // If the worker crashes, reject all pending requests
    const error = new Error(`Simulation worker error: ${event.message}`);
    for (const [id, pending] of pendingRequests) {
      pending.reject(error);
      pendingRequests.delete(id);
    }
    // Reset worker so it can be re-created
    simWorker = null;
    simWorkerListenerAttached = false;
  });
}

// ---------------------------------------------------------------------------
// Browser FEM entry points (engine-independent)
// ---------------------------------------------------------------------------

/**
 * Run a FEM sweep directly in the browser via the FEM Web Worker.
 *
 * Engine-independent: the worker tries the native Rust H(curl) WASM solver
 * first and falls back to the TypeScript H(curl) reference solver (flagged
 * in the result warnings) when the native module is not published.  This works
 * regardless of the VITE_ENGINE selection, so the parametric page can offer
 * Run FEM even in backend builds.
 */
export function runBrowserFEM(
  request: FEMSimulationRequest,
  onProgress?: (progress: FEMProgressInfo) => void,
): Promise<FEMSimulationResult> {
  ensureFEMWorkerListener();
  const id = generateId();
  const generation = femWorkerGeneration;
  const message: FEMWorkerMessage = {
    type: "fem_simulate",
    id,
    generation,
    request,
  };
  return new Promise<FEMSimulationResult>((resolve, reject) => {
    pendingFEMRequests.set(id, {
      generation,
      request,
      resolve,
      reject,
      timeoutId: createFemWatchdog(id),
      ...(onProgress ? { onProgress } : {}),
    });
    getFemWorker().postMessage(message);
  });
}

/** Cancel any in-flight browser FEM run. */
export function cancelBrowserFEM(): void {
  rejectPendingFemRequestsAsAborted("cancelled", "FEM run cancelled");
  resetFemWorker();
}

// ---------------------------------------------------------------------------
// Browser FDTD entry points (engine-independent)
// ---------------------------------------------------------------------------

/**
 * Run an FDTD simulation directly in the browser via the FDTD Web Worker
 * (Rust fdtd_solver.wasm; no fallback — a load failure is a clear error).
 * Engine-independent like runBrowserFEM, so pages can offer it in any build.
 */
export function runBrowserFDTD(
  request: FDTDSimulationRequest,
  onProgress?: (progress: FDTDProgressInfo) => void,
): Promise<FDTDSimulationResult> {
  ensureFDTDWorkerListener();
  const id = generateId();
  const generation = fdtdWorkerGeneration;
  const message: FDTDWorkerMessage = {
    type: "fdtd_simulate",
    id,
    generation,
    request,
  };
  return new Promise<FDTDSimulationResult>((resolve, reject) => {
    pendingFDTDRequests.set(id, {
      generation,
      request,
      resolve,
      reject,
      timeoutId: createFdtdWatchdog(id),
      ...(onProgress ? { onProgress } : {}),
    });
    getFdtdWorker().postMessage(message);
  });
}

/** Cancel any in-flight browser FDTD run. */
export function cancelBrowserFDTD(): void {
  rejectPendingFdtdRequestsAsAborted("cancelled", "FDTD run cancelled");
  resetFdtdWorker();
}

// ---------------------------------------------------------------------------
// WasmEngine
// ---------------------------------------------------------------------------

export class WasmEngine implements SimulationEngine {
  cancelFEM(): void {
    cancelBrowserFEM();
  }

  async simulateFEM(request: FEMSimulationRequest): Promise<FEMSimulationResult> {
    return runBrowserFEM(request);
  }

  cancelFDTD(): void {
    cancelBrowserFDTD();
  }

  async simulateFDTD(request: FDTDSimulationRequest): Promise<FDTDSimulationResult> {
    return runBrowserFDTD(request);
  }

  /**
   * V1: Basic simulation (template mode, single excitation).
   *
   * Converts to a SimulateAdvancedRequest and delegates to simulateAdvanced.
   */
  async simulate(request: SimulateRequest): Promise<SimulationResult> {
    const advancedRequest: SimulateAdvancedRequest = {
      wires: request.wires,
      excitations: [
        {
          wire_tag: request.excitation.wire_tag,
          segment: request.excitation.segment,
          voltage_real: request.excitation.voltage_real,
          voltage_imag: request.excitation.voltage_imag,
        },
      ],
      ground: request.ground,
      frequency: request.frequency,
      frequencySegments: request.frequencySegments,
      compute_currents: true,
      near_field: {
        plane: "horizontal",
        height_m: 1.8,
        extent_m: 20.0,
        resolution_m: 0.5,
      },
      pattern_step: request.patternStep,
      comment: "AntennaSim simulation",
    };

    return this.simulateAdvanced(advancedRequest);
  }

  /**
   * V2: Advanced simulation (editor mode).
   *
   * Sends the request to the simulation Web Worker and awaits the result.
   */
  async simulateAdvanced(
    request: SimulateAdvancedRequest,
  ): Promise<SimulationResult> {
    assertSupportedFrequencyRange(request.frequency, request.frequencySegments);
    ensureSimWorkerListener();

    const id = generateId();

    const message: WorkerRequest = {
      type: "simulate",
      id,
      request,
    };

    return new Promise<SimulationResult>((resolve, reject) => {
      pendingRequests.set(id, { resolve, reject });
      getSimWorker().postMessage(message);
    });
  }

  /**
   * Import a .nec or .maa file.
   *
   * Runs entirely on the main thread using the TS parsers (no WASM needed).
   */
  async importFile(
    content: string,
    format: "nec" | "maa",
  ): Promise<ImportResult> {
    if (format === "nec") {
      return parseNecFile(content);
    } else {
      return parseMaa(content);
    }
  }

  /**
   * Export to .nec or .maa format.
   *
   * Runs entirely on the main thread using the TS generators.
   */
  async exportFile(data: ExportData, format: "nec" | "maa"): Promise<string> {
    if (format === "maa") {
      const centerFreq =
        (data.frequency_start_mhz + data.frequency_stop_mhz) / 2;
      return exportMaa(
        data.title,
        data.wires,
        data.excitations,
        data.loads,
        centerFreq,
      );
    }

    // NEC format: use buildCardDeck to generate the card deck
    const cardDeck = buildCardDeck({
      wires: data.wires,
      excitations: data.excitations,
      ground: data.ground,
      frequency: {
        start_mhz: data.frequency_start_mhz,
        stop_mhz: data.frequency_stop_mhz,
        steps: data.frequency_steps,
      },
      loads: data.loads,
      transmission_lines: data.transmission_lines,
      compute_currents: true,
      comment: data.title || "AntennaSim export",
    });
    return cardDeck;
  }

  /**
   * Run optimizer with progress callback.
   *
   * Spawns a dedicated Web Worker that runs Nelder-Mead with WASM simulations.
   * Returns a cancel function and a result promise.
   */
  async optimize(
    request: OptimizationRequest,
    onProgress: (progress: OptimizationProgress) => void,
  ): Promise<{ result: Promise<OptimizationResult>; cancel: () => void }> {
    assertSupportedFrequencyMhz(
      request.frequency_start_mhz,
      "Optimizer start frequency",
    );
    assertSupportedFrequencyMhz(
      request.frequency_stop_mhz,
      "Optimizer stop frequency",
    );
    if (request.target_frequency_mhz !== undefined) {
      assertSupportedFrequencyMhz(
        request.target_frequency_mhz,
        "Optimizer target frequency",
      );
    }
    // Create a fresh optimizer worker for each run
    // (we terminate the old one if present to free resources)
    if (optWorker) {
      optWorker.terminate();
      optWorker = null;
    }

    const worker = getOptWorker();
    const id = generateId();

    let cancel = () => {
      const cancelMsg: OptimizerWorkerRequest = { type: "cancel", id };
      worker.postMessage(cancelMsg);
    };

    const resultPromise = new Promise<OptimizationResult>(
      (resolve, reject) => {
        const handleMessage = (event: MessageEvent<OptimizerWorkerResponse>) => {
          const msg = event.data;
          if (msg.id !== id) return;

          switch (msg.type) {
            case "progress":
              onProgress(msg.data);
              break;
            case "result":
              cleanup();
              resolve(msg.data);
              break;
            case "error":
              cleanup();
              reject(new Error(msg.message));
              break;
          }
        };

        const handleError = (event: ErrorEvent) => {
          cleanup();
          reject(new Error(`Optimizer worker error: ${event.message}`));
        };

        const cleanup = () => {
          worker.removeEventListener("message", handleMessage);
          worker.removeEventListener("error", handleError);
        };

        worker.addEventListener("message", handleMessage);
        worker.addEventListener("error", handleError);

        cancel = () => {
          const cancelMsg: OptimizerWorkerRequest = { type: "cancel", id };
          worker.postMessage(cancelMsg);
          cleanup();
          reject(new Error("Optimization cancelled"));
        };
      },
    );

    // Send the start message
    const startMsg: OptimizerWorkerRequest = {
      type: "start",
      id,
      request,
    };
    worker.postMessage(startMsg);

    return { result: resultPromise, cancel };
  }
}
