/**
 * FDTD Web Worker — runs the Rust FDTD solver WASM module
 * (`${BASE_URL}wasm/fdtd_solver.wasm`) off the main thread.
 *
 * Mirrors the FEM worker protocol (worker-fem.ts): id + generation on
 * every message so the coordinator in index.ts can drop stale replies
 * after a cancel/timeout worker reset. Unlike FEM (one blocking call
 * per frequency point), the FDTD module exposes a session API, so the
 * worker steps the session in chunks and posts progress between them.
 *
 * There is no fallback solver: if the WASM module fails to load, the
 * run fails with a clear loading-native error.
 *
 * Engine selection (request.engine, default "auto"): "wasm" steps
 * the session on the CPU; "webgpu" requires navigator.gpu and steps
 * on the GPU via fdtd-gpu.ts (Rust describes the buffers, the driver
 * dispatches, Rust extracts the DFT from the returned record);
 * "auto" uses WebGPU when present with an available adapter, and
 * falls back to the CPU otherwise (absent navigator.gpu or a null
 * adapter), labelled by result.engine + result.fallback_notice.
 * A WebGPU run that starts and then fails (device lost, validation
 * error, limit) is a clear staged error flagged retry-on-CPU for
 * the UI to offer — never a silent CPU substitution.
 *
 * CPU runs are budget-capped (slice 4, engine/fdtd-fallback.ts):
 * the record is shortened to ~30 estimated minutes unless the
 * request sets allow_long_cpu_run, with the cap labelled on the
 * result. The grid itself is not coarsened.
 */

import {
  validateFDTDRequest,
  type FDTDEngineChoice,
  type FDTDRunStage,
  type FDTDSimulationRequest,
  type FDTDSimulationResult,
} from "../fdtd";
import { fdtdCappedRecordNote, planFdtdCpuRun } from "../fdtd-fallback";
import { detectDevice, memoryBudgets } from "../device";
import {
  acquireFdtdGpuDevice,
  FDTDGpuUnavailableError,
  parseFdtdGpuDescriptor,
  runFdtdWebGPU,
  type FDTDGpuDescriptor,
  type GpuLike,
} from "./fdtd-gpu";

export type FDTDStage = FDTDRunStage;

export interface FDTDWorkerMessage {
  type: "fdtd_simulate";
  id: string;
  generation: number;
  request: FDTDSimulationRequest;
}

/** Mesh-view request: derive the grid only, return its axes. */
export interface FDTDGridPreviewMessage {
  type: "fdtd_grid_preview";
  id: string;
  request: FDTDSimulationRequest;
}

export interface FDTDGridPreviewResponse {
  type: "grid_preview";
  id: string;
  preview?: import("../../components/dsl/meshView").FDTDGridPreview;
  message?: string;
}

export interface FDTDWorkerSuccess {
  type: "success";
  id: string;
  generation: number;
  result: FDTDSimulationResult;
}

export interface FDTDWorkerError {
  type: "error";
  id: string;
  generation: number;
  message: string;
  stage: FDTDStage;
  /** True when offering a user-clicked retry on CPU makes sense. */
  retry_on_cpu?: boolean;
}

export interface FDTDWorkerProgress {
  type: "progress";
  id: string;
  generation: number;
  steps_done: number;
  steps_total: number;
  stage: FDTDStage;
  /**
   * Provisional result from the partial record so far (live
   * snapshot), present on throttled chunk boundaries while solving.
   * `snapshot.steps` is the step count it was computed from; the
   * final result arrives with the success message and supersedes
   * every snapshot.
   */
  snapshot?: FDTDSimulationResult;
  /**
   * Fallback/budget explanation (Auto fell back to CPU and/or the
   * CPU budget capped the record), present from the first solving
   * update so the panel can label the run while it steps.
   */
  notice?: string;
}

export type FDTDWorkerResponse = FDTDWorkerSuccess | FDTDWorkerError | FDTDWorkerProgress;

/** Raw exports of the Rust FDTD module (see engine/fdtd.ts contract). */
export interface FDTDExports {
  memory: WebAssembly.Memory;
  fdtd_solver_alloc(len: number): number;
  fdtd_solver_free(ptr: number): void;
  /** Returns a session handle, or 0 on failure (see last_error). */
  fdtd_session_create(reqPtr: number, reqLen: number): number;
  /** Advance up to n steps; returns total steps completed so far. */
  fdtd_session_step(handle: number, n: number): number;
  fdtd_session_total(handle: number): number;
  /**
   * Writes the GPU descriptor JSON ptr/len as u32s at
   * outPtr/outLenPtr; returns 0 on success (see last_error).
   */
  fdtd_session_gpu_describe(handle: number, outPtr: number, outLenPtr: number): number;
  /**
   * Import a GPU-stepped probe record (nSteps rows of `stride` f32
   * at ptr) for DFT extraction; returns 0 on success.
   */
  fdtd_session_import_probe(
    handle: number,
    ptr: number,
    nSteps: number,
    stride: number,
  ): number;
  /**
   * Import GPU-accumulated NTFF sums (len f32 at ptr, accumulated
   * over nSteps steps); returns 0 on success.
   */
  fdtd_session_import_ntff(
    handle: number,
    ptr: number,
    len: number,
    nSteps: number,
  ): number;
  /** Writes result ptr/len as u32s at outPtr/outLenPtr. */
  fdtd_session_result(handle: number, outPtr: number, outLenPtr: number): number;
  /** Writes grid-preview JSON ptr/len as u32s at outPtr/outLenPtr. */
  fdtd_session_grid_preview(handle: number, outPtr: number, outLenPtr: number): number;
  fdtd_session_free(handle: number): void;
  fdtd_solver_last_error_len(): number;
  fdtd_solver_last_error_copy(dst: number, cap: number): number;
}

/** Steps per chunk between progress posts / event-loop yields. */
export const FDTD_CHUNK_STEPS = 2000;

class FDTDStagedError extends Error {
  stage: FDTDStage;
  /** Offer a user-clicked CPU retry (GPU failure after selection). */
  retryOnCpu: boolean;
  /** GPU never started (no adapter): "auto" may fall back to CPU. */
  gpuUnavailable: boolean;

  constructor(
    stage: FDTDStage,
    message: string,
    options: { retryOnCpu?: boolean; gpuUnavailable?: boolean } = {},
  ) {
    super(message);
    this.name = "FDTDStagedError";
    this.stage = stage;
    this.retryOnCpu = options.retryOnCpu ?? false;
    this.gpuUnavailable = options.gpuUnavailable ?? false;
  }
}

const REQUIRED_EXPORTS = [
  "memory",
  "fdtd_solver_alloc",
  "fdtd_solver_free",
  "fdtd_session_create",
  "fdtd_session_step",
  "fdtd_session_total",
  "fdtd_session_gpu_describe",
  "fdtd_session_import_probe",
  "fdtd_session_import_ntff",
  "fdtd_session_result",
  "fdtd_session_grid_preview",
  "fdtd_session_free",
  "fdtd_solver_last_error_len",
  "fdtd_solver_last_error_copy",
] as const;

/**
 * Build an import object for whatever the module declares. The Rust
 * cdylib is expected to import nothing; if it does declare imports
 * (e.g. an `env` shim), memory/global/table imports get real objects
 * and function imports get stubs that throw a clear error if actually
 * called, rather than failing instantiation with an opaque LinkError.
 */
function stubImports(module: WebAssembly.Module): WebAssembly.Imports {
  const imports: WebAssembly.Imports = {};
  for (const entry of WebAssembly.Module.imports(module)) {
    const namespace = (imports[entry.module] ??= {});
    switch (entry.kind) {
      case "memory":
        namespace[entry.name] = new WebAssembly.Memory({ initial: 256 });
        break;
      case "global":
        namespace[entry.name] = new WebAssembly.Global({ value: "i32", mutable: true }, 0);
        break;
      case "table":
        namespace[entry.name] = new WebAssembly.Table({ initial: 0, element: "anyfunc" });
        break;
      default:
        namespace[entry.name] = () => {
          throw new Error(
            `FDTD WASM module called unsupported import ${entry.module}.${entry.name}`,
          );
        };
    }
  }
  return imports;
}

async function loadNativeModule(): Promise<FDTDExports> {
  const base = import.meta.env.BASE_URL;
  const url = `${base}wasm/fdtd_solver.wasm`;
  let bytes: ArrayBuffer;
  try {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`fetch ${url} failed (${response.status})`);
    }
    bytes = await response.arrayBuffer();
  } catch (error) {
    throw new FDTDStagedError(
      "loading-native",
      `Native FDTD solver failed to load (${error instanceof Error ? error.message : String(error)}). ` +
        "FDTD requires the Rust fdtd_solver.wasm artifact; check that the wasm artifacts are deployed.",
    );
  }
  let instance: WebAssembly.Instance;
  try {
    const module = await WebAssembly.compile(bytes);
    instance = await WebAssembly.instantiate(module, stubImports(module));
  } catch (error) {
    throw new FDTDStagedError(
      "loading-native",
      `Native FDTD solver failed to load (${error instanceof Error ? error.message : String(error)}). ` +
        "FDTD requires the Rust fdtd_solver.wasm artifact; check that the wasm artifacts are deployed.",
    );
  }
  const exports = instance.exports as unknown as Partial<FDTDExports>;
  const missing = REQUIRED_EXPORTS.filter((name) => exports[name] === undefined);
  if (missing.length > 0) {
    throw new FDTDStagedError(
      "loading-native",
      `Native FDTD solver failed to load (fdtd_solver.wasm is missing exports: ${missing.join(", ")}).`,
    );
  }
  return exports as FDTDExports;
}

// Cache the instantiated module across runs in this worker; a failed
// load is not cached so a later run can retry. Cancel/timeout in
// index.ts terminates the worker, which drops the cache with it.
let modulePromise: Promise<FDTDExports> | null = null;

function getModule(): Promise<FDTDExports> {
  if (!modulePromise) {
    modulePromise = loadNativeModule().catch((error: unknown) => {
      modulePromise = null;
      throw error;
    });
  }
  return modulePromise;
}

function lastError(exports: FDTDExports): string {
  try {
    const len = exports.fdtd_solver_last_error_len();
    if (!len) return "";
    const ptr = exports.fdtd_solver_alloc(len);
    if (!ptr) return "";
    try {
      const copied = exports.fdtd_solver_last_error_copy(ptr, len);
      const bytes = new Uint8Array(exports.memory.buffer, ptr, Math.min(copied, len));
      return new TextDecoder().decode(bytes.slice());
    } finally {
      exports.fdtd_solver_free(ptr);
    }
  } catch {
    return "";
  }
}

type FDTDProgressCallback = (
  stepsDone: number,
  stepsTotal: number,
  stage: FDTDStage,
  snapshot?: FDTDSimulationResult,
  notice?: string,
) => void;

/**
 * Minimum milliseconds between live snapshots (provisional results
 * computed from the partial record). 250 ms caps panel updates at
 * ~4/s; the first completed chunk snapshots immediately. Snapshot
 * cost is negligible next to stepping: the Rust DFT is
 * O(n_freq · steps_done) (~1.8M multiply-adds for the full Snyder
 * record) plus, on the GPU path, a partial-record copy of
 * 16 B/step done. Snapshot failures are best-effort — a failed
 * snapshot is skipped, never fails the run; the final result read
 * remains authoritative.
 */
export const FDTD_SNAPSHOT_INTERVAL_MS = 250;

export interface FDTDSnapshotOptions {
  /** Override the snapshot throttle (tests use 0 / Infinity). */
  snapshotIntervalMs?: number;
  /** Clock for throttling/adaptive chunking (tests inject a fake). */
  now?: () => number;
}

/**
 * Create a session from the JSON request. The engine choice is a
 * worker-level concern and is stripped before the request reaches
 * Rust, whose request schema does not know it.
 */
function createSession(exports: FDTDExports, request: FDTDSimulationRequest): number {
  const { engine: _engine, allow_long_cpu_run: _allowLong, ...rest } = request;
  const rustRequest = {
    ...rest,
    max_cells: rest.max_cells ?? memoryBudgets(detectDevice()).fdtdMaxCells,
  };
  const requestBytes = new TextEncoder().encode(JSON.stringify(rustRequest));
  const reqPtr = exports.fdtd_solver_alloc(requestBytes.byteLength);
  if (!reqPtr) {
    throw new FDTDStagedError("solving", "FDTD solver failed to allocate the request buffer");
  }
  let handle = 0;
  try {
    new Uint8Array(exports.memory.buffer).set(requestBytes, reqPtr);
    handle = exports.fdtd_session_create(reqPtr, requestBytes.byteLength);
  } finally {
    exports.fdtd_solver_free(reqPtr);
  }
  if (!handle) {
    const detail = lastError(exports);
    throw new FDTDStagedError(
      "solving",
      `FDTD solver failed to create a session${detail ? `: ${detail}` : ""}`,
    );
  }
  return handle;
}

/** Read a ptr/len JSON string out of the module via an FFI call. */
function readJsonViaSlots(
  exports: FDTDExports,
  what: string,
  call: (outPtr: number, outLenPtr: number) => number,
): unknown {
  const outSlotsPtr = exports.fdtd_solver_alloc(8);
  if (!outSlotsPtr) {
    throw new FDTDStagedError("solving", `FDTD solver failed to allocate the ${what} slots`);
  }
  let ptr = 0;
  let len = 0;
  let code = 0;
  try {
    code = call(outSlotsPtr, outSlotsPtr + 4);
    const view = new DataView(exports.memory.buffer);
    ptr = view.getUint32(outSlotsPtr, true);
    len = view.getUint32(outSlotsPtr + 4, true);
  } finally {
    exports.fdtd_solver_free(outSlotsPtr);
  }
  if (!ptr || !len) {
    const detail = lastError(exports);
    throw new FDTDStagedError(
      "solving",
      `FDTD solver returned no ${what} (code ${code})${detail ? `: ${detail}` : ""}`,
    );
  }
  let text: string;
  try {
    const bytes = new Uint8Array(exports.memory.buffer, ptr, len);
    text = new TextDecoder().decode(bytes.slice());
  } finally {
    exports.fdtd_solver_free(ptr);
  }
  try {
    return JSON.parse(text) as unknown;
  } catch {
    throw new FDTDStagedError("solving", `FDTD solver returned a non-JSON ${what}`);
  }
}

/** Read and validate the session's JSON result. */
function readSessionResult(
  exports: FDTDExports,
  handle: number,
): FDTDSimulationResult {
  const parsed = readJsonViaSlots(exports, "result", (outPtr, outLenPtr) =>
    exports.fdtd_session_result(handle, outPtr, outLenPtr),
  );
  if (parsed !== null && typeof parsed === "object" && "error" in parsed) {
    const message = (parsed as { error: unknown }).error;
    throw new FDTDStagedError(
      "solving",
      `FDTD solver error: ${typeof message === "string" ? message : JSON.stringify(message)}`,
    );
  }
  const result = parsed as FDTDSimulationResult;
  if (!result || !Array.isArray(result.points)) {
    throw new FDTDStagedError("solving", "FDTD solver result is missing its points array");
  }
  return result;
}

/** Target wall time per CPU chunk when chunking adaptively. */
const FDTD_CPU_CHUNK_TARGET_MS = 500;

/**
 * Drive one session on the CPU: create from the JSON request, step
 * in chunks (yielding between chunks so progress posts flush), then
 * read the JSON result. Exported for unit tests, which drive it
 * with a fake module instead of the real artifact.
 *
 * Live snapshots: at throttled chunk boundaries the provisional
 * result is read from the live session (`fdtd_session_result` is
 * callable mid-run and does not perturb stepping — verified in the
 * Rust tests) and attached to the progress callback.
 *
 * Chunking: an explicit `chunkSteps` is used verbatim. Otherwise
 * chunks adapt to ~500 ms of stepping (starting at 4 steps, capped
 * at FDTD_CHUNK_STEPS): at the Snyder mesh's ~3 steps/s a fixed
 * 2000-step chunk would hide progress and snapshots for ~10
 * minutes, while small grids still reach large chunks quickly.
 */
export async function runFDTDSession(
  exports: FDTDExports,
  request: FDTDSimulationRequest,
  onProgress: FDTDProgressCallback,
  chunkSteps?: number,
  options: FDTDSnapshotOptions = {},
): Promise<FDTDSimulationResult> {
  const handle = createSession(exports, request);
  try {
    const total = exports.fdtd_session_total(handle) || request.steps;
    const now = options.now ?? (() => performance.now());
    const snapshotIntervalMs = options.snapshotIntervalMs ?? FDTD_SNAPSHOT_INTERVAL_MS;
    let lastSnapshotAt = Number.NEGATIVE_INFINITY;
    let chunk = chunkSteps ?? Math.min(4, total);
    let done = 0;
    onProgress(0, total, "solving");
    while (done < total) {
      const chunkStartedAt = now();
      const advanced = exports.fdtd_session_step(handle, Math.min(chunk, total - done));
      if (advanced <= done) {
        const detail = lastError(exports);
        throw new FDTDStagedError(
          "solving",
          `FDTD solver stalled at step ${done} of ${total}${detail ? `: ${detail}` : ""}`,
        );
      }
      const stepped = advanced - done;
      done = advanced;
      if (chunkSteps === undefined && done < total) {
        const elapsedMs = now() - chunkStartedAt;
        chunk =
          elapsedMs > 0
            ? Math.max(
                1,
                Math.min(
                  FDTD_CHUNK_STEPS,
                  Math.round((stepped * FDTD_CPU_CHUNK_TARGET_MS) / elapsedMs),
                ),
              )
            : FDTD_CHUNK_STEPS;
      }
      let snapshot: FDTDSimulationResult | undefined;
      if (done < total && now() - lastSnapshotAt >= snapshotIntervalMs) {
        lastSnapshotAt = now();
        try {
          snapshot = readSessionResult(exports, handle);
        } catch {
          snapshot = undefined; // best-effort; final read is authoritative
        }
      }
      onProgress(done, total, "solving", snapshot);
      if (done < total) {
        // Yield so the progress message flushes before the next chunk.
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    }

    return readSessionResult(exports, handle);
  } finally {
    exports.fdtd_session_free(handle);
  }
}

/** Steps per GPU chunk between progress posts. */
export const FDTD_GPU_CHUNK_STEPS = 64;

/**
 * Drive one session on the GPU: Rust describes the buffers, the
 * WebGPU driver steps the record, Rust extracts the DFT from it.
 * Exported for unit tests (fake module + fake GPU). Any failure is
 * a solving-stage error; there is no CPU substitution here.
 */
/** Copy a GPU probe record into WASM memory and import it. */
function importProbeRecord(
  exports: FDTDExports,
  handle: number,
  record: Float32Array,
  nSteps: number,
): void {
  const recordPtr = exports.fdtd_solver_alloc(record.byteLength);
  if (!recordPtr) {
    throw new FDTDStagedError(
      "solving",
      "FDTD solver failed to allocate the probe record buffer",
    );
  }
  let importCode: number;
  try {
    new Float32Array(exports.memory.buffer, recordPtr, record.length).set(record);
    importCode = exports.fdtd_session_import_probe(handle, recordPtr, nSteps, 4);
  } finally {
    exports.fdtd_solver_free(recordPtr);
  }
  if (importCode !== 0) {
    const detail = lastError(exports);
    throw new FDTDStagedError(
      "solving",
      `FDTD solver rejected the GPU probe record (code ${importCode})${detail ? `: ${detail}` : ""}`,
    );
  }
}

/** Copy GPU NTFF accumulators into WASM memory and import them. */
function importNtffAccumulators(
  exports: FDTDExports,
  handle: number,
  acc: Float32Array,
  nSteps: number,
): void {
  const ptr = exports.fdtd_solver_alloc(acc.byteLength);
  if (!ptr) {
    throw new FDTDStagedError(
      "solving",
      "FDTD solver failed to allocate the NTFF accumulator buffer",
    );
  }
  let importCode: number;
  try {
    new Float32Array(exports.memory.buffer, ptr, acc.length).set(acc);
    importCode = exports.fdtd_session_import_ntff(handle, ptr, acc.length, nSteps);
  } finally {
    exports.fdtd_solver_free(ptr);
  }
  if (importCode !== 0) {
    const detail = lastError(exports);
    throw new FDTDStagedError(
      "solving",
      `FDTD solver rejected the GPU NTFF accumulators (code ${importCode})${detail ? `: ${detail}` : ""}`,
    );
  }
}

export async function runFDTDWebGPUSession(
  exports: FDTDExports,
  request: FDTDSimulationRequest,
  onProgress: FDTDProgressCallback,
  gpu: GpuLike,
  chunkSteps: number = FDTD_GPU_CHUNK_STEPS,
  options: FDTDSnapshotOptions = {},
): Promise<FDTDSimulationResult> {
  const handle = createSession(exports, request);
  try {
    let descriptor: FDTDGpuDescriptor;
    try {
      const parsed = readJsonViaSlots(exports, "GPU descriptor", (outPtr, outLenPtr) =>
        exports.fdtd_session_gpu_describe(handle, outPtr, outLenPtr),
      );
      descriptor = parseFdtdGpuDescriptor(parsed);
    } catch (error) {
      if (error instanceof FDTDStagedError) throw error;
      throw new FDTDStagedError(
        "solving",
        `FDTD WebGPU setup failed: ${error instanceof Error ? error.message : String(error)}`,
      );
    }

    let record: Float32Array;
    let ntffAcc: Float32Array | undefined;
    let device: Awaited<ReturnType<typeof acquireFdtdGpuDevice>> | undefined;
    try {
      device = await acquireFdtdGpuDevice(gpu, descriptor);
      const gpuResult = await runFdtdWebGPU(
        device,
        descriptor,
        // Views are re-derived from memory.buffer at each call: WASM
        // memory growth detaches earlier views, and the driver calls
        // this immediately before the matching writeBuffer.
        (entry) =>
          entry.elem === "f32"
            ? new Float32Array(exports.memory.buffer, entry.ptr, entry.len)
            : entry.elem === "u32"
              ? new Uint32Array(exports.memory.buffer, entry.ptr, entry.len)
              : new Uint8Array(exports.memory.buffer, entry.ptr, entry.len),
        {
          chunkSteps,
          onProgress: (done, total) => onProgress(done, total, "solving"),
          snapshotIntervalMs: options.snapshotIntervalMs ?? FDTD_SNAPSHOT_INTERVAL_MS,
          ...(options.now ? { now: options.now } : {}),
          // Live snapshot: import the partial record into this
          // session as scratch (a second session would double the
          // ~445 MB WASM allocation; the final import below
          // overwrites the scratch series, and the GPU record
          // itself is only read). Best-effort: a failed snapshot
          // reports plain progress and never fails the run.
          onSnapshot: (prefix, done, total) => {
            let snapshot: FDTDSimulationResult | undefined;
            try {
              importProbeRecord(exports, handle, prefix, done);
              snapshot = readSessionResult(exports, handle);
            } catch {
              snapshot = undefined;
            }
            onProgress(done, total, "solving", snapshot);
          },
        },
      );
      record = gpuResult.record;
      ntffAcc = gpuResult.ntffAcc;
    } catch (error) {
      // Classify for the caller: no-adapter (GPU never started,
      // "auto" may fall back) vs everything else (run failed;
      // offer a user-clicked CPU retry, never auto-substitute).
      throw new FDTDStagedError(
        "solving",
        `FDTD WebGPU run failed: ${error instanceof Error ? error.message : String(error)}`,
        {
          gpuUnavailable: error instanceof FDTDGpuUnavailableError,
          retryOnCpu: true,
        },
      );
    } finally {
      device?.destroy?.();
    }

    importProbeRecord(exports, handle, record, descriptor.total_steps);
    if (ntffAcc) {
      importNtffAccumulators(exports, handle, ntffAcc, descriptor.total_steps);
    }
    const result = readSessionResult(exports, handle);
    if (result.engine !== "fdtd-webgpu") {
      throw new FDTDStagedError(
        "solving",
        `FDTD solver labelled a WebGPU run as ${JSON.stringify(result.engine)}`,
      );
    }
    return result;
  } finally {
    exports.fdtd_session_free(handle);
  }
}

/**
 * Resolve the engine choice against WebGPU presence. "webgpu"
 * without navigator.gpu is a clear solving error (retry-on-CPU
 * offer attached); "auto" without it is the CPU fallback path.
 * Adapter availability is only known once the GPU session asks,
 * so "auto" with navigator.gpu present resolves to "webgpu" here
 * and falls back in solveFDTDWithModule if no adapter exists.
 */
export function selectFdtdEngine(
  choice: FDTDEngineChoice,
  gpuAvailable: boolean,
): "webgpu" | "wasm" {
  if (choice === "wasm") return "wasm";
  if (gpuAvailable) return "webgpu";
  if (choice === "webgpu") {
    throw new FDTDStagedError(
      "solving",
      "FDTD engine \"webgpu\" was requested but WebGPU (navigator.gpu) is not available " +
        "in this browser; choose Auto or CPU WASM, or use a WebGPU-capable browser",
      { retryOnCpu: true },
    );
  }
  return "wasm";
}

/**
 * Run a request on the CPU under the slice-4 budget: probe the
 * grid size with a throwaway session, shorten the record to the
 * budget unless the user allowed a long run, and label any
 * fallback/cap on progress, snapshots, and the final result.
 * `fallbackReason` explains why Auto landed on CPU, when it did.
 * Exported for tests.
 */
export async function runFDTDCpuBudgeted(
  exports: FDTDExports,
  request: FDTDSimulationRequest,
  onProgress: FDTDProgressCallback,
  fallbackReason?: string,
): Promise<FDTDSimulationResult> {
  const probeHandle = createSession(exports, request);
  let cells: number;
  try {
    cells = readSessionResult(exports, probeHandle).cells;
  } finally {
    exports.fdtd_session_free(probeHandle);
  }
  const plan = planFdtdCpuRun({
    cells,
    requestedSteps: request.steps,
    allowLongRun: request.allow_long_cpu_run,
  });
  const notices = [
    ...(fallbackReason ? [fallbackReason] : []),
    ...(plan.capped ? [fdtdCappedRecordNote(plan)] : []),
  ];
  const notice = notices.length > 0 ? notices.join(" ") : undefined;
  const plannedRequest =
    plan.steps === request.steps ? request : { ...request, steps: plan.steps };
  const result = await runFDTDSession(
    exports,
    plannedRequest,
    (done, total, stage, snapshot) => {
      if (snapshot && notice) snapshot.fallback_notice = notice;
      onProgress(done, total, stage, snapshot, notice);
    },
  );
  if (notice) result.fallback_notice = notice;
  if (plan.capped) result.requested_steps = plan.requestedSteps;
  return result;
}

/**
 * Run a request on an already-loaded module with the given GPU
 * (undefined when navigator.gpu is absent). Exported for tests.
 *
 * "auto" falls back to the budgeted CPU path only when WebGPU
 * never started (absent or no adapter), labelled. Any failure
 * after GPU selection — device lost included — propagates as a
 * staged error flagged retry-on-CPU; substitution is the user's
 * click, never automatic.
 */
export async function solveFDTDWithModule(
  exports: FDTDExports,
  request: FDTDSimulationRequest,
  onProgress: FDTDProgressCallback,
  gpu: GpuLike | undefined,
): Promise<FDTDSimulationResult> {
  const choice = request.engine ?? "auto";
  const engine = selectFdtdEngine(choice, gpu !== undefined);
  if (engine === "wasm") {
    return runFDTDCpuBudgeted(
      exports,
      request,
      onProgress,
      choice === "auto"
        ? "WebGPU is not available in this browser, so Auto fell back to CPU WASM."
        : undefined,
    );
  }
  try {
    return await runFDTDWebGPUSession(exports, request, onProgress, gpu as GpuLike);
  } catch (error) {
    if (
      choice === "auto" &&
      error instanceof FDTDStagedError &&
      error.gpuUnavailable
    ) {
      return runFDTDCpuBudgeted(
        exports,
        request,
        onProgress,
        `Auto fell back to CPU WASM: ${error.message.replace(/^FDTD WebGPU run failed: /, "")}`,
      );
    }
    throw error;
  }
}

async function solve(
  request: FDTDSimulationRequest,
  onProgress: FDTDProgressCallback,
): Promise<FDTDSimulationResult> {
  onProgress(0, request.steps, "validating");
  try {
    validateFDTDRequest(request);
  } catch (error) {
    throw new FDTDStagedError(
      "validating",
      error instanceof Error ? error.message : String(error),
    );
  }
  // Fail fast on an explicit WebGPU request this browser cannot
  // serve, before loading the native module.
  const gpu = (globalThis.navigator as { gpu?: GpuLike } | undefined)?.gpu;
  selectFdtdEngine(request.engine ?? "auto", gpu !== undefined);
  onProgress(0, request.steps, "loading-native");
  const exports = await getModule();
  return solveFDTDWithModule(exports, request, onProgress, gpu);
}

/**
 * Panel-update throttle for progress posts: at most one plain
 * progress post per snapshot interval (~4/s), but stage changes,
 * completion, and snapshot-carrying updates always post (snapshots
 * are already throttled at the source). Exported for tests.
 */
export function shouldPostFdtdProgress(args: {
  lastPostedAt: number;
  lastStage: FDTDStage | null;
  now: number;
  stage: FDTDStage;
  stepsDone: number;
  stepsTotal: number;
  hasSnapshot: boolean;
  hasNotice?: boolean;
}): boolean {
  if (args.hasSnapshot) return true;
  if (args.hasNotice) return true;
  if (args.stage !== args.lastStage) return true;
  if (args.stepsTotal > 0 && args.stepsDone >= args.stepsTotal) return true;
  return args.now - args.lastPostedAt >= FDTD_SNAPSHOT_INTERVAL_MS;
}

/** Derive the grid for `request` and return its preview axes. */
export async function gridPreview(
  request: FDTDSimulationRequest,
): Promise<import("../../components/dsl/meshView").FDTDGridPreview> {
  const exports = await getModule();
  const handle = createSession(exports, { ...request, steps: 1, n_freq: 2 });
  try {
    const parsed = readJsonViaSlots(exports, "grid preview", (outPtr, outLenPtr) =>
      exports.fdtd_session_grid_preview(handle, outPtr, outLenPtr),
    ) as { error?: unknown };
    if (parsed && typeof parsed === "object" && "error" in parsed) {
      throw new FDTDStagedError("solving", `FDTD grid preview error: ${String(parsed.error)}`);
    }
    return parsed as import("../../components/dsl/meshView").FDTDGridPreview;
  } finally {
    exports.fdtd_session_free(handle);
  }
}

self.onmessage = async (
  event: MessageEvent<FDTDWorkerMessage | FDTDGridPreviewMessage>,
) => {
  const message = event.data;
  if (message.type === "fdtd_grid_preview") {
    try {
      const preview = await gridPreview(message.request);
      self.postMessage({
        type: "grid_preview",
        id: message.id,
        preview,
      } satisfies FDTDGridPreviewResponse);
    } catch (error) {
      self.postMessage({
        type: "grid_preview",
        id: message.id,
        message: error instanceof Error ? error.message : String(error),
      } satisfies FDTDGridPreviewResponse);
    }
    return;
  }
  if (message.type !== "fdtd_simulate") return;
  let lastPostedAt = Number.NEGATIVE_INFINITY;
  let lastStage: FDTDStage | null = null;
  const postProgress: FDTDProgressCallback = (steps_done, steps_total, stage, snapshot, notice) => {
    const now = performance.now();
    if (
      !shouldPostFdtdProgress({
        lastPostedAt,
        lastStage,
        now,
        stage,
        stepsDone: steps_done,
        stepsTotal: steps_total,
        hasSnapshot: snapshot !== undefined,
        hasNotice: notice !== undefined,
      })
    ) {
      return;
    }
    lastPostedAt = now;
    lastStage = stage;
    self.postMessage({
      type: "progress",
      id: message.id,
      generation: message.generation,
      steps_done,
      steps_total,
      stage,
      ...(snapshot ? { snapshot } : {}),
      ...(notice ? { notice } : {}),
    } satisfies FDTDWorkerProgress);
  };
  try {
    const result = await solve(message.request, postProgress);
    self.postMessage({
      type: "success",
      id: message.id,
      generation: message.generation,
      result,
    } satisfies FDTDWorkerSuccess);
  } catch (error) {
    self.postMessage({
      type: "error",
      id: message.id,
      generation: message.generation,
      message: error instanceof Error ? error.message : String(error),
      stage: error instanceof FDTDStagedError ? error.stage : "solving",
      ...(error instanceof FDTDStagedError && error.retryOnCpu
        ? { retry_on_cpu: true }
        : {}),
    } satisfies FDTDWorkerError);
  }
};
