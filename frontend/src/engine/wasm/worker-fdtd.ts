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
 */

import {
  validateFDTDRequest,
  type FDTDSimulationRequest,
  type FDTDSimulationResult,
} from "../fdtd";

export type FDTDStage = "validating" | "loading-native" | "solving";

export interface FDTDWorkerMessage {
  type: "fdtd_simulate";
  id: string;
  generation: number;
  request: FDTDSimulationRequest;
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
}

export interface FDTDWorkerProgress {
  type: "progress";
  id: string;
  generation: number;
  steps_done: number;
  steps_total: number;
  stage: FDTDStage;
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
  /** Writes result ptr/len as u32s at outPtr/outLenPtr. */
  fdtd_session_result(handle: number, outPtr: number, outLenPtr: number): number;
  fdtd_session_free(handle: number): void;
  fdtd_solver_last_error_len(): number;
  fdtd_solver_last_error_copy(dst: number, cap: number): number;
}

/** Steps per chunk between progress posts / event-loop yields. */
export const FDTD_CHUNK_STEPS = 2000;

class FDTDStagedError extends Error {
  stage: FDTDStage;

  constructor(stage: FDTDStage, message: string) {
    super(message);
    this.name = "FDTDStagedError";
    this.stage = stage;
  }
}

const REQUIRED_EXPORTS = [
  "memory",
  "fdtd_solver_alloc",
  "fdtd_solver_free",
  "fdtd_session_create",
  "fdtd_session_step",
  "fdtd_session_total",
  "fdtd_session_result",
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

type FDTDProgressCallback = (stepsDone: number, stepsTotal: number, stage: FDTDStage) => void;

/**
 * Drive one session on an instantiated module: create from the JSON
 * request, step in chunks (yielding between chunks so progress posts
 * flush), then read the JSON result. Exported for unit tests, which
 * drive it with a fake module instead of the real artifact.
 */
export async function runFDTDSession(
  exports: FDTDExports,
  request: FDTDSimulationRequest,
  onProgress: FDTDProgressCallback,
  chunkSteps: number = FDTD_CHUNK_STEPS,
): Promise<FDTDSimulationResult> {
  const requestBytes = new TextEncoder().encode(JSON.stringify(request));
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

  try {
    const total = exports.fdtd_session_total(handle) || request.steps;
    let done = 0;
    onProgress(0, total, "solving");
    while (done < total) {
      const advanced = exports.fdtd_session_step(handle, Math.min(chunkSteps, total - done));
      if (advanced <= done) {
        const detail = lastError(exports);
        throw new FDTDStagedError(
          "solving",
          `FDTD solver stalled at step ${done} of ${total}${detail ? `: ${detail}` : ""}`,
        );
      }
      done = advanced;
      onProgress(done, total, "solving");
      if (done < total) {
        // Yield so the progress message flushes before the next chunk.
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    }

    const outSlotsPtr = exports.fdtd_solver_alloc(8);
    if (!outSlotsPtr) {
      throw new FDTDStagedError("solving", "FDTD solver failed to allocate the result slots");
    }
    let resultPtr = 0;
    let resultLen = 0;
    let resultCode = 0;
    try {
      resultCode = exports.fdtd_session_result(handle, outSlotsPtr, outSlotsPtr + 4);
      const view = new DataView(exports.memory.buffer);
      resultPtr = view.getUint32(outSlotsPtr, true);
      resultLen = view.getUint32(outSlotsPtr + 4, true);
    } finally {
      exports.fdtd_solver_free(outSlotsPtr);
    }
    if (!resultPtr || !resultLen) {
      const detail = lastError(exports);
      throw new FDTDStagedError(
        "solving",
        `FDTD solver returned no result (code ${resultCode})${detail ? `: ${detail}` : ""}`,
      );
    }
    let text: string;
    try {
      const bytes = new Uint8Array(exports.memory.buffer, resultPtr, resultLen);
      text = new TextDecoder().decode(bytes.slice());
    } finally {
      exports.fdtd_solver_free(resultPtr);
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(text);
    } catch {
      throw new FDTDStagedError("solving", "FDTD solver returned a non-JSON result");
    }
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
  } finally {
    exports.fdtd_session_free(handle);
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
  onProgress(0, request.steps, "loading-native");
  const exports = await getModule();
  return runFDTDSession(exports, request, onProgress);
}

self.onmessage = async (event: MessageEvent<FDTDWorkerMessage>) => {
  const message = event.data;
  if (message.type !== "fdtd_simulate") return;
  const postProgress: FDTDProgressCallback = (steps_done, steps_total, stage) =>
    self.postMessage({
      type: "progress",
      id: message.id,
      generation: message.generation,
      steps_done,
      steps_total,
      stage,
    } satisfies FDTDWorkerProgress);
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
    } satisfies FDTDWorkerError);
  }
};
