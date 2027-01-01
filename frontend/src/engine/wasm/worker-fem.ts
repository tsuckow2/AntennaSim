import { buildFEMMesh, estimateFEMTetCount, FEM_ATTR_PORT_NEGATIVE, FEM_ATTR_PORT_POSITIVE } from "../mesh";
import { adaptFEMFrequencyData, buildFEMCoaxRunConfig, buildFEMFrequencies, HCURL_CAPABILITIES, identifyFEMResonance, selectFEMPort, type FEMPointStatus, type FEMSimulationRequest, type FEMSimulationResult } from "../fem";
import type { HcurlMtPackage, HcurlSolverModule } from "./hcurl-module";
import { detectDevice, memoryBudgets, type DeviceInfo } from "../device";
import { HCURL_ABI_VERSION, packHcurlPointRequest, unpackHcurlFarFieldBlob, unpackHcurlPointResponse } from "./hcurl-abi";

export interface FEMWorkerMessage {
  type: "fem_simulate";
  id: string;
  generation: number;
  request: FEMSimulationRequest;
}

export interface FEMWorkerSuccess {
  type: "success";
  id: string;
  generation: number;
  result: FEMSimulationResult;
}

export interface FEMWorkerError {
  type: "error";
  id: string;
  generation: number;
  message: string;
  stage?: "validating" | "meshing" | "loading-native" | "assembly" | "solving";
  code?: "unsupported_solver_abi" | "invalid_mesh" | "worker_failure" | "mesh_too_large" | "solver_out_of_memory";
}

/** Structured worker failure: the stage/code travel with the message. */
export class FEMWorkerFailure extends Error {
  readonly stage: NonNullable<FEMWorkerError["stage"]>;
  readonly code: NonNullable<FEMWorkerError["code"]>;
  constructor(message: string, stage: FEMWorkerFailure["stage"], code: FEMWorkerFailure["code"]) {
    super(message);
    this.name = "FEMWorkerFailure";
    this.stage = stage;
    this.code = code;
  }
}

/**
 * Browser tet budget, from measured solver memory: the old Snyder Quick
 * mesh at 1,123,584 tets trapped on allocation failure at 2,804 MB of
 * WASM memory, and the graded 194,580-tet mesh peaked at 617 MB heap in
 * Node (~3.2 KB/tet at Quick size, fixed overhead included). The
 * threaded build's shared memory caps at 1 GiB, so 250k tets (~800 MB)
 * leaves headroom for the mesh arrays and JS heap; the classic
 * single-threaded build can grow toward the wasm32 4 GiB cap, so it
 * gets 500k (~1.6 GB).
 */
export function browserTetBudget(threadCount: number, device: DeviceInfo = detectDevice()): number {
  const budgets = memoryBudgets(device);
  return threadCount > 1 ? budgets.femTetsThreaded : budgets.femTetsSingle;
}

/** Preflight rejection message, or null when the mesh fits the budget. */
export function preflightTetCount(tetCount: number, threadCount: number, device?: DeviceInfo): string | null {
  const budget = browserTetBudget(threadCount, device);
  if (tetCount <= budget) return null;
  return (
    `Mesh too large for this browser: ${tetCount.toLocaleString("en-US")} tetrahedra ` +
    `exceeds the ${budget.toLocaleString("en-US")}-tet browser budget ` +
    `(the solver needs roughly 3 KB per tet and would run out of memory). ` +
    `Choose a coarser mesh — Quick is sized for the browser; finer meshes need a native run.`
  );
}

/**
 * Human message for a WASM trap during a solve point, or null when the
 * error is not trap-like. A bare `unreachable` is what an allocation
 * failure looks like from Rust/WASM; name the likely cause, the mesh
 * size, and the remedy instead of surfacing the trap verbatim.
 */
export function describeSolverTrap(
  error: unknown,
  context: { tetCount: number; frequencyMhz: number; lastError?: string },
): string | null {
  const text = error instanceof Error ? error.message : String(error);
  const trapLike =
    (typeof WebAssembly !== "undefined" && error instanceof WebAssembly.RuntimeError) ||
    /unreachable|out of memory|allocation failed|memory access out of bounds/i.test(text);
  if (!trapLike) return null;
  const detail = context.lastError?.trim();
  return (
    `Solver ran out of memory at ${context.frequencyMhz} MHz on a ` +
    `${context.tetCount.toLocaleString("en-US")}-tet mesh — too large for this browser. ` +
    `Choose a coarser mesh (Quick is sized for the browser).` +
    (detail ? ` Solver detail: ${detail}` : "")
  );
}

export interface FEMWorkerProgress {
  type: "progress";
  id: string;
  generation: number;
  /** 1-based count of fully solved frequency points (0 while meshing/loading). */
  point_index: number;
  points_total: number;
  stage: "meshing" | "loading-native" | "solving";
  /** Tet estimate from the axis planes; present once meshing has it. */
  tet_count?: number;
}

export type FEMWorkerResponse = FEMWorkerSuccess | FEMWorkerError | FEMWorkerProgress;

/** Emscripten-style raw exports of the classic single-threaded module. */
interface HcurlClassicModule {
  HEAPU8: Uint8Array;
  _hcurl_solver_alloc(sizeBytes: number): number;
  _hcurl_solver_free(ptr: number): void;
  _hcurl_solver_set_cancelled?(flag: number): void;
  _hcurl_solver_run(reqPtr: number, reqLen: number, rspPtrOut: number, rspLenOut: number): number;
  _hcurl_solver_last_error(): string;
}

type HcurlClassicFactory = (options?: Record<string, unknown>) => Promise<HcurlClassicModule>;

/**
 * Threaded build: wasm-pack `--target web` glue plus the wasm-bindgen-rayon
 * thread pool. Needs SharedArrayBuffer, i.e. a cross-origin-isolated page
 * (COOP/COEP response headers, set in nginx).
 */
async function loadThreadedModule(): Promise<HcurlSolverModule> {
  if (!crossOriginIsolated) {
    throw new Error("page is not cross-origin isolated; the threaded solver needs COOP/COEP headers");
  }
  const base = import.meta.env.BASE_URL;
  const pkg = (await import(/* @vite-ignore */ `${base}wasm/hcurl_solver_mt.js`)) as unknown as HcurlMtPackage;
  // Pass the .wasm URL explicitly: the published glue file is renamed from
  // the wasm-pack default, so the glue's built-in filename is stale.
  // Raise the shared-memory ceiling on desktop (glue default is
  // 16384 pages = 1 GiB); mobile keeps the default maximum.
  const budgets = memoryBudgets(detectDevice());
  const memory = new WebAssembly.Memory({
    initial: 18,
    maximum: budgets.femSharedMemoryMaxPages,
    shared: true,
  });
  await pkg.default({ module_or_path: `${base}wasm/hcurl_solver_mt_bg.wasm`, memory });
  const threadCount = Math.max(1, navigator.hardwareConcurrency || 1);
  // Spawns the Rayon worker pool; must resolve before the first solve call.
  await pkg.initThreadPool(threadCount);
  return {
    solvePoint: (requestBytes) => pkg.hcurlSolvePoint(requestBytes),
    setCancelled: (flag) => pkg.hcurlSetCancelled(flag),
    lastError: () => pkg.hcurlLastError(),
    threadCount,
  };
}

/** Classic single-threaded build, adapted to the v2 module interface. */
async function loadClassicModule(): Promise<HcurlSolverModule> {
  const base = import.meta.env.BASE_URL;
  const response = await fetch(`${base}wasm/hcurl_solver.js`);
  if (!response.ok) throw new Error(`Failed to fetch hcurl_solver.js (${response.status}). Build and publish the Rust H(curl) solver artifact (see wasm/hcurl/README.md).`);
  (0, eval)(await response.text());
  const factory = (self as unknown as Record<string, unknown>).createHcurlSolver as HcurlClassicFactory | undefined;
  if (!factory) throw new Error("hcurl_solver.js loaded but createHcurlSolver was not found");
  const raw = await factory({
    locateFile: (path: string) => path.endsWith(".wasm") ? `${base}wasm/hcurl_solver.wasm` : path,
  });
  if (typeof raw._hcurl_solver_alloc !== "function" || typeof raw._hcurl_solver_run !== "function") {
    throw new Error("Native H(curl) module is missing its solver exports");
  }
  const readU32 = (ptr: number): number => {
    const heap = raw.HEAPU8;
    return (heap[ptr] ?? 0)
      | ((heap[ptr + 1] ?? 0) << 8)
      | ((heap[ptr + 2] ?? 0) << 16)
      | ((heap[ptr + 3] ?? 0) << 24);
  };
  return {
    solvePoint(requestBytes: Uint8Array): Uint8Array {
      const reqPtr = raw._hcurl_solver_alloc(requestBytes.byteLength);
      const outSlotsPtr = raw._hcurl_solver_alloc(8);
      if (!reqPtr || !outSlotsPtr) throw new Error("H(curl) solver failed to allocate request/output slots");
      try {
        raw.HEAPU8.set(requestBytes, reqPtr);
        raw._hcurl_solver_run(reqPtr, requestBytes.byteLength, outSlotsPtr, outSlotsPtr + 4);
        const rspPtr = readU32(outSlotsPtr);
        const rspLen = readU32(outSlotsPtr + 4);
        if (!rspPtr || !rspLen) {
          const detail = raw._hcurl_solver_last_error();
          throw new Error(`H(curl) solver returned an empty response${detail ? `: ${detail}` : ""}`);
        }
        const responseBytes = raw.HEAPU8.slice(rspPtr, rspPtr + rspLen);
        raw._hcurl_solver_free(rspPtr);
        return responseBytes;
      } finally {
        raw._hcurl_solver_free(reqPtr);
        raw._hcurl_solver_free(outSlotsPtr);
      }
    },
    setCancelled: (flag) => raw._hcurl_solver_set_cancelled?.(flag ? 1 : 0),
    lastError: () => raw._hcurl_solver_last_error(),
    threadCount: 1,
  };
}

type NativeLoadResult =
  | { module: HcurlSolverModule; error: null }
  | { module: null; error: string };

/**
 * Prefer the threaded Rust H(curl) module, fall back to the classic
 * single-threaded module. If neither loads, the solve fails with a clear
 * error (the TypeScript reference solver was retired 2026-12-16).
 */
async function loadNativeModule(): Promise<NativeLoadResult> {
  let threadedError: unknown = null;
  try {
    return { module: await loadThreadedModule(), error: null };
  } catch (error) {
    threadedError = error;
  }
  try {
    return { module: await loadClassicModule(), error: null };
  } catch (classicError) {
    const detail = [
      threadedError instanceof Error ? threadedError.message : String(threadedError),
      classicError instanceof Error ? classicError.message : String(classicError),
    ].join(" | ");
    return { module: null, error: detail };
  }
}

/** Wrap a meshing-stage error with its stage/code (boundary/port facet
 * resolution is assembly, everything else meshing). */
function meshFailure(error: unknown): FEMWorkerFailure {
  if (error instanceof FEMWorkerFailure) return error;
  const text = error instanceof Error ? error.message : String(error);
  return new FEMWorkerFailure(text, text.includes("boundary/port") ? "assembly" : "meshing", "invalid_mesh");
}

function invokePoint(
  module: HcurlSolverModule,
  requestBytes: Uint8Array,
): ReturnType<typeof unpackHcurlPointResponse> {
  const responseBytes = module.solvePoint(requestBytes);
  if (!responseBytes || responseBytes.byteLength === 0) {
    const detail = module.lastError();
    throw new Error(`H(curl) solver returned an empty response${detail ? `: ${detail}` : ""}`);
  }
  return unpackHcurlPointResponse(responseBytes);
}

type FEMProgressCallback = (
  pointIndex: number,
  pointsTotal: number,
  stage: FEMWorkerProgress["stage"],
  tetCount?: number,
) => void;

async function solve(
  request: FEMSimulationRequest,
  onProgress: FEMProgressCallback,
): Promise<FEMSimulationResult> {
  const port = selectFEMPort(request);
  if (port.positive.every((value, axis) => value === port.negative[axis])) throw new Error("Port terminals must be distinct");
  const coaxConfig = buildFEMCoaxRunConfig(request);
  const frequencies = buildFEMFrequencies(request.start_mhz, request.stop_mhz, request.steps);
  const startedAt = performance.now();
  onProgress(0, frequencies.length, "loading-native");

  // Prefer the threaded native Rust H(curl) module, then the classic
  // single-threaded one. There is no TypeScript fallback: if neither WASM
  // module loads, fail loudly rather than silently solving with a
  // divergent second implementation. Loading before meshing also tells
  // the preflight which memory budget applies.
  const nativeLoad = await loadNativeModule();
  if (!nativeLoad.module) {
    throw new FEMWorkerFailure(
      `Native H(curl) solver failed to load (${nativeLoad.error}). ` +
      "FEM requires the Rust H(curl) WASM module; check that the wasm artifacts are deployed and the page is cross-origin isolated (COOP/COEP).",
      "loading-native",
      "unsupported_solver_abi",
    );
  }
  const module = nativeLoad.module;
  const threadCount = module.threadCount;

  // Preflight the tet count from the axis planes alone, before building
  // the mesh: an over-budget mesh (e.g. a Fine preset at millions of
  // tets) must fail fast with a clear message, not trap mid-solve with
  // a bare `unreachable` after minutes of allocation.
  const meshOpts = request.mesh_air_grading ? { airGrading: {} } : undefined;
  onProgress(0, frequencies.length, "meshing");
  let tetCount: number;
  try {
    tetCount = estimateFEMTetCount(request.model_ir, request.mesh_size_m, port, meshOpts);
  } catch (error) {
    throw meshFailure(error);
  }
  // Report the estimate before building: the build (and then the first
  // blocking solve point) can take a long time, and the UI label shows
  // the tet count + large-mesh warning from this update on.
  onProgress(0, frequencies.length, "meshing", tetCount);
  const preflight = preflightTetCount(tetCount, threadCount);
  if (preflight) throw new FEMWorkerFailure(preflight, "validating", "mesh_too_large");
  let mesh: ReturnType<typeof buildFEMMesh>;
  try {
    mesh = buildFEMMesh(request.model_ir, request.mesh_size_m, port, meshOpts);
  } catch (error) {
    throw meshFailure(error);
  }

  const toPoint = (
    frequencyMhz: number,
    pointStatus: FEMPointStatus,
    pointMessage: string | undefined,
    zinRe: number | null,
    zinIm: number | null,
    s11Re: number | null,
    s11Im: number | null,
  ) => ({
    frequency_mhz: frequencyMhz,
    point_status: pointStatus,
    point_message: pointMessage,
    impedance_real_ohms: zinRe,
    impedance_imag_ohms: zinIm,
    s11_real: s11Re,
    s11_imag: s11Im,
    s11_db: null,
    swr: null,
  });

  const warnings = [...mesh.warnings];
  // Port attributes follow the positive-then-negative facet ordering.
  const portAttr = new Uint32Array(mesh.portPositiveFacets.length + mesh.portNegativeFacets.length);
  portAttr.fill(FEM_ATTR_PORT_POSITIVE, 0, mesh.portPositiveFacets.length);
  portAttr.fill(FEM_ATTR_PORT_NEGATIVE, mesh.portPositiveFacets.length);
  const ffEnabled = request.far_field?.enabled ?? true;
  const solved = frequencies.map((frequencyMhz, pointIndex) => {
    const packed = packHcurlPointRequest({
      frequencyHz: frequencyMhz * 1_000_000,
      vertices: mesh.vertices,
      tets: mesh.tetrahedra,
      tetRegion: mesh.tetRegions,
      boundaryFacets: mesh.boundaryFacets,
      boundaryAttr: mesh.boundaryAttributes,
      portPosFacets: mesh.portPositiveFacets,
      portNegFacets: mesh.portNegativeFacets,
      portAttr,
      materialTable: mesh.materialTable,
      metadataJson: JSON.stringify({
        mesh_artifact_version: mesh.version,
        model_ir_version: request.model_ir.version,
        reference_impedance_ohms: request.reference_impedance_ohms,
        points_total: frequencies.length,
        point_index: pointIndex,
        solver_formulation: "hcurl_nedelec_first_order",
        absorbing_boundary: "silver_muller_first_order",
        krylov_tolerance: request.krylov_tolerance ?? 1e-7,
        far_field: ffEnabled
          ? {
            theta_step_deg: request.far_field?.theta_step_deg ?? 5,
            phi_step_deg: request.far_field?.phi_step_deg ?? 5,
          }
          : undefined,
        // Coax wave port (native coax.rs path): coax_port + exclude_boxes.
        ...(coaxConfig ? coaxConfig.metadata : {}),
        abi_version: HCURL_ABI_VERSION,
      }),
    });
    // Announce the point BEFORE solving it: a long first point otherwise
    // leaves the card on the stale "Loading solver…" label for its whole
    // duration (the reported references Run hang).
    onProgress(pointIndex, frequencies.length, "solving", tetCount);
    let rsp: ReturnType<typeof invokePoint>;
    try {
      rsp = invokePoint(module, packed);
    } catch (error) {
      // A WASM trap here is almost always allocation failure on an
      // over-large mesh; consult the solver's error/panic buffer and
      // surface a human message with the tet count, not `unreachable`.
      let lastError = "";
      try {
        lastError = module.lastError();
      } catch {
        // The module may be unusable after a trap; the message stands alone.
      }
      const trap = describeSolverTrap(error, { tetCount, frequencyMhz, lastError });
      if (trap) throw new FEMWorkerFailure(trap, "solving", "solver_out_of_memory");
      const text = error instanceof Error ? error.message : String(error);
      throw new FEMWorkerFailure(
        lastError && !text.includes(lastError) ? `${text} (solver detail: ${lastError})` : text,
        "solving",
        "worker_failure",
      );
    }
    onProgress(pointIndex + 1, frequencies.length, "solving", tetCount);
    let farField: ReturnType<typeof unpackHcurlFarFieldBlob> | null = null;
    if (rsp.fieldBlob) {
      try {
        farField = unpackHcurlFarFieldBlob(rsp.fieldBlob);
      } catch (error) {
        warnings.push(
          `Point ${frequencyMhz} MHz: native far-field blob failed to decode (${error instanceof Error ? error.message : String(error)}); gain unavailable for this point.`,
        );
      }
    }
    return {
      point: toPoint(
        frequencyMhz,
        rsp.pointStatus,
        rsp.pointMessage,
        rsp.zinRealOhms,
        rsp.zinImagOhms,
        rsp.s11Real,
        rsp.s11Imag,
      ),
      farField,
      frequencyMhz,
    };
  });
  const points = solved.map((s) => s.point);
  const patterns = solved.flatMap((s) => {
    const ff = s.farField;
    if (!ff || s.point.point_status !== "ok") return [];
    return [{
      frequency_mhz: s.frequencyMhz,
      point_status: s.point.point_status,
      theta_deg: [...ff.thetaDeg],
      phi_deg: [...ff.phiDeg],
      gain_dbi: ff.gainDbi.map((row) => [...row]),
      directivity_dbi: ff.directivityDbi.map((row) => [...row]),
      max_gain_dbi: ff.maxGainDbi,
      max_gain_theta_deg: ff.maxGainThetaDeg,
      max_gain_phi_deg: ff.maxGainPhiDeg,
      max_directivity_dbi: ff.maxDirectivityDbi,
      radiated_power_w: ff.radiatedPowerW,
      accepted_power_w: ff.acceptedPowerW,
      radiation_efficiency: ff.radiationEfficiency,
    }];
  });
  const engine: FEMSimulationResult["engine"] = "hcurl-wasm";
  const gainData: FEMSimulationResult["gain_data"] = patterns.length > 0
    ? {
      available: true,
      points: patterns.map((p) => ({
        frequency_mhz: p.frequency_mhz,
        point_status: p.point_status,
        gain_dbi: p.max_gain_dbi,
        theta_deg: p.max_gain_theta_deg,
        phi_deg: p.max_gain_phi_deg,
      })),
      patterns,
    }
    : {
      available: false,
      message: "Far-field computation was disabled or did not produce a pattern for this run.",
    };
  const capabilities: FEMSimulationResult["capabilities"] = {
    ...HCURL_CAPABILITIES,
    far_field: patterns.length > 0,
    gain: patterns.length > 0,
  };

  const frequencyData = adaptFEMFrequencyData(points);
  const resonance = identifyFEMResonance(frequencyData);

  return {
    simulation_id: `hcurl-${Date.now().toString(36)}`,
    engine,
    computed_in_ms: Math.round(performance.now() - startedAt),
    threads: threadCount,
    mesh: {
      ...mesh.statistics,
      warnings: [...mesh.warnings],
    },
    reference_impedance_ohms: request.reference_impedance_ohms,
    frequency_data: frequencyData,
    resonant_frequency_mhz: resonance?.frequencyMhz ?? null,
    warnings,
    gain_data: gainData,
    capabilities,
  };
}

// Guarded so the pure helpers above can be imported in Node tests; in
// the worker `self` is the DedicatedWorkerGlobalScope.
if (typeof self !== "undefined") self.onmessage = async (event: MessageEvent<FEMWorkerMessage>) => {
  const message = event.data;
  if (message.type !== "fem_simulate") return;
  const postProgress: FEMProgressCallback = (point_index, points_total, stage, tet_count) =>
    self.postMessage({
      type: "progress",
      id: message.id,
      generation: message.generation,
      point_index,
      points_total,
      stage,
      ...(tet_count !== undefined ? { tet_count } : {}),
    } satisfies FEMWorkerProgress);
  try {
    self.postMessage({ type: "success", id: message.id, generation: message.generation, result: await solve(message.request, postProgress) } satisfies FEMWorkerSuccess);
  } catch (error) {
    // Stage/code come from the structured failure, never guessed from the
    // message text (the old heuristic labelled solve traps as "meshing").
    const failure = error instanceof FEMWorkerFailure
      ? error
      : new FEMWorkerFailure(
          error instanceof Error ? error.message : String(error),
          "validating",
          "worker_failure",
        );
    self.postMessage({
      type: "error",
      id: message.id,
      generation: message.generation,
      message: failure.message,
      stage: failure.stage,
      code: failure.code,
    } satisfies FEMWorkerError);
  }
};
