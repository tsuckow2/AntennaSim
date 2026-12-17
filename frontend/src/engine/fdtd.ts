/**
 * FDTD solver types — the browser FDTD path (Rust WASM module at
 * `${BASE_URL}wasm/fdtd_solver.wasm`, driven by engine/wasm/worker-fdtd.ts).
 *
 * The request/result shapes are the wire contract with the Rust module:
 * the request object is JSON-encoded verbatim into
 * `fdtd_session_create`, and the result object is the JSON the module
 * returns from `fdtd_session_result` (or `{ error }` on failure).
 * Field names therefore stay snake_case, matching the FEM types.
 */

/** Probe-fed rectangular patch geometry, all lengths in millimetres. */
export interface FDTDPatchConfig {
  /** Substrate half-extent in x (substrate spans -sub_hx_mm..+sub_hx_mm). */
  sub_hx_mm: number;
  /** Substrate half-extent in y (substrate spans -sub_hy_mm..+sub_hy_mm). */
  sub_hy_mm: number;
  /** Substrate thickness. */
  sub_h_mm: number;
  /** Substrate relative permittivity. */
  eps_r: number;
  /** Substrate loss tangent. */
  tand: number;
  /** Patch length (x). */
  patch_l_mm: number;
  /** Patch width (y). */
  patch_w_mm: number;
  /** Probe position x, relative to the patch centre. */
  probe_x_mm: number;
  /** Probe position y, relative to the patch centre. */
  probe_y_mm: number;
}

/**
 * Which stepping engine runs the record. "auto" (the default) uses
 * WebGPU when the browser exposes it and the CPU WASM session
 * otherwise; the result's `engine` says which one actually ran.
 * "webgpu" requires WebGPU and fails clearly without it — an
 * attempted WebGPU run that fails is never silently replaced by a
 * CPU run. Consumed by the worker; not sent to the Rust module.
 */
export type FDTDEngineChoice = "auto" | "webgpu" | "wasm";

export interface FDTDSimulationRequest {
  /** Stepping engine selection; defaults to "auto". */
  engine?: FDTDEngineChoice;
  /** Named preset understood by the Rust module (e.g. "snyder"). */
  preset?: string;
  /** Explicit patch geometry; overrides/complements the preset. */
  patch?: FDTDPatchConfig;
  f_start_mhz: number;
  f_stop_mhz: number;
  /** Number of frequency points extracted from the ringdown. */
  n_freq: number;
  /** Total FDTD time steps to run. */
  steps: number;
  /** Courant factor override; the module picks its default when omitted. */
  cfl?: number;
}

export interface FDTDFrequencyPoint {
  frequency_mhz: number;
  impedance_real_ohms: number;
  impedance_imag_ohms: number;
  s11_db: number;
}

export interface FDTDSimulationResult {
  /** Engine that actually stepped the record. */
  engine: "fdtd-wasm" | "fdtd-webgpu";
  points: FDTDFrequencyPoint[];
  resonant_frequency_mhz: number | null;
  rin_ohms: number | null;
  s11min_db: number | null;
  bandwidth_mhz: number | null;
  /** Residual field energy ratio at the end of the run (ringdown quality). */
  tail_ratio: number;
  /** Total Yee cells in the grid. */
  cells: number;
  /** Time steps actually run. */
  steps: number;
  /** Time step, seconds. */
  dt_s: number;
}

/** Error shape the Rust module returns instead of a result. */
export interface FDTDErrorResponse {
  error: string;
}

/**
 * Snyder 2.44 GHz patch preset defaults — the same geometry as the FEM
 * reference model (dsl/examples/snyder_coax.js): 28.2084 x 37.5789 mm
 * patch on 62-mil (1.575 mm) FR-4 (eps_r 4.4, tan-delta 0.02),
 * 101.6 x 101.6 mm substrate/ground, probe inset 7.5658 mm from the
 * radiating edge (x = -6.5384 mm from patch centre). Sweep band matches
 * the Snyder reference card (2250-2550 MHz).
 */
/** Snyder geometry as an explicit patch config (sub_hx/sub_hy are
 * substrate half-extents). The preset request below sends only the
 * preset name — the Rust module requires exactly one of preset/patch. */
export const SNYDER_FDTD_PATCH: FDTDPatchConfig = {
  sub_hx_mm: 50.8,
  sub_hy_mm: 50.8,
  sub_h_mm: 1.575,
  eps_r: 4.4,
  tand: 0.02,
  patch_l_mm: 28.2084,
  patch_w_mm: 37.5789,
  probe_x_mm: -6.5384,
  probe_y_mm: 0,
};

export const SNYDER_FDTD_PRESET: FDTDSimulationRequest = {
  preset: "snyder",
  f_start_mhz: 2250,
  f_stop_mhz: 2550,
  n_freq: 61,
  steps: 30000,
};

/** Thrown when a browser FDTD run is cancelled or times out. */
export class FDTDRunAbortedError extends Error {
  kind: "cancelled" | "timeout";

  constructor(kind: "cancelled" | "timeout", message: string) {
    super(message);
    this.name = "FDTDRunAbortedError";
    this.kind = kind;
  }
}

/** Validate a request before it reaches the worker/native module. */
export function validateFDTDRequest(request: FDTDSimulationRequest): void {
  const { engine, f_start_mhz, f_stop_mhz, n_freq, steps, cfl } = request;
  if (engine !== undefined && engine !== "auto" && engine !== "webgpu" && engine !== "wasm") {
    throw new Error(
      `FDTD engine must be "auto", "webgpu" or "wasm", got ${JSON.stringify(engine)}`,
    );
  }
  if (![f_start_mhz, f_stop_mhz, n_freq, steps].every(Number.isFinite)) {
    throw new Error("FDTD sweep values must be finite");
  }
  if (f_start_mhz <= 0 || f_stop_mhz < f_start_mhz) {
    throw new Error("FDTD sweep must have positive, ascending frequencies");
  }
  if (!Number.isInteger(n_freq) || n_freq < 1 || n_freq > 2001) {
    throw new Error("FDTD n_freq must be an integer between 1 and 2001");
  }
  if (!Number.isInteger(steps) || steps < 1) {
    throw new Error("FDTD steps must be a positive integer");
  }
  if (cfl !== undefined && (!Number.isFinite(cfl) || cfl <= 0 || cfl > 1)) {
    throw new Error("FDTD cfl must be in (0, 1]");
  }
  if (request.patch) {
    const patch = request.patch;
    const positive: Array<[string, number]> = [
      ["sub_hx_mm", patch.sub_hx_mm],
      ["sub_hy_mm", patch.sub_hy_mm],
      ["sub_h_mm", patch.sub_h_mm],
      ["eps_r", patch.eps_r],
      ["patch_l_mm", patch.patch_l_mm],
      ["patch_w_mm", patch.patch_w_mm],
    ];
    for (const [name, value] of positive) {
      if (!Number.isFinite(value) || value <= 0) {
        throw new Error(`FDTD patch ${name} must be a positive finite number`);
      }
    }
    if (!Number.isFinite(patch.tand) || patch.tand < 0) {
      throw new Error("FDTD patch tand must be a non-negative finite number");
    }
    if (!Number.isFinite(patch.probe_x_mm) || !Number.isFinite(patch.probe_y_mm)) {
      throw new Error("FDTD patch probe position must be finite");
    }
  }
}
