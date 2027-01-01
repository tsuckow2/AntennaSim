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

import type { FrequencyResult, PatternData } from "../api/nec";
import type { ModelIR } from "../dsl/model-ir";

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
 * WebGPU when the browser exposes it and an adapter is available,
 * and falls back to the CPU WASM session otherwise (absent
 * navigator.gpu or a null adapter), labelled on the result via
 * `fallback_notice`. A WebGPU run that starts and then fails
 * (device lost, validation error, …) is a clear error with a
 * retry-on-CPU offer — never a silent CPU substitution.
 * "webgpu" requires WebGPU and fails clearly without it.
 * Consumed by the worker; not sent to the Rust module.
 */
export type FDTDEngineChoice = "auto" | "webgpu" | "wasm";

export interface FDTDSimulationRequest {
  /** Stepping engine selection; defaults to "auto". */
  engine?: FDTDEngineChoice;
  /**
   * Named preset understood by the Rust module (e.g. "snyder").
   * Exactly one of preset / patch / model_ir must be present.
   */
  preset?: string;
  /** Explicit patch geometry. Exactly one of preset / patch / model_ir. */
  patch?: FDTDPatchConfig;
  /**
   * Parametric-builder model to voxelize and solve. Exactly one of
   * preset / patch / model_ir.
   */
  model_ir?: ModelIR;
  /**
   * Which model_ir port to drive; omitted selects the model's first
   * port. Only meaningful with model_ir.
   */
  port_id?: string;
  /**
   * Target fine-cell size in metres for the model_ir mesh; omitted
   * lets the module auto-derive it from the geometry and band.
   */
  cell_size_m?: number;
  /** Derived-grid cell cap (device-aware; worker fills when omitted). */
  max_cells?: number;
  f_start_mhz: number;
  f_stop_mhz: number;
  /** Number of frequency points extracted from the ringdown. */
  n_freq: number;
  /** Total FDTD time steps to run. */
  steps: number;
  /** Courant factor override; the module picks its default when omitted. */
  cfl?: number;
  /**
   * Explicit user override of the CPU budget cap (slice 4): without
   * it, a CPU run is shortened to ~30 estimated minutes and the
   * result carries a `fallback_notice`. Worker-level; not sent to
   * the Rust module.
   */
  allow_long_cpu_run?: boolean;
  /**
   * Far-field (NTFF) pattern request; omitted = no pattern. The
   * pattern is evaluated at one frequency (default: band centre)
   * on a 5° grid and appears only on the final result, never on
   * provisional snapshots.
   */
  far_field?: { frequency_mhz?: number };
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
  /**
   * Port reference impedance the S11 values are computed against
   * (the driven port's impedance for model_ir runs, 50 for
   * preset/patch). Optional for back-compat with results/fixtures
   * produced before the field existed; readers default to 50.
   */
  reference_impedance_ohms?: number;
  /**
   * Worker-attached explanation when the run did not execute
   * exactly as requested: Auto fell back to CPU (no WebGPU /
   * no adapter) and/or the CPU budget capped the record.
   * Absent when the requested engine ran the full record.
   */
  fallback_notice?: string;
  /** Steps originally requested, when the CPU budget capped them. */
  requested_steps?: number;
  /**
   * NTFF far-field pattern, present only when requested and the
   * run completed. `available: false` carries the reason (box
   * would cut material, short record, …) — never a silent
   * approximation.
   */
  far_field?: FDTDFarField;
}

/** NTFF far-field result at one frequency (slice 6). */
export interface FDTDFarField {
  available: boolean;
  message?: string;
  /** Self-check warning (flux ratio / efficiency off); absolute
   * gain unreliable, pattern shape still shown. */
  warning?: string;
  frequency_mhz: number;
  /** Polar angles, degrees, 0..180 step 5. */
  theta_deg: number[];
  /** Azimuth angles, degrees, 0..<360 step 5. */
  phi_deg: number[];
  /** IEEE gain dBi on the [theta][phi] grid (empty when unavailable). */
  gain_dbi: number[][];
  /** Directivity dBi on the [theta][phi] grid. */
  directivity_dbi: number[][];
  max_gain_dbi: number | null;
  max_gain_theta_deg: number | null;
  max_gain_phi_deg: number | null;
  max_directivity_dbi: number | null;
  radiated_power_w: number | null;
  accepted_power_w: number | null;
  radiation_efficiency: number | null;
  /** Huygens-box Poynting flux and its ratio to sphere-integrated
   * radiated power — the NTFF self-check (≈1 when sound). */
  box_flux_w: number | null;
  flux_ratio: number | null;
  ntff_samples: number;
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
  // 170k steps: the record length at which the ringdown has
  // decayed (tail ~2e-3) and f0/Rin/S11/BW are settled — measured
  // in Chrome 2026-12-20 (f0 2400.1 MHz, S11min −22.1 dB). The
  // old 30k default ended at tail ~0.21 with no resonance found.
  steps: 170000,
};

/** Snyder preset grid size, for pre-run duration estimates. */
export const SNYDER_FDTD_CELLS = 6_328_080;

/**
 * Snyder preset grid size with far-field requested: the NTFF box
 * needs material clear of the CPML, so the xy margin widens and
 * the grid grows ~20%. Estimates and the CPU budget preview must
 * use this count when far-field is on.
 */
export const SNYDER_FDTD_CELLS_FAR_FIELD = 7_616_224;

/** Stage at which an FDTD run failed (worker staged errors). */
export type FDTDRunStage = "validating" | "loading-native" | "solving";

/**
 * A staged FDTD run failure, preserving the worker's stage and
 * whether retrying the same request on the CPU path is a sensible
 * offer (WebGPU unavailable / device lost / GPU failure). The UI
 * shows the stage and, when `retryOnCpu`, a Retry-on-CPU button —
 * the retry is always the user's click, never automatic.
 */
export class FDTDRunError extends Error {
  stage: FDTDRunStage;
  retryOnCpu: boolean;

  constructor(stage: FDTDRunStage, message: string, retryOnCpu = false) {
    super(message);
    this.name = "FDTDRunError";
    this.stage = stage;
    this.retryOnCpu = retryOnCpu;
  }
}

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
  const sources = [request.preset, request.patch, request.model_ir].filter(
    (source) => source !== undefined,
  ).length;
  if (sources !== 1) {
    throw new Error(
      "FDTD request must set exactly one of preset, patch or model_ir",
    );
  }
  if (
    request.cell_size_m !== undefined &&
    (!Number.isFinite(request.cell_size_m) || request.cell_size_m <= 0)
  ) {
    throw new Error("FDTD cell_size_m must be a positive finite number");
  }
  if (
    request.max_cells !== undefined &&
    (!Number.isInteger(request.max_cells) || request.max_cells <= 0)
  ) {
    throw new Error("FDTD max_cells must be a positive integer");
  }
  if (request.port_id !== undefined && request.port_id.length === 0) {
    throw new Error("FDTD port_id must be a non-empty string");
  }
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
  if (
    request.allow_long_cpu_run !== undefined &&
    typeof request.allow_long_cpu_run !== "boolean"
  ) {
    throw new Error("FDTD allow_long_cpu_run must be a boolean");
  }
  const ffFreq = request.far_field?.frequency_mhz;
  if (
    ffFreq !== undefined &&
    (!Number.isFinite(ffFreq) || ffFreq < f_start_mhz || ffFreq > f_stop_mhz)
  ) {
    throw new Error(
      "FDTD far_field.frequency_mhz must lie in the sweep band",
    );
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

/**
 * Adapt an FDTD result to the NEC FrequencyResult shape the shared
 * charts (ImpedanceChart / SWRChart) consume, mirroring
 * toNECFrequencyResults in engine/fem.ts: gain fields are NaN/null
 * (FDTD produces no far-field data here). SWR is derived from the
 * S11 magnitude, g = 10^(s11_db/20), capped below 1 so a 0 dB (or
 * positive, short-record) point stays finite instead of dividing
 * by zero. Note swr_50 is SWR against the result's
 * reference_impedance_ohms (50 unless a model_ir port says
 * otherwise) — the field name is the NEC shape's, as with FEM.
 * Points with non-finite values are skipped.
 */
export function fdtdResultToFrequencyResults(
  result: FDTDSimulationResult,
): FrequencyResult[] {
  return result.points.flatMap((point) => {
    if (
      !Number.isFinite(point.frequency_mhz) ||
      !Number.isFinite(point.impedance_real_ohms) ||
      !Number.isFinite(point.impedance_imag_ohms) ||
      !Number.isFinite(point.s11_db)
    ) {
      return [];
    }
    const g = Math.min(10 ** (point.s11_db / 20), 0.999);
    return [
      {
        frequency_mhz: point.frequency_mhz,
        impedance: {
          real: point.impedance_real_ohms,
          imag: point.impedance_imag_ohms,
        },
        swr_50: (1 + g) / (1 - g),
        gain_max_dbi: Number.NaN,
        gain_max_theta: 0,
        gain_max_phi: 0,
        front_to_back_db: null,
        beamwidth_e_deg: null,
        beamwidth_h_deg: null,
        efficiency_percent: null,
        pattern: null,
        currents: null,
      },
    ];
  });
}

/**
 * Convert an FDTD far-field pattern to the NEC PatternData shape
 * RadiationPattern3D consumes (same adapter contract as
 * femGainPatternToNecPattern: uniform 5° grids, theta from +Z).
 * Returns null when unavailable or the grid is degenerate.
 */
export function fdtdFarFieldToNecPattern(
  farField: FDTDFarField | undefined,
): PatternData | null {
  if (!farField?.available) return null;
  const thetaDeg = farField.theta_deg;
  const phiDeg = farField.phi_deg;
  const gainDbi = farField.gain_dbi;
  if (thetaDeg.length < 2 || phiDeg.length < 2) return null;
  if (gainDbi.length !== thetaDeg.length) return null;
  for (const row of gainDbi) {
    if (!row || row.length !== phiDeg.length) return null;
  }
  const thetaStep = (thetaDeg[1] ?? 0) - (thetaDeg[0] ?? 0);
  const phiStep = (phiDeg[1] ?? 0) - (phiDeg[0] ?? 0);
  if (!(thetaStep > 0) || !(phiStep > 0)) return null;
  return {
    theta_start: thetaDeg[0] ?? 0,
    theta_step: thetaStep,
    theta_count: thetaDeg.length,
    phi_start: phiDeg[0] ?? 0,
    phi_step: phiStep,
    phi_count: phiDeg.length,
    gain_dbi: gainDbi.map((row) => [...row]),
  };
}
