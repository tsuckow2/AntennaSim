/**
 * DSL store — state for the Parametric Script Editor page.
 *
 * Holds the current script source, user-edited parameter values, the last
 * ScriptExecution result, and run status.  The store does NOT auto-run on
 * parameter changes; callers schedule debounced re-runs themselves.
 */

import { create } from "zustand";
import type { ScriptExecution } from "../dsl/executor";
import { runParametricScript } from "../dsl/run-in-worker";
import {
  runBrowserFEM,
  cancelBrowserFEM,
  runBrowserFDTD,
  cancelBrowserFDTD,
  type FDTDProgressInfo,
  type FEMProgressInfo,
} from "../engine/wasm";
import {
  FEMRunAbortedError,
  validateFEMSweep,
  type FEMSimulationRequest,
  type FEMSimulationResult,
} from "../engine/fem";
import {
  FDTDRunAbortedError,
  FDTDRunError,
  validateFDTDRequest,
  type FDTDEngineChoice,
  type FDTDSimulationRequest,
  type FDTDSimulationResult,
} from "../engine/fdtd";
import { appendSnapshot } from "../components/results/fdtd-panel-state";
import type { ModelIR } from "../dsl/model-ir";
import type { ExampleScript } from "../data/exampleScripts";
import PATCH_SRC from "../dsl/examples/patch_908_directional.js?raw";

export type DslRunStatus = "idle" | "running" | "success" | "error";
export type FemRunStatus =
  | "idle"
  | "running"
  | "success"
  | "error"
  | "cancelled";
export type FdtdRunStatus =
  | "idle"
  | "running"
  | "success"
  | "error"
  | "cancelled";

/** Options for runFDTD; the model comes from the last script run. */
export interface FdtdRunOptions {
  start_mhz: number;
  stop_mhz: number;
  /** Frequency points extracted from the ringdown (n_freq). */
  points: number;
  /** Total FDTD time steps to run. */
  steps: number;
  engine: FDTDEngineChoice;
  /** Target fine-cell size in metres; omitted = auto-derive. */
  cell_size_m?: number;
  /** Port to drive; omitted = the model's first port. */
  port_id?: string;
  /** Explicit override of the CPU budget cap (slice 4). */
  allow_long_cpu_run?: boolean;
  /** Request the NTFF far-field pattern at band centre (slice 6). */
  far_field?: boolean;
}

/** FEM sweep controls. Start/stop MHz are the shared model band:
 * FDTD shares them (the band belongs to the model, not the solver). */
export interface FemSweepControls {
  start: number;
  stop: number;
  steps: number;
  mesh: number;
  z0: number;
  portId: string;
}

/** FDTD-specific controls (band comes from FemSweepControls). */
export interface FdtdControls {
  points: number;
  steps: number;
  engine: FDTDEngineChoice;
  /** Cell size mm; 0 = auto-derive in the solver. */
  cellMm: number;
  portId: string;
  farField: boolean;
}

export const DEFAULT_FEM_SWEEP: FemSweepControls = {
  start: 880,
  stop: 936,
  steps: 1,
  mesh: 0.015,
  z0: 50,
  portId: "",
};

// 100k steps: a 30k record is far too short for a patch ringdown
// (tail ~0.21, S11min badly understated — measured 2026-12-20);
// provisional snapshots show progress long before it finishes.
export const DEFAULT_FDTD_CONTROLS: FdtdControls = {
  points: 61,
  steps: 100000,
  engine: "auto",
  cellMm: 0,
  portId: "",
  farField: true,
};

interface DslState {
  /** Current script source */
  script: string;
  /** User-set parameter values (keyed by param key) */
  paramValues: Record<string, unknown>;
  /** Run lifecycle status */
  status: DslRunStatus;
  /** Last execution result (schema and/or IR may be absent on failure) */
  result: ScriptExecution | null;
  /** Worker-level error message (timeout, crash — separate from diagnostics) */
  runError: string | null;
  femStatus: FemRunStatus;
  femResult: FEMSimulationResult | null;
  femError: string | null;
  femRequestToken: number;
  /** Latest worker progress while a FEM run is in flight (null otherwise). */
  femProgress: FEMProgressInfo | null;
  /** Wall-clock start of the in-flight FEM run (null otherwise), for
   * the panel's ticking elapsed timer — the worker is blocked inside
   * one solve point, so elapsed is a main-thread concern. */
  femStartedAt: number | null;
  fdtdStatus: FdtdRunStatus;
  fdtdResult: FDTDSimulationResult | null;
  fdtdError: string | null;
  /** Latest worker progress while an FDTD run is in flight. Kept after
   * cancel/error so the panel can say how far the record got. */
  fdtdProgress: FDTDProgressInfo | null;
  /** Last provisional snapshot from progress updates. Kept visible
   * (labelled provisional) after cancel/error; cleared by a new run
   * and superseded by the final result on success. */
  fdtdProvisional: FDTDSimulationResult | null;
  /** Earlier provisional snapshots, for convergence deltas. */
  fdtdProvisionalHistory: FDTDSimulationResult[];
  fdtdRequestToken: number;
  /** Fallback/budget notice for the current/last run, when labelled. */
  fdtdNotice: string | null;
  /** Stage the last run failed at, when reported. */
  fdtdErrorStage: string | null;
  /** Offer a user-clicked CPU retry (GPU failure). */
  fdtdRetryOnCpu: boolean;
  /** Options of the last run, for retry-on-CPU / uncapped re-run. */
  fdtdLastOptions: FdtdRunOptions | null;
  /** Which solver produced the newest far-field pattern, for the
   * 3D overlay precedence (latest completed run wins). */
  lastPatternEngine: "fem" | "fdtd" | null;
  /** Sweep/FDTD controls live in the store, not the panel: the page
   * mounts two ScriptEditorPanel instances (desktop + mobile sheet),
   * and component-local state let them diverge — selecting an
   * example applied its band in one instance while the other (or a
   * remount) still showed the 880/936 default with the new script
   * loaded (found 2026-12-27). */
  femSweep: FemSweepControls;
  fdtdControls: FdtdControls;

  /** Replace the entire script source and reset execution state */
  setScript: (script: string) => void;
  /** Load an example: replace source, apply its band and suggested
   * FEM mesh (or the default mesh), clear ports.
   * Caller re-runs the script. Manual band edits afterwards persist
   * until another example is loaded; editing the script to custom
   * does not reset the band. */
  loadExample: (example: ExampleScript) => void;
  setFemSweep: (patch: Partial<FemSweepControls>) => void;
  setFdtdControls: (patch: Partial<FdtdControls>) => void;
  /** Update a single param value (does not trigger a re-run) */
  setParamValue: (key: string, value: unknown) => void;
  /** Replace all param values at once */
  setParamValues: (values: Record<string, unknown>) => void;
  /** Execute the script inside a Web Worker and update state */
  runScript: () => Promise<void>;
  runFEM: (options: Omit<FEMSimulationRequest, "model_ir">) => Promise<void>;
  cancelFEM: () => void;
  runFDTD: (options: FdtdRunOptions) => Promise<void>;
  cancelFDTD: () => void;
  /** Re-run the last FDTD options on CPU (user-clicked retry). */
  retryFDTDOnCpu: (allowLongCpuRun?: boolean) => Promise<void>;
}

export const useDslStore = create<DslState>((set, get) => ({
  script: PATCH_SRC,
  paramValues: {},
  status: "idle",
  result: null,
  runError: null,
  femStatus: "idle",
  femResult: null,
  femError: null,
  femRequestToken: 0,
  femProgress: null,
  femStartedAt: null,
  fdtdStatus: "idle",
  fdtdResult: null,
  fdtdError: null,
  fdtdProgress: null,
  fdtdProvisional: null,
  fdtdProvisionalHistory: [],
  fdtdRequestToken: 0,
  fdtdNotice: null,
  fdtdErrorStage: null,
  fdtdRetryOnCpu: false,
  fdtdLastOptions: null,
  lastPatternEngine: null,
  femSweep: { ...DEFAULT_FEM_SWEEP },
  fdtdControls: { ...DEFAULT_FDTD_CONTROLS },

  setScript: (script) => {
    // A script edit invalidates any FDTD run of the old model. Unlike
    // FEM (minutes at most), a CPU FDTD record can run for hours, so
    // actually stop the worker instead of only discarding its result.
    if (get().fdtdStatus === "running") cancelBrowserFDTD();
    set((state) => ({
      script,
      paramValues: {},
      result: null,
      status: "idle",
      runError: null,
      femStatus:
        state.femStatus === "running" || state.femResult ? "cancelled" : "idle",
      femError: null,
      femProgress: null,
      femStartedAt: null,
      femRequestToken: state.femRequestToken + 1,
      fdtdStatus:
        state.fdtdStatus === "running" || state.fdtdResult || state.fdtdProvisional
          ? "cancelled"
          : "idle",
      fdtdError: null,
      fdtdProgress: null,
      fdtdRequestToken: state.fdtdRequestToken + 1,
      fdtdNotice: null,
      fdtdErrorStage: null,
      fdtdRetryOnCpu: false,
      fdtdLastOptions: null,
    }));
  },

  loadExample: (example) => {
    get().setScript(example.source);
    set((s) => ({
      femSweep: {
        ...s.femSweep,
        start: example.bandMhz.start,
        stop: example.bandMhz.stop,
        // Like the band, the mesh belongs to the example: an example
        // without a suggestion resets to the default rather than
        // inheriting e.g. the airgap example's coarse 40 mm.
        mesh: example.femMeshM ?? DEFAULT_FEM_SWEEP.mesh,
        portId: "",
      },
      fdtdControls: {
        ...s.fdtdControls,
        steps: example.fdtdSteps ?? DEFAULT_FDTD_CONTROLS.steps,
        portId: "",
      },
    }));
  },

  setFemSweep: (patch) =>
    set((s) => ({ femSweep: { ...s.femSweep, ...patch } })),

  setFdtdControls: (patch) =>
    set((s) => ({ fdtdControls: { ...s.fdtdControls, ...patch } })),

  setParamValue: (key, value) =>
    set((s) => ({ paramValues: { ...s.paramValues, [key]: value } })),

  setParamValues: (values) => set({ paramValues: values }),

  runScript: async () => {
    const { script, paramValues } = get();
    set({ status: "running", runError: null });
    try {
      const hasValues = Object.keys(paramValues).length > 0;
      const result = await runParametricScript(
        { code: script, values: hasValues ? paramValues : undefined },
        { timeoutMs: 5000 },
      );
      // Populate defaults for params not yet in paramValues (first run only)
      const updated = { ...paramValues };
      let populated = false;
      if (result.schema) {
        for (const [key, def] of Object.entries(result.schema.params)) {
          if (!(key in updated) && "default" in def) {
            updated[key] = def.default as unknown;
            populated = true;
          }
        }
      }
      set({
        status: result.ir !== undefined ? "success" : "error",
        result,
        runError: null,
        ...(populated ? { paramValues: updated } : {}),
      });
    } catch (err) {
      set({
        status: "error",
        runError: err instanceof Error ? err.message : String(err),
      });
    }
  },
  runFEM: async (options) => {
    const state = get();
    const modelIR = state.result?.ir;
    if (!modelIR) {
      set({
        femStatus: "error",
        femError: "Run the script successfully before starting FEM",
      });
      return;
    }
    try {
      validateFEMSweep(options.start_mhz, options.stop_mhz, options.steps);
      if (!Number.isFinite(options.mesh_size_m) || options.mesh_size_m <= 0) {
        throw new Error("FEM mesh size must be a positive finite value");
      }
      if (
        !Number.isFinite(options.reference_impedance_ohms) ||
        options.reference_impedance_ohms <= 0
      ) {
        throw new Error(
          "FEM reference impedance must be a positive finite value",
        );
      }
    } catch (error) {
      set({
        femStatus: "error",
        femError: error instanceof Error ? error.message : String(error),
      });
      return;
    }
    const token = state.femRequestToken + 1;
    set({ femStatus: "running", femError: null, femProgress: null, femStartedAt: Date.now(), femRequestToken: token });
    try {
      // FEM always runs in the browser via the FEM worker (native hcurl WASM
      // first, TypeScript H(curl) fallback flagged in the result warnings),
      // independent of the VITE_ENGINE selection used for NEC2 simulations.
      const result = await runBrowserFEM(
        {
          ...options,
          // Air grading on for parametric runs (caller may opt out):
          // it only coarsens pure-air padding / board-margin intervals
          // geometrically away from the geometry — geometry resolution
          // is untouched — and the reference-preset validation runs
          // already solve graded. Without it the airgap example's
          // tensor floor is 530,334 tets at its 40 mm suggested mesh;
          // graded it is 475,068.
          mesh_air_grading: options.mesh_air_grading ?? true,
          model_ir: modelIR as ModelIR,
        },
        (progress) => {
          if (get().femRequestToken !== token) return;
          set({ femProgress: progress });
        },
      );
      if (get().femRequestToken !== token) return;
      set({
        femStatus: "success",
        femResult: result,
        femError: null,
        femProgress: null,
        femStartedAt: null,
        ...(result.gain_data?.patterns?.length
          ? { lastPatternEngine: "fem" as const }
          : {}),
      });
    } catch (error) {
      if (get().femRequestToken !== token) return;
      if (error instanceof FEMRunAbortedError) {
        set({
          femStatus: error.kind === "cancelled" ? "cancelled" : "error",
          femResult: error.partialResult,
          femError: error.message,
          femProgress: null,
          femStartedAt: null,
        });
        return;
      }
      set({
        femStatus: "error",
        femError: error instanceof Error ? error.message : String(error),
        femProgress: null,
        femStartedAt: null,
      });
    }
  },
  cancelFEM: () => {
    cancelBrowserFEM();
    set({ femStatus: "cancelled", femError: "FEM run cancelled", femProgress: null, femStartedAt: null });
  },
  runFDTD: async (options) => {
    const state = get();
    const modelIR = state.result?.ir;
    if (!modelIR) {
      set({
        fdtdStatus: "error",
        fdtdError: "Run the script successfully before starting FDTD",
      });
      return;
    }
    const request: FDTDSimulationRequest = {
      model_ir: modelIR as ModelIR,
      f_start_mhz: options.start_mhz,
      f_stop_mhz: options.stop_mhz,
      n_freq: options.points,
      steps: options.steps,
      engine: options.engine,
      ...(options.cell_size_m !== undefined
        ? { cell_size_m: options.cell_size_m }
        : {}),
      ...(options.port_id ? { port_id: options.port_id } : {}),
      ...(options.allow_long_cpu_run ? { allow_long_cpu_run: true } : {}),
      ...(options.far_field ? { far_field: {} } : {}),
    };
    try {
      validateFDTDRequest(request);
    } catch (error) {
      set({
        fdtdStatus: "error",
        fdtdError: error instanceof Error ? error.message : String(error),
      });
      return;
    }
    const token = state.fdtdRequestToken + 1;
    set({
      fdtdStatus: "running",
      fdtdError: null,
      fdtdProgress: null,
      fdtdProvisional: null,
      fdtdProvisionalHistory: [],
      fdtdRequestToken: token,
      fdtdNotice: null,
      fdtdErrorStage: null,
      fdtdRetryOnCpu: false,
      fdtdLastOptions: options,
    });
    try {
      // FDTD always runs in the browser via the FDTD worker (Rust
      // fdtd_solver.wasm, WebGPU stepping when chosen/available),
      // independent of the VITE_ENGINE selection, like runFEM.
      const result = await runBrowserFDTD(request, (progress) => {
        if (get().fdtdRequestToken !== token) return;
        set({
          fdtdProgress: progress,
          // Snapshots are throttled by the worker; most progress
          // updates carry none and keep the last provisional visible.
          ...(progress.provisional
            ? {
                fdtdProvisional: progress.provisional,
                fdtdProvisionalHistory:
                  appendSnapshot(
                    get().fdtdProvisionalHistory,
                    progress.provisional,
                  ) ?? [],
              }
            : {}),
          ...(progress.notice ? { fdtdNotice: progress.notice } : {}),
        });
      });
      if (get().fdtdRequestToken !== token) return;
      set({
        fdtdStatus: "success",
        fdtdResult: result,
        fdtdError: null,
        fdtdProgress: null,
        fdtdProvisional: null,
        fdtdNotice: result.fallback_notice ?? null,
        fdtdRetryOnCpu: false,
        ...(result.far_field?.available
          ? { lastPatternEngine: "fdtd" as const }
          : {}),
      });
    } catch (error) {
      if (get().fdtdRequestToken !== token) return;
      if (error instanceof FDTDRunAbortedError && error.kind === "cancelled") {
        // Keep fdtdProvisional/fdtdProgress: the last snapshot stays
        // visible, labelled cancelled/provisional.
        set({ fdtdStatus: "cancelled", fdtdError: error.message });
        return;
      }
      set({
        fdtdStatus: "error",
        fdtdError: error instanceof Error ? error.message : String(error),
        fdtdErrorStage: error instanceof FDTDRunError ? error.stage : null,
        fdtdRetryOnCpu: error instanceof FDTDRunError && error.retryOnCpu,
      });
    }
  },
  retryFDTDOnCpu: async (allowLongCpuRun = false) => {
    const last = get().fdtdLastOptions;
    if (!last || get().fdtdStatus === "running") return;
    await get().runFDTD({
      ...last,
      engine: "wasm",
      ...(allowLongCpuRun ? { allow_long_cpu_run: true } : {}),
    });
  },
  cancelFDTD: () => {
    if (get().fdtdStatus !== "running") return;
    cancelBrowserFDTD();
    // The in-flight runFDTD also lands here via FDTDRunAbortedError;
    // setting state now keeps the UI responsive. Provisional and
    // progress are kept so the last snapshot stays visible.
    set({ fdtdStatus: "cancelled", fdtdError: "FDTD run cancelled" });
  },
}));
