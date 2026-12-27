import { beforeEach, describe, expect, it, vi } from "vitest";

import type { ModelIR } from "../../dsl/model-ir";
import {
  FDTDRunAbortedError,
  FDTDRunError,
  type FDTDSimulationRequest,
  type FDTDSimulationResult,
} from "../../engine/fdtd";
import type { FDTDProgressInfo } from "../../engine/wasm";

// The store's FDTD path talks to the browser worker through
// engine/wasm; mock that boundary (and the script worker, which the
// store also imports) so the state transitions run without a DOM.
vi.mock("../../engine/wasm", () => ({
  runBrowserFEM: vi.fn(),
  cancelBrowserFEM: vi.fn(),
  runBrowserFDTD: vi.fn(),
  cancelBrowserFDTD: vi.fn(),
}));
vi.mock("../../dsl/run-in-worker", () => ({
  runParametricScript: vi.fn(),
}));

import { cancelBrowserFDTD, runBrowserFDTD } from "../../engine/wasm";
import { useDslStore, type FdtdRunOptions } from "../dslStore";

const runBrowserFDTDMock = vi.mocked(runBrowserFDTD);
const cancelBrowserFDTDMock = vi.mocked(cancelBrowserFDTD);

const modelIR: ModelIR = {
  version: 1,
  paramSchemaVersion: 1,
  materials: [{ name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 58000000 }],
  entities: [
    {
      id: "patch",
      kind: "sheetRect",
      center: [0, 0, 0],
      size: [0.04, 0.02],
      normal: [0, 0, 1],
      material: "copper",
    },
  ],
  ports: [
    {
      id: "feed",
      kind: "lumpedPort",
      positive: [0, 0, 0.001],
      negative: [0, 0, -0.001],
      impedance_ohms: 50,
    },
  ],
  boundaries: [{ kind: "radiation", padding_m: 0.1 }],
  meshHints: [],
};

function fdtdResult(steps: number): FDTDSimulationResult {
  return {
    engine: "fdtd-webgpu",
    points: [],
    resonant_frequency_mhz: 908,
    rin_ohms: 42,
    s11min_db: -20,
    bandwidth_mhz: 30,
    tail_ratio: 0.001,
    cells: 1000000,
    steps,
    dt_s: 1e-12,
    reference_impedance_ohms: 50,
  };
}

const options: FdtdRunOptions = {
  start_mhz: 880,
  stop_mhz: 936,
  points: 61,
  steps: 30000,
  engine: "auto",
};

beforeEach(() => {
  vi.clearAllMocks();
  useDslStore.setState({
    result: { ir: modelIR, diagnostics: [] },
    fdtdStatus: "idle",
    fdtdResult: null,
    fdtdError: null,
    fdtdProgress: null,
    fdtdProvisional: null,
    fdtdRequestToken: 0,
    fdtdNotice: null,
    fdtdErrorStage: null,
    fdtdRetryOnCpu: false,
    fdtdLastOptions: null,
  });
});

describe("dslStore FDTD", () => {
  it("errors without a model from a successful script run", async () => {
    useDslStore.setState({ result: null });
    await useDslStore.getState().runFDTD(options);
    expect(useDslStore.getState().fdtdStatus).toBe("error");
    expect(useDslStore.getState().fdtdError).toBe(
      "Run the script successfully before starting FDTD",
    );
    expect(runBrowserFDTDMock).not.toHaveBeenCalled();
  });

  it("builds a model_ir request and stores the final result", async () => {
    const final = fdtdResult(30000);
    runBrowserFDTDMock.mockResolvedValue(final);
    await useDslStore
      .getState()
      .runFDTD({ ...options, cell_size_m: 0.001, port_id: "feed" });
    expect(runBrowserFDTDMock).toHaveBeenCalledTimes(1);
    const request = runBrowserFDTDMock.mock.calls[0]?.[0] as FDTDSimulationRequest;
    expect(request).toEqual({
      model_ir: modelIR,
      f_start_mhz: 880,
      f_stop_mhz: 936,
      n_freq: 61,
      steps: 30000,
      engine: "auto",
      cell_size_m: 0.001,
      port_id: "feed",
    });
    const state = useDslStore.getState();
    expect(state.fdtdStatus).toBe("success");
    expect(state.fdtdResult).toBe(final);
    expect(state.fdtdProvisional).toBeNull();
    expect(state.fdtdProgress).toBeNull();
    expect(state.fdtdError).toBeNull();
  });

  it("omits cell_size_m and port_id when not given (auto-derive / first port)", async () => {
    runBrowserFDTDMock.mockResolvedValue(fdtdResult(30000));
    await useDslStore.getState().runFDTD(options);
    const request = runBrowserFDTDMock.mock.calls[0]?.[0] as FDTDSimulationRequest;
    expect(request).not.toHaveProperty("cell_size_m");
    expect(request).not.toHaveProperty("port_id");
  });

  it("rejects invalid options via validateFDTDRequest before running", async () => {
    await useDslStore.getState().runFDTD({ ...options, points: 0 });
    expect(useDslStore.getState().fdtdStatus).toBe("error");
    expect(useDslStore.getState().fdtdError).toMatch(/n_freq/);
    expect(runBrowserFDTDMock).not.toHaveBeenCalled();

    await useDslStore.getState().runFDTD({ ...options, cell_size_m: -1 });
    expect(useDslStore.getState().fdtdError).toMatch(/cell_size_m/);
    expect(runBrowserFDTDMock).not.toHaveBeenCalled();
  });

  it("tracks provisional snapshots from progress and keeps them on cancel", async () => {
    const provisional = fdtdResult(5000);
    let rejectRun: (error: Error) => void = () => undefined;
    runBrowserFDTDMock.mockImplementation((_request, onProgress) => {
      const progress: FDTDProgressInfo = {
        stepsDone: 5000,
        stepsTotal: 30000,
        stage: "solving",
        provisional,
      };
      onProgress?.(progress);
      // A later snapshot-less update must not clear the provisional.
      onProgress?.({ stepsDone: 6000, stepsTotal: 30000, stage: "solving" });
      return new Promise((_resolve, reject) => {
        rejectRun = reject;
      });
    });

    const run = useDslStore.getState().runFDTD(options);
    expect(useDslStore.getState().fdtdStatus).toBe("running");
    expect(useDslStore.getState().fdtdProvisional).toBe(provisional);
    expect(useDslStore.getState().fdtdProgress?.stepsDone).toBe(6000);

    useDslStore.getState().cancelFDTD();
    expect(cancelBrowserFDTDMock).toHaveBeenCalledTimes(1);
    expect(useDslStore.getState().fdtdStatus).toBe("cancelled");
    expect(useDslStore.getState().fdtdProvisional).toBe(provisional);

    rejectRun(new FDTDRunAbortedError("cancelled", "FDTD run cancelled"));
    await run;
    expect(useDslStore.getState().fdtdStatus).toBe("cancelled");
    expect(useDslStore.getState().fdtdProvisional).toBe(provisional);
    expect(useDslStore.getState().fdtdResult).toBeNull();
  });

  it("keeps the last provisional on error; timeout aborts are errors", async () => {
    const provisional = fdtdResult(5000);
    runBrowserFDTDMock.mockImplementation((_request, onProgress) => {
      onProgress?.({
        stepsDone: 5000,
        stepsTotal: 30000,
        stage: "solving",
        provisional,
      });
      return Promise.reject(
        new FDTDRunAbortedError("timeout", "FDTD run timed out"),
      );
    });
    await useDslStore.getState().runFDTD(options);
    const state = useDslStore.getState();
    expect(state.fdtdStatus).toBe("error");
    expect(state.fdtdError).toBe("FDTD run timed out");
    expect(state.fdtdProvisional).toBe(provisional);
  });

  it("script change invalidates a running FDTD run and stops the worker", async () => {
    let resolveRun: (result: FDTDSimulationResult) => void = () => undefined;
    runBrowserFDTDMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveRun = resolve;
        }),
    );
    const run = useDslStore.getState().runFDTD(options);
    const token = useDslStore.getState().fdtdRequestToken;

    useDslStore.getState().setScript("// edited");
    expect(cancelBrowserFDTDMock).toHaveBeenCalledTimes(1);
    expect(useDslStore.getState().fdtdStatus).toBe("cancelled");
    expect(useDslStore.getState().fdtdRequestToken).toBe(token + 1);

    // The stale run resolving afterwards must not resurrect state.
    resolveRun(fdtdResult(30000));
    await run;
    expect(useDslStore.getState().fdtdStatus).toBe("cancelled");
    expect(useDslStore.getState().fdtdResult).toBeNull();
  });

  it("script change marks a completed result cancelled (stale), like FEM", () => {
    useDslStore.setState({
      fdtdStatus: "success",
      fdtdResult: fdtdResult(30000),
    });
    useDslStore.getState().setScript("// edited");
    expect(useDslStore.getState().fdtdStatus).toBe("cancelled");
    expect(cancelBrowserFDTDMock).not.toHaveBeenCalled();
  });

  it("records fallback notice, stage, and retry flag; retry re-runs on CPU", async () => {
    runBrowserFDTDMock.mockImplementationOnce((_request, onProgress) => {
      onProgress?.({
        stepsDone: 0,
        stepsTotal: 5688,
        stage: "solving",
        notice: "Auto fell back to CPU WASM.",
      });
      return Promise.reject(
        new FDTDRunError("solving", "device lost", true),
      );
    });
    await useDslStore.getState().runFDTD(options);
    let state = useDslStore.getState();
    expect(state.fdtdStatus).toBe("error");
    expect(state.fdtdNotice).toBe("Auto fell back to CPU WASM.");
    expect(state.fdtdErrorStage).toBe("solving");
    expect(state.fdtdRetryOnCpu).toBe(true);
    expect(state.fdtdLastOptions).toEqual(options);

    const capped = {
      ...fdtdResult(5688),
      engine: "fdtd-wasm" as const,
      requested_steps: 30000,
      fallback_notice: "capped",
    };
    runBrowserFDTDMock.mockResolvedValueOnce(capped);
    await useDslStore.getState().retryFDTDOnCpu();
    const retryRequest = runBrowserFDTDMock.mock.calls[1]?.[0] as FDTDSimulationRequest;
    expect(retryRequest.engine).toBe("wasm");
    expect(retryRequest.allow_long_cpu_run).toBeUndefined();
    state = useDslStore.getState();
    expect(state.fdtdStatus).toBe("success");
    expect(state.fdtdNotice).toBe("capped");
    expect(state.fdtdRetryOnCpu).toBe(false);

    runBrowserFDTDMock.mockResolvedValueOnce(fdtdResult(30000));
    await useDslStore.getState().retryFDTDOnCpu(true);
    const uncappedRequest = runBrowserFDTDMock.mock.calls[2]?.[0] as FDTDSimulationRequest;
    expect(uncappedRequest.engine).toBe("wasm");
    expect(uncappedRequest.allow_long_cpu_run).toBe(true);
  });

  it("threads far_field into the request and marks the pattern source", async () => {
    const final: FDTDSimulationResult = {
      ...fdtdResult(30000),
      far_field: {
        available: true,
        frequency_mhz: 908,
        theta_deg: [0, 5],
        phi_deg: [0, 5],
        gain_dbi: [[1, 2], [3, 4]],
        directivity_dbi: [[2, 3], [4, 5]],
        max_gain_dbi: 4,
        max_gain_theta_deg: 5,
        max_gain_phi_deg: 5,
        max_directivity_dbi: 5,
        radiated_power_w: 0.5,
        accepted_power_w: 1,
        radiation_efficiency: 0.5,
        box_flux_w: 0.49,
        flux_ratio: 0.98,
        ntff_samples: 1000,
      },
    };
    runBrowserFDTDMock.mockResolvedValue(final);
    await useDslStore.getState().runFDTD({ ...options, far_field: true });
    const request = runBrowserFDTDMock.mock.calls[0]?.[0] as FDTDSimulationRequest;
    expect(request.far_field).toEqual({});
    expect(useDslStore.getState().lastPatternEngine).toBe("fdtd");

    // Without the option, no far_field is requested.
    runBrowserFDTDMock.mockResolvedValue(fdtdResult(30000));
    await useDslStore.getState().runFDTD(options);
    const plain = runBrowserFDTDMock.mock.calls[1]?.[0] as FDTDSimulationRequest;
    expect(plain).not.toHaveProperty("far_field");
  });

  it("cancelFDTD is a no-op when nothing is running", () => {
    useDslStore.getState().cancelFDTD();
    expect(cancelBrowserFDTDMock).not.toHaveBeenCalled();
    expect(useDslStore.getState().fdtdStatus).toBe("idle");
  });
});
