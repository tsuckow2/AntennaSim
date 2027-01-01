import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type FEMSimulationRequest, type FEMSimulationResult, HCURL_CAPABILITIES } from "../../fem";
import type { FEMWorkerMessage, FEMWorkerResponse } from "../worker-fem";

class MockWorker {
  static instances: MockWorker[] = [];

  terminated = false;
  lastPosted: unknown;
  private listeners: { message: Array<(event: MessageEvent<FEMWorkerResponse>) => void>; error: Array<(event: ErrorEvent) => void> } = {
    message: [],
    error: [],
  };

  constructor(..._args: unknown[]) {
    MockWorker.instances.push(this);
  }

  addEventListener(type: "message" | "error", callback: ((event: MessageEvent<FEMWorkerResponse>) => void) | ((event: ErrorEvent) => void)): void {
    if (type === "message") this.listeners.message.push(callback as (event: MessageEvent<FEMWorkerResponse>) => void);
    else this.listeners.error.push(callback as (event: ErrorEvent) => void);
  }

  removeEventListener(_type: "message" | "error", _callback: unknown): void {
    // No-op for this harness.
  }

  postMessage(message: unknown): void {
    this.lastPosted = message;
  }

  terminate(): void {
    this.terminated = true;
  }

  emitMessage(data: FEMWorkerResponse): void {
    const event = { data } as MessageEvent<FEMWorkerResponse>;
    for (const listener of this.listeners.message) listener(event);
  }

  emitError(message: string): void {
    const event = { message } as ErrorEvent;
    for (const listener of this.listeners.error) listener(event);
  }
}

const request: FEMSimulationRequest = {
  model_ir: {
    version: 1,
    paramSchemaVersion: 1,
    materials: [{ name: "air", epsilon_r: 1, mu_r: 1 }],
    entities: [{ id: "volume", kind: "box", center: [0, 0, 0], size: [0.1, 0.1, 0.1], material: "air" }],
    ports: [{ id: "feed", kind: "lumpedPort", positive: [0, 0, 0.002], negative: [0, 0, 0], impedance_ohms: 50 }],
    boundaries: [],
    meshHints: [],
  },
  start_mhz: 900,
  stop_mhz: 900,
  steps: 1,
  mesh_size_m: 0.001,
  reference_impedance_ohms: 50,
};

const okResult: FEMSimulationResult = {
  simulation_id: "sim",
  engine: "hcurl-wasm",
  computed_in_ms: 1,
  mesh: { nodes: 1, elements: 1, min_quality: 1, material_count: 1, boundary_count: 0, warnings: [] },
  reference_impedance_ohms: 50,
  frequency_data: [{
    frequency_mhz: 900,
    point_status: "ok",
    impedance_real_ohms: 50,
    impedance_imag_ohms: 0,
    s11_real: 0,
    s11_imag: 0,
    s11_db: -30,
    swr: 1,
  }],
  resonant_frequency_mhz: 900,
  warnings: [],
  capabilities: HCURL_CAPABILITIES,
};

describe("WasmEngine FEM cancellation/timeout coordinator", () => {
  beforeEach(() => {
    vi.resetModules();
    MockWorker.instances = [];
    vi.stubGlobal("Worker", MockWorker as unknown as typeof Worker);
  });

  afterEach(() => {
    vi.clearAllTimers();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("terminates/recreates FEM worker and rejects with cancelled partial result", async () => {
    const { WasmEngine } = await import("../index");
    const { FEMRunAbortedError } = await import("../../fem");
    const engine = new WasmEngine();
    const promise = engine.simulateFEM!(request);
    void promise.catch(() => undefined);
    expect(MockWorker.instances.length).toBe(1);

    engine.cancelFEM!();
    await expect(promise).rejects.toBeInstanceOf(FEMRunAbortedError);
    const aborted = await promise.catch((error) => error as InstanceType<typeof FEMRunAbortedError>);
    if (!(aborted instanceof FEMRunAbortedError)) throw new Error("expected FEMRunAbortedError");
    expect(aborted.kind).toBe("cancelled");
    expect(aborted.partialResult.frequency_data[0]!.point_status).toBe("cancelled");

    expect(MockWorker.instances[0]!.terminated).toBe(true);
    expect(MockWorker.instances.length).toBe(2);
  });

  it("ignores stale generation messages after cancellation and resolves fresh generation", async () => {
    const { WasmEngine } = await import("../index");
    const { FEMRunAbortedError } = await import("../../fem");
    const engine = new WasmEngine();
    const first = engine.simulateFEM!(request);
    void first.catch(() => undefined);
    const worker1 = MockWorker.instances[0]!;
    const msg1 = worker1.lastPosted as FEMWorkerMessage;

    engine.cancelFEM!();
    await expect(first).rejects.toBeInstanceOf(FEMRunAbortedError);

    worker1.emitMessage({ type: "success", id: msg1.id, generation: msg1.generation, result: okResult });

    const second = engine.simulateFEM!(request);
    const worker2 = MockWorker.instances[1]!;
    const msg2 = worker2.lastPosted as FEMWorkerMessage;
    worker2.emitMessage({ type: "success", id: msg2.id, generation: msg2.generation, result: okResult });

    await expect(second).resolves.toEqual(okResult);
  });

  it("marks pending requests as timeout after 60 minutes and recreates worker", async () => {
    vi.useFakeTimers();
    const { WasmEngine, FEM_POINT_TIMEOUT_MS } = await import("../index");
    const { FEMRunAbortedError } = await import("../../fem");
    expect(FEM_POINT_TIMEOUT_MS).toBe(60 * 60 * 1000);
    const engine = new WasmEngine();
    const promise = engine.simulateFEM!(request);
    void promise.catch(() => undefined);

    // The old 15-minute allowance killed legitimately long points on
    // large meshes (2027-01-01 airgap run); still alive at 15 minutes.
    await vi.advanceTimersByTimeAsync(15 * 60 * 1000 + 1);
    let settled = false;
    void promise.then(
      () => { settled = true; },
      () => { settled = true; },
    );
    await vi.advanceTimersByTimeAsync(0);
    expect(settled).toBe(false);

    await vi.advanceTimersByTimeAsync(FEM_POINT_TIMEOUT_MS - 15 * 60 * 1000);
    await expect(promise).rejects.toBeInstanceOf(FEMRunAbortedError);
    const aborted = await promise.catch((error) => error as InstanceType<typeof FEMRunAbortedError>);
    if (!(aborted instanceof FEMRunAbortedError)) throw new Error("expected FEMRunAbortedError");
    expect(aborted.kind).toBe("timeout");
    expect(aborted.message).toContain("timed out after 60 minutes without progress");
    expect(aborted.message).toContain("no progress was reported");
    expect(MockWorker.instances[0]!.terminated).toBe(true);
    expect(MockWorker.instances.length).toBe(2);
  });

  it("timeout message carries the last progress stage, point, and tet count", async () => {
    vi.useFakeTimers();
    const { runBrowserFEM, FEM_POINT_TIMEOUT_MS } = await import("../index");
    const { FEMRunAbortedError } = await import("../../fem");
    const promise = runBrowserFEM(request);
    void promise.catch(() => undefined);
    const worker = MockWorker.instances[0]!;
    const msg = worker.lastPosted as FEMWorkerMessage;
    worker.emitMessage({
      type: "progress", id: msg.id, generation: msg.generation,
      point_index: 0, points_total: 1, stage: "solving", tet_count: 475_068,
    });

    await vi.advanceTimersByTimeAsync(FEM_POINT_TIMEOUT_MS + 1);
    const aborted = await promise.catch((error) => error as InstanceType<typeof FEMRunAbortedError>);
    if (!(aborted instanceof FEMRunAbortedError)) throw new Error("expected FEMRunAbortedError");
    expect(aborted.kind).toBe("timeout");
    expect(aborted.message).toContain("last stage: solving point 1 of 1, 475,068 tets");
  });

  it("resets the watchdog on worker progress messages", async () => {
    vi.useFakeTimers();
    const { runBrowserFEM } = await import("../index");
    const { FEMRunAbortedError } = await import("../../fem");
    const seen: Array<{ pointIndex: number; pointsTotal: number; stage: string; tetCount?: number }> = [];
    const promise = runBrowserFEM(request, (progress) => {
      seen.push(progress);
    });
    void promise.catch(() => undefined);
    const worker = MockWorker.instances[0]!;
    const msg = worker.lastPosted as FEMWorkerMessage;

    // Progress just before the watchdog would fire keeps the run alive,
    // and the worker's tet estimate rides through to the UI callback.
    await vi.advanceTimersByTimeAsync(60 * 60 * 1000 - 1000);
    worker.emitMessage({ type: "progress", id: msg.id, generation: msg.generation, point_index: 1, points_total: 5, stage: "solving", tet_count: 475_068 });
    expect(seen).toEqual([{ pointIndex: 1, pointsTotal: 5, stage: "solving", tetCount: 475_068 }]);
    await vi.advanceTimersByTimeAsync(60 * 60 * 1000 - 1000);
    // Still alive: only ~60min-2s elapsed since the last progress message.
    let settled = false;
    void promise.then(
      () => { settled = true; },
      () => { settled = true; },
    );
    await vi.advanceTimersByTimeAsync(0);
    expect(settled).toBe(false);

    // A stale-generation progress message must not reset the watchdog.
    worker.emitMessage({ type: "progress", id: msg.id, generation: msg.generation + 1, point_index: 2, points_total: 5, stage: "solving" });
    await vi.advanceTimersByTimeAsync(2000);
    await expect(promise).rejects.toBeInstanceOf(FEMRunAbortedError);
    expect(MockWorker.instances[0]!.terminated).toBe(true);
  });

  it("propagates current-generation worker errors", async () => {
    const { WasmEngine } = await import("../index");
    const engine = new WasmEngine();
    const promise = engine.simulateFEM!(request);
    void promise.catch(() => undefined);
    const worker = MockWorker.instances[0]!;
    worker.emitError("boom");
    await expect(promise).rejects.toThrow(/FEM worker error: boom/);
  });
});
