import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SNYDER_FDTD_PRESET, type FDTDSimulationResult } from "../../fdtd";
import type { FDTDWorkerMessage, FDTDWorkerResponse } from "../worker-fdtd";

class MockWorker {
  static instances: MockWorker[] = [];

  terminated = false;
  lastPosted: unknown;
  private listeners: { message: Array<(event: MessageEvent<FDTDWorkerResponse>) => void>; error: Array<(event: ErrorEvent) => void> } = {
    message: [],
    error: [],
  };

  constructor(..._args: unknown[]) {
    MockWorker.instances.push(this);
  }

  addEventListener(type: "message" | "error", callback: ((event: MessageEvent<FDTDWorkerResponse>) => void) | ((event: ErrorEvent) => void)): void {
    if (type === "message") this.listeners.message.push(callback as (event: MessageEvent<FDTDWorkerResponse>) => void);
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

  emitMessage(data: FDTDWorkerResponse): void {
    const event = { data } as MessageEvent<FDTDWorkerResponse>;
    for (const listener of this.listeners.message) listener(event);
  }

  emitError(message: string): void {
    const event = { message } as ErrorEvent;
    for (const listener of this.listeners.error) listener(event);
  }
}

const okResult: FDTDSimulationResult = {
  engine: "fdtd-wasm",
  points: [{
    frequency_mhz: 2437,
    impedance_real_ohms: 50,
    impedance_imag_ohms: 0,
    s11_db: -30,
  }],
  resonant_frequency_mhz: 2437,
  rin_ohms: 50,
  s11min_db: -30,
  bandwidth_mhz: 54,
  tail_ratio: 1e-6,
  cells: 1000,
  steps: SNYDER_FDTD_PRESET.steps,
  dt_s: 1e-12,
};

describe("WasmEngine FDTD cancellation/timeout coordinator", () => {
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

  it("posts an fdtd_simulate message and resolves with the worker result", async () => {
    const { WasmEngine } = await import("../index");
    const engine = new WasmEngine();
    const promise = engine.simulateFDTD!(SNYDER_FDTD_PRESET);
    const worker = MockWorker.instances[0]!;
    const msg = worker.lastPosted as FDTDWorkerMessage;
    expect(msg.type).toBe("fdtd_simulate");
    expect(msg.request).toEqual(SNYDER_FDTD_PRESET);

    worker.emitMessage({ type: "success", id: msg.id, generation: msg.generation, result: okResult });
    await expect(promise).resolves.toEqual(okResult);
  });

  it("passes live provisional snapshots through progress", async () => {
    const { runBrowserFDTD } = await import("../index");
    const seen: unknown[] = [];
    const promise = runBrowserFDTD(SNYDER_FDTD_PRESET, (progress) => {
      seen.push(progress);
    });
    const worker = MockWorker.instances[0]!;
    const msg = worker.lastPosted as FDTDWorkerMessage;
    const snapshot = { ...okResult, steps: 64, tail_ratio: 0.05 };
    worker.emitMessage({
      type: "progress",
      id: msg.id,
      generation: msg.generation,
      steps_done: 64,
      steps_total: SNYDER_FDTD_PRESET.steps,
      stage: "solving",
      snapshot,
    });
    worker.emitMessage({
      type: "progress",
      id: msg.id,
      generation: msg.generation,
      steps_done: 128,
      steps_total: SNYDER_FDTD_PRESET.steps,
      stage: "solving",
    });
    worker.emitMessage({ type: "success", id: msg.id, generation: msg.generation, result: okResult });
    await expect(promise).resolves.toEqual(okResult);
    expect(seen).toEqual([
      {
        stepsDone: 64,
        stepsTotal: SNYDER_FDTD_PRESET.steps,
        stage: "solving",
        provisional: snapshot,
      },
      { stepsDone: 128, stepsTotal: SNYDER_FDTD_PRESET.steps, stage: "solving" },
    ]);
  });

  it("terminates/recreates FDTD worker and rejects as cancelled", async () => {
    const { WasmEngine } = await import("../index");
    const { FDTDRunAbortedError } = await import("../../fdtd");
    const engine = new WasmEngine();
    const promise = engine.simulateFDTD!(SNYDER_FDTD_PRESET);
    void promise.catch(() => undefined);
    expect(MockWorker.instances.length).toBe(1);

    engine.cancelFDTD!();
    await expect(promise).rejects.toBeInstanceOf(FDTDRunAbortedError);
    const aborted = await promise.catch((error) => error as InstanceType<typeof FDTDRunAbortedError>);
    if (!(aborted instanceof FDTDRunAbortedError)) throw new Error("expected FDTDRunAbortedError");
    expect(aborted.kind).toBe("cancelled");

    expect(MockWorker.instances[0]!.terminated).toBe(true);
    expect(MockWorker.instances.length).toBe(2);
  });

  it("ignores stale generation messages after cancellation and resolves fresh generation", async () => {
    const { WasmEngine } = await import("../index");
    const { FDTDRunAbortedError } = await import("../../fdtd");
    const engine = new WasmEngine();
    const first = engine.simulateFDTD!(SNYDER_FDTD_PRESET);
    void first.catch(() => undefined);
    const worker1 = MockWorker.instances[0]!;
    const msg1 = worker1.lastPosted as FDTDWorkerMessage;

    engine.cancelFDTD!();
    await expect(first).rejects.toBeInstanceOf(FDTDRunAbortedError);

    worker1.emitMessage({ type: "success", id: msg1.id, generation: msg1.generation, result: okResult });

    const second = engine.simulateFDTD!(SNYDER_FDTD_PRESET);
    const worker2 = MockWorker.instances[1]!;
    const msg2 = worker2.lastPosted as FDTDWorkerMessage;
    expect(msg2.generation).not.toBe(msg1.generation);
    worker2.emitMessage({ type: "success", id: msg2.id, generation: msg2.generation, result: okResult });

    await expect(second).resolves.toEqual(okResult);
  });

  it("marks pending requests as timeout and recreates worker", async () => {
    vi.useFakeTimers();
    const { WasmEngine } = await import("../index");
    const { FDTDRunAbortedError } = await import("../../fdtd");
    const engine = new WasmEngine();
    const promise = engine.simulateFDTD!(SNYDER_FDTD_PRESET);
    void promise.catch(() => undefined);

    await vi.advanceTimersByTimeAsync(15 * 60 * 1000 + 1);
    await expect(promise).rejects.toBeInstanceOf(FDTDRunAbortedError);
    const aborted = await promise.catch((error) => error as InstanceType<typeof FDTDRunAbortedError>);
    if (!(aborted instanceof FDTDRunAbortedError)) throw new Error("expected FDTDRunAbortedError");
    expect(aborted.kind).toBe("timeout");
    expect(MockWorker.instances[0]!.terminated).toBe(true);
    expect(MockWorker.instances.length).toBe(2);
  });

  it("resets the watchdog on worker progress messages", async () => {
    vi.useFakeTimers();
    const { runBrowserFDTD } = await import("../index");
    const { FDTDRunAbortedError } = await import("../../fdtd");
    const seen: Array<{ stepsDone: number; stepsTotal: number; stage: string }> = [];
    const promise = runBrowserFDTD(SNYDER_FDTD_PRESET, (progress) => {
      seen.push(progress);
    });
    void promise.catch(() => undefined);
    const worker = MockWorker.instances[0]!;
    const msg = worker.lastPosted as FDTDWorkerMessage;

    // Progress just before the watchdog would fire keeps the run alive.
    await vi.advanceTimersByTimeAsync(15 * 60 * 1000 - 1000);
    worker.emitMessage({ type: "progress", id: msg.id, generation: msg.generation, steps_done: 2000, steps_total: 30000, stage: "solving" });
    expect(seen).toEqual([{ stepsDone: 2000, stepsTotal: 30000, stage: "solving" }]);
    await vi.advanceTimersByTimeAsync(15 * 60 * 1000 - 1000);
    let settled = false;
    void promise.then(
      () => { settled = true; },
      () => { settled = true; },
    );
    await vi.advanceTimersByTimeAsync(0);
    expect(settled).toBe(false);

    // A stale-generation progress message must not reset the watchdog.
    worker.emitMessage({ type: "progress", id: msg.id, generation: msg.generation + 1, steps_done: 4000, steps_total: 30000, stage: "solving" });
    await vi.advanceTimersByTimeAsync(2000);
    await expect(promise).rejects.toBeInstanceOf(FDTDRunAbortedError);
    expect(MockWorker.instances[0]!.terminated).toBe(true);
  });

  it("propagates worker error messages and worker crashes", async () => {
    const { WasmEngine } = await import("../index");
    const engine = new WasmEngine();

    const first = engine.simulateFDTD!(SNYDER_FDTD_PRESET);
    void first.catch(() => undefined);
    const worker = MockWorker.instances[0]!;
    const msg = worker.lastPosted as FDTDWorkerMessage;
    worker.emitMessage({
      type: "error",
      id: msg.id,
      generation: msg.generation,
      message: "Native FDTD solver failed to load (fetch failed)",
      stage: "loading-native",
    });
    await expect(first).rejects.toThrow(/Native FDTD solver failed to load/);

    const second = engine.simulateFDTD!(SNYDER_FDTD_PRESET);
    void second.catch(() => undefined);
    worker.emitError("boom");
    await expect(second).rejects.toThrow(/FDTD worker error: boom/);
    expect(MockWorker.instances[0]!.terminated).toBe(true);
  });

  it("preserves stage and retry-on-CPU on worker errors, notice on progress", async () => {
    const { runBrowserFDTD } = await import("../index");
    const { FDTDRunError } = await import("../../fdtd");
    const seen: unknown[] = [];
    const promise = runBrowserFDTD(SNYDER_FDTD_PRESET, (progress) => {
      seen.push(progress);
    });
    void promise.catch(() => undefined);
    const worker = MockWorker.instances[0]!;
    const msg = worker.lastPosted as FDTDWorkerMessage;
    worker.emitMessage({
      type: "progress",
      id: msg.id,
      generation: msg.generation,
      steps_done: 0,
      steps_total: 5688,
      stage: "solving",
      notice: "Auto fell back to CPU WASM.",
    });
    worker.emitMessage({
      type: "error",
      id: msg.id,
      generation: msg.generation,
      message: "FDTD WebGPU run failed: device lost",
      stage: "solving",
      retry_on_cpu: true,
    });
    const error = await promise.catch((e: unknown) => e);
    expect(error).toBeInstanceOf(FDTDRunError);
    expect((error as InstanceType<typeof FDTDRunError>).stage).toBe("solving");
    expect((error as InstanceType<typeof FDTDRunError>).retryOnCpu).toBe(true);
    expect(seen).toEqual([
      {
        stepsDone: 0,
        stepsTotal: 5688,
        stage: "solving",
        notice: "Auto fell back to CPU WASM.",
      },
    ]);
  });
});
