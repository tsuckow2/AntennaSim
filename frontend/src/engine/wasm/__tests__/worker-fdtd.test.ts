import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  SNYDER_FDTD_PRESET,
  validateFDTDRequest,
  type FDTDSimulationRequest,
  type FDTDSimulationResult,
} from "../../fdtd";
import type { FDTDExports, FDTDWorkerMessage, FDTDWorkerResponse } from "../worker-fdtd";
import { makeDescriptor, makeFakeGpu } from "./fdtd-gpu-fake";
import { detectDevice, memoryBudgets } from "../../device";

/**
 * Fake fdtd_solver.wasm exports: a bump allocator over a real
 * WebAssembly.Memory plus a session that advances in steps and returns
 * a canned JSON result — enough to exercise the worker's session
 * driving without the real artifact.
 */
interface FakeExportCalls {
  stepCalls: number;
  describeCalls: number;
  resultCalls: number;
  importCalls: Array<{ nSteps: number; stride: number; record: Float32Array }>;
  ntffImportCalls: Array<{ len: number; nSteps: number; acc: Float32Array }>;
}

function makeFakeExports(options: {
  resultJson?: string;
  createFails?: boolean;
  stallAt?: number;
  lastError?: string;
  /** JSON returned by fdtd_session_gpu_describe; absent = describe fails. */
  gpuDescriptorJson?: string;
  /** Grid size the canned result reports (CPU budget probe). */
  cells?: number;
} = {}): {
  exports: FDTDExports;
  seenRequests: FDTDSimulationRequest[];
  freedSessions: number[];
  calls: FakeExportCalls;
} {
  const memory = new WebAssembly.Memory({ initial: 8 });
  let bump = 1024;
  const alloc = (len: number): number => {
    const ptr = bump;
    bump += Math.max(len, 8);
    bump = Math.ceil(bump / 8) * 8;
    return ptr;
  };
  const seenRequests: FDTDSimulationRequest[] = [];
  const freedSessions: number[] = [];
  const calls: FakeExportCalls = {
    stepCalls: 0,
    describeCalls: 0,
    resultCalls: 0,
    importCalls: [],
    ntffImportCalls: [],
  };
  let done = 0;
  let total = 0;
  let importedProbe = false;
  let importedSteps = 0;
  const errorBytes = new TextEncoder().encode(options.lastError ?? "");

  const exports: FDTDExports = {
    memory,
    fdtd_solver_alloc: alloc,
    fdtd_solver_free: () => undefined,
    fdtd_session_create: (reqPtr, reqLen) => {
      const text = new TextDecoder().decode(new Uint8Array(memory.buffer, reqPtr, reqLen).slice());
      const request = JSON.parse(text) as FDTDSimulationRequest;
      seenRequests.push(request);
      if (options.createFails) return 0;
      total = request.steps;
      done = 0;
      return 7;
    },
    fdtd_session_step: (_handle, n) => {
      calls.stepCalls++;
      done = Math.min(total, done + n, options.stallAt ?? Number.POSITIVE_INFINITY);
      return done;
    },
    fdtd_session_total: () => total,
    fdtd_session_gpu_describe: (_handle, outPtr, outLenPtr) => {
      calls.describeCalls++;
      if (!options.gpuDescriptorJson) return 1;
      const bytes = new TextEncoder().encode(options.gpuDescriptorJson);
      const ptr = alloc(bytes.byteLength);
      new Uint8Array(memory.buffer).set(bytes, ptr);
      const view = new DataView(memory.buffer);
      view.setUint32(outPtr, ptr, true);
      view.setUint32(outLenPtr, bytes.byteLength, true);
      return 0;
    },
    fdtd_session_import_probe: (_handle, ptr, nSteps, stride) => {
      const record = new Float32Array(memory.buffer, ptr, nSteps * stride).slice();
      calls.importCalls.push({ nSteps, stride, record });
      importedProbe = true;
      importedSteps = nSteps;
      return 0;
    },
    fdtd_session_import_ntff: (_handle, ptr, len, nSteps) => {
      const acc = new Float32Array(memory.buffer, ptr, len).slice();
      calls.ntffImportCalls.push({ len, nSteps, acc });
      return 0;
    },
    fdtd_session_grid_preview: () => 0,
    fdtd_session_result: (_handle, outPtr, outLenPtr) => {
      calls.resultCalls++;
      const result: FDTDSimulationResult = {
        engine: importedProbe ? "fdtd-webgpu" : "fdtd-wasm",
        points: [{ frequency_mhz: 2437, impedance_real_ohms: 50, impedance_imag_ohms: 0, s11_db: -30 }],
        resonant_frequency_mhz: 2437,
        rin_ohms: 50,
        s11min_db: -30,
        bandwidth_mhz: 54,
        tail_ratio: 1e-6,
        cells: options.cells ?? 1000,
        // Like the Rust session: steps actually run / imported so
        // far, so mid-run snapshots report their partial count.
        steps: importedProbe ? importedSteps : done,
        dt_s: 1e-12,
      };
      const bytes = new TextEncoder().encode(options.resultJson ?? JSON.stringify(result));
      const ptr = alloc(bytes.byteLength);
      new Uint8Array(memory.buffer).set(bytes, ptr);
      const view = new DataView(memory.buffer);
      view.setUint32(outPtr, ptr, true);
      view.setUint32(outLenPtr, bytes.byteLength, true);
      return 0;
    },
    fdtd_session_free: (handle) => {
      freedSessions.push(handle);
    },
    fdtd_solver_last_error_len: () => errorBytes.byteLength,
    fdtd_solver_last_error_copy: (dst, cap) => {
      const copied = Math.min(cap, errorBytes.byteLength);
      new Uint8Array(memory.buffer).set(errorBytes.slice(0, copied), dst);
      return copied;
    },
  };
  return { exports, seenRequests, freedSessions, calls };
}

describe("worker-fdtd session driving (fake module)", () => {
  beforeEach(() => {
    vi.resetModules();
    vi.stubGlobal("self", {
      postMessage: () => undefined,
      onmessage: null,
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("steps in chunks, posts progress, and parses the JSON result", async () => {
    const { runFDTDSession } = await import("../worker-fdtd");
    const { exports, seenRequests, freedSessions } = makeFakeExports();
    const progress: Array<[number, number, string]> = [];
    const request = { ...SNYDER_FDTD_PRESET, steps: 5000 };

    const result = await runFDTDSession(exports, request, (done, total, stage) => {
      progress.push([done, total, stage]);
    }, 2000);

    // The worker fills in the device-aware cell cap (caps commit)
    // when the request does not carry one.
    expect(seenRequests).toEqual([
      { ...request, max_cells: memoryBudgets(detectDevice()).fdtdMaxCells },
    ]);
    expect(progress).toEqual([
      [0, 5000, "solving"],
      [2000, 5000, "solving"],
      [4000, 5000, "solving"],
      [5000, 5000, "solving"],
    ]);
    expect(result.engine).toBe("fdtd-wasm");
    expect(result.resonant_frequency_mhz).toBe(2437);
    expect(freedSessions).toEqual([7]);
  });

  it("attaches live snapshots to progress at chunk boundaries", async () => {
    const { runFDTDSession } = await import("../worker-fdtd");
    const { exports, calls } = makeFakeExports();
    const snapshots: Array<{ done: number; steps: number; engine: string }> = [];
    const result = await runFDTDSession(
      exports,
      { ...SNYDER_FDTD_PRESET, steps: 5000 },
      (done, _total, _stage, snapshot) => {
        if (snapshot) snapshots.push({ done, steps: snapshot.steps, engine: snapshot.engine });
      },
      2000,
      { snapshotIntervalMs: 0 },
    );
    // Snapshots at each intermediate chunk, none at completion
    // (the final result supersedes them).
    expect(snapshots).toEqual([
      { done: 2000, steps: 2000, engine: "fdtd-wasm" },
      { done: 4000, steps: 4000, engine: "fdtd-wasm" },
    ]);
    expect(result.steps).toBe(5000);
    expect(calls.resultCalls).toBe(3); // 2 snapshots + final
  });

  it("throttles snapshots by the snapshot interval", async () => {
    const { runFDTDSession } = await import("../worker-fdtd");
    const { exports, calls } = makeFakeExports();
    let clock = 0;
    const snapshotSteps: number[] = [];
    await runFDTDSession(
      exports,
      { ...SNYDER_FDTD_PRESET, steps: 5000 },
      (_done, _total, _stage, snapshot) => {
        if (snapshot) snapshotSteps.push(snapshot.steps);
        clock += 100; // 100 ms of wall time per progress post
      },
      1000,
      { snapshotIntervalMs: 250, now: () => clock },
    );
    // First chunk snapshots immediately; then at most one per
    // 250 ms of (fake) wall time.
    expect(snapshotSteps).toEqual([1000, 4000]);
    expect(calls.resultCalls).toBe(3);
  });

  it("adapts CPU chunk size toward ~500 ms when no chunk is given", async () => {
    const { runFDTDSession } = await import("../worker-fdtd");
    const { exports } = makeFakeExports();
    // Fake clock: each now() call advances 250 ms, so a chunk
    // measures 250 ms and the next chunk doubles toward the cap.
    let clock = 0;
    const progress: number[] = [];
    const result = await runFDTDSession(
      exports,
      { ...SNYDER_FDTD_PRESET, steps: 100 },
      (done) => progress.push(done),
      undefined,
      { snapshotIntervalMs: Number.POSITIVE_INFINITY, now: () => (clock += 250) },
    );
    expect(progress[0]).toBe(0);
    expect(progress[1]).toBe(4); // starts small: first snapshot comes early
    expect(progress[progress.length - 1]).toBe(100);
    expect(result.steps).toBe(100);
    // Chunk sizes grow (never shrink) under a steady fake rate.
    const chunks = progress.slice(1).map((done, i) => done - (progress[i] as number));
    for (let i = 1; i < chunks.length - 1; i++) {
      expect(chunks[i] as number).toBeGreaterThanOrEqual(chunks[i - 1] as number);
    }
  });

  it("surfaces a module {error} result as a solving error", async () => {
    const { runFDTDSession } = await import("../worker-fdtd");
    const { exports, freedSessions } = makeFakeExports({
      resultJson: JSON.stringify({ error: "grid too large" }),
    });
    await expect(
      runFDTDSession(exports, { ...SNYDER_FDTD_PRESET, steps: 10 }, () => undefined),
    ).rejects.toThrow(/FDTD solver error: grid too large/);
    expect(freedSessions).toEqual([7]);
  });

  it("reports session-create failure with the module last_error", async () => {
    const { runFDTDSession } = await import("../worker-fdtd");
    const { exports } = makeFakeExports({ createFails: true, lastError: "bad preset" });
    await expect(
      runFDTDSession(exports, SNYDER_FDTD_PRESET, () => undefined),
    ).rejects.toThrow(/failed to create a session: bad preset/);
  });

  it("fails instead of looping forever when stepping stalls", async () => {
    const { runFDTDSession } = await import("../worker-fdtd");
    const { exports, freedSessions } = makeFakeExports({ stallAt: 2000 });
    await expect(
      runFDTDSession(exports, { ...SNYDER_FDTD_PRESET, steps: 5000 }, () => undefined, 2000),
    ).rejects.toThrow(/stalled at step 2000 of 5000/);
    expect(freedSessions).toEqual([7]);
  });
});

describe("worker-fdtd progress posting throttle", () => {
  it("caps plain progress at ~4/s but always posts snapshots/stage/completion", async () => {
    const { shouldPostFdtdProgress } = await import("../worker-fdtd");
    const base = {
      lastPostedAt: 1000,
      lastStage: "solving" as const,
      stage: "solving" as const,
      stepsDone: 64,
      stepsTotal: 30000,
      hasSnapshot: false,
    };
    expect(shouldPostFdtdProgress({ ...base, now: 1100 })).toBe(false);
    expect(shouldPostFdtdProgress({ ...base, now: 1250 })).toBe(true);
    expect(shouldPostFdtdProgress({ ...base, now: 1100, hasSnapshot: true })).toBe(true);
    expect(
      shouldPostFdtdProgress({ ...base, now: 1100, lastStage: "loading-native" }),
    ).toBe(true);
    expect(shouldPostFdtdProgress({ ...base, now: 1100, stepsDone: 30000 })).toBe(true);
  });
});

describe("worker-fdtd message protocol", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  async function startWorker(fetchImpl: () => Promise<unknown>) {
    vi.resetModules();
    const posted: FDTDWorkerResponse[] = [];
    const selfStub = {
      postMessage: (response: FDTDWorkerResponse) => {
        posted.push(response);
      },
      onmessage: null as ((event: MessageEvent<FDTDWorkerMessage>) => void) | null,
    };
    vi.stubGlobal("self", selfStub);
    vi.stubGlobal("fetch", fetchImpl);
    await import("../worker-fdtd");
    expect(typeof selfStub.onmessage).toBe("function");
    const send = async (request: FDTDSimulationRequest) => {
      selfStub.onmessage?.({
        data: { type: "fdtd_simulate", id: "test-1", generation: 3, request } as FDTDWorkerMessage,
      } as MessageEvent<FDTDWorkerMessage>);
      const deadline = Date.now() + 10000;
      let terminal = posted.find((p) => p.type === "success" || p.type === "error");
      while (!terminal && Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 10));
        terminal = posted.find((p) => p.type === "success" || p.type === "error");
      }
      return terminal;
    };
    return { posted, send };
  }

  it("posts a clear loading-native error when the module is unavailable (no silent fallback)", async () => {
    const { posted, send } = await startWorker(() =>
      Promise.reject(new Error("native unavailable")),
    );
    const terminal = await send(SNYDER_FDTD_PRESET);
    expect(terminal?.type).toBe("error");
    if (terminal?.type !== "error") return;
    expect(terminal.stage).toBe("loading-native");
    expect(terminal.id).toBe("test-1");
    expect(terminal.generation).toBe(3);
    expect(terminal.message).toContain("Native FDTD solver failed to load");
    expect(terminal.message).toContain("native unavailable");
    // Progress announced validating then loading-native before failing.
    expect(posted.filter((p) => p.type === "progress").map((p) => (p.type === "progress" ? p.stage : "")))
      .toEqual(["validating", "loading-native"]);
  });

  it("rejects an invalid request at the validating stage without fetching the module", async () => {
    let fetched = false;
    const { send } = await startWorker(() => {
      fetched = true;
      return Promise.reject(new Error("should not fetch"));
    });
    const terminal = await send({ ...SNYDER_FDTD_PRESET, steps: 0 });
    expect(terminal?.type).toBe("error");
    if (terminal?.type !== "error") return;
    expect(terminal.stage).toBe("validating");
    expect(terminal.message).toContain("steps");
    expect(fetched).toBe(false);
  });
});

describe("worker-fdtd engine selection (fake module + fake GPU)", () => {
  beforeEach(() => {
    vi.resetModules();
    vi.stubGlobal("self", {
      postMessage: () => undefined,
      onmessage: null,
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  const totalSteps = 10;
  const recordData = Float32Array.from({ length: 4 * totalSteps }, (_, i) => i + 0.25);

  function gpuFakeExports() {
    const descriptor = makeDescriptor({ nx: 16, ny: 16, nz: 8, totalSteps });
    return makeFakeExports({ gpuDescriptorJson: JSON.stringify(descriptor) });
  }

  it("auto with WebGPU present steps on the GPU and imports the record", async () => {
    const { solveFDTDWithModule } = await import("../worker-fdtd");
    const { exports, seenRequests, freedSessions, calls } = gpuFakeExports();
    const { gpu, device } = makeFakeGpu({ recordData });
    const progress: Array<[number, number, string]> = [];
    const request = { ...SNYDER_FDTD_PRESET, steps: totalSteps, engine: "auto" as const };

    const result = await solveFDTDWithModule(
      exports,
      request,
      (done, total, stage) => progress.push([done, total, stage]),
      gpu,
    );

    expect(result.engine).toBe("fdtd-webgpu");
    expect(calls.describeCalls).toBe(1);
    expect(calls.stepCalls).toBe(0);
    expect(calls.importCalls).toEqual([{ nSteps: totalSteps, stride: 4, record: recordData }]);
    expect(device.dispatches).toHaveLength(totalSteps * 24);
    expect(device.destroyed).toBe(true);
    expect(progress).toEqual([[0, totalSteps, "solving"], [totalSteps, totalSteps, "solving"]]);
    // The engine choice is worker-level: Rust never sees it.
    expect(seenRequests).toHaveLength(1);
    expect(seenRequests[0]).not.toHaveProperty("engine");
    expect(freedSessions).toEqual([7]);
  });

  it("imports partial GPU records for live snapshots, then the full record", async () => {
    const { runFDTDWebGPUSession } = await import("../worker-fdtd");
    const steps = 130;
    const descriptor = makeDescriptor({ nx: 16, ny: 16, nz: 8, totalSteps: steps });
    const fullRecord = Float32Array.from({ length: 4 * steps }, (_, i) => i + 0.25);
    const { exports, calls } = makeFakeExports({
      gpuDescriptorJson: JSON.stringify(descriptor),
    });
    const { gpu } = makeFakeGpu({ recordData: fullRecord });
    const snapshots: Array<{ done: number; steps: number; engine: string }> = [];
    const progress: number[] = [];
    const result = await runFDTDWebGPUSession(
      exports,
      { ...SNYDER_FDTD_PRESET, steps, engine: "webgpu" },
      (done, _total, _stage, snapshot) => {
        progress.push(done);
        if (snapshot) snapshots.push({ done, steps: snapshot.steps, engine: snapshot.engine });
      },
      gpu,
      64,
      { snapshotIntervalMs: 0 },
    );
    // Partial imports at each intermediate chunk (record prefix),
    // then the full record for the final result.
    expect(calls.importCalls.map((c) => c.nSteps)).toEqual([64, 128, 130]);
    expect(calls.importCalls[0]?.record).toEqual(fullRecord.slice(0, 64 * 4));
    expect(calls.importCalls[1]?.record).toEqual(fullRecord.slice(0, 128 * 4));
    expect(calls.importCalls[2]?.record).toEqual(fullRecord);
    expect(snapshots).toEqual([
      { done: 64, steps: 64, engine: "fdtd-webgpu" },
      { done: 128, steps: 128, engine: "fdtd-webgpu" },
    ]);
    expect(progress).toEqual([0, 64, 128, 130]);
    expect(result.engine).toBe("fdtd-webgpu");
    expect(result.steps).toBe(130);
  });

  it("imports GPU NTFF accumulators once, after the full record", async () => {
    const { runFDTDWebGPUSession } = await import("../worker-fdtd");
    const samples = 40;
    const descriptor = makeDescriptor({
      nx: 16,
      ny: 16,
      nz: 8,
      totalSteps,
      ntffSamples: samples,
    });
    const { exports, calls } = makeFakeExports({
      gpuDescriptorJson: JSON.stringify(descriptor),
    });
    const ntffData = Float32Array.from({ length: samples * 8 }, (_, i) => i * 0.5);
    const { gpu, device } = makeFakeGpu({ recordData, ntffData });
    const result = await runFDTDWebGPUSession(
      exports,
      { ...SNYDER_FDTD_PRESET, steps: totalSteps, engine: "webgpu", far_field: {} },
      () => undefined,
      gpu,
    );
    expect(result.engine).toBe("fdtd-webgpu");
    expect(calls.importCalls).toEqual([
      { nSteps: totalSteps, stride: 4, record: recordData },
    ]);
    expect(calls.ntffImportCalls).toEqual([
      { len: samples * 8, nSteps: totalSteps, acc: ntffData },
    ]);
    expect(device.dispatches).toHaveLength(totalSteps * 25);
  });

  it("auto without WebGPU steps on the CPU, labelled fdtd-wasm", async () => {
    const { solveFDTDWithModule } = await import("../worker-fdtd");
    const { exports, calls } = gpuFakeExports();
    const result = await solveFDTDWithModule(
      exports,
      { ...SNYDER_FDTD_PRESET, steps: totalSteps },
      () => undefined,
      undefined,
    );
    expect(result.engine).toBe("fdtd-wasm");
    expect(calls.describeCalls).toBe(0);
    expect(calls.stepCalls).toBeGreaterThan(0);
  });

  it("wasm choice ignores an available GPU", async () => {
    const { solveFDTDWithModule } = await import("../worker-fdtd");
    const { exports, calls } = gpuFakeExports();
    const { gpu } = makeFakeGpu({ recordData });
    const result = await solveFDTDWithModule(
      exports,
      { ...SNYDER_FDTD_PRESET, steps: totalSteps, engine: "wasm" },
      () => undefined,
      gpu,
    );
    expect(result.engine).toBe("fdtd-wasm");
    expect(calls.describeCalls).toBe(0);
  });

  it("webgpu without navigator.gpu is a clear error, no session created", async () => {
    const { solveFDTDWithModule } = await import("../worker-fdtd");
    const { exports, seenRequests } = gpuFakeExports();
    await expect(
      solveFDTDWithModule(
        exports,
        { ...SNYDER_FDTD_PRESET, steps: totalSteps, engine: "webgpu" },
        () => undefined,
        undefined,
      ),
    ).rejects.toThrow(/"webgpu" was requested but WebGPU \(navigator\.gpu\) is not available/);
    expect(seenRequests).toEqual([]);
  });

  it("auto with no adapter falls back to CPU, labelled (slice 4)", async () => {
    const { solveFDTDWithModule } = await import("../worker-fdtd");
    const { exports, calls } = gpuFakeExports();
    const { gpu } = makeFakeGpu({ adapterNull: true });
    const notices: string[] = [];
    const result = await solveFDTDWithModule(
      exports,
      { ...SNYDER_FDTD_PRESET, steps: totalSteps, engine: "auto" },
      (_done, _total, _stage, _snapshot, notice) => {
        if (notice) notices.push(notice);
      },
      gpu,
    );
    expect(result.engine).toBe("fdtd-wasm");
    expect(result.fallback_notice).toContain("Auto fell back to CPU WASM");
    expect(result.fallback_notice).toContain("no adapter is available");
    expect(notices.length).toBeGreaterThan(0);
    expect(calls.stepCalls).toBeGreaterThan(0);
    expect(calls.importCalls).toEqual([]);
  });

  it("auto without WebGPU labels the CPU fallback on the result", async () => {
    const { solveFDTDWithModule } = await import("../worker-fdtd");
    const { exports } = gpuFakeExports();
    const result = await solveFDTDWithModule(
      exports,
      { ...SNYDER_FDTD_PRESET, steps: totalSteps, engine: "auto" },
      () => undefined,
      undefined,
    );
    expect(result.engine).toBe("fdtd-wasm");
    expect(result.fallback_notice).toContain("WebGPU is not available");
    expect(result.requested_steps).toBeUndefined();
  });

  it("explicit wasm carries no fallback notice", async () => {
    const { solveFDTDWithModule } = await import("../worker-fdtd");
    const { exports } = gpuFakeExports();
    const result = await solveFDTDWithModule(
      exports,
      { ...SNYDER_FDTD_PRESET, steps: totalSteps, engine: "wasm" },
      () => undefined,
      undefined,
    );
    expect(result.fallback_notice).toBeUndefined();
  });

  it("caps a long CPU record to the budget and labels it", async () => {
    const { solveFDTDWithModule } = await import("../worker-fdtd");
    // Snyder-sized grid: the 170k preset default caps to 5,688.
    const { exports, seenRequests } = makeFakeExports({ cells: 6_328_080 });
    const totals: number[] = [];
    const result = await solveFDTDWithModule(
      exports,
      { ...SNYDER_FDTD_PRESET, engine: "wasm" },
      (_done, total) => totals.push(total),
      undefined,
    );
    expect(result.steps).toBe(5688);
    expect(result.requested_steps).toBe(170000);
    expect(result.fallback_notice).toContain("capped the record at 5,688 of 170,000");
    expect(totals[totals.length - 1]).toBe(5688);
    // Probe session (requested steps) then the capped session;
    // worker-level fields never reach Rust.
    expect(seenRequests.map((r) => r.steps)).toEqual([170000, 5688]);
    expect(seenRequests[1]).not.toHaveProperty("engine");
    expect(seenRequests[1]).not.toHaveProperty("allow_long_cpu_run");
  });

  it("allow_long_cpu_run overrides the CPU cap", async () => {
    const { solveFDTDWithModule } = await import("../worker-fdtd");
    const { exports } = makeFakeExports({ cells: 6_328_080 });
    const result = await solveFDTDWithModule(
      exports,
      { ...SNYDER_FDTD_PRESET, steps: 6000, engine: "wasm", allow_long_cpu_run: true },
      () => undefined,
      undefined,
    );
    expect(result.steps).toBe(6000);
    expect(result.requested_steps).toBeUndefined();
    expect(result.fallback_notice).toBeUndefined();
  });

  it("webgpu with no adapter errors with a retry-on-CPU flag, no CPU substitution", async () => {
    const { solveFDTDWithModule } = await import("../worker-fdtd");
    const { exports, calls } = gpuFakeExports();
    const { gpu } = makeFakeGpu({ adapterNull: true });
    const error = await solveFDTDWithModule(
      exports,
      { ...SNYDER_FDTD_PRESET, steps: totalSteps, engine: "webgpu" },
      () => undefined,
      gpu,
    ).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toMatch(/no adapter is available/);
    expect((error as { retryOnCpu?: boolean }).retryOnCpu).toBe(true);
    expect(calls.stepCalls).toBe(0);
  });

  it("device lost mid-run fails with retry-on-CPU, even under auto", async () => {
    const { solveFDTDWithModule } = await import("../worker-fdtd");
    const { exports, calls } = gpuFakeExports();
    const { gpu } = makeFakeGpu({ recordData, deviceLost: true });
    const error = await solveFDTDWithModule(
      exports,
      { ...SNYDER_FDTD_PRESET, steps: totalSteps, engine: "auto" },
      () => undefined,
      gpu,
    ).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toMatch(/device lost/);
    expect((error as { retryOnCpu?: boolean }).retryOnCpu).toBe(true);
    expect((error as { gpuUnavailable?: boolean }).gpuUnavailable).toBe(false);
    // No silent CPU substitution after the GPU started.
    expect(calls.stepCalls).toBe(0);
  });

  it("validateFDTDRequest rejects an unknown engine", () => {
    expect(() =>
      validateFDTDRequest({
        ...SNYDER_FDTD_PRESET,
        engine: "cuda" as never,
      }),
    ).toThrow(/engine must be "auto", "webgpu" or "wasm"/);
    expect(() =>
      validateFDTDRequest({ ...SNYDER_FDTD_PRESET, engine: "webgpu" }),
    ).not.toThrow();
  });
});
