import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SNYDER_FDTD_PRESET, type FDTDSimulationRequest, type FDTDSimulationResult } from "../../fdtd";
import type { FDTDExports, FDTDWorkerMessage, FDTDWorkerResponse } from "../worker-fdtd";

/**
 * Fake fdtd_solver.wasm exports: a bump allocator over a real
 * WebAssembly.Memory plus a session that advances in steps and returns
 * a canned JSON result — enough to exercise the worker's session
 * driving without the real artifact.
 */
function makeFakeExports(options: {
  resultJson?: string;
  createFails?: boolean;
  stallAt?: number;
  lastError?: string;
} = {}): { exports: FDTDExports; seenRequests: FDTDSimulationRequest[]; freedSessions: number[] } {
  const memory = new WebAssembly.Memory({ initial: 1 });
  let bump = 1024;
  const alloc = (len: number): number => {
    const ptr = bump;
    bump += Math.max(len, 8);
    bump = Math.ceil(bump / 8) * 8;
    return ptr;
  };
  const seenRequests: FDTDSimulationRequest[] = [];
  const freedSessions: number[] = [];
  let done = 0;
  let total = 0;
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
      done = Math.min(total, done + n, options.stallAt ?? Number.POSITIVE_INFINITY);
      return done;
    },
    fdtd_session_total: () => total,
    fdtd_session_result: (_handle, outPtr, outLenPtr) => {
      const result: FDTDSimulationResult = {
        engine: "fdtd-wasm",
        points: [{ frequency_mhz: 2437, impedance_real_ohms: 50, impedance_imag_ohms: 0, s11_db: -30 }],
        resonant_frequency_mhz: 2437,
        rin_ohms: 50,
        s11min_db: -30,
        bandwidth_mhz: 54,
        tail_ratio: 1e-6,
        cells: 1000,
        steps: total,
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
  return { exports, seenRequests, freedSessions };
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

    expect(seenRequests).toEqual([request]);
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
