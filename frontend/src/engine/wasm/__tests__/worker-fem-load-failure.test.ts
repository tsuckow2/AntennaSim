import { describe, expect, it, vi } from "vitest";
import type { FEMSimulationRequest } from "../../fem";
import type { FEMWorkerMessage, FEMWorkerResponse } from "../worker-fem";

// The TypeScript FEM solver was retired 2026-12-16: when neither native
// WASM module loads, worker-fem must fail with a clear error instead of
// silently solving with a divergent second implementation.
describe("worker-fem native load failure", () => {
  it("posts a clear loading-native error when the native module is unavailable", async () => {
    const posted: FEMWorkerResponse[] = [];
    const selfStub = {
      postMessage: (response: FEMWorkerResponse) => {
        posted.push(response);
      },
      onmessage: null as ((event: MessageEvent<FEMWorkerMessage>) => void) | null,
    };
    vi.stubGlobal("self", selfStub);
    // Force native load failure.
    vi.stubGlobal("fetch", () => Promise.reject(new Error("native unavailable")));

    await import("../worker-fem");
    expect(typeof selfStub.onmessage).toBe("function");

    const request: FEMSimulationRequest = {
      model_ir: {
        version: 1,
        paramSchemaVersion: 1,
        materials: [{ name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 }],
        entities: [
          { id: "arm1", kind: "box", center: [-0.011, 0, 0], size: [0.02, 0.002, 0.002], material: "copper" },
          { id: "arm2", kind: "box", center: [0.011, 0, 0], size: [0.02, 0.002, 0.002], material: "copper" },
        ],
        ports: [
          { id: "feed", kind: "lumpedPort", positive: [-0.001, 0, 0], negative: [0.001, 0, 0], impedance_ohms: 50 },
        ],
        boundaries: [{ kind: "radiation", padding_m: 0.02 }],
        meshHints: [],
      },
      start_mhz: 3000,
      stop_mhz: 3000,
      steps: 1,
      mesh_size_m: 0.006,
      reference_impedance_ohms: 50,
    };

    selfStub.onmessage?.({
      data: { type: "fem_simulate", id: "test-1", generation: 1, request } as FEMWorkerMessage,
    } as MessageEvent<FEMWorkerMessage>);

    const deadline = Date.now() + 60000;
    let terminal = posted.find((p) => p.type === "success" || p.type === "error");
    while (!terminal && Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 100));
      terminal = posted.find((p) => p.type === "success" || p.type === "error");
    }
    expect(terminal?.type).toBe("error");
    if (terminal?.type !== "error") return;
    expect(terminal.stage).toBe("loading-native");
    expect(terminal.message).toContain("Native H(curl) solver failed to load");
    expect(terminal.message).toContain("native unavailable");

    vi.unstubAllGlobals();
  }, 90000);
});
