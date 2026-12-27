/**
 * Joint Rust/TS contract test for slice 3: instantiate the checked-in
 * fdtd_solver.wasm artifact, take its real GPU descriptor for the
 * Snyder preset, drive it through the TS WebGPU driver against the
 * recording fake device, import the (synthetic) record back into
 * Rust, and check the result is labelled fdtd-webgpu. This pins the
 * descriptor shape the two sides agreed on; actual WGSL execution
 * still needs a real GPU/browser.
 */

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import {
  parseFdtdGpuDescriptor,
  planFdtdGpuBuffers,
  planFdtdGpuDispatch,
  runFdtdWebGPU,
} from "../fdtd-gpu";
import type { FDTDExports } from "../worker-fdtd";
import { makeFakeGpu } from "./fdtd-gpu-fake";

const STEPS = 128;

async function loadArtifact(): Promise<FDTDExports> {
  const here = dirname(fileURLToPath(import.meta.url));
  const bytes = readFileSync(join(here, "../../../../public/wasm/fdtd_solver.wasm"));
  const { instance } = await WebAssembly.instantiate(bytes, {});
  return instance.exports as unknown as FDTDExports;
}

describe("fdtd gpu wasm contract (real artifact, fake device)", () => {
  it("descriptor -> driver -> import_probe -> fdtd-webgpu result", async () => {
    const exports = await loadArtifact();
    expect(typeof exports.fdtd_session_gpu_describe).toBe("function");
    expect(typeof exports.fdtd_session_import_probe).toBe("function");

    const request = new TextEncoder().encode(
      JSON.stringify({
        preset: "snyder",
        f_start_mhz: 2250,
        f_stop_mhz: 2550,
        n_freq: 61,
        steps: STEPS,
      }),
    );
    const reqPtr = exports.fdtd_solver_alloc(request.byteLength);
    new Uint8Array(exports.memory.buffer).set(request, reqPtr);
    const handle = exports.fdtd_session_create(reqPtr, request.byteLength);
    exports.fdtd_solver_free(reqPtr);
    expect(handle).not.toBe(0);

    const readOut = (fn: (outPtr: number, outLenPtr: number) => number) => {
      const slots = exports.fdtd_solver_alloc(8);
      const code = fn(slots, slots + 4);
      const view = new DataView(exports.memory.buffer);
      const ptr = view.getUint32(slots, true);
      const len = view.getUint32(slots + 4, true);
      exports.fdtd_solver_free(slots);
      const text = new TextDecoder().decode(
        new Uint8Array(exports.memory.buffer, ptr, len).slice(),
      );
      exports.fdtd_solver_free(ptr);
      return { code, text };
    };

    try {
      const described = readOut((a, b) => exports.fdtd_session_gpu_describe(handle, a, b));
      expect(described.code).toBe(0);
      const descriptor = parseFdtdGpuDescriptor(JSON.parse(described.text));
      expect([descriptor.nx, descriptor.ny, descriptor.nz]).toEqual([255, 282, 88]);
      expect(descriptor.faces).toHaveLength(6);
      expect(descriptor.params_words).toHaveLength(32);
      expect(descriptor.total_steps).toBe(STEPS);

      const plan = planFdtdGpuBuffers(descriptor);
      // ca_x is E-shaped; record is stride 4.
      expect(plan.get("ca_x")?.elementCount).toBe(256 * 282 * 88);
      expect(plan.get("record")?.elementCount).toBe(4 * STEPS);
      expect(planFdtdGpuDispatch(descriptor)).toHaveLength(24);

      // Synthetic ringdown the fake device "records".
      const recordData = new Float32Array(4 * STEPS);
      for (let s = 0; s < STEPS; s++) {
        const v = Math.exp(-s / 40) * Math.sin(s / 3);
        recordData[4 * s] = v;
        recordData[4 * s + 1] = v / 50;
        recordData[4 * s + 3] = v;
      }
      const { device } = makeFakeGpu({ recordData });
      const progress: Array<[number, number]> = [];
      const { record } = await runFdtdWebGPU(
        device,
        descriptor,
        (entry) =>
          entry.elem === "u8"
            ? new Uint8Array(exports.memory.buffer, entry.ptr, entry.len)
            : entry.elem === "u32"
              ? new Uint32Array(exports.memory.buffer, entry.ptr, entry.len)
              : new Float32Array(exports.memory.buffer, entry.ptr, entry.len),
        { chunkSteps: 64, onProgress: (done, total) => progress.push([done, total]) },
      );
      expect(record).toHaveLength(4 * STEPS);
      expect(progress[progress.length - 1]).toEqual([STEPS, STEPS]);
      expect(progress).toContainEqual([64, STEPS]);
      // 24 dispatches/step, PEC capped, face offsets cycle per face.
      expect(device.dispatches).toHaveLength(24 * STEPS);

      const recordBytes = new Uint8Array(record.buffer, record.byteOffset, record.byteLength);
      const recPtr = exports.fdtd_solver_alloc(recordBytes.byteLength);
      new Uint8Array(exports.memory.buffer).set(recordBytes, recPtr);
      const importCode = exports.fdtd_session_import_probe(handle, recPtr, STEPS, 4);
      exports.fdtd_solver_free(recPtr);
      expect(importCode).toBe(0);

      const result = JSON.parse(
        readOut((a, b) => exports.fdtd_session_result(handle, a, b)).text,
      ) as { engine: string; steps: number; points: unknown[]; cells: number };
      expect(result.engine).toBe("fdtd-webgpu");
      expect(result.steps).toBe(STEPS);
      expect(result.points).toHaveLength(61);
      expect(result.cells).toBe(255 * 282 * 88);
    } finally {
      exports.fdtd_session_free(handle);
    }
  });
});
