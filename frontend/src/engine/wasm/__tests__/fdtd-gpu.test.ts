import { describe, expect, it } from "vitest";

import {
  acquireFdtdGpuDevice,
  computeFdtdGpuRequiredLimits,
  FDTD_GPU_BUFFER_USAGE,
  FDTDGpuCancelledError,
  parseFdtdGpuDescriptor,
  planFdtdGpuBuffers,
  planFdtdGpuDispatch,
  planFdtdGpuEntries,
  runFdtdWebGPU,
} from "../fdtd-gpu";
import { FDTD_SHADER_DECL } from "../fdtd-shaders.generated";
import { makeDescriptor, makeFakeGpu, makeUploadSource } from "./fdtd-gpu-fake";

describe("fdtd-gpu descriptor parsing", () => {
  it("round-trips a Rust-shaped descriptor", () => {
    const descriptor = makeDescriptor();
    expect(parseFdtdGpuDescriptor(JSON.parse(JSON.stringify(descriptor)))).toEqual(descriptor);
  });

  it("rejects wrong version, bad params, unknown buffers, wrong face count", () => {
    const descriptor = makeDescriptor();
    expect(() => parseFdtdGpuDescriptor({ ...descriptor, version: 2 })).toThrow(/version 2/);
    expect(() =>
      parseFdtdGpuDescriptor({ ...descriptor, params_words: [1, 2, 3] }),
    ).toThrow(/params_words must be 32/);
    expect(() =>
      parseFdtdGpuDescriptor({
        ...descriptor,
        buffers: [{ name: "nope", ptr: 0, len: 1, elem: "f32", offset_words: 0, zero_initial: false }],
      }),
    ).toThrow(/unknown buffer "nope"/);
    expect(() =>
      parseFdtdGpuDescriptor({ ...descriptor, faces: descriptor.faces.slice(0, 5) }),
    ).toThrow(/6 CPML faces/);
    expect(() => parseFdtdGpuDescriptor(null)).toThrow(/not a JSON object/);
  });
});

describe("fdtd-gpu buffer planning", () => {
  it("sizes every declared buffer and assigns usage by access", () => {
    const descriptor = makeDescriptor({ nx: 32, ny: 24, nz: 16, totalSteps: 130 });
    const plan = planFdtdGpuBuffers(descriptor);
    expect(plan.size).toBe(Object.keys(FDTD_SHADER_DECL).length);
    // Fields from descriptor/dims.
    expect(plan.get("ex")?.elementCount).toBe(33 * 24 * 16);
    expect(plan.get("hz")?.elementCount).toBe(33 * 25 * 16);
    // Per-face entries accumulate: coeff 6x100, psi 6x200.
    expect(plan.get("coeff")?.elementCount).toBe(600);
    expect(plan.get("psi")?.elementCount).toBe(1200);
    // PEC masks are u8 in Rust, u32 on the GPU.
    expect(plan.get("pec_x")?.byteSize).toBe(33 * 24 * 16 * 4);
    // Synthesized zeroed buffers the descriptor omits.
    expect(plan.get("record")?.elementCount).toBe(4 * 130);
    expect(plan.get("state")?.elementCount).toBe(4);
    expect(plan.get("wire")?.elementCount).toBe(4);
    expect(plan.get("probe_idx")?.elementCount).toBe(12);
    expect(plan.get("fmap_ez")?.elementCount).toBe(90);
    expect(plan.get("fmap_hy")?.elementCount).toBe(108);
    expect(plan.get("fmap_hx")?.elementCount).toBe(18);
    expect(plan.get("damp_fac")?.elementCount).toBe(1);
    // Uniforms.
    expect(plan.get("p")?.byteSize).toBe(128);
    expect(plan.get("face")?.byteSize).toBe(6 * 256);
    // Usage: rw storage gets COPY_SRC, ro does not, uniforms UNIFORM.
    const { STORAGE, COPY_DST, COPY_SRC, UNIFORM } = FDTD_GPU_BUFFER_USAGE;
    expect(plan.get("ex")?.usage).toBe(STORAGE | COPY_DST | COPY_SRC);
    expect(plan.get("psi")?.usage).toBe(STORAGE | COPY_DST | COPY_SRC);
    expect(plan.get("record")?.usage).toBe(STORAGE | COPY_DST | COPY_SRC);
    expect(plan.get("ca_x")?.usage).toBe(STORAGE | COPY_DST);
    expect(plan.get("pec_x")?.usage).toBe(STORAGE | COPY_DST);
    expect(plan.get("p")?.usage).toBe(UNIFORM | COPY_DST);
    expect(plan.get("face")?.usage).toBe(UNIFORM | COPY_DST);
  });

  it("fails clearly when Rust-only buffers are missing", () => {
    const descriptor = makeDescriptor();
    descriptor.buffers = descriptor.buffers.filter((b) => b.name !== "coeff");
    expect(() => planFdtdGpuBuffers(descriptor)).toThrow(/missing required buffers: coeff/);
  });
});

describe("fdtd-gpu entry/layout planning", () => {
  it("source_step binds 14 storage buffers across groups 0/1/3", () => {
    const entries = planFdtdGpuEntries();
    expect(entries).toHaveLength(19);
    expect(entries.map((e) => e.entry)).not.toContain("damp_ex");
    const source = entries.find((e) => e.entry === "source_step");
    expect(source?.storageBufferCount).toBe(14);
    expect(source?.groups.map((g) => g.group)).toEqual([0, 1, 3]);
    const group3 = source?.groups.find((g) => g.group === 3);
    expect(group3?.names).toEqual([
      "wire", "state", "record", "dzc", "dxc", "dyc", "probe_idx",
      "fmap_ez", "fmap_hy", "fmap_hx",
    ]);
    // Layout entry types follow decl kind/access.
    const group0 = source?.groups.find((g) => g.group === 0);
    expect(group0?.entries).toEqual([
      { binding: 0, visibility: 4, buffer: { type: "uniform" } },
      { binding: 4, visibility: 4, buffer: { type: "storage" } },
      { binding: 5, visibility: 4, buffer: { type: "storage" } },
      { binding: 6, visibility: 4, buffer: { type: "storage" } },
    ]);
  });

  it("only the face uniform gets a dynamic offset, in group 2", () => {
    for (const entry of planFdtdGpuEntries()) {
      for (const group of entry.groups) {
        for (const layoutEntry of group.entries) {
          const isFace = layoutEntry.binding === 1;
          expect(layoutEntry.buffer.hasDynamicOffset ?? false).toBe(isFace);
          if (isFace) expect(group.group).toBe(2);
        }
      }
    }
    const cpml = planFdtdGpuEntries().find((e) => e.entry === "cpml_h_x");
    expect(cpml?.groups.map((g) => g.group)).toEqual([0, 2, 3]);
    expect(cpml?.groups.find((g) => g.group === 2)?.names).toEqual(["face", "coeff", "psi"]);
  });

  it("ntff_accumulate binds fields/state read-only, accumulator read-write", () => {
    // Per-module access: the NTFF kernel only reads the fields, so
    // its layout must say read-only-storage or Dawn barriers every
    // field buffer around the dispatch each step (~9x slower/step
    // measured 2026-12-27). The update modules still bind storage.
    const entries = planFdtdGpuEntries();
    const ntff = entries.find((e) => e.entry === "ntff_accumulate");
    const types = new Map<string, string>();
    for (const group of ntff?.groups ?? []) {
      group.names.forEach((name, i) => {
        types.set(name, group.entries[i]?.buffer.type as string);
      });
    }
    for (const name of ["ex", "ey", "ez", "hx", "hy", "hz", "state", "ntff_table"]) {
      expect(types.get(name), name).toBe("read-only-storage");
    }
    expect(types.get("ntff_acc")).toBe("storage");
    expect(types.get("ntff_p")).toBe("uniform");
    const updateHx = entries.find((e) => e.entry === "update_hx");
    const hxTypes = new Map<string, string>();
    for (const group of updateHx?.groups ?? []) {
      group.names.forEach((name, i) => {
        hxTypes.set(name, group.entries[i]?.buffer.type as string);
      });
    }
    expect(hxTypes.get("hx")).toBe("storage");
    expect(hxTypes.get("ey")).toBe("storage");
  });

  it("decl groups match the binding classes", () => {
    expect(FDTD_SHADER_DECL.p?.group).toBe(0);
    expect(FDTD_SHADER_DECL.ex?.group).toBe(0);
    expect(FDTD_SHADER_DECL.ca_x?.group).toBe(1);
    expect(FDTD_SHADER_DECL.pec_z?.group).toBe(1);
    expect(FDTD_SHADER_DECL.face?.group).toBe(2);
    expect(FDTD_SHADER_DECL.coeff?.group).toBe(2);
    expect(FDTD_SHADER_DECL.psi?.group).toBe(2);
    expect(FDTD_SHADER_DECL.record?.group).toBe(3);
    expect(FDTD_SHADER_DECL.damp_fac?.group).toBe(3);
    expect(FDTD_SHADER_DECL.fmap_hx?.group).toBe(3);
  });
});

describe("fdtd-gpu dispatch planning", () => {
  it("plans the 24 dispatches of a step in order with kernel dims", () => {
    const descriptor = makeDescriptor({ nx: 32, ny: 24, nz: 16 });
    const plan = planFdtdGpuDispatch(descriptor);
    expect(plan.map((d) => d.entry)).toEqual([
      "update_hx", "update_hy", "update_hz",
      "cpml_h_x", "cpml_h_x", "cpml_h_y", "cpml_h_y", "cpml_h_z", "cpml_h_z",
      "wire_update",
      "update_ex", "update_ey", "update_ez",
      "cpml_e_x", "cpml_e_x", "cpml_e_y", "cpml_e_y", "cpml_e_z", "cpml_e_z",
      "wire_deposit",
      "pec_ex", "pec_ey", "pec_ez",
      "source_step",
    ]);
    const byEntry = (entry: string) => plan.filter((d) => d.entry === entry);
    // wg3(x,y,z) = (ceil(x/8), ceil(y/8), ceil(z/4)).
    expect(byEntry("update_hx")[0]?.workgroups).toEqual([4, 4, 5]); // (32, 25, 17)
    expect(byEntry("update_hy")[0]?.workgroups).toEqual([5, 3, 5]); // (33, 24, 17)
    expect(byEntry("update_hz")[0]?.workgroups).toEqual([5, 4, 4]); // (33, 25, 16)
    expect(byEntry("update_ex")[0]?.workgroups).toEqual([5, 3, 4]); // (33, 24, 16)
    expect(byEntry("update_ey")[0]?.workgroups).toEqual([4, 4, 4]); // (32, 25, 16)
    expect(byEntry("update_ez")[0]?.workgroups).toEqual([4, 3, 5]); // (32, 24, 17)
    // CPML faces in face order with wg3(n2, n1, npml).
    const cpmlH = plan.slice(3, 9);
    expect(cpmlH.map((d) => d.faceIndex)).toEqual([0, 1, 2, 3, 4, 5]);
    expect(cpmlH[0]?.workgroups).toEqual([2, 3, 2]); // x face: (nz, ny, 8)
    expect(cpmlH[2]?.workgroups).toEqual([2, 4, 2]); // y face: (nz, nx, 8)
    expect(cpmlH[4]?.workgroups).toEqual([3, 4, 2]); // z face: (ny, nx, 8)
    expect(plan.slice(13, 19).map((d) => d.faceIndex)).toEqual([0, 1, 2, 3, 4, 5]);
    // Single-workgroup kernels.
    expect(byEntry("wire_update")[0]?.workgroups).toEqual([1, 1, 1]);
    expect(byEntry("wire_deposit")[0]?.workgroups).toEqual([1, 1, 1]);
    expect(byEntry("source_step")[0]?.workgroups).toEqual([1, 1, 1]);
    // PEC: ceil(n/256) over the field arrays.
    expect(byEntry("pec_ex")[0]?.workgroups).toEqual([Math.ceil((33 * 24 * 16) / 256), 1, 1]);
  });

  it("caps PEC dispatches at 65535 workgroups", () => {
    const descriptor = makeDescriptor({ nx: 2000, ny: 2000, nz: 2000 });
    const plan = planFdtdGpuDispatch(descriptor);
    for (const entry of ["pec_ex", "pec_ey", "pec_ez"]) {
      expect(plan.find((d) => d.entry === entry)?.workgroups).toEqual([65535, 1, 1]);
    }
  });
});

describe("fdtd-gpu required limits + device acquisition", () => {
  it("computes limits from usage, buffers and dispatches", () => {
    const descriptor = makeDescriptor({ totalSteps: 30000 });
    const required = computeFdtdGpuRequiredLimits(descriptor);
    expect(required.maxStorageBuffersPerShaderStage).toBe(14);
    expect(required.maxBindGroups).toBe(4);
    expect(required.maxBufferSize).toBe(4 * 30000 * 4); // record
    expect(required.maxStorageBufferBindingSize).toBe(4 * 30000 * 4);
    expect(required.maxUniformBufferBindingSize).toBe(128);
    expect(required.maxDynamicUniformBuffersPerPipelineLayout).toBe(1);
    expect(required.maxComputeInvocationsPerWorkgroup).toBe(256);
  });

  it("requests a high-performance adapter and the required limits", async () => {
    const descriptor = makeDescriptor();
    const { gpu, adapterRequests, deviceRequests } = makeFakeGpu();
    await acquireFdtdGpuDevice(gpu, descriptor);
    expect(adapterRequests).toEqual([{ powerPreference: "high-performance" }]);
    expect(deviceRequests[0]?.requiredLimits).toEqual(
      computeFdtdGpuRequiredLimits(descriptor),
    );
  });

  it("errors clearly when no adapter is available", async () => {
    const { gpu } = makeFakeGpu({ adapterNull: true });
    await expect(acquireFdtdGpuDevice(gpu, makeDescriptor())).rejects.toThrow(
      /no adapter is available/,
    );
  });

  it("names the insufficient limit (14 storage buffers vs the guaranteed 8)", async () => {
    const { gpu } = makeFakeGpu({ limits: { maxStorageBuffersPerShaderStage: 8 } });
    await expect(acquireFdtdGpuDevice(gpu, makeDescriptor())).rejects.toThrow(
      /maxStorageBuffersPerShaderStage is 8, but the FDTD solver needs 14/,
    );
  });

  it("rejects a uniform offset alignment coarser than the face slots", async () => {
    const { gpu } = makeFakeGpu({ limits: { minUniformBufferOffsetAlignment: 512 } });
    await expect(acquireFdtdGpuDevice(gpu, makeDescriptor())).rejects.toThrow(
      /minUniformBufferOffsetAlignment is 512/,
    );
  });
});

describe("fdtd-gpu run (mock device)", () => {
  it("uploads, dispatches in chunks with progress, reads back the record", async () => {
    const totalSteps = 130;
    const descriptor = makeDescriptor({ totalSteps });
    const recordData = Float32Array.from({ length: 4 * totalSteps }, (_, i) => i * 0.5);
    const { gpu, device } = makeFakeGpu({ recordData });
    const gpuDevice = await acquireFdtdGpuDevice(gpu, descriptor);
    const uploaded: Array<{ name: string }> = [];
    const progress: Array<[number, number]> = [];
    const { record } = await runFdtdWebGPU(
      gpuDevice,
      descriptor,
      makeUploadSource(uploaded as never[]),
      { chunkSteps: 64, onProgress: (done, total) => progress.push([done, total]) },
    );

    expect(record).toEqual(recordData);
    expect(progress).toEqual([[0, 130], [64, 130], [128, 130], [130, 130]]);
    // 3 chunk submits + 1 readback copy submit.
    expect(device.submits).toBe(4);
    expect(device.dispatches).toHaveLength(130 * 24);
    expect(device.dispatches.slice(0, 24).map((d) => d.entryPoint)).toEqual(
      planFdtdGpuDispatch(descriptor).map((d) => d.entry),
    );
    // CPML dispatches carry the face dynamic offset.
    const cpml = device.dispatches.slice(3, 9);
    expect(cpml.map((d) => d.bindGroups.find((b) => b.group === 2)?.dynamicOffsets)).toEqual(
      [[0], [256], [512], [768], [1024], [1280]],
    );
    // Non-CPML dispatches set no dynamic offsets.
    expect(
      device.dispatches[0]?.bindGroups.every((b) => b.dynamicOffsets === undefined),
    ).toBe(true);

    // Shader modules: h/e/cpml/misc/ntff compiled, damp never touched.
    expect(device.shaderModules.map((m) => m.label).sort()).toEqual([
      "fdtd-cpml", "fdtd-e", "fdtd-h", "fdtd-misc", "fdtd-ntff",
    ]);
    expect(device.pipelines).toHaveLength(19);

    // Uniform uploads.
    const paramsWrite = device.writes.find((w) => w.bufferLabel === "fdtd-p");
    expect(paramsWrite?.offset).toBe(0);
    expect(paramsWrite?.data).toEqual(Uint32Array.from({ length: 32 }, (_, i) => i));
    const faceWrites = device.writes.filter((w) => w.bufferLabel === "fdtd-face");
    expect(faceWrites.map((w) => w.offset)).toEqual([0, 256, 512, 768, 1024, 1280]);
    expect(faceWrites[0]?.data).toEqual(new Uint32Array([0, 1, 8, 24, 16, 0, 0, 0]));
    expect(faceWrites[5]?.data).toEqual(new Uint32Array([2, 0, 8, 32, 24, 1000, 500, 0]));

    // Descriptor uploads: zero_initial entries (fields, psi) skipped,
    // per-face coeff entries land at their word offsets, PEC u8
    // expanded to u32.
    const uploadedNames = uploaded.map((e) => e.name);
    expect(uploadedNames).not.toContain("ex");
    expect(uploadedNames).not.toContain("psi");
    expect(uploadedNames.filter((n) => n === "coeff")).toHaveLength(6);
    const coeffWrites = device.writes.filter((w) => w.bufferLabel === "fdtd-coeff");
    expect(coeffWrites.map((w) => w.offset)).toEqual([0, 400, 800, 1200, 1600, 2000]);
    const pecWrite = device.writes.find((w) => w.bufferLabel === "fdtd-pec_x");
    expect(pecWrite?.data).toBeInstanceOf(Uint32Array);
    expect([...(pecWrite?.data as Uint32Array).slice(0, 6)]).toEqual([0, 1, 2, 0, 1, 2]);

    // Readback copy + every buffer destroyed.
    expect(device.copies).toEqual([
      { sourceLabel: "fdtd-record", destLabel: "fdtd-record-staging", size: 4 * 130 * 4 },
    ]);
    expect(device.buffers.every((b) => b.destroyed)).toBe(true);
    const staging = device.buffers.find((b) => b.label === "fdtd-record-staging");
    expect(staging?.usage).toBe(
      FDTD_GPU_BUFFER_USAGE.MAP_READ | FDTD_GPU_BUFFER_USAGE.COPY_DST,
    );
    expect(staging?.mapped).toBe(false);
  });

  it("reads back partial records for live snapshots, throttled", async () => {
    const totalSteps = 130;
    const descriptor = makeDescriptor({ totalSteps });
    const recordData = Float32Array.from({ length: 4 * totalSteps }, (_, i) => i * 0.5);
    const { gpu, device } = makeFakeGpu({ recordData });
    const gpuDevice = await acquireFdtdGpuDevice(gpu, descriptor);
    const progress: Array<[number, number]> = [];
    const snapshots: Array<{ done: number; record: Float32Array }> = [];
    let clock = 0;
    const { record } = await runFdtdWebGPU(gpuDevice, descriptor, makeUploadSource(), {
      chunkSteps: 32,
      snapshotIntervalMs: 250,
      // Each now() call advances 100 ms: snapshots at the first
      // chunk, then only once 250 ms have passed.
      now: () => (clock += 100),
      onProgress: (done, total) => progress.push([done, total]),
      onSnapshot: (prefix, done) => {
        snapshots.push({ done, record: prefix });
      },
    });
    expect(record).toEqual(recordData);
    // Chunks at 32/64/96/128/130: snapshot at 32 (first chunk),
    // throttled at 64/96, snapshot again at 128; the final chunk
    // reports progress, not a snapshot.
    expect(snapshots.map((s) => s.done)).toEqual([32, 128]);
    expect(snapshots[0]?.record).toEqual(recordData.slice(0, 32 * 4));
    expect(snapshots[1]?.record).toEqual(recordData.slice(0, 128 * 4));
    // Snapshot chunks replace onProgress; other chunks report it.
    expect(progress).toEqual([[0, 130], [64, 130], [96, 130], [130, 130]]);
    // Partial copies sized to the prefix, then the full record,
    // all through the one staging buffer.
    expect(device.copies.map((c) => c.size)).toEqual([32 * 16, 128 * 16, 130 * 16]);
    expect(device.copies.every((c) => c.destLabel === "fdtd-record-staging")).toBe(true);
    expect(device.buffers.filter((b) => b.label === "fdtd-record-staging")).toHaveLength(1);
    expect(device.buffers.every((b) => b.destroyed)).toBe(true);
    const staging = device.buffers.find((b) => b.label === "fdtd-record-staging");
    expect(staging?.mapped).toBe(false);
  });

  it("binds the face window (offset 0, size 32) in CPML bind groups", async () => {
    const descriptor = makeDescriptor({ totalSteps: 1 });
    const { gpu, device } = makeFakeGpu({ recordData: new Float32Array(4) });
    const gpuDevice = await acquireFdtdGpuDevice(gpu, descriptor);
    await runFdtdWebGPU(gpuDevice, descriptor, makeUploadSource());
    const cpmlGroup = device.bindGroups.find((b) => b.label === "fdtd-cpml_h_x-g2");
    expect(cpmlGroup?.entries).toEqual([
      { binding: 1, bufferLabel: "fdtd-face", offset: 0, size: 32 },
      { binding: 17, bufferLabel: "fdtd-coeff" },
      { binding: 18, bufferLabel: "fdtd-psi" },
    ]);
    // source_step pipeline layout spans groups 0..3 (empty group 2
    // placeholder is exercised implicitly by bind groups 0/1/3).
    const sourceGroups = device.bindGroups
      .filter((b) => b.label.startsWith("fdtd-source_step-"))
      .map((b) => b.label);
    expect(sourceGroups).toEqual([
      "fdtd-source_step-g0", "fdtd-source_step-g1", "fdtd-source_step-g3",
    ]);
  });

  it("stops between chunks when cancelled", async () => {
    const descriptor = makeDescriptor({ totalSteps: 500 });
    const { gpu, device } = makeFakeGpu({ recordData: new Float32Array(4 * 500) });
    const gpuDevice = await acquireFdtdGpuDevice(gpu, descriptor);
    let cancelled = false;
    await expect(
      runFdtdWebGPU(gpuDevice, descriptor, makeUploadSource(), {
        chunkSteps: 64,
        onProgress: (done) => {
          if (done >= 64) cancelled = true;
        },
        isCancelled: () => cancelled,
      }),
    ).rejects.toBeInstanceOf(FDTDGpuCancelledError);
    expect(device.dispatches).toHaveLength(64 * 24);
    expect(device.buffers.every((b) => b.destroyed)).toBe(true);
  });

  it("fails with a clear error when the device is lost mid-run", async () => {
    const descriptor = makeDescriptor({ totalSteps: 10 });
    const { gpu, device } = makeFakeGpu({ deviceLost: true });
    const gpuDevice = await acquireFdtdGpuDevice(gpu, descriptor);
    await expect(
      runFdtdWebGPU(gpuDevice, descriptor, makeUploadSource()),
    ).rejects.toThrow(/device lost during the FDTD run: fake device lost/);
    expect(device.buffers.every((b) => b.destroyed)).toBe(true);
  });

  it("surfaces WGSL compilation errors", async () => {
    const descriptor = makeDescriptor({ totalSteps: 10 });
    const { gpu } = makeFakeGpu({ compilationErrors: { cpml: "unknown identifier" } });
    const gpuDevice = await acquireFdtdGpuDevice(gpu, descriptor);
    await expect(
      runFdtdWebGPU(gpuDevice, descriptor, makeUploadSource()),
    ).rejects.toThrow(/module cpml failed to compile: line 3: unknown identifier/);
  });

  it("surfaces validation errors from the error scope", async () => {
    const descriptor = makeDescriptor({ totalSteps: 10 });
    const { gpu } = makeFakeGpu({ validationError: "bind group layout mismatch" });
    const gpuDevice = await acquireFdtdGpuDevice(gpu, descriptor);
    await expect(
      runFdtdWebGPU(gpuDevice, descriptor, makeUploadSource()),
    ).rejects.toThrow(/validation error during FDTD setup: bind group layout mismatch/);
  });

  it("rejects upload views of the wrong shape", async () => {
    const descriptor = makeDescriptor({ totalSteps: 10 });
    const { gpu } = makeFakeGpu();
    const gpuDevice = await acquireFdtdGpuDevice(gpu, descriptor);
    await expect(
      runFdtdWebGPU(gpuDevice, descriptor, () => new Float32Array(1)),
    ).rejects.toThrow(/upload for ca_x must be a Float32Array of/);
  });
});

describe("fdtd-gpu NTFF (slice 6)", () => {
  it("parses an NTFF descriptor and rejects inconsistent buffers", () => {
    const descriptor = makeDescriptor({ ntffSamples: 40 });
    const parsed = parseFdtdGpuDescriptor(JSON.parse(JSON.stringify(descriptor)));
    expect(parsed.ntff).toEqual({
      samples: 40,
      frequency_hz: 2.4e9,
      omega_dt: 0.015,
    });
    const bad = makeDescriptor({ ntffSamples: 40 });
    bad.buffers = bad.buffers.filter((b) => b.name !== "ntff_acc");
    expect(() => parseFdtdGpuDescriptor(JSON.parse(JSON.stringify(bad)))).toThrow(
      /ntff_acc/,
    );
  });

  it("dispatch plan appends ntff_accumulate only when requested", () => {
    const plain = planFdtdGpuDispatch(makeDescriptor());
    expect(plain).toHaveLength(24);
    expect(plain.some((d) => d.entry === "ntff_accumulate")).toBe(false);
    const withNtff = planFdtdGpuDispatch(makeDescriptor({ ntffSamples: 600 }));
    expect(withNtff).toHaveLength(25);
    expect(withNtff[24]).toEqual({ entry: "ntff_accumulate", workgroups: [3, 1, 1] });
    // After source_step, so state[0] is the completed step count.
    expect(withNtff[23]?.entry).toBe("source_step");
  });

  it("runs NTFF accumulation and reads back the accumulators", async () => {
    const totalSteps = 10;
    const samples = 40;
    const descriptor = makeDescriptor({ totalSteps, ntffSamples: samples });
    const recordData = Float32Array.from({ length: 4 * totalSteps }, (_, i) => i);
    const ntffData = Float32Array.from({ length: samples * 8 }, (_, i) => i * 0.25);
    const { gpu, device } = makeFakeGpu({ recordData, ntffData });
    const gpuDevice = await acquireFdtdGpuDevice(gpu, descriptor);
    const uploaded: string[] = [];
    const result = await runFdtdWebGPU(gpuDevice, descriptor, (entry) => {
      uploaded.push(entry.name);
      return makeUploadSource()(entry);
    });
    expect(result.record).toEqual(recordData);
    expect(result.ntffAcc).toEqual(ntffData);
    expect(device.dispatches).toHaveLength(totalSteps * 25);
    expect(
      device.dispatches.filter((d) => d.entryPoint === "ntff_accumulate"),
    ).toHaveLength(totalSteps);
    // The u32 gather table was uploaded; the accumulator was not
    // (zero-initial), and the ntff_p uniform carries samples+omega_dt.
    expect(uploaded).toContain("ntff_table");
    expect(uploaded).not.toContain("ntff_acc");
    const uniform = device.writes.find((w) => w.bufferLabel.includes("ntff_p"));
    expect(uniform).toBeDefined();
    const words = new DataView(
      (uniform?.data as Uint8Array).buffer,
      (uniform?.data as Uint8Array).byteOffset,
      16,
    );
    expect(words.getUint32(0, true)).toBe(samples);
    expect(words.getFloat32(4, true)).toBeCloseTo(0.015, 6);
    expect(
      device.copies.some((c) => c.destLabel.includes("ntff") && c.size === samples * 32),
    ).toBe(true);
  });

  it("without NTFF there is no accumulator readback", async () => {
    const descriptor = makeDescriptor({ totalSteps: 4 });
    const recordData = new Float32Array(16).fill(1);
    const { gpu, device } = makeFakeGpu({ recordData });
    const gpuDevice = await acquireFdtdGpuDevice(gpu, descriptor);
    const result = await runFdtdWebGPU(gpuDevice, descriptor, makeUploadSource());
    expect(result.ntffAcc).toBeUndefined();
    expect(device.dispatches).toHaveLength(4 * 24);
  });
});
