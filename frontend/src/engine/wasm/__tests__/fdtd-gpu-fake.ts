/**
 * Recording fake WebGPU + descriptor builder for the FDTD GPU driver
 * and worker tests. No real GPU is involved: the fake records every
 * buffer/layout/pipeline/bind-group/dispatch the driver issues so
 * tests can assert the plan the driver executed.
 */

import type {
  FDTDGpuDescriptor,
  FDTDGpuDescriptorBuffer,
  GpuAdapterLike,
  GpuBindGroupEntryLike,
  GpuBindGroupLayoutEntryLike,
  GpuBufferLike,
  GpuDeviceLike,
  GpuLike,
} from "../fdtd-gpu";

export interface FakeBufferRecord {
  label: string;
  size: number;
  usage: number;
  destroyed: boolean;
  mapped: boolean;
}

export interface FakeWriteRecord {
  bufferLabel: string;
  offset: number;
  data: Float32Array | Uint32Array | Uint8Array;
}

export interface FakeDispatchRecord {
  entryPoint: string;
  workgroups: [number, number, number];
  bindGroups: Array<{ group: number; label: string; dynamicOffsets?: number[] }>;
}

export interface FakeBindGroupRecord {
  label: string;
  entries: Array<{ binding: number; bufferLabel: string; offset?: number; size?: number }>;
}

export interface FakeLayoutRecord {
  label: string;
  entries: GpuBindGroupLayoutEntryLike[];
}

export interface FakeGpuOptions {
  /** Record contents the staging readback returns. */
  recordData?: Float32Array;
  /** NTFF accumulator contents the ntff staging readback returns. */
  ntffData?: Float32Array;
  /** Adapter limits overrides (merged over generous defaults). */
  limits?: Record<string, number>;
  adapterNull?: boolean;
  /** Compilation messages per module label suffix (e.g. "h"). */
  compilationErrors?: Record<string, string>;
  /** Resolve device.lost and never finish submitted work. */
  deviceLost?: boolean;
  /** popErrorScope returns this message once (setup scope). */
  validationError?: string;
}

export class FakeGpuDevice implements GpuDeviceLike {
  buffers: FakeBufferRecord[] = [];
  writes: FakeWriteRecord[] = [];
  shaderModules: Array<{ label: string; code: string }> = [];
  layouts: FakeLayoutRecord[] = [];
  bindGroups: FakeBindGroupRecord[] = [];
  pipelines: string[] = [];
  dispatches: FakeDispatchRecord[] = [];
  submits = 0;
  copies: Array<{ sourceLabel: string; destLabel: string; size: number }> = [];
  destroyed = false;
  limits: Record<string, number | undefined>;
  lost: Promise<{ reason?: string; message?: string }>;
  queue: GpuDeviceLike["queue"];

  constructor(private options: FakeGpuOptions = {}) {
    this.limits = { ...generousLimits(), ...options.limits };
    this.lost = options.deviceLost
      ? Promise.resolve({ reason: "unknown", message: "fake device lost" })
      : new Promise(() => undefined);
    this.queue = {
      writeBuffer: (buffer, offset, data) => {
        const record = buffer as unknown as FakeBufferRecord;
        const view = data as Float32Array | Uint32Array | Uint8Array;
        this.writes.push({ bufferLabel: record.label, offset, data: view.slice() });
      },
      submit: () => {
        this.submits++;
      },
      onSubmittedWorkDone: () =>
        options.deviceLost ? new Promise<void>(() => undefined) : Promise.resolve(),
    };
  }

  createBuffer(descriptor: { size: number; usage: number; label?: string }): GpuBufferLike {
    const record: FakeBufferRecord = {
      label: descriptor.label ?? "",
      size: descriptor.size,
      usage: descriptor.usage,
      destroyed: false,
      mapped: false,
    };
    this.buffers.push(record);
    const options = this.options;
    const buffer = {
      ...record,
      destroy: () => {
        record.destroyed = true;
      },
      mapAsync: () => {
        record.mapped = true;
        return Promise.resolve();
      },
      getMappedRange: () => {
        const data =
          (record.label.includes("ntff")
            ? options.ntffData
            : options.recordData) ?? new Float32Array(0);
        return data.buffer.slice(
          data.byteOffset,
          data.byteOffset + data.byteLength,
        ) as ArrayBuffer;
      },
      unmap: () => {
        record.mapped = false;
      },
    };
    // The driver only passes the buffer back to us; keep the record
    // reachable through the label for write/copy recording.
    Object.assign(buffer, { label: record.label });
    return buffer as unknown as GpuBufferLike;
  }

  createShaderModule(descriptor: { code: string; label?: string }) {
    const label = descriptor.label ?? "";
    this.shaderModules.push({ label, code: descriptor.code });
    const error = this.options.compilationErrors?.[label.replace(/^fdtd-/, "")];
    return {
      getCompilationInfo: () =>
        Promise.resolve({
          messages: error ? [{ type: "error", message: error, lineNum: 3 }] : [],
        }),
    };
  }

  createBindGroupLayout(descriptor: {
    label?: string;
    entries: GpuBindGroupLayoutEntryLike[];
  }) {
    const record: FakeLayoutRecord = {
      label: descriptor.label ?? "",
      entries: descriptor.entries,
    };
    this.layouts.push(record);
    return record;
  }

  createPipelineLayout(descriptor: { bindGroupLayouts: object[] }) {
    return { bindGroupLayouts: descriptor.bindGroupLayouts };
  }

  createComputePipeline(descriptor: {
    layout: object;
    compute: { module: object; entryPoint: string };
  }) {
    this.pipelines.push(descriptor.compute.entryPoint);
    return { entryPoint: descriptor.compute.entryPoint };
  }

  createBindGroup(descriptor: {
    label?: string;
    layout: object;
    entries: GpuBindGroupEntryLike[];
  }) {
    const record: FakeBindGroupRecord = {
      label: descriptor.label ?? "",
      entries: descriptor.entries.map((entry) => ({
        binding: entry.binding,
        bufferLabel: (entry.resource.buffer as unknown as { label: string }).label,
        ...(entry.resource.offset !== undefined ? { offset: entry.resource.offset } : {}),
        ...(entry.resource.size !== undefined ? { size: entry.resource.size } : {}),
      })),
    };
    this.bindGroups.push(record);
    return record;
  }

  createCommandEncoder() {
    const device = this;
    let currentEntry = "";
    let currentBindGroups: FakeDispatchRecord["bindGroups"] = [];
    return {
      beginComputePass: () => ({
        setPipeline: (pipeline: object) => {
          currentEntry = (pipeline as { entryPoint: string }).entryPoint;
          currentBindGroups = [];
        },
        setBindGroup: (group: number, bindGroup: object, dynamicOffsets?: number[]) => {
          currentBindGroups.push({
            group,
            label: (bindGroup as FakeBindGroupRecord).label,
            ...(dynamicOffsets ? { dynamicOffsets: [...dynamicOffsets] } : {}),
          });
        },
        dispatchWorkgroups: (x: number, y: number, z: number) => {
          device.dispatches.push({
            entryPoint: currentEntry,
            workgroups: [x, y, z],
            bindGroups: [...currentBindGroups],
          });
        },
        end: () => undefined,
      }),
      copyBufferToBuffer: (
        source: GpuBufferLike,
        _sourceOffset: number,
        destination: GpuBufferLike,
        _destinationOffset: number,
        size: number,
      ) => {
        device.copies.push({
          sourceLabel: (source as unknown as { label: string }).label,
          destLabel: (destination as unknown as { label: string }).label,
          size,
        });
      },
      finish: () => ({}),
    };
  }

  private errorScopePops = 0;
  pushErrorScope(): void {
    // Recording only; popErrorScope drives the failure injection.
  }
  popErrorScope(): Promise<{ message: string } | null> {
    this.errorScopePops++;
    if (this.options.validationError && this.errorScopePops === 1) {
      return Promise.resolve({ message: this.options.validationError });
    }
    return Promise.resolve(null);
  }

  destroy(): void {
    this.destroyed = true;
  }
}

export function generousLimits(): Record<string, number> {
  return {
    maxStorageBuffersPerShaderStage: 16,
    maxBindGroups: 4,
    maxBufferSize: 1 << 30,
    maxStorageBufferBindingSize: 1 << 30,
    maxUniformBufferBindingSize: 65536,
    maxComputeWorkgroupsPerDimension: 65535,
    maxDynamicUniformBuffersPerPipelineLayout: 8,
    maxComputeInvocationsPerWorkgroup: 1024,
    minUniformBufferOffsetAlignment: 256,
  };
}

export interface FakeGpu {
  gpu: GpuLike;
  device: FakeGpuDevice;
  adapterRequests: Array<{ powerPreference?: string } | undefined>;
  deviceRequests: Array<{ requiredLimits?: Record<string, number> } | undefined>;
}

export function makeFakeGpu(options: FakeGpuOptions = {}): FakeGpu {
  const device = new FakeGpuDevice(options);
  const adapterRequests: FakeGpu["adapterRequests"] = [];
  const deviceRequests: FakeGpu["deviceRequests"] = [];
  const adapter: GpuAdapterLike = {
    limits: { ...generousLimits(), ...options.limits },
    requestDevice: (descriptor) => {
      deviceRequests.push(descriptor);
      return Promise.resolve(device);
    },
  };
  const gpu: GpuLike = {
    requestAdapter: (requestOptions) => {
      adapterRequests.push(requestOptions);
      return Promise.resolve(options.adapterNull ? null : adapter);
    },
  };
  return { gpu, device, adapterRequests, deviceRequests };
}

/**
 * A descriptor shaped like the Rust one: fields/psi zero_initial,
 * coeff/psi as per-face entries with offset_words, pec masks as u8,
 * dummy/state/record buffers omitted (driver synthesizes them).
 * Pointers are dummy distinct values; tests that drive the worker
 * reassign them into fake WASM memory.
 */
export function makeDescriptor(overrides: {
  nx?: number;
  ny?: number;
  nz?: number;
  totalSteps?: number;
  /** NTFF sample count; adds ntff_table/ntff_acc buffers + params. */
  ntffSamples?: number;
} = {}): FDTDGpuDescriptor {
  const nx = overrides.nx ?? 32;
  const ny = overrides.ny ?? 24;
  const nz = overrides.nz ?? 16;
  const totalSteps = overrides.totalSteps ?? 130;
  const fieldSizes: Record<string, number> = {
    ex: (nx + 1) * ny * nz,
    ey: nx * (ny + 1) * nz,
    ez: nx * ny * (nz + 1),
    hx: nx * (ny + 1) * (nz + 1),
    hy: (nx + 1) * ny * (nz + 1),
    hz: (nx + 1) * (ny + 1) * nz,
  };
  let nextPtr = 0x10000;
  const allocPtr = (bytes: number): number => {
    const ptr = nextPtr;
    nextPtr += Math.max(bytes, 16);
    return ptr;
  };
  const buffers: FDTDGpuDescriptorBuffer[] = [];
  const push = (
    name: string,
    len: number,
    elem: "f32" | "u8" | "u32",
    zeroInitial: boolean,
    offsetWords = 0,
  ) => {
    buffers.push({
      name,
      ptr: zeroInitial ? 0 : allocPtr(len * (elem === "u8" ? 1 : 4)),
      len,
      elem,
      offset_words: offsetWords,
      zero_initial: zeroInitial,
    });
  };
  for (const [name, len] of Object.entries(fieldSizes)) push(name, len, "f32", true);
  for (const axis of ["x", "y", "z"]) {
    push(`ca_${axis}`, fieldSizes[`e${axis}`] as number, "f32", false);
    push(`cb_${axis}`, fieldSizes[`e${axis}`] as number, "f32", false);
    push(`pec_${axis}`, fieldSizes[`e${axis}`] as number, "u8", false);
  }
  // coeff/psi: one entry per face, laid out back to back.
  for (let face = 0; face < 6; face++) {
    push("coeff", 100, "f32", false, face * 100);
    push("psi", 200, "f32", true, face * 200);
  }
  push("dzc", nz, "f32", false);
  push("idzc", nz, "f32", false);
  push("idzn", nz + 1, "f32", false);
  push("dxc", nx, "f32", false);
  push("idxc", nx, "f32", false);
  push("idxn", nx + 1, "f32", false);
  push("dyc", ny, "f32", false);
  push("idyc", ny, "f32", false);
  push("idyn", ny + 1, "f32", false);

  if (overrides.ntffSamples) {
    push("ntff_table", overrides.ntffSamples * 14, "u32", false);
    push("ntff_acc", overrides.ntffSamples * 8, "f32", true);
  }
  const faceDims: Array<[number, number, number]> = [
    // axis, n1, n2 for xlo, xhi, ylo, yhi, zlo, zhi
    [0, ny, nz], [0, ny, nz],
    [1, nx, nz], [1, nx, nz],
    [2, nx, ny], [2, nx, ny],
  ];
  return {
    version: 1,
    nx,
    ny,
    nz,
    total_steps: totalSteps,
    dt_s: 1e-12,
    cells: nx * ny * nz,
    params_words: Array.from({ length: 32 }, (_, i) => i),
    faces: faceDims.map(([axis, n1, n2], i) => ({
      axis,
      lo: i % 2 === 0 ? 1 : 0,
      npml: 8,
      n1,
      n2,
      psi_base: i * 200,
      coeff_base: i * 100,
    })),
    buffers,
    ...(overrides.ntffSamples
      ? {
          ntff: {
            samples: overrides.ntffSamples,
            frequency_hz: 2.4e9,
            omega_dt: 0.015,
          },
        }
      : {}),
  };
}

/** Upload source for driver tests: marker-filled views per entry. */
export function makeUploadSource(seen?: FDTDGpuDescriptorBuffer[]) {
  return (entry: FDTDGpuDescriptorBuffer): ArrayBufferView => {
    seen?.push(entry);
    if (entry.elem === "u8") {
      return Uint8Array.from({ length: entry.len }, (_, i) => i % 3);
    }
    if (entry.elem === "u32") {
      return Uint32Array.from({ length: entry.len }, (_, i) => i);
    }
    return new Float32Array(entry.len).fill(1.5);
  };
}
