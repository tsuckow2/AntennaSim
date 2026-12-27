/**
 * WebGPU driver for the FDTD solver (slice 3).
 *
 * The Rust module remains the single source of truth for geometry,
 * materials and kernels: it hands over a JSON descriptor
 * (`fdtd_session_gpu_describe`) naming every buffer the WGSL modules
 * declare, where its initial contents live in WASM memory, the params
 * uniform words and the six CPML faces. This driver only allocates
 * GPU buffers, uploads, builds pipelines from the generated
 * usage/decl tables (`fdtd-shaders.generated.ts`), dispatches the
 * per-step kernel sequence in chunks, and reads back the probe
 * record (4 f32 per step: v, i, i_loop, v_field), which the worker
 * hands back to Rust (`fdtd_session_import_probe`) for the DFT.
 *
 * No silent fallback lives here: every failure is a thrown, staged
 * error. Engine selection (auto/webgpu/wasm) is the worker's job.
 *
 * The TS DOM lib has no WebGPU types, so the driver is written
 * against minimal structural interfaces; the real `navigator.gpu`
 * is adapted by cast in the worker, and tests inject a recording
 * fake. Planning (buffers, layouts, dispatches, required limits) is
 * pure and exported for those tests.
 */

import type { FDTDShaderModuleKey } from "./fdtd-shader-extract";
import {
  FDTD_SHADER_DECL,
  FDTD_SHADER_MODULE_DECL,
  FDTD_SHADER_USAGE,
  FDTD_SHADERS,
} from "./fdtd-shaders.generated";

// ---------------------------------------------------------------------------
// Descriptor (Rust contract, fdtd_session_gpu_describe)
// ---------------------------------------------------------------------------

export interface FDTDGpuFace {
  axis: number;
  lo: number;
  npml: number;
  n1: number;
  n2: number;
  psi_base: number;
  coeff_base: number;
}

export interface FDTDGpuDescriptorBuffer {
  name: string;
  /** Byte pointer into WASM memory (ignored when zero_initial). */
  ptr: number;
  /** Element count of this entry (f32, u8 or u32 elements per `elem`). */
  len: number;
  elem: "f32" | "u8" | "u32";
  /** Destination offset within the GPU buffer, in 4-byte words. */
  offset_words: number;
  /** True when the GPU buffer starts zeroed and nothing uploads. */
  zero_initial: boolean;
}

export interface FDTDGpuDescriptor {
  version: 1;
  nx: number;
  ny: number;
  nz: number;
  total_steps: number;
  dt_s: number;
  cells: number;
  /** 32 u32 words = the 128-byte params uniform. */
  params_words: number[];
  /** Six CPML faces, order xlo, xhi, ylo, yhi, zlo, zhi. */
  faces: FDTDGpuFace[];
  /**
   * Buffer contents. A name may appear several times (coeff/psi are
   * emitted per face with offset_words); fields and psi are
   * zero_initial. Dummy/state/record buffers may be omitted — the
   * driver synthesizes them zeroed at their known sizes.
   */
  buffers: FDTDGpuDescriptorBuffer[];
  /** NTFF accumulate parameters (slice 6), when far_field requested. */
  ntff?: FDTDGpuNtff;
}

export interface FDTDGpuNtff {
  samples: number;
  frequency_hz: number;
  /** Phase increment per step, ω·dt. */
  omega_dt: number;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function descriptorInt(obj: Record<string, unknown>, field: string, min: number): number {
  const value = obj[field];
  if (!Number.isInteger(value) || (value as number) < min) {
    throw new Error(
      `FDTD GPU descriptor field ${field} must be an integer >= ${min}, got ${JSON.stringify(value)}`,
    );
  }
  return value as number;
}

/** Parse and validate the JSON descriptor from the Rust module. */
export function parseFdtdGpuDescriptor(parsed: unknown): FDTDGpuDescriptor {
  if (!isRecord(parsed)) {
    throw new Error("FDTD GPU descriptor is not a JSON object");
  }
  if (parsed.version !== 1) {
    throw new Error(
      `FDTD GPU descriptor version ${JSON.stringify(parsed.version)} is not supported (expected 1)`,
    );
  }
  const nx = descriptorInt(parsed, "nx", 1);
  const ny = descriptorInt(parsed, "ny", 1);
  const nz = descriptorInt(parsed, "nz", 1);
  const totalSteps = descriptorInt(parsed, "total_steps", 1);
  const cells = descriptorInt(parsed, "cells", 1);
  const dtS = parsed.dt_s;
  if (typeof dtS !== "number" || !Number.isFinite(dtS) || dtS <= 0) {
    throw new Error(`FDTD GPU descriptor dt_s must be positive, got ${JSON.stringify(dtS)}`);
  }
  const paramsWords = parsed.params_words;
  if (
    !Array.isArray(paramsWords) ||
    paramsWords.length !== 32 ||
    !paramsWords.every((w) => Number.isInteger(w) && (w as number) >= 0 && (w as number) <= 0xffffffff)
  ) {
    throw new Error("FDTD GPU descriptor params_words must be 32 u32 words");
  }
  if (!Array.isArray(parsed.faces) || parsed.faces.length !== 6) {
    throw new Error("FDTD GPU descriptor faces must list the 6 CPML faces");
  }
  const faces = parsed.faces.map((face, i): FDTDGpuFace => {
    if (!isRecord(face)) throw new Error(`FDTD GPU descriptor faces[${i}] is not an object`);
    const axis = descriptorInt(face, "axis", 0);
    if (axis > 2) throw new Error(`FDTD GPU descriptor faces[${i}].axis must be 0, 1 or 2`);
    return {
      axis,
      // Rust serializes `lo` as a JSON boolean; accept 0/1 too and
      // normalize to the u32 word the face uniform carries.
      lo: face.lo === true || face.lo === 1 ? 1 : face.lo === false || face.lo === 0 ? 0 : (() => {
        throw new Error(`FDTD GPU descriptor faces[${i}].lo must be a boolean or 0/1`);
      })(),
      npml: descriptorInt(face, "npml", 1),
      n1: descriptorInt(face, "n1", 1),
      n2: descriptorInt(face, "n2", 1),
      psi_base: descriptorInt(face, "psi_base", 0),
      coeff_base: descriptorInt(face, "coeff_base", 0),
    };
  });
  if (!Array.isArray(parsed.buffers)) {
    throw new Error("FDTD GPU descriptor buffers must be an array");
  }
  const buffers = parsed.buffers.map((entry, i): FDTDGpuDescriptorBuffer => {
    if (!isRecord(entry)) throw new Error(`FDTD GPU descriptor buffers[${i}] is not an object`);
    const name = entry.name;
    if (typeof name !== "string" || !(name in FDTD_SHADER_DECL)) {
      throw new Error(
        `FDTD GPU descriptor buffers[${i}] names unknown buffer ${JSON.stringify(name)}`,
      );
    }
    if (entry.elem !== "f32" && entry.elem !== "u8" && entry.elem !== "u32") {
      throw new Error(`FDTD GPU descriptor buffer ${name} elem must be "f32", "u8" or "u32"`);
    }
    if (typeof entry.zero_initial !== "boolean") {
      throw new Error(`FDTD GPU descriptor buffer ${name} zero_initial must be a boolean`);
    }
    return {
      name,
      ptr: descriptorInt(entry, "ptr", 0),
      len: descriptorInt(entry, "len", 0),
      elem: entry.elem,
      offset_words: descriptorInt(entry, "offset_words", 0),
      zero_initial: entry.zero_initial,
    };
  });
  let ntff: FDTDGpuNtff | undefined;
  if (parsed.ntff !== undefined) {
    if (!isRecord(parsed.ntff)) {
      throw new Error("FDTD GPU descriptor ntff must be an object");
    }
    const frequencyHz = parsed.ntff.frequency_hz;
    const omegaDt = parsed.ntff.omega_dt;
    if (typeof frequencyHz !== "number" || !Number.isFinite(frequencyHz) || frequencyHz <= 0) {
      throw new Error("FDTD GPU descriptor ntff.frequency_hz must be positive");
    }
    if (typeof omegaDt !== "number" || !Number.isFinite(omegaDt) || omegaDt <= 0) {
      throw new Error("FDTD GPU descriptor ntff.omega_dt must be positive");
    }
    ntff = {
      samples: descriptorInt(parsed.ntff, "samples", 1),
      frequency_hz: frequencyHz,
      omega_dt: omegaDt,
    };
    const table = buffers.find((b) => b.name === "ntff_table");
    const acc = buffers.find((b) => b.name === "ntff_acc");
    if (!table || table.len !== ntff.samples * 14 || table.elem !== "u32") {
      throw new Error("FDTD GPU descriptor ntff_table must hold samples*14 u32");
    }
    if (!acc || acc.len !== ntff.samples * 8 || !acc.zero_initial) {
      throw new Error("FDTD GPU descriptor ntff_acc must hold samples*8 zero-initial f32");
    }
  }
  return {
    version: 1,
    nx,
    ny,
    nz,
    total_steps: totalSteps,
    dt_s: dtS,
    cells,
    params_words: paramsWords as number[],
    faces,
    buffers,
    ...(ntff ? { ntff } : {}),
  };
}

// ---------------------------------------------------------------------------
// Minimal structural WebGPU interfaces (no WebGPU types in the DOM lib)
// ---------------------------------------------------------------------------

/** GPUBufferUsage flag values (WebGPU spec). */
export const FDTD_GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const;

/** GPUShaderStage.COMPUTE. */
export const FDTD_GPU_SHADER_STAGE_COMPUTE = 0x4;
/** GPUMapMode.READ. */
export const FDTD_GPU_MAP_MODE_READ = 0x1;

export interface GpuBufferLike {
  destroy(): void;
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
}

export interface GpuBindGroupLayoutEntryLike {
  binding: number;
  visibility: number;
  buffer: {
    type: "uniform" | "read-only-storage" | "storage";
    hasDynamicOffset?: boolean;
  };
}

export type GpuBindGroupLayoutLike = object;
export type GpuPipelineLayoutLike = object;
export type GpuComputePipelineLike = object;
export type GpuBindGroupLike = object;
export type GpuCommandBufferLike = object;

export interface GpuBindGroupEntryLike {
  binding: number;
  resource: { buffer: GpuBufferLike; offset?: number; size?: number };
}

export interface GpuShaderModuleLike {
  getCompilationInfo?: () => Promise<{
    messages: Array<{ type: string; message: string; lineNum?: number }>;
  }>;
}

export interface GpuComputePassLike {
  setPipeline(pipeline: GpuComputePipelineLike): void;
  setBindGroup(index: number, bindGroup: GpuBindGroupLike, dynamicOffsets?: number[]): void;
  dispatchWorkgroups(x: number, y: number, z: number): void;
  end(): void;
}

export interface GpuCommandEncoderLike {
  beginComputePass(): GpuComputePassLike;
  copyBufferToBuffer(
    source: GpuBufferLike,
    sourceOffset: number,
    destination: GpuBufferLike,
    destinationOffset: number,
    size: number,
  ): void;
  finish(): GpuCommandBufferLike;
}

export interface GpuQueueLike {
  writeBuffer(buffer: GpuBufferLike, bufferOffset: number, data: ArrayBufferView): void;
  submit(commandBuffers: GpuCommandBufferLike[]): void;
  onSubmittedWorkDone(): Promise<void>;
}

export interface GpuDeviceLike {
  queue: GpuQueueLike;
  limits?: Record<string, number | undefined>;
  lost: Promise<{ reason?: string; message?: string }>;
  createBuffer(descriptor: { size: number; usage: number; label?: string }): GpuBufferLike;
  createShaderModule(descriptor: { code: string; label?: string }): GpuShaderModuleLike;
  createBindGroupLayout(descriptor: {
    label?: string;
    entries: GpuBindGroupLayoutEntryLike[];
  }): GpuBindGroupLayoutLike;
  createPipelineLayout(descriptor: {
    bindGroupLayouts: GpuBindGroupLayoutLike[];
  }): GpuPipelineLayoutLike;
  createComputePipeline(descriptor: {
    layout: GpuPipelineLayoutLike;
    compute: { module: GpuShaderModuleLike; entryPoint: string };
  }): GpuComputePipelineLike;
  createBindGroup(descriptor: {
    label?: string;
    layout: GpuBindGroupLayoutLike;
    entries: GpuBindGroupEntryLike[];
  }): GpuBindGroupLike;
  createCommandEncoder(): GpuCommandEncoderLike;
  pushErrorScope?(filter: string): void;
  popErrorScope?(): Promise<{ message: string } | null>;
  destroy?(): void;
}

export interface GpuAdapterLike {
  limits: Record<string, number | undefined>;
  requestDevice(descriptor?: {
    requiredLimits?: Record<string, number>;
  }): Promise<GpuDeviceLike>;
}

export interface GpuLike {
  requestAdapter(options?: { powerPreference?: string }): Promise<GpuAdapterLike | null>;
}

/** Thrown when the caller's isCancelled reports true between chunks. */
export class FDTDGpuCancelledError extends Error {
  constructor(message = "FDTD WebGPU run cancelled") {
    super(message);
    this.name = "FDTDGpuCancelledError";
  }
}

/**
 * WebGPU is present but no usable adapter exists (requestAdapter
 * returned null or threw). Distinct from limit/device failures:
 * this is the one GPU failure the worker's "auto" engine may fall
 * back to CPU for, labelled — the GPU never started.
 */
export class FDTDGpuUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "FDTDGpuUnavailableError";
  }
}

/**
 * The GPU device was lost mid-run. The run fails; the worker marks
 * the error retry-on-CPU so the UI can offer it. Never auto-retried.
 */
export class FDTDGpuDeviceLostError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "FDTDGpuDeviceLostError";
  }
}

// ---------------------------------------------------------------------------
// Buffer planning
// ---------------------------------------------------------------------------

export interface FDTDGpuBufferPlanEntry {
  name: string;
  /** Element count on the GPU (4-byte words; pec masks are u32 here). */
  elementCount: number;
  byteSize: number;
  usage: number;
}

/** Face uniform: 32-byte window per face, 256-byte slots (dynamic offsets). */
export const FDTD_GPU_FACE_WINDOW_BYTES = 32;
export const FDTD_GPU_FACE_SLOT_BYTES = 256;
/** Params uniform size (32 words). */
export const FDTD_GPU_PARAMS_BYTES = 128;
/** Record stride: f32 per step (v, i, i_loop, v_field). */
export const FDTD_GPU_RECORD_STRIDE = 4;

/**
 * Buffers whose contents only Rust can supply. Everything else
 * (fields, wire, state, record, probe/fmap/damp dummies, uniforms)
 * the driver can size from the descriptor dimensions and zero-fill
 * when the descriptor omits it.
 */
const DESCRIPTOR_REQUIRED_BUFFERS = [
  "ca_x", "ca_y", "ca_z", "cb_x", "cb_y", "cb_z",
  "pec_x", "pec_y", "pec_z", "coeff", "psi",
  "dzc", "idzc", "idzn", "dxc", "idxc", "idxn", "dyc", "idyc", "idyn",
] as const;

function defaultElementCount(name: string, d: FDTDGpuDescriptor): number | undefined {
  const { nx, ny, nz } = d;
  switch (name) {
    case "p": return FDTD_GPU_PARAMS_BYTES / 4;
    case "face": return (6 * FDTD_GPU_FACE_SLOT_BYTES) / 4;
    case "ex": return (nx + 1) * ny * nz;
    case "ey": return nx * (ny + 1) * nz;
    case "ez": return nx * ny * (nz + 1);
    case "hx": return nx * (ny + 1) * (nz + 1);
    case "hy": return (nx + 1) * ny * (nz + 1);
    case "hz": return (nx + 1) * (ny + 1) * nz;
    case "wire": return 4;
    case "state": return 4;
    case "record": return FDTD_GPU_RECORD_STRIDE * d.total_steps;
    case "damp_fac": return 1;
    case "probe_idx": return 12;
    case "fmap_ez": return 90;
    case "fmap_hy": return 108;
    case "fmap_hx": return 18;
    // NTFF dummies when far_field is not requested (never dispatched).
    case "ntff_table": return 14;
    case "ntff_acc": return 8;
    case "ntff_p": return 4;
    default: return undefined;
  }
}

/**
 * Plan every declared buffer: size and usage. Descriptor entries win
 * for size (max of offset_words + len across a name's entries);
 * driver-known buffers fall back to their dimension-derived size.
 */
export function planFdtdGpuBuffers(
  descriptor: FDTDGpuDescriptor,
): Map<string, FDTDGpuBufferPlanEntry> {
  const fromDescriptor = new Map<string, number>();
  for (const entry of descriptor.buffers) {
    const end = entry.offset_words + entry.len;
    fromDescriptor.set(entry.name, Math.max(fromDescriptor.get(entry.name) ?? 0, end));
  }
  const missing = DESCRIPTOR_REQUIRED_BUFFERS.filter((name) => !fromDescriptor.has(name));
  if (missing.length > 0) {
    throw new Error(
      `FDTD GPU descriptor is missing required buffers: ${missing.join(", ")}`,
    );
  }
  const plan = new Map<string, FDTDGpuBufferPlanEntry>();
  for (const [name, decl] of Object.entries(FDTD_SHADER_DECL)) {
    const elementCount = fromDescriptor.get(name) ?? defaultElementCount(name, descriptor);
    if (elementCount === undefined || elementCount < 1) {
      throw new Error(`FDTD GPU buffer ${name} has no size in the descriptor`);
    }
    const usage =
      decl.kind === "uniform"
        ? FDTD_GPU_BUFFER_USAGE.UNIFORM | FDTD_GPU_BUFFER_USAGE.COPY_DST
        : decl.rw
          ? FDTD_GPU_BUFFER_USAGE.STORAGE |
            FDTD_GPU_BUFFER_USAGE.COPY_DST |
            FDTD_GPU_BUFFER_USAGE.COPY_SRC
          : FDTD_GPU_BUFFER_USAGE.STORAGE | FDTD_GPU_BUFFER_USAGE.COPY_DST;
    plan.set(name, { name, elementCount, byteSize: elementCount * 4, usage });
  }
  return plan;
}

// ---------------------------------------------------------------------------
// Entry-point / layout planning
// ---------------------------------------------------------------------------

/**
 * Entry points dispatched per step, in first-appearance order. The
 * damp_* entries are deliberately absent: tangential damping is
 * gated off in Rust, so they are never dispatched (and their module
 * is never compiled).
 */
export const FDTD_GPU_DISPATCHED_ENTRIES = [
  "update_hx", "update_hy", "update_hz",
  "cpml_h_x", "cpml_h_y", "cpml_h_z",
  "wire_update",
  "update_ex", "update_ey", "update_ez",
  "cpml_e_x", "cpml_e_y", "cpml_e_z",
  "wire_deposit",
  "pec_ex", "pec_ey", "pec_ez",
  "source_step",
  // Dispatched only when the descriptor carries NTFF parameters
  // (far_field requested); planFdtdGpuDispatch appends it then.
  "ntff_accumulate",
] as const;

export interface FDTDGpuEntryGroupPlan {
  group: number;
  /** Declared variable names in this group, sorted by binding. */
  names: string[];
  entries: GpuBindGroupLayoutEntryLike[];
}

export interface FDTDGpuEntryPlan {
  entry: string;
  module: FDTDShaderModuleKey;
  groups: FDTDGpuEntryGroupPlan[];
  /** Storage buffers this entry binds (uniforms excluded). */
  storageBufferCount: number;
}

function moduleOfEntry(entry: string): FDTDShaderModuleKey {
  for (const [key, entries] of Object.entries(FDTD_SHADER_USAGE)) {
    if (entry in entries) return key as FDTDShaderModuleKey;
  }
  throw new Error(`FDTD WGSL entry point ${entry} not found in the generated usage table`);
}

/**
 * Minimal per-entry bind-group layouts from the generated
 * usage/module-decl. Access comes from the entry's own module
 * declaration, not the merged global table: ntff_accumulate only
 * reads the field buffers, and binding them read-only-storage is
 * what keeps Dawn from barriering every field buffer around its
 * dispatch each step.
 */
export function planFdtdGpuEntries(): FDTDGpuEntryPlan[] {
  return FDTD_GPU_DISPATCHED_ENTRIES.map((entry) => {
    const module = moduleOfEntry(entry);
    const names = FDTD_SHADER_USAGE[module][entry];
    if (!names) throw new Error(`FDTD WGSL entry point ${entry} has no usage row`);
    const moduleDecl = FDTD_SHADER_MODULE_DECL[module];
    const byGroup = new Map<number, string[]>();
    for (const name of names) {
      const decl = moduleDecl[name];
      if (!decl) throw new Error(`FDTD WGSL variable ${name} has no declaration`);
      const groupNames = byGroup.get(decl.group) ?? [];
      groupNames.push(name);
      byGroup.set(decl.group, groupNames);
    }
    const groups = [...byGroup.entries()]
      .sort(([a], [b]) => a - b)
      .map(([group, groupNames]): FDTDGpuEntryGroupPlan => {
        const sorted = [...groupNames].sort(
          (a, b) => (moduleDecl[a]?.binding ?? 0) - (moduleDecl[b]?.binding ?? 0),
        );
        return {
          group,
          names: sorted,
          entries: sorted.map((name) => {
            const decl = moduleDecl[name] as { binding: number; kind: string; rw: boolean };
            return {
              binding: decl.binding,
              visibility: FDTD_GPU_SHADER_STAGE_COMPUTE,
              buffer: {
                type:
                  decl.kind === "uniform"
                    ? ("uniform" as const)
                    : decl.rw
                      ? ("storage" as const)
                      : ("read-only-storage" as const),
                // Only the CPML face uniform is windowed per face.
                ...(name === "face" ? { hasDynamicOffset: true } : {}),
              },
            };
          }),
        };
      });
    return {
      entry,
      module,
      groups,
      storageBufferCount: names.filter((name) => FDTD_SHADER_DECL[name]?.kind === "storage")
        .length,
    };
  });
}

// ---------------------------------------------------------------------------
// Dispatch planning
// ---------------------------------------------------------------------------

export interface FDTDGpuDispatch {
  entry: string;
  workgroups: [number, number, number];
  /** CPML face index (dynamic offset faceIndex * 256), when present. */
  faceIndex?: number;
}

/** 8x8x4 workgroup tiling used by the field/CPML kernels. */
function wg3(x: number, y: number, z: number): [number, number, number] {
  return [Math.ceil(x / 8), Math.ceil(y / 8), Math.ceil(z / 4)];
}

const AXIS_NAMES = ["x", "y", "z"] as const;

/** The dispatches of one time step, in order (24, +1 NTFF when requested). */
export function planFdtdGpuDispatch(descriptor: FDTDGpuDescriptor): FDTDGpuDispatch[] {
  const { nx, ny, nz } = descriptor;
  const buffers = planFdtdGpuBuffers(descriptor);
  const pecDispatch = (entry: string, field: string): FDTDGpuDispatch => {
    const n = buffers.get(field)?.elementCount ?? 0;
    // Grid-stride kernel: cap at the 65535 workgroups-per-dimension limit.
    return { entry, workgroups: [Math.min(Math.ceil(n / 256), 65535), 1, 1] };
  };
  const cpml = (kind: "h" | "e"): FDTDGpuDispatch[] =>
    descriptor.faces.map((face, faceIndex) => ({
      entry: `cpml_${kind}_${AXIS_NAMES[face.axis]}`,
      workgroups: wg3(face.n2, face.n1, face.npml),
      faceIndex,
    }));
  return [
    { entry: "update_hx", workgroups: wg3(nx, ny + 1, nz + 1) },
    { entry: "update_hy", workgroups: wg3(nx + 1, ny, nz + 1) },
    { entry: "update_hz", workgroups: wg3(nx + 1, ny + 1, nz) },
    ...cpml("h"),
    { entry: "wire_update", workgroups: [1, 1, 1] },
    { entry: "update_ex", workgroups: wg3(nx + 1, ny, nz) },
    { entry: "update_ey", workgroups: wg3(nx, ny + 1, nz) },
    { entry: "update_ez", workgroups: wg3(nx, ny, nz + 1) },
    ...cpml("e"),
    { entry: "wire_deposit", workgroups: [1, 1, 1] },
    pecDispatch("pec_ex", "ex"),
    pecDispatch("pec_ey", "ey"),
    pecDispatch("pec_ez", "ez"),
    { entry: "source_step", workgroups: [1, 1, 1] },
    // NTFF accumulation runs after source_step so state[0] is the
    // completed step count the kernel phases from.
    ...(descriptor.ntff
      ? [{
          entry: "ntff_accumulate",
          workgroups: [Math.ceil(descriptor.ntff.samples / 256), 1, 1] as [number, number, number],
        }]
      : []),
  ];
}

// ---------------------------------------------------------------------------
// Required limits
// ---------------------------------------------------------------------------

export interface FDTDGpuRequiredLimits {
  maxStorageBuffersPerShaderStage: number;
  maxBindGroups: number;
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  maxUniformBufferBindingSize: number;
  maxComputeWorkgroupsPerDimension: number;
  maxDynamicUniformBuffersPerPipelineLayout: number;
  maxComputeInvocationsPerWorkgroup: number;
}

/**
 * Limits the run needs. source_step alone binds 14 storage buffers
 * in one stage — past WebGPU's guaranteed 8 — so these must be
 * checked against the adapter and requested explicitly.
 */
export function computeFdtdGpuRequiredLimits(
  descriptor: FDTDGpuDescriptor,
): FDTDGpuRequiredLimits {
  const buffers = planFdtdGpuBuffers(descriptor);
  let maxBufferSize = 0;
  let maxStorageBinding = 0;
  for (const [name, entry] of buffers) {
    maxBufferSize = Math.max(maxBufferSize, entry.byteSize);
    if (FDTD_SHADER_DECL[name]?.kind === "storage") {
      maxStorageBinding = Math.max(maxStorageBinding, entry.byteSize);
    }
  }
  const entries = planFdtdGpuEntries();
  const dispatch = planFdtdGpuDispatch(descriptor);
  return {
    maxStorageBuffersPerShaderStage: Math.max(...entries.map((e) => e.storageBufferCount)),
    maxBindGroups: 4,
    maxBufferSize,
    maxStorageBufferBindingSize: maxStorageBinding,
    maxUniformBufferBindingSize: FDTD_GPU_PARAMS_BYTES,
    maxComputeWorkgroupsPerDimension: Math.max(
      ...dispatch.flatMap((d) => d.workgroups),
    ),
    maxDynamicUniformBuffersPerPipelineLayout: 1,
    // 8x8x4 field kernels.
    maxComputeInvocationsPerWorkgroup: 256,
  };
}

/**
 * Request an adapter + device that satisfy the run's limits, or
 * throw a clear error naming what is missing. No fallback here.
 */
export async function acquireFdtdGpuDevice(
  gpu: GpuLike,
  descriptor: FDTDGpuDescriptor,
): Promise<GpuDeviceLike> {
  const required = computeFdtdGpuRequiredLimits(descriptor);
  let adapter: GpuAdapterLike | null;
  try {
    adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  } catch (error) {
    throw new FDTDGpuUnavailableError(
      `WebGPU adapter request failed (${error instanceof Error ? error.message : String(error)})`,
    );
  }
  if (!adapter) {
    throw new FDTDGpuUnavailableError(
      "WebGPU is present but no adapter is available (requestAdapter returned null); " +
        "the GPU may be blocklisted or disabled in this browser",
    );
  }
  for (const [limit, needed] of Object.entries(required)) {
    const available = adapter.limits[limit];
    if (available === undefined || available < needed) {
      throw new Error(
        `WebGPU adapter limit ${limit} is ${available ?? "unknown"}, but the FDTD solver needs ${needed}`,
      );
    }
  }
  const alignment = adapter.limits.minUniformBufferOffsetAlignment;
  if (alignment !== undefined && alignment > FDTD_GPU_FACE_SLOT_BYTES) {
    throw new Error(
      `WebGPU adapter limit minUniformBufferOffsetAlignment is ${alignment}, ` +
        `but the FDTD solver windows CPML faces at ${FDTD_GPU_FACE_SLOT_BYTES}-byte offsets`,
    );
  }
  try {
    return await adapter.requestDevice({ requiredLimits: { ...required } });
  } catch (error) {
    throw new Error(
      `WebGPU device request failed (${error instanceof Error ? error.message : String(error)})`,
    );
  }
}

// ---------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------

/**
 * Supplies initial buffer contents for one descriptor entry. Called
 * immediately before the matching writeBuffer, so the caller can
 * derive a fresh view over WASM memory each time (memory growth
 * detaches old views). Return f32 data for elem "f32", u8 data for
 * elem "u8" (PEC masks; the driver expands them to u32).
 */
export type FDTDGpuUploadSource = (entry: FDTDGpuDescriptorBuffer) => ArrayBufferView;

export interface FDTDGpuRunOptions {
  /** Steps per submitted chunk (progress/cancel granularity). */
  chunkSteps?: number;
  onProgress?: (stepsDone: number, stepsTotal: number) => void;
  isCancelled?: () => boolean;
  /**
   * Live snapshot: after a chunk, copy the record prefix written so
   * far (`stepsDone` rows of 4 f32) through the staging buffer and
   * hand it to this callback, which typically imports it into a
   * scratch Rust session for a provisional DFT. The GPU record
   * itself is only read, never disturbed, and the final readback
   * is unaffected. When a snapshot is taken for a chunk it
   * replaces that chunk's onProgress call (the callback is
   * responsible for reporting progress with the snapshot). Errors
   * thrown by the callback propagate; callers wanting best-effort
   * snapshots should catch inside the callback.
   */
  onSnapshot?: (record: Float32Array, stepsDone: number, stepsTotal: number) => void | Promise<void>;
  /**
   * Minimum milliseconds between snapshots (default 250, i.e. at
   * most ~4/s). The first completed chunk snapshots immediately.
   * Snapshot cost is one partial-record copy (≤16 B/step done;
   * 480 KB for the full 30k Snyder record) plus a map — small
   * next to a 64-step chunk, and the queue is already drained at
   * every chunk boundary for progress/cancel.
   */
  snapshotIntervalMs?: number;
  /** Clock for snapshot throttling (tests inject a fake). */
  now?: () => number;
}

function expandU8ToU32(view: ArrayBufferView, name: string, len: number): Uint32Array {
  if (!(view instanceof Uint8Array) || view.length !== len) {
    throw new Error(
      `FDTD GPU upload for ${name} must be a Uint8Array of ${len} elements`,
    );
  }
  const out = new Uint32Array(len);
  for (let i = 0; i < len; i++) out[i] = view[i] as number;
  return out;
}

function checkF32Upload(view: ArrayBufferView, name: string, len: number): Float32Array {
  if (!(view instanceof Float32Array) || view.length !== len) {
    throw new Error(
      `FDTD GPU upload for ${name} must be a Float32Array of ${len} elements`,
    );
  }
  return view;
}

function checkU32Upload(view: ArrayBufferView, name: string, len: number): Uint32Array {
  if (!(view instanceof Uint32Array) || view.length !== len) {
    throw new Error(
      `FDTD GPU upload for ${name} must be a Uint32Array of ${len} elements`,
    );
  }
  return view;
}

/** Result of a WebGPU run: probe record plus NTFF accumulators. */
export interface FDTDGpuRunResult {
  /** Probe record, 4 f32 per step. */
  record: Float32Array;
  /**
   * NTFF raw DFT sums (samples × 4 comps × re/im f32), present
   * only when the descriptor carried NTFF parameters.
   */
  ntffAcc?: Float32Array;
}

/**
 * Run the whole record on the GPU and return it (4 f32 per step).
 * Buffers are destroyed on every exit path; the device itself is
 * the caller's to destroy.
 */
export async function runFdtdWebGPU(
  device: GpuDeviceLike,
  descriptor: FDTDGpuDescriptor,
  uploadSource: FDTDGpuUploadSource,
  options: FDTDGpuRunOptions = {},
): Promise<FDTDGpuRunResult> {
  const chunkSteps = Math.max(1, Math.floor(options.chunkSteps ?? 64));
  const totalSteps = descriptor.total_steps;
  const bufferPlan = planFdtdGpuBuffers(descriptor);
  const entryPlans = planFdtdGpuEntries();
  const dispatchPlan = planFdtdGpuDispatch(descriptor);

  const lostError = device.lost.then((info) => {
    throw new FDTDGpuDeviceLostError(
      `WebGPU device lost during the FDTD run${info.message ? `: ${info.message}` : ""}` +
        `${info.reason ? ` (reason: ${info.reason})` : ""}`,
    );
  });
  // The race below surfaces the loss; this handler only keeps a loss
  // that lands after the run finished from going unhandled.
  lostError.catch(() => undefined);
  const raceLost = <T>(promise: Promise<T>): Promise<T> =>
    Promise.race([promise, lostError]);

  const buffers = new Map<string, GpuBufferLike>();
  const created: GpuBufferLike[] = [];
  const popValidationError = async (stage: string): Promise<void> => {
    if (!device.popErrorScope) return;
    const error = await device.popErrorScope();
    if (error) {
      throw new Error(`WebGPU validation error during FDTD ${stage}: ${error.message}`);
    }
  };

  try {
    device.pushErrorScope?.("validation");

    // Buffers. WebGPU zero-initializes new buffers, which is exactly
    // the initial state fields/psi/state/record/dummies need.
    for (const entry of bufferPlan.values()) {
      const buffer = device.createBuffer({
        label: `fdtd-${entry.name}`,
        size: entry.byteSize,
        usage: entry.usage,
      });
      buffers.set(entry.name, buffer);
      created.push(buffer);
    }

    // Uniforms.
    const paramsBuffer = buffers.get("p") as GpuBufferLike;
    device.queue.writeBuffer(paramsBuffer, 0, new Uint32Array(descriptor.params_words));
    if (descriptor.ntff) {
      const ntffParams = new ArrayBuffer(16);
      const view = new DataView(ntffParams);
      view.setUint32(0, descriptor.ntff.samples, true);
      view.setFloat32(4, descriptor.ntff.omega_dt, true);
      device.queue.writeBuffer(
        buffers.get("ntff_p") as GpuBufferLike,
        0,
        new Uint8Array(ntffParams),
      );
    }
    const faceBuffer = buffers.get("face") as GpuBufferLike;
    descriptor.faces.forEach((face, i) => {
      const words = new Uint32Array([
        face.axis, face.lo, face.npml, face.n1, face.n2,
        face.psi_base, face.coeff_base, 0,
      ]);
      device.queue.writeBuffer(faceBuffer, i * FDTD_GPU_FACE_SLOT_BYTES, words);
    });

    // Descriptor contents. The upload source is consulted per entry,
    // immediately before its writeBuffer.
    for (const entry of descriptor.buffers) {
      if (entry.zero_initial || entry.len === 0) continue;
      if (entry.name === "p" || entry.name === "face") continue; // uniforms above
      const buffer = buffers.get(entry.name) as GpuBufferLike;
      const view = uploadSource(entry);
      const data =
        entry.elem === "u8"
          ? expandU8ToU32(view, entry.name, entry.len)
          : entry.elem === "u32"
            ? checkU32Upload(view, entry.name, entry.len)
            : checkF32Upload(view, entry.name, entry.len);
      device.queue.writeBuffer(buffer, entry.offset_words * 4, data);
    }

    // Shader modules for the dispatched entries only (no damp).
    const modules = new Map<FDTDShaderModuleKey, GpuShaderModuleLike>();
    for (const plan of entryPlans) {
      if (modules.has(plan.module)) continue;
      const module = device.createShaderModule({
        label: `fdtd-${plan.module}`,
        code: FDTD_SHADERS[plan.module],
      });
      modules.set(plan.module, module);
      if (module.getCompilationInfo) {
        const info = await raceLost(module.getCompilationInfo());
        const errors = info.messages.filter((m) => m.type === "error");
        if (errors.length > 0) {
          throw new Error(
            `FDTD WGSL module ${plan.module} failed to compile: ` +
              errors
                .map((m) => `${m.lineNum ? `line ${m.lineNum}: ` : ""}${m.message}`)
                .join("; "),
          );
        }
      }
    }

    // Pipelines + bind groups, one set per entry point. Unused
    // intermediate groups get a shared empty layout so group indices
    // in the pipeline layout match the WGSL @group numbers.
    const emptyLayout = device.createBindGroupLayout({ label: "fdtd-empty", entries: [] });
    interface PreparedEntry {
      pipeline: GpuComputePipelineLike;
      bindGroups: Array<{ group: number; bindGroup: GpuBindGroupLike; dynamic: boolean }>;
    }
    const prepared = new Map<string, PreparedEntry>();
    for (const plan of entryPlans) {
      const layouts: GpuBindGroupLayoutLike[] = [];
      const bindGroups: PreparedEntry["bindGroups"] = [];
      for (const groupPlan of plan.groups) {
        const layout = device.createBindGroupLayout({
          label: `fdtd-${plan.entry}-g${groupPlan.group}`,
          entries: groupPlan.entries,
        });
        while (layouts.length < groupPlan.group) layouts.push(emptyLayout);
        layouts[groupPlan.group] = layout;
        bindGroups.push({
          group: groupPlan.group,
          dynamic: groupPlan.names.includes("face"),
          bindGroup: device.createBindGroup({
            label: `fdtd-${plan.entry}-g${groupPlan.group}`,
            layout,
            entries: groupPlan.names.map((name) => ({
              binding: (FDTD_SHADER_DECL[name] as { binding: number }).binding,
              resource:
                name === "face"
                  ? {
                      buffer: buffers.get(name) as GpuBufferLike,
                      offset: 0,
                      size: FDTD_GPU_FACE_WINDOW_BYTES,
                    }
                  : { buffer: buffers.get(name) as GpuBufferLike },
            })),
          }),
        });
      }
      prepared.set(plan.entry, {
        pipeline: device.createComputePipeline({
          layout: device.createPipelineLayout({ bindGroupLayouts: layouts }),
          compute: {
            module: modules.get(plan.module) as GpuShaderModuleLike,
            entryPoint: plan.entry,
          },
        }),
        bindGroups,
      });
    }
    await popValidationError("setup");

    // Staging buffer for record readback, created up front when
    // live snapshots are wanted so partial copies reuse it; the
    // final readback uses the same buffer either way.
    const recordPlan = bufferPlan.get("record") as FDTDGpuBufferPlanEntry;
    let staging: GpuBufferLike | undefined;
    let stagingMapped = false;
    const ensureStaging = (): GpuBufferLike => {
      if (!staging) {
        staging = device.createBuffer({
          label: "fdtd-record-staging",
          size: recordPlan.byteSize,
          usage: FDTD_GPU_BUFFER_USAGE.MAP_READ | FDTD_GPU_BUFFER_USAGE.COPY_DST,
        });
        created.push(staging);
      }
      return staging;
    };
    /** Copy the first `steps` record rows out through staging. */
    const readRecordPrefix = async (steps: number): Promise<Float32Array> => {
      const buffer = ensureStaging();
      const byteSize = steps * FDTD_GPU_RECORD_STRIDE * 4;
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(
        buffers.get("record") as GpuBufferLike,
        0,
        buffer,
        0,
        byteSize,
      );
      device.queue.submit([encoder.finish()]);
      await raceLost(device.queue.onSubmittedWorkDone());
      await raceLost(buffer.mapAsync(FDTD_GPU_MAP_MODE_READ));
      stagingMapped = true;
      try {
        return new Float32Array(buffer.getMappedRange().slice(0, byteSize));
      } finally {
        buffer.unmap();
        stagingMapped = false;
      }
    };
    if (options.onSnapshot) ensureStaging();

    // Chunked stepping: one encoder + compute pass per chunk.
    const snapshotIntervalMs = options.snapshotIntervalMs ?? 250;
    const now = options.now ?? (() => performance.now());
    let lastSnapshotAt = Number.NEGATIVE_INFINITY;
    let done = 0;
    options.onProgress?.(0, totalSteps);
    try {
      while (done < totalSteps) {
        if (options.isCancelled?.()) throw new FDTDGpuCancelledError();
        const stepsThisChunk = Math.min(chunkSteps, totalSteps - done);
        device.pushErrorScope?.("validation");
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        for (let step = 0; step < stepsThisChunk; step++) {
          for (const dispatch of dispatchPlan) {
            const entry = prepared.get(dispatch.entry) as PreparedEntry;
            pass.setPipeline(entry.pipeline);
            for (const { group, bindGroup, dynamic } of entry.bindGroups) {
              if (dynamic) {
                pass.setBindGroup(group, bindGroup, [
                  (dispatch.faceIndex ?? 0) * FDTD_GPU_FACE_SLOT_BYTES,
                ]);
              } else {
                pass.setBindGroup(group, bindGroup);
              }
            }
            pass.dispatchWorkgroups(...dispatch.workgroups);
          }
        }
        pass.end();
        device.queue.submit([encoder.finish()]);
        await raceLost(device.queue.onSubmittedWorkDone());
        await popValidationError(`stepping (steps ${done}..${done + stepsThisChunk})`);
        done += stepsThisChunk;
        if (
          options.onSnapshot &&
          done < totalSteps &&
          now() - lastSnapshotAt >= snapshotIntervalMs
        ) {
          lastSnapshotAt = now();
          const prefix = await readRecordPrefix(done);
          // The snapshot callback reports progress for this chunk
          // (see FDTDGpuRunOptions.onSnapshot).
          await options.onSnapshot(prefix, done, totalSteps);
        } else {
          options.onProgress?.(done, totalSteps);
        }
      }
      if (options.isCancelled?.()) throw new FDTDGpuCancelledError();

      // Read back the full record through the staging buffer.
      const record = await readRecordPrefix(totalSteps);
      if (record.length !== FDTD_GPU_RECORD_STRIDE * totalSteps) {
        throw new Error(
          `FDTD WebGPU record has ${record.length} f32, expected ${FDTD_GPU_RECORD_STRIDE * totalSteps}`,
        );
      }
      let ntffAcc: Float32Array | undefined;
      if (descriptor.ntff) {
        const accPlan = bufferPlan.get("ntff_acc") as FDTDGpuBufferPlanEntry;
        const accStaging = device.createBuffer({
          label: "fdtd-ntff-staging",
          size: accPlan.byteSize,
          usage: FDTD_GPU_BUFFER_USAGE.MAP_READ | FDTD_GPU_BUFFER_USAGE.COPY_DST,
        });
        created.push(accStaging);
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(
          buffers.get("ntff_acc") as GpuBufferLike,
          0,
          accStaging,
          0,
          accPlan.byteSize,
        );
        device.queue.submit([encoder.finish()]);
        await raceLost(device.queue.onSubmittedWorkDone());
        await raceLost(accStaging.mapAsync(FDTD_GPU_MAP_MODE_READ));
        try {
          ntffAcc = new Float32Array(accStaging.getMappedRange().slice(0));
        } finally {
          accStaging.unmap();
        }
        if (ntffAcc.length !== descriptor.ntff.samples * 8) {
          throw new Error(
            `FDTD WebGPU NTFF accumulators have ${ntffAcc.length} f32, expected ${descriptor.ntff.samples * 8}`,
          );
        }
      }
      return { record, ...(ntffAcc ? { ntffAcc } : {}) };
    } finally {
      if (staging && stagingMapped) {
        try {
          staging.unmap();
        } catch {
          // Best-effort; buffer destruction follows in the outer finally.
        }
      }
    }
  } finally {
    for (const buffer of created) {
      try {
        buffer.destroy();
      } catch {
        // Destruction is best-effort cleanup; never mask the run error.
      }
    }
  }
}
