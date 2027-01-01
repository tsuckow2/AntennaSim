/**
 * Device-class memory budgets (2027-01-01, Tom: "Raise the caps").
 *
 * Both solvers are wasm32 (4 GiB linear-memory ceiling); the old caps
 * were set for the weakest device: FEM threaded shared memory maxed
 * at 1 GiB (250k-tet budget), FDTD derivation capped at 16M cells.
 * Desktop Chrome can use far more, so budgets now scale with the
 * device class. Mobile keeps the old phone-fast limits.
 */

export interface DeviceInfo {
  /** navigator.hardwareConcurrency (logical cores). */
  hardwareConcurrency: number;
  /** navigator.deviceMemory in GiB, when exposed (Chromium only). */
  deviceMemoryGiB?: number;
  /** Mobile UA / coarse-pointer small-screen heuristic. */
  mobile: boolean;
}

export function detectDevice(): DeviceInfo {
  const nav = typeof navigator !== "undefined" ? navigator : undefined;
  const ua = nav?.userAgent ?? "";
  const mobileUa = /Android|iPhone|iPad|iPod|Mobile/i.test(ua);
  const coarseSmall =
    typeof matchMedia !== "undefined" &&
    matchMedia("(pointer: coarse)").matches &&
    Math.min(screen.width, screen.height) < 600;
  return {
    hardwareConcurrency: Math.max(1, nav?.hardwareConcurrency || 1),
    deviceMemoryGiB: (nav as { deviceMemory?: number } | undefined)?.deviceMemory,
    mobile: mobileUa || coarseSmall,
  };
}

/** Desktop-class: not mobile, and either >=8 GiB reported or >=4 cores. */
export function isDesktopClass(device: DeviceInfo): boolean {
  if (device.mobile) return false;
  if (device.deviceMemoryGiB !== undefined) return device.deviceMemoryGiB >= 4;
  return device.hardwareConcurrency >= 4;
}

export interface MemoryBudgets {
  /** FEM tet budget, threaded build. */
  femTetsThreaded: number;
  /** FEM tet budget, single-threaded classic build. */
  femTetsSingle: number;
  /** Shared-memory maximum (64 KiB pages) for the threaded FEM build. */
  femSharedMemoryMaxPages: number;
  /** FDTD derived-grid cell cap. */
  fdtdMaxCells: number;
}

/**
 * ~3.2 KB/tet measured. Desktop threaded: 600k tets ~= 1.9 GiB inside
 * a 3 GiB shared-memory maximum (49152 pages; wasm32 ceiling is
 * 65536). Desktop single-threaded grows toward 4 GiB: 700k ~= 2.2 GiB.
 * Mobile: previous caps unchanged (250k/500k, 1 GiB shared).
 * FDTD: 64M cells desktop (~4x; GPU buffer limits still gate the
 * WebGPU path, CPU WASM fields ~64 B/cell ~= 4 GiB at the cap, so the
 * CPU path may still OOM near it — the cap is a derivation bound,
 * not a guarantee), 16M mobile.
 */
export function memoryBudgets(device: DeviceInfo): MemoryBudgets {
  if (isDesktopClass(device)) {
    return {
      femTetsThreaded: 600_000,
      femTetsSingle: 700_000,
      femSharedMemoryMaxPages: 49_152,
      fdtdMaxCells: 64_000_000,
    };
  }
  return {
    femTetsThreaded: 250_000,
    femTetsSingle: 500_000,
    femSharedMemoryMaxPages: 16_384,
    fdtdMaxCells: 16_000_000,
  };
}
