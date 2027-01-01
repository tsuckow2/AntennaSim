/**
 * Example parametric scripts for the builder's example selector.
 *
 * Every script under `src/dsl/examples/` is listed here with a label
 * and a suggested sweep band (the band the FEM/FDTD controls switch
 * to when the example is loaded — the band belongs to the model, and
 * leaving e.g. the 908 MHz band in place for the Snyder patch would
 * sweep the wrong decade). Loading an example replaces the editor
 * source and re-runs it; editing afterwards makes the script
 * "custom" again (the selector derives that from source equality,
 * so no separate state can drift).
 */

import PATCH908_SRC from "../dsl/examples/patch_908_directional.js?raw";
import PATCH918_SRC from "../dsl/examples/patch_918_petg.js?raw";
import PATCH9185_FR4_SRC from "../dsl/examples/patch_9185_fr4.js?raw";
import PATCH9185_AIRGAP_SRC from "../dsl/examples/patch_9185_airgap.js?raw";
import SNYDER_SRC from "../dsl/examples/snyder_coax.js?raw";
import ANSOF_SRC from "../dsl/examples/ansof_probe_patch.js?raw";
import DGS58_SRC from "../dsl/examples/dgs58_patch.js?raw";
import DIPOLE_SRC from "../dsl/examples/dipole_fat_bar.js?raw";

export interface ExampleScript {
  id: string;
  label: string;
  source: string;
  /** Suggested sweep band in MHz, applied on load. */
  bandMhz: { start: number; stop: number };
  /**
   * Suggested FEM mesh size in metres, applied on load like the band.
   * Absent = the store default (15 mm). Set it when the default mesh
   * would be rejected by the browser preflight for this model, so the
   * example's first Run FEM is admitted instead of failing outright.
   */
  femMeshM?: number;
  /**
   * Suggested FDTD step count, applied on load like the band.
   * Absent = the store default (100k). Set it when the model's
   * graded dz makes dt so small that 100k steps is too short a
   * physical record for the ringdown to decay (live R/SWR then
   * move wildly and never converge within the run).
   */
  fdtdSteps?: number;
}

export const EXAMPLE_SCRIPTS: ExampleScript[] = [
  {
    id: "patch_908_directional",
    label: "908 MHz directional patch",
    source: PATCH908_SRC,
    bandMhz: { start: 880, stop: 936 },
  },
  {
    id: "patch_918_petg",
    label: "918 MHz PETG patch",
    source: PATCH918_SRC,
    bandMhz: { start: 880, stop: 960 },
  },
  {
    id: "patch_9185_fr4",
    label: "918.5 MHz patch — 1.6mm FR-4 (cheap PCB)",
    source: PATCH9185_FR4_SRC,
    bandMhz: { start: 880, stop: 960 },
  },
  {
    id: "patch_9185_airgap",
    label: "918.5 MHz patch — air-gapped carrier",
    source: PATCH9185_AIRGAP_SRC,
    bandMhz: { start: 850, stop: 990 },
    // 93 entities (scored trim tabs + bridges) put a ~530k-tet floor
    // under the tensor mesh however coarse the mesh size: 911,214 tets
    // at the 15 mm default (preflight-rejected on desktop, 600k cap),
    // 530,334 at 40 mm, 475,068 with the air grading parametric runs
    // now enable — admitted, though a point may take tens of minutes.
    femMeshM: 0.04,
    // Carrier/ground boards are 1.6 mm, so graded dz = 1.6/16 =
    // 0.1 mm sets dt ≈ 0.33 ps: the 100k-step default is only a
    // ~33 ns record against a ~12 ns ringdown amplitude tau
    // (Q≈35 at 918.5 MHz), ending at tail ~0.06 — R/SWR still
    // moving wildly at 100%. 250k steps ≈ 83 ns ≈ 7 tau.
    fdtdSteps: 250000,
  },
  {
    id: "snyder_coax",
    label: "Snyder patch — coax wave-port feed",
    source: SNYDER_SRC,
    bandMhz: { start: 1800, stop: 3000 },
  },
  {
    id: "ansof_probe_patch",
    label: "AN-SOF probe-fed patch — coax wave-port feed",
    source: ANSOF_SRC,
    bandMhz: { start: 2200, stop: 2600 },
  },
  {
    id: "dgs58_patch",
    label: "5.8 GHz DGS patch baseline — coax wave-port feed",
    source: DGS58_SRC,
    bandMhz: { start: 5400, stop: 6200 },
  },
  {
    id: "dipole_fat_bar",
    label: "Half-wave dipole — fat square-bar fixture",
    source: DIPOLE_SRC,
    bandMhz: { start: 2000, stop: 2800 },
  },
];

/** The example whose source matches exactly, or null for a custom script. */
export function exampleForSource(source: string): ExampleScript | null {
  return EXAMPLE_SCRIPTS.find((e) => e.source === source) ?? null;
}

/** The example with this id, or null. */
export function exampleById(id: string | null | undefined): ExampleScript | null {
  if (!id) return null;
  return EXAMPLE_SCRIPTS.find((e) => e.id === id) ?? null;
}

/**
 * Deep link: /parametric?example=<id> selects that example on load.
 * Unknown or missing ids return null (caller keeps the default script).
 */
export function exampleFromSearch(search: string): ExampleScript | null {
  return exampleById(new URLSearchParams(search).get("example"));
}

/** Search string linking to an example, preserving other params. */
export function searchForExample(search: string, id: string): string {
  const params = new URLSearchParams(search);
  params.set("example", id);
  return `?${params.toString()}`;
}
