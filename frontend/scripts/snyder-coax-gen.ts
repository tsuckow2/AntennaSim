/**
 * Coax wave-port model generator: calibration fixtures + Snyder patch.
 *
 * Modes (COAX_MODE env):
 *   fixture-matched — coax section only, wave port at the bottom,
 *     absorbing face at the top: a pure traveling wave must result.
 *   fixture-short — coax section capped with copper at z=0:
 *     Zin(z_ref) must equal j·Z0·tan(k_d · |z_ref|).
 *   snyder — the full Snyder patch with the coax feed (no lumped gap):
 *     pin continuous from the port plane to the patch, PTFE dielectric,
 *     outer-conductor frame meeting a holed ground sheet.
 *   snyder-graded — Snyder patch on the graded tile substrate (fine
 *     0.625 mm over the patch footprint, 1.25 mm ring, 2.5 mm outer).
 *   ansof — blind AN-SOF probe-fed patch (38×30 mm, εr 4.4, h 1.6 mm,
 *     finite 100×100 mm lossless substrate), same graded tiling and
 *     coax port as snyder-graded; see the branch comment for the
 *     frozen spec and the known feed-model delta.
 *   rana — blind Rana et al. 2023 patch (40×28.44 mm, εr 4.3, h 1.5 mm,
 *     finite 100×100 mm substrate, tanδ 0.025 INFERRED from CST's
 *     FR-4 (lossy) library — the paper does not state it), inset
 *     microstrip line (2.94 mm, 6 mm deep, 1.5 mm gaps) mapped to
 *     the coax probe at the feed point with the notch kept as
 *     3 sheets; see the branch comment for the frozen spec.
 *   monopole — frozen reference monopole (campaign 2026-11-01):
 *     quarter-wave element over a 250×250 mm square PEC ground,
 *     same coax wave port; see the branch comment for the frozen
 *     spec, the feed-model delta, and the finite-ground caveat.
 *   circ — frozen circular patch (campaign 2026-11-01, IJLEMR
 *     2022): radius 17.78 mm, FR-4 εr 4.3 h 1.5 mm tanδ 0.025,
 *     60×60 mm ground (ASSUMPTION — paper text never states it),
 *     coax probe at 5.85 mm from centre (inset-line feed mapped
 *     to coax, a recorded decision, not the paper's feed).
 *   patch58 — frozen 5.8 GHz no-DGS baseline (campaign 2026-11-01,
 *     Hasan & Rana, TELKOMNIKA 23(5) 2025): substrate 28×31.5×1.6
 *     mm, εr 4.3, tanδ 0.002 as published, patch 15.88×11.88 mm,
 *     full ground, inset microstrip line mapped to coax probe at
 *     the feed point; notch kept as 3 sheets. PATCH58_DEPTH_MM
 *     sets the ASSUMED notch depth (default 2.5; NOT published —
 *     Fy = gap + depth, gap derived, pin fixed at -11.31 mm).
 *   othman58 — frozen 5.8 GHz inset-fed patch (expansion Phase 2,
 *     Othman et al. 2014, AJBAS 8(4), pp. 604-611, MEASURED
 *     target): substrate 37.6×42.28×1.6 mm, εr 3.92 as printed,
 *     tanδ 0.02 ASSUMED (paper never states it), patch
 *     11.8×16.48 mm, full ground, inset 3.7617 mm deep, 0.81 mm
 *     slots, 3.359 mm feed line, pin at the notch top. Feed-line
 *     length 12.9 mm DERIVED (12.9 top margin + 11.8 patch +
 *     12.9 feed = 37.6); patch centred in x by that derivation
 *     and centred in y by ASSUMPTION (paper never dimensions
 *     lateral position). OTHMAN_TAND overrides tanδ for the
 *     sensitivity check (default 0.02).
 *   parthiban915 - frozen 915 MHz edge-fed patch (expansion Phase 2,
 *     Parthiban 2019, Int. J. on Smart Sensing and Intelligent
 *     Systems 12(1), DOI 10.21307/ijssis-2019-003, MEASURED
 *     target): patch L 100.45 x W 126.9 mm, HDPE substrate
 *     er 2.5, tanD 0.0005, h 6 mm, full ground (tinned steel
 *     sheet, PEC in the model), quarter-wave transformer strip
 *     7.08 x 60 mm centred on the patch's W edge, 50 ohm port at
 *     the strip's FAR end (SMA position - pin NOT at the patch).
 *     Board size is NOT stated in the paper: ground = substrate
 *     ~ 190 x 150 mm is an ASSUMPTION (patch + 60 mm strip +
 *     ~15 mm margins each end x patch + ~12 mm margins each
 *     side); PARTHIBAN_BOARD_MM overrides it for the REQUIRED
 *     +/-20 mm sensitivity check (e.g. "170x130", patch+strip
 *     kept centred with equal end margins). No simulation
 *     anywhere in the paper - every target is measured.
 *   textile24 — frozen 2.4 GHz textile patch #3 polyester
 *     (expansion Phase 2, Sankaralingam & Gupta 2010, PIER B
 *     22, pp. 53-71, DOI 10.2528/PIERB10032705, MEASURED
 *     target): patch L 47.9 (resonant, generator x) x W 55.43
 *     mm, copper 0.1 mm; substrate/ground 120x120 mm,
 *     polyester er 1.44, tanD 0.01, h 2.85 mm; ground copper
 *     0.5 mm (both metals PEC sheets in the model); coax probe
 *     inner Ø 1.3 mm, outer Ø 4.1 mm, 50 ohm. Probe position
 *     SOLVED (R1, Balanis cos^2 law, Rin(edge) 227.3 ohms):
 *     probeX = -7.44 mm from patch centre along L (toward the
 *     -x edge; +/- edge is a mirror, physics-identical). Do NOT
 *     re-tune: sensitivity 6.75-8.42 mm (Rin(edge) +/-20%) is
 *     recorded in the freeze. Flat no-superstrate case (§4)
 *     ONLY. Feed-model delta: our 1.3 mm square pin matches the
 *     paper's 1.3 mm inner conductor; outer is round Ø 4.1 mm
 *     vs our square PTFE/frame (2.2/3.2 mm half-widths) — small,
 *     record with any result. S11min is PARTLY FITTED (offset
 *     solved for the paper's 50 ohm design intent, not
 *     measured); f0 and BW remain genuine predictions.
 *
 * Writes packed native point requests + manifest.json under
 * ~/workspace/coax_models/<mode>/ (persistent; /tmp is wiped).
 *
 * Usage:
 *   npx esbuild scripts/snyder-coax-gen.ts --bundle --platform=node \
 *     --format=cjs --outfile=/tmp/coax-gen.cjs && COAX_MODE=snyder node /tmp/coax-gen.cjs
 */
import * as fs from "node:fs";
import * as path from "node:path";
import type { ModelIR } from "../src/dsl/model-ir";
import { buildFEMMesh, FEM_ATTR_PORT_NEGATIVE, FEM_ATTR_PORT_POSITIVE } from "../src/engine/mesh";
import { packHcurlPointRequest } from "../src/engine/wasm/hcurl-abi";

const MODE = process.env.COAX_MODE ?? "fixture-matched";
// Coax cross-section (square), meters.
const HALF_PIN = 0.00065; // 1.3 mm square pin (matches the Snyder probe)
// Mini-coax diagnostic (campaign 2026-10-31): COAX_HALF_DIEL_MM /
// COAX_HALF_OUTER_MM override the PTFE/frame half-widths, but ONLY in
// the snyder-graded branch (applied at the top of that branch) — a
// global constant change would silently alter the AN-SOF blind model
// and the fixtures, which share coaxEntities. Defaults reproduce the
// original mesh exactly.
let HALF_DIEL = 0.0022; // PTFE outer half-width
let HALF_OUTER = 0.0032; // outer-conductor frame outer half-width
const COAX_L = 0.006; // port plane at z = -COAX_L
const EPS_PTFE = 2.1;
// Snyder geometry (design values, as in snyder-layer-sweep.ts).
const H = 0.001575;
const G = 0.1016;
const L = 0.0282084;
const W = 0.0375789;
const FEED_FROM_EDGE = 0.0075658;
const probeX = -L / 2 + FEED_FROM_EDGE;
const subHalf = G / 2;
const MESH_M = 0.005;
// Radiation-boundary padding (air-box inset) in mm, default 30 mm
// (0.24 λ0 at 2.4 GHz). Campaign 2026-10-30 domain-truncation
// diagnostic: COAX_PADDING_MM=60 doubles it at fixed mesh hints to
// test whether the first-order Silver-Müller boundary at 30 mm
// shifts the resonance. Default regenerates the original mesh exactly.
const PADDING_MM = parseFloat(process.env.COAX_PADDING_MM ?? "30");
const PADDING_M = PADDING_MM / 1000;
const PAD_SUFFIX = PADDING_MM === 30 ? "" : `_pad${PADDING_MM}`;
// Far-field request (campaign 2026-11-07, Rana far-field point):
// COAX_FAR_FIELD=1 adds the Stratton-Chu transform to the packed
// metadata (see pack()); the _ff suffix keeps those .req files in a
// separate dir so the solved non-FF reqs are never overwritten.
const FF_SUFFIX = process.env.COAX_FAR_FIELD === "1" ? "_ff" : "";

type Ent = ModelIR["entities"][number];
type Hint = NonNullable<ModelIR["meshHints"]>[number];

function splitAround(
  prefix: string,
  cx: number,
  innerHalf: number,
  outerHalf: number,
  zCenter: number,
  zSize: number,
  material: string,
): Ent[] {
  // Four boxes tiling [-outerHalf, +outerHalf]^2 around a square hole of
  // half-width innerHalf centered on (cx, 0), all at the given z span.
  const mk = (id: string, center: [number, number, number], size: [number, number, number]): Ent => ({
    id,
    kind: "box",
    center,
    size,
    material,
  });
  const mid = (innerHalf + outerHalf) / 2;
  return [
    mk(`${prefix}_l`, [cx - mid, 0, zCenter], [outerHalf - innerHalf, outerHalf * 2, zSize]),
    mk(`${prefix}_r`, [cx + mid, 0, zCenter], [outerHalf - innerHalf, outerHalf * 2, zSize]),
    mk(`${prefix}_f`, [cx, -mid, zCenter], [innerHalf * 2, outerHalf - innerHalf, zSize]),
    mk(`${prefix}_b`, [cx, mid, zCenter], [innerHalf * 2, outerHalf - innerHalf, zSize]),
  ];
}

function coaxEntities(cx: number, zTop: number, withCap: boolean): Ent[] {
  const ents: Ent[] = [];
  // Pin: one copper box from the port plane to zTop.
  ents.push({
    id: "probe",
    kind: "box",
    center: [cx, 0, (zTop - COAX_L) / 2],
    size: [HALF_PIN * 2, HALF_PIN * 2, zTop + COAX_L],
    material: "copper",
  });
  // PTFE annulus around the pin, z in [-L, 0].
  ents.push(...splitAround("ptfe", cx, HALF_PIN, HALF_DIEL, -COAX_L / 2, COAX_L, "ptfe"));
  // Outer-conductor frame, z in [-L, 0].
  ents.push(...splitAround("frame", cx, HALF_DIEL, HALF_OUTER, -COAX_L / 2, COAX_L, "copper"));
  if (withCap) {
    ents.push({
      id: "cap",
      kind: "box",
      center: [cx, 0, 0.001],
      size: [HALF_OUTER * 2, HALF_OUTER * 2, 0.002],
      material: "copper",
    });
  }
  return ents;
}

// Graded third-point substrate tiling (campaign 2026-10-29, frozen 2026-10-30):
// tensor-product mesher: a hint controls an axis interval only when its box
// spans the interval, so per-tile hints give fine planes over the patch
// footprint, a 1.25 mm ring, and 2.5 mm outer substrate. Centre tile is
// split into 4 boxes around the pin hole (same pattern as the uniform
// generator). Air stays 5 mm. Z PLANES ARE GLOBAL (tensor grid): the
// substrate interval's plane count is set by the FINEST spanning hint,
// which at default is the 1 mm pin hint -> ceil(H/1 mm) = 2 intervals,
// NOT 1 layer as an earlier campaign note claimed (proven 2026-10-30:
// a pin-hint-z probe changed tets 1,334,160 -> 2,067,948 while a
// substrate-hint-only change was a no-op). SNYDER_Z_LAYERS=N caps
// every z hint at H/N, giving N substrate intervals; default 1
// reproduces the original mesh exactly.
// Parameterized so the AN-SOF blind model (campaign 2026-10-30) reuses the
// same tiling with its own footprint/substrate/probe values.
interface GradedParams {
  subHalf: number;
  patchHalfX: number;
  patchHalfY: number;
  probeX: number;
  h: number;
  material: string;
  // Ring edge half-width (default 25 mm): the tiling edges are
  // [-subHalf, -ring, -patchHalf, patchHalf, ring, subHalf], so
  // ring MUST exceed both patch half-dims. Textile24's patch
  // half-Y is 27.715 mm > 25 mm, so it passes ringHalf 35 mm;
  // every earlier branch keeps the 25 mm default exactly.
  ringHalf?: number;
  // Centre-tile lateral hint in mm (default 0.625, the AN-SOF /
  // Snyder-graded value). Textile24 passes 1.25: its patch is
  // 48x55 mm (vs AN-SOF 30x38), so the 0.625 mm centre hint
  // cost 2.33M tets / ~2.7M DOF — above the brief's 1-2M DOF
  // target. 1.25 mm still gives 38 cells across the 47.9 mm
  // resonant length (AN-SOF had 48 across 30 mm) and the
  // fringing scale here is h = 2.85 mm, so 1.25 mm is ~h/2.3.
  centerHintMm?: number;
  // Through-thickness layers: z hint = h / zLayers (default 1, i.e. the
  // original single-layer substrate). Campaign 2026-10-30 z-refinement
  // diagnostic: zLayers=2 tests whether the single layer is the
  // systematic behind the consistent ~-6% cavity-formula bias.
  zLayers?: number;
}

function gradedSubstrateEntities(p: GradedParams): { ents: Ent[]; hints: Hint[] } {
  const ring = p.ringHalf ?? 25 / 1000;
  if (!(ring > p.patchHalfX && ring > p.patchHalfY && ring < p.subHalf)) {
    throw new Error(`graded tiling: ring ${ring} must satisfy patchHalfX=${p.patchHalfX} patchHalfY=${p.patchHalfY} < ring < subHalf=${p.subHalf}`);
  }
  const X_EDGES = [-p.subHalf, -ring, -p.patchHalfX, p.patchHalfX, ring, p.subHalf];
  const centerHint = p.centerHintMm ?? 0.625;
  const X_HINTS = [2.5, 1.25, centerHint, 1.25, 2.5];
  const Y_EDGES = [-p.subHalf, -ring, -p.patchHalfY, p.patchHalfY, ring, p.subHalf];
  const Y_HINTS = [2.5, 1.25, centerHint, 1.25, 2.5];
  const ents: Ent[] = [];
  const hints: Hint[] = [];
  const zHint = p.h / (p.zLayers ?? 1);
  const cx = p.probeX;
  for (let ix = 0; ix < 5; ix++) {
    for (let iy = 0; iy < 5; iy++) {
      const x0 = X_EDGES[ix]!;
      const x1 = X_EDGES[ix + 1]!;
      const y0 = Y_EDGES[iy]!;
      const y1 = Y_EDGES[iy + 1]!;
      const hx = X_HINTS[ix]! / 1000;
      const hy = Y_HINTS[iy]! / 1000;
      const id = `sub_${ix}_${iy}`;
      if (ix === 2 && iy === 2) {
        // Centre tile: split around the pin hole.
        const mk = (suffix: string, center: [number, number, number], size: [number, number, number]): Ent => ({
          id: `${id}_${suffix}`,
          kind: "box",
          center,
          size,
          material: p.material,
        });
        const midX = (x0 + cx - HALF_PIN) / 2;
        const midXR = (cx + HALF_PIN + x1) / 2;
        ents.push(
          mk("l", [midX, (y0 + y1) / 2, p.h / 2], [cx - HALF_PIN - x0, y1 - y0, p.h]),
          mk("r", [midXR, (y0 + y1) / 2, p.h / 2], [x1 - cx - HALF_PIN, y1 - y0, p.h]),
          mk("f", [cx, (y0 - HALF_PIN) / 2, p.h / 2], [HALF_PIN * 2, -HALF_PIN - y0, p.h]),
          mk("b", [cx, (HALF_PIN + y1) / 2, p.h / 2], [HALF_PIN * 2, y1 - HALF_PIN, p.h]),
        );
        for (const s of ["l", "r", "f", "b"]) {
          hints.push({ region: `${id}_${s}`, max_size_m: MESH_M, max_size_by_axis_m: { x: hx, y: hy, z: zHint } });
        }
      } else {
        ents.push({
          id,
          kind: "box",
          center: [(x0 + x1) / 2, (y0 + y1) / 2, p.h / 2],
          size: [x1 - x0, y1 - y0, p.h],
          material: p.material,
        });
        hints.push({ region: id, max_size_m: MESH_M, max_size_by_axis_m: { x: hx, y: hy, z: zHint } });
      }
    }
  }
  return { ents, hints };
}

// Thirds Rule (campaign 2026-11-21, FEM round 3): split substrate boxes
// at offset positions around each patch edge so the mesher places grid
// planes Δ/3 inside the metal and 2Δ/3 outside (Δ = centre-tile fine
// spacing). The patch sheetRect stays exact — only the neighbouring
// planes move; the FDTD failure mode (centre-voxelization lengthening
// the sheet by 2Δ/3) has no FEM counterpart. Each split piece inherits
// its parent's hint under a suffixed region id; pieces are boxes only
// (the graded substrate tiling), never coax boxes or sheets.
function splitBoxesAt(
  ents: Ent[],
  hints: Hint[],
  xSplits: number[],
  ySplits: number[],
): { ents: Ent[]; hints: Hint[] } {
  const EPS = 1e-9;
  const hintByRegion = new Map(hints.map((h) => [h.region, h]));
  const outEnts: Ent[] = [];
  const outHints: Hint[] = [];
  const splitAxis = (
    box: Extract<Ent, { kind: "box" }>,
    axis: 0 | 1,
    positions: number[],
  ): Extract<Ent, { kind: "box" }>[] => {
    let pieces = [box];
    for (const p of positions) {
      const next: Extract<Ent, { kind: "box" }>[] = [];
      for (const pc of pieces) {
        const lo = pc.center[axis]! - pc.size[axis]! / 2;
        const hi = pc.center[axis]! + pc.size[axis]! / 2;
        if (!(p > lo + EPS && p < hi - EPS)) {
          next.push(pc);
          continue;
        }
        const mk = (
          c: [number, number, number],
          s: [number, number, number],
        ): Extract<Ent, { kind: "box" }> => ({
          id: pc.id,
          kind: "box",
          center: c,
          size: s,
          material: pc.material,
        });
        const cLo = [...pc.center] as [number, number, number];
        const sLo = [...pc.size] as [number, number, number];
        const cHi = [...pc.center] as [number, number, number];
        const sHi = [...pc.size] as [number, number, number];
        cLo[axis] = (lo + p) / 2;
        sLo[axis] = p - lo;
        cHi[axis] = (p + hi) / 2;
        sHi[axis] = hi - p;
        next.push(mk(cLo, sLo), mk(cHi, sHi));
      }
      pieces = next;
    }
    return pieces;
  };
  for (const ent of ents) {
    if (ent.kind !== "box") {
      outEnts.push(ent);
      continue;
    }
    let pieces = splitAxis(ent, 0, xSplits);
    pieces = pieces.flatMap((pc) => splitAxis(pc, 1, ySplits));
    const parentHint = hintByRegion.get(ent.id);
    pieces.forEach((pc, i) => {
      const id = pieces.length === 1 ? pc.id : `${pc.id}_t${i}`;
      outEnts.push({ ...pc, id });
      if (parentHint) outHints.push({ ...parentHint, region: id });
    });
  }
  return { ents: outEnts, hints: outHints };
}

// Snyder graded params (identical to the previous hardcoded tiling).
const SNYDER_GRADED: GradedParams = {
  subHalf,
  patchHalfX: L / 2,
  patchHalfY: W / 2,
  probeX,
  h: H,
  material: "fr4",
};

function coaxHints(): Hint[] {
  const hints: Hint[] = [];
  const fine = { x: 0.0005, y: 0.0005, z: 0.001 };
  hints.push({ region: "probe", max_size_m: MESH_M, max_size_by_axis_m: fine });
  for (const p of ["ptfe_l", "ptfe_r", "ptfe_f", "ptfe_b"]) {
    hints.push({ region: p, max_size_m: MESH_M, max_size_by_axis_m: fine });
  }
  for (const p of ["frame_l", "frame_r", "frame_f", "frame_b"]) {
    hints.push({ region: p, max_size_m: MESH_M, max_size_by_axis_m: { x: 0.001, y: 0.001, z: 0.0015 } });
  }
  return hints;
}

function excludeBelow(cx: number): number[] {
  return [cx - HALF_OUTER, -HALF_OUTER, -PADDING_M - 0.002, cx + HALF_OUTER, HALF_OUTER, -COAX_L];
}
function excludeAbove(cx: number): number[] {
  return [cx - HALF_OUTER, -HALF_OUTER, 0, cx + HALF_OUTER, HALF_OUTER, PADDING_M + 0.002];
}

function pack(
  ir: ModelIR,
  freqsMHz: number[],
  metadata: Record<string, unknown>,
  outDir: string,
  cx: number,
) {
  const mesh = buildFEMMesh(ir, MESH_M, undefined);
  const tets = mesh.tetrahedra.length / 4;
  console.log(
    `${MODE}: tets=${tets} nodes=${mesh.statistics.nodes} warnings=${mesh.warnings.length}`,
  );
  for (const w of mesh.warnings) console.log(`  warn: ${w}`);
  // Dummy port facets for the packer (the coax path never reads them):
  // positive = pin bottom face facets, negative = frame bottom facets,
  // both in the port plane.
  const pos: number[] = [];
  const neg: number[] = [];
  const nf = mesh.boundaryFacets.length / 3;
  for (let f = 0; f < nf; f++) {
    let cz = 0;
    let cxm = 0;
    let cym = 0;
    for (let k = 0; k < 3; k++) {
      const v = mesh.boundaryFacets[f * 3 + k]!;
      cxm += mesh.vertices[v * 3]! / 3;
      cym += mesh.vertices[v * 3 + 1]! / 3;
      cz += mesh.vertices[v * 3 + 2]! / 3;
    }
    if (Math.abs(cz + COAX_L) > 1e-9) continue;
    const cheb = Math.max(Math.abs(cxm - cx), Math.abs(cym));
    if (cheb <= HALF_PIN + 1e-9) pos.push(f);
    else if (cheb >= HALF_DIEL - 1e-9 && cheb <= HALF_OUTER + 1e-9) neg.push(f);
  }
  console.log(`dummy port facets: ${pos.length}+${neg.length}`);
  if (pos.length === 0 || neg.length === 0) throw new Error("dummy port facet selection failed");
  const portAttr = new Uint32Array(pos.length + neg.length);
  portAttr.fill(FEM_ATTR_PORT_POSITIVE, 0, pos.length);
  portAttr.fill(FEM_ATTR_PORT_NEGATIVE, pos.length);
  fs.mkdirSync(outDir, { recursive: true });
  // COAX_FAR_FIELD=1 requests the Stratton-Chu far-field transform in the
  // packed metadata (read by coax_ams.rs, mirroring solve_point). Default
  // off, so existing .req files regenerate byte-identically.
  const effMeta: Record<string, unknown> = {
    ...(process.env.COAX_FAR_FIELD === "1"
      ? { far_field: { theta_step_deg: 5, phi_step_deg: 5 } }
      : {}),
    ...metadata,
  };
  for (const mhz of freqsMHz) {
    const req = packHcurlPointRequest({
      frequencyHz: mhz * 1e6,
      vertices: mesh.vertices,
      tets: mesh.tetrahedra,
      tetRegion: mesh.tetRegions,
      boundaryFacets: mesh.boundaryFacets,
      boundaryAttr: mesh.boundaryAttributes,
      portPosFacets: new Uint32Array(pos),
      portNegFacets: new Uint32Array(neg),
      portAttr,
      materialTable: mesh.materialTable,
      metadataJson: JSON.stringify({
        mesh_artifact_version: 1,
        model_ir_version: 1,
        reference_impedance_ohms: 50,
        points_total: 1,
        point_index: 0,
        solver_formulation: "real_block_complex",
        absorbing_boundary: "silver_muller_first_order",
        ...effMeta,
      }),
    });
    fs.writeFileSync(path.join(outDir, `${mhz}.req`), req);
  }
  fs.writeFileSync(
    path.join(outDir, "manifest.json"),
    JSON.stringify({ mode: MODE, tets, nodes: mesh.statistics.nodes, metadata: effMeta }, null, 2),
  );
  console.log("wrote", outDir);
}

const outBase = `${process.env.HOME}/workspace/coax_models`;

if (MODE === "fixture-matched" || MODE === "fixture-short") {
  const short = MODE === "fixture-short";
  const ir: ModelIR = {
    version: 1,
    paramSchemaVersion: 1,
    materials: [
      { name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 },
      { name: "ptfe", epsilon_r: EPS_PTFE, mu_r: 1 },
    ],
    entities: coaxEntities(0, 0, short),
    ports: [],
    boundaries: [{ kind: "radiation", padding_m: PADDING_M }],
    meshHints: coaxHints(),
  };
  const metadata: Record<string, unknown> = {
    coax_port: {
      center: [0, 0],
      z_port: -COAX_L,
      z_ref: -0.00025,
      half_pin: HALF_PIN,
      half_diel: HALF_DIEL,
      eps_diel: EPS_PTFE,
      ...(short ? {} : { z_port_top: 0 }),
    },
    exclude_boxes: short
      ? [excludeBelow(0)]
      : [excludeBelow(0), excludeAbove(0)],
  };
  pack(ir, [2440], metadata, path.join(outBase, MODE), 0);
} else if (MODE === "snyder" || MODE === "snyder-graded") {
  // Mini-coax override, snyder-graded only (see HALF_DIEL note above):
  // diel 1.2 / outer 1.6 mm shrinks the dielectric window in the
  // ground plane from 4.4 mm square (19.4 mm²) to 2.4 mm square
  // (5.8 mm²), vs AN-SOF's 1 mm round hole (0.79 mm²). The window
  // cannot go below pin size (1.69 mm²), so a null result bounds
  // but does not fully exonerate the window.
  let mcSuffix = "";
  if (MODE === "snyder-graded") {
    const dMm = process.env.COAX_HALF_DIEL_MM;
    const oMm = process.env.COAX_HALF_OUTER_MM;
    if (dMm !== undefined || oMm !== undefined) {
      if (dMm === undefined || oMm === undefined) throw new Error("mini-coax needs both COAX_HALF_DIEL_MM and COAX_HALF_OUTER_MM");
      HALF_DIEL = parseFloat(dMm) / 1000;
      HALF_OUTER = parseFloat(oMm) / 1000;
      if (!(HALF_PIN < HALF_DIEL && HALF_DIEL < HALF_OUTER)) throw new Error(`invalid mini-coax half-widths pin=${HALF_PIN} diel=${HALF_DIEL} outer=${HALF_OUTER}`);
      mcSuffix = `_mc${dMm.replace(".", "p")}_${oMm.replace(".", "p")}`;
      console.log(`mini-coax: half_diel=${HALF_DIEL} m half_outer=${HALF_OUTER} m window=${(HALF_DIEL * 2 * 1000).toFixed(1)} mm square`);
    }
  }
  const ER = parseFloat(process.env.SNYDER_ER ?? "4.4");
  const XY_MM = parseFloat(process.env.SNYDER_XY_HINT_MM ?? "2.5");
  const LAYERS = parseInt(process.env.SNYDER_LAYERS ?? "1", 10);
  const zSize = H / LAYERS;
  const graded = MODE === "snyder-graded";
  const zLayers = graded ? parseInt(process.env.SNYDER_Z_LAYERS ?? "1", 10) : 1;
  const gradedSub = graded ? gradedSubstrateEntities({ ...SNYDER_GRADED, zLayers }) : null;
  // Thirds Rule (campaign 2026-11-21, FEM round 3): SNYDER_THIRDS=1 splits
  // the graded substrate boxes at Δ/3 inside / 2Δ/3 outside each patch
  // edge (Δ = 0.625 mm centre-tile fine spacing). SNYDER_THIRDS=mirror
  // (§7.1 ratio-isolation control, round-3 doc §8) swaps the assignment:
  // 2Δ/3 inside / Δ/3 outside — same cell widths, ratio direction flipped.
  // Patch sheet exact in both.
  const THIRDS = process.env.SNYDER_THIRDS === "1" || process.env.SNYDER_THIRDS === "mirror";
  const MIRROR = process.env.SNYDER_THIRDS === "mirror";
  let thirdsSuffix = "";
  let thirdsMeta: Record<string, unknown> | undefined;
  if (graded && THIRDS) {
    const DELTA = 0.000625; // centre-tile fine spacing, m
    const t1 = MIRROR ? (2 * DELTA) / 3 : DELTA / 3; // inner (metal-side) width
    const t2 = MIRROR ? DELTA / 3 : (2 * DELTA) / 3; // outer (air-side) width
    const xSplits = [-L / 2 - t2, -L / 2 + t1, L / 2 - t1, L / 2 + t2];
    const ySplits = [-W / 2 - t2, -W / 2 + t1, W / 2 - t1, W / 2 + t2];
    const split = splitBoxesAt(gradedSub!.ents, gradedSub!.hints, xSplits, ySplits);
    gradedSub!.ents = split.ents;
    gradedSub!.hints = split.hints;
    thirdsSuffix = MIRROR ? "_thirds_mirror" : "_thirds";
    thirdsMeta = {
      delta_mm: DELTA * 1000,
      mirrored: MIRROR,
      inner_mm: t1 * 1000,
      outer_mm: t2 * 1000,
      x_splits_mm: xSplits.map((v) => v * 1000),
      y_splits_mm: ySplits.map((v) => v * 1000),
    };
    console.log(
      `thirds rule: Δ=${(DELTA * 1000).toFixed(4)} mm, ` +
        `x splits at ${xSplits.map((v) => (v * 1000).toFixed(4)).join(", ")} mm, ` +
        `y splits at ${ySplits.map((v) => (v * 1000).toFixed(4)).join(", ")} mm`,
    );
  }
  // Edge-strip refinement (campaign 2026-11-22, FEM round 10, D1):
  // SNYDER_EDGE_STRIP=1 splits the graded substrate boxes at ±1.0 mm
  // around each patch edge and gives the strip pieces a fine x/y hint
  // (Δ/3 = 0.2083 mm, the thirds density). z is already global-fine
  // via SNYDER_Z_LAYERS / COAX_AIR_Z_MM — z planes cannot localize
  // (tensor grid), so D1's z is the combined mesh's z and the D1
  // baseline is the z-pair mesh (L5×az2.0), not L1. The patch sheet
  // stays exact; the pin-hole centre-tile split is unchanged.
  // NOTE (tensor min-rule, mesh.ts): the spacing in a band is the MIN
  // over all boxes spanning it, so a band is refined across the full
  // cross-section, not just the patch's y-range — the strip is a pair
  // of full-width bands per axis. A piece in an x-strip band gets the
  // fine x hint only (y keeps the parent hint), and vice versa for
  // y-bands; corner pieces get both.
  // ROUND 15 (2026-11-23, corner-vs-edge split, §8b): SNYDER_EDGE_STRIP_MODE
  // selects WHICH band pieces carry the fine hint — full (default,
  // current behaviour), corner (only pieces in BOTH an x-band and a
  // y-band), edge (only pieces in EXACTLY ONE band), xonly (only
  // x-band pieces get fine x), yonly (only y-band pieces get fine y).
  // PREDICTION from the min-rule (mesh.ts L505-541: planes are GLOBAL
  // per axis; `required` is the min over ALL boxes spanning an
  // interval): corner-only and edge-only CANNOT produce a mesh
  // distinct from full — a corner piece carrying a fine x hint sets
  // the fine spacing for its whole x-band interval, and a straight-
  // edge piece does the same. The mode exists so that prediction can
  // be checked empirically (md5 against the D4 req).
  // CORRECTION (2026-11-24, Test B verdict): the hint modes do NOT
  // isolate edges. The split below runs UNCONDITIONALLY, so the strip
  // bands (pieces + planes) exist on all four edges in EVERY hint
  // mode; the mode only assigns the fine hint, which at these widths
  // controls only the midpoints (one extra subdivision at hint
  // 0.2083; mesh-inert at 0.3125 — all modes ≡ D4). Test B measured
  // the midpoint split (x +0.99 vs y +0.24 MHz), not the edge split.
  // The geometric modes gxonly/gyonly (below) skip the other axis'
  // splits ENTIRELY — no pieces, no planes on that axis — and are
  // the true edge isolators (Test B2). Unset mode reproduces the
  // current behaviour exactly.
  const EDGE_STRIP = process.env.SNYDER_EDGE_STRIP === "1";
  let edgeStripSuffix = "";
  let edgeStripMeta: Record<string, unknown> | undefined;
  if (graded && EDGE_STRIP) {
    // Width/hint overridable for the D1 re-scope (round 10 amendment
    // A2): SNYDER_EDGE_STRIP_MM (default 1.0) and
    // SNYDER_EDGE_STRIP_HINT_MM (default 0.2083, the thirds density).
    const STRIP = (parseFloat(process.env.SNYDER_EDGE_STRIP_MM ?? "1.0") || 1.0) / 1000;
    const STRIP_HINT = (parseFloat(process.env.SNYDER_EDGE_STRIP_HINT_MM ?? "0.20833333333333334") || 0.20833333333333334) / 1000;
    const xSplits = [-L / 2 - STRIP, -L / 2 + STRIP, L / 2 - STRIP, L / 2 + STRIP];
    const ySplits = [-W / 2 - STRIP, -W / 2 + STRIP, W / 2 - STRIP, W / 2 + STRIP];
    // Geometric modes (Test B2, 2026-11-24): skip the other axis'
    // splits entirely, so its bands and planes do not exist. Hint
    // modes (xonly/yonly) cannot do this — the split above is
    // unconditional and only the hint assignment varies.
    const STRIP_MODE_PRE = process.env.SNYDER_EDGE_STRIP_MODE ?? "full";
    const xSplitsEff = STRIP_MODE_PRE === "gyonly" ? [] : xSplits;
    const ySplitsEff = STRIP_MODE_PRE === "gxonly" ? [] : ySplits;
    const split = splitBoxesAt(gradedSub!.ents, gradedSub!.hints, xSplitsEff, ySplitsEff);
    gradedSub!.ents = split.ents;
    const xBands: [number, number][] =
      STRIP_MODE_PRE === "gyonly"
        ? []
        : [
            [-L / 2 - STRIP, -L / 2 + STRIP],
            [L / 2 - STRIP, L / 2 + STRIP],
          ];
    const yBands: [number, number][] =
      STRIP_MODE_PRE === "gxonly"
        ? []
        : [
            [-W / 2 - STRIP, -W / 2 + STRIP],
            [W / 2 - STRIP, W / 2 + STRIP],
          ];
    const inBand = (lo: number, hi: number, b: [number, number]) =>
      lo >= b[0] - 1e-9 && hi <= b[1] + 1e-9;
    const hintByRegion = new Map(split.hints.map((h) => [h.region, h]));
    // Round 15 strip mode (see block comment above): which band pieces
    // carry the fine hint. Default (unset) = full = current behaviour.
    const STRIP_MODE = STRIP_MODE_PRE;
    if (!["full", "corner", "edge", "xonly", "yonly", "gxonly", "gyonly"].includes(STRIP_MODE)) {
      throw new Error(`invalid SNYDER_EDGE_STRIP_MODE=${STRIP_MODE} (want full|corner|edge|xonly|yonly|gxonly|gyonly)`);
    }
    let nFineX = 0;
    let nFineY = 0;
    let nFineBoth = 0;
    for (const ent of split.ents) {
      if (ent.kind !== "box") continue;
      const x0 = ent.center[0]! - ent.size[0]! / 2;
      const x1 = ent.center[0]! + ent.size[0]! / 2;
      const y0 = ent.center[1]! - ent.size[1]! / 2;
      const y1 = ent.center[1]! + ent.size[1]! / 2;
      const inX = xBands.some((b) => inBand(x0, x1, b));
      const inY = yBands.some((b) => inBand(y0, y1, b));
      if (!inX && !inY) continue;
      // Per-mode fine-hint selection. full: as before. corner: both
      // bands only. edge: exactly one band. xonly/yonly: one axis only
      // (hint assignment; the bands still exist on both axes).
      // gxonly/gyonly: geometric — the other axis has no bands at all
      // (empty split list above), so the hint selection is the same
      // as xonly/yonly.
      const fineX =
        STRIP_MODE === "full" ? inX
        : STRIP_MODE === "corner" ? inX && inY
        : STRIP_MODE === "edge" ? inX && !inY
        : STRIP_MODE === "xonly" || STRIP_MODE === "gxonly" ? inX
        : false; // yonly, gyonly
      const fineY =
        STRIP_MODE === "full" ? inY
        : STRIP_MODE === "corner" ? inX && inY
        : STRIP_MODE === "edge" ? inY && !inX
        : STRIP_MODE === "yonly" || STRIP_MODE === "gyonly" ? inY
        : false; // xonly, gxonly
      if (!fineX && !fineY) continue;
      if (fineX) nFineX++;
      if (fineY) nFineY++;
      if (fineX && fineY) nFineBoth++;
      const h = hintByRegion.get(ent.id);
      if (!h) throw new Error(`edge-strip: no hint for region ${ent.id}`);
      h.max_size_by_axis_m = {
        ...h.max_size_by_axis_m,
        ...(fineX ? { x: STRIP_HINT } : {}),
        ...(fineY ? { y: STRIP_HINT } : {}),
      };
    }
    gradedSub!.hints = split.hints;
    const stripMm = STRIP * 1000;
    const hintMm = STRIP_HINT * 1000;
    const isDefault = Math.abs(stripMm - 1.0) < 1e-9 && Math.abs(hintMm - 0.20833333333333334) < 1e-9;
    const modeSuffix = STRIP_MODE === "full" ? "" : `_m${STRIP_MODE}`;
    edgeStripSuffix = isDefault
      ? "_edgestrip" + modeSuffix
      : `_edgestrip${stripMm.toFixed(1).replace(".", "p")}` +
        (Math.abs(hintMm - 0.20833333333333334) > 1e-9 ? `_h${hintMm.toFixed(4).replace(".", "p")}` : "") +
        modeSuffix;
    edgeStripMeta = {
      strip_mm: stripMm,
      hint_mm: hintMm,
      // Recorded only for non-default modes: the default (full) req
      // must regenerate byte-identically to the pre-mode files.
      ...(STRIP_MODE === "full" ? {} : { mode: STRIP_MODE }),
      x_splits_mm: xSplits.map((v) => v * 1000),
      y_splits_mm: ySplits.map((v) => v * 1000),
      fine_x_pieces: nFineX,
      fine_y_pieces: nFineY,
      fine_both_pieces: nFineBoth,
    };
    console.log(
      `edge strip: ${stripMm.toFixed(1)} mm bands, hint ${hintMm.toFixed(4)} mm, mode ${STRIP_MODE}, ` +
        `pieces fine-x=${nFineX} fine-y=${nFineY} both=${nFineBoth}, ` +
        `x splits at ${xSplits.map((v) => (v * 1000).toFixed(4)).join(", ")} mm, ` +
        `y splits at ${ySplits.map((v) => (v * 1000).toFixed(4)).join(", ")} mm`,
    );
  }
  const subIds = graded
    ? gradedSub!.hints.map((h) => h.region)
    : ["substrate_l", "substrate_r", "substrate_f", "substrate_b"];
  const uniformSub: Ent[] = [
    {
      id: "substrate_l",
      kind: "box",
      center: [(-subHalf + probeX - HALF_PIN) / 2, 0, H / 2],
      size: [probeX - HALF_PIN + subHalf, G, H],
      material: "fr4",
    },
    {
      id: "substrate_r",
      kind: "box",
      center: [(probeX + HALF_PIN + subHalf) / 2, 0, H / 2],
      size: [subHalf - probeX - HALF_PIN, G, H],
      material: "fr4",
    },
    {
      id: "substrate_f",
      kind: "box",
      center: [probeX, (-subHalf - HALF_PIN) / 2, H / 2],
      size: [HALF_PIN * 2, subHalf - HALF_PIN, H],
      material: "fr4",
    },
    {
      id: "substrate_b",
      kind: "box",
      center: [probeX, (HALF_PIN + subHalf) / 2, H / 2],
      size: [HALF_PIN * 2, subHalf - HALF_PIN, H],
      material: "fr4",
    },
  ];
  const ents: Ent[] = [
    ...(graded ? gradedSub!.ents : uniformSub),
    ...coaxEntities(probeX, H, false),
    // Ground: four sheets around a square hole (half HALF_OUTER) at the feed.
    {
      id: "ground_l",
      kind: "sheetRect",
      center: [(probeX - HALF_OUTER - subHalf) / 2 + 0, 0, 0],
      size: [subHalf + probeX - HALF_OUTER, G],
      normal: [0, 0, 1],
      material: "copper",
    },
    {
      id: "ground_r",
      kind: "sheetRect",
      center: [(probeX + HALF_OUTER + subHalf) / 2, 0, 0],
      size: [subHalf - probeX - HALF_OUTER, G],
      normal: [0, 0, 1],
      material: "copper",
    },
    {
      id: "ground_f",
      kind: "sheetRect",
      center: [probeX, (-subHalf - HALF_OUTER) / 2, 0],
      size: [HALF_OUTER * 2, subHalf - HALF_OUTER],
      normal: [0, 0, 1],
      material: "copper",
    },
    {
      id: "ground_b",
      kind: "sheetRect",
      center: [probeX, (HALF_OUTER + subHalf) / 2, 0],
      size: [HALF_OUTER * 2, subHalf - HALF_OUTER],
      normal: [0, 0, 1],
      material: "copper",
    },
    {
      id: "patch",
      kind: "sheetRect",
      center: [0, 0, H],
      size: [L, W],
      normal: [0, 0, 1],
      material: "copper",
    },
  ];
  const ir: ModelIR = {
    version: 1,
    paramSchemaVersion: 1,
    materials: [
      { name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 },
      { name: "fr4", epsilon_r: ER, mu_r: 1, loss_tangent: 0.02 },
      { name: "ptfe", epsilon_r: EPS_PTFE, mu_r: 1 },
    ],
    entities: ents,
    ports: [],
    boundaries: [{ kind: "radiation", padding_m: PADDING_M }],
    meshHints: [
      ...(graded
        ? gradedSub!.hints
        : subIds.map((region) => ({
            region,
            max_size_m: MESH_M,
            max_size_by_axis_m: { x: XY_MM / 1000, y: XY_MM / 1000, z: zSize },
          }))),
      ...coaxHints(),
    ],
  };
  if (graded && zLayers > 1) {
    // Tensor z planes are global: capping only the substrate hints is a
    // no-op (the 1 mm pin hint already wins). Cap every z hint at H/N
    // so the substrate interval genuinely gets N intervals.
    const zCap = H / zLayers;
    ir.meshHints = ir.meshHints!.map((hint) => ({
      ...hint,
      max_size_by_axis_m: {
        ...hint.max_size_by_axis_m,
        z: Math.min(hint.max_size_by_axis_m?.z ?? Infinity, zCap),
      },
    }));
  }
  // Air-z diagnostic (campaign 2026-10-31): the generated airbox
  // carries no mesh hint, so its z intervals default to MESH_M =
  // 5 mm — and the L-series z cap above touches only ir.meshHints,
  // so the air above the patch was NEVER refined through L1–L5,
  // even though the fringing field there decays over ~h = 1.6 mm.
  // COAX_AIR_Z_MM adds an airbox hint (z-only override; x/y stay
  // 5 mm via max_size_m). Substrate/coax intervals are untouched:
  // their finer hints win via min(). Placed after the z-cap block
  // so the requested air-z value stands exactly as specified.
  // Originally Snyder-graded branch only; generalized to the AN-SOF
  // branch 2026-10-31 (same airbox hint, same suffix/metadata).
  let azSuffix = "";
  let airZMm: number | undefined;
  if (graded) {
    const azMm = process.env.COAX_AIR_Z_MM;
    if (azMm !== undefined) {
      const az = parseFloat(azMm) / 1000;
      if (!(az > 0 && az <= MESH_M)) throw new Error(`invalid COAX_AIR_Z_MM=${azMm} (must be in (0, 5])`);
      ir.meshHints = [...ir.meshHints!, { region: "airbox", max_size_m: MESH_M, max_size_by_axis_m: { z: az } }];
      azSuffix = `_az${azMm.replace(".", "p")}`;
      airZMm = parseFloat(azMm);
      console.log(`air-z: airbox z hint=${az} m`);
    }
  }
  const metadata: Record<string, unknown> = {
    radiation_padding_mm: PADDING_MM,
    air_z_mm: airZMm,
    ...(thirdsMeta ? { thirds_rule: thirdsMeta } : {}),
    ...(edgeStripMeta ? { edge_strip: edgeStripMeta } : {}),
    ...(edgeStripMeta ? { edge_strip: edgeStripMeta } : {}),
    coax_port: {
      center: [probeX, 0],
      z_port: -COAX_L,
      z_ref: -0.00025,
      half_pin: HALF_PIN,
      half_diel: HALF_DIEL,
      eps_diel: EPS_PTFE,
    },
    exclude_boxes: [excludeBelow(probeX)],
  };
  const freqs = (process.env.COAX_FREQS ?? "2300,2400,2447,2500").split(",").map((s) => parseInt(s, 10));
  const outDir = graded
    ? path.join(outBase, `snyder_graded_L${zLayers}${PAD_SUFFIX}${mcSuffix}${azSuffix}${thirdsSuffix}${edgeStripSuffix}${FF_SUFFIX}`)
    : path.join(outBase, `snyder_xy${XY_MM}_L${LAYERS}`);
  pack(ir, freqs, metadata, outDir, probeX);
} else if (MODE === "ansof") {
  // Blind AN-SOF probe-fed patch (campaign 2026-10-30, frozen spec — see
  // validation plan; verified against the AN-SOF article 2026-10-30 before
  // generation, NOT tuned to the target):
  //   patch 38 (W, y) × 30 (L, x) mm, εr 4.4, h 1.6 mm, finite 100×100 mm
  //   substrate, ground = full lower substrate surface (100×100 mm),
  //   lossless substrate (AN-SOF models tanδ = 0), probe radius 0.5 mm
  //   at 6.8 mm from the radiating edge (8.2 mm from patch centre).
  //   Literature targets at 2.400 GHz: Zin 44+j5 Ω (finite substrate);
  //   directivity 7.9 dBi is the INFINITE-substrate value — the finite
  //   model reports ~2.3 dBi. Feed-model delta, reported with any
  //   result: our coax port uses a 1.3 mm square pin + PTFE/frame,
  //   AN-SOF a bare 0.5 mm round probe wire + voltage source.
  const HA = 0.0016;
  const GA = 0.1;
  const LA = 0.03;
  const WA = 0.038;
  const subHalfA = GA / 2;
  const probeXA = -LA / 2 + 0.0068;
  const zLayersA = parseInt(process.env.ANSOF_Z_LAYERS ?? "1", 10);
  const gradedA = gradedSubstrateEntities({
    subHalf: subHalfA,
    patchHalfX: LA / 2,
    patchHalfY: WA / 2,
    probeX: probeXA,
    h: HA,
    material: "fr4ll",
    zLayers: zLayersA,
  });
  const groundA = (suffix: string, center: [number, number, number], size: [number, number]): Ent => ({
    id: `ground_${suffix}`,
    kind: "sheetRect",
    center: [center[0], center[1], 0],
    size,
    normal: [0, 0, 1],
    material: "copper",
  });
  const entsA: Ent[] = [
    ...gradedA.ents,
    ...coaxEntities(probeXA, HA, false),
    groundA("l", [(probeXA - HALF_OUTER - subHalfA) / 2, 0, 0], [subHalfA + probeXA - HALF_OUTER, GA]),
    groundA("r", [(probeXA + HALF_OUTER + subHalfA) / 2, 0, 0], [subHalfA - probeXA - HALF_OUTER, GA]),
    groundA("f", [probeXA, (-subHalfA - HALF_OUTER) / 2, 0], [HALF_OUTER * 2, subHalfA - HALF_OUTER]),
    groundA("b", [probeXA, (HALF_OUTER + subHalfA) / 2, 0], [HALF_OUTER * 2, subHalfA - HALF_OUTER]),
    {
      id: "patch",
      kind: "sheetRect",
      center: [0, 0, HA],
      size: [LA, WA],
      normal: [0, 0, 1],
      material: "copper",
    },
  ];
  const meshHintsA = [...gradedA.hints, ...coaxHints()];
  if (zLayersA > 1) {
    // Same tensor-global rule as the Snyder branch: cap every z hint at
    // HA/N so the substrate interval genuinely gets N intervals.
    const zCapA = HA / zLayersA;
    for (const hint of meshHintsA) {
      hint.max_size_by_axis_m = {
        ...hint.max_size_by_axis_m,
        z: Math.min(hint.max_size_by_axis_m?.z ?? Infinity, zCapA),
      };
    }
  }
  const irA: ModelIR = {
    version: 1,
    paramSchemaVersion: 1,
    materials: [
      { name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 },
      { name: "fr4ll", epsilon_r: 4.4, mu_r: 1 },
      { name: "ptfe", epsilon_r: EPS_PTFE, mu_r: 1 },
    ],
    entities: entsA,
    ports: [],
    boundaries: [{ kind: "radiation", padding_m: PADDING_M }],
    meshHints: meshHintsA,
  };
  // Air-z diagnostic, generalized 2026-10-31: the AN-SOF branch has
  // the same unhinted-airbox property as Snyder — its air above the
  // patch also stayed at 5 mm through L1–L4, so the Snyder air-z
  // result (+15.5 MHz at 5→2.5 mm) is untested on AN-SOF. COAX_AIR_Z_MM
  // adds the same airbox z-only hint here (after the z-cap block, so
  // the requested value stands exactly); default (no env) regenerates
  // the L1 mesh exactly.
  let azSuffixA = "";
  let airZMmA: number | undefined;
  {
    const azMm = process.env.COAX_AIR_Z_MM;
    if (azMm !== undefined) {
      const az = parseFloat(azMm) / 1000;
      if (!(az > 0 && az <= MESH_M)) throw new Error(`invalid COAX_AIR_Z_MM=${azMm} (must be in (0, 5])`);
      irA.meshHints = [...irA.meshHints!, { region: "airbox", max_size_m: MESH_M, max_size_by_axis_m: { z: az } }];
      azSuffixA = `_az${azMm.replace(".", "p")}`;
      airZMmA = parseFloat(azMm);
      console.log(`air-z: airbox z hint=${az} m`);
    }
  }
  const metadataA: Record<string, unknown> = {
    air_z_mm: airZMmA,
    radiation_padding_mm: PADDING_MM,
    coax_port: {
      center: [probeXA, 0],
      z_port: -COAX_L,
      z_ref: -0.00025,
      half_pin: HALF_PIN,
      half_diel: HALF_DIEL,
      eps_diel: EPS_PTFE,
    },
    exclude_boxes: [excludeBelow(probeXA)],
  };
  const freqsA = (process.env.COAX_FREQS ?? "2350,2400,2450").split(",").map((s) => parseInt(s, 10));
  console.log(
    `ansof geometry check: patch=${LA * 1000}x${WA * 1000} mm substrate=${GA * 1000}x${GA * 1000} mm h=${HA * 1000} mm er=4.4 tand=0 probeX=${probeXA * 1000} mm (6.8 mm from -x edge, 8.2 mm from centre)`,
  );
  pack(irA, freqsA, metadataA, path.join(outBase, `ansof_graded_L${zLayersA}${PAD_SUFFIX}${azSuffixA}`), probeXA);
} else if (MODE === "rana") {
  // Blind Rana et al. 2023 patch (campaign 2026-11-07, frozen spec —
  // see validation plan; geometry + targets retrieved from the full
  // paper 2026-11-07 before generation, NOT tuned to the target):
  //   Rana, Sen, Mamun, Mahmud & Rahman, "A 2.45 GHz microstrip patch
  //   antenna design, simulation, and analysis for wireless
  //   applications", Bull. Electr. Eng. & Inf. 12(4), Aug 2023,
  //   pp. 2173-2184, DOI 10.11591/eei.v12i4.4770 (open access, CC BY-SA).
  //   FR-4 column of Table 1: patch Wp 40 (y) x WL 28.44 (x) mm,
  //   ground/substrate Wg x Lg 100x100 mm, Hg 1.5 mm, er 4.3,
  //   copper t 0.035 mm (sheets in our model), feed line Tx 2.94 mm,
  //   inset w 1.5 mm (gap each side), inset l 6 mm (depth).
  //   tanD: NOT stated in the paper; CST "FR-4 (lossy)" library
  //   material is er 4.3 / tanD 0.025 — used here and FLAGGED as
  //   inference, not a published value.
  //   Feed mapping (recorded decision, as in patch58): the paper's
  //   inset microstrip line is mapped to our coax probe at the feed
  //   point (notch top edge, 6 mm from the -x edge, -8.22 mm from
  //   centre); the notch itself IS kept (3 sheets), since depth and
  //   width are both published. The 2.94 mm line is not drawn.
  //   Literature targets (FR-4, CST 2019, at 2.45 GHz): S11 -20.405 dB,
  //   BW 74.6 MHz (2.4142-2.4888 GHz), gain 2.592 dB, directivity
  //   7.471 dBi, VSWR 1.221, efficiency 34.69%.
  //   Textbook cavity (same formula as the campaign's Snyder/AN-SOF
  //   references): ereff 4.0203, dL 0.6958 mm, f 2.5078 GHz — so the
  //   solver's -6.2% textbook bias projects ~2352 MHz and the
  //   Snyder-style -3.6% paper bias projects ~2362 MHz; bracket
  //   2300/2350/2400 covers both (AN-SOF-style -7.9% would be 2257,
  //   just below the bracket — a pin point then, not a re-bracket).
  const HR = 0.0015;
  const GR = 0.1;
  const LR = 0.02844;
  const WR = 0.04;
  const subHalfR = GR / 2;
  const probeXR = -LR / 2 + 0.006;
  const zLayersR = parseInt(process.env.RANA_Z_LAYERS ?? "1", 10);
  const gradedR = gradedSubstrateEntities({
    subHalf: subHalfR,
    patchHalfX: LR / 2,
    patchHalfY: WR / 2,
    probeX: probeXR,
    h: HR,
    material: "fr4r",
    zLayers: zLayersR,
  });
  const groundR = (suffix: string, center: [number, number, number], size: [number, number]): Ent => ({
    id: `ground_${suffix}`,
    kind: "sheetRect",
    center: [center[0], center[1], 0],
    size,
    normal: [0, 0, 1],
    material: "copper",
  });
  // Notched patch (3 sheets, as in patch58): notch 5.94 mm wide
  // (2.94 line + 2x1.5 gaps) x 6 mm deep from the -x edge.
  const notchHalfR = (0.00294 + 2 * 0.0015) / 2; // 0.00297
  const patchYR = WR / 2; // 0.02
  const sheetR = (id: string, cx: number, cy: number, sx: number, sy: number): Ent => ({
    id,
    kind: "sheetRect",
    center: [cx, cy, HR],
    size: [sx, sy],
    normal: [0, 0, 1],
    material: "copper",
  });
  const entsR: Ent[] = [
    ...gradedR.ents,
    ...coaxEntities(probeXR, HR, false),
    groundR("l", [(probeXR - HALF_OUTER - subHalfR) / 2, 0, 0], [subHalfR + probeXR - HALF_OUTER, GR]),
    groundR("r", [(probeXR + HALF_OUTER + subHalfR) / 2, 0, 0], [subHalfR - probeXR - HALF_OUTER, GR]),
    groundR("f", [probeXR, (-subHalfR - HALF_OUTER) / 2, 0], [HALF_OUTER * 2, subHalfR - HALF_OUTER]),
    groundR("b", [probeXR, (HALF_OUTER + subHalfR) / 2, 0], [HALF_OUTER * 2, subHalfR - HALF_OUTER]),
    sheetR("patch_l", 0, (-patchYR - notchHalfR) / 2, LR, patchYR - notchHalfR),
    sheetR("patch_r", 0, (notchHalfR + patchYR) / 2, LR, patchYR - notchHalfR),
    sheetR("patch_t", (probeXR + LR / 2) / 2, 0, LR / 2 - probeXR, WR),
  ];
  const meshHintsR = [...gradedR.hints, ...coaxHints()];
  if (zLayersR > 1) {
    const zCapR = HR / zLayersR;
    for (const hint of meshHintsR) {
      hint.max_size_by_axis_m = {
        ...hint.max_size_by_axis_m,
        z: Math.min(hint.max_size_by_axis_m?.z ?? Infinity, zCapR),
      };
    }
  }
  const irR: ModelIR = {
    version: 1,
    paramSchemaVersion: 1,
    materials: [
      { name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 },
      { name: "fr4r", epsilon_r: 4.3, mu_r: 1, loss_tangent: 0.025 },
      { name: "ptfe", epsilon_r: EPS_PTFE, mu_r: 1 },
    ],
    entities: entsR,
    ports: [],
    boundaries: [{ kind: "radiation", padding_m: PADDING_M }],
    meshHints: meshHintsR,
  };
  // Air-z diagnostic, same as ansof: COAX_AIR_Z_MM adds the airbox
  // z-only hint; default (no env) is the L1 mesh.
  let azSuffixR = "";
  let airZMmR: number | undefined;
  {
    const azMm = process.env.COAX_AIR_Z_MM;
    if (azMm !== undefined) {
      const az = parseFloat(azMm) / 1000;
      if (!(az > 0 && az <= MESH_M)) throw new Error(`invalid COAX_AIR_Z_MM=${azMm} (must be in (0, 5])`);
      irR.meshHints = [...irR.meshHints!, { region: "airbox", max_size_m: MESH_M, max_size_by_axis_m: { z: az } }];
      azSuffixR = `_az${azMm.replace(".", "p")}`;
      airZMmR = parseFloat(azMm);
      console.log(`air-z: airbox z hint=${az} m`);
    }
  }
  const metadataR: Record<string, unknown> = {
    air_z_mm: airZMmR,
    radiation_padding_mm: PADDING_MM,
    rana_reference: {
      paper: "Rana et al., Bull. Electr. Eng. & Inf. 12(4), Aug 2023, pp. 2173-2184, DOI 10.11591/eei.v12i4.4770",
      substrate_mm: [GR * 1000, GR * 1000, HR * 1000],
      substrate_er: 4.3,
      substrate_tand: 0.025,
      tand_flag: "NOT stated in paper; CST FR-4 (lossy) library value er 4.3 / tanD 0.025 — INFERENCE, flagged",
      patch_mm: [LR * 1000, WR * 1000],
      ground_mm: [GR * 1000, GR * 1000],
      copper_t_mm: 0.035,
      feed_line_width_mm: 2.94,
      inset_gap_mm: 1.5,
      inset_depth_mm: 6,
      notch_width_mm: notchHalfR * 2 * 1000,
      feed_point_generator: [probeXR, 0],
      feed_mapping: "paper inset microstrip line mapped to coax probe at feed point (notch top edge); notch kept as 3 sheets; line not drawn",
      target_fr4_cst: { f0_ghz: 2.45, s11_db: -20.405, bw_mhz: 74.6, bw_range_ghz: [2.4142, 2.4888], gain_db: 2.592, directivity_dbi: 7.471, vswr: 1.221, efficiency_pct: 34.69 },
      textbook_cavity_ghz: 2.5078,
    },
    coax_port: {
      center: [probeXR, 0],
      z_port: -COAX_L,
      z_ref: -0.00025,
      half_pin: HALF_PIN,
      half_diel: HALF_DIEL,
      eps_diel: EPS_PTFE,
    },
    exclude_boxes: [excludeBelow(probeXR)],
  };
  const freqsR = (process.env.COAX_FREQS ?? "2300,2350,2400").split(",").map((s) => parseInt(s, 10));
  console.log(
    `rana geometry check: patch=${LR * 1000}x${WR * 1000} mm substrate=${GR * 1000}x${GR * 1000} mm h=${HR * 1000} mm er=4.3 tand=0.025(INFERRED) probeX=${probeXR * 1000} mm (6 mm from -x edge, 8.22 mm from centre) notch=${notchHalfR * 2 * 1000}x6 mm`,
  );
  pack(irR, freqsR, metadataR, path.join(outBase, `rana_graded_L${zLayersR}${PAD_SUFFIX}${azSuffixR}${FF_SUFFIX}`), probeXR);
} else if (MODE === "monopole") {
  // Frozen reference monopole (campaign 2026-11-01, specs file
  // hidden_files/reference-antennas-specs-2026-11-01.md):
  //   quarter-wave element L = 31.23 mm (lambda/4 at 2.400 GHz),
  //   1.0 mm wire modelled as a 1.0 mm square bar (the mesher speaks
  //   boxes only; a round wire is not representable), over a
  //   250x250 mm (2 lambda) square PEC ground, free space above.
  //   Same coax wave port as Snyder/AN-SOF (1.3 mm square pin,
  //   PTFE, frame, port plane z = -6 mm, z_ref = -0.25 mm).
  //   Feed-model delta, reported with any result: the frozen wire
  //   is 1.0 mm round; the model pin is 1.3 mm square below ground
  //   and the element is a 1.0 mm square bar above it, with a
  //   1.3 -> 1.0 mm step at the ground plane.
  //   Reference caveat: textbook targets assume an INFINITE ground
  //   plane; the 250 mm ground is 2 lambda, so widen the bar at
  //   verdict time (e.g. Rin 25-60 ohms at resonance, f0 within
  //   +/-3% of the infinite-ground value) or cross-check the
  //   finite ground in openEMS/NEC before the verdict means
  //   anything. Expected infinite-ground behaviour: a 31.23 mm
  //   element is inductive at 2.400 GHz (Zin ~ 36.5+j21.25 ohms)
  //   and resonates (X = 0) near 2.30 GHz, where 31.23 mm is
  //   ~0.24 lambda; check both the crossing and the 2.400 GHz
  //   point against those values.
  //   Near-field air boxes around the element (1.25 mm lateral,
  //   2 mm vertical, z 0..35 mm) refine the air next to the 1 mm
  //   wire; without them the tensor grid leaves 5 mm air cells
  //   adjacent to it. The near boxes are split around the element
  //   footprint (the splitAround pattern) so no box overlaps
  //   another, and they use an air-like material (eps_r = 1, mu_r
  //   = 1, no loss), so they behave as air and only localize
  //   the mesh hint. Air above the near box stays 5 mm.
  const MONO_L = 0.03123;
  const MONO_HALF = 0.0005; // 1.0 mm square bar
  const MONO_G = 0.25;
  const monoHalf = MONO_G / 2;
  const NEAR = 0.005; // near-field box half-width
  const NEAR_TOP = 0.035;
  const groundM = (suffix: string, center: [number, number, number], size: [number, number]): Ent => ({
    id: `ground_${suffix}`,
    kind: "sheetRect",
    center: [center[0], center[1], 0],
    size,
    normal: [0, 0, 1],
    material: "copper",
  });
  const entsM: Ent[] = [
    ...coaxEntities(0, 0, false),
    {
      id: "element",
      kind: "box",
      center: [0, 0, MONO_L / 2],
      size: [MONO_HALF * 2, MONO_HALF * 2, MONO_L],
      material: "copper",
    },
    groundM("l", [(-HALF_OUTER - monoHalf) / 2, 0, 0], [monoHalf - HALF_OUTER, MONO_G]),
    groundM("r", [(HALF_OUTER + monoHalf) / 2, 0, 0], [monoHalf - HALF_OUTER, MONO_G]),
    groundM("f", [0, (-monoHalf - HALF_OUTER) / 2, 0], [HALF_OUTER * 2, monoHalf - HALF_OUTER]),
    groundM("b", [0, (HALF_OUTER + monoHalf) / 2, 0], [HALF_OUTER * 2, monoHalf - HALF_OUTER]),
    ...splitAround("near", 0, MONO_HALF, NEAR, NEAR_TOP / 2, NEAR_TOP, "air"),
  ];
  const irM: ModelIR = {
    version: 1,
    paramSchemaVersion: 1,
    materials: [
      { name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 },
      { name: "air", epsilon_r: 1, mu_r: 1 },
      { name: "ptfe", epsilon_r: EPS_PTFE, mu_r: 1 },
    ],
    entities: entsM,
    ports: [],
    boundaries: [{ kind: "radiation", padding_m: PADDING_M }],
    meshHints: [
      ...coaxHints(),
      { region: "element", max_size_m: MESH_M, max_size_by_axis_m: { x: 0.0005, y: 0.0005, z: 0.002 } },
      ...["near_l", "near_r", "near_f", "near_b"].map((region) => ({
        region,
        max_size_m: MESH_M,
        max_size_by_axis_m: { x: 0.00125, y: 0.00125, z: 0.002 },
      })),
    ],
  };
  const metadataM: Record<string, unknown> = {
    radiation_padding_mm: PADDING_MM,
    monopole: {
      element_length_mm: MONO_L * 1000,
      element_half_mm: MONO_HALF * 1000,
      ground_mm: MONO_G * 1000,
      near_half_mm: NEAR * 1000,
      near_top_mm: NEAR_TOP * 1000,
    },
    coax_port: {
      center: [0, 0],
      z_port: -COAX_L,
      z_ref: -0.00025,
      half_pin: HALF_PIN,
      half_diel: HALF_DIEL,
      eps_diel: EPS_PTFE,
    },
    exclude_boxes: [excludeBelow(0)],
  };
  const freqsM = (process.env.COAX_FREQS ?? "2200,2300,2400,2500").split(",").map((s) => parseInt(s, 10));
  pack(irM, freqsM, metadataM, path.join(outBase, `monopole${PAD_SUFFIX}`), 0);
} else if (MODE === "circ") {
  // Frozen circular patch (campaign 2026-11-01, specs file
  // hidden_files/reference-antennas-specs-2026-11-01.md, from
  // Mohammed & Al Taan, IJLEMR 7(10), Oct 2022, CST-optimized
  // Table 3 + measured Table 6):
  //   radius a = 17.78 mm, FR-4 εr 4.3, h = 1.5 mm, tanδ 0.025,
  //   inset feed mapped to a coax probe at Po = 5.85 mm from
  //   centre (the paper feeds via an inset microstrip line, wf
  //   2.94 / Lf 15 / S 1.47 — the coax mapping is a recorded
  //   DECISION, not the paper's feed; report with any result).
  //   Ground/substrate lateral size is NOT in the paper text:
  //   60×60 mm is an ASSUMPTION (Fig. 6 is a photo, not a
  //   dimensioned drawing; a photo-ratio check was still open
  //   when this branch was built) — do NOT present it as
  //   literature. Targets: measured f0 2.4056 GHz, S11min
  //   −29.3 dB, BW 100 MHz; CST f0 2.400, S11 −29.82 dB, BW 78
  //   MHz, D 6.2 dB, eff 0.976. Zin is NOT published (≈50 Ω by
  //   match is INFERRED from S11 depth).
  //   Patch model: the mesher speaks boxes + sheetRects only, so
  //   the disc is a staircase of PEC sheetRect strips, one per
  //   0.625 mm row, with each row's half-chord (at the row
  //   midpoint) snapped to the 0.625 mm grid. Every strip edge
  //   therefore lies on the 0.625 grid — no sliver planes from
  //   the staircase itself — at the cost of radial error ≤0.31
  //   mm/row plus a 0.28 mm flat at the top/bottom caps (rows
  //   whose midpoint chord is imaginary are dropped, so the
  //   disc spans ±17.5 mm, not ±17.78). Expected f shift from
  //   the staircase ~0.5–1%, reported with any result. A
  //   single-frequency strip-convergence check (0.625 vs
  //   0.3125 mm rows) is recommended after the primary sweep.
  //   Same coax wave port as Snyder/AN-SOF (1.3 mm square pin,
  //   PTFE, frame, port plane z = −6 mm, z_ref = −0.25 mm),
  //   with the pin rising through the substrate to the patch
  //   sheet at the probe point. Substrate hint 1.25 mm lateral
  //   / 0.75 mm vertical (2 z-layers); coax hints as usual.
  const CIRC_A = 0.01778;
  const CIRC_H = 0.0015;
  const CIRC_G = parseFloat(process.env.CIRC_GROUND_MM ?? "60") / 1000;
  const G_SUFFIX = CIRC_G === 0.06 ? "" : `_g${Math.round(CIRC_G * 1000)}`;
  const CIRC_PROBE = 0.00585;
  const CIRC_STEP = 0.000625;
  const circHalf = CIRC_G / 2;
  // COAX-FACE SNAP (mesh quality): the pin faces sit at ±0.65 mm
  // while the strip grid is 0.625 mm, which put planes 0.025 mm
  // apart (min quality 0.005 on the first build). Row y-edges and
  // strip half-chords within 0.15 mm of a coax box face are
  // therefore snapped exactly onto that face, so the
  // near-coincident plane vanishes globally (planes are
  // tensor-product: every strip uses the snapped value, so the
  // old value creates no plane).
  const snapTo = (v: number, faces: number[], tol: number): number => {
    for (const f of faces) if (Math.abs(v - f) <= tol) return f;
    return v;
  };
  const coaxYFaces = [-0.0032, -0.00065, 0.00065, 0.0032];
  const coaxXFaces = [
    CIRC_PROBE - 0.0032, CIRC_PROBE - 0.0022, CIRC_PROBE - HALF_PIN,
    CIRC_PROBE + HALF_PIN, CIRC_PROBE + 0.0022, CIRC_PROBE + 0.0032,
  ];
  const yEdges: number[] = [];
  for (let y = -Math.ceil(CIRC_A / CIRC_STEP) * CIRC_STEP; y <= CIRC_A + 1e-12; y += CIRC_STEP) {
    yEdges.push(snapTo(y, coaxYFaces, 0.00015));
  }
  const strips: Ent[] = [];
  for (let i = 0; i + 1 < yEdges.length; i++) {
    const y0 = yEdges[i]!;
    const y1 = yEdges[i + 1]!;
    const ym = (y0 + y1) / 2;
    const chord2 = CIRC_A * CIRC_A - ym * ym;
    if (chord2 <= 0) continue;
    let half = Math.round(Math.sqrt(chord2) / CIRC_STEP) * CIRC_STEP;
    half = snapTo(half, coaxXFaces, 0.00015);
    if (half <= 0) continue;
    strips.push({
      id: `patch_${strips.length}`,
      kind: "sheetRect",
      center: [0, ym, CIRC_H],
      size: [half * 2, y1 - y0],
      normal: [0, 0, 1],
      material: "copper",
    });
  }
  const groundC = (suffix: string, center: [number, number, number], size: [number, number]): Ent => ({
    id: `ground_${suffix}`,
    kind: "sheetRect",
    center: [center[0], center[1], 0],
    size,
    normal: [0, 0, 1],
    material: "copper",
  });
  const entsC: Ent[] = [
    ...coaxEntities(CIRC_PROBE, CIRC_H, false),
    // Substrate split into four boxes around the pin hole (the
    // mesher rejects overlapping box volumes, so the pin cannot
    // simply pierce a solid substrate box — same pattern as the
    // Snyder branch).
    ...splitAround("substrate", CIRC_PROBE, HALF_PIN, circHalf, CIRC_H / 2, CIRC_H, "fr4c"),
    ...strips,
    groundC("l", [(-circHalf + CIRC_PROBE - HALF_OUTER) / 2, 0, 0], [circHalf + CIRC_PROBE - HALF_OUTER, CIRC_G]),
    groundC("r", [(CIRC_PROBE + HALF_OUTER + circHalf) / 2, 0, 0], [circHalf - CIRC_PROBE - HALF_OUTER, CIRC_G]),
    groundC("f", [CIRC_PROBE, (-circHalf - HALF_OUTER) / 2, 0], [HALF_OUTER * 2, circHalf - HALF_OUTER]),
    groundC("b", [CIRC_PROBE, (circHalf + HALF_OUTER) / 2, 0], [HALF_OUTER * 2, circHalf - HALF_OUTER]),
  ];
  const irC: ModelIR = {
    version: 1,
    paramSchemaVersion: 1,
    materials: [
      { name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 },
      { name: "fr4c", epsilon_r: 4.3, mu_r: 1, loss_tangent: 0.025 },
      { name: "ptfe", epsilon_r: EPS_PTFE, mu_r: 1 },
    ],
    entities: entsC,
    ports: [],
    boundaries: [{ kind: "radiation", padding_m: PADDING_M }],
    meshHints: [
      ...coaxHints(),
      ...["substrate_l", "substrate_r", "substrate_f", "substrate_b"].map((region) => ({
        region,
        max_size_m: MESH_M,
        max_size_by_axis_m: { x: 0.00125, y: 0.00125, z: 0.00075 },
      })),
    ],
  };
  const metadataC: Record<string, unknown> = {
    radiation_padding_mm: PADDING_MM,
    circular_patch: {
      radius_mm: CIRC_A * 1000,
      substrate_h_mm: CIRC_H * 1000,
      substrate_er: 4.3,
      substrate_tand: 0.025,
      ground_mm: CIRC_G * 1000,
      ground_assumption: "60x60 mm NOT in paper text; Fig. 6 is a photo, ratio check pending at branch build",
      probe_mm: CIRC_PROBE * 1000,
      feed_mapping: "paper inset microstrip line mapped to coax probe at Po = 5.85 mm (recorded decision)",
      staircase_step_mm: CIRC_STEP * 1000,
      strips: strips.length,
      radial_error_note: "half-chord snapped to 0.625 mm grid; caps flat at +/-17.5 mm; expected f shift ~0.5-1%",
    },
    coax_port: {
      center: [CIRC_PROBE, 0],
      z_port: -COAX_L,
      z_ref: -0.00025,
      half_pin: HALF_PIN,
      half_diel: HALF_DIEL,
      eps_diel: EPS_PTFE,
    },
    exclude_boxes: [excludeBelow(CIRC_PROBE)],
  };
  const freqsC = (process.env.COAX_FREQS ?? "2300,2350,2400,2450,2500").split(",").map((s) => parseInt(s, 10));
  pack(irC, freqsC, metadataC, path.join(outBase, `circ${G_SUFFIX}${PAD_SUFFIX}`), CIRC_PROBE);
} else if (MODE === "patch58") {
  // FROZEN 5.8 GHz BASELINE (campaign 2026-11-01, Hasan & Rana,
  // TELKOMNIKA 23(5), Oct 2025, no-DGS baseline). Paper geometry:
  // substrate Sx x Sy = 28 x 31.5 mm, h = 1.6 mm, eps_r 4.3,
  // tanD 0.002 AS PUBLISHED (10x below typical FR-4 ~0.02 — flagged,
  // used as published so the comparison is against the paper's own
  // CST setup); patch Px x Py = 15.88 x 11.88 mm; full ground
  // 28 x 31.5 mm; microstrip inset line feed, line width Fx = 2.86,
  // inset gap Ix = 0.16 (notch 3.18 wide), Fy = 4.44 (feed point to
  // board edge, Fig. 1 dimension line).
  // ROTATION: the paper's vertical (Sy) axis is mapped to the
  // generator's x-axis, so the pin offset lies along x exactly
  // where coaxEntities/splitAround expect it (as in circ). The
  // physics is rotation-invariant for Zin/f0/S11; far-field
  // pattern axes swap (recorded in metadata).
  // FEED MAPPING (recorded decision, as in ansof/circ): the
  // paper's inset microstrip line is mapped to our coax probe at
  // the feed point (notch top edge); the notch itself IS kept
  // (3 sheets), so the depth assumption enters the geometry.
  // DEPTH ASSUMPTION (NOT published — user-directed freeze
  // 2026-11-01): Fy = bottom-gap + depth is one equation with
  // two unknowns; figure proportions suggest depth ~2-3 mm with
  // ~±1 mm uncertainty and the drawing is proven not to scale.
  // PATCH58_DEPTH_MM sets the assumed notch depth (default 2.5);
  // the patch position follows from Fy (gap = 4.44 - depth) and
  // the pin/feed point stays FIXED at x = -0.01575 + 0.00444 =
  // -0.01131 for every depth. Sensitivity sweep: depths 1.5 /
  // 2.5 / 3.5 mm at fixed Fy — if depth swings f0 a lot, that is
  // reported as evidence to revisit, not pretended away.
  // TARGET (baseline, SIMULATED ONLY, never fabricated):
  // f0 5.95 GHz, S11min -23 dB, -10 dB BW 270 MHz, gain 3.95 dBi.
  // The DGS version's measured data (5.8 GHz, -21 dB, 4.85 dBi)
  // is NOT the baseline target.
  const P58_H = 0.0016;
  const P58_SX = 0.028; // paper Sx (generator y-extent after rotation)
  const P58_SY = 0.0315; // paper Sy (generator x-extent after rotation)
  const P58_PX = 0.01588; // patch, generator-y extent
  const P58_PY = 0.01188; // patch, generator-x extent
  const P58_FX = 0.00286; // feed-line width (coax-mapped, not drawn)
  const P58_IX = 0.00016; // inset gap each side
  const P58_FY = 0.00444; // feed point to board edge (published)
  const P58_DEPTH = parseFloat(process.env.PATCH58_DEPTH_MM ?? "2.5") / 1000;
  const P58_GAP = P58_FY - P58_DEPTH;
  if (!(P58_DEPTH > 0 && P58_DEPTH < P58_PY && P58_GAP > 0)) {
    throw new Error(`patch58: bad depth ${P58_DEPTH} (need 0 < depth < ${P58_PY}, gap > 0)`);
  }
  const p58HalfX = P58_SY / 2; // 0.01575
  const p58HalfY = P58_SX / 2; // 0.014
  const p58FeedX = -p58HalfX + P58_FY; // -0.01131, fixed for all depths
  const p58PatchLo = -p58HalfX + P58_GAP; // low-x (paper bottom) edge
  const p58PatchHi = p58PatchLo + P58_PY;
  const p58NotchHalf = (P58_FX + 2 * P58_IX) / 2; // 0.00159
  const p58PatchYHalf = P58_PX / 2; // 0.00794
  const sheetP = (id: string, cx: number, cy: number, sx: number, sy: number): Ent => ({
    id,
    kind: "sheetRect",
    center: [cx, cy, P58_H],
    size: [sx, sy],
    normal: [0, 0, 1],
    material: "copper",
  });
  const groundP = (id: string, cx: number, cy: number, sx: number, sy: number): Ent => ({
    id,
    kind: "sheetRect",
    center: [cx, cy, 0],
    size: [sx, sy],
    normal: [0, 0, 1],
    material: "copper",
  });
  const boxP = (id: string, cx: number, cy: number, sx: number, sy: number): Ent => ({
    id,
    kind: "box",
    center: [cx, cy, P58_H / 2],
    size: [sx, sy, P58_H],
    material: "fr458",
  });
  const entsP: Ent[] = [
    ...coaxEntities(p58FeedX, P58_H, false),
    // Substrate: 4 boxes tiling the 31.5 x 28 mm board around the
    // pin hole (rectangular board, so splitAround's square tiling
    // does not apply — same 4-box pattern, independent extents).
    boxP("substrate_l", (-p58HalfX + p58FeedX - HALF_PIN) / 2, 0, p58FeedX - HALF_PIN + p58HalfX, P58_SX),
    boxP("substrate_r", (p58FeedX + HALF_PIN + p58HalfX) / 2, 0, p58HalfX - p58FeedX - HALF_PIN, P58_SX),
    boxP("substrate_f", p58FeedX, (-p58HalfY - HALF_PIN) / 2, HALF_PIN * 2, p58HalfY - HALF_PIN),
    boxP("substrate_b", p58FeedX, (HALF_PIN + p58HalfY) / 2, HALF_PIN * 2, p58HalfY - HALF_PIN),
    // Notched patch: 3 sheets (left/right of notch, full width above it).
    sheetP("patch_l", (p58PatchLo + p58PatchHi) / 2, (-p58PatchYHalf - p58NotchHalf) / 2, P58_PY, p58PatchYHalf - p58NotchHalf),
    sheetP("patch_r", (p58PatchLo + p58PatchHi) / 2, (p58NotchHalf + p58PatchYHalf) / 2, P58_PY, p58PatchYHalf - p58NotchHalf),
    sheetP("patch_t", (p58FeedX + p58PatchHi) / 2, 0, p58PatchHi - p58FeedX, P58_PX),
    // Full ground, 4 sheets around the coax hole at (feedX, 0).
    groundP("ground_l", (-p58HalfX + p58FeedX - HALF_OUTER) / 2, 0, p58FeedX - HALF_OUTER + p58HalfX, P58_SX),
    groundP("ground_r", (p58FeedX + HALF_OUTER + p58HalfX) / 2, 0, p58HalfX - p58FeedX - HALF_OUTER, P58_SX),
    groundP("ground_f", p58FeedX, (-p58HalfY - HALF_OUTER) / 2, HALF_OUTER * 2, p58HalfY - HALF_OUTER),
    groundP("ground_b", p58FeedX, (HALF_OUTER + p58HalfY) / 2, HALF_OUTER * 2, p58HalfY - HALF_OUTER),
  ];
  const irP: ModelIR = {
    version: 1,
    paramSchemaVersion: 1,
    materials: [
      { name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 },
      { name: "fr458", epsilon_r: 4.3, mu_r: 1, loss_tangent: 0.002 },
      { name: "ptfe", epsilon_r: EPS_PTFE, mu_r: 1 },
    ],
    entities: entsP,
    ports: [],
    boundaries: [{ kind: "radiation", padding_m: PADDING_M }],
    meshHints: [
      ...coaxHints(),
      ...["substrate_l", "substrate_r", "substrate_f", "substrate_b"].map((region) => ({
        region,
        max_size_m: MESH_M,
        max_size_by_axis_m: { x: 0.00125, y: 0.00125, z: 0.0008 },
      })),
    ],
  };
  const metadataP: Record<string, unknown> = {
    radiation_padding_mm: PADDING_MM,
    patch58_baseline: {
      paper: "Hasan & Rana, TELKOMNIKA 23(5), Oct 2025, pp. 1147-1154, DOI 10.12928/TELKOMNIKA.v23i5.26755, no-DGS baseline",
      substrate_mm: [P58_SY * 1000, P58_SX * 1000, P58_H * 1000],
      substrate_er: 4.3,
      substrate_tand: 0.002,
      tand_flag: "0.002 AS PUBLISHED; 10x below typical FR-4 ~0.02 — used as published to match the paper's CST setup",
      patch_mm: [P58_PY * 1000, P58_PX * 1000],
      ground_mm: [P58_SY * 1000, P58_SX * 1000],
      feed_line_width_mm: P58_FX * 1000,
      inset_gap_mm: P58_IX * 1000,
      notch_width_mm: p58NotchHalf * 2 * 1000,
      fy_mm: P58_FY * 1000,
      notch_depth_mm: P58_DEPTH * 1000,
      notch_depth_status: "ASSUMED, NOT published (user-directed freeze 2026-11-01); Fy = gap + depth, gap derived",
      bottom_gap_mm: P58_GAP * 1000,
      feed_point_generator: [p58FeedX, 0],
      rotation: "paper vertical (Sy) axis mapped to generator x-axis; far-field pattern axes swap",
      feed_mapping: "paper inset microstrip line mapped to coax probe at feed point (notch top edge); notch kept as 3 sheets",
      target_simulated_only: { f0_ghz: 5.95, s11_db: -23, bw_mhz: 270, gain_dbi: 3.95 },
      target_note: "baseline NEVER fabricated; DGS measured data (5.8 GHz, -21 dB, 4.85 dBi) is NOT the baseline target",
    },
    coax_port: {
      center: [p58FeedX, 0],
      z_port: -COAX_L,
      z_ref: -0.00025,
      half_pin: HALF_PIN,
      half_diel: HALF_DIEL,
      eps_diel: EPS_PTFE,
    },
    exclude_boxes: [excludeBelow(p58FeedX)],
  };
  const freqsP = (process.env.COAX_FREQS ?? "5600,5800,5950,6100").split(",").map((s) => parseInt(s, 10));
  const dSuffix = `_d${Math.round(P58_DEPTH * 10000)}`;
  pack(irP, freqsP, metadataP, path.join(outBase, `patch58${dSuffix}${PAD_SUFFIX}`), p58FeedX);
} else if (MODE === "othman58") {
  // FROZEN 5.8 GHz INSET-FED PATCH (expansion Phase 2, Othman et
  // al. 2014, Australian J. Basic & Applied Sciences 8(4),
  // pp. 604-611, NO DOI; specs §13, frozen 2026-11-08).
  // MEASURED target (fabricated prototype, Agilent N5242A PNA-X):
  // f0 5.800 GHz, S11min -20.4 dB, -10 dB BW 271 MHz,
  // Zin 47.884 ohms, VSWR 1.2124. Sim-only (CST) for contrast:
  // f0 5.800, S11 -31.7 dB, BW 273 MHz, Zin 50.518 ohms.
  // Geometry (Fig. 3 "Final CST design" + Table 1):
  // substrate/ground 42.28 x 37.6 mm, h = 1.6 mm, eps_r 3.92
  // AS PRINTED (do NOT "correct" to 4.4), copper 0.035 mm;
  // patch W 16.48 x L 11.8 mm; inset depth y0 3.7617 mm,
  // slot width 0.81 mm each side, feed-line width W0 3.359 mm
  // (notch 4.979 mm wide); 50 ohm SMA at the board edge.
  // FLAGGED ASSUMPTIONS (specs §13, recorded here too):
  // (1) tanD NEVER stated — 0.02 assumed (typical FR-4; paper
  // says only "FR-4 (lossy)"); OTHMAN_TAND overrides for the
  // sensitivity check. (2) Patch lateral position NOT
  // dimensioned — centred on the 42.28 mm width (inferred from
  // Fig. 3(a)/Fig. 4(a); (42.28-16.48)/2 = 12.9 mm per side).
  // (3) Feed-line length 12.9 mm DERIVED, not printed:
  // 12.9 top margin + 11.8 patch + 12.9 feed = 37.6 mm
  // substrate length, self-consistent — and it centres the
  // patch in x too (checked below). (4) Table 3 / p. 607 text
  // "decreased to 5.53 mm" is irreconcilable with Table 1
  // (12.44 mm) and Fig. 3 (11.8 mm) — treated as a typo;
  // geometry from Fig. 3. (5) PROVENANCE: AJBAS/AENSI is a
  // low-tier venue with visible editing defects — measured
  // numbers nonetheless consistent across Fig. 5, Table 6,
  // Conclusions; prototype photographed (Fig. 4).
  // ROTATION (as in patch58): the paper's vertical axis is
  // mapped to the generator's x-axis, so the pin offset lies
  // along x where coaxEntities/splitAround expect it. Physics
  // is rotation-invariant for Zin/f0/S11; far-field pattern
  // axes swap (recorded in metadata).
  // FEED MAPPING (recorded decision, as in patch58/rana):
  // the paper's inset microstrip line is mapped to our coax
  // probe at the feed point (notch top edge); the notch itself
  // IS kept (3 sheets). The 3.359 mm line is not drawn.
  const O_H = 0.0016;
  const O_SX = 0.04228; // paper width (generator y-extent after rotation)
  const O_SY = 0.0376; // paper length (generator x-extent after rotation)
  const O_PX = 0.01648; // patch W (generator-y extent)
  const O_PY = 0.0118; // patch L (generator-x extent)
  const O_FX = 0.003359; // feed-line width (coax-mapped, not drawn)
  const O_IX = 0.00081; // inset gap each side
  const O_DEPTH = 0.0037617; // inset depth (published, Table 1)
  const O_GAP = 0.0129; // feed-line length, DERIVED (see above)
  const O_TAND = parseFloat(process.env.OTHMAN_TAND ?? "0.02");
  const oHalfX = O_SY / 2; // 0.0188
  const oHalfY = O_SX / 2; // 0.02114
  const oFeedX = -oHalfX + O_GAP + O_DEPTH; // -0.0021383, notch top
  const oPatchLo = -oHalfX + O_GAP; // low-x (paper bottom) edge, -0.0059
  const oPatchHi = oPatchLo + O_PY; // +0.0059
  // Derivation self-check: the 12.9 mm margins centre the patch
  // in x (top margin must equal the bottom gap).
  if (Math.abs(oPatchHi - (oHalfX - O_GAP)) > 1e-9) {
    throw new Error(`othman58: patch not centred in x (hi=${oPatchHi}, top margin=${oHalfX - oPatchHi})`);
  }
  if (!(O_DEPTH > 0 && O_DEPTH < O_PY)) {
    throw new Error(`othman58: bad depth ${O_DEPTH} (need 0 < depth < ${O_PY})`);
  }
  const oNotchHalf = (O_FX + 2 * O_IX) / 2; // 0.0024895
  const oPatchYHalf = O_PX / 2; // 0.00824
  const sheetO = (id: string, cx: number, cy: number, sx: number, sy: number): Ent => ({
    id,
    kind: "sheetRect",
    center: [cx, cy, O_H],
    size: [sx, sy],
    normal: [0, 0, 1],
    material: "copper",
  });
  const groundO = (id: string, cx: number, cy: number, sx: number, sy: number): Ent => ({
    id,
    kind: "sheetRect",
    center: [cx, cy, 0],
    size: [sx, sy],
    normal: [0, 0, 1],
    material: "copper",
  });
  const boxO = (id: string, cx: number, cy: number, sx: number, sy: number): Ent => ({
    id,
    kind: "box",
    center: [cx, cy, O_H / 2],
    size: [sx, sy, O_H],
    material: "fr4o",
  });
  const entsO: Ent[] = [
    ...coaxEntities(oFeedX, O_H, false),
    // Substrate: 4 boxes tiling the 37.6 x 42.28 mm board around
    // the pin hole (rectangular board, same 4-box pattern as
    // patch58 with independent extents).
    boxO("substrate_l", (-oHalfX + oFeedX - HALF_PIN) / 2, 0, oFeedX - HALF_PIN + oHalfX, O_SX),
    boxO("substrate_r", (oFeedX + HALF_PIN + oHalfX) / 2, 0, oHalfX - oFeedX - HALF_PIN, O_SX),
    boxO("substrate_f", oFeedX, (-oHalfY - HALF_PIN) / 2, HALF_PIN * 2, oHalfY - HALF_PIN),
    boxO("substrate_b", oFeedX, (HALF_PIN + oHalfY) / 2, HALF_PIN * 2, oHalfY - HALF_PIN),
    // Notched patch: 3 sheets (left/right of notch, full width above it).
    sheetO("patch_l", (oPatchLo + oPatchHi) / 2, (-oPatchYHalf - oNotchHalf) / 2, O_PY, oPatchYHalf - oNotchHalf),
    sheetO("patch_r", (oPatchLo + oPatchHi) / 2, (oNotchHalf + oPatchYHalf) / 2, O_PY, oPatchYHalf - oNotchHalf),
    sheetO("patch_t", (oFeedX + oPatchHi) / 2, 0, oPatchHi - oFeedX, O_PX),
    // Full ground, 4 sheets around the coax hole at (feedX, 0).
    groundO("ground_l", (-oHalfX + oFeedX - HALF_OUTER) / 2, 0, oFeedX - HALF_OUTER + oHalfX, O_SX),
    groundO("ground_r", (oFeedX + HALF_OUTER + oHalfX) / 2, 0, oHalfX - oFeedX - HALF_OUTER, O_SX),
    groundO("ground_f", oFeedX, (-oHalfY - HALF_OUTER) / 2, HALF_OUTER * 2, oHalfY - HALF_OUTER),
    groundO("ground_b", oFeedX, (HALF_OUTER + oHalfY) / 2, HALF_OUTER * 2, oHalfY - HALF_OUTER),
  ];
  const irO: ModelIR = {
    version: 1,
    paramSchemaVersion: 1,
    materials: [
      { name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 },
      { name: "fr4o", epsilon_r: 3.92, mu_r: 1, loss_tangent: O_TAND },
      { name: "ptfe", epsilon_r: EPS_PTFE, mu_r: 1 },
    ],
    entities: entsO,
    ports: [],
    boundaries: [{ kind: "radiation", padding_m: PADDING_M }],
    meshHints: [
      ...coaxHints(),
      ...["substrate_l", "substrate_r", "substrate_f", "substrate_b"].map((region) => ({
        region,
        max_size_m: MESH_M,
        max_size_by_axis_m: { x: 0.00125, y: 0.00125, z: 0.0008 },
      })),
    ],
  };
  const metadataO: Record<string, unknown> = {
    radiation_padding_mm: PADDING_MM,
    othman58_reference: {
      paper: "Othman et al., Australian J. Basic & Applied Sciences 8(4), 2014, pp. 604-611 (NO DOI)",
      substrate_mm: [O_SY * 1000, O_SX * 1000, O_H * 1000],
      substrate_er: 3.92,
      substrate_tand: O_TAND,
      tand_flag: "tanD NEVER stated in paper; 0.02 ASSUMED (typical FR-4; paper says only 'FR-4 (lossy)') — sensitivity check warranted",
      patch_mm: [O_PY * 1000, O_PX * 1000],
      ground_mm: [O_SY * 1000, O_SX * 1000],
      feed_line_width_mm: O_FX * 1000,
      inset_gap_mm: O_IX * 1000,
      notch_width_mm: oNotchHalf * 2 * 1000,
      inset_depth_mm: O_DEPTH * 1000,
      feed_line_length_mm: O_GAP * 1000,
      feed_line_length_status: "DERIVED, not printed: 12.9 top margin + 11.8 patch + 12.9 feed = 37.6 substrate length; centres patch in x (checked)",
      patch_lateral_status: "ASSUMED centred on 42.28 mm width (paper never dimensions it); (42.28-16.48)/2 = 12.9 mm per side",
      table3_anomaly: "Table 3 / p. 607 'decreased to 5.53 mm' irreconcilable with Table 1 (12.44) and Fig. 3 (11.8) — treated as typo; geometry from Fig. 3",
      provenance: "AJBAS/AENSI low-tier venue, visible editing defects; measured numbers consistent across Fig. 5, Table 6, Conclusions; prototype photographed",
      feed_point_generator: [oFeedX, 0],
      rotation: "paper vertical (Sy) axis mapped to generator x-axis; far-field pattern axes swap",
      feed_mapping: "paper inset microstrip line mapped to coax probe at feed point (notch top edge); notch kept as 3 sheets; line not drawn",
      target_measured: { f0_ghz: 5.8, s11_db: -20.4, bw_mhz: 271, zin_ohms: 47.884, vswr: 1.2124 },
      target_sim_cst: { f0_ghz: 5.8, s11_db: -31.7, bw_mhz: 273, zin_ohms: 50.518, vswr: 1.0534, gain_db: 4.86, directivity_dbi: 7.3 },
      pass_bar: "frequency +-3% of 5.800 GHz (5.626-5.974); Rin 50+-25, Xin 0+-15; S11min -12..-30 dB; BW bar = paper's own 271 MHz; Zin target 47.884 ohms; gain/D soft only (no measured bar)",
    },
    coax_port: {
      center: [oFeedX, 0],
      z_port: -COAX_L,
      z_ref: -0.00025,
      half_pin: HALF_PIN,
      half_diel: HALF_DIEL,
      eps_diel: EPS_PTFE,
    },
    exclude_boxes: [excludeBelow(oFeedX)],
  };
  const freqsO = (process.env.COAX_FREQS ?? "5600,5800,5950,6100").split(",").map((s) => parseInt(s, 10));
  const tandSuffix = O_TAND === 0.02 ? "" : `_tand${String(O_TAND).replace(".", "p")}`;
  console.log(
    `othman58 geometry check: patch=${O_PY * 1000}x${O_PX * 1000} mm substrate=${O_SY * 1000}x${O_SX * 1000} mm h=${O_H * 1000} mm er=3.92 tand=${O_TAND}(ASSUMED) probeX=${oFeedX * 1000} mm (3.7617 mm from patch -x edge, 2.1383 mm from centre) notch=${oNotchHalf * 2 * 1000}x3.7617 mm patch_x=[${oPatchLo * 1000}, ${oPatchHi * 1000}] mm`,
  );
  pack(irO, freqsO, metadataO, path.join(outBase, `othman58${tandSuffix}${PAD_SUFFIX}${FF_SUFFIX}`), oFeedX);
} else if (MODE === "parthiban915") {
  // FROZEN 915 MHz EDGE-FED PATCH (expansion Phase 2, Parthiban
  // 2019, Int. J. on Smart Sensing and Intelligent Systems 12(1),
  // DOI 10.21307/ijssis-2019-003; specs section 12, frozen
  // 2026-11-08). The paper contains NO simulation at all - every
  // target below is MEASURED (VNA + comparative gain method).
  // Geometry (Fig. 1(a) "Matched antenna", plain rectangular
  // edge-fed patch): patch L 100.45 mm (resonant dimension, feed
  // direction, generator x) x W 126.9 mm (generator y), copper
  // tape (freeze 0.035 mm - PEC sheet in the model, as in all
  // coax branches). Substrate HDPE (polyethylene): er 2.5,
  // tanD 0.0005, h 6 mm. Ground FULL, tinned steel sheet on the
  // substrate bottom (PEC sheet in the model). Feed: single
  // quarter-wave transformer strip, 7.08 mm wide x 60 mm long,
  // centred on the patch's W edge, running outward 60 mm from
  // the patch edge; SMA flange connector at the far end.
  // Transformer impedance sqrt(50x137.8) ~ 83 ohms (paper gives
  // the two impedances, not the transformer Z); patch edge
  // impedance 137.8 ohms is CALCULATED, not measured.
  // FLAGGED GAP (specs section 12): substrate/ground lateral
  // size is NOT stated anywhere in the paper. Freeze ASSUMPTION:
  // ground = substrate ~ 190 x 150 mm - feed direction
  // (100.45 + 60 + ~15 mm margins each end) x across (126.9 +
  // ~12 mm margins each side). PARTHIBAN_BOARD_MM overrides it
  // for the REQUIRED +/-20 mm sensitivity check (e.g. "170x130"):
  // the patch+strip stay centred in the board with equal end
  // margins in x and equal side margins in y, so a 170x130 board
  // is x in [-55, +115] mm, y in [-65, +65] mm. Board must be
  // >= ~161 mm in the feed direction (patch + 60 mm strip).
  // FEED MAPPING (recorded DECISION, the main new pattern in
  // this branch): model patch + 7.08 x 60 mm transformer strip
  // as PEC sheets on the substrate, full ground below, and place
  // the 50 ohm port at the strip's FAR end (the SMA position) -
  // S11 vs 50 ohms there is exactly what was measured. The coax
  // pin rises through the substrate to the strip end (pin NOT at
  // the patch). The strip IS modelled as a sheet, so the
  // transformer section is in the model, not abstracted away.
  // COORDINATES (patch centre = origin, feed along +x):
  // patch x in [-50.225, +50.225], strip x in [+50.225,
  // +110.225], board x in [-65.225, +125.225] (190.45 mm),
  // y in [-75, +75] (150 mm); pin at (110.225, 0).
  // Targets (MEASURED): f0 915.0 MHz; S11min -26.12 dB at
  // 915 MHz; -10 dB BW ~ 42 MHz (PLOT READ, +/-~3 MHz - paper
  // states only a -5 dB BW of 79.13 MHz; do NOT use that as the
  // -10 dB target); gain 5.71 dBi at 915 MHz. No measured
  // directivity/efficiency/Zin (do not invent them).
  // Pass-bar ADAPTATION (in the freeze): frequency +/-3% of
  // 915 MHz (887.6-942.5 MHz); Rin 50+/-25 ohms, Xin 0+/-15 ohms,
  // S11min -12..-30 dB; BW bar is the paper's own ~42 MHz
  // (4.6% fractional); gain bar is the paper's 5.71 dBi.
  // MESH: 915 MHz features are large - substrate hints 2.5 mm
  // lateral, z 1.0 mm (the 1 mm pin hint already forces 1 mm
  // planes through the 6 mm substrate, so 6 z-layers); air
  // stays at the 5 mm default, radiation padding 30 mm (default,
  // as in every other campaign leg - note it is only 0.09
  // lambda at 915 MHz; a padding sensitivity is a follow-up,
  // not bundled into this leg).
  const PB_H = 0.006;
  const PB_L = 0.10045; // patch, generator-x (resonant dimension)
  const PB_W = 0.1269; // patch, generator-y
  const PB_STRIP_W = 0.00708;
  const PB_STRIP_L = 0.06;
  const PB_ER = 2.5;
  const PB_TAND = 0.0005;
  const boardSpec = (process.env.PARTHIBAN_BOARD_MM ?? "190.45x150").split("x");
  if (boardSpec.length !== 2) throw new Error(`parthiban915: bad PARTHIBAN_BOARD_MM=${process.env.PARTHIBAN_BOARD_MM} (want "WxH" in mm)`);
  const PB_BOARD_X = parseFloat(boardSpec[0]!) / 1000;
  const PB_BOARD_Y = parseFloat(boardSpec[1]!) / 1000;
  // Equal end margins in x (patch + strip centred in the board),
  // equal side margins in y (patch centred).
  const pbMarginX = (PB_BOARD_X - (PB_L + PB_STRIP_L)) / 2;
  if (pbMarginX < 0) throw new Error(`parthiban915: board x ${PB_BOARD_X * 1000} mm too short for patch+strip ${((PB_L + PB_STRIP_L) * 1000).toFixed(2)} mm`);
  if (PB_BOARD_Y < PB_W) throw new Error(`parthiban915: board y ${PB_BOARD_Y * 1000} mm narrower than patch W ${PB_W * 1000} mm`);
  const pbX0 = -PB_L / 2 - pbMarginX; // board -x edge
  const pbX1 = PB_L / 2 + PB_STRIP_L + pbMarginX; // board +x edge
  const pbY0 = -PB_BOARD_Y / 2;
  const pbY1 = PB_BOARD_Y / 2;
  const pbPatchLo = -PB_L / 2; // -0.050225
  const pbPatchHi = PB_L / 2; // +0.050225
  const pbStripLo = pbPatchHi; // +0.050225
  const pbStripHi = pbPatchHi + PB_STRIP_L; // +0.110225
  const pbFeedX = pbStripHi; // pin at the strip far end (SMA position)
  const pbPatchYHalf = PB_W / 2; // 0.06345
  const pbStripYHalf = PB_STRIP_W / 2; // 0.00354
  // Self-checks: pin sits on the strip end, strip meets the patch
  // edge exactly, board margins are equal on both ends.
  if (Math.abs(pbFeedX - pbStripHi) > 1e-12) throw new Error("parthiban915: pin not at strip end");
  if (Math.abs((pbX1 - pbStripHi) - (pbPatchLo - pbX0)) > 1e-9) {
    throw new Error(`parthiban915: end margins unequal (left=${(pbPatchLo - pbX0) * 1000} mm right=${(pbX1 - pbStripHi) * 1000} mm)`);
  }
  const sheetB = (id: string, cx: number, cy: number, sx: number, sy: number): Ent => ({
    id,
    kind: "sheetRect",
    center: [cx, cy, PB_H],
    size: [sx, sy],
    normal: [0, 0, 1],
    material: "copper",
  });
  const groundB = (id: string, cx: number, cy: number, sx: number, sy: number): Ent => ({
    id,
    kind: "sheetRect",
    center: [cx, cy, 0],
    size: [sx, sy],
    normal: [0, 0, 1],
    material: "copper",
  });
  const boxB = (id: string, cx: number, cy: number, sx: number, sy: number): Ent => ({
    id,
    kind: "box",
    center: [cx, cy, PB_H / 2],
    size: [sx, sy, PB_H],
    material: "hdpe",
  });
  const entsB: Ent[] = [
    ...coaxEntities(pbFeedX, PB_H, false),
    // Substrate: 4 boxes tiling the board around the pin hole
    // (rectangular board, same 4-box pattern as patch58/othman58
    // with independent extents; pin hole half-width HALF_PIN).
    boxB("substrate_l", (pbX0 + pbFeedX - HALF_PIN) / 2, 0, pbFeedX - HALF_PIN - pbX0, PB_BOARD_Y),
    boxB("substrate_r", (pbFeedX + HALF_PIN + pbX1) / 2, 0, pbX1 - pbFeedX - HALF_PIN, PB_BOARD_Y),
    boxB("substrate_f", pbFeedX, (pbY0 - HALF_PIN) / 2, HALF_PIN * 2, -HALF_PIN - pbY0),
    boxB("substrate_b", pbFeedX, (HALF_PIN + pbY1) / 2, HALF_PIN * 2, pbY1 - HALF_PIN),
    // Patch: one sheet. Transformer strip: one sheet, meeting the
    // patch exactly at x = +50.225 mm (shared edge, no overlap).
    sheetB("patch", 0, 0, PB_L, PB_W),
    sheetB("strip", (pbStripLo + pbStripHi) / 2, 0, PB_STRIP_L, PB_STRIP_W),
    // Full ground, 4 sheets around the coax hole at (feedX, 0).
    groundB("ground_l", (pbX0 + pbFeedX - HALF_OUTER) / 2, 0, pbFeedX - HALF_OUTER - pbX0, PB_BOARD_Y),
    groundB("ground_r", (pbFeedX + HALF_OUTER + pbX1) / 2, 0, pbX1 - pbFeedX - HALF_OUTER, PB_BOARD_Y),
    groundB("ground_f", pbFeedX, (pbY0 - HALF_OUTER) / 2, HALF_OUTER * 2, -HALF_OUTER - pbY0),
    groundB("ground_b", pbFeedX, (HALF_OUTER + pbY1) / 2, HALF_OUTER * 2, pbY1 - HALF_OUTER),
  ];
  const irB: ModelIR = {
    version: 1,
    paramSchemaVersion: 1,
    materials: [
      { name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 },
      { name: "hdpe", epsilon_r: PB_ER, mu_r: 1, loss_tangent: PB_TAND },
      { name: "ptfe", epsilon_r: EPS_PTFE, mu_r: 1 },
    ],
    entities: entsB,
    ports: [],
    boundaries: [{ kind: "radiation", padding_m: PADDING_M }],
    meshHints: [
      ...coaxHints(),
      ...["substrate_l", "substrate_r", "substrate_f", "substrate_b"].map((region) => ({
        region,
        max_size_m: MESH_M,
        max_size_by_axis_m: { x: 0.0025, y: 0.0025, z: 0.001 },
      })),
    ],
  };
  const metadataB: Record<string, unknown> = {
    radiation_padding_mm: PADDING_MM,
    parthiban915_reference: {
      paper: "Parthiban, Int. J. on Smart Sensing and Intelligent Systems 12(1), 2019, DOI 10.21307/ijssis-2019-003",
      substrate_mm: [PB_BOARD_X * 1000, PB_BOARD_Y * 1000, PB_H * 1000],
      substrate_er: PB_ER,
      substrate_tand: PB_TAND,
      substrate_material: "HDPE (polyethylene)",
      board_status: "ASSUMPTION - paper never states substrate/ground lateral size; 190.45x150 mm = patch + 60 mm strip + ~15 mm margins each end x patch + ~12 mm margins each side; sensitivity check +/-20 mm REQUIRED",
      patch_mm: [PB_L * 1000, PB_W * 1000],
      ground_mm: [PB_BOARD_X * 1000, PB_BOARD_Y * 1000],
      strip_mm: [PB_STRIP_L * 1000, PB_STRIP_W * 1000],
      strip_position: "centred on patch W edge, x from +50.225 to +110.225 mm (patch centre = origin)",
      patch_edge_impedance_ohms: 137.8,
      patch_edge_impedance_status: "CALCULATED in the paper, not measured",
      feed_point_generator: [pbFeedX, 0],
      feed_mapping: "50 ohm port at transformer strip FAR end (SMA position); coax pin rises through substrate to strip end; strip modelled as PEC sheet; pin NOT at the patch",
      board_x_mm: [pbX0 * 1000, pbX1 * 1000],
      board_y_mm: [pbY0 * 1000, pbY1 * 1000],
      patch_x_mm: [pbPatchLo * 1000, pbPatchHi * 1000],
      strip_x_mm: [pbStripLo * 1000, pbStripHi * 1000],
      end_margin_mm: pbMarginX * 1000,
      target_measured: { f0_mhz: 915.0, s11_db: -26.12, bw_mhz: 42, bw_note: "PLOT READ +/-~3 MHz; paper states only -5 dB BW 79.13 MHz - do NOT use as -10 dB target", gain_dbi: 5.71 },
      pass_bar: "frequency +/-3% of 915 MHz (887.6-942.5); Rin 50+/-25, Xin 0+/-15; S11min -12..-30 dB; BW bar = paper's own ~42 MHz; gain bar = paper's 5.71 dBi; no measured D/eff/Zin",
    },
    coax_port: {
      center: [pbFeedX, 0],
      z_port: -COAX_L,
      z_ref: -0.00025,
      half_pin: HALF_PIN,
      half_diel: HALF_DIEL,
      eps_diel: EPS_PTFE,
    },
    exclude_boxes: [excludeBelow(pbFeedX)],
  };
  const freqsB = (process.env.COAX_FREQS ?? "850,880,915,950,1000").split(",").map((s) => parseInt(s, 10));
  const boardSuffix = PB_BOARD_X === 0.19045 && PB_BOARD_Y === 0.15 ? "" : `_b${Math.round(PB_BOARD_X * 1000)}x${Math.round(PB_BOARD_Y * 1000)}`;
  console.log(
    `parthiban915 geometry check: patch=${PB_L * 1000}x${PB_W * 1000} mm substrate/board=${PB_BOARD_X * 1000}x${PB_BOARD_Y * 1000} mm h=${PB_H * 1000} mm er=${PB_ER} tand=${PB_TAND} strip=${PB_STRIP_L * 1000}x${PB_STRIP_W * 1000} mm probeX=${pbFeedX * 1000} mm (strip far end, SMA position) patch_x=[${pbPatchLo * 1000}, ${pbPatchHi * 1000}] strip_x=[${pbStripLo * 1000}, ${pbStripHi * 1000}] board_x=[${pbX0 * 1000}, ${pbX1 * 1000}] board_y=[${pbY0 * 1000}, ${pbY1 * 1000}] end_margin=${pbMarginX * 1000} mm`,
  );
  pack(irB, freqsB, metadataB, path.join(outBase, `parthiban915${boardSuffix}${PAD_SUFFIX}${FF_SUFFIX}`), pbFeedX);
} else if (MODE === "textile24") {
  // FROZEN 2.4 GHz TEXTILE PATCH #3 POLYESTER (expansion Phase 2,
  // Sankaralingam & Gupta 2010, Progress In Electromagnetics
  // Research B 22, pp. 53-71, DOI 10.2528/PIERB10032705; specs
  // section 14, frozen 2026-11-08). MEASURED target (VNA Agilent
  // 5071B + anechoic chamber, gain-comparison, Wheeler-cap eff):
  // f0 2.43 GHz; S11min -18.002 dB; -10 dB BW 113 MHz (4.65%);
  // gain 9.623 dBi, directivity 9.775 dBi, efficiency 70% — ALL
  // THREE SOFT ONLY (Table 4 measured triple is internally
  // inconsistent: gain/D imply 96.6% eff vs tabulated 70%).
  // No measured Zin (only the 50 ohm design intent). Design f0
  // is 2.45 GHz — the validation target is the MEASURED 2.43 GHz.
  // Sim (IE3D, infinite ground) for contrast only: f0 2.44 GHz,
  // BW 87.31 MHz, gain 7.73 dBi.
  // Geometry (flat no-superstrate case §4 ONLY — bending /
  // superstrate data §5/§6 are a different configuration):
  // patch L 47.9 mm (resonant dimension, generator x) x W 55.43
  // mm (generator y), copper 0.1 mm; substrate/ground 120x120 mm
  // (fabric = ground size, §3 text; the paper's simulation used
  // an INFINITE ground — model the FABRICATED 120x120 mm);
  // polyester er 1.44, tanD 0.01, h 2.85 mm; ground copper
  // 0.5 mm (both metals PEC sheets in the model).
  // FEED POSITION — SOLVED, not measured (the one hard gap,
  // handled openly): the paper states only "the feed position
  // is optimized to get good matching characteristics (50 ohm
  // impedance) at the center frequency" — no numeric offset
  // anywhere. SOLVED by the R1 method (coordinator, 2026-11-08,
  // before any solve): Balanis Rin(rho) = Rin(edge)·cos²(pi·rho/L)
  // with Rin(edge) from the slot conductances — G1 = 1.976 mS,
  // G12 = 0.223 mS (eps_eff = 1.393, f = 2.43 GHz) → Rin(edge) =
  // 227.3 ohms → rho = 16.51 mm from the edge → probe offset
  // 7.44 mm from patch centre along L. FROZEN: probeX = -7.44 mm
  // (generator convention, toward the -x edge; +/- edge is a
  // mirror, physics-identical). Sensitivity: Rin(edge) ±20% →
  // offset 6.75–8.42 mm. Photo cross-check (R2): Fig. 2 probe
  // dot visibly left-of-centre, consistent with ~7 mm.
  // CONSEQUENCE, recorded: S11min is PARTLY FITTED (the offset
  // was chosen for the paper's 50 ohm design intent, not
  // measured) — f0 and BW remain genuine predictions. Do NOT
  // re-tune the offset to hit -18 dB.
  // FEED-MODEL DELTA (report with any result): our coax port's
  // 1.3 mm square pin matches the paper's 1.3 mm inner conductor;
  // outer is round Ø 4.1 mm vs our square PTFE/frame (2.2/3.2 mm
  // half-widths) — small.
  // CAVEATS (specs §14): er/tanD are AUTHOR-MEASURED (resonance
  // method, [14]), not datasheet values — a tolerance source.
  // Stitched fabric stack may contain micro air gaps (effective
  // er is a stack average). Measured BW criterion: "-10 dB" is
  // stated explicitly only for the simulated BW; the measured
  // column is the same "impedance bandwidth" from the same S11
  // plots — inferred, low risk.
  // PASS-BAR ADAPTATION (in the freeze): frequency ±3% of
  // measured 2.43 GHz (2.357–2.503 GHz); Rin 50±25 ohms, Xin
  // 0±15 ohms, S11min −12..−30 dB; BW bar is the paper's own
  // 113 MHz (4.65% fractional); gain/D/eff bars are the paper's
  // measured values as SOFT targets only (campaign gain bar
  // 2.6–5 dBi does NOT apply — high-gain textile patch, D ~9.8
  // dBi class).
  // MESH: the AN-SOF graded tiling pattern, with the ring edge
  // widened to 35 mm (patch half-Y 27.715 mm exceeds the 25 mm
  // default — see the ringHalf note on GradedParams) and the
  // centre hint coarsened to 1.25 mm (see centerHintMm note:
  // 0.625 mm cost 2.33M tets / ~2.7M DOF). Centre tile 1.25 mm
  // lateral, ring 1.25 mm, outer 2.5 mm; z hint = h = 2.85 mm,
  // but the 1 mm pin hint already forces 1 mm planes through
  // the substrate, so 3 z-layers; air stays at the 5 mm default;
  // radiation padding 30 mm (default, as in every other
  // campaign leg).
  const TT_H = 0.00285;
  const TT_G = 0.12;
  const TT_L = 0.0479; // patch, generator-x (resonant dimension)
  const TT_W = 0.05543; // patch, generator-y
  const TT_ER = 1.44;
  const TT_TAND = 0.01;
  const subHalfT = TT_G / 2;
  const probeXT = -0.00744; // FROZEN, solved (see above)
  const zLayersT = parseInt(process.env.TEXTILE_Z_LAYERS ?? "1", 10);
  const gradedT = gradedSubstrateEntities({
    subHalf: subHalfT,
    patchHalfX: TT_L / 2,
    patchHalfY: TT_W / 2,
    probeX: probeXT,
    h: TT_H,
    material: "polyester",
    ringHalf: 35 / 1000,
    centerHintMm: 1.25,
    zLayers: zLayersT,
  });
  const groundT = (suffix: string, center: [number, number, number], size: [number, number]): Ent => ({
    id: `ground_${suffix}`,
    kind: "sheetRect",
    center: [center[0], center[1], 0],
    size,
    normal: [0, 0, 1],
    material: "copper",
  });
  const entsT: Ent[] = [
    ...gradedT.ents,
    ...coaxEntities(probeXT, TT_H, false),
    groundT("l", [(probeXT - HALF_OUTER - subHalfT) / 2, 0, 0], [subHalfT + probeXT - HALF_OUTER, TT_G]),
    groundT("r", [(probeXT + HALF_OUTER + subHalfT) / 2, 0, 0], [subHalfT - probeXT - HALF_OUTER, TT_G]),
    groundT("f", [probeXT, (-subHalfT - HALF_OUTER) / 2, 0], [HALF_OUTER * 2, subHalfT - HALF_OUTER]),
    groundT("b", [probeXT, (HALF_OUTER + subHalfT) / 2, 0], [HALF_OUTER * 2, subHalfT - HALF_OUTER]),
    {
      id: "patch",
      kind: "sheetRect",
      center: [0, 0, TT_H],
      size: [TT_L, TT_W],
      normal: [0, 0, 1],
      material: "copper",
    },
  ];
  const meshHintsT = [...gradedT.hints, ...coaxHints()];
  if (zLayersT > 1) {
    const zCapT = TT_H / zLayersT;
    for (const hint of meshHintsT) {
      hint.max_size_by_axis_m = {
        ...hint.max_size_by_axis_m,
        z: Math.min(hint.max_size_by_axis_m?.z ?? Infinity, zCapT),
      };
    }
  }
  const irT: ModelIR = {
    version: 1,
    paramSchemaVersion: 1,
    materials: [
      { name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 },
      { name: "polyester", epsilon_r: TT_ER, mu_r: 1, loss_tangent: TT_TAND },
      { name: "ptfe", epsilon_r: EPS_PTFE, mu_r: 1 },
    ],
    entities: entsT,
    ports: [],
    boundaries: [{ kind: "radiation", padding_m: PADDING_M }],
    meshHints: meshHintsT,
  };
  const metadataT: Record<string, unknown> = {
    radiation_padding_mm: PADDING_MM,
    textile24_reference: {
      paper: "Sankaralingam & Gupta, Progress In Electromagnetics Research B 22, 2010, pp. 53-71, DOI 10.2528/PIERB10032705",
      case: "flat no-superstrate, section 4 ONLY (bending/superstrate sections 5/6 are a different configuration)",
      substrate_mm: [TT_G * 1000, TT_G * 1000, TT_H * 1000],
      substrate_er: TT_ER,
      substrate_tand: TT_TAND,
      substrate_material: "polyester fabric",
      er_tand_flag: "AUTHOR-MEASURED (resonance method, ref [14]), not datasheet values — a tolerance source; stitched stack may contain micro air gaps",
      patch_mm: [TT_L * 1000, TT_W * 1000],
      ground_mm: [TT_G * 1000, TT_G * 1000],
      ground_status: "fabricated 120x120 mm modelled; paper's simulation used an INFINITE ground",
      copper_patch_mm: 0.1,
      copper_ground_mm: 0.5,
      probe_inner_mm: 1.3,
      probe_outer_mm: 4.1,
      probe_offset_mm: probeXT * 1000,
      probe_offset_status: "SOLVED by R1 (Balanis cos^2 law, Rin(edge) 227.3 ohms from G1=1.976 mS, G12=0.223 mS, eps_eff=1.393 at 2.43 GHz); NOT measured — paper states only 'optimized to get 50 ohm'; sensitivity 6.75-8.42 mm (Rin(edge) +/-20%); Fig. 2 photo cross-check consistent with ~7 mm",
      s11min_caveat: "PARTLY FITTED — offset chosen for the paper's 50 ohm design intent, not measured; f0 and BW remain genuine predictions; do NOT re-tune to hit -18 dB",
      feed_mapping: "paper coax probe mapped to our coax port at probeX; our 1.3 mm square pin matches the paper's 1.3 mm inner conductor; outer is round Dia 4.1 mm vs our square PTFE/frame (2.2/3.2 mm half-widths) — small",
      ring_mm: 35,
      ring_status: "graded tiling ring edge widened from the 25 mm default (patch half-Y 27.715 mm exceeds it)",
      target_measured: { f0_ghz: 2.43, s11_db: -18.002, bw_mhz: 113, gain_dbi: 9.623, directivity_dbi: 9.775, efficiency_pct: 70 },
      target_gain_note: "gain/D/eff SOFT ONLY — Table 4 measured triple internally inconsistent (gain/D imply 96.6% eff vs tabulated 70%)",
      target_sim_ie3d: { f0_ghz: 2.44, bw_mhz: 87.31, gain_dbi: 7.73 },
      pass_bar: "frequency +-3% of measured 2.43 GHz (2.357-2.503); Rin 50+-25, Xin 0+-15; S11min -12..-30 dB; BW bar = paper's own 113 MHz (4.65% fractional); gain/D/eff soft only (campaign gain bar 2.6-5 dBi does NOT apply)",
    },
    coax_port: {
      center: [probeXT, 0],
      z_port: -COAX_L,
      z_ref: -0.00025,
      half_pin: HALF_PIN,
      half_diel: HALF_DIEL,
      eps_diel: EPS_PTFE,
    },
    exclude_boxes: [excludeBelow(probeXT)],
  };
  const freqsT = (process.env.COAX_FREQS ?? "2300,2380,2430,2480,2550").split(",").map((s) => parseInt(s, 10));
  console.log(
    `textile24 geometry check: patch=${TT_L * 1000}x${TT_W * 1000} mm substrate=${TT_G * 1000}x${TT_G * 1000} mm h=${TT_H * 1000} mm er=${TT_ER} tand=${TT_TAND} probeX=${probeXT * 1000} mm (7.44 mm from centre, 16.51 mm from -x edge) ring=35 mm`,
  );
  pack(irT, freqsT, metadataT, path.join(outBase, `textile24${PAD_SUFFIX}${FF_SUFFIX}`), probeXT);
} else {
  throw new Error(`unknown COAX_MODE ${MODE}`);
}
