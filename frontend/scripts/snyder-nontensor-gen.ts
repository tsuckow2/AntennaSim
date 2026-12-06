/**
 * Non-tensor Snyder generator (round 18, milestone 1).
 *
 * Builds the SAME snyder-graded ModelIR as `snyder-coax-gen.ts`
 * (COAX_MODE=snyder-graded, SNYDER_EDGE_STRIP_MODE=gxonly, strip 0.25 mm,
 * hint 0.2083 mm, L5, az2.0) — the IR construction below is copied from
 * that generator, not imported from it (the script executes on import) —
 * then meshes it with either the tensor mesher (NT_MESHER=0, the fidelity
 * gate: the .req must be byte-identical to the known tensor gxonly mesh)
 * or the non-tensor mesher (NT_MESHER=1).
 *
 * Usage:
 *   npx esbuild scripts/snyder-nontensor-gen.ts --bundle --platform=node \
 *     --format=cjs --outfile=/tmp/nt-gen.cjs
 *   NT_MESHER=0 COAX_FREQS=2400 node /tmp/nt-gen.cjs   # fidelity gate
 *   NT_MESHER=1 COAX_FREQS=2400 node /tmp/nt-gen.cjs   # non-tensor mesh
 *
 * Env (same names/semantics as snyder-coax-gen.ts): SNYDER_Z_LAYERS,
 * COAX_AIR_Z_MM, COAX_AIR_XY_MM (round 24: airbox x/y hint, refines
 * the whole outer air ring in the footprint), SNYDER_EDGE_STRIP_MM,
 * SNYDER_EDGE_STRIP_HINT_MM, SNYDER_EDGE_STRIP_MODE, SNYDER_ER,
 * COAX_FREQS.
 */
import * as fs from "node:fs";
import * as path from "node:path";
import type { ModelIR } from "../src/dsl/model-ir";
import { buildFEMMesh, FEM_ATTR_PORT_NEGATIVE, FEM_ATTR_PORT_POSITIVE } from "../src/engine/mesh";
import { buildNonTensorFEMMesh } from "../src/engine/nontensor-mesh";
import { packHcurlPointRequest } from "../src/engine/wasm/hcurl-abi";

const NT_MESHER = process.env.NT_MESHER === "1";
// Round-37 variant A (item-13 separation): NT_PIN_BARRIER=1 makes the
// probe box's x/y edges merge barriers in the non-tensor mesher, so
// the footprint triangulation conforms to the pin square. Unset =
// byte-identical to before (fidelity gate: M3 regen md5 d2401ab9…).
const PIN_BARRIER = process.env.NT_PIN_BARRIER === "1";
if (PIN_BARRIER) console.log("pin-barrier: probe edges are merge barriers (round-37 variant A)");
// Round-38 variant D (item-13 (3) test): NT_DIAG_FLIP=1 reverses the
// M2 global vertex order in the non-tensor mesher, flipping every
// prism-split diagonal. Unset = byte-identical to before (fidelity
// gate: M3 regen md5 d2401ab9…).
const DIAG_FLIP = process.env.NT_DIAG_FLIP === "1";
if (DIAG_FLIP) console.log("diag-flip: M2 global vertex order reversed (round-38 variant D)");
// Round-40 candidate-4 test (item-13): NT_PATCH_EDGE_NODES=1 inserts
// the patch sheet's edge coordinates as extra grid lines in the
// non-tensor mesher, so the footprint triangulation conforms to the
// radiating edges (x = +/-14.1042). Unset = byte-identical to before
// (fidelity gate: M3 regen md5 d2401ab9…).
// Round-41 variant 4b: NT_PATCH_EDGE_NODES=patch inserts those lines
// ONLY into tiles overlapping the patch sheet's rectangle, so the
// ring/outer/air triangulation along the patch-edge lines is untouched
// (separates pure 1/L scaling error from full-range line-insertion
// side-effects). Same fidelity gate applies when unset.
const PATCH_EDGE_NODES: boolean | "patch" =
  process.env.NT_PATCH_EDGE_NODES === "1"
    ? true
    : process.env.NT_PATCH_EDGE_NODES === "patch"
      ? "patch"
      : false;
if (PATCH_EDGE_NODES) {
  console.log(
    `patch-edge-nodes: sheet edges are constrained grid lines (round-40 candidate 4${PATCH_EDGE_NODES === "patch" ? ", patch-range only (round-41 variant 4b)" : ""})`,
  );
}
// Round-42 candidate-5 test (item-13): NT_COAX_FINE=1 halves the
// coax hints (probe/ptfe 0.5->0.25 mm xy, frame 1.0->0.5 mm xy; z
// hints unchanged), on the outfix base (NT_PATCH_EDGE_NODES=1).
// RESOLUTION test, not a matching test: the tensor's coax excess is
// dominated by the 6-tet vs 3-tet split rule (structural), so the
// test is whether finer feed-region discretisation moves Zin/f0
// toward D2. Entanglement (owned): the hint change also refines the
// SUBSTRATE cells in the coax xy-footprint (the nt cell hint is the
// min over ALL boxes covering the cell centre, regardless of z) —
// the variant is a "feed-region hint refinement", not "coax-only".
// Unset = byte-identical to before (fidelity gate: M3 regen md5
// d2401ab9…; full-outfix regen md5 ea40043c…).
const COAX_FINE = process.env.NT_COAX_FINE === "1";
if (COAX_FINE) {
  console.log("coax-fine: coax hints halved in xy (probe/ptfe 0.25 mm, frame 0.5 mm; round-42 candidate 5)");
}
// Round-43 candidate-8 test (item-13): NT_PATCH_HINT_MM=<mm> overrides
// the patch-interior (centre-tile) hint, default 0.625 mm, on the
// outfix base (NT_PATCH_EDGE_NODES=1). RESOLUTION test, not a matching
// test: D2 resolves the patch interior with +10.0% tets at identical
// realised spacing, so the test is whether finer patch-interior
// resolution moves Zin/f0 toward D2. Entanglement (owned): the band
// tiles' y-hint IS the centre hint, so the bands' y-subdivision refines
// too (band x-hint 0.2083 untouched); the pin-square faces are set by
// the 0.5 mm coax hints via the min-rule, unchanged while the override
// stays above 0.5 mm. Unset = byte-identical to before (fidelity gate:
// M3 regen md5 d2401ab9…; full-outfix regen md5 ea40043c…). Range
// guard: a value >= 0.625 mm would not be a refinement, and <= 0.5 mm
// would start moving the pin-square cells' min-rule hint.
const PATCH_HINT_MM = process.env.NT_PATCH_HINT_MM
  ? parseFloat(process.env.NT_PATCH_HINT_MM)
  : undefined;
if (PATCH_HINT_MM !== undefined) {
  if (!(PATCH_HINT_MM > 0.5 && PATCH_HINT_MM < 0.625)) {
    throw new Error(`NT_PATCH_HINT_MM=${PATCH_HINT_MM} must satisfy 0.5 < H < 0.625`);
  }
  console.log(`patch-fine: centre hint ${PATCH_HINT_MM} mm (round-43 candidate 8)`);
}
// Round-44 candidate-10 test (item-13): NT_PIN_AXIS_STRADDLE=1 centres
// the coax hole between node planes like the tensor, on the outfix base
// (NT_PATCH_EDGE_NODES=1). DECOMPOSITION test, not a closer: the nt mesh
// puts the pin axis ON a node plane (4,928 nodes on x = cx in the
// outfix, 0 in D2) because the ptfe-column tiles x [cx-2.2, cx+2.2] mm
// (width 4.4 mm, symmetric about cx) subdivide under the centre hint
// 0.625 mm into nx = ceil(4.4/0.625) = 8 (EVEN) cells of 0.55 mm, so
// grid line k=4 lands exactly on cx — in every y-band tile of the
// column except the probe row, which already straddles (0.5 mm hint,
// 9 cells, lines at cx+/-0.2444 mm). With the flag, the substrate
// boxes spanning the column are split at x = cx+/-2.2 mm (arrangement
// lines that already exist from the ptfe box edges, so no tile extent
// changes) and the inner pieces carry x-hint 0.5 mm (y/z hints
// unchanged), so the column subdivides into 9 (ODD) cells of 0.4889 mm
// — the same grid as the probe-row tile — and no node plane sits on cx
// anywhere. The pin/ptfe/frame boxes are untouched; outline, bands,
// patch extent, and z are untouched. Entanglement (owned): the column
// gains one x-cell (8->9), ~+1.8% patch tets — a density perturbation
// bounded by the (8) null result. Unset = byte-identical to before
// (fidelity gate: M3 regen md5 d2401ab9…; full-outfix regen md5
// ea40043c…).
const PIN_AXIS_STRADDLE = process.env.NT_PIN_AXIS_STRADDLE === "1";
if (PIN_AXIS_STRADDLE) {
  console.log("pin-axis-straddle: ptfe column x-hint 0.5 mm, hole straddles planes (round-44 candidate 10)");
}
// Round-45 candidate (9-structure) test (item-13): NT_RING_UNIFORM_DIAG=1
// makes the ring/fringing triangulation use the UNIFORM SW-NE diagonal
// (D2's direction) instead of the non-tensor checkerboard parity, on the
// outfix base (NT_PATCH_EDGE_NODES=1). STRUCTURE test, not a density
// test: the (9) density form is closed by round 43 (ring +0.4% vs D2,
// f0 unmoved) and the (10) null proves footprint node layout per se is
// inert, so the test changes only WHICH diagonal joins existing ring
// nodes — zero nodes added/moved/removed, zero tet-count change. The
// flag is a mesher option (opts.ringUniformDiag, bounds computed in
// buildIR from the Snyder constants); fan/centroid-fan sub-cells,
// patch, bands, pin, outer, air, and z are unaffected. Unset =
// byte-identical to before (fidelity gate: M3 regen md5 d2401ab9…;
// full-outfix regen md5 ea40043c…).
const RING_UNIFORM_DIAG = process.env.NT_RING_UNIFORM_DIAG === "1";
if (RING_UNIFORM_DIAG) {
  console.log("ring-uniform-diag: ring clean sub-cells take the uniform SW-NE diagonal (round-45 candidate 9-structure)");
}
// Round-46 global bound test (round-45 §1.5(b)): NT_GLOBAL_UNIFORM_DIAG=1
// makes the ring + patch-interior clean sub-cells take the UNIFORM SW-NE
// diagonal (D2's direction) instead of the checkerboard parity, on the
// outfix base (NT_PATCH_EDGE_NODES=1). BOUND test, not attribution: the
// ring-only test already attributed +2.76 MHz to the ring; this bounds
// the maximum f0 movement diagonal direction alone can produce in the
// substrate-relevant footprint. Pin neighbourhood + x-edge strips
// excluded (opts.globalUniformDiag, bounds computed in buildIR from
// the Snyder constants + probeX); fan/centroid-fan sub-cells, outer,
// air, and z are unaffected. Unset = byte-identical to before
// (fidelity gate: M3 regen md5 d2401ab9…; full-outfix regen md5
// ea40043c…). Never set together with NT_RING_UNIFORM_DIAG (the
// global flag already includes the ring zone).
const GLOBAL_UNIFORM_DIAG = process.env.NT_GLOBAL_UNIFORM_DIAG === "1";
if (GLOBAL_UNIFORM_DIAG) {
  console.log("global-uniform-diag: ring + patch-interior clean sub-cells take the uniform SW-NE diagonal (round-46 bound test)");
}
// Round-48 candidate A (outer-uniform-diagonal bound test, item-13):
// NT_OUTER_UNIFORM_DIAG=1 makes the outer-substrate clean sub-cells
// (outside the ±25 mm ring square, inside the ±50.8 mm substrate)
// take the UNIFORM SW-NE diagonal (D2's direction) instead of the
// checkerboard parity, on the round-46 global-variant base
// (NT_PATCH_EDGE_NODES=1 + NT_GLOBAL_UNIFORM_DIAG=1). BOUND test:
// together with the global flag it makes EVERY substrate footprint
// clean sub-cell uniform. Pin neighbourhood + x-edge strips are
// inside the ring square and excluded automatically; fan/centroid-fan
// sub-cells, air-only footprint, and z are unaffected. Unset =
// byte-identical to before (fidelity gate: M3 regen md5 d2401ab9…;
// full-outfix regen md5 ea40043c…; global regen md5s c829ba46… /
// ae46885a…). Never set without NT_GLOBAL_UNIFORM_DIAG (the bound
// is defined on the global base).
const OUTER_UNIFORM_DIAG = process.env.NT_OUTER_UNIFORM_DIAG === "1";
if (OUTER_UNIFORM_DIAG) {
  console.log("outer-uniform-diag: outer-substrate clean sub-cells take the uniform SW-NE diagonal (round-48 candidate A)");
}
// Round-50 candidate B' (strip clean-quad uniform-diagonal, item-13):
// NT_STRIP_UNIFORM_DIAG=1 makes the gxonly x-edge-strip-band clean
// sub-cells (both halves, |x| in [13.8542, 14.3542] mm, |y| <=
// 18.7895 mm) take the UNIFORM SW-NE diagonal (D2's direction)
// instead of the checkerboard parity, on the round-46 global-variant
// base (NT_PATCH_EDGE_NODES=1 + NT_GLOBAL_UNIFORM_DIAG=1). The strip
// band was excluded from EVERY prior uniform flag (r45 ring, r46
// global, r48 outer all exclude the xband by design) — these 496
// clean quads (r49 census) are the last substrate footprint clean
// sub-cells still on the checkerboard. Same nodes, same triangle/tet
// counts — only which diagonal joins existing strip nodes changes.
// Fan/centroid-fan sub-cells (0 in the strip band, r49 census),
// pin neighbourhood, patch, ring, outer, air, and z are unaffected.
// Unset = byte-identical to before (fidelity gate: M3 regen md5
// d2401ab9…; full-outfix regen md5 ea40043c…; global regen md5
// ae46885a…). Never set without NT_GLOBAL_UNIFORM_DIAG (the
// candidate is defined on the global base).
const STRIP_UNIFORM_DIAG = process.env.NT_STRIP_UNIFORM_DIAG === "1";
if (STRIP_UNIFORM_DIAG) {
  console.log("strip-uniform-diag: x-edge-strip clean sub-cells take the uniform SW-NE diagonal (round-50 candidate B')");
}
// Round-49 candidate B (strip/patch fan-corner flip, item-13):
// NT_FAN_CORNER_FLIP=1 makes fan sub-cells centred in the patch rect
// or the x-edge-strip band (pin neighbourhood excluded) take the LAST
// clean corner as fan apex instead of the first, on the round-46
// global-variant base (NT_PATCH_EDGE_NODES=1 + NT_GLOBAL_UNIFORM_DIAG=1).
// Same nodes, same triangle/tet counts, same sub-cell areas — only the
// fan apex changes. Fan cells with <2 clean corners and centroid-fan
// cells are unchanged. Unset = byte-identical to before (fidelity
// gate: M3 regen md5 d2401ab9…; full-outfix regen md5 ea40043c…;
// global regen md5 ae46885a…). NT_FAN_CENSUS=1 records every
// fan/centroid-fan sub-cell (diagnostic only, never changes the mesh)
// and writes it to NT_DUMP_FAN_CENSUS when set.
const FAN_CORNER_FLIP = process.env.NT_FAN_CORNER_FLIP === "1";
if (FAN_CORNER_FLIP) {
  console.log("fan-corner-flip: patch/strip fan sub-cells take the last clean corner as fan apex (round-49 candidate B)");
}
const FAN_CENSUS = process.env.NT_FAN_CENSUS === "1";
if (FAN_CENSUS) {
  console.log("fan-census: recording every fan/centroid-fan sub-cell (round-49 candidate B scoping)");
}
// Round-51 candidate W (weld tolerance, item-13): NT_WELD_TOL_MM
// overrides the 0.15 mm node-weld tolerance (millimetres, must be
// > 0). Smaller values leave drift pairs unwelded (sliver fan
// triangles — the round-18 divergence mode); the quality gates,
// not the flag, decide whether the variant is runnable. The only
// safe upward direction is closed: the smallest legitimate node
// spacing is 0.1667 mm, so any tolerance >= 0.1667 mm would weld
// legitimate strip nodes — values above 0.16 mm are refused.
// NT_WELD_CENSUS=1 records every weld cluster (diagnostic only)
// and writes it to NT_DUMP_WELD_CENSUS when set. Unset =
// byte-identical to before (fidelity gate: M3 regen md5 d2401ab9…;
// full-outfix regen md5 ea40043c…; global regen md5 ae46885a…).
const WELD_TOL_MM_RAW = process.env.NT_WELD_TOL_MM;
const WELD_TOL_MM = WELD_TOL_MM_RAW === undefined ? undefined : Number(WELD_TOL_MM_RAW);
if (WELD_TOL_MM !== undefined && !(WELD_TOL_MM > 0 && WELD_TOL_MM <= 0.16)) {
  throw new Error(`invalid NT_WELD_TOL_MM=${WELD_TOL_MM_RAW} (want 0 < tol <= 0.16 mm)`);
}
if (WELD_TOL_MM !== undefined) {
  console.log(`weld-tol: node-weld tolerance overridden to ${WELD_TOL_MM} mm (round-51 candidate W)`);
}
const WELD_CENSUS = process.env.NT_WELD_CENSUS === "1";
if (WELD_CENSUS) {
  console.log("weld-census: recording every weld cluster (round-51 candidate W scoping)");
}
// Round-51 candidate P (M2-order permutation, item-13):
// NT_PRISM_ORDER=yx replaces the M2 global vertex order (node
// index) with lexicographic (y, x) order for the prism-split rule,
// on the round-46 global-variant base. Same nodes, same triangle/
// tet counts, same volumes — only which space diagonal splits each
// prism changes. The (3) reversal test bounds this family: reversing
// every split moved X by 0.011 Ω at 2400 MHz, so a partial-order
// permutation is expected at the ≲0.05 MHz f0 level. Unset =
// byte-identical to before (fidelity gate: M3 regen md5 d2401ab9…;
// full-outfix regen md5 ea40043c…; global regen md5 ae46885a…).
// Must not combine with NT_DIAG_FLIP (confounded variant; the
// mesher throws).
// Round-52 candidate P2 (transpose of P): NT_PRISM_ORDER=xy orders
// by (x, y) instead of (y, x). Same base, same gates, same shape.
const PRISM_ORDER_RAW = process.env.NT_PRISM_ORDER;
if (PRISM_ORDER_RAW !== undefined && PRISM_ORDER_RAW !== "yx" && PRISM_ORDER_RAW !== "xy" && PRISM_ORDER_RAW !== "index") {
  throw new Error(`invalid NT_PRISM_ORDER=${PRISM_ORDER_RAW} (want yx|xy|index)`);
}
const PRISM_ORDER = PRISM_ORDER_RAW === "yx" || PRISM_ORDER_RAW === "xy" ? PRISM_ORDER_RAW : undefined;
if (PRISM_ORDER === "yx") {
  console.log("prism-order: M2 prism-split rule uses (y, x) node order (round-51 candidate P)");
}
if (PRISM_ORDER === "xy") {
  console.log("prism-order: M2 prism-split rule uses (x, y) node order (round-52 candidate P2)");
}
// Round-53 candidate P-subset (zone-restricted prism order, item-13):
// NT_PRISM_ORDER_ZONE=patch restricts the NT_PRISM_ORDER permutation
// to the patch zone (patch rectangle minus the pin box, which stays on
// index order so the port construction is held fixed). Round-54
// candidate P4 (complement test): NT_PRISM_ORDER_ZONE=complement
// restricts it to everything OUTSIDE the patch rectangle (the pin box
// is inside the patch rectangle, so it stays on index order too).
// Round-55 candidates: NT_PRISM_ORDER_ZONE=ring (P5: the ring zone —
// inside the +/-25 mm ring square but outside the patch rectangle)
// and NT_PRISM_ORDER_ZONE=outer (P6: the outer-substrate zone — inside
// the +/-50.8 mm substrate square but outside the ring square; air
// nodes stay on index order).
// The restriction is a hybrid TOTAL order on nodes (in-zone by
// coordinate, out-of-zone by index, in-zone first), so the split rule
// keeps its acyclicity proof (fallback 0) and every shared edge keeps
// one diagonal (the mesh stays conforming) — see the mesher note.
// Requires NT_PRISM_ORDER=yx|xy. Only "patch", "complement", "ring"
// and "outer" are implemented.
const PRISM_ORDER_ZONE_RAW = process.env.NT_PRISM_ORDER_ZONE;
if (PRISM_ORDER_ZONE_RAW !== undefined && PRISM_ORDER_ZONE_RAW !== "patch" && PRISM_ORDER_ZONE_RAW !== "complement" && PRISM_ORDER_ZONE_RAW !== "ring" && PRISM_ORDER_ZONE_RAW !== "outer") {
  throw new Error(`invalid NT_PRISM_ORDER_ZONE=${PRISM_ORDER_ZONE_RAW} (want patch|complement|ring|outer)`);
}
const PRISM_ORDER_ZONE = PRISM_ORDER_ZONE_RAW === "patch" || PRISM_ORDER_ZONE_RAW === "complement" || PRISM_ORDER_ZONE_RAW === "ring" || PRISM_ORDER_ZONE_RAW === "outer" ? PRISM_ORDER_ZONE_RAW : undefined;
if (PRISM_ORDER_ZONE && !PRISM_ORDER) {
  throw new Error("NT_PRISM_ORDER_ZONE requires NT_PRISM_ORDER=yx|xy");
}
if (PRISM_ORDER_ZONE === "patch") {
  console.log(`prism-order-zone: ${PRISM_ORDER} order restricted to the patch zone (patch rect minus pin box, round-53 candidate P-subset)`);
}
if (PRISM_ORDER_ZONE === "complement") {
  console.log(`prism-order-zone: ${PRISM_ORDER} order restricted to the complement zone (everything outside the patch rect, round-54 candidate P4)`);
}
if (PRISM_ORDER_ZONE === "ring") {
  console.log(`prism-order-zone: ${PRISM_ORDER} order restricted to the ring zone (ring square minus patch rect, round-55 candidate P5)`);
}
if (PRISM_ORDER_ZONE === "outer") {
  console.log(`prism-order-zone: ${PRISM_ORDER} order restricted to the outer-substrate zone (substrate square minus ring square, round-55 candidate P6)`);
}
const HALF_PIN = 0.00065;
const HALF_DIEL = 0.0022;
const HALF_OUTER = 0.0032;
const COAX_L = 0.006;
const EPS_PTFE = 2.1;
const H = 0.001575;
const G = 0.1016;
const L = 0.0282084;
const W = 0.0375789;
const FEED_FROM_EDGE = 0.0075658;
// Round-27 feed-centred discriminator (M8): COAX_FEED_CENTER=1 puts the
// coax at x=0 (patch centre) instead of the Snyder inset. When unset
// probeX is the Snyder inset (-6.5384 mm), exactly as before.
const FEED_CENTER = process.env.COAX_FEED_CENTER === "1";
const probeX = FEED_CENTER ? 0 : -L / 2 + FEED_FROM_EDGE;
const subHalf = G / 2;
const MESH_M = 0.005;
const PADDING_M = 0.03;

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
  ents.push({
    id: "probe",
    kind: "box",
    center: [cx, 0, (zTop - COAX_L) / 2],
    size: [HALF_PIN * 2, HALF_PIN * 2, zTop + COAX_L],
    material: "copper",
  });
  ents.push(...splitAround("ptfe", cx, HALF_PIN, HALF_DIEL, -COAX_L / 2, COAX_L, "ptfe"));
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

interface GradedParams {
  subHalf: number;
  patchHalfX: number;
  patchHalfY: number;
  probeX: number;
  h: number;
  material: string;
  ringHalf?: number;
  centerHintMm?: number;
  zLayers?: number;
  // Round-26 ghost mirror (M7): mirror the centre-tile pin split about
  // x=0 as well (see buildIR). When unset the centre tile is split
  // around the real pin only, exactly as before.
  ghostMirror?: boolean;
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
        const mk = (suffix: string, center: [number, number, number], size: [number, number, number]): Ent => ({
          id: `${id}_${suffix}`,
          kind: "box",
          center,
          size,
          material: p.material,
        });
        const midX = (x0 + cx - HALF_PIN) / 2;
        const midXR = (cx + HALF_PIN + x1) / 2;
        const pieces: [string, [number, number, number], [number, number, number]][] = [
          ["l", [midX, (y0 + y1) / 2, p.h / 2], [cx - HALF_PIN - x0, y1 - y0, p.h]],
          ["r", [midXR, (y0 + y1) / 2, p.h / 2], [x1 - cx - HALF_PIN, y1 - y0, p.h]],
          ["f", [cx, (y0 - HALF_PIN) / 2, p.h / 2], [HALF_PIN * 2, -HALF_PIN - y0, p.h]],
          ["b", [cx, (HALF_PIN + y1) / 2, p.h / 2], [HALF_PIN * 2, y1 - HALF_PIN, p.h]],
        ];
        if (p.ghostMirror) {
          // Mirror the pin split about x=0 inside the centre tile: the
          // "r" piece [cx+HP, x1] is re-partitioned around cx' = -cx
          // into a middle piece, a far-east piece, and ghost f/b
          // strips. All fr4, same hints — the partition is mesh-only.
          const cxm = -cx;
          const midM = (cx + HALF_PIN + cxm - HALF_PIN) / 2;
          const midRR = (cxm + HALF_PIN + x1) / 2;
          pieces[1] = ["m", [midM, (y0 + y1) / 2, p.h / 2], [cxm - HALF_PIN - cx - HALF_PIN, y1 - y0, p.h]];
          pieces.push(
            ["r", [midRR, (y0 + y1) / 2, p.h / 2], [x1 - cxm - HALF_PIN, y1 - y0, p.h]],
            ["gf", [cxm, (y0 - HALF_PIN) / 2, p.h / 2], [HALF_PIN * 2, -HALF_PIN - y0, p.h]],
            ["gb", [cxm, (HALF_PIN + y1) / 2, p.h / 2], [HALF_PIN * 2, y1 - HALF_PIN, p.h]],
          );
        }
        for (const [suffix, center, size] of pieces) ents.push(mk(suffix, center, size));
        for (const [suffix] of pieces) {
          hints.push({ region: `${id}_${suffix}`, max_size_m: MESH_M, max_size_by_axis_m: { x: hx, y: hy, z: zHint } });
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

function coaxHints(): Hint[] {
  const hints: Hint[] = [];
  // Round-42 candidate 5 (NT_COAX_FINE=1): halve the coax hints in
  // xy only (probe/ptfe 0.5->0.25 mm, frame 1.0->0.5 mm); z unchanged.
  const fine = COAX_FINE
    ? { x: 0.00025, y: 0.00025, z: 0.001 }
    : { x: 0.0005, y: 0.0005, z: 0.001 };
  const frame = COAX_FINE
    ? { x: 0.0005, y: 0.0005, z: 0.0015 }
    : { x: 0.001, y: 0.001, z: 0.0015 };
  hints.push({ region: "probe", max_size_m: MESH_M, max_size_by_axis_m: fine });
  for (const p of ["ptfe_l", "ptfe_r", "ptfe_f", "ptfe_b"]) {
    hints.push({ region: p, max_size_m: MESH_M, max_size_by_axis_m: fine });
  }
  for (const p of ["frame_l", "frame_r", "frame_f", "frame_b"]) {
    hints.push({ region: p, max_size_m: MESH_M, max_size_by_axis_m: frame });
  }
  return hints;
}

// Round-26 ghost mirror (M7): mesh-only mirror of the coax arrangement
// at cx' = -probeX. Air boxes at z in [-COAX_L, 0] only — never through
// the substrate — so they contribute arrangement lines + hints identical
// to the real coax footprints (same (hx,hy) pattern, mirrored) without
// changing any physics. The "air" material is inert (eps 1, mu 1).
function ghostEntities(cx: number): Ent[] {
  const ents: Ent[] = [];
  ents.push({
    id: "ghost_probe",
    kind: "box",
    center: [cx, 0, -COAX_L / 2],
    size: [HALF_PIN * 2, HALF_PIN * 2, COAX_L],
    material: "air",
  });
  ents.push(...splitAround("ghost_ptfe", cx, HALF_PIN, HALF_DIEL, -COAX_L / 2, COAX_L, "air"));
  ents.push(...splitAround("ghost_frame", cx, HALF_DIEL, HALF_OUTER, -COAX_L / 2, COAX_L, "air"));
  return ents;
}

function ghostHints(): Hint[] {
  const hints: Hint[] = [];
  const fine = { x: 0.0005, y: 0.0005, z: 0.001 };
  hints.push({ region: "ghost_probe", max_size_m: MESH_M, max_size_by_axis_m: fine });
  for (const p of ["ghost_ptfe_l", "ghost_ptfe_r", "ghost_ptfe_f", "ghost_ptfe_b"]) {
    hints.push({ region: p, max_size_m: MESH_M, max_size_by_axis_m: fine });
  }
  for (const p of ["ghost_frame_l", "ghost_frame_r", "ghost_frame_f", "ghost_frame_b"]) {
    hints.push({ region: p, max_size_m: MESH_M, max_size_by_axis_m: { x: 0.001, y: 0.001, z: 0.0015 } });
  }
  return hints;
}

function excludeBelow(cx: number): number[] {
  return [cx - HALF_OUTER, -HALF_OUTER, -PADDING_M - 0.002, cx + HALF_OUTER, HALF_OUTER, -COAX_L];
}

// ---- snyder-graded IR (gxonly edge strip), copied branch from snyder-coax-gen.ts
function buildIR(): {
  ir: ModelIR;
  metadata: Record<string, unknown>;
  outName: string;
  ringDiagBounds: { patchHalfX: number; patchHalfY: number; ringHalf: number; xbandLo: number; xbandHi: number };
} {
  const ER = parseFloat(process.env.SNYDER_ER ?? "4.4");
  // Round-26 ghost mirror (M7): COAX_GHOST_MIRROR=1 adds mesh-only
  // mirrored coax arrangement lines + a ground_r split (see below).
  // When unset every branch below takes the original path.
  const GHOST = process.env.COAX_GHOST_MIRROR === "1";
  if (GHOST) console.log(`ghost-mirror: mirrored coax arrangement at x=${-probeX * 1000} mm + ground_r split`);
  // Round-27 feed-centred discriminator (M8): the ghost at -probeX would
  // coincide with the real coax when the feed is centred — fail loudly.
  if (GHOST && FEED_CENTER) throw new Error("COAX_GHOST_MIRROR=1 and COAX_FEED_CENTER=1 are incompatible");
  if (FEED_CENTER) console.log(`feed-centre: coax at x=0 mm (Snyder inset moved from -6.5384 mm)`);
  const zLayers = parseInt(process.env.SNYDER_Z_LAYERS ?? "5", 10);
  const gradedSub = gradedSubstrateEntities({
    subHalf,
    patchHalfX: L / 2,
    patchHalfY: W / 2,
    probeX,
    h: H,
    material: "fr4",
    zLayers,
    centerHintMm: PATCH_HINT_MM,
    ghostMirror: GHOST,
  });
  const STRIP = (parseFloat(process.env.SNYDER_EDGE_STRIP_MM ?? "0.25") || 0.25) / 1000;
  const STRIP_HINT =
    (parseFloat(process.env.SNYDER_EDGE_STRIP_HINT_MM ?? "0.20833333333333334") || 0.20833333333333334) / 1000;
  const STRIP_MODE = process.env.SNYDER_EDGE_STRIP_MODE ?? "gxonly";
  const xSplits = [-L / 2 - STRIP, -L / 2 + STRIP, L / 2 - STRIP, L / 2 + STRIP];
  const ySplits = [-W / 2 - STRIP, -W / 2 + STRIP, W / 2 - STRIP, W / 2 + STRIP];
  const xSplitsEff = STRIP_MODE === "gyonly" ? [] : xSplits;
  const ySplitsEff = STRIP_MODE === "gxonly" ? [] : ySplits;
  const split = splitBoxesAt(gradedSub.ents, gradedSub.hints, xSplitsEff, ySplitsEff);
  gradedSub.ents = split.ents;
  const xBands: [number, number][] =
    STRIP_MODE === "gyonly"
      ? []
      : [
          [-L / 2 - STRIP, -L / 2 + STRIP],
          [L / 2 - STRIP, L / 2 + STRIP],
        ];
  const yBands: [number, number][] =
    STRIP_MODE === "gxonly"
      ? []
      : [
          [-W / 2 - STRIP, -W / 2 + STRIP],
          [W / 2 - STRIP, W / 2 + STRIP],
        ];
  const inBand = (lo: number, hi: number, b: [number, number]) => lo >= b[0] - 1e-9 && hi <= b[1] + 1e-9;
  const hintByRegion = new Map(split.hints.map((h) => [h.region, h]));
  // Round-38 planes-only acceptance mesh (item 15, round-16 §5.2c):
  // mode "planes" applies the full x+y split set with NO fine hint
  // anywhere — fineX/fineY fall through to false below, so every
  // piece keeps its bulk hint (0.625 mm in the patch interior) and
  // nFineX=nFineY=nFineBoth=0. Any other mode is unaffected.
  if (!["full", "corner", "edge", "xonly", "yonly", "gxonly", "gyonly", "planes"].includes(STRIP_MODE)) {
    throw new Error(`invalid SNYDER_EDGE_STRIP_MODE=${STRIP_MODE}`);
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
    const fineX =
      STRIP_MODE === "full" ? inX
      : STRIP_MODE === "corner" ? inX && inY
      : STRIP_MODE === "edge" ? inX && !inY
      : STRIP_MODE === "xonly" || STRIP_MODE === "gxonly" ? inX
      : false;
    const fineY =
      STRIP_MODE === "full" ? inY
      : STRIP_MODE === "corner" ? inX && inY
      : STRIP_MODE === "edge" ? inY && !inX
      : STRIP_MODE === "yonly" || STRIP_MODE === "gyonly" ? inY
      : false;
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
  gradedSub.hints = split.hints;
  // Round-44 candidate 10 (NT_PIN_AXIS_STRADDLE=1): split the substrate
  // boxes at the ptfe-column edges x = probeX +/- HALF_DIEL and give
  // the inner pieces x-hint 0.5 mm (y/z unchanged). splitBoxesAt copies
  // the parent hint to each sub-piece, so the edge-strip fine hints
  // (none inside the column) survive; only pieces fully inside the
  // column in x are re-hinted, pieces outside keep the centre hint.
  // The centre f/b pieces already lie inside the column
  // (x [cx-0.65, cx+0.65]) and are re-hinted without being split.
  // When the flag is unset this block is skipped entirely.
  if (PIN_AXIS_STRADDLE) {
    const colSplit = splitBoxesAt(
      gradedSub.ents,
      gradedSub.hints,
      [probeX - HALF_DIEL, probeX + HALF_DIEL],
      [],
    );
    gradedSub.ents = colSplit.ents;
    const hintByRegionCol = new Map(colSplit.hints.map((h) => [h.region, h]));
    let nCol = 0;
    for (const ent of colSplit.ents) {
      if (ent.kind !== "box") continue;
      const x0 = ent.center[0]! - ent.size[0]! / 2;
      const x1 = ent.center[0]! + ent.size[0]! / 2;
      if (x0 < probeX - HALF_DIEL - 1e-9 || x1 > probeX + HALF_DIEL + 1e-9) continue;
      const h = hintByRegionCol.get(ent.id);
      if (!h) throw new Error(`pin-axis-straddle: no hint for region ${ent.id}`);
      h.max_size_by_axis_m = { ...h.max_size_by_axis_m, x: 0.0005 };
      nCol++;
    }
    gradedSub.hints = colSplit.hints;
    console.log(`pin-axis-straddle: ${nCol} substrate pieces in the ptfe column re-hinted to x=0.5 mm`);
  }
  const edgeStripMeta = {
    strip_mm: STRIP * 1000,
    hint_mm: STRIP_HINT * 1000,
    mode: STRIP_MODE,
    x_splits_mm: xSplits.map((v) => v * 1000),
    y_splits_mm: ySplits.map((v) => v * 1000),
    fine_x_pieces: nFineX,
    fine_y_pieces: nFineY,
    fine_both_pieces: nFineBoth,
  };
  console.log(
    `edge strip: ${(STRIP * 1000).toFixed(2)} mm bands, hint ${(STRIP_HINT * 1000).toFixed(4)} mm, mode ${STRIP_MODE}, ` +
      `pieces fine-x=${nFineX} fine-y=${nFineY} both=${nFineBoth}`,
  );
  const ents: Ent[] = [
    ...gradedSub.ents,
    ...coaxEntities(probeX, H, false),
    {
      id: "ground_l",
      kind: "sheetRect",
      center: [(probeX - HALF_OUTER - subHalf) / 2 + 0, 0, 0],
      size: [subHalf + probeX - HALF_OUTER, G],
      normal: [0, 0, 1],
      material: "copper",
    },
    // Round-26 ghost mirror (M7, COAX_GHOST_MIRROR=1): the ground_r
    // sheet is split at x=+3.3384/+9.7384 (the mirror images of its
    // west seam and ground_l's east seam). The union is EXACTLY the
    // old ground_r (same PEC area); the new seams are merge barriers
    // mirroring the west seams. When the flag is unset this is the
    // single original ground_r sheet, in the original position.
    ...(GHOST
      ? ([
          {
            id: "ground_r",
            kind: "sheetRect",
            center: [0, 0, 0],
            size: [-2 * (probeX + HALF_OUTER), G],
            normal: [0, 0, 1],
            material: "copper",
          },
          {
            id: "ground_r_m1",
            kind: "sheetRect",
            center: [-probeX, 0, 0],
            size: [HALF_OUTER * 2, G],
            normal: [0, 0, 1],
            material: "copper",
          },
          {
            id: "ground_r_m2",
            kind: "sheetRect",
            center: [(-probeX + HALF_OUTER + subHalf) / 2, 0, 0],
            size: [subHalf + probeX - HALF_OUTER, G],
            normal: [0, 0, 1],
            material: "copper",
          },
        ] as Ent[])
      : [
          {
            id: "ground_r",
            kind: "sheetRect",
            center: [(probeX + HALF_OUTER + subHalf) / 2, 0, 0],
            size: [subHalf - probeX - HALF_OUTER, G],
            normal: [0, 0, 1],
            material: "copper",
          },
        ]),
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
    ...(GHOST ? ghostEntities(-probeX) : []),
  ];
  const ir: ModelIR = {
    version: 1,
    paramSchemaVersion: 1,
    materials: [
      { name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 },
      { name: "fr4", epsilon_r: ER, mu_r: 1, loss_tangent: 0.02 },
      { name: "ptfe", epsilon_r: EPS_PTFE, mu_r: 1 },
      ...(GHOST ? [{ name: "air", epsilon_r: 1, mu_r: 1 }] : []),
    ],
    entities: ents,
    ports: [],
    boundaries: [{ kind: "radiation", padding_m: PADDING_M }],
    meshHints: [...gradedSub.hints, ...coaxHints(), ...(GHOST ? ghostHints() : [])],
  };
  if (zLayers > 1) {
    const zCap = H / zLayers;
    ir.meshHints = ir.meshHints!.map((hint) => ({
      ...hint,
      max_size_by_axis_m: {
        ...hint.max_size_by_axis_m,
        z: Math.min(hint.max_size_by_axis_m?.z ?? Infinity, zCap),
      },
    }));
  }
  // Round-24 air-ring probe (B1): COAX_AIR_XY_MM adds an airbox x/y
  // hint (refines the whole outer air ring in the footprint; substrate
  // hints win via min-rule inside). Combined with COAX_AIR_Z_MM into
  // ONE airbox hint, never two. When neither is set this block is a
  // no-op; when only COAX_AIR_Z_MM is set the appended hint is
  // identical to the pre-round-24 one (M3 regenerates byte-identically).
  let airZMm: number | undefined;
  let airXYMm: number | undefined;
  {
    const azMm = process.env.COAX_AIR_Z_MM;
    const axyMm = process.env.COAX_AIR_XY_MM;
    const byAxis: { x?: number; y?: number; z?: number } = {};
    if (azMm !== undefined) {
      const az = parseFloat(azMm) / 1000;
      if (!(az > 0 && az <= MESH_M)) throw new Error(`invalid COAX_AIR_Z_MM=${azMm} (must be in (0, 5])`);
      byAxis.z = az;
      airZMm = parseFloat(azMm);
      console.log(`air-z: airbox z hint=${az} m`);
    }
    if (axyMm !== undefined) {
      const axy = parseFloat(axyMm) / 1000;
      if (!(axy > 0 && axy <= MESH_M)) throw new Error(`invalid COAX_AIR_XY_MM=${axyMm} (must be in (0, 5])`);
      byAxis.x = axy;
      byAxis.y = axy;
      airXYMm = parseFloat(axyMm);
      console.log(`air-xy: airbox x/y hint=${axy} m`);
    }
    if (Object.keys(byAxis).length > 0) {
      ir.meshHints = [...ir.meshHints!, { region: "airbox", max_size_m: MESH_M, max_size_by_axis_m: byAxis }];
    }
  }
  // Round-25 east-face probe (P-C): COAX_AIR_EAST_MM replaces the +x
  // airbox padding only (east ABC face moves outward); all other faces
  // keep PADDING_M. When unset this block is a no-op (M3/M5 regenerate
  // byte-identically).
  let airEastMm: number | undefined;
  {
    const aeMm = process.env.COAX_AIR_EAST_MM;
    if (aeMm !== undefined) {
      const ae = parseFloat(aeMm) / 1000;
      if (!(ae > 0 && ae <= 0.2)) throw new Error(`invalid COAX_AIR_EAST_MM=${aeMm} (must be in (0, 200])`);
      airEastMm = parseFloat(aeMm);
      (ir.boundaries[0] as { padding_east_m?: number }).padding_east_m = ae;
      console.log(`air-east: airbox +x padding=${ae} m`);
    }
  }
  const metadata: Record<string, unknown> = {
    radiation_padding_mm: PADDING_M * 1000,
    pin_barrier: PIN_BARRIER || undefined,
    diag_flip: DIAG_FLIP || undefined,
    patch_edge_nodes: PATCH_EDGE_NODES || undefined,
    coax_fine: COAX_FINE || undefined,
    patch_hint_mm: PATCH_HINT_MM || undefined,
    pin_axis_straddle: PIN_AXIS_STRADDLE || undefined,
    ring_uniform_diag: RING_UNIFORM_DIAG || undefined,
    global_uniform_diag: GLOBAL_UNIFORM_DIAG || undefined,
    outer_uniform_diag: OUTER_UNIFORM_DIAG || undefined,
    strip_uniform_diag: STRIP_UNIFORM_DIAG || undefined,
    fan_corner_flip: FAN_CORNER_FLIP || undefined,
    fan_census: FAN_CENSUS || undefined,
    weld_tol_mm: WELD_TOL_MM,
    weld_census: WELD_CENSUS || undefined,
    prism_order: PRISM_ORDER,
    prism_order_zone: PRISM_ORDER_ZONE,
    air_z_mm: airZMm,
    air_xy_mm: airXYMm,
    air_east_mm: airEastMm,
    ghost_mirror: GHOST || undefined,
    edge_strip: edgeStripMeta,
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
  // Round-27: the strip/hint tags follow the actual env values (the D4
  // regen uses hint 0.3125 mm); the defaults reproduce the old hardcoded
  // "edgestrip025_h0p2083" exactly, so M3/M5 regenerate byte-identically
  // (the .req bytes never contained the dir name; the metadata already
  // carries the real hint).
  const stripTag = Math.abs(STRIP - 0.00025) < 1e-12 ? "025" : (STRIP * 1000).toFixed(2).replace(".", "");
  const hintTag =
    Math.abs(STRIP_HINT * 1000 - 0.20833333333333334) < 1e-9
      ? "0p2083"
      : (STRIP_HINT * 1000).toString().replace(".", "p");
  const outName =
    `snyder_graded_L${zLayers}_az${(airZMm ?? 0).toString().replace(".", "p")}` +
    (airXYMm !== undefined ? `_axy${airXYMm.toString().replace(".", "p")}` : "") +
    (airEastMm !== undefined ? `_ae${airEastMm.toString().replace(".", "p")}` : "") +
    (GHOST ? "_gh" : "") +
    (FEED_CENTER ? "_fc" : "") +
    `_edgestrip${stripTag}_h${hintTag}_m${STRIP_MODE}`;
  // Round-45 candidate (9-structure): ring-uniform-diagonal bounds
  // (metres) for opts.ringUniformDiag. ringHalf is the graded tiling
  // default (25 mm — gradedSubstrateEntities was called without
  // ringHalf above, so its default applies); the xband range is the
  // gxonly x-edge-strip band, patchHalfX +/- STRIP.
  const ringDiagBounds = {
    patchHalfX: L / 2,
    patchHalfY: W / 2,
    ringHalf: 25 / 1000,
    xbandLo: L / 2 - STRIP,
    xbandHi: L / 2 + STRIP,
  };
  return { ir, metadata, outName, ringDiagBounds };
}

function pack(
  ir: ModelIR,
  freqsMHz: number[],
  metadata: Record<string, unknown>,
  outDir: string,
  cx: number,
  ringDiagBounds: { patchHalfX: number; patchHalfY: number; ringHalf: number; xbandLo: number; xbandHi: number },
) {
  let mesh;
  let ntStats: unknown = null;
  if (NT_MESHER) {
    const built = buildNonTensorFEMMesh(ir, MESH_M, undefined, {
      pinBarrier: PIN_BARRIER,
      diagFlip: DIAG_FLIP,
      patchEdgeNodes: PATCH_EDGE_NODES || undefined,
      ringUniformDiag: RING_UNIFORM_DIAG ? ringDiagBounds : undefined,
      globalUniformDiag: GLOBAL_UNIFORM_DIAG
        ? { ...ringDiagBounds, pinCx: probeX, pinHalf: 0.0035 }
        : undefined,
      outerUniformDiag: OUTER_UNIFORM_DIAG
        ? { ringHalf: ringDiagBounds.ringHalf, subHalf }
        : undefined,
      stripUniformDiag: STRIP_UNIFORM_DIAG
        ? {
            xbandLo: ringDiagBounds.xbandLo,
            xbandHi: ringDiagBounds.xbandHi,
            patchHalfY: ringDiagBounds.patchHalfY,
            pinCx: probeX,
            pinHalf: 0.0035,
          }
        : undefined,
      fanCensus: FAN_CENSUS
        ? { ...ringDiagBounds, pinCx: probeX, pinHalf: 0.0035, subHalf }
        : undefined,
      fanCornerFlip: FAN_CORNER_FLIP
        ? { ...ringDiagBounds, pinCx: probeX, pinHalf: 0.0035 }
        : undefined,
      weldTolM: WELD_TOL_MM !== undefined ? WELD_TOL_MM / 1000 : undefined,
      weldCensus: WELD_CENSUS || undefined,
      prismOrder: PRISM_ORDER,
      prismOrderZone: PRISM_ORDER_ZONE
        ? {
            patchHalfX: ringDiagBounds.patchHalfX,
            patchHalfY: ringDiagBounds.patchHalfY,
            pinCx: probeX,
            pinHalf: 0.0035,
            complement: PRISM_ORDER_ZONE === "complement",
            ring: PRISM_ORDER_ZONE === "ring",
            outer: PRISM_ORDER_ZONE === "outer",
            ringHalf: ringDiagBounds.ringHalf,
            subHalf,
          }
        : undefined,
    });
    mesh = built.artifact;
    ntStats = built.stats;
    console.log(`non-tensor mesh: ${JSON.stringify(built.stats)}`);
    if (RING_UNIFORM_DIAG) {
      console.log(
        `ring-uniform-diag: ${built.stats.ringUniformDiagFlips ?? 0} clean ring sub-cells flipped to SW-NE`,
      );
    }
    if (GLOBAL_UNIFORM_DIAG) {
      console.log(
        `global-uniform-diag: ${built.stats.globalUniformDiagFlips ?? 0} clean ring+patch sub-cells flipped to SW-NE (${built.stats.globalUniformDiagPatchFlips ?? 0} patch, ${(built.stats.globalUniformDiagFlips ?? 0) - (built.stats.globalUniformDiagPatchFlips ?? 0)} ring)`,
      );
    }
    if (OUTER_UNIFORM_DIAG) {
      console.log(
        `outer-uniform-diag: ${built.stats.outerUniformDiagFlips ?? 0} clean outer sub-cells flipped to SW-NE`,
      );
    }
    if (STRIP_UNIFORM_DIAG) {
      console.log(
        `strip-uniform-diag: ${built.stats.stripUniformDiagFlips ?? 0} clean strip sub-cells flipped to SW-NE`,
      );
    }
    if (FAN_CORNER_FLIP) {
      console.log(
        `fan-corner-flip: ${built.stats.fanCornerFlips ?? 0} patch/strip fan sub-cells flipped to last clean corner`,
      );
    }
    if (FAN_CENSUS) {
      console.log(
        `fan-census: ${built.stats.fanCensusCells?.length ?? 0} fan/centroid-fan sub-cells recorded`,
      );
      if (process.env.NT_DUMP_FAN_CENSUS) {
        fs.writeFileSync(process.env.NT_DUMP_FAN_CENSUS, JSON.stringify(built.stats.fanCensusCells));
        console.log(`fan census dumped: ${built.stats.fanCensusCells?.length ?? 0} cells`);
      }
    }
    if (WELD_TOL_MM !== undefined) {
      console.log(
        `weld-tol: weldedNodes=${built.stats.weldedNodes} weldClusters=${built.stats.weldClusters} at tol ${WELD_TOL_MM} mm`,
      );
    }
    if (WELD_CENSUS) {
      console.log(
        `weld-census: ${built.stats.weldCensusCells?.length ?? 0} weld clusters recorded`,
      );
      if (process.env.NT_DUMP_WELD_CENSUS) {
        fs.writeFileSync(process.env.NT_DUMP_WELD_CENSUS, JSON.stringify(built.stats.weldCensusCells));
        console.log(`weld census dumped: ${built.stats.weldCensusCells?.length ?? 0} clusters`);
      }
    }
    if (PRISM_ORDER) {
      console.log(
        `prism-order: ${built.stats.prismOrderDiffSplits ?? 0} prism splits differ from the index order`,
      );
      if (PRISM_ORDER_ZONE) {
        console.log(
          `prism-order-zone: ${built.stats.prismOrderZoneTris ?? 0} in-zone tris (${built.stats.prismOrderZoneDiffSplits ?? 0} differ), ${built.stats.prismOrderZoneBoundaryTris ?? 0} boundary tris (${built.stats.prismOrderZoneBoundaryDiffSplits ?? 0} differ)`,
        );
      }
    }
    if (process.env.NT_DUMP_FOOTPRINT) {
      fs.writeFileSync(process.env.NT_DUMP_FOOTPRINT, JSON.stringify(built.footprint));
      console.log(`footprint dumped: ${built.footprint.nodes.length} nodes, ${built.footprint.triangles.length} tris`);
    }
  } else {
    mesh = buildFEMMesh(ir, MESH_M, undefined);
  }
  const tets = mesh.tetrahedra.length / 4;
  console.log(
    `${NT_MESHER ? "nontensor" : "tensor"}: tets=${tets} nodes=${mesh.statistics.nodes} warnings=${mesh.warnings.length}`,
  );
  for (const w of mesh.warnings) console.log(`  warn: ${w}`);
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
        ...metadata,
      }),
    });
    fs.writeFileSync(path.join(outDir, `${mhz}.req`), req);
  }
  fs.writeFileSync(
    path.join(outDir, "manifest.json"),
    JSON.stringify(
      { mode: "snyder-graded", mesher: NT_MESHER ? "nontensor" : "tensor", tets, nodes: mesh.statistics.nodes, ntStats, metadata },
      null,
      2,
    ),
  );
  console.log("wrote", outDir);
}

const outBase = `${process.env.HOME}/workspace/coax_models`;
console.log(
  `snyder geometry check: patch=${L * 1000}x${W * 1000} mm substrate=${G * 1000}x${G * 1000} mm h=${H * 1000} mm er=${process.env.SNYDER_ER ?? "4.4"} ` +
    `inset=${FEED_FROM_EDGE * 1000} mm probeX=${probeX * 1000} mm`,
);
const { ir, metadata, outName, ringDiagBounds } = buildIR();
const freqs = (process.env.COAX_FREQS ?? "2400").split(",").map((s) => parseInt(s, 10));
pack(ir, freqs, metadata, path.join(outBase, outName + (NT_MESHER ? "_nt" : "")), probeX, ringDiagBounds);
