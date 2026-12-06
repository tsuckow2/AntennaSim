import type { ModelIR, Vec3 } from "../dsl/model-ir";
import {
  COORD_SNAP_M,
  FEM_REGION_AIR,
  computeTensorPlanes,
  finishFEMMesh,
  prepareFEMMeshInputs,
  snap,
  type FEMMeshArtifact,
  type FEMPortTerminals,
  type MeshedBox,
} from "./mesh";

/**
 * Non-tensor mesher (round 18, milestone 1).
 *
 * The tensor mesher (`mesh.ts`) builds GLOBAL planes per axis: a fine hint
 * anywhere in an x-band refines the WHOLE band across all y, and z planes
 * are global. This builder removes the x/y coupling while keeping
 * everything else identical:
 *
 * - The (x, y) footprint is tiled per REGION (tile): each tile carries its
 *   own (hx, hy), taken from the ModelIR box hints — the box IS the tile.
 *   A fine hint refines only its own tile, never a whole tensor slab.
 * - Tiles are the rectangular arrangement of all box/sheet footprints,
 *   greedily merged where neighbouring cells share (hx, hy).
 * - Each tile is gridded independently; where a neighbour tile is finer,
 *   the coarse sub-cells touching the shared edge are fan-triangulated
 *   to include the neighbour's edge nodes (no hanging nodes).
 * - z stays EXACTLY as in the tensor mesher: global z planes from
 *   `computeTensorPlanes` (L5 substrate layers, az air hint, coax z).
 * - Each footprint triangle x z-layer is a triangular prism, split into
 *   3 tetrahedra by the M2 global rule (one of the 6 possible 3-tet
 *   splits, chosen so every shared quad-face diagonal agrees on both
 *   sides; see the orientation note below). The centroid split (8 tets,
 *   one Steiner vertex per prism) survives only as a safety net for a
 *   triangle no split matches (expected: none).
 * - Region assignment, facet inventory, sheet tagging, port mapping and
 *   materials are the shared `finishFEMMesh` downstream — identical to
 *   the tensor path. Only the grid stage differs.
 *
 * Orientation-consistency (round 19, milestone 2): every shared quad face
 * must carry the same diagonal on both sides. The round-18 scheme (two
 * 3-tet splits per prism, BFS assignment over the dual graph) was NOT
 * always satisfiable — satisfiability depended on the stored cyclic
 * rotation of each triangle — and 1792 triangles (9.2%) fell back to a
 * centroid split whose tets have q down to 0.0013; the one solve on that
 * mesh diverged (AMS 12,000 iters, residual 1.65e20). M2 replaces it
 * with a global rule that is satisfiable by construction: a triangular
 * prism has exactly 6 triangulations into 3 tets (one per space
 * diagonal, proved by brute-force enumeration — the 6 side-diagonal
 * patterns are all except the two cyclic ones), and choosing each shared
 * edge's diagonal from a GLOBAL total order of the footprint vertices
 * (lower-index bottom node -> higher-index top node) makes every
 * triangle's three prescribed diagonals acyclic, so exactly one of the
 * 6 splits realises them. Fallback rate is therefore 0 in the normal
 * case; the centroid split is kept only as a safety net for a
 * no-match triangle (which would indicate a bug, not a parity cycle).
 *
 * Node welding (round 19, milestone 2): adjacent tiles that share an
 * edge but have the same hint and different extents subdivide that edge
 * with slightly different steps (e.g. 0.6160 vs 0.6180 mm), so their
 * edge nodes drift apart by 0.001–0.164 mm. The fan triangulation must
 * include every edge node, which creates sliver footprint triangles
 * (min altitude down to 0.0003 mm) whose tets have q down to 0.0020
 * even outside the fallback set. M2 welds runs of nodes on a shared
 * edge line that lie within 0.15 mm of each other into a single node
 * (the line coordinate is unchanged, so every node stays on its tile
 * edge and all adjacent sub-cells stay convex). Measured on the gxonly
 * mesh: the smallest legitimate node spacing anywhere is 0.1667 mm
 * (strip 0.5 mm / 3 cells), so the 0.15 mm tolerance touches no
 * legitimate node; it welds ~260 of ~270 drift pairs (the ~10 survivors
 * at 0.15–0.164 mm leave fan triangles with min altitude ≳0.1 mm,
 * whose tets measured q ≥ 0.0146 — above the M2 bar). The validator
 * re-checks the result.
 *
 * Sheet-seam merge barriers (round 23): tile interiors must not cross
 * a ground-plane sheet footprint edge. `finishFEMMesh` tags a facet as
 * sheet-PEC only when all three vertices lie within ONE sheet, so a
 * footprint triangle straddling a seam between two abutting ground
 * sheets is tagged by neither — round 22 measured 366 such triangles,
 * 122.37 mm² of unmarked ground plane, and ground_f split off as a
 * separate component, with ZERO footprint nodes on any seam line (the
 * greedy merge had merged equal-hint cells across the seam and the
 * merged tile's uniform grid placed no node on it). Barriers are
 * ground-plane sheets only: a patch-edge barrier splits the 0.5 mm
 * edge-strip tiles into 0.25 mm halves whose 0.125 mm grid spacing
 * falls below the 0.15 mm weld tolerance and collapses those
 * sub-cells (744 degenerate in the first all-sheet attempt). The
 * tagging rule itself is unchanged.
 */

export interface NonTensorMeshStats {
  footprintNodes: number;
  footprintTriangles: number;
  tiles: number;
  arrangementCells: number;
  centroidFanCells: number;
  zPlanes: number;
  prisms: number;
  fallbackTriangles: number;
  fallbackPrisms: number;
  orientationRounds: number;
  weldedNodes: number;
  weldClusters: number;
  degenerateSubCells: number;
  vertices: number;
  tets: number;
  minPrismQuality: number;
  // Round-45 candidate (9-structure): clean ring sub-cells flipped to
  // the uniform SW-NE diagonal. Present only when the flag is on.
  ringUniformDiagFlips?: number;
  // Round-46 global bound test (round-45 §1.5(b)): clean ring +
  // patch-interior sub-cells flipped to the uniform SW-NE diagonal.
  // globalUniformDiagFlips counts ALL flips (ring + patch); the patch
  // subset is counted separately. Present only when the flag is on.
  globalUniformDiagFlips?: number;
  globalUniformDiagPatchFlips?: number;
  // Round-48 candidate A (outer-uniform-diagonal bound test): clean
  // outer-substrate sub-cells flipped to the uniform SW-NE diagonal.
  // Present only when the flag is on.
  outerUniformDiagFlips?: number;
  // Round-50 candidate B' (strip clean-quad uniform-diagonal): clean
  // x-edge-strip-band sub-cells flipped to the uniform SW-NE diagonal.
  // Present only when the flag is on.
  stripUniformDiagFlips?: number;
  // Round-49 candidate B (strip/patch fan-corner flip): fan sub-cells
  // whose centre lies in the patch rect or the x-edge-strip band
  // (pin neighbourhood excluded) and which have >=2 clean corners
  // take the LAST clean corner as fan apex instead of the first.
  // Present only when the flag is on.
  fanCornerFlips?: number;
  // Round-49 census: one record per fan/centroid-fan sub-cell when
  // the census flag is on. Diagnostic only; never changes the mesh.
  fanCensusCells?: FanCensusCell[];
  // Round-51 candidate W (weld tolerance) + census: one record per
  // weld cluster when the census flag is on. Diagnostic only; the
  // census never changes the mesh. A cluster is a maximal run of
  // nodes on one shared tile-edge line with consecutive gaps below
  // the weld tolerance; the welded node sits at the run mean along
  // the line. Displacements are member-minus-mean along the line.
  weldCensusCells?: WeldCensusCell[];
  // Round-51 candidate P (M2-order permutation): number of footprint
  // triangles whose 3-tet prism split differs between the index
  // order and the alternative order. Present only when the flag is on.
  prismOrderDiffSplits?: number;
  // Round-53 candidate P-subset (zone-restricted prism order): number
  // of footprint triangles fully inside / straddling the restricted
  // zone, and of those whose split differs from the index order.
  // Present only when the zone flag is on.
  prismOrderZoneTris?: number;
  prismOrderZoneBoundaryTris?: number;
  prismOrderZoneDiffSplits?: number;
  prismOrderZoneBoundaryDiffSplits?: number;
}

export interface WeldCensusCell {
  vertical: boolean; // true: shared vertical line (constant x)
  lineCoordMm: number; // the shared line coordinate, mm
  membersAlongMm: number[]; // pre-weld along-line coords, mm
  weldedAlongMm: number; // run-mean along-line coord, mm
  maxDispMm: number; // max |member - mean| over the run, mm
}

export interface FanCensusCell {
  cxMm: number;
  cyMm: number;
  zone: "pin" | "strip" | "patch" | "ring" | "outer" | "air";
  branch: "fan" | "centroid";
  nBoundary: number;
  cleanCorners: ("SW" | "SE" | "NE" | "NW")[];
}

// Node-weld tolerance (m): nodes on a shared tile-edge line closer than
// this are one logical edge node (see the header note). Measured on the
// gxonly mesh: smallest legitimate node spacing anywhere is 0.1667 mm
// (strip 0.5 mm / 3 cells); drift separations run 0.001–0.164 mm. The
// 0.15 mm tolerance never touches a legitimate node (margin 0.0167 mm)
// while welding ~260 of ~270 drift pairs; the ~10 survivors (0.15–
// 0.164 mm) leave fan triangles with min altitude ≳0.1 mm, whose tets
// measured q ≥ 0.0146 in the round-18 mesh — above the M2 bar. The
// validator re-checks the result on every mesh; if a future mesh's
// drift maximum moves, this constant and its margins must be revisited.
const WELD_TOL_M = 0.00015;

const diagKey = (a: number, b: number): string => (a < b ? `${a},${b}` : `${b},${a}`);

function signedTriArea2(ax: number, ay: number, bx: number, by: number, cx: number, cy: number): number {
  return (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
}

/** Order a tet's vertices so its signed volume is positive (solver needs +vol). */
function orderTet(
  a: number,
  b: number,
  c: number,
  d: number,
  coord: (i: number) => Vec3,
): [number, number, number, number] {
  const pa = coord(a);
  const pb = coord(b);
  const pc = coord(c);
  const pd = coord(d);
  const ux = pb[0] - pa[0];
  const uy = pb[1] - pa[1];
  const uz = pb[2] - pa[2];
  const vx = pc[0] - pa[0];
  const vy = pc[1] - pa[1];
  const vz = pc[2] - pa[2];
  const wx = pd[0] - pa[0];
  const wy = pd[1] - pa[1];
  const wz = pd[2] - pa[2];
  const det =
    ux * (vy * wz - vz * wy) - uy * (vx * wz - vz * wx) + uz * (vx * wy - vy * wx);
  if (det < 0) return [a, b, d, c];
  if (det === 0) throw new Error(`degenerate tet (${a},${b},${c},${d})`);
  return [a, b, c, d];
}

export interface NonTensorFootprintDebug {
  nodes: [number, number][];
  triangles: [number, number, number][];
}

export function buildNonTensorFEMMesh(
  ir: ModelIR,
  meshSizeM: number,
  port?: FEMPortTerminals,
  opts?: {
    pinBarrier?: boolean;
    diagFlip?: boolean;
    patchEdgeNodes?: boolean | "patch";
    // Round-45 candidate (9-structure) ring-uniform-diagonal test:
    // when set, clean 4-boundary sub-cells whose centre lies in the
    // ring zone take the uniform SW-NE diagonal (D2's direction)
    // instead of the checkerboard parity. Bounds in metres:
    // patchHalfX/Y = patch rectangle half-extents; ringHalf = ring
    // outer half-extent; xbandLo/Hi = x-edge-strip x-range (the
    // gxonly bands, held fixed). Fan/centroid-fan sub-cells are
    // unaffected (they do not use the checkerboard branch).
    ringUniformDiag?: {
      patchHalfX: number;
      patchHalfY: number;
      ringHalf: number;
      xbandLo: number;
      xbandHi: number;
    };
    // Round-46 global bound test (round-45 §1.5(b)): when set, clean
    // 4-boundary sub-cells whose centre lies in the ring zone OR the
    // patch-interior zone take the uniform SW-NE diagonal (D2's
    // direction) instead of the checkerboard parity. Same bounds as
    // ringUniformDiag, plus the pin exclusion: pinCx = coax x-centre
    // (probeX), pinHalf = pin-neighbourhood half-extent — sub-cells
    // whose centre lies in that box keep their triangulation, so the
    // pin/frame/drive construction is held fixed. Fan/centroid-fan
    // sub-cells are unaffected (they do not use the checkerboard
    // branch). Outer/air sub-cells are excluded by design (far-field
    // diagonals; see the round-46 leg note §1.3).
    globalUniformDiag?: {
      patchHalfX: number;
      patchHalfY: number;
      ringHalf: number;
      xbandLo: number;
      xbandHi: number;
      pinCx: number;
      pinHalf: number;
    };
    // Round-48 candidate A (outer-uniform-diagonal bound test): when
    // set, clean 4-boundary sub-cells whose centre lies in the outer
    // substrate (outside the ring square, inside the substrate) take
    // the uniform SW-NE diagonal (D2's direction) instead of the
    // checkerboard parity. Bounds in metres: ringHalf = ring outer
    // half-extent; subHalf = substrate half-extent. The patch rect,
    // ring zone, x-edge strips and pin neighbourhood are all inside
    // the ring square and excluded automatically; fan/centroid-fan
    // sub-cells are unaffected (they do not use the checkerboard
    // branch); air-only footprint (centre outside the substrate) is
    // excluded by design (far-field; candidate (6) LOW).
    outerUniformDiag?: {
      ringHalf: number;
      subHalf: number;
    };
    // Round-50 candidate B' (strip clean-quad uniform-diagonal): when
    // set, clean 4-boundary sub-cells whose centre lies in the gxonly
    // x-edge-strip band (both halves, |x| in [xbandLo, xbandHi],
    // |y| <= patchHalfY) take the uniform SW-NE diagonal (D2's
    // direction) instead of the checkerboard parity. The strip band
    // was excluded from every prior uniform flag (r45 ring, r46
    // global, r48 outer all exclude the xband by design), so these
    // are the last substrate footprint clean sub-cells still on the
    // checkerboard. Pin box excluded (disjoint from the band in
    // practice; kept for symmetry with the census zone). Fan/
    // centroid-fan sub-cells are unaffected (they do not use the
    // checkerboard branch); patch, ring, outer, air, and z are
    // unaffected.
    stripUniformDiag?: {
      xbandLo: number;
      xbandHi: number;
      patchHalfY: number;
      pinCx: number;
      pinHalf: number;
    };
    // Round-49 candidate B (strip/patch fan-corner flip) + census:
    // fanCensus records every fan/centroid-fan sub-cell (diagnostic
    // only). fanCornerFlip flips the fan apex (first -> last clean
    // corner) for fan sub-cells centred in the patch rect or the
    // x-edge-strip band, pin neighbourhood excluded. Clean
    // 4-boundary sub-cells, centroid-fan cells, ring/outer/air fans
    // are unaffected by the flip.
    fanCensus?: {
      patchHalfX: number;
      patchHalfY: number;
      ringHalf: number;
      xbandLo: number;
      xbandHi: number;
      pinCx: number;
      pinHalf: number;
      subHalf: number;
    };
    fanCornerFlip?: {
      patchHalfX: number;
      patchHalfY: number;
      xbandLo: number;
      xbandHi: number;
      pinCx: number;
      pinHalf: number;
    };
    // Round-51 candidate W (weld tolerance, item-13): weldTolM
    // overrides WELD_TOL_M (default 0.15 mm) for this build only.
    // Smaller values leave drift pairs unwelded (sliver fan
    // triangles — the round-18 divergence mode — so the quality
    // gates, not the flag, decide whether the variant is runnable).
    // weldCensus records every weld cluster (diagnostic only).
    weldTolM?: number;
    weldCensus?: boolean;
    // Round-51 candidate P (M2-order permutation, item-13):
    // prismOrder replaces the M2 global vertex order (node index)
    // with a different fixed total order for the prism-split rule:
    // 'yx' orders nodes lexicographically by (y, x) coordinates;
    // 'xy' (round-52 candidate P2, the transpose of P) orders by
    // (x, y) coordinates. Any total order keeps the acyclicity
    // proof (exactly one of the 6 splits per triangle, fallback
    // 0); the footprint triangulation, nodes, vertices and volumes
    // are unchanged — only which space diagonal splits each prism
    // changes.
    prismOrder?: "index" | "yx" | "xy";
    // Round-53 candidate P-subset (zone-restricted prism order,
    // item-13): prismOrderZone restricts the prismOrder permutation
    // to one footprint zone. Nodes in the zone sort by the
    // coordinate order, nodes outside it sort by index, and an
    // in-zone node always sorts before an out-of-zone node — still
    // ONE total order on nodes, so the acyclicity proof holds
    // (exactly one of the 6 splits per triangle, fallback 0) AND
    // every shared footprint edge gets one diagonal (both adjacent
    // prisms agree), so the mesh stays conforming. A naive
    // per-triangle order would prescribe different diagonals on the
    // two sides of a zone-boundary edge and leave the shared quad
    // face triangulated two ways (a non-conforming H(curl)
    // interface) — that construction is NOT used. Four zones are
    // implemented: "patch" (patch rectangle minus the pin box, which
    // stays on index order so the port construction is held fixed)
    // and "complement" (round-54 candidate P4: everything OUTSIDE
    // the patch rectangle; the pin box is inside the patch
    // rectangle, so pin-box nodes are out-of-zone / index order
    // automatically and the port construction is held fixed exactly
    // as in P3). Round-55 adds "ring" (candidate P5: the ring zone —
    // inside the +/-25 mm ring square but OUTSIDE the patch
    // rectangle) and "outer" (candidate P6: the outer-substrate zone
    // — inside the +/-50.8 mm substrate square but OUTSIDE the ring
    // square; air nodes stay on index order). Bounds in metres:
    // patchHalfX/Y = patch rectangle half-extents; pinCx/pinHalf =
    // pin box to hold fixed; ringHalf = ring-square half-extent;
    // subHalf = substrate-square half-extent.
    prismOrderZone?: {
      patchHalfX: number;
      patchHalfY: number;
      pinCx: number;
      pinHalf: number;
      complement?: boolean;
      ring?: boolean;
      outer?: boolean;
      ringHalf: number;
      subHalf: number;
    };
  },
): { artifact: FEMMeshArtifact; stats: NonTensorMeshStats; footprint: NonTensorFootprintDebug } {
  const prepared = prepareFEMMeshInputs(ir, meshSizeM, port);
  const { boxes, sheets, effectiveHints } = prepared;
  const hintByRegion = new Map(effectiveHints.map((hint) => [hint.region, hint]));
  const zPlanes = computeTensorPlanes(prepared.allBoxes, sheets, effectiveHints, meshSizeM)[2]!;
  const nz = zPlanes.length - 1;

  // ---- footprint arrangement: x/y edges from every box face + sheet edge --
  const xEdgeSet = new Set<number>();
  const yEdgeSet = new Set<number>();
  const addBoxEdges = (box: MeshedBox): void => {
    xEdgeSet.add(snap(box.min[0]!));
    xEdgeSet.add(snap(box.max[0]!));
    yEdgeSet.add(snap(box.min[1]!));
    yEdgeSet.add(snap(box.max[1]!));
  };
  for (const box of prepared.allBoxes) addBoxEdges(box);
  for (const sheet of sheets) {
    const uEdges = sheet.uAxis === 0 ? xEdgeSet : yEdgeSet;
    const vEdges = sheet.vAxis === 0 ? xEdgeSet : yEdgeSet;
    uEdges.add(snap(sheet.uMin));
    uEdges.add(snap(sheet.uMax));
    vEdges.add(snap(sheet.vMin));
    vEdges.add(snap(sheet.vMax));
  }
  const xs = [...xEdgeSet].sort((a, b) => a - b);
  const ys = [...yEdgeSet].sort((a, b) => a - b);

  // ---- sheet-seam merge barriers (round 23) ------------------------------
  // A tile's interior must not cross a sheet footprint edge. The shared
  // `finishFEMMesh` tags a facet as sheet-PEC only when ALL THREE of its
  // vertices lie within ONE sheet, so a footprint triangle straddling a
  // seam between two abutting ground sheets is tagged by NEITHER
  // (round-22 defect: 366 straddling triangles, 122.37 mm² unmarked,
  // ground_f split off as a separate component; M2 has ZERO footprint
  // nodes on any seam line). The arrangement IS split at sheet edges,
  // but the greedy merge below merges equal-hint cells across them and
  // the merged tile's uniform grid places no node on the seam. Barrier
  // indices are xs/ys positions of sheet u/v edges; the merge stops
  // before a tile interior would cross one. A tile edge MAY sit on a
  // barrier (that is the point); only interior crossings are forbidden.
  // Barriers are taken from the GROUND-plane sheets only (z = 0, the
  // four abutting ground_l/r/f/b rects). The patch sheet's edges are
  // deliberately NOT barriers: a patch-edge barrier splits the 0.5 mm
  // edge-strip tiles into 0.25 mm halves whose 0.125 mm grid spacing
  // falls below the 0.15 mm weld tolerance, so the weld collapses
  // those sub-cells (first attempt with all-sheet barriers: 744
  // degenerate sub-cells). The patch edge shortfall is 6.2 mm²,
  // already graded MATCH in round 22, and is not a topological
  // defect — the ground plane is the defect under repair.
  //
  // Second barrier source (round 23, same mechanism at a box edge):
  // a conductor box whose horizontal face lies exactly at z = 0 (the
  // coax frame boxes, top face at z = 0). A footprint triangle
  // straddling a frame edge gets its tet region from its centroid, so
  // the frame-top facet is untagged where the centroid falls in PTFE
  // — the ground-only repair left exactly one such pinhole
  // (13 raster cells, 0.13 mm², χ −1 vs 0). The pin is excluded by
  // the face-at-0 test (it spans through z = 0); PTFE is excluded
  // by the conductor test; substrate boxes are excluded by both.
  const xBarrier = new Set<number>();
  const yBarrier = new Set<number>();
  {
    const xIndex = new Map(xs.map((x, i) => [x, i] as const));
    const yIndex = new Map(ys.map((y, i) => [y, i] as const));
    const addX = (v: number): void => {
      const i = xIndex.get(snap(v));
      if (i !== undefined) xBarrier.add(i);
    };
    const addY = (v: number): void => {
      const i = yIndex.get(snap(v));
      if (i !== undefined) yBarrier.add(i);
    };
    for (const sheet of sheets) {
      if (sheet.axis !== 2 || Math.abs(sheet.plane) > 1e-12) continue;
      for (const [axis, lo, hi] of [
        [sheet.uAxis, sheet.uMin, sheet.uMax],
        [sheet.vAxis, sheet.vMin, sheet.vMax],
      ] as const) {
        if (axis === 0) {
          addX(lo);
          addX(hi);
        } else if (axis === 1) {
          addY(lo);
          addY(hi);
        }
      }
    }
    for (const box of prepared.allBoxes) {
      if (!box.conductor) continue;
      if (Math.abs(box.max[2]!) > 1e-12 && Math.abs(box.min[2]!) > 1e-12) continue;
      addX(box.min[0]!);
      addX(box.max[0]!);
      addY(box.min[1]!);
      addY(box.max[1]!);
    }
    // Round-37 pin-conformity variant (opts.pinBarrier): the probe box
    // spans through z = 0, so the face-at-0 test above excludes it and
    // its edges are not barriers; the greedy merge then spans the pin
    // square and the footprint triangulation straddles the pin/ptfe
    // interface (round-36 §1.4: pin bottom face 2.1511 vs exact 1.69
    // mm², drive annulus short by the same 0.4611 mm², 3.49 mm³
    // dielectric re-labelled PEC). With this flag the probe's x/y
    // edges become barriers, so tiles end at the pin square and the
    // triangulation conforms. Default (unset) is byte-identical to
    // before (fidelity gate: M3 regen md5 d2401ab9…).
    if (opts?.pinBarrier) {
      for (const box of prepared.allBoxes) {
        if (box.id !== "probe") continue;
        addX(box.min[0]!);
        addX(box.max[0]!);
        addY(box.min[1]!);
        addY(box.max[1]!);
      }
    }
  }

  // ---- patch-edge node lines (round 40, candidate 4, opts.patchEdgeNodes)
  // The nt footprint triangulation places no node on the patch sheet's
  // radiating edges (x = +/-14.1042 in gxonly mode): the band tile spans
  // [13.8542, 14.3542] with a 0.1667 mm uniform grid, so the edge falls
  // exactly mid-cell and the boundary takes the inner node — the meshed
  // patch is 28.0418 mm long, not 28.2084 (round-39 §1.1). With this flag
  // the horizontal sheets' edge coordinates are inserted as extra grid
  // lines inside any tile they cross, so the triangulation conforms to
  // the sheet edges. The tile's uniform spacing is NOT changed (the
  // inserted line only splits one 0.1667 mm cell into two 0.0833 mm
  // cells, so the band x-ext p50 stays 0.1667 mm) — a spacing change
  // would confound the test with candidate (2). Only coordinates that
  // fall strictly inside a tile are inserted (a coordinate on a tile
  // edge is already a grid node); `insertedX`/`insertedY` record the
  // coordinates actually inserted, and the weld pass below treats nodes
  // on those lines as run-breakers (the 0.0833 mm gaps are below the
  // 0.15 mm weld tolerance and would otherwise be welded away).
  // Default (unset) is byte-identical to before (fidelity gate: M3
  // regen md5 d2401ab9…).
  const edgeCoordX = new Set<number>();
  const edgeCoordY = new Set<number>();
  if (opts?.patchEdgeNodes) {
    for (const sheet of sheets) {
      if (sheet.axis !== 2) continue;
      const uSet = sheet.uAxis === 0 ? edgeCoordX : edgeCoordY;
      const vSet = sheet.vAxis === 0 ? edgeCoordX : edgeCoordY;
      uSet.add(snap(sheet.uMin));
      uSet.add(snap(sheet.uMax));
      vSet.add(snap(sheet.vMin));
      vSet.add(snap(sheet.vMax));
    }
  }
  // Round 41 (opts.patchEdgeNodes === "patch", variant 4b): the patch
  // sheet's rectangle, used to confine inserted lines to tiles
  // overlapping it. The patch sheet is the unique horizontal (axis==2)
  // sheet above z=0 (ground sheets sit at plane 0); the throw guards
  // against silently misidentifying it if the model ever gains another
  // raised horizontal sheet. Full mode (=== true) leaves patchRect
  // undefined and the insertion below is unrestricted, exactly as in
  // round 40. The weld run-breakers below stay global (they key off
  // insertedX/insertedY, the coordinates actually inserted), so the
  // full-vs-patch-range comparison isolates the grid-line insertion
  // extent with identical weld behaviour; no node lies on x=+/-14.1042
  // outside the patch range in either variant except via insertion
  // (M3 has zero nodes there), so the breaker set is vacuous outside
  // the patch range in the patch-range variant.
  let patchRect: { x0: number; x1: number; y0: number; y1: number } | undefined;
  if (opts?.patchEdgeNodes === "patch") {
    const patchSheets = sheets.filter((s) => s.axis === 2 && Math.abs(s.plane) > 1e-12);
    if (patchSheets.length !== 1) {
      throw new Error(`patchEdgeNodes='patch': expected exactly one horizontal sheet above z=0, found ${patchSheets.length}`);
    }
    const ps = patchSheets[0]!;
    const xRange: [number, number] = ps.uAxis === 0 ? [ps.uMin, ps.uMax] : [ps.vMin, ps.vMax];
    const yRange: [number, number] = ps.uAxis === 1 ? [ps.uMin, ps.uMax] : [ps.vMin, ps.vMax];
    patchRect = {
      x0: snap(Math.min(xRange[0], xRange[1])),
      x1: snap(Math.max(xRange[0], xRange[1])),
      y0: snap(Math.min(yRange[0], yRange[1])),
      y1: snap(Math.max(yRange[0], yRange[1])),
    };
  }
  const insertedX = new Set<number>();
  const insertedY = new Set<number>();

  // Per arrangement cell: (hx, hy) = min over boxes covering the centre.
  // A box contributes its hint's per-axis size (or max_size_m); the airbox
  // contributes the default mesh size. z is deliberately ignored here: the
  // footprint size is the min over ALL z-layers (conservative; the pin
  // square is 0.5 mm instead of 0.625 mm at substrate z, negligible).
  const hintXY = (box: MeshedBox): { x: number; y: number } => {
    const hint = hintByRegion.get(box.id);
    return {
      x: hint?.max_size_by_axis_m?.x ?? hint?.max_size_m ?? meshSizeM,
      y: hint?.max_size_by_axis_m?.y ?? hint?.max_size_m ?? meshSizeM,
    };
  };
  const EPS = COORD_SNAP_M;
  interface Cell {
    ix: number;
    iy: number;
    hx: number;
    hy: number;
  }
  const cells: Cell[][] = [];
  let arrangementCells = 0;
  for (let ix = 0; ix < xs.length - 1; ix += 1) {
    cells[ix] = [];
    const x0 = xs[ix]!;
    const x1 = xs[ix + 1]!;
    if (!(x1 > x0)) continue;
    for (let iy = 0; iy < ys.length - 1; iy += 1) {
      const y0 = ys[iy]!;
      const y1 = ys[iy + 1]!;
      if (!(y1 > y0)) continue;
      const cx = (x0 + x1) / 2;
      const cy = (y0 + y1) / 2;
      let hx = meshSizeM;
      let hy = meshSizeM;
      for (const box of prepared.allBoxes) {
        if (
          box.min[0]! - EPS <= cx && cx <= box.max[0]! + EPS &&
          box.min[1]! - EPS <= cy && cy <= box.max[1]! + EPS
        ) {
          const h = hintXY(box);
          hx = Math.min(hx, h.x);
          hy = Math.min(hy, h.y);
        }
      }
      cells[ix]![iy] = { ix, iy, hx, hy };
      arrangementCells += 1;
    }
  }

  // ---- greedy merge of equal-(hx,hy) cells into rectangular tiles ---------
  interface Tile {
    x0: number;
    x1: number;
    y0: number;
    y1: number;
    hx: number;
    hy: number;
  }
  const visited = new Set<string>();
  const tiles: Tile[] = [];
  const sameSize = (a: Cell | undefined, b: Cell | undefined): boolean =>
    !!a && !!b && a.hx === b.hx && a.hy === b.hy;
  for (let ix = 0; ix < xs.length - 1; ix += 1) {
    for (let iy = 0; iy < ys.length - 1; iy += 1) {
      const seed = cells[ix]?.[iy];
      if (!seed || visited.has(`${ix},${iy}`)) continue;
      let w = 1;
      while (
        ix + w < xs.length - 1 &&
        !xBarrier.has(ix + w) &&
        sameSize(cells[ix + w]?.[iy], seed) &&
        !visited.has(`${ix + w},${iy}`)
      ) {
        w += 1;
      }
      let h = 1;
      let grow = true;
      while (grow && iy + h < ys.length - 1 && !yBarrier.has(iy + h)) {
        for (let k = 0; k < w; k += 1) {
          if (!sameSize(cells[ix + k]?.[iy + h], seed) || visited.has(`${ix + k},${iy + h}`)) {
            grow = false;
            break;
          }
        }
        if (grow) h += 1;
      }
      for (let k = 0; k < w; k += 1) {
        for (let m = 0; m < h; m += 1) visited.add(`${ix + k},${iy + m}`);
      }
      tiles.push({ x0: xs[ix]!, x1: xs[ix + w]!, y0: ys[iy]!, y1: ys[iy + h]!, hx: seed.hx, hy: seed.hy });
    }
  }

  // ---- footprint nodes: per-tile uniform grids, deduplicated by snap ------
  // nodeIndex/nodeX/nodeY are `let`: the weld pass below rebuilds them
  // (merging drift pairs) and the grids' nodeAt tables are remapped
  // through the weld. Triangulation reads corners from nodeAt, never
  // from raw coordinates, so it always sees welded nodes.
  let nodeIndex = new Map<string, number>();
  let nodeX: number[] = [];
  let nodeY: number[] = [];
  const addNode = (x: number, y: number): number => {
    const sx = snap(x);
    const sy = snap(y);
    const key = `${sx},${sy}`;
    const existing = nodeIndex.get(key);
    if (existing !== undefined) return existing;
    const idx = nodeX.length;
    nodeIndex.set(key, idx);
    nodeX.push(sx);
    nodeY.push(sy);
    return idx;
  };
  interface TileGrid {
    tile: Tile;
    nx: number;
    ny: number;
    gx: number[]; // node x coords, length nx+1
    gy: number[]; // node y coords, length ny+1
    nodeAt: number[][]; // footprint node index per (i, j) grid point
  }
  const grids: TileGrid[] = tiles.map((tile) => {
    let nx = Math.max(1, Math.ceil((tile.x1 - tile.x0) / tile.hx - 1e-9));
    let ny = Math.max(1, Math.ceil((tile.y1 - tile.y0) / tile.hy - 1e-9));
    const gx: number[] = [];
    const gy: number[] = [];
    for (let k = 0; k <= nx; k += 1) gx.push(tile.x0 + ((tile.x1 - tile.x0) * k) / nx);
    for (let k = 0; k <= ny; k += 1) gy.push(tile.y0 + ((tile.y1 - tile.y0) * k) / ny);
    // Round 40 (opts.patchEdgeNodes): insert sheet-edge coordinates that
    // fall strictly inside the tile as extra grid lines (see the note
    // above). The uniform spacing is untouched; only one cell is split.
    // Round 41 ("patch" mode): an x-line is inserted only into tiles
    // whose y-range overlaps the patch rectangle, and a y-line only
    // into tiles whose x-range overlaps it — so the ring/outer/air
    // triangulation along the patch-edge lines is untouched. A tile
    // straddling the patch boundary still gets the line across its
    // full extent (overlap, not containment: containment would leave
    // the outline incomplete where the tile crosses the boundary);
    // any such spill is measured by the construction gates, not assumed
    // away. With the flag off this block is skipped entirely, exactly
    // as before.
    if (opts?.patchEdgeNodes) {
      const overlapsPatchY = (tile: Tile): boolean =>
        !patchRect || (tile.y0 < patchRect.y1 - COORD_SNAP_M && tile.y1 > patchRect.y0 + COORD_SNAP_M);
      const overlapsPatchX = (tile: Tile): boolean =>
        !patchRect || (tile.x0 < patchRect.x1 - COORD_SNAP_M && tile.x1 > patchRect.x0 + COORD_SNAP_M);
      for (const c of edgeCoordX) {
        if (
          c > tile.x0 + COORD_SNAP_M && c < tile.x1 - COORD_SNAP_M &&
          !gx.some((g) => Math.abs(g - c) <= COORD_SNAP_M) &&
          overlapsPatchY(tile)
        ) {
          gx.push(c);
          insertedX.add(c);
        }
      }
      for (const c of edgeCoordY) {
        if (
          c > tile.y0 + COORD_SNAP_M && c < tile.y1 - COORD_SNAP_M &&
          !gy.some((g) => Math.abs(g - c) <= COORD_SNAP_M) &&
          overlapsPatchX(tile)
        ) {
          gy.push(c);
          insertedY.add(c);
        }
      }
      gx.sort((a, b) => a - b);
      gy.sort((a, b) => a - b);
      nx = gx.length - 1;
      ny = gy.length - 1;
    }
    const nodeAt: number[][] = [];
    for (let i = 0; i <= nx; i += 1) {
      nodeAt[i] = [];
      for (let j = 0; j <= ny; j += 1) nodeAt[i]![j] = addNode(gx[i]!, gy[j]!);
    }
    return { tile, nx, ny, gx, gy, nodeAt };
  });
  let nFootprintNodes = nodeX.length;

  // ---- weld drift pairs on shared tile edges (M2) ------------------------
  // Two tiles sharing an edge with the same hint but different extents
  // subdivide it with slightly different steps, leaving node pairs
  // 0.001–0.164 mm apart on the edge line. Weld runs of such nodes on
  // one line (same x for a vertical line, same y for a horizontal one)
  // into a single node at their mean along-line coordinate; the line
  // coordinate itself is unchanged, so every node stays on its tile
  // edge. Runs are found per line (vertical lines first, then
  // horizontal — a node merged in the first pass no longer lies on its
  // old horizontal line, so it cannot merge twice). A run is a maximal
  // set of consecutive nodes on the line with gaps < WELD_TOL_M.
  let weldedNodes = 0;
  let weldClusters = 0;
  // Round-51 candidate W: tolerance override (default WELD_TOL_M)
  // + census. The census records pre-weld member coords and the
  // run mean so the displacement distribution is measurable.
  const weldTol = opts?.weldTolM ?? WELD_TOL_M;
  const weldCensusCells: WeldCensusCell[] = [];
  {
    const weldLine = (isVertical: boolean): void => {
      // Group node indices by line coordinate (snap-exact).
      const byLine = new Map<number, number[]>();
      for (let n = 0; n < nodeX.length; n += 1) {
        const key = isVertical ? nodeX[n]! : nodeY[n]!;
        const list = byLine.get(key) ?? [];
        list.push(n);
        byLine.set(key, list);
      }
      const remap = new Map<number, number>();
      const newX: number[] = [];
      const newY: number[] = [];
      const newIndex = new Map<string, number>();
      // Round 40 (opts.patchEdgeNodes): a node on an inserted
      // patch-edge line never joins a weld run and breaks runs spanning
      // it — its 0.0833 mm neighbours are below the 0.15 mm weld
      // tolerance and would otherwise be welded away (collapsing the
      // split cell and moving the band spacing). With the flag off no
      // node is constrained and the scan below reduces to the original.
      const isConstrained = (n: number): boolean =>
        insertedX.has(nodeX[n]!) || insertedY.has(nodeY[n]!);
      const take = (oldIdx: number, x: number, y: number): number => {
        const key = `${snap(x)},${snap(y)}`;
        const existing = newIndex.get(key);
        if (existing !== undefined) {
          remap.set(oldIdx, existing);
          return existing;
        }
        const idx = newX.length;
        newIndex.set(key, idx);
        newX.push(snap(x));
        newY.push(snap(y));
        remap.set(oldIdx, idx);
        return idx;
      };
      for (const members of byLine.values()) {
        if (members.length < 2) {
          for (const n of members) take(n, nodeX[n]!, nodeY[n]!);
          continue;
        }
        const along = isVertical ? nodeY : nodeX;
        const sorted = [...members].sort((p, q) => along[p]! - along[q]!);
        let run: number[] = [];
        const flush = (): void => {
          if (run.length === 0) return;
          if (run.length === 1) {
            take(run[0]!, nodeX[run[0]!]!, nodeY[run[0]!]!);
          } else {
            weldClusters += 1;
            weldedNodes += run.length - 1;
            const meanAlong = run.reduce((s, n) => s + along[n]!, 0) / run.length;
            const lineCoord = isVertical ? nodeX[run[0]!]! : nodeY[run[0]!]!;
            if (opts?.weldCensus) {
              const membersAlongMm = run.map((n) => along[n]! * 1000);
              const maxDispMm = Math.max(...membersAlongMm.map((m) => Math.abs(m - meanAlong * 1000)));
              weldCensusCells.push({
                vertical: isVertical,
                lineCoordMm: lineCoord * 1000,
                membersAlongMm,
                weldedAlongMm: meanAlong * 1000,
                maxDispMm,
              });
            }
            const x = isVertical ? lineCoord : meanAlong;
            const y = isVertical ? meanAlong : lineCoord;
            // All run members map to the single welded node.
            const w = take(run[0]!, x, y);
            for (let k = 1; k < run.length; k += 1) remap.set(run[k]!, w);
          }
          run = [];
        };
        for (const n of sorted) {
          if (isConstrained(n)) {
            flush();
            take(n, nodeX[n]!, nodeY[n]!);
            continue;
          }
          if (run.length === 0) {
            run = [n];
            continue;
          }
          const prev = run[run.length - 1]!;
          if (along[n]! - along[prev]! < weldTol) {
            run.push(n);
          } else {
            flush();
            run = [n];
          }
        }
        flush();
      }
      // Nodes on no line group (impossible — every node is on some line)
      // are already taken; rebuild the node tables and remap the grids.
      nodeX = newX;
      nodeY = newY;
      nodeIndex = newIndex;
      for (const grid of grids) {
        for (let i = 0; i <= grid.nx; i += 1) {
          for (let j = 0; j <= grid.ny; j += 1) {
            grid.nodeAt[i]![j] = remap.get(grid.nodeAt[i]![j]!)!;
          }
        }
      }
      nFootprintNodes = nodeX.length;
    };
    weldLine(true);
    weldLine(false);
  }

  // Edge-node buckets: for a sub-cell edge, the neighbour tile's nodes on it.
  const nodesByY = new Map<number, { x: number; idx: number }[]>();
  const nodesByX = new Map<number, { y: number; idx: number }[]>();
  for (let n = 0; n < nFootprintNodes; n += 1) {
    const byY = nodesByY.get(nodeY[n]!) ?? [];
    byY.push({ x: nodeX[n]!, idx: n });
    nodesByY.set(nodeY[n]!, byY);
    const byX = nodesByX.get(nodeX[n]!) ?? [];
    byX.push({ y: nodeY[n]!, idx: n });
    nodesByX.set(nodeX[n]!, byX);
  }
  for (const list of nodesByY.values()) list.sort((a, b) => a.x - b.x);
  for (const list of nodesByX.values()) list.sort((a, b) => a.y - b.y);
  const nodesOnHEdge = (y: number, xa: number, xb: number): number[] => {
    const out: number[] = [];
    const lo = Math.min(xa, xb);
    const hi = Math.max(xa, xb);
    for (const e of nodesByY.get(snap(y)) ?? []) {
      if (e.x > lo + COORD_SNAP_M && e.x < hi - COORD_SNAP_M) out.push(e.idx);
    }
    return out;
  };
  const nodesOnVEdge = (x: number, ya: number, yb: number): number[] => {
    const out: number[] = [];
    const lo = Math.min(ya, yb);
    const hi = Math.max(ya, yb);
    for (const e of nodesByX.get(snap(x)) ?? []) {
      if (e.y > lo + COORD_SNAP_M && e.y < hi - COORD_SNAP_M) out.push(e.idx);
    }
    return out;
  };

  // ---- triangulate every sub-cell (diagonal / fan / centroid-fan) --------
  const triangles: [number, number, number][] = [];
  let centroidFanCells = 0;
  let degenerateSubCells = 0;
  // Round-45 candidate (9-structure): ring-zone test for the uniform
  // diagonal. A sub-cell centre is in the ring iff it is outside the
  // patch rectangle, inside the +/-ringHalf square, and outside the
  // gxonly x-edge-strip band (the bands are held fixed; the geometric
  // yband has no strip tiles in gxonly, so its just-outside-patch
  // sub-cells are genuine ring sub-cells and DO flip). Bounds are
  // inclusive on the exclusion side (a centre exactly on the patch
  // edge or a strip edge counts as patch/band, never ring).
  // The ring-zone bounds come from either flag (both carry the same
  // bounds object); the ring test is shared by the round-45 flag and
  // the round-46 global flag.
  const ringZone = opts?.ringUniformDiag ?? opts?.globalUniformDiag;
  const inRingZone = (cxm: number, cym: number): boolean => {
    if (!ringZone) return false;
    const ax = Math.abs(cxm);
    const ay = Math.abs(cym);
    if (ax <= ringZone.patchHalfX && ay <= ringZone.patchHalfY) return false; // patch
    if (ax >= ringZone.xbandLo && ax <= ringZone.xbandHi && ay <= ringZone.patchHalfY) return false; // x-edge strip
    return ax <= ringZone.ringHalf && ay <= ringZone.ringHalf;
  };
  let ringUniformDiagFlips = 0;
  // Round-46 global bound test: the patch-interior zone is the patch
  // rectangle minus the x-edge-strip band (whose inner half lies
  // inside the patch rect) minus the pin neighbourhood (the pin/frame/
  // drive construction is held fixed). Bounds inclusive on the
  // exclusion side (a centre exactly on the patch edge, a strip edge,
  // or the pin box counts as patch/band/pin, never patch-interior).
  const globalZone = opts?.globalUniformDiag;
  const inPatchZone = (cxm: number, cym: number): boolean => {
    if (!globalZone) return false;
    const ax = Math.abs(cxm);
    const ay = Math.abs(cym);
    if (ax > globalZone.patchHalfX || ay > globalZone.patchHalfY) return false; // outside patch
    if (ax >= globalZone.xbandLo && ax <= globalZone.xbandHi) return false; // x-edge strip
    if (Math.abs(cxm - globalZone.pinCx) <= globalZone.pinHalf && ay <= globalZone.pinHalf) return false; // pin neighbourhood
    return true;
  };
  let globalUniformDiagFlips = 0;
  let globalUniformDiagPatchFlips = 0;
  // Round-48 candidate A: the outer-substrate zone is the substrate
  // annulus outside the ring square. Bounds inclusive on the
  // exclusion side (a centre exactly on the ring square counts as
  // ring, never outer).
  const outerZone = opts?.outerUniformDiag;
  const inOuterZone = (cxm: number, cym: number): boolean => {
    if (!outerZone) return false;
    const ax = Math.abs(cxm);
    const ay = Math.abs(cym);
    if (ax <= outerZone.ringHalf && ay <= outerZone.ringHalf) return false; // ring square (patch/ring/strip/pin)
    return ax <= outerZone.subHalf && ay <= outerZone.subHalf;
  };
  let outerUniformDiagFlips = 0;
  // Round-50 candidate B': the strip-band zone is the gxonly
  // x-edge-strip band (both halves). Bounds inclusive on the
  // exclusion side (a centre exactly on a strip edge counts as
  // band, never patch/ring — same convention as the r49 census
  // zone, which tests strip before patch).
  const stripZone = opts?.stripUniformDiag;
  const inStripZone = (cxm: number, cym: number): boolean => {
    if (!stripZone) return false;
    const ax = Math.abs(cxm);
    const ay = Math.abs(cym);
    if (Math.abs(cxm - stripZone.pinCx) <= stripZone.pinHalf && ay <= stripZone.pinHalf) return false; // pin held
    return ax >= stripZone.xbandLo && ax <= stripZone.xbandHi && ay <= stripZone.patchHalfY;
  };
  let stripUniformDiagFlips = 0;
  // Round-49 candidate B: census zone + flip zone. The census zone
  // uses the fanCensus bounds; the flip zone uses the fanCornerFlip
  // bounds (patch rect or x-edge-strip band, pin box excluded).
  const censusBounds = opts?.fanCensus;
  const censusZone = (cxm: number, cym: number): FanCensusCell["zone"] => {
    if (!censusBounds) return "air";
    const ax = Math.abs(cxm);
    const ay = Math.abs(cym);
    if (Math.abs(cxm - censusBounds.pinCx) <= censusBounds.pinHalf && ay <= censusBounds.pinHalf) return "pin";
    if (ax >= censusBounds.xbandLo && ax <= censusBounds.xbandHi && ay <= censusBounds.patchHalfY) return "strip";
    if (ax <= censusBounds.patchHalfX && ay <= censusBounds.patchHalfY) return "patch";
    if (ax <= censusBounds.ringHalf && ay <= censusBounds.ringHalf) return "ring";
    if (ax <= censusBounds.subHalf && ay <= censusBounds.subHalf) return "outer";
    return "air";
  };
  const flipBounds = opts?.fanCornerFlip;
  const inFlipZone = (cxm: number, cym: number): boolean => {
    if (!flipBounds) return false;
    const ax = Math.abs(cxm);
    const ay = Math.abs(cym);
    if (Math.abs(cxm - flipBounds.pinCx) <= flipBounds.pinHalf && ay <= flipBounds.pinHalf) return false; // pin held
    if (ax >= flipBounds.xbandLo && ax <= flipBounds.xbandHi && ay <= flipBounds.patchHalfY) return true; // strip band
    return ax <= flipBounds.patchHalfX && ay <= flipBounds.patchHalfY; // patch rect
  };
  let fanCornerFlips = 0;
  const fanCensusCells: FanCensusCell[] = [];
  const pushTri = (a: number, b: number, c: number): void => {
    const area2 = signedTriArea2(nodeX[a]!, nodeY[a]!, nodeX[b]!, nodeY[b]!, nodeX[c]!, nodeY[c]!);
    if (area2 === 0) throw new Error(`zero-area footprint triangle (${a},${b},${c})`);
    if (area2 < 0) triangles.push([a, c, b]);
    else triangles.push([a, b, c]);
  };
  for (const grid of grids) {
    const { nx, ny, nodeAt } = grid;
    for (let ci = 0; ci < nx; ci += 1) {
      for (let cj = 0; cj < ny; cj += 1) {
        // Corners from the (post-weld) node table: a corner shared by
        // two tiles is one welded node, so both tiles see the same
        // corner even when the weld moved it along the shared edge.
        const sw = nodeAt[ci]![cj]!;
        const se = nodeAt[ci + 1]![cj]!;
        const ne = nodeAt[ci + 1]![cj + 1]!;
        const nw = nodeAt[ci]![cj + 1]!;
        // Edge-line coordinates from the welded corners: nodes on a
        // tile edge share its line coordinate exactly (the weld moves
        // a node only along its edge), so bucket lookups by these
        // values find every node on the edge.
        const x0 = nodeX[sw]!;
        const x1 = nodeX[se]!;
        const y0 = nodeY[sw]!;
        const y1 = nodeY[nw]!;
        const corners = new Set([sw, se, ne, nw]);
        // Boundary nodes in cyclic order starting at SW.
        const boundary: number[] = [sw];
        for (const n of nodesOnHEdge(y0, x0, x1)) boundary.push(n);
        boundary.push(se);
        for (const n of nodesOnVEdge(x1, y0, y1)) boundary.push(n);
        boundary.push(ne);
        for (const n of nodesOnHEdge(y1, x1, x0).reverse()) boundary.push(n);
        boundary.push(nw);
        for (const n of nodesOnVEdge(x0, y1, y0).reverse()) boundary.push(n);
        // M2 weld: two boundary nodes may now be one welded node, so
        // the list can repeat a node consecutively (or wrap around).
        // Drop consecutive duplicates; a fan over a repeated vertex
        // would be a zero-area triangle. If the whole sub-cell welded
        // down to fewer than 3 distinct nodes it has no area left and
        // is skipped (counted; expected 0 — the smallest tile extent
        // here is 0.5 mm, far above the 0.15 mm weld tolerance).
        const deduped: number[] = [];
        for (const n of boundary) {
          if (deduped.length === 0 || deduped[deduped.length - 1] !== n) deduped.push(n);
        }
        if (deduped.length > 1 && deduped[0] === deduped[deduped.length - 1]) deduped.pop();
        if (deduped.length < 3) {
          degenerateSubCells += 1;
          continue;
        }
        boundary.splice(0, boundary.length, ...deduped);
        if (boundary.length === 4) {
          // Checkerboard diagonals: alternating the diagonal direction
          // between adjacent cells. In round 18 this was an attempt at
          // fixing the orientation parity (it did not — the obstruction
          // was the stored rotation, §2.4); in round 19 the orientation
          // is satisfiable for ANY triangulation by the global rule
          // below, so the checkerboard is no longer load-bearing. It
          // is retained unchanged to keep this diff to the two M2
          // mechanisms (global orientation + node weld).
          // Round-45 candidate (9-structure): with
          // opts.ringUniformDiag set, a clean ring sub-cell always
          // takes the SW-NE branch (the even branch — D2's uniform
          // diagonal direction) instead of the checkerboard parity.
          // The sub-cell centre (x0+x1)/2, (y0+y1)/2 is post-weld.
          // Fan/centroid-fan sub-cells never reach this branch.
          // Round-46 global bound test: with opts.globalUniformDiag
          // set, a clean sub-cell in the ring zone OR the patch-
          // interior zone always takes the SW-NE branch. The ring
          // subset of the flips is the round-45 count; the patch
          // subset is counted separately.
          // Round-48 candidate A: with opts.outerUniformDiag set, a
          // clean sub-cell in the outer-substrate zone always takes
          // the SW-NE branch. Together with the global flag this
          // makes EVERY substrate footprint clean sub-cell uniform.
          const ringUniform = inRingZone((x0 + x1) / 2, (y0 + y1) / 2);
          const patchUniform = inPatchZone((x0 + x1) / 2, (y0 + y1) / 2);
          const globalUniform = ringUniform || patchUniform;
          const outerUniform = inOuterZone((x0 + x1) / 2, (y0 + y1) / 2);
          const stripUniform = inStripZone((x0 + x1) / 2, (y0 + y1) / 2);
          // Count only sub-cells whose diagonal actually CHANGES
          // (odd-parity cells forced onto the even branch); even-parity
          // cells already take this branch.
          if (ringUniform && (ci + cj) % 2 !== 0) ringUniformDiagFlips += 1;
          if (globalUniform && (ci + cj) % 2 !== 0) {
            globalUniformDiagFlips += 1;
            if (patchUniform) globalUniformDiagPatchFlips += 1;
          }
          if (outerUniform && (ci + cj) % 2 !== 0) outerUniformDiagFlips += 1;
          if (stripUniform && (ci + cj) % 2 !== 0) stripUniformDiagFlips += 1;
          if ((ci + cj) % 2 === 0 || ringUniform || globalUniform || outerUniform || stripUniform) {
            pushTri(sw, se, ne);
            pushTri(sw, ne, nw);
          } else {
            pushTri(se, ne, nw);
            pushTri(se, nw, sw);
          }
          continue;
        }
        // Fan corner: a corner whose two adjacent boundary edges are clean
        // (its cyclic neighbours are the adjacent corners, not mid-nodes).
        const nB = boundary.length;
        const cornerNames: ("SW" | "SE" | "NE" | "NW")[] = ["SW", "SE", "NE", "NW"];
        const cleanCorners: number[] = [];
        const cleanCornerNames: ("SW" | "SE" | "NE" | "NW")[] = [];
        for (let ci2 = 0; ci2 < 4; ci2 += 1) {
          const c = [sw, se, ne, nw][ci2]!;
          const p = boundary.indexOf(c);
          const prev = boundary[(p - 1 + nB) % nB]!;
          const next = boundary[(p + 1) % nB]!;
          if (corners.has(prev) && corners.has(next)) {
            cleanCorners.push(c);
            cleanCornerNames.push(cornerNames[ci2]!);
          }
        }
        let fan: number | null = cleanCorners.length > 0 ? cleanCorners[0]! : null;
        // Round-49 candidate B: in the flip zone, a fan sub-cell with
        // >=2 clean corners takes the LAST clean corner as apex
        // instead of the first. Same node set, same triangle count
        // (nB-2), same sub-cell area — only the fan apex changes.
        if (fan !== null && cleanCorners.length >= 2 && inFlipZone((x0 + x1) / 2, (y0 + y1) / 2)) {
          fan = cleanCorners[cleanCorners.length - 1]!;
          fanCornerFlips += 1;
        }
        // Round-49 census (diagnostic only): record every
        // fan/centroid-fan sub-cell with its zone and clean corners.
        if (censusBounds) {
          fanCensusCells.push({
            cxMm: ((x0 + x1) / 2) * 1000,
            cyMm: ((y0 + y1) / 2) * 1000,
            zone: censusZone((x0 + x1) / 2, (y0 + y1) / 2),
            branch: fan !== null ? "fan" : "centroid",
            nBoundary: nB,
            cleanCorners: cleanCornerNames,
          });
        }
        if (fan !== null) {
          const start = boundary.indexOf(fan);
          const order = [...boundary.slice(start), ...boundary.slice(0, start)];
          for (let i = 1; i + 1 < order.length; i += 1) {
            pushTri(fan, order[i]!, order[i + 1]!);
          }
        } else {
          // No clean corner (finer neighbours on >=3 sides): centroid fan.
          const cx = (x0 + x1) / 2;
          const cy = (y0 + y1) / 2;
          const cent = addNode(cx, cy);
          centroidFanCells += 1;
          for (let i = 0; i < nB; i += 1) {
            pushTri(cent, boundary[i]!, boundary[(i + 1) % nB]!);
          }
        }
      }
    }
  }
  // NOTE: centroid-fan cells add nodes AFTER the bucket build; those nodes
  // are cell-interior (never on another cell's edge), so no bucket update
  // is needed. Recompute the footprint node count now.
  const nNodesFinal = nodeX.length;

  // ---- prism orientation: global-rule main-diagonal selection (M2) ------
  const nTri = triangles.length;
  // Dual adjacency: footprint edge -> the triangles sharing it (each
  // edge is shared by at most 2 triangles in a triangulation).
  const edgeToTris = new Map<string, number[]>();
  for (let t = 0; t < nTri; t += 1) {
    const [a, b, c] = triangles[t]!;
    for (const e of [diagKey(a, b), diagKey(b, c), diagKey(c, a)]) {
      const list = edgeToTris.get(e) ?? [];
      list.push(t);
      edgeToTris.set(e, list);
    }
  }
  for (const [e, list] of edgeToTris) {
    if (list.length > 2) throw new Error(`footprint edge ${e} shared by ${list.length} triangles`);
  }
  // Global diagonal rule: on footprint edge (u, v) the shared quad's
  // diagonal is (min(u,v) bottom -> max(u,v) top). A diagonal is a
  // [bottomNode, topNode] pair; both prisms sharing the edge agree on
  // it by construction, whatever their stored rotation.
  // Round-38 (3) diagonal-handedness test (opts.diagFlip): reversing
  // the global vertex order (max bottom -> min top) is still a total
  // order, so the same acyclicity proof holds — exactly one of the 6
  // splits matches each triangle and the fallback stays 0. Default
  // (unset) is byte-identical to before (fidelity gate: M3 regen
  // md5 d2401ab9…).
  type Diag = [number, number]; // [bottom node, top node]
  // Round-51 candidate P: the global rule keys off a fixed total
  // order on nodes. 'index' is the M2 default (node id); 'yx'
  // orders lexicographically by (y, x) coordinates; 'xy'
  // (round-52 candidate P2, the transpose of P) orders by
  // (x, y) coordinates (node pairs are distinct points, so both
  // are total). diagFlip reverses the index order and must not
  // combine with a prism order (confounded).
  if (opts?.prismOrder && opts?.diagFlip) {
    throw new Error("prismOrder must not combine with diagFlip (confounded variant)");
  }
  // Round-53 candidate P-subset: the zone restriction needs a
  // coordinate order to restrict; combining with diagFlip is already
  // refused above (confounded variant).
  const subsetZone = opts?.prismOrderZone;
  if (subsetZone && !opts?.prismOrder) {
    throw new Error("prismOrderZone requires prismOrder (yx|xy)");
  }
  if (subsetZone && opts?.prismOrder === "index") {
    throw new Error("prismOrderZone requires a coordinate prismOrder (yx|xy), not index");
  }
  // Patch zone: patch rectangle minus the pin box (inclusive on the
  // exclusion side, same convention as inPatchZone: a node exactly
  // on the patch edge counts as patch, a node exactly on the pin-box
  // edge counts as pin). Complement zone (round-54 candidate P4):
  // the negation of the patch-rectangle predicate — a node is
  // in-zone iff it lies OUTSIDE the patch rectangle. The pin box is
  // inside the patch rectangle, so pin-box nodes are out-of-zone
  // (index order) automatically and the port construction is held
  // fixed exactly as in P3.
  // Ring zone (round-55 candidate P5): inside the ring square AND
  // outside the patch rectangle. A node exactly on the ring-square
  // edge counts as ring; a node exactly on the patch edge counts as
  // patch (hence out of the ring). The pin box is inside the patch
  // rectangle, so it stays on index order automatically.
  // Outer zone (round-55 candidate P6): inside the substrate square
  // AND outside the ring square. A node exactly on the ring edge
  // counts as ring (hence out of the outer zone); a node exactly on
  // the substrate edge counts as outer. Air nodes (outside the
  // substrate square) stay on index order. Ring and outer are
  // disjoint and together with patch (+air) partition all nodes.
  const inSubsetZone = (n: number): boolean => {
    if (!subsetZone) return false;
    const x = nodeX[n]!;
    const y = nodeY[n]!;
    const inPatchRect =
      Math.abs(x) <= subsetZone.patchHalfX && Math.abs(y) <= subsetZone.patchHalfY;
    if (subsetZone.complement) return !inPatchRect;
    if (subsetZone.ring) {
      if (inPatchRect) return false;
      return Math.abs(x) <= subsetZone.ringHalf && Math.abs(y) <= subsetZone.ringHalf;
    }
    if (subsetZone.outer) {
      if (Math.abs(x) <= subsetZone.ringHalf && Math.abs(y) <= subsetZone.ringHalf) return false;
      return Math.abs(x) <= subsetZone.subHalf && Math.abs(y) <= subsetZone.subHalf;
    }
    if (!inPatchRect) return false;
    if (Math.abs(x - subsetZone.pinCx) <= subsetZone.pinHalf && Math.abs(y) <= subsetZone.pinHalf) return false;
    return true;
  };
  type PrismOrder = "index" | "yx" | "xy";
  const orderLess = (order: PrismOrder, u: number, v: number): boolean => {
    if (subsetZone && order !== "index") {
      // Zone-restricted order (round-53): hybrid total order — the
      // in-zone node sorts first; within the zone the coordinate
      // order applies, outside it the index order applies.
      const zu = inSubsetZone(u);
      const zv = inSubsetZone(v);
      if (zu !== zv) return zu;
      if (!zu) return u < v;
    }
    return order === "yx"
      ? nodeY[u]! < nodeY[v]! || (nodeY[u]! === nodeY[v]! && nodeX[u]! < nodeX[v]!)
      : order === "xy"
        ? nodeX[u]! < nodeX[v]! || (nodeX[u]! === nodeX[v]! && nodeY[u]! < nodeY[v]!)
        : u < v;
  };
  const globalDiag = (order: PrismOrder, u: number, v: number): Diag => {
    const less = orderLess(order, u, v);
    return opts?.diagFlip ? (less ? [v, u] : [u, v]) : less ? [u, v] : [v, u];
  };
  const sameDiag = (d1: Diag, d2: Diag): boolean => d1[0] === d2[0] && d1[1] === d2[1];
  // A prism split is identified by its main space diagonal: bottom node
  // p and top node (q' or r'), where (p, q, r) is the triangle's cyclic
  // order starting at p. The 6 candidates and their side diagonals
  // (verified by brute-force enumeration of all 3-tet prism splits):
  //   main p->r': faces (p,q): (p,q'), (q,r): (q,r'), (r,p): (p,r')
  //   main p->q': faces (p,q): (p,q'), (q,r): (r,q'), (r,p): (p,r')
  // The two families differ only on the (q,r) face. The prescribed
  // diagonals are acyclic — a global vertex order admits no directed
  // cycle — and the 6 patterns are exactly the non-cyclic ones, so
  // exactly one candidate matches each triangle. A triangle with no
  // (or multiple) matches falls back to the centroid split; that is a
  // safety net for a bug, not a parity outcome, and is reported.
  interface PrismSplit {
    p: number; // bottom endpoint of the main diagonal
    fwd: boolean; // true iff the main diagonal is p -> q' (else p -> r')
  }
  const splitFor = (order: PrismOrder, t: number): PrismSplit | null => {
    const [a, b, c] = triangles[t]!;
    const cyc = [a, b, c];
    const faces: [number, number][] = [[a, b], [b, c], [c, a]];
    const prescribed = faces.map(([u, v]) => globalDiag(order, u, v));
    let match: PrismSplit | null = null;
    let matches = 0;
    for (let pi = 0; pi < 3; pi += 1) {
      const p = cyc[pi]!;
      const q = cyc[(pi + 1) % 3]!;
      const r = cyc[(pi + 2) % 3]!;
      for (const fwd of [false, true]) {
        const cand = new Map<string, Diag>([
          [diagKey(p, q), [p, q]],
          [diagKey(q, r), fwd ? [r, q] : [q, r]],
          [diagKey(r, p), [p, r]],
        ]);
        let ok = true;
        for (let f = 0; f < 3; f += 1) {
          const d = cand.get(diagKey(faces[f]![0]!, faces[f]![1]!))!;
          if (!sameDiag(d, prescribed[f]!)) {
            ok = false;
            break;
          }
        }
        if (ok) {
          matches += 1;
          match = { p, fwd };
        }
      }
    }
    return matches === 1 ? match : null;
  };
  const fallback = new Set<number>();
  const splits = new Map<number, PrismSplit>();
  // Round-51 candidate P: when an alternative order is set, compute
  // the split under BOTH orders and count the triangles whose split
  // differs — that count sizes the perturbation before any solve.
  // The alternative order's split is the one used.
  let prismOrderDiffSplits = 0;
  let prismOrderZoneTris = 0;
  let prismOrderZoneBoundaryTris = 0;
  let prismOrderZoneDiffSplits = 0;
  let prismOrderZoneBoundaryDiffSplits = 0;
  for (let t = 0; t < nTri; t += 1) {
    if (opts?.prismOrder) {
      const sIndex = splitFor("index", t);
      const sNew = splitFor(opts.prismOrder, t);
      const same =
        sIndex !== null &&
        sNew !== null &&
        sIndex.p === sNew.p &&
        sIndex.fwd === sNew.fwd;
      if (!same) prismOrderDiffSplits += 1;
      if (subsetZone) {
        // Zone class of this triangle: fully in-zone (all three
        // nodes in the zone — its split is exactly the full
        // coordinate-order split), straddling (mixed nodes — its
        // split is a hybrid), or fully outside (index split, never
        // differs by construction).
        const [a, b, c] = triangles[t]!;
        const nIn =
          (inSubsetZone(a) ? 1 : 0) + (inSubsetZone(b) ? 1 : 0) + (inSubsetZone(c) ? 1 : 0);
        if (nIn === 3) {
          prismOrderZoneTris += 1;
          if (!same) prismOrderZoneDiffSplits += 1;
        } else if (nIn > 0) {
          prismOrderZoneBoundaryTris += 1;
          if (!same) prismOrderZoneBoundaryDiffSplits += 1;
        }
      }
      if (sNew === null) fallback.add(t);
      else splits.set(t, sNew);
    } else {
      const s = splitFor("index", t);
      if (s === null) fallback.add(t);
      else splits.set(t, s);
    }
  }
  // Single deterministic pass (M2); no BFS, no set cover.
  const orientationRounds = 1;

  // ---- vertices: footprint nodes x z-planes, then fallback centroids -----
  const nFallbackTris = fallback.size;
  const nCentroidVerts = nFallbackTris * nz;
  const vertexCount = nNodesFinal * (nz + 1) + nCentroidVerts;
  const vertices = new Float64Array(vertexCount * 3);
  for (let iz = 0; iz <= nz; iz += 1) {
    for (let n = 0; n < nNodesFinal; n += 1) {
      const v = (iz * nNodesFinal + n) * 3;
      vertices[v] = nodeX[n]!;
      vertices[v + 1] = nodeY[n]!;
      vertices[v + 2] = zPlanes[iz]!;
    }
  }
  const centroidBase = nNodesFinal * (nz + 1);
  const fallbackIndex = new Map<number, number>();
  [...fallback].sort((a, b) => a - b).forEach((t, i) => fallbackIndex.set(t, i));
  const centroidVertex = (t: number, iz: number): number => {
    const fi = fallbackIndex.get(t)!;
    const v = centroidBase + fi * nz + iz;
    const [a, b, c] = triangles[t]!;
    vertices[v * 3] = (nodeX[a]! + nodeX[b]! + nodeX[c]!) / 3;
    vertices[v * 3 + 1] = (nodeY[a]! + nodeY[b]! + nodeY[c]!) / 3;
    vertices[v * 3 + 2] = (zPlanes[iz]! + zPlanes[iz + 1]!) / 2;
    return v;
  };
  const vertexAt = (node: number, iz: number): number => iz * nNodesFinal + node;
  const coord = (index: number): Vec3 => [vertices[index * 3]!, vertices[index * 3 + 1]!, vertices[index * 3 + 2]!];

  // ---- prisms -> tets ------------------------------------------------------
  const tets: number[] = [];
  const tetRegions: number[] = [];
  const warnings: string[] = [];
  let minPrismQuality = 1;
  const regionOf = (cx: number, cy: number, cz: number): number => {
    for (const box of boxes) {
      if (
        cx > box.min[0]! && cx < box.max[0]! &&
        cy > box.min[1]! && cy < box.max[1]! &&
        cz > box.min[2]! && cz < box.max[2]!
      ) {
        return box.attribute;
      }
    }
    return FEM_REGION_AIR;
  };
  // The two triangles splitting quad (u,v,v',u') along the given diagonal
  // key (footprint node ids u, v; diagonal (u,v') or (v,u')).
  const quadTris = (
    u: number,
    v: number,
    uB: number,
    vB: number,
    uT: number,
    vT: number,
    diag: string,
  ): [[number, number, number], [number, number, number]] => {
    const d1 = diagKey(u * 2, v * 2 + 1); // (u, v')
    if (diag === d1) return [[uB, vB, vT], [uB, vT, uT]];
    return [[vB, uB, uT], [vB, uT, vT]];
  };
  // Emit the 3 tets of the split chosen for triangle t. (p, q, r) is the
  // cyclic order starting at the main diagonal's bottom endpoint p.
  //   main p->r': (p,q,r,r'), (p,q,q',r'), (p,p',q',r')
  //   main p->q': (p,q,r,q'), (p,r,r',q'), (p,p',r',q')
  // (Each tet is written as [node, isTop] quadruples, translated through
  // the bottom/top vertex indices of this layer.)
  const emitSplit = (
    t: number,
    split: PrismSplit,
    at: (node: number, isTop: boolean) => number,
    emit: (tet: [number, number, number, number]) => void,
  ): void => {
    const [a, b, c] = triangles[t]!;
    const cyc = [a, b, c];
    const pi = cyc.indexOf(split.p);
    const p = cyc[pi]!;
    const q = cyc[(pi + 1) % 3]!;
    const r = cyc[(pi + 2) % 3]!;
    const V = (node: number, isTop: boolean): number => at(node, isTop);
    if (!split.fwd) {
      emit([V(p, false), V(q, false), V(r, false), V(r, true)]);
      emit([V(p, false), V(q, false), V(q, true), V(r, true)]);
      emit([V(p, false), V(p, true), V(q, true), V(r, true)]);
    } else {
      emit([V(p, false), V(q, false), V(r, false), V(q, true)]);
      emit([V(p, false), V(r, false), V(r, true), V(q, true)]);
      emit([V(p, false), V(p, true), V(r, true), V(q, true)]);
    }
  };
  for (let iz = 0; iz < nz; iz += 1) {
    const z0 = zPlanes[iz]!;
    const z1 = zPlanes[iz + 1]!;
    const dz = z1 - z0;
    for (let t = 0; t < nTri; t += 1) {
      const [a, b, c] = triangles[t]!;
      const cx = (nodeX[a]! + nodeX[b]! + nodeX[c]!) / 3;
      const cy = (nodeY[a]! + nodeY[b]! + nodeY[c]!) / 3;
      const cz = (z0 + z1) / 2;
      const region = regionOf(cx, cy, cz);
      const dx = Math.max(nodeX[a]!, nodeX[b]!, nodeX[c]!) - Math.min(nodeX[a]!, nodeX[b]!, nodeX[c]!);
      const dy = Math.max(nodeY[a]!, nodeY[b]!, nodeY[c]!) - Math.min(nodeY[a]!, nodeY[b]!, nodeY[c]!);
      minPrismQuality = Math.min(minPrismQuality, Math.min(dx, dy, dz) / Math.max(dx, dy, dz));
      const aT = vertexAt(a, iz + 1);
      const bT = vertexAt(b, iz + 1);
      const cT = vertexAt(c, iz + 1);
      const aB = vertexAt(a, iz);
      const bB = vertexAt(b, iz);
      const cB = vertexAt(c, iz);
      const emit = (tet: [number, number, number, number]): void => {
        const ordered = orderTet(tet[0], tet[1], tet[2], tet[3], coord);
        tets.push(...ordered);
        tetRegions.push(region);
      };
      if (!fallback.has(t)) {
        const split = splits.get(t)!;
        const bt = new Map<number, [number, number]>([
          [a, [aB, aT]],
          [b, [bB, bT]],
          [c, [cB, cT]],
        ]);
        emitSplit(t, split, (node, isTop) => bt.get(node)![isTop ? 1 : 0]!, emit);
      } else {
        const cent = centroidVertex(t, iz);
        // Top + bottom faces.
        emit([aT, bT, cT, cent]);
        emit([aB, cB, bB, cent]);
        // Side faces: the global-rule diagonal, which both prisms
        // sharing the edge agree on by construction (M2) — no neighbour
        // lookup is needed, and a fallback neighbour uses the same one.
        const footPairs: [number, number][] = [[a, b], [b, c], [c, a]];
        const sideVerts: [number, number, number, number][] = [
          [aB, bB, aT, bT],
          [bB, cB, bT, cT],
          [cB, aB, cT, aT],
        ];
        for (let s = 0; s < 3; s += 1) {
          const [u, v] = footPairs[s]!;
          const [uB, vB, uT, vT] = sideVerts[s]!;
          const d = globalDiag(opts?.prismOrder ?? "index", u, v);
          const diag = diagKey(d[0] * 2, d[1] * 2 + 1);
          const [t1, t2] = quadTris(u, v, uB, vB, uT, vT, diag);
          emit([t1[0], t1[1], t1[2], cent]);
          emit([t2[0], t2[1], t2[2], cent]);
        }
      }
    }
  }
  if (minPrismQuality < 0.2) {
    warnings.push(
      `Mesh contains high-aspect-ratio cells (min quality ${minPrismQuality.toFixed(3)}); thin features may degrade solver conditioning.`,
    );
  }
  if (fallback.size > 0) {
    warnings.push(
      `M2 global-rule orientation found no unique split for ${fallback.size} triangles (expected 0); they use the centroid fallback.`,
    );
  }
  if (degenerateSubCells > 0) {
    warnings.push(
      `${degenerateSubCells} sub-cells welded down to <3 distinct nodes and were skipped (expected 0).`,
    );
  }

  const artifact = finishFEMMesh({
    vertices,
    tets,
    tetRegions,
    minQuality: minPrismQuality,
    warnings,
    prepared,
    port,
    meshSizeM,
  });
  const stats: NonTensorMeshStats = {
    footprintNodes: nNodesFinal,
    footprintTriangles: nTri,
    tiles: tiles.length,
    arrangementCells,
    centroidFanCells,
    zPlanes: zPlanes.length,
    prisms: nTri * nz,
    fallbackTriangles: nFallbackTris,
    fallbackPrisms: nFallbackTris * nz,
    orientationRounds,
    weldedNodes,
    weldClusters,
    degenerateSubCells,
    vertices: vertexCount,
    tets: tets.length / 4,
    minPrismQuality,
    ...(ringZone ? { ringUniformDiagFlips } : {}),
    ...(globalZone ? { globalUniformDiagFlips, globalUniformDiagPatchFlips } : {}),
    ...(outerZone ? { outerUniformDiagFlips } : {}),
    ...(stripZone ? { stripUniformDiagFlips } : {}),
    ...(flipBounds ? { fanCornerFlips } : {}),
    ...(censusBounds ? { fanCensusCells } : {}),
    ...(opts?.weldCensus ? { weldCensusCells } : {}),
    ...(opts?.prismOrder ? { prismOrderDiffSplits } : {}),
    ...(opts?.prismOrderZone
      ? { prismOrderZoneTris, prismOrderZoneBoundaryTris, prismOrderZoneDiffSplits, prismOrderZoneBoundaryDiffSplits }
      : {}),
  };
  return {
    artifact,
    stats,
    footprint: {
      nodes: nodeX.map((x, i) => [x, nodeY[i]!] as [number, number]),
      triangles: triangles.map((t) => [...t] as [number, number, number]),
    },
  };
}
