/**
 * Mesh-view line generation: FDTD graded-grid plane outlines and
 * sampled FEM tet edges, as Three.js line-segment position arrays
 * (IR coordinates mapped [x,y,z] -> [x,z,-y]).
 *
 * Both generators decimate to a segment budget so a multi-million
 * cell/tet mesh stays interactive; the readout reports true counts
 * and the decimation stride.
 */

export interface FDTDGridPreview {
  nx: number;
  ny: number;
  nz: number;
  cells: number;
  dt_s: number;
  xb: number[];
  yb: number[];
  zb: number[];
}

const MAX_PLANES_PER_AXIS = 160;
const MAX_TETS_DRAWN = 15000;

function irToThree(x: number, y: number, z: number): [number, number, number] {
  return [x, z, -y];
}

/** Indices into an axis array, decimated to at most `max` entries, ends kept. */
export function decimatedIndices(count: number, max: number): number[] {
  if (count <= max) return Array.from({ length: count }, (_, i) => i);
  const stride = Math.ceil((count - 1) / (max - 1));
  const out: number[] = [];
  for (let i = 0; i < count; i += stride) out.push(i);
  if (out[out.length - 1] !== count - 1) out.push(count - 1);
  return out;
}

/**
 * Rectangle outline of every (decimated) grid plane on each axis:
 * shows the graded spacing density along all three axes.
 */
export function fdtdGridLinePositions(grid: FDTDGridPreview): {
  positions: Float32Array;
  planesDrawn: number;
  planesTotal: number;
} {
  const axes = [grid.xb, grid.yb, grid.zb];
  const lo = axes.map((a) => a[0]!);
  const hi = axes.map((a) => a[a.length - 1]!);
  const seg: number[] = [];
  let planesDrawn = 0;
  let planesTotal = 0;
  for (let axis = 0; axis < 3; axis += 1) {
    const values = axes[axis]!;
    planesTotal += values.length;
    const idx = decimatedIndices(values.length, MAX_PLANES_PER_AXIS);
    planesDrawn += idx.length;
    const [u, v] = [0, 1, 2].filter((a) => a !== axis);
    for (const i of idx) {
      const c = [0, 0, 0];
      c[axis] = values[i]!;
      const corners: [number, number][] = [
        [lo[u!]!, lo[v!]!],
        [hi[u!]!, lo[v!]!],
        [hi[u!]!, hi[v!]!],
        [lo[u!]!, hi[v!]!],
      ];
      for (let e = 0; e < 4; e += 1) {
        const a = [...c];
        const b = [...c];
        a[u!] = corners[e]![0];
        a[v!] = corners[e]![1];
        b[u!] = corners[(e + 1) % 4]![0];
        b[v!] = corners[(e + 1) % 4]![1];
        seg.push(...irToThree(a[0]!, a[1]!, a[2]!), ...irToThree(b[0]!, b[1]!, b[2]!));
      }
    }
  }
  return { positions: new Float32Array(seg), planesDrawn, planesTotal };
}

/** Edges of a stride-sampled subset of tets. */
export function tetEdgePositions(
  vertices: Float64Array,
  tetrahedra: Uint32Array,
): { positions: Float32Array; tetsDrawn: number; tetsTotal: number } {
  const tetsTotal = tetrahedra.length / 4;
  const stride = Math.max(1, Math.ceil(tetsTotal / MAX_TETS_DRAWN));
  const edges: [number, number][] = [
    [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3],
  ];
  const seg: number[] = [];
  let tetsDrawn = 0;
  for (let t = 0; t < tetsTotal; t += stride) {
    tetsDrawn += 1;
    for (const [a, b] of edges) {
      for (const corner of [a, b]) {
        const v = tetrahedra[t * 4 + corner]! * 3;
        seg.push(...irToThree(vertices[v]!, vertices[v + 1]!, vertices[v + 2]!));
      }
    }
  }
  return { positions: new Float32Array(seg), tetsDrawn, tetsTotal };
}
