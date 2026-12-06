import { describe, expect, it } from "vitest";
import type { ModelIR } from "../../dsl/model-ir";
import { buildFEMMesh } from "../mesh";
import { buildNonTensorFEMMesh } from "../nontensor-mesh";

// Two substrate tiles side by side: a fine tile (0.625 mm) and a coarse
// tile (2.5 mm), with a copper patch sheet straddling the seam. In the
// tensor mesher the fine tile's y-hint refines the y-planes across the
// whole model; in the non-tensor mesher it refines only its own tile.
function twoTileIR(): ModelIR {
  return {
    version: 1,
    paramSchemaVersion: 1,
    materials: [
      { name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 },
      { name: "fr4", epsilon_r: 4.4, mu_r: 1, loss_tangent: 0.02 },
    ],
    entities: [
      { id: "sub_fine", kind: "box", center: [-0.005, 0, 0.001], size: [0.01, 0.02, 0.002], material: "fr4" },
      { id: "sub_coarse", kind: "box", center: [0.005, 0, 0.001], size: [0.01, 0.02, 0.002], material: "fr4" },
      { id: "patch", kind: "sheetRect", center: [0, 0, 0.002], size: [0.012, 0.012], normal: [0, 0, 1], material: "copper" },
    ],
    ports: [],
    boundaries: [{ kind: "radiation", padding_m: 0.01 }],
    meshHints: [
      { region: "sub_fine", max_size_m: 0.005, max_size_by_axis_m: { x: 0.000625, y: 0.000625, z: 0.001 } },
      { region: "sub_coarse", max_size_m: 0.005, max_size_by_axis_m: { x: 0.0025, y: 0.0025, z: 0.001 } },
    ],
  };
}

function signedVolume(
  verts: Float64Array,
  a: number,
  b: number,
  c: number,
  d: number,
): number {
  const ax = verts[a * 3]!;
  const ay = verts[a * 3 + 1]!;
  const az = verts[a * 3 + 2]!;
  const ux = verts[b * 3]! - ax;
  const uy = verts[b * 3 + 1]! - ay;
  const uz = verts[b * 3 + 2]! - az;
  const vx = verts[c * 3]! - ax;
  const vy = verts[c * 3 + 1]! - ay;
  const vz = verts[c * 3 + 2]! - az;
  const wx = verts[d * 3]! - ax;
  const wy = verts[d * 3 + 1]! - ay;
  const wz = verts[d * 3 + 2]! - az;
  return (ux * (vy * wz - vz * wy) - uy * (vx * wz - vz * wx) + uz * (vx * wy - vy * wx)) / 6;
}

describe("non-tensor mesher", () => {
  it("is deterministic, conforming, positive-volume, and refines only its own tile", () => {
    const ir = twoTileIR();
    const first = buildNonTensorFEMMesh(ir, 0.005);
    const second = buildNonTensorFEMMesh(ir, 0.005);
    const a = first.artifact;
    const b = second.artifact;
    for (const key of ["vertices", "tetrahedra", "tetRegions", "boundaryFacets", "boundaryAttributes"] as const) {
      expect([...a[key]]).toEqual([...b[key]]);
    }
    expect(a.statistics.nodes).toBeGreaterThan(0);
    expect(a.statistics.elements).toBeGreaterThan(0);
    expect(first.stats.tiles).toBeGreaterThanOrEqual(2);
    expect(first.stats.footprintTriangles).toBeGreaterThan(0);
    // z planes are global and shared with the tensor mesher.
    const tensor = buildFEMMesh(ir, 0.005);
    expect(first.stats.zPlanes).toBeGreaterThan(1);

    // Positive volumes on every tet.
    for (let t = 0; t < a.tetrahedra.length; t += 4) {
      expect(
        signedVolume(a.vertices, a.tetrahedra[t]!, a.tetrahedra[t + 1]!, a.tetrahedra[t + 2]!, a.tetrahedra[t + 3]!),
      ).toBeGreaterThan(0);
    }

    // Conformity: no face is shared by more than 2 tets, and every
    // 1-shared (exterior) face is in the stored boundary set.
    const faceCount = new Map<string, number>();
    const faceKey = (x: number, y: number, z: number): string => {
      const s = [x, y, z].sort((p, q) => p - q);
      return `${s[0]},${s[1]},${s[2]}`;
    };
    for (let t = 0; t < a.tetrahedra.length; t += 4) {
      const v = [a.tetrahedra[t]!, a.tetrahedra[t + 1]!, a.tetrahedra[t + 2]!, a.tetrahedra[t + 3]!];
      for (const f of [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]] as const) {
        const k = faceKey(v[f[0]]!, v[f[1]]!, v[f[2]]!);
        faceCount.set(k, (faceCount.get(k) ?? 0) + 1);
      }
    }
    for (const count of faceCount.values()) expect(count).toBeLessThanOrEqual(2);
    const stored = new Set<string>();
    for (let f = 0; f < a.boundaryFacets.length; f += 3) {
      stored.add(faceKey(a.boundaryFacets[f]!, a.boundaryFacets[f + 1]!, a.boundaryFacets[f + 2]!));
    }
    for (const [k, count] of faceCount) {
      if (count === 1) expect(stored.has(k)).toBe(true);
    }
    // The patch sheet is tagged: boundary facets lie on z = 2 mm.
    let patchFacets = 0;
    for (let f = 0; f < a.boundaryFacets.length; f += 3) {
      const zs = [0, 1, 2].map((k) => a.vertices[a.boundaryFacets[f + k]! * 3 + 2]!);
      if (zs.every((z) => Math.abs(z - 0.002) < 1e-9)) patchFacets += 1;
    }
    expect(patchFacets).toBeGreaterThan(0);

    // The core claim: the fine tile does NOT refine the coarse tile.
    // The tensor mesh carries the fine y-spacing across the whole model,
    // so it has strictly more tets than the non-tensor mesh here.
    expect(a.statistics.elements).toBeLessThan(tensor.statistics.elements);
  });
});
