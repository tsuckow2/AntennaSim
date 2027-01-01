import { describe, expect, it } from "vitest";
import { decimatedIndices, fdtdGridLinePositions, tetEdgePositions } from "../meshView";

describe("meshView", () => {
  it("decimates keeping ends", () => {
    expect(decimatedIndices(5, 10)).toEqual([0, 1, 2, 3, 4]);
    const idx = decimatedIndices(1000, 160);
    expect(idx.length).toBeLessThanOrEqual(161);
    expect(idx[0]).toBe(0);
    expect(idx[idx.length - 1]).toBe(999);
  });

  it("draws a rectangle per grid plane", () => {
    const grid = {
      nx: 2, ny: 1, nz: 1, cells: 2, dt_s: 1e-12,
      xb: [0, 0.1, 0.3], yb: [0, 0.2], zb: [0, 0.05],
    };
    const { positions, planesDrawn, planesTotal } = fdtdGridLinePositions(grid);
    expect(planesTotal).toBe(7);
    expect(planesDrawn).toBe(7);
    // 7 planes × 4 edges × 2 endpoints × 3 coords
    expect(positions.length).toBe(7 * 4 * 2 * 3);
  });

  it("samples tet edges within budget", () => {
    const vertices = new Float64Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]);
    const tets = new Uint32Array(4 * 40000);
    for (let i = 0; i < 40000; i += 1) tets.set([0, 1, 2, 3], i * 4);
    const { positions, tetsDrawn, tetsTotal } = tetEdgePositions(vertices, tets);
    expect(tetsTotal).toBe(40000);
    expect(tetsDrawn).toBeLessThanOrEqual(15000);
    expect(positions.length).toBe(tetsDrawn * 6 * 2 * 3);
  });
});
