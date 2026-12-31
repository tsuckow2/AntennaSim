import { describe, expect, it } from "vitest";
import { EXAMPLE_SCRIPTS } from "../../data/exampleScripts";
import { executeParametricScript } from "../../dsl/executor";
import { prepareFEMMeshInputs } from "../mesh";

describe("all examples prepare FEM mesh inputs (overlap resolution)", () => {
  it("every example derives with port, no overlap error", async () => {
    for (const ex of EXAMPLE_SCRIPTS) {
      const exec = await executeParametricScript(ex.source);
      expect(exec.ir, ex.id).toBeTruthy();
      const port = exec.ir!.ports[0];
      const terminals = port
        ? { id: port.id, positive: [0, 0, 0] as [number, number, number], negative: [0, 0, 0] as [number, number, number] }
        : undefined;
      const prepared = prepareFEMMeshInputs(exec.ir!, 0.01, terminals);
      expect(prepared.boxes.length, ex.id).toBeGreaterThan(0);
      // no pairwise overlaps remain
      for (let i = 0; i < prepared.boxes.length; i += 1) {
        for (let j = i + 1; j < prepared.boxes.length; j += 1) {
          const a = prepared.boxes[i]!;
          const b = prepared.boxes[j]!;
          const overlap = ([0, 1, 2] as const).every(
            (ax) => a.min[ax] < b.max[ax] && a.max[ax] > b.min[ax],
          );
          expect(overlap, `${ex.id}: ${a.id} vs ${b.id}`).toBe(false);
        }
      }
    }
  }, 120000);
});
