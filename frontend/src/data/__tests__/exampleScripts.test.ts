import { describe, expect, it } from "vitest";
import { EXAMPLE_SCRIPTS, exampleForSource } from "../exampleScripts";
import { executeParametricScript } from "../../dsl/executor";
import { estimateFEMTetCount } from "../../engine/mesh";
import { selectFEMPort } from "../../engine/fem";

describe("EXAMPLE_SCRIPTS", () => {
  it("lists every example with a unique id, label, source, and sane band", () => {
    expect(EXAMPLE_SCRIPTS.length).toBeGreaterThanOrEqual(6);
    const ids = EXAMPLE_SCRIPTS.map((e) => e.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const example of EXAMPLE_SCRIPTS) {
      expect(example.label.length).toBeGreaterThan(0);
      expect(example.source).toContain("function buildModel");
      expect(example.bandMhz.start).toBeGreaterThan(0);
      expect(example.bandMhz.stop).toBeGreaterThan(example.bandMhz.start);
    }
    // The Snyder example must be selectable (it previously had to be
    // pasted in by hand).
    expect(ids).toContain("snyder_coax");
    // Tom's 918.5 MHz MeshOregon patch designs (2026-12-27).
    expect(ids).toContain("patch_9185_fr4");
    expect(ids).toContain("patch_9185_airgap");
    const fr4 = EXAMPLE_SCRIPTS.find((e) => e.id === "patch_9185_fr4")!;
    const airgap = EXAMPLE_SCRIPTS.find((e) => e.id === "patch_9185_airgap")!;
    expect(fr4.bandMhz).toEqual({ start: 880, stop: 960 });
    expect(airgap.bandMhz).toEqual({ start: 850, stop: 990 });
    for (const example of [fr4, airgap]) {
      expect(example.source).toContain("918.5");
    }
    expect(fr4.source).toContain("trimAllowance");
    expect(airgap.source).toContain("trimStripsRemaining");
  });

  it("every example executes to a ModelIR with a port", async () => {
    for (const example of EXAMPLE_SCRIPTS) {
      const result = await executeParametricScript(example.source);
      expect(result.ir, example.id).toBeDefined();
      expect(result.ir!.ports.length, example.id).toBeGreaterThanOrEqual(1);
    }
  });

  it("airgap trim strips do not move when cut", async () => {
    const airgap = EXAMPLE_SCRIPTS.find((e) => e.id === "patch_9185_airgap")!;
    const positions = async (strips: number) => {
      const result = await executeParametricScript(airgap.source, {
        trimStripsRemaining: strips,
      });
      const tabs = result.ir!.entities.filter((e) => e.id.startsWith("trimTab"));
      const bridges = result.ir!.entities.filter((e) =>
        e.id.startsWith("tabBridge"),
      );
      return {
        tabs: tabs.map((e) => [e.id, e.center, e.size]),
        bridgeCount: bridges.length,
      };
    };
    const full = await positions(7);
    expect(full.tabs.length).toBe(7);
    // Default bridges: 10 x 2 mm per slot (FEM-transparent).
    expect(full.bridgeCount).toBe(70);
    for (const strips of [0, 3]) {
      const cut = await positions(strips);
      // Same strips at exactly the same positions; only bridges go.
      expect(cut.tabs).toEqual(full.tabs);
      expect(cut.bridgeCount).toBe(strips * 10);
    }
  });

  it("airgap suggested FEM mesh is admitted by the desktop preflight", async () => {
    // Regression (2027-01-01): at the 15 mm default the airgap mesh
    // estimates 669,414 tets and the desktop preflight (600k cap)
    // rejects the run outright. The example carries a 40 mm suggested
    // mesh; with the air grading parametric runs enable, that is
    // 310,200 tets (373,014 ungraded) after the 2027-01-01 mesh
    // audit (carrier xy hint 8->12 mm, screw heads aligned to the
    // standoff bodies; was 475,068) — admitted.
    const airgap = EXAMPLE_SCRIPTS.find((e) => e.id === "patch_9185_airgap")!;
    expect(airgap.femMeshM).toBe(0.04);
    for (const example of EXAMPLE_SCRIPTS) {
      if (example.femMeshM !== undefined) {
        expect(example.femMeshM, example.id).toBeGreaterThan(0);
      }
    }
    const result = await executeParametricScript(airgap.source);
    const ir = result.ir!;
    const port = selectFEMPort({
      model_ir: ir,
      start_mhz: airgap.bandMhz.start,
      stop_mhz: airgap.bandMhz.stop,
      steps: 1,
      mesh_size_m: airgap.femMeshM!,
      reference_impedance_ohms: 50,
    });
    expect(estimateFEMTetCount(ir, 0.015, port)).toBe(669_414);
    expect(estimateFEMTetCount(ir, airgap.femMeshM!, port)).toBe(373_014);
    expect(
      estimateFEMTetCount(ir, airgap.femMeshM!, port, { airGrading: {} }),
    ).toBe(310_200);
  });

  it("exampleForSource matches exact sources only", () => {
    for (const example of EXAMPLE_SCRIPTS) {
      expect(exampleForSource(example.source)?.id).toBe(example.id);
      expect(exampleForSource(`${example.source}\n// edited`)).toBeNull();
    }
    expect(exampleForSource("")).toBeNull();
  });
});

describe("example deep links", () => {
  it("parses ?example=<id> and falls back on unknown/missing", async () => {
    const { exampleById, exampleFromSearch, searchForExample } = await import(
      "../exampleScripts"
    );
    expect(exampleFromSearch("?example=patch_9185_airgap")?.id).toBe(
      "patch_9185_airgap",
    );
    expect(exampleFromSearch("?example=snyder_coax")?.bandMhz).toEqual({
      start: 1800,
      stop: 3000,
    });
    expect(exampleFromSearch("?example=nope")).toBeNull();
    expect(exampleFromSearch("")).toBeNull();
    expect(exampleFromSearch("?other=1")).toBeNull();
    expect(exampleById(null)).toBeNull();
    expect(searchForExample("", "patch_9185_airgap")).toBe(
      "?example=patch_9185_airgap",
    );
    expect(searchForExample("?example=snyder_coax&x=1", "dipole_fat_bar")).toBe(
      "?example=dipole_fat_bar&x=1",
    );
  });
});
