import { beforeEach, describe, expect, it, vi } from "vitest";

// The store talks to browser workers through engine/wasm and
// dsl/run-in-worker; mock that boundary so state transitions run
// without a DOM (same pattern as dslStore.fdtd.test.ts).
vi.mock("../../engine/wasm", () => ({
  runBrowserFEM: vi.fn(),
  cancelBrowserFEM: vi.fn(),
  runBrowserFDTD: vi.fn(),
  cancelBrowserFDTD: vi.fn(),
}));
vi.mock("../../dsl/run-in-worker", () => ({
  runParametricScript: vi.fn(),
}));

import { EXAMPLE_SCRIPTS } from "../../data/exampleScripts";
import { runBrowserFEM } from "../../engine/wasm";
import {
  DEFAULT_FDTD_CONTROLS,
  DEFAULT_FEM_SWEEP,
  useDslStore,
} from "../dslStore";

const snyder = EXAMPLE_SCRIPTS.find((e) => e.id === "snyder_coax")!;
const patch908 = EXAMPLE_SCRIPTS.find(
  (e) => e.id === "patch_908_directional",
)!;
const airgap = EXAMPLE_SCRIPTS.find((e) => e.id === "patch_9185_airgap")!;

beforeEach(() => {
  vi.clearAllMocks();
  useDslStore.setState({
    script: patch908.source,
    femSweep: { ...DEFAULT_FEM_SWEEP },
    fdtdControls: { ...DEFAULT_FDTD_CONTROLS },
    status: "idle",
    result: null,
    runError: null,
  });
});

// Regression (2026-12-27): sweep/FDTD controls were component-local
// state in ScriptEditorPanel, which the page mounts twice (desktop
// aside + mobile sheet). Selecting the Snyder example applied its
// 1800/3000 band in one instance while the other — or a remount —
// still showed the 880/936 default with the Snyder script loaded.
// Controls now live in the store, so every instance/remount reads
// the same band; these tests pin that contract at the store level
// (the repo has no DOM component-test setup).
describe("example band in dslStore", () => {
  it("defaults to the 908 band matching the initial script", () => {
    const s = useDslStore.getState();
    expect(s.femSweep.start).toBe(880);
    expect(s.femSweep.stop).toBe(936);
  });

  it("loading Snyder applies 1800/3000 and clears port selections", () => {
    useDslStore.getState().setFemSweep({ portId: "feed" });
    useDslStore.getState().setFdtdControls({ portId: "feed" });

    useDslStore.getState().loadExample(snyder);

    // A second panel instance / remount reads exactly this state.
    const s = useDslStore.getState();
    expect(s.script).toBe(snyder.source);
    expect(s.femSweep.start).toBe(1800);
    expect(s.femSweep.stop).toBe(3000);
    expect(s.femSweep.portId).toBe("");
    expect(s.fdtdControls.portId).toBe("");
  });

  it("manual band edits persist across script edits to custom", () => {
    useDslStore.getState().loadExample(snyder);
    useDslStore.getState().setFemSweep({ start: 1900, stop: 2900 });

    useDslStore.getState().setScript(`${snyder.source}\n// tweak`);

    const s = useDslStore.getState();
    expect(s.femSweep.start).toBe(1900);
    expect(s.femSweep.stop).toBe(2900);
  });

  it("loading another example re-applies that example's band", () => {
    useDslStore.getState().loadExample(snyder);
    useDslStore.getState().setFemSweep({ start: 1900, stop: 2900 });

    useDslStore.getState().loadExample(patch908);

    const s = useDslStore.getState();
    expect(s.femSweep.start).toBe(880);
    expect(s.femSweep.stop).toBe(936);
  });

  it("loading the airgap example applies its 40 mm FEM mesh; other examples reset to the default", () => {
    // At the 15 mm default the airgap mesh (911,214 tets) is
    // preflight-rejected on desktop; its suggested 40 mm mesh is
    // admitted (475,068 graded tets). The mesh belongs to the
    // example like the band, so loading another example must not
    // inherit the coarse 40 mm.
    useDslStore.getState().loadExample(airgap);
    let s = useDslStore.getState();
    expect(s.femSweep.start).toBe(850);
    expect(s.femSweep.stop).toBe(990);
    expect(s.femSweep.mesh).toBe(0.04);
    // 250k FDTD steps: dt≈0.33ps makes 100k only a ~33ns record.
    expect(s.fdtdControls.steps).toBe(250000);

    useDslStore.getState().loadExample(patch908);
    s = useDslStore.getState();
    expect(s.femSweep.mesh).toBe(DEFAULT_FEM_SWEEP.mesh);
    expect(s.fdtdControls.steps).toBe(DEFAULT_FDTD_CONTROLS.steps);
  });

  it("manual FEM mesh edits persist across script edits to custom", () => {
    useDslStore.getState().loadExample(airgap);
    useDslStore.getState().setFemSweep({ mesh: 0.03 });
    useDslStore.getState().setScript(`${airgap.source}\n// tweak`);
    expect(useDslStore.getState().femSweep.mesh).toBe(0.03);
  });

  it("runFEM enables air grading by default and respects an explicit opt-out", async () => {
    const mockRun = vi.mocked(runBrowserFEM);
    mockRun.mockResolvedValue({ gain_data: undefined } as never);
    useDslStore.setState({
      result: { ir: { version: 1 } } as never,
      femStatus: "idle",
      femError: null,
    });
    const options = {
      start_mhz: 850,
      stop_mhz: 990,
      steps: 1,
      mesh_size_m: 0.04,
      reference_impedance_ohms: 50,
    };
    await useDslStore.getState().runFEM(options);
    expect(mockRun).toHaveBeenCalledTimes(1);
    expect(mockRun.mock.calls[0]![0].mesh_air_grading).toBe(true);
    // Elapsed-timer start is cleared once the run finishes.
    expect(useDslStore.getState().femStartedAt).toBeNull();

    await useDslStore.getState().runFEM({ ...options, mesh_air_grading: false });
    expect(mockRun.mock.calls[1]![0].mesh_air_grading).toBe(false);
  });

  it("FDTD control edits are shared store state, not per-instance", () => {
    useDslStore.getState().setFdtdControls({ steps: 50000, farField: false });

    const s = useDslStore.getState();
    expect(s.fdtdControls.steps).toBe(50000);
    expect(s.fdtdControls.farField).toBe(false);
    // Untouched knobs keep their defaults.
    expect(s.fdtdControls.points).toBe(DEFAULT_FDTD_CONTROLS.points);
    expect(s.fdtdControls.engine).toBe("auto");
  });
});
