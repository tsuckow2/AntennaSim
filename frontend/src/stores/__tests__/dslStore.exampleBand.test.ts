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
import {
  DEFAULT_FDTD_CONTROLS,
  DEFAULT_FEM_SWEEP,
  useDslStore,
} from "../dslStore";

const snyder = EXAMPLE_SCRIPTS.find((e) => e.id === "snyder_coax")!;
const patch908 = EXAMPLE_SCRIPTS.find(
  (e) => e.id === "patch_908_directional",
)!;

beforeEach(() => {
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
