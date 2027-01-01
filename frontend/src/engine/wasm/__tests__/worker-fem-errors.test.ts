import { describe, expect, it } from "vitest";
import {
  browserTetBudget,
  describeSolverTrap,
  FEMWorkerFailure,
  preflightTetCount,
} from "../worker-fem";

// Error surfacing (2026-12-17): an over-large FEM mesh used to trap the
// solver mid-solve with a bare `unreachable`, mislabelled as the meshing
// stage. Preflight must reject it up front with the tet count, and a trap
// that still happens must map to a human out-of-memory message.
const MOBILE = { hardwareConcurrency: 8, mobile: true };
const DESKTOP = { hardwareConcurrency: 16, deviceMemoryGiB: 8, mobile: false };
describe("FEM browser tet budget preflight", () => {
  it("budgets the threaded build below the classic build (mobile caps)", () => {
    expect(browserTetBudget(8, MOBILE)).toBe(250_000);
    expect(browserTetBudget(1, MOBILE)).toBe(500_000);
  });
  it("raises caps on desktop", () => {
    expect(browserTetBudget(16, DESKTOP)).toBe(600_000);
    expect(browserTetBudget(1, DESKTOP)).toBe(700_000);
    expect(preflightTetCount(351_726, 16, DESKTOP)).toBeNull();
  });

  it("accepts browser-sized Quick meshes", () => {
    // Snyder Quick after grading: 194,580 tets.
    expect(preflightTetCount(194_580, 8, MOBILE)).toBeNull();
    expect(preflightTetCount(250_000, 8, MOBILE)).toBeNull();
  });

  it("rejects the old Snyder Quick mesh with count, budget, and remedy", () => {
    const message = preflightTetCount(1_123_584, 8, MOBILE);
    expect(message).toContain("1,123,584");
    expect(message).toContain("250,000");
    expect(message).toContain("coarser mesh");
  });

  it("rejects Fine presets on the threaded build", () => {
    expect(preflightTetCount(6_491_856, 8, MOBILE)).not.toBeNull();
    expect(preflightTetCount(351_726, 8, MOBILE)).not.toBeNull();
    // The classic build's larger budget admits the dipole Fine mesh.
    expect(preflightTetCount(351_726, 1, MOBILE)).toBeNull();
  });
});

describe("FEM solver trap mapping", () => {
  const context = { tetCount: 1_123_584, frequencyMhz: 2250 };

  it("maps a bare unreachable trap to an out-of-memory message", () => {
    const message = describeSolverTrap(new WebAssembly.RuntimeError("unreachable"), context);
    expect(message).toContain("ran out of memory");
    expect(message).toContain("2250 MHz");
    expect(message).toContain("1,123,584");
    expect(message).not.toBe("unreachable");
  });

  it("includes the solver error-buffer detail when present", () => {
    const message = describeSolverTrap(new Error("unreachable"), {
      ...context,
      lastError: "allocation failed in assembly",
    });
    expect(message).toContain("allocation failed in assembly");
  });

  it("leaves non-trap errors unmapped", () => {
    expect(describeSolverTrap(new Error("port facet set is empty"), context)).toBeNull();
  });
});

describe("FEMWorkerFailure", () => {
  it("carries stage and code with the message", () => {
    const failure = new FEMWorkerFailure("too large", "validating", "mesh_too_large");
    expect(failure.message).toBe("too large");
    expect(failure.stage).toBe("validating");
    expect(failure.code).toBe("mesh_too_large");
  });
});
