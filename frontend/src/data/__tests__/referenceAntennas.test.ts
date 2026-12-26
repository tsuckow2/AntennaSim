import { describe, expect, it } from "vitest";
import { executeParametricScript } from "../../dsl/executor";
import { selectFEMPort, validateFEMSweep } from "../../engine/fem";
import { estimateFEMTetCount } from "../../engine/mesh";
import { REFERENCE_ANTENNAS } from "../referenceAntennas";

function hasErrorDiagnostic(diagnostics: { severity?: string }[]): boolean {
  return diagnostics.some((d) => d.severity === "error");
}

describe("reference antennas catalog", () => {
  it("has 14 numbered report antennas plus 4 explicitly additional cards", () => {
    expect(REFERENCE_ANTENNAS.filter((a) => a.kind === "numbered")).toHaveLength(14);
    expect(REFERENCE_ANTENNAS.filter((a) => a.kind === "additional")).toHaveLength(4);
    expect(REFERENCE_ANTENNAS).toHaveLength(18);
  });

  it("has unique ids and non-empty titles and sources", () => {
    const ids = REFERENCE_ANTENNAS.map((a) => a.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const entry of REFERENCE_ANTENNAS) {
      expect(entry.title.trim().length).toBeGreaterThan(0);
      expect(entry.source.trim().length).toBeGreaterThan(0);
      expect(Array.isArray(entry.assumptions)).toBe(true);
      expect(Array.isArray(entry.notes)).toBe(true);
    }
  });

  it("keeps expected values and bars well-formed", () => {
    for (const entry of REFERENCE_ANTENNAS) {
      for (const value of Object.values(entry.expected)) {
        if (value != null) expect(Number.isFinite(value)).toBe(true);
      }
      const bars = entry.bars;
      if (bars.f0TolerancePct != null) {
        expect(bars.f0TolerancePct).toBeGreaterThan(0);
        expect(bars.f0TolerancePct).toBeLessThan(1);
      }
      if (bars.rinRangeOhms != null) {
        expect(bars.rinRangeOhms[0]).toBeLessThan(bars.rinRangeOhms[1]);
      }
      if (bars.s11MaxDb != null) expect(bars.s11MaxDb).toBeLessThan(0);
      if (bars.bandwidthRangeMhz != null) {
        expect(bars.bandwidthRangeMhz[0]).toBeLessThan(bars.bandwidthRangeMhz[1]);
      }
    }
  });

  it("gives gap/pending entries no model and a non-empty missing list", () => {
    for (const entry of REFERENCE_ANTENNAS) {
      if (entry.status === "modeled") {
        expect(entry.dslSource).toBeDefined();
      } else {
        expect(entry.dslSource).toBeUndefined();
        expect(entry.gap?.missing.length).toBeGreaterThan(0);
      }
    }
  });

  it("gives modeled entries valid sweep bands containing their expected f0", () => {
    for (const entry of REFERENCE_ANTENNAS.filter((a) => a.status === "modeled")) {
      expect(entry.sweepBand).toBeDefined();
      expect(entry.meshOptions?.length).toBeGreaterThan(0);
      for (const option of entry.meshOptions!) {
        expect(option.meshSizeM).toBeGreaterThan(0);
        validateFEMSweep(entry.sweepBand!.startMhz, entry.sweepBand!.stopMhz, option.steps);
      }
      if (entry.expected.f0Mhz != null) {
        expect(entry.expected.f0Mhz).toBeGreaterThanOrEqual(entry.sweepBand!.startMhz);
        expect(entry.expected.f0Mhz).toBeLessThanOrEqual(entry.sweepBand!.stopMhz);
      }
    }
  });

  it("builds ModelIR without error for every modeled DSL, including param options", async () => {
    for (const entry of REFERENCE_ANTENNAS.filter((a) => a.status === "modeled")) {
      const base = await executeParametricScript(entry.dslSource!, entry.dslParams);
      expect(base.ir).toBeDefined();
      expect(hasErrorDiagnostic(base.diagnostics as { severity?: string }[])).toBe(false);
      if (entry.paramSelect) {
        for (const option of entry.paramSelect.options) {
          const variant = await executeParametricScript(entry.dslSource!, {
            [entry.paramSelect.key]: option.value,
          });
          expect(variant.ir).toBeDefined();
          expect(hasErrorDiagnostic(variant.diagnostics as { severity?: string }[])).toBe(false);
        }
      }
    }
  });

  it("models the frozen 5.8 GHz DGS baseline with its stated depth assumption", () => {
    const dgs = REFERENCE_ANTENNAS.find((a) => a.id === "dgs-58");
    expect(dgs?.status).toBe("modeled");
    expect(dgs?.dslSource).toBeDefined();
    expect(dgs?.expected.f0Mhz).toBe(5950);
    expect(dgs?.gap).toBeUndefined();
    // The depth is an openly stated assumption now, not a gap: the entry
    // must say 2.5 mm somewhere in its assumptions, and the standing
    // result must carry the pinned ~5151 MHz crossing.
    expect(dgs?.assumptions.join(" ")).toMatch(/2\.5 mm/);
    expect(dgs?.standingResult).toMatch(/5151/);
  });

  it("keeps every modeled Quick preset browser-sized (≤200k tets)", async () => {
    // 2026-12-17: uniform-air Quick meshed Snyder to 1,123,584 tets and
    // trapped the browser solver on allocation failure. Quick presets
    // must stay within the browser budget; Fine presets are exempt
    // (native/desktop) and are rejected by worker preflight instead.
    for (const entry of REFERENCE_ANTENNAS.filter((a) => a.status === "modeled")) {
      const quick = entry.meshOptions![0]!;
      expect(quick.id).toBe("quick");
      const { ir } = await executeParametricScript(entry.dslSource!, {
        ...entry.dslParams,
        ...quick.dslParams,
      });
      expect(ir).toBeDefined();
      const port = selectFEMPort({
        model_ir: ir!,
        start_mhz: entry.sweepBand!.startMhz,
        stop_mhz: entry.sweepBand!.stopMhz,
        steps: quick.steps,
        mesh_size_m: quick.meshSizeM,
        reference_impedance_ohms: 50,
      });
      const tets = estimateFEMTetCount(
        ir!,
        quick.meshSizeM,
        port,
        quick.airGrading ? { airGrading: {} } : undefined,
      );
      expect(tets, `${entry.id} Quick tet count`).toBeLessThanOrEqual(200_000);
      // Pinned 2026-12-17 counts (graded air + board margins): a change
      // here means the Quick mesh changed and its re-grade is stale.
      const pinned: Record<string, number> = {
        snyder: 192_372,
        ansof: 197_064,
        dipole: 57_222,
        "dgs-58": 191_520,
        "patch-908": 85_680,
      };
      expect(tets, `${entry.id} Quick tet count (pinned)`).toBe(pinned[entry.id]);
    }
  });

  it("gives every modeled card a phone-fast preset (≤100k tets, ≤5 points)", async () => {
    // 2026-12-26: Quick (192k tets × 13 points) on a phone never
    // finished before the screen went off and the browser closed.
    // Phone presets are deliberately coarse + few points, labelled
    // rough, and auto-selected on phones; Quick stays desktop default.
    // Measured 2026-12-26: Snyder at ≤50k tets (substrate xy ≥3.5 mm
    // or air mesh ≥20 mm) collapses Zin to single digits with no dip
    // in band; 10 mm air / 2.5 mm substrate xy (92,400 tets) is the
    // coarsest mesh with a recognizable dip, so the bound is 100k.
    for (const entry of REFERENCE_ANTENNAS.filter((a) => a.status === "modeled")) {
      const phone = entry.meshOptions!.find((o) => o.id === "phone");
      expect(phone, `${entry.id} phone preset`).toBeDefined();
      expect(phone!.rough).toBe(true);
      expect(phone!.label).toMatch(/Phone \(fast, rough/);
      expect(phone!.steps).toBeLessThanOrEqual(5);
      const { ir } = await executeParametricScript(entry.dslSource!, {
        ...entry.dslParams,
        ...phone!.dslParams,
      });
      expect(ir).toBeDefined();
      const port = selectFEMPort({
        model_ir: ir!,
        start_mhz: entry.sweepBand!.startMhz,
        stop_mhz: entry.sweepBand!.stopMhz,
        steps: phone!.steps,
        mesh_size_m: phone!.meshSizeM,
        reference_impedance_ohms: 50,
      });
      const tets = estimateFEMTetCount(
        ir!,
        phone!.meshSizeM,
        port,
        phone!.airGrading ? { airGrading: {} } : undefined,
      );
      expect(tets, `${entry.id} Phone tet count`).toBeLessThanOrEqual(100_000);
      const pinned: Record<string, number> = {
        snyder: 92_400,
        ansof: 95_040,
        dipole: 3_888,
        "dgs-58": 74_880,
        "patch-908": 23_184,
      };
      expect(tets, `${entry.id} Phone tet count (pinned)`).toBe(pinned[entry.id]);
    }
  });

  it("flags AN-SOF with its standing triple-miss note instead of a chip input", () => {
    const ansof = REFERENCE_ANTENNAS.find((a) => a.id === "ansof");
    expect(ansof?.uncertaintyNote).toMatch(/triple miss/);
    expect(ansof?.standingResult).toMatch(/2227\.1/);
  });
});
