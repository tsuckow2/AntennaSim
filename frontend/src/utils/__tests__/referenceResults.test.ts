import { describe, expect, it } from "vitest";
import type { FEMFrequencyPoint, FEMSimulationResult } from "../../engine/fem";
import { deriveMeasured, evaluateVerdict } from "../referenceResults";

function point(
  frequency_mhz: number,
  s11_db: number | null,
  impedance_real_ohms: number | null = null,
): FEMFrequencyPoint {
  return {
    frequency_mhz,
    point_status: "ok",
    impedance_real_ohms,
    impedance_imag_ohms: null,
    s11_real: null,
    s11_imag: null,
    s11_db,
    swr: null,
  };
}

function resultWith(points: FEMFrequencyPoint[]): FEMSimulationResult {
  return { frequency_data: points } as unknown as FEMSimulationResult;
}

describe("deriveMeasured", () => {
  it("finds the dip, Rin at the dip, and interpolated -10 dB bandwidth", () => {
    const measured = deriveMeasured(
      resultWith([
        point(2300, -5, 60),
        point(2325, -12, 45),
        point(2350, -20, 40),
        point(2375, -12, 45),
        point(2400, -5, 60),
      ]),
    );
    expect(measured.f0Mhz).toBe(2350);
    expect(measured.s11DbMin).toBe(-20);
    expect(measured.rinOhms).toBe(40);
    // Left crossing 2300 + 25 * (5/7), right crossing 2375 + 25 * (2/7).
    expect(measured.bandwidthMhz).toBeCloseTo(2375 + 25 * (2 / 7) - (2300 + 25 * (5 / 7)), 6);
  });

  it("returns null bandwidth when the dip never reaches -10 dB", () => {
    const measured = deriveMeasured(
      resultWith([point(2300, -5), point(2350, -8), point(2400, -5)]),
    );
    expect(measured.f0Mhz).toBe(2350);
    expect(measured.bandwidthMhz).toBeNull();
  });

  it("returns null bandwidth when the below-10 dB region hits a sweep edge", () => {
    const measured = deriveMeasured(
      resultWith([point(2300, -15), point(2350, -20), point(2400, -15)]),
    );
    expect(measured.bandwidthMhz).toBeNull();
  });

  it("returns all nulls when no point solved", () => {
    const measured = deriveMeasured(resultWith([]));
    expect(measured).toMatchObject({
      f0Mhz: null,
      s11DbMin: null,
      rinOhms: null,
      bandwidthMhz: null,
      dipPoint: null,
    });
  });

  it("ignores non-ok points", () => {
    const failed: FEMFrequencyPoint = {
      ...point(2350, -30),
      point_status: "solver_error",
    };
    const measured = deriveMeasured(resultWith([failed, point(2400, -12, 35)]));
    expect(measured.f0Mhz).toBe(2400);
  });
});

describe("evaluateVerdict", () => {
  const bars = {
    f0TolerancePct: 0.03,
    rinRangeOhms: [30, 50] as const,
    s11MaxDb: -10,
    bandwidthRangeMhz: [70, 95] as const,
  };
  const expected = { f0Mhz: 2437, s11Db: -16, bandwidthMhz: 80, rinOhms: 40 };

  it("passes when every barred quantity passes", () => {
    const { verdict, rows } = evaluateVerdict(
      expected,
      { f0Mhz: 2400, s11DbMin: -14, rinOhms: 38, bandwidthMhz: 82, dipPoint: null },
      bars,
    );
    expect(verdict).toBe("pass");
    expect(rows.map((row) => row.outcome)).toEqual(["pass", "pass", "pass", "pass"]);
  });

  it("reports partial for a mix of passes and failures", () => {
    const { verdict } = evaluateVerdict(
      expected,
      { f0Mhz: 2365, s11DbMin: -14.8, rinOhms: 34.7, bandwidthMhz: 50, dipPoint: null },
      bars,
    );
    // f0 -2.95% passes, S11 passes, Rin passes, bandwidth fails.
    expect(verdict).toBe("partial");
  });

  it("fails when every barred quantity fails", () => {
    const { verdict } = evaluateVerdict(
      expected,
      { f0Mhz: 2200, s11DbMin: -6, rinOhms: 100, bandwidthMhz: 20, dipPoint: null },
      bars,
    );
    expect(verdict).toBe("fail");
  });

  it("checks a bar even when no literature expected value exists (Snyder S11)", () => {
    const { verdict, rows } = evaluateVerdict(
      { f0Mhz: 2437 },
      { f0Mhz: 2365, s11DbMin: -14.8, rinOhms: 34.7, bandwidthMhz: 50, dipPoint: null },
      { f0TolerancePct: 0.03, s11MaxDb: -12 },
    );
    const s11Row = rows.find((row) => row.key === "s11");
    expect(s11Row).toMatchObject({ expected: "—", outcome: "pass" });
    expect(verdict).toBe("pass");
  });

  it("returns null verdict with rows still present when nothing is barred", () => {
    const { verdict, rows } = evaluateVerdict(
      expected,
      { f0Mhz: 2365, s11DbMin: -14.8, rinOhms: 34.7, bandwidthMhz: 50, dipPoint: null },
      {},
    );
    expect(verdict).toBeNull();
    expect(rows).toHaveLength(4);
    expect(rows.every((row) => row.outcome === "na")).toBe(true);
  });
});
