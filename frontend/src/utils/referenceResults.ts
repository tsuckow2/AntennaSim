/**
 * Reference-antenna result math — pure functions shared by the
 * ReferenceAntennas page and its tests.
 *
 * deriveMeasured() reduces a FEM sweep to the quantities the reference
 * report states (dip frequency, S11 depth, Rin at the dip, -10 dB
 * bandwidth). evaluateVerdict() compares those against a catalog entry's
 * bars. Neither function knows anything about React or the page layout.
 */

import type { FEMFrequencyPoint, FEMSimulationResult } from "../engine/fem";

/** Measured quantities derived from one FEM sweep. Null = not measurable. */
export interface MeasuredValues {
  /** Frequency of the deepest S11 point, MHz. */
  f0Mhz: number | null;
  /** Deepest S11 value, dB. */
  s11DbMin: number | null;
  /** Input resistance at the dip, ohms. */
  rinOhms: number | null;
  /**
   * -10 dB bandwidth around the dip, MHz. Null when the dip itself is
   * above -10 dB, or when the below-10 dB region runs into a sweep edge
   * (the sweep cannot bound it, so reporting a number would be a lie).
   */
  bandwidthMhz: number | null;
  /** The sweep point at the dip, for Rin/SWR readouts. */
  dipPoint: FEMFrequencyPoint | null;
}

const EMPTY_MEASURED: MeasuredValues = {
  f0Mhz: null,
  s11DbMin: null,
  rinOhms: null,
  bandwidthMhz: null,
  dipPoint: null,
};

/**
 * Interpolate the frequency where S11 crosses `levelDb` between two
 * adjacent sweep points (linear in dB, which is what the sweep samples).
 * Returns null when the segment does not straddle the level.
 */
function crossingFrequency(
  lower: FEMFrequencyPoint,
  upper: FEMFrequencyPoint,
  levelDb: number,
): number | null {
  if (lower.s11_db == null || upper.s11_db == null) return null;
  const span = upper.s11_db - lower.s11_db;
  if (span === 0) return null;
  const fraction = (levelDb - lower.s11_db) / span;
  if (fraction < 0 || fraction > 1) return null;
  return lower.frequency_mhz + fraction * (upper.frequency_mhz - lower.frequency_mhz);
}

export function deriveMeasured(result: FEMSimulationResult): MeasuredValues {
  const points = result.frequency_data.filter(
    (point) => point.point_status === "ok" && point.s11_db != null,
  );
  if (points.length === 0) return { ...EMPTY_MEASURED };

  let dipIndex = 0;
  for (let i = 1; i < points.length; i += 1) {
    if (points[i]!.s11_db! < points[dipIndex]!.s11_db!) dipIndex = i;
  }
  const dip = points[dipIndex]!;
  const measured: MeasuredValues = {
    ...EMPTY_MEASURED,
    f0Mhz: dip.frequency_mhz,
    s11DbMin: dip.s11_db,
    rinOhms: dip.impedance_real_ohms,
    dipPoint: dip,
  };

  // -10 dB bandwidth: contiguous below-10 dB region around the dip, with
  // linearly interpolated crossings. Censored (null) at a sweep edge.
  if (dip.s11_db != null && dip.s11_db <= -10) {
    let leftCrossing: number | null = null;
    for (let i = dipIndex; i > 0; i -= 1) {
      const crossed = crossingFrequency(points[i - 1]!, points[i]!, -10);
      if (crossed != null) {
        leftCrossing = crossed;
        break;
      }
    }
    let rightCrossing: number | null = null;
    for (let i = dipIndex; i < points.length - 1; i += 1) {
      const crossed = crossingFrequency(points[i]!, points[i + 1]!, -10);
      if (crossed != null) {
        rightCrossing = crossed;
        break;
      }
    }
    if (leftCrossing != null && rightCrossing != null) {
      measured.bandwidthMhz = rightCrossing - leftCrossing;
    }
  }
  return measured;
}

/** Pass bars for one reference antenna. Every field is optional: a bar only
 * exists where the report actually states one. */
export interface ReferenceBars {
  /** Allowed |measured - expected| / expected, e.g. 0.03 for ±3%. */
  f0TolerancePct?: number;
  /** Inclusive acceptable Rin range, ohms. */
  rinRangeOhms?: readonly [number, number];
  /** S11 must be at or below this, dB (more negative is better). */
  s11MaxDb?: number;
  /** Inclusive acceptable -10 dB bandwidth range, MHz. */
  bandwidthRangeMhz?: readonly [number, number];
}

/** Expected values as stated in the reference report. Gain and directivity
 * are display-only: quick runs disable far-field, so they never get a
 * measured counterpart or a verdict row. */
export interface ReferenceExpected {
  f0Mhz?: number;
  s11Db?: number;
  bandwidthMhz?: number;
  rinOhms?: number;
  gainDbi?: number;
  directivityDbi?: number;
}

export type RowOutcome = "pass" | "fail" | "na";

export interface VerdictRow {
  key: "f0" | "s11" | "bandwidth" | "rin";
  label: string;
  expected: string;
  measured: string;
  delta: string;
  outcome: RowOutcome;
}

export type OverallVerdict = "pass" | "partial" | "fail";

function pctDelta(measured: number, expected: number): number {
  return ((measured - expected) / expected) * 100;
}

function fmt(value: number | null, unit: string): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return `${value.toFixed(value >= 100 ? 0 : 1)} ${unit}`;
}

/**
 * Compare measured values against expected values under the given bars.
 * A row is shown whenever the report states an expected value for that
 * quantity OR a bar exists for it and a measurement is present — a bar
 * without a literature expected value (e.g. Snyder's S11 bar, where no
 * S11 depth is published) still gets its pass/fail check. Deltas need an
 * expected value and show "—" without one. The overall verdict covers
 * the barred quantities that have data: pass when every one passes, fail
 * when every one fails, partial for a mix. Null when no barred quantity
 * has data — the caller must then show no chip at all, not a default
 * verdict.
 */
export function evaluateVerdict(
  expected: ReferenceExpected,
  measured: MeasuredValues,
  bars: ReferenceBars,
): { rows: VerdictRow[]; verdict: OverallVerdict | null } {
  const rows: VerdictRow[] = [];
  const outcomes: RowOutcome[] = [];

  const pushRow = (
    key: VerdictRow["key"],
    label: string,
    expectedText: string,
    measuredText: string,
    deltaText: string,
    outcome: RowOutcome,
  ) => {
    rows.push({ key, label, expected: expectedText, measured: measuredText, delta: deltaText, outcome });
    if (outcome !== "na") outcomes.push(outcome);
  };

  if (expected.f0Mhz != null || (bars.f0TolerancePct != null && measured.f0Mhz != null)) {
    const outcome =
      bars.f0TolerancePct != null && expected.f0Mhz != null && measured.f0Mhz != null
        ? Math.abs(pctDelta(measured.f0Mhz, expected.f0Mhz)) / 100 <= bars.f0TolerancePct
          ? "pass"
          : "fail"
        : "na";
    pushRow(
      "f0",
      "Resonant frequency",
      fmt(expected.f0Mhz ?? null, "MHz"),
      fmt(measured.f0Mhz, "MHz"),
      expected.f0Mhz != null && measured.f0Mhz != null
        ? `${pctDelta(measured.f0Mhz, expected.f0Mhz).toFixed(2)}%`
        : "—",
      outcome,
    );
  }
  if (expected.s11Db != null || (bars.s11MaxDb != null && measured.s11DbMin != null)) {
    const outcome =
      bars.s11MaxDb != null && measured.s11DbMin != null
        ? measured.s11DbMin <= bars.s11MaxDb
          ? "pass"
          : "fail"
        : "na";
    pushRow(
      "s11",
      "S11 at resonance",
      fmt(expected.s11Db ?? null, "dB"),
      fmt(measured.s11DbMin, "dB"),
      expected.s11Db != null && measured.s11DbMin != null
        ? `${(measured.s11DbMin - expected.s11Db).toFixed(1)} dB`
        : "—",
      outcome,
    );
  }
  if (
    expected.bandwidthMhz != null ||
    (bars.bandwidthRangeMhz != null && measured.bandwidthMhz != null)
  ) {
    const outcome =
      bars.bandwidthRangeMhz != null && measured.bandwidthMhz != null
        ? measured.bandwidthMhz >= bars.bandwidthRangeMhz[0] &&
          measured.bandwidthMhz <= bars.bandwidthRangeMhz[1]
          ? "pass"
          : "fail"
        : "na";
    pushRow(
      "bandwidth",
      "-10 dB bandwidth",
      fmt(expected.bandwidthMhz ?? null, "MHz"),
      fmt(measured.bandwidthMhz, "MHz"),
      expected.bandwidthMhz != null && measured.bandwidthMhz != null
        ? `${(measured.bandwidthMhz - expected.bandwidthMhz).toFixed(1)} MHz`
        : "—",
      outcome,
    );
  }
  if (expected.rinOhms != null || (bars.rinRangeOhms != null && measured.rinOhms != null)) {
    const outcome =
      bars.rinRangeOhms != null && measured.rinOhms != null
        ? measured.rinOhms >= bars.rinRangeOhms[0] && measured.rinOhms <= bars.rinRangeOhms[1]
          ? "pass"
          : "fail"
        : "na";
    pushRow(
      "rin",
      "Rin at resonance",
      fmt(expected.rinOhms ?? null, "Ω"),
      fmt(measured.rinOhms, "Ω"),
      expected.rinOhms != null && measured.rinOhms != null
        ? `${(measured.rinOhms - expected.rinOhms).toFixed(1)} Ω`
        : "—",
      outcome,
    );
  }

  if (outcomes.length === 0) return { rows, verdict: null };
  if (outcomes.every((outcome) => outcome === "pass")) return { rows, verdict: "pass" };
  if (outcomes.every((outcome) => outcome === "fail")) return { rows, verdict: "fail" };
  return { rows, verdict: "partial" };
}
