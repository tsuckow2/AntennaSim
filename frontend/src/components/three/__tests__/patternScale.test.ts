import type { PatternData } from "../../../api/nec";
import {
  PATTERN_WINDOW_DB,
  gainToPatternFraction,
  patternPeakGainDbi,
} from "../patternScale";

function pattern(gain_dbi: number[][]): PatternData {
  return {
    theta_start: 0,
    theta_step: 5,
    theta_count: gain_dbi.length,
    phi_start: 0,
    phi_step: 5,
    phi_count: gain_dbi[0]?.length ?? 0,
    gain_dbi,
  };
}

describe("pattern scale (fixed 40 dB window below peak)", () => {
  it("finds the peak, ignoring no-data sentinels", () => {
    expect(patternPeakGainDbi(pattern([[-999, 2.15], [-10, 0]]))).toBe(2.15);
    expect(patternPeakGainDbi(pattern([[-999, -999]]))).toBeNull();
  });

  it("maps peak to 1 and peak − 40 dB to 0, linearly in dB", () => {
    const peak = 7.5;
    expect(PATTERN_WINDOW_DB).toBe(40);
    expect(gainToPatternFraction(peak, peak)).toBe(1);
    expect(gainToPatternFraction(peak - 10, peak)).toBeCloseTo(0.75);
    expect(gainToPatternFraction(peak - 20, peak)).toBeCloseTo(0.5);
    expect(gainToPatternFraction(peak - 40, peak)).toBe(0);
  });

  it("clamps below the floor and for no-data, independent of pattern minimum", () => {
    // A deep null must not stretch the window: −30 dBi against a
    // 7.5 dBi peak is below the −32.5 dBi floor only past −40 dB rel.
    expect(gainToPatternFraction(-30, 7.5)).toBeCloseTo(0.0625);
    expect(gainToPatternFraction(-40, 7.5)).toBe(0);
    expect(gainToPatternFraction(-999, 7.5)).toBe(0);
    expect(gainToPatternFraction(Number.NaN, 7.5)).toBe(0);
  });
});
