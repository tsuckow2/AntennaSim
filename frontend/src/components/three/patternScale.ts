/**
 * Shared gain scale for the 3D radiation-pattern views.
 *
 * Convention (datasheets and simulator far-field plots): the pattern is
 * drawn on a fixed dB window below the peak — full radius / hottest
 * color at peak gain, floor 40 dB below peak — so shapes are comparable
 * across runs and antennas. Color is labeled in absolute dBi by
 * PatternColorScale. Gains at or below the floor (including the -999
 * no-data sentinel) collapse to fraction 0.
 */

import type { PatternData } from "../../api/nec";

/** Fixed pattern window: peak gain down to peak − 40 dB. */
export const PATTERN_WINDOW_DB = 40;

/** Peak gain (dBi) over the pattern grid, ignoring no-data sentinels. */
export function patternPeakGainDbi(pattern: PatternData): number | null {
  let peak = -Infinity;
  for (const row of pattern.gain_dbi) {
    for (const g of row ?? []) {
      if (g > -999 && g > peak) peak = g;
    }
  }
  return peak === -Infinity ? null : peak;
}

/**
 * Map a gain (dBi) to a 0–1 fraction of the fixed window below peak:
 * 1 at peak, 0 at peak − PATTERN_WINDOW_DB or below.
 */
export function gainToPatternFraction(gainDbi: number, peakDbi: number): number {
  if (!(gainDbi > -999)) return 0;
  const fraction = (gainDbi - (peakDbi - PATTERN_WINDOW_DB)) / PATTERN_WINDOW_DB;
  return Math.max(0, Math.min(1, fraction));
}

/** Perceptual colormap stops (fraction → hex), shared by mesh and legend. */
export const PATTERN_COLORMAP_DARK: ReadonlyArray<{ t: number; hex: string }> = [
  { t: 0.0, hex: "#1E3A5F" },
  { t: 0.25, hex: "#2563EB" },
  { t: 0.5, hex: "#10B981" },
  { t: 0.75, hex: "#F59E0B" },
  { t: 1.0, hex: "#EF4444" },
];

export const PATTERN_COLORMAP_LIGHT: ReadonlyArray<{ t: number; hex: string }> = [
  { t: 0.0, hex: "#3B82F6" },
  { t: 0.25, hex: "#6366F1" },
  { t: 0.5, hex: "#10B981" },
  { t: 0.75, hex: "#F59E0B" },
  { t: 1.0, hex: "#EF4444" },
];
