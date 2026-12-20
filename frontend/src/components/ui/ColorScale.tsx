/**
 * Color scale legend bar for the radiation pattern.
 *
 * Labels the fixed 40 dB window below peak (see patternScale) in
 * absolute dBi: floor (peak − 40 dB) at the cold end, peak gain at
 * the hot end, gradient from the same colormap stops as the mesh.
 */

import type { PatternData } from "../../api/nec";
import { useUIStore } from "../../stores/uiStore";
import {
  PATTERN_COLORMAP_DARK,
  PATTERN_COLORMAP_LIGHT,
  PATTERN_WINDOW_DB,
  patternPeakGainDbi,
} from "../three/patternScale";

export function PatternColorScale({ pattern }: { pattern: PatternData }) {
  const theme = useUIStore((s) => s.theme);
  const stops = theme === "dark" ? PATTERN_COLORMAP_DARK : PATTERN_COLORMAP_LIGHT;
  const peak = patternPeakGainDbi(pattern);
  if (peak === null) return null;

  const gradient = `linear-gradient(to right, ${stops
    .map((s) => `${s.hex} ${s.t * 100}%`)
    .join(", ")})`;

  return (
    <div
      className="flex items-center gap-1.5 text-[9px] font-mono text-text-secondary"
      title={`Gain, fixed ${PATTERN_WINDOW_DB} dB window below peak`}
    >
      <span>{(peak - PATTERN_WINDOW_DB).toFixed(1)}</span>
      <div className="h-2 w-24 rounded-sm" style={{ background: gradient }} />
      <span>{peak.toFixed(1)} dBi</span>
    </div>
  );
}
