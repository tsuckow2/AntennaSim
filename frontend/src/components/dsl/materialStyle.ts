import type { Material } from "../../dsl/model-ir";

// Material colours for the 3D preview. Named materials get their real-world
// colour; FR-4 is solder-mask green. Green is deliberately absent from the
// fallback dielectric palette so it unambiguously means FR-4.

const COPPER_COLOR = "#B87333";
const CONDUCTOR_COLORS: Record<string, string> = {
  copper: COPPER_COLOR,
  gold: "#FFD700",
  silver: "#C0C0C0",
  aluminum: "#A8A9AD",
};
const DIELECTRIC_COLORS: Record<string, string> = {
  fr4: "#1E7A46",
  "fr-4": "#1E7A46",
};
const DIELECTRIC_PALETTE = ["#4A90D9", "#E8A838", "#C46EB0", "#46C6C6", "#8A7BD8"];

export function getMaterialStyle(mat: Material): { color: string; opacity: number; wireframe: boolean } {
  const lower = mat.name.toLowerCase();

  // Conductors (very high conductivity)
  if (mat.conductivity_s_m !== undefined && mat.conductivity_s_m > 1e4) {
    for (const [k, c] of Object.entries(CONDUCTOR_COLORS)) {
      if (lower.includes(k)) return { color: c, opacity: 0.92, wireframe: false };
    }
    return { color: COPPER_COLOR, opacity: 0.92, wireframe: false };
  }

  // Near-vacuum / air
  if (mat.epsilon_r < 1.05 && !mat.conductivity_s_m) {
    return { color: "#8888AA", opacity: 0.06, wireframe: false };
  }

  // Named dielectrics (FR-4 solder-mask green)
  for (const [k, c] of Object.entries(DIELECTRIC_COLORS)) {
    if (lower.includes(k)) return { color: c, opacity: 0.55, wireframe: false };
  }

  // Other dielectrics — cycle palette by name hash
  let hash = 0;
  for (const c of mat.name) hash = (hash * 31 + c.charCodeAt(0)) & 0xffffff;
  const color = DIELECTRIC_PALETTE[hash % DIELECTRIC_PALETTE.length]!;
  return { color, opacity: 0.45, wireframe: false };
}
