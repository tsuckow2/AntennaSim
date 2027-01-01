import { describe, expect, it } from "vitest";
import { getMaterialStyle } from "../materialStyle";

describe("getMaterialStyle", () => {
  it("renders FR-4 solder-mask green", () => {
    expect(getMaterialStyle({ name: "fr4", epsilon_r: 4.4, mu_r: 1 }).color).toBe("#1E7A46");
    expect(getMaterialStyle({ name: "FR-4 substrate", epsilon_r: 4.4, mu_r: 1 }).color).toBe("#1E7A46");
  });

  it("keeps copper and other dielectrics distinct from FR-4 green", () => {
    expect(
      getMaterialStyle({ name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 }).color,
    ).not.toBe("#1E7A46");
    expect(getMaterialStyle({ name: "ptfe", epsilon_r: 2.1, mu_r: 1 }).color).not.toBe("#1E7A46");
    expect(getMaterialStyle({ name: "nylon", epsilon_r: 3.5, mu_r: 1 }).color).not.toBe("#1E7A46");
  });
});
