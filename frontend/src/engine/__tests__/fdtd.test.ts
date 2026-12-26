import { describe, expect, it } from "vitest";

import {
  SNYDER_FDTD_PATCH,
  SNYDER_FDTD_PRESET,
  fdtdFarFieldToNecPattern,
  fdtdResultToFrequencyResults,
  validateFDTDRequest,
  type FDTDFarField,
  type FDTDSimulationRequest,
  type FDTDSimulationResult,
} from "../fdtd";
import type { ModelIR } from "../../dsl/model-ir";

const modelIR: ModelIR = {
  version: 1,
  paramSchemaVersion: 1,
  materials: [{ name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 58000000 }],
  entities: [
    {
      id: "patch",
      kind: "sheetRect",
      center: [0, 0, 0],
      size: [0.04, 0.02],
      normal: [0, 0, 1],
      material: "copper",
    },
  ],
  ports: [
    {
      id: "feed",
      kind: "lumpedPort",
      positive: [0, 0, 0.001],
      negative: [0, 0, -0.001],
      impedance_ohms: 50,
    },
  ],
  boundaries: [{ kind: "radiation", padding_m: 0.1 }],
  meshHints: [],
};

const sweep = { f_start_mhz: 880, f_stop_mhz: 936, n_freq: 61, steps: 30000 };

describe("validateFDTDRequest model_ir contract", () => {
  it("accepts the Snyder preset unchanged", () => {
    expect(() => validateFDTDRequest(SNYDER_FDTD_PRESET)).not.toThrow();
  });

  it("accepts patch-only and model_ir-only requests", () => {
    expect(() =>
      validateFDTDRequest({ ...sweep, patch: SNYDER_FDTD_PATCH }),
    ).not.toThrow();
    expect(() =>
      validateFDTDRequest({ ...sweep, model_ir: modelIR }),
    ).not.toThrow();
    expect(() =>
      validateFDTDRequest({
        ...sweep,
        model_ir: modelIR,
        port_id: "feed",
        cell_size_m: 0.001,
        engine: "webgpu",
      }),
    ).not.toThrow();
  });

  it("rejects a request with no geometry source", () => {
    expect(() => validateFDTDRequest({ ...sweep })).toThrow(
      /exactly one of preset, patch or model_ir/,
    );
  });

  it("rejects every combination of two or three geometry sources", () => {
    const combos: FDTDSimulationRequest[] = [
      { ...sweep, preset: "snyder", patch: SNYDER_FDTD_PATCH },
      { ...sweep, preset: "snyder", model_ir: modelIR },
      { ...sweep, patch: SNYDER_FDTD_PATCH, model_ir: modelIR },
      {
        ...sweep,
        preset: "snyder",
        patch: SNYDER_FDTD_PATCH,
        model_ir: modelIR,
      },
    ];
    for (const request of combos) {
      expect(() => validateFDTDRequest(request)).toThrow(
        /exactly one of preset, patch or model_ir/,
      );
    }
  });

  it("rejects non-positive or non-finite cell_size_m", () => {
    for (const cell_size_m of [0, -0.001, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() =>
        validateFDTDRequest({ ...sweep, model_ir: modelIR, cell_size_m }),
      ).toThrow(/cell_size_m must be a positive finite number/);
    }
  });

  it("rejects an empty port_id", () => {
    expect(() =>
      validateFDTDRequest({ ...sweep, model_ir: modelIR, port_id: "" }),
    ).toThrow(/port_id must be a non-empty string/);
  });
});

function result(
  points: FDTDSimulationResult["points"],
): FDTDSimulationResult {
  return {
    engine: "fdtd-wasm",
    points,
    resonant_frequency_mhz: 908,
    rin_ohms: 42,
    s11min_db: -20,
    bandwidth_mhz: 30,
    tail_ratio: 0.001,
    cells: 1000000,
    steps: 30000,
    dt_s: 1e-12,
    reference_impedance_ohms: 50,
  };
}

describe("fdtdResultToFrequencyResults", () => {
  it("maps impedance and derives SWR from S11 dB", () => {
    const [point] = fdtdResultToFrequencyResults(
      result([
        {
          frequency_mhz: 908,
          impedance_real_ohms: 42,
          impedance_imag_ohms: -3,
          s11_db: -20,
        },
      ]),
    );
    expect(point?.frequency_mhz).toBe(908);
    expect(point?.impedance).toEqual({ real: 42, imag: -3 });
    // g = 10^(-20/20) = 0.1, swr = 1.1 / 0.9
    expect(point?.swr_50).toBeCloseTo(1.1 / 0.9, 12);
  });

  it("caps the reflection magnitude so 0 dB and positive S11 stay finite", () => {
    const points = fdtdResultToFrequencyResults(
      result([
        { frequency_mhz: 900, impedance_real_ohms: 1, impedance_imag_ohms: 0, s11_db: 0 },
        { frequency_mhz: 910, impedance_real_ohms: 1, impedance_imag_ohms: 0, s11_db: 6 },
      ]),
    );
    for (const point of points) {
      expect(point.swr_50).toBeCloseTo((1 + 0.999) / (1 - 0.999), 9);
    }
  });

  it("leaves gain fields NaN/null like the FEM adapter", () => {
    const [point] = fdtdResultToFrequencyResults(
      result([
        {
          frequency_mhz: 908,
          impedance_real_ohms: 50,
          impedance_imag_ohms: 0,
          s11_db: -30,
        },
      ]),
    );
    expect(point?.gain_max_dbi).toBeNaN();
    expect(point?.front_to_back_db).toBeNull();
    expect(point?.beamwidth_e_deg).toBeNull();
    expect(point?.beamwidth_h_deg).toBeNull();
    expect(point?.efficiency_percent).toBeNull();
    expect(point?.pattern).toBeNull();
    expect(point?.currents).toBeNull();
  });

  it("skips points with non-finite values", () => {
    const points = fdtdResultToFrequencyResults(
      result([
        { frequency_mhz: 900, impedance_real_ohms: Number.NaN, impedance_imag_ohms: 0, s11_db: -10 },
        { frequency_mhz: 908, impedance_real_ohms: 50, impedance_imag_ohms: 0, s11_db: -30 },
        { frequency_mhz: 920, impedance_real_ohms: 50, impedance_imag_ohms: 0, s11_db: Number.POSITIVE_INFINITY },
      ]),
    );
    expect(points.map((point) => point.frequency_mhz)).toEqual([908]);
  });
});

describe("far_field request + pattern adapter (slice 6)", () => {
  it("accepts far_field at band centre or an in-band frequency", () => {
    expect(() =>
      validateFDTDRequest({ ...SNYDER_FDTD_PRESET, far_field: {} }),
    ).not.toThrow();
    expect(() =>
      validateFDTDRequest({
        ...SNYDER_FDTD_PRESET,
        far_field: { frequency_mhz: SNYDER_FDTD_PRESET.f_start_mhz },
      }),
    ).not.toThrow();
  });

  it("rejects an out-of-band or non-finite far_field frequency", () => {
    for (const frequency_mhz of [
      SNYDER_FDTD_PRESET.f_start_mhz - 1,
      SNYDER_FDTD_PRESET.f_stop_mhz + 1,
      Number.NaN,
    ]) {
      expect(() =>
        validateFDTDRequest({ ...SNYDER_FDTD_PRESET, far_field: { frequency_mhz } }),
      ).toThrow(/far_field/);
    }
  });

  const farField = (overrides: Partial<FDTDFarField> = {}): FDTDFarField => ({
    available: true,
    frequency_mhz: 2400,
    theta_deg: [0, 5, 10],
    phi_deg: [0, 5, 10, 15],
    gain_dbi: [
      [1, 2, 3, 4],
      [5, 6, 7, 8],
      [9, 10, 11, 12],
    ],
    directivity_dbi: [
      [2, 3, 4, 5],
      [6, 7, 8, 9],
      [10, 11, 12, 13],
    ],
    max_gain_dbi: 12,
    max_gain_theta_deg: 10,
    max_gain_phi_deg: 15,
    max_directivity_dbi: 13,
    radiated_power_w: 0.5,
    accepted_power_w: 1,
    radiation_efficiency: 0.5,
    box_flux_w: 0.49,
    flux_ratio: 0.98,
    ntff_samples: 1000,
    ...overrides,
  });

  it("adapts an available pattern to the NEC PatternData shape", () => {
    const pattern = fdtdFarFieldToNecPattern(farField());
    expect(pattern).toEqual({
      theta_start: 0,
      theta_step: 5,
      theta_count: 3,
      phi_start: 0,
      phi_step: 5,
      phi_count: 4,
      gain_dbi: [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
      ],
    });
  });

  it("returns null for unavailable or degenerate patterns", () => {
    expect(fdtdFarFieldToNecPattern(undefined)).toBeNull();
    expect(
      fdtdFarFieldToNecPattern(farField({ available: false, gain_dbi: [] })),
    ).toBeNull();
    expect(fdtdFarFieldToNecPattern(farField({ gain_dbi: [[1, 2]] }))).toBeNull();
  });
});
