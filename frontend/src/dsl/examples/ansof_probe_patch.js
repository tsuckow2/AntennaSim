// AN-SOF probe-fed patch (AN-SOF knowledge base, "Rectangular Microstrip
// Patch Antennas") — the blind-test FEM replica from the reference report.
//
// Patch 30 (x) x 38 (y) mm on 1.6 mm FR-4 (er 4.4, lossless, tanδ 0),
// 100 x 100 mm substrate/ground, probe 6.8 mm from the -x patch edge
// (centre offset x = -8.2 mm). Target: Zin 44+j5 Ω at 2.400 GHz (finite
// model); directivity ~2.3 dBi finite / 7.9 dBi infinite-substrate.
//
// Feed-model decision, stated not hidden: the report's FEM replica uses
// the shared coax model (1.3 mm square pin + PTFE/frame) where AN-SOF's
// literature feed is a bare 0.5 mm round probe wire. The standing campaign
// result is a triple miss after the full refinement ladder (combined
// L4 + air-z 2.5: 2227.1 MHz, ~97 Ω, ~-9.9 dB) — this model reproduces the
// replica geometry, it does not re-litigate that verdict.
//
// Parameter lengths are in the units noted; ModelIR geometry is metres.
function defineParams() {
  return {
    version: 1,
    title: "AN-SOF probe-fed patch — coax wave-port feed",
    params: {
      er: { type: "number", default: 4.4, min: 2, max: 12, step: 0.1, unit: "" },
      xyMm: { type: "number", default: 2.5, min: 1, max: 5, step: 0.25, unit: "mm" },
    },
    groups: [
      { title: "Model", params: ["er", "xyMm"] },
    ],
  };
}

function buildModel(params, api) {
  const H = 0.0016; // 1.6 mm substrate
  const G = 0.1; // 100 mm substrate / ground
  const L = 0.03; // patch length (x)
  const W = 0.038; // patch width (y)
  const FEED_FROM_EDGE = 0.0068;
  const probeX = -L / 2 + FEED_FROM_EDGE; // -8.2 mm

  api.material("copper", { epsilon_r: 1, conductivity_s_m: 5.8e7 });
  api.material("fr4", { epsilon_r: params.er, loss_tangent: 0 });
  api.material("ptfe", { epsilon_r: 2.1 });

  // Substrate and ground, authored whole: the coax feed column is
  // holed out of both by the mesher.
  api.box("substrate", { center: [0, 0, H / 2], size: [G, G, H], material: "fr4" });
  api.sheetRect("ground", { center: [0, 0, 0], size: [G, G], normal: [0, 0, 1], material: "copper" });
  api.sheetRect("patch", { center: [0, 0, H], size: [L, W], normal: [0, 0, 1], material: "copper" });

  api.coaxPort("feed", {
    center: [probeX, 0],
    ground_z_m: 0,
    pin_top_z_m: H,
  });

  api.airbox({ padding_m: 0.03 });
  api.refine({
    region: "substrate",
    max_size_m: 0.005,
    max_size_by_axis_m: { x: params.xyMm / 1000, y: params.xyMm / 1000, z: H },
  });
}
