// 5.8 GHz DGS patch, no-DGS baseline version (Hasan & Rana, TELKOMNIKA
// 23(5), Oct 2025, pp. 1147-1154) — the FROZEN baseline replica from the
// reference report's 5.8 GHz leg, as fixed by the user's freeze approval
// (2026-11-01). This is the baseline target: SIMULATED 5.95 GHz,
// S11 -23 dB, BW 270 MHz, gain 3.95 dBi — never fabricated. The paper's
// measured data (5.8 GHz, S11 -21 dB, gain 4.85 dBi) belongs to the DGS
// version, not this baseline.
//
// Frozen numbers (figure-read + freeze):
// - Substrate 28 (x) x 31.5 (y) x 1.6 mm, FR-4 er 4.3, tanD 0.002
//   AS PUBLISHED (flagged: 10x below typical FR-4, used as published
//   to match the CST setup). Full 28 x 31.5 mm ground.
// - Patch 15.88 (x) x 11.88 (y) mm.
// - Feed-line width Fx = 2.86 mm, gap Ix = 0.16 mm, so the notch is
//   3.18 mm wide. Feed point to board edge Fy = 4.44 mm, FIXED.
// - Notch depth ASSUMED 2.5 mm — not published, stated openly.
//   Fy is fixed, so the bottom gap DERIVES to 1.94 mm and the pin
//   stays fixed at -11.31 mm on the feed axis.
//
// Feed-model decision, stated not hidden: the paper feeds with an inset
// microstrip line; this replica maps it to the shared coax model
// (1.3 mm square pin + PTFE/frame) at the feed point, the same caveat
// class as the AN-SOF and circular replicas.
//
// Frame and layout, stated not hidden: substrate centered at the
// origin, feed axis along y, board edge at y = -15.75 mm. The pin at
// -11.31 mm is exactly Fy from that edge, which corroborates the
// centered frame against the campaign generator's pin coordinate.
// Remaining layout assumptions (not from the paper): patch centered
// in x, notch centered on the feed edge, patch body extending inward
// (+y) from the notch mouth. If the campaign generator's layout
// differs, a browser Run may differ from the standing Anvil result;
// the standing result is the verdict, this replica is the browser
// model. The notch is built from three sheetRects leaving the
// 3.18 mm x depth void — no slot is cut, the void is the absence
// of copper.
//
// Standing Anvil result (depth 2.5 mm): crossing ~5151 MHz,
// Rin ~71 ohm, S11 ~-15.2 dB — frequency miss -13.4% vs 5.95 GHz.
// Depth sensitivity: 1.5 mm -> ~5131 MHz; 3.5 mm -> no crossing in
// 5000-5325 MHz. Depth moves f0 only ~20 MHz/mm, so the miss is
// firm, not a notch-depth artifact.
//
// Parameter lengths are in the units noted; ModelIR geometry is metres.
function defineParams() {
  return {
    version: 1,
    title: "5.8 GHz DGS patch baseline — coax wave-port feed",
    params: {
      er: { type: "number", default: 4.3, min: 2, max: 12, step: 0.1, unit: "" },
      xyMm: { type: "number", default: 2.5, min: 1, max: 5, step: 0.25, unit: "mm" },
      notchDepthMm: { type: "number", default: 2.5, min: 1, max: 4, step: 0.1, unit: "mm" },
    },
    groups: [
      { title: "Model", params: ["er", "xyMm", "notchDepthMm"] },
    ],
  };
}

function buildModel(params, api) {
  const H = 0.0016; // 1.6 mm substrate
  const SUB_X = 0.028; // 28 mm substrate / ground, x
  const SUB_Y = 0.0315; // 31.5 mm substrate / ground, y
  const PATCH_X = 0.01588; // 15.88 mm patch width (x)
  const PATCH_Y = 0.01188; // 11.88 mm patch length (y)
  const NOTCH_W = 0.00318; // 2.86 mm strip + 2 x 0.16 mm gaps
  const BOARD_EDGE_Y = -SUB_Y / 2; // -15.75 mm
  const FY = 0.00444; // feed point to board edge, FIXED from the figure
  const PIN_Y = BOARD_EDGE_Y + FY; // -11.31 mm, fixed
  // Fy is fixed, so the bottom gap derives from the depth:
  const depth = params.notchDepthMm / 1000;
  const mouthY = BOARD_EDGE_Y + (FY - depth); // notch mouth (patch edge)
  const farY = mouthY + PATCH_Y; // patch far edge
  const halfNotch = NOTCH_W / 2;
  const sideW = (PATCH_X - NOTCH_W) / 2; // 6.35 mm each side
  const sideCX = halfNotch + sideW / 2; // 4.765 mm
  const patchCY = (mouthY + farY) / 2;
  const topCY = (PIN_Y + farY) / 2;
  const topLen = farY - PIN_Y;

  api.material("copper", { epsilon_r: 1, conductivity_s_m: 5.8e7 });
  api.material("fr4", { epsilon_r: params.er, loss_tangent: 0.002 });
  api.material("ptfe", { epsilon_r: 2.1 });

  // Substrate and ground, authored whole: the coax feed column is
  // holed out of both by the mesher.
  api.box("substrate", { center: [0, 0, H / 2], size: [SUB_X, SUB_Y, H], material: "fr4" });
  api.sheetRect("ground", { center: [0, 0, 0], size: [SUB_X, SUB_Y], normal: [0, 0, 1], material: "copper" });

  // Patch as three sheets leaving the notch void (mouth to pin):
  // left of the notch, right of the notch, and above the notch top.
  api.sheetRect("patchL", { center: [-sideCX, patchCY, H], size: [sideW, PATCH_Y], normal: [0, 0, 1], material: "copper" });
  api.sheetRect("patchR", { center: [sideCX, patchCY, H], size: [sideW, PATCH_Y], normal: [0, 0, 1], material: "copper" });
  api.sheetRect("patchTop", { center: [0, topCY, H], size: [NOTCH_W, topLen], normal: [0, 0, 1], material: "copper" });

  api.coaxPort("feed", {
    center: [0, PIN_Y],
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
