// 918.5 MHz patch — 1.6 mm FR-4 single board (cheap PCB).
//
// Target: MeshOregon Meshtastic settings, centre 918.5 MHz, 128 kHz
// channel. Single probe-fed patch on a 7x7 inch (177.8 mm) board:
// patch on top, ground below, through-hole BNC centre pin as the
// probe feed (modelled as the coax wave port, pin through the board).
//
// Narrowband by design (~10 MHz -10 dB bandwidth): the patch acts as
// a bandpass preselector in front of the radio. FR-4 loss costs
// efficiency (~45-65% estimated) — this is the cheap/simple variant.
//
// Knife-cut tuning: the board is fabricated long (resonating below
// 918.5 MHz) with trim allowance on the +x radiating edge. Cutting
// the edge back shortens the patch and raises f0 (~12 MHz per mm).
// Here patchLength is the fully-trimmed length and trimAllowance is
// the extra fabricated length; reduce trimAllowance in 0.25 mm steps
// to simulate successive cuts. The -x edge and feed stay fixed,
// exactly as on the real board. Dimensions are starting points
// pending simulation refinement and measured feedback.
//
// Parameter lengths are millimeters; ModelIR geometry is metres.
function defineParams() {
  return {
    version: 1,
    title: "918.5 MHz patch — 1.6mm FR-4 (cheap PCB)",
    params: {
      patchLength: { type: "number", default: 76, min: 60, max: 95, step: 0.25, unit: "mm" },
      trimAllowance: { type: "number", default: 2, min: 0, max: 5, step: 0.25, unit: "mm" },
      patchWidth: { type: "number", default: 100, min: 70, max: 140, step: 0.5, unit: "mm" },
      feedInset: { type: "number", default: 22, min: 8, max: 40, step: 0.5, unit: "mm" },
      boardSize: { type: "number", default: 177.8, min: 120, max: 250, step: 0.1, unit: "mm" },
    },
    groups: [
      { title: "Patch (trim)", params: ["patchLength", "trimAllowance", "patchWidth", "feedInset"] },
      { title: "Board", params: ["boardSize"] },
    ],
  };
}

function buildModel(params, api) {
  const mm = (value) => value / 1000;
  const H = 0.0016; // 1.6 mm FR-4
  const G = mm(params.boardSize);
  const L = mm(params.patchLength + params.trimAllowance); // as-fabricated length
  const W = mm(params.patchWidth);
  // -x radiating edge fixed; trim allowance extends the +x edge only.
  const leftEdge = -mm(params.patchLength) / 2;
  const patchCenterX = leftEdge + L / 2;
  const probeX = leftEdge + mm(params.feedInset);

  api.material("copper", { epsilon_r: 1, conductivity_s_m: 5.8e7 });
  api.material("fr4", { epsilon_r: 4.4, loss_tangent: 0.02 });
  api.material("ptfe", { epsilon_r: 2.1 });

  // Substrate and ground authored whole: the BNC/coax feed column is
  // holed out of both by the mesher.
  api.box("substrate", { center: [0, 0, H / 2], size: [G, G, H], material: "fr4" });
  api.sheetRect("ground", { center: [0, 0, 0], size: [G, G], normal: [0, 0, 1], material: "copper" });
  api.sheetRect("patch", { center: [patchCenterX, 0, H], size: [L, W], normal: [0, 0, 1], material: "copper" });

  api.coaxPort("feed", {
    center: [probeX, 0],
    ground_z_m: 0,
    pin_top_z_m: H,
  });

  api.airbox({ padding_m: 0.08 });
  api.refine({
    region: "substrate",
    max_size_m: 0.012,
    max_size_by_axis_m: { x: 0.006, y: 0.006, z: H },
  });
}
