// 918.5 MHz patch — air-gapped carrier over PCB ground.
//
// Target: MeshOregon Meshtastic settings, centre 918.5 MHz, 128 kHz
// channel. Patch on a 1.6 mm FR-4 carrier held ~9 mm above a
// 7x7 inch (177.8 mm) PCB ground plane on spacers; the through-hole
// BNC centre pin extends through the air gap and carrier to the
// patch (modelled as the coax wave port). Mostly-air dielectric:
// wide bandwidth (~40-70 MHz estimated), high efficiency, low
// sensitivity to FR-4 epsilon spread. Spacer height is a second
// tuning knob (shim the gap).
//
// Knife-cut tuning: the carrier is fabricated long (resonating
// below 918.5 MHz) with trim allowance on the +x radiating edge.
// Cutting the edge back shortens the patch and raises f0
// (~7 MHz per mm). Here patchLength is the fully-trimmed length
// and trimAllowance is the extra fabricated length; reduce
// trimAllowance in 0.5 mm steps to simulate successive cuts. The
// -x edge and feed stay fixed, exactly as on the real carrier.
// Dimensions are starting points pending simulation refinement
// and measured feedback.
//
// Parameter lengths are millimeters; ModelIR geometry is metres.
function defineParams() {
  return {
    version: 1,
    title: "918.5 MHz patch — air-gapped carrier",
    params: {
      patchLength: { type: "number", default: 122, min: 95, max: 150, step: 0.5, unit: "mm" },
      trimAllowance: { type: "number", default: 3, min: 0, max: 8, step: 0.5, unit: "mm" },
      patchWidth: { type: "number", default: 120, min: 80, max: 160, step: 0.5, unit: "mm" },
      feedInset: { type: "number", default: 38, min: 15, max: 60, step: 0.5, unit: "mm" },
      gapHeight: { type: "number", default: 9, min: 5, max: 14, step: 0.5, unit: "mm" },
      boardSize: { type: "number", default: 177.8, min: 140, max: 250, step: 0.1, unit: "mm" },
    },
    groups: [
      { title: "Patch (trim)", params: ["patchLength", "trimAllowance", "patchWidth", "feedInset"] },
      { title: "Stackup", params: ["gapHeight", "boardSize"] },
    ],
  };
}

function buildModel(params, api) {
  const mm = (value) => value / 1000;
  const carrierT = 0.0016; // 1.6 mm FR-4 carrier
  const gap = mm(params.gapHeight);
  const patchZ = gap + carrierT;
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

  // Ground board and carrier authored whole: the BNC/coax feed pin
  // is holed through the carrier by the mesher and injected across
  // the air gap.
  api.sheetRect("ground", { center: [0, 0, 0], size: [G, G], normal: [0, 0, 1], material: "copper" });
  api.box("carrier", {
    center: [0, 0, gap + carrierT / 2],
    size: [G, G, carrierT],
    material: "fr4",
  });
  api.sheetRect("patch", { center: [patchCenterX, 0, patchZ], size: [L, W], normal: [0, 0, 1], material: "copper" });

  api.coaxPort("feed", {
    center: [probeX, 0],
    ground_z_m: 0,
    pin_top_z_m: patchZ,
  });

  api.airbox({ padding_m: 0.08 });
  api.refine({
    region: "carrier",
    max_size_m: 0.012,
    max_size_by_axis_m: { x: 0.008, y: 0.008, z: carrierT },
  });
}
