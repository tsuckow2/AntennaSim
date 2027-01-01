// 918.5 MHz patch — air-gapped carrier over PCB ground.
//
// Target: MeshOregon Meshtastic settings, centre 918.5 MHz, 128 kHz
// channel. Simulation-refined design (AntennaSim FEM, 2026-12-28):
// 123x120 mm patch on a 1.6 mm FR-4 carrier held 9 mm above a
// 7x7 inch (177.8 mm) ground PCB, copper UP (copper-down puts FR-4
// in the gap and wrecks the match). Feed inset 40 mm. FEM at
// L=123: gain 7.6 dBi, efficiency 82%, S11 -12.7 dB at 918.5 MHz,
// ~26 MHz bandwidth; best S11 near L=125 with the fixed-edge trim
// convention. Vertical through-hole SMA under the ground board:
// ground legs solder to the ground copper, centre pin extended
// through the ground antipad, air gap and carrier hole, soldered
// directly to the patch -- no traces. Both boards are modelled
// as physical PCBs: carrier FR-4 under the patch and ground-board
// FR-4 below the ground copper (copper UP, dielectric underneath;
// copper-down puts FR-4 in the gap and wrecks the match).
// Four corner standoffs (10 mm inset, 6 mm body across the gap,
// M3 screw shaft + head) are included: FEM (2026-12-31) showed
// nylon vs metal body is a wash -- the grounded screw is the
// whole perturbation (~1 mm trim equivalent at the corners) --
// so keep them at the board corners and trim in final assembly
// with standoffs installed. Modelled as square posts (DSL has
// no cylinders). Feed modelled as the coax wave
// port at the through-hole; SMA body inductance is not modelled
// and is absorbed by trimming.
//
// Knife-cut tuning: fabricate L=129 mm with 1 mm scored copper
// tabs down to 122 mm on the +x radiating edge. The tabs ARE
// modelled below: seven 1 mm tab strips separated by 0.3 mm
// score slots, each slot crossed by ten 2 mm bridges
// (centres y = -54..+54 mm, step 12 mm). FEM sweep
// (2026-12-31): distribution beats total width -- 10x2 mm is
// transparent (dS11 +0.07 dB, dgain -0.01 dB vs clean) while a
// single 20 mm centre bridge disconnects the tabs and costs
// ~2 dB; avoid <=3 bridges unless >=20 mm each, and never use
// a continuous full-width groove. Ten 2 mm snips per trim step
// (20 mm of copper to cut, vs 60 mm for three 20 mm bridges).
// bridgeCount/bridgeWidth params explore other arrangements.
// Cutting tabs
// back raises
// f0 ~7.3 MHz per mm (1 strip = 1 mm). Here patchLength is the
// main patch body length (122 mm, fully trimmed) and the integer
// trimStripsRemaining (0-7, default 7) counts the 1 mm scored
// strips still attached: total length = patchLength +
// trimStripsRemaining (122+7=129 as fabricated, 122+0=122 fully
// cut). Reduce trimStripsRemaining by 1 to simulate each knife
// cut -- cut strips REMAIN in the geometry at their exact
// fabricated positions as floating copper; only the bridges at
// the cut line are severed, and the existing 0.3 mm score slot
// is the gap, so they are no longer electrically connected
// (parasitic coupling of the detached strips is part of the
// simulation). Strips never move when cut.
// (This replaces the old trimAllowance mm parameter.) The -x
// edge and feed stay fixed.
//
// FDTD note: auto cell now derives xy from the one-sided-slab
// rule (carrier thick/2 = 0.8 mm; the thick/6 cavity rule only
// applies with conductor on both faces) and dz from thick/16.
// Set Cell mm ~1.5-2 for a faster, coarser FDTD run.
//
// Parameter lengths are millimeters; ModelIR geometry is metres.
function defineParams() {
  return {
    version: 1,
    title: "918.5 MHz patch — air-gapped carrier",
    params: {
      patchLength: { type: "number", default: 122, min: 95, max: 150, step: 0.5, unit: "mm" },
      trimStripsRemaining: { type: "int", default: 7, min: 0, max: 7, step: 1 },
      bridgeCount: { type: "int", default: 10, min: 1, max: 20, step: 1 },
      bridgeWidth: { type: "number", default: 2, min: 0.5, max: 30, step: 0.5, unit: "mm" },
      patchWidth: { type: "number", default: 120, min: 80, max: 160, step: 0.5, unit: "mm" },
      feedInset: { type: "number", default: 40, min: 15, max: 60, step: 0.5, unit: "mm" },
      gapHeight: { type: "number", default: 9, min: 5, max: 14, step: 0.5, unit: "mm" },
      boardSize: { type: "number", default: 177.8, min: 140, max: 250, step: 0.1, unit: "mm" },
      standoffs: { type: "bool", default: true },
      standoffInset: { type: "number", default: 10, min: 5, max: 40, step: 0.5, unit: "mm" },
      standoffDiameter: { type: "number", default: 6, min: 3, max: 12, step: 0.5, unit: "mm" },
    },
    groups: [
      { title: "Patch (trim)", params: ["patchLength", "trimStripsRemaining", "bridgeCount", "bridgeWidth", "patchWidth", "feedInset"] },
      { title: "Stackup", params: ["gapHeight", "boardSize", "standoffs", "standoffInset", "standoffDiameter"] },
    ],
  };
}

function buildModel(params, api) {
  const mm = (value) => value / 1000;
  const carrierT = 0.0016; // 1.6 mm FR-4 carrier
  const gap = mm(params.gapHeight);
  const patchZ = gap + carrierT;
  const G = mm(params.boardSize);
  const W = mm(params.patchWidth);
  // -x radiating edge fixed; trim allowance extends the +x edge only.
  const leftEdge = -mm(params.patchLength) / 2;
  const probeX = leftEdge + mm(params.feedInset);

  api.material("copper", { epsilon_r: 1, conductivity_s_m: 5.8e7 });
  api.material("fr4", { epsilon_r: 4.4, loss_tangent: 0.02 });
  api.material("ptfe", { epsilon_r: 2.1 });
  api.material("nylon", { epsilon_r: 3.5, loss_tangent: 0.01 });

  // Ground board (copper up) and carrier authored whole: the SMA pin
  // is holed through the carrier by the mesher and injected across
  // the air gap.
  // Ground PCB: FR-4 board below, copper pour on top (copper up).
  api.box("groundBoard", {
    center: [0, 0, -carrierT / 2],
    size: [G, G, carrierT],
    material: "fr4",
  });
  api.sheetRect("ground", { center: [0, 0, 0], size: [G, G], normal: [0, 0, 1], material: "copper" });
  api.box("carrier", {
    center: [0, 0, gap + carrierT / 2],
    size: [G, G, carrierT],
    material: "fr4",
  });
  // Patch with scored trim tabs on the +x edge: main body is
  // patchLength (122 mm), then seven 1 mm tab strips separated
  // by 0.3 mm score slots crossed by bridgeCount bridges of
  // bridgeWidth mm (default 10x2 mm, centres -54..+54 step 12).
  // All
  // seven strips always exist at their fabricated positions;
  // the first trimStripsRemaining are bridge-connected, the
  // rest float detached (bridges severed, score slot is the
  // gap). Strip positions do not depend on trimStripsRemaining.
  const strips = Math.max(0, Math.min(7, Math.round(params.trimStripsRemaining)));
  const tabZoneMm = 7;
  const mainLengthMm = params.patchLength;
  const mainLength = mm(mainLengthMm);
  api.sheetRect("patch", {
    center: [leftEdge + mainLength / 2, 0, patchZ],
    size: [mainLength, W],
    normal: [0, 0, 1],
    material: "copper",
  });
  const slot = 0.0003; // 0.3 mm score slot
  let tabX = leftEdge + mainLength; // start of tab zone
  let remainingMm = tabZoneMm;
  let tabIndex = 0;
  while (remainingMm > 1e-9) {
    const segMm = Math.min(1, remainingMm);
    const seg = mm(segMm);
    tabIndex += 1;
    const connected = tabIndex <= strips;
    // Bridges across the score slot before this tab strip --
    // only while the strip is still attached; cutting severs them.
    const nBridges = Math.max(1, Math.min(20, Math.round(params.bridgeCount)));
    // Bridge centres spread over min(patchWidth-12, (n-1)*12) mm:
    // default 10 bridges on 120 mm width => -54..+54 step 12 mm.
    const spanMm = Math.min(params.patchWidth - 12, (nBridges - 1) * 12);
    let bridgeIndex = 0;
    for (let b = 0; connected && b < nBridges; b += 1) {
      bridgeIndex += 1;
      const bridgeYMm = nBridges === 1 ? 0 : -spanMm / 2 + (spanMm * b) / (nBridges - 1);
      api.sheetRect(`tabBridge${tabIndex}_${bridgeIndex}`, {
        center: [tabX + slot / 2, mm(bridgeYMm), patchZ],
        size: [slot, mm(params.bridgeWidth)],
        normal: [0, 0, 1],
        material: "copper",
      });
    }
    api.sheetRect(`trimTab${tabIndex}`, {
      center: [tabX + slot + (seg - slot) / 2, 0, patchZ],
      size: [seg - slot, W],
      normal: [0, 0, 1],
      material: "copper",
    });
    tabX += seg;
    remainingMm -= segMm;
  }

  if (params.standoffs) {
    const c = G / 2 - mm(params.standoffInset);
    const body = mm(params.standoffDiameter);
    let n = 0;
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        n += 1;
        const x = sx * c;
        const y = sy * c;
        // Nylon body across the air gap (square post approx).
        api.box(`standoff${n}`, {
          center: [x, y, gap / 2],
          size: [body, body, gap],
          material: "nylon",
        });
        // M3 screw shaft through ground board, gap and carrier.
        api.box(`screw${n}`, {
          center: [x, y, (patchZ - carrierT) / 2],
          size: [0.003, 0.003, patchZ + carrierT],
          material: "copper",
        });
        // Screw head on carrier top, sized to the standoff body so
        // its faces align with the body's tensor planes (a 5.5 mm
        // head forced extra global mesh planes 0.25 mm from the
        // body faces; alignment saves ~7% of tets, 2027-01-01).
        api.box(`screwHead${n}`, {
          center: [x, y, patchZ + 0.0005],
          size: [body, body, 0.001],
          material: "copper",
        });
      }
    }
  }

  api.coaxPort("feed", {
    center: [probeX, 0],
    ground_z_m: 0,
    pin_top_z_m: patchZ,
  });

  api.airbox({ padding_m: 0.08 });
  // Carrier xy hint 12 mm (was 8): tensor planes are global, so the
  // hint refined the whole domain slab; 12 mm is ~lambda/27 at
  // 918.5 MHz and cuts the 40 mm-mesh tet count ~475k -> ~310k
  // with the aligned screw heads (2027-01-01 mesh audit).
  api.refine({
    region: "carrier",
    max_size_m: 0.012,
    max_size_by_axis_m: { x: 0.012, y: 0.012, z: carrierT },
  });
}
