// Half-wave dipole — fat square-bar fixture, as actually run in the
// reference report (NOT the frozen thin-wire spec).
//
// The report's mesher has no cylinders, so the run fixture is two 2x2 mm
// square bars with a real 2 mm air gap and a lumped gap port, 30 mm
// radiation padding, 4 mm mesh. Total lengths run: 60 mm (arms 29 mm) and
// 55.6 mm (arms 26.8 mm). Fat-bar physics, stated plainly: a 2x2 mm bar
// resonates shorter than the frozen 1.0 mm wire (60 mm bar crosses X = 0
// at ~2222 MHz, 0.445λ, not the thin-wire 0.48λ), so the naive
// "60 mm bar resonates at 2.4 GHz" comparison is a spec error, not a
// solver miss. The thin-wire spec itself (62.46 mm, 1.0 mm wire) is NOT
// modeled here: its feed gap width is not stated in the report.
//
// Parameter lengths are millimeters; ModelIR geometry is metres.
function defineParams() {
  return {
    version: 1,
    title: "Half-wave dipole — fat square-bar fixture",
    params: {
      totalLengthMm: { type: "number", default: 60, min: 50, max: 70, step: 0.1, unit: "mm" },
    },
    groups: [
      { title: "Dipole", params: ["totalLengthMm"] },
    ],
  };
}

function buildModel(params, api) {
  const mm = (value) => value / 1000;
  const total = mm(params.totalLengthMm);
  const gap = 0.002; // 2 mm air gap
  const bar = 0.002; // 2x2 mm square bar
  const armLen = (total - gap) / 2;
  const armCenter = gap / 2 + armLen / 2;

  api.material("copper", { epsilon_r: 1, conductivity_s_m: 5.8e7 });

  api.box("armL", { center: [-armCenter, 0, 0], size: [armLen, bar, bar], material: "copper" });
  api.box("armR", { center: [armCenter, 0, 0], size: [armLen, bar, bar], material: "copper" });

  // Lumped gap port: terminals on the inner end faces of the two arms.
  api.lumpedPort("feed", {
    positive: [-gap / 2, 0, 0],
    negative: [gap / 2, 0, 0],
    impedance_ohms: 50,
  });

  api.airbox({ padding_m: 0.03 });
}
