/**
 * Dev tool: pack a 2.4 GHz half-wave dipole (fat square-bar version of the
 * 3 GHz reference fixture) into v1 requests for the Rust solver.
 *
 * 2.4 GHz dipole: two 29 mm arms (2x2 mm square bar) + 2 mm center gap =
 * 60 mm total (0.48 lambda), 30 mm radiation padding, lumped gap port.
 * Frequencies bracket the X = 0 crossing: 2300-2500 MHz.
 *
 * Bundle with esbuild and run with node (from wasm/hcurl):
 *   ~/workspace/antennasim-fem/frontend/node_modules/.bin/esbuild tools/pack_dipole_24ghz.ts --bundle --platform=node \
 *     --format=cjs --outfile=/home/hatch/workspace/dipole-2.4ghz/pack_dipole_24ghz.cjs \
 *     && node /home/hatch/workspace/dipole-2.4ghz/pack_dipole_24ghz.cjs
 *
 * Companion to tools/pack_dipole.ts (the 3 GHz parity fixture); this file
 * does not modify it.
 */
import { writeFileSync } from "node:fs";
import { buildFEMMesh } from "../../../frontend/src/engine/mesh";
import { solveFEMPoint } from "../../../frontend/src/engine/fem-solver";
import { packHcurlPointRequest } from "../../../frontend/src/engine/wasm/hcurl-abi";
import type { ModelIR } from "../../../frontend/src/dsl/model-ir";

const ARM_M = parseFloat(process.env.DIPOLE_ARM_M || "0.029");
const BAR_M = parseFloat(process.env.DIPOLE_BAR_MM || "2") / 1000;
const MESH_M = parseFloat(process.env.DIPOLE_MESH_MM || "4") / 1000;
const SKIP_TS = process.env.DIPOLE_SKIP_TS === "1";
const GAP_HALF_M = parseFloat(process.env.DIPOLE_GAP_HALF_MM || "1") / 1000;
const PADDING_M = parseFloat(process.env.DIPOLE_PADDING_MM || "30") / 1000;
const FREQS_HZ = [2.0e9, 2.1e9, 2.2e9, 2.25e9, 2.3e9, 2.35e9, 2.4e9, 2.45e9, 2.5e9];
const OUT_DIR = "/home/hatch/workspace/" + (process.env.DIPOLE_OUT || "dipole-2.4ghz");

function dipoleIR(): ModelIR {
  const c = GAP_HALF_M + ARM_M / 2;
  return {
    version: 1,
    paramSchemaVersion: 1,
    materials: [{ name: "copper", epsilon_r: 1, mu_r: 1, conductivity_s_m: 5.8e7 }],
    entities: [
      { id: "arm1", kind: "box", center: [-c, 0, 0], size: [ARM_M, BAR_M, BAR_M], material: "copper" },
      { id: "arm2", kind: "box", center: [c, 0, 0], size: [ARM_M, BAR_M, BAR_M], material: "copper" },
    ],
    ports: [
      { id: "feed", kind: "lumpedPort", positive: [-GAP_HALF_M, 0, 0], negative: [GAP_HALF_M, 0, 0], impedance_ohms: 50 },
    ],
    boundaries: [{ kind: "radiation", padding_m: PADDING_M }],
    meshHints: [],
  };
}

const mesh = buildFEMMesh(dipoleIR(), MESH_M, {
  positive: [-GAP_HALF_M, 0, 0],
  negative: [GAP_HALF_M, 0, 0],
});
console.log("tets:", mesh.statistics.elements, "vertices:", mesh.statistics.nodes);

const portAttr = new Uint32Array(mesh.portPositiveFacets.length + mesh.portNegativeFacets.length);
portAttr.fill(30, 0, mesh.portPositiveFacets.length);
portAttr.fill(31, mesh.portPositiveFacets.length);

for (const f of FREQS_HZ) {
  if (!SKIP_TS) {
    const ts = solveFEMPoint({
      mesh,
      frequencyHz: f,
      referenceImpedanceOhms: 50,
      portPositive: [-GAP_HALF_M, 0, 0],
      portNegative: [GAP_HALF_M, 0, 0],
      farField: { thetaStepDeg: 5, phiStepDeg: 5 },
    });
    console.log(
      `TS freq=${f / 1e6} status=${ts.status} Zin=${JSON.stringify(ts.impedanceOhms)} S11=${JSON.stringify(ts.s11)} ` +
        `iters=${ts.iterationCount} residual=${ts.residualNorm} ` +
        `maxGain=${ts.farField?.maxGainDbi} dBi @ ${ts.farField?.maxGainThetaDeg} deg eff=${ts.farField?.radiationEfficiency}`,
    );
  }
  const packed = packHcurlPointRequest({
    frequencyHz: f,
    vertices: mesh.vertices,
    tets: mesh.tetrahedra,
    tetRegion: mesh.tetRegions,
    boundaryFacets: mesh.boundaryFacets,
    boundaryAttr: mesh.boundaryAttributes,
    portPosFacets: mesh.portPositiveFacets,
    portNegFacets: mesh.portNegativeFacets,
    portAttr,
    materialTable: mesh.materialTable,
    metadataJson: JSON.stringify({
      mesh_artifact_version: mesh.version,
      reference_impedance_ohms: 50,
      krylov_tolerance: 1e-7,
      far_field: { theta_step_deg: 5, phi_step_deg: 5 },
      solver_formulation: "hcurl_nedelec_first_order",
      absorbing_boundary: "silver_muller_first_order",
      abi_version: 1,
    }),
  });
  const out = `${OUT_DIR}/${Math.round(f / 1e6)}.req`;
  writeFileSync(out, packed);
  console.log("wrote", out, packed.byteLength, "bytes");
}
