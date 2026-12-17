#!/usr/bin/env node
/**
 * Regenerate src/engine/wasm/fdtd-shaders.generated.ts from the Rust
 * WGSL source of truth, wasm/fdtd/src/gpu.rs.
 *
 * Run via `npm run gen:shaders` from frontend/. The extraction logic
 * lives in src/engine/wasm/fdtd-shader-extract.ts (shared with the
 * freshness test, which fails if the checked-in output drifts from
 * gpu.rs); this script is only the file IO around it. Importing the
 * .ts module directly relies on Node's type stripping (Node >= 23.6,
 * or >= 22.6 with --experimental-strip-types); the extractor uses only
 * erasable type syntax.
 */
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  extractFDTDShaders,
  renderGeneratedShadersModule,
} from "../src/engine/wasm/fdtd-shader-extract.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const gpuRsPath = path.resolve(here, "../../wasm/fdtd/src/gpu.rs");
const outPath = path.resolve(here, "../src/engine/wasm/fdtd-shaders.generated.ts");

const extraction = extractFDTDShaders(readFileSync(gpuRsPath, "utf-8"));
const sourceSha256 = createHash("sha256").update(extraction.rawSource).digest("hex");
writeFileSync(outPath, renderGeneratedShadersModule(extraction, sourceSha256));

for (const [key, entries] of Object.entries(extraction.usage)) {
  for (const [entry, names] of Object.entries(entries).sort()) {
    const bindings = [...new Set(names.map((n) => extraction.decl[n].binding))].sort(
      (a, b) => a - b,
    );
    console.log(key, entry, "bindings:", bindings.join(","));
  }
}
console.log(`wrote ${path.relative(process.cwd(), outPath)} (gpu.rs WGSL sha256 ${sourceSha256})`);
