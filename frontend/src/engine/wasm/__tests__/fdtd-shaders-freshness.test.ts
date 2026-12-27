/**
 * Freshness test for the checked-in WGSL module
 * (`../fdtd-shaders.generated.ts`).
 *
 * The Rust crate is the single source of truth for the FDTD kernels
 * (`wasm/fdtd/src/gpu.rs`); the frontend consumes a build-time
 * extraction of its WGSL, exactly as the WebGPU bench does. This test
 * re-runs the extraction against gpu.rs and fails if the checked-in
 * module has drifted — a gpu.rs WGSL edit without `npm run
 * gen:shaders`, or a hand edit of the generated file, cannot land
 * silently. It also pins the extraction to the bench's generated
 * shaders, so UI and bench kernels cannot diverge from each other.
 */

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

import {
  extractFDTDShaders,
  FDTD_SHADER_MODULES,
  renderGeneratedShadersModule,
} from "../fdtd-shader-extract";
import {
  FDTD_SHADER_DECL,
  FDTD_SHADER_MODULE_DECL,
  FDTD_SHADER_USAGE,
  FDTD_SHADERS,
  FDTD_SHADERS_SOURCE_SHA256,
} from "../fdtd-shaders.generated";

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, "../../../../..");
const gpuRs = readFileSync(resolve(repoRoot, "wasm/fdtd/src/gpu.rs"), "utf-8");
const extraction = extractFDTDShaders(gpuRs);
const regenHint = "run `npm run gen:shaders` in frontend/ and commit the result";

describe("fdtd-shaders.generated.ts freshness vs gpu.rs", () => {
  it("source hash matches the raw SHADER_* consts in gpu.rs", () => {
    const sha256 = createHash("sha256").update(extraction.rawSource).digest("hex");
    expect(sha256, `gpu.rs WGSL changed; ${regenHint}`).toBe(FDTD_SHADERS_SOURCE_SHA256);
  });

  it.each(FDTD_SHADER_MODULES.map(([key]) => key))(
    "module %s matches a fresh extraction from gpu.rs",
    (key) => {
      expect(FDTD_SHADERS[key], `shader module ${key} drifted; ${regenHint}`).toBe(
        extraction.shaders[key],
      );
    },
  );

  it("decl and usage tables match a fresh extraction", () => {
    expect(FDTD_SHADER_DECL).toEqual(extraction.decl);
    expect(FDTD_SHADER_MODULE_DECL).toEqual(extraction.moduleDecl);
    expect(FDTD_SHADER_USAGE).toEqual(extraction.usage);
  });

  it("checked-in file is byte-identical to a fresh render", () => {
    const onDisk = readFileSync(resolve(here, "../fdtd-shaders.generated.ts"), "utf-8");
    const sha256 = createHash("sha256").update(extraction.rawSource).digest("hex");
    expect(onDisk, `generated file drifted; ${regenHint}`).toBe(
      renderGeneratedShadersModule(extraction, sha256),
    );
  });

  it("extraction is identical to the bench's generated shaders", () => {
    const bench = readFileSync(
      resolve(repoRoot, "webgpu-bench/build/solver_shaders.js"),
      "utf-8",
    );
    for (const [key] of FDTD_SHADER_MODULES) {
      const m = new RegExp(`\\n  ${key}: ("(?:[^"\\\\]|\\\\.)*"),`).exec(bench);
      expect(m, `bench solver_shaders.js missing module ${key}`).not.toBeNull();
      expect(JSON.parse((m as RegExpExecArray)[1] as string)).toBe(FDTD_SHADERS[key]);
    }
    const benchDecl = JSON.parse(/const SOLVER_DECL = (\{.*\});/.exec(bench)?.[1] ?? "null");
    const benchUsage = JSON.parse(/const SOLVER_USAGE = (\{.*\});/.exec(bench)?.[1] ?? "null");
    // The bench decl predates the driver's `group` field; compare the
    // shared binding/kind/access shape (group itself is pinned by the
    // extraction-vs-generated checks above).
    const declWithoutGroup = Object.fromEntries(
      Object.entries(FDTD_SHADER_DECL).map(([name, d]) => [
        name,
        { binding: d.binding, kind: d.kind, rw: d.rw },
      ]),
    );
    expect(benchDecl).toEqual(declWithoutGroup);
    expect(benchUsage).toEqual(FDTD_SHADER_USAGE);
  });
});
