/**
 * WGSL extraction from the Rust source of truth (`wasm/fdtd/src/gpu.rs`).
 *
 * This is a faithful port of `webgpu-bench/build/gen_shaders.py`, the
 * extraction the WebGPU bench has run at ~1,000 Mcell/s: pull the six
 * `SHADER_*` WGSL modules out of gpu.rs, renumber `@group` by binding
 * class (fields/params -> 0, materials/pec -> 1, cpml -> 2, misc -> 3)
 * so each entry point stays within WebGPU's storage-buffer-per-stage
 * limits, rewrite the PEC mask kernels as grid-stride loops (a flat
 * dispatch over a big component array exceeds the 65535
 * workgroups-per-dimension cap), and compute per-entry-point binding
 * usage for minimal bind-group layouts.
 *
 * One Rust source of truth; TS only drives. The output is checked in as
 * `fdtd-shaders.generated.ts` (like the checked-in WASM artifacts under
 * `public/wasm/`) and regenerated with `npm run gen:shaders`. The
 * freshness test (`__tests__/fdtd-shaders-freshness.test.ts`) re-runs
 * this extraction against gpu.rs and fails if the checked-in module
 * has drifted, so the UI shaders can never silently diverge from the
 * Rust kernels. Slice 3's WebGPU driver consumes the generated module;
 * nothing here touches the bench's JS geometry mirror (discarded for
 * the UI — Rust builds the buffers).
 *
 * Pure string functions only: no Node or DOM APIs, so the same module
 * runs in the gen script, the vitest freshness test, and (if ever
 * needed) the browser.
 */

/** The five WGSL modules in gpu.rs, keyed as the bench keys them. */
export const FDTD_SHADER_MODULES = [
  ["h", "SHADER_H"],
  ["e", "SHADER_E"],
  ["cpml", "SHADER_CPML"],
  ["damp", "SHADER_DAMP"],
  ["misc", "SHADER_MISC"],
  ["ntff", "SHADER_NTFF"],
] as const;

export type FDTDShaderModuleKey = (typeof FDTD_SHADER_MODULES)[number][0];

/** One declared `@group(0) @binding(n) var<...>` in the WGSL. */
export interface FDTDShaderDecl {
  binding: number;
  /**
   * Bind group after renumbering (see BINDING_GROUP): the group the
   * declaration carries in the extracted WGSL, which is what the
   * WebGPU driver's layouts must use. gpu.rs itself declares group 0
   * for everything.
   */
  group: number;
  kind: string;
  rw: boolean;
}

export interface FDTDShaderExtraction {
  /** Module key -> WGSL source, group-renumbered, PEC-strided. */
  shaders: Record<FDTDShaderModuleKey, string>;
  /**
   * Declared variable name -> binding/kind/access, merged across
   * modules: binding/group/kind must agree everywhere, and `rw`
   * is the OR over modules (a buffer some module writes needs
   * read-write usage even if another module only reads it). For
   * buffer planning; bind-group layout access comes from
   * `moduleDecl`, because access is a per-module property — the
   * NTFF module reads the field buffers the update modules write,
   * and declaring them read_write there forced a full barrier
   * around its dispatch every step.
   */
  decl: Record<string, FDTDShaderDecl>;
  /** Module key -> declared variable name -> binding/kind/access
   * as that module declares it. Layouts derive from this. */
  moduleDecl: Record<FDTDShaderModuleKey, Record<string, FDTDShaderDecl>>;
  /** Module key -> entry point -> sorted declared-variable names it uses. */
  usage: Record<FDTDShaderModuleKey, Record<string, string[]>>;
  /**
   * The raw shader consts as they appear in gpu.rs, concatenated.
   * Hash this to detect any WGSL change in the Rust source, including
   * one that a transform might mask.
   */
  rawSource: string;
}

/**
 * Binding -> bind group, by class. Mirrors gen_shaders.py exactly;
 * a binding gpu.rs gains that is not listed here fails extraction
 * loudly rather than silently landing in group 0.
 */
const BINDING_GROUP: Readonly<Record<number, number>> = (() => {
  const group: Record<number, number> = {};
  for (const b of [0, 2, 3, 4, 5, 6, 7]) group[b] = 0; // fields/params
  for (let b = 8; b < 17; b++) group[b] = 1; // materials/pec
  for (const b of [1, 17, 18]) group[b] = 2; // cpml
  for (const b of [19, 20, 21]) group[b] = 3; // misc
  group[28] = 3; // tangential-damping factor buffer (SHADER_DAMP)
  for (const b of [29, 30, 31]) group[b] = 3; // graded z-mesh: dzc/idzc/idzn
  for (const b of [32, 33, 34, 35, 36, 37]) group[b] = 3; // graded x/y-mesh
  for (const b of [38, 39, 40, 41]) group[b] = 3; // port-field probe indices
  for (const b of [42, 43, 44]) group[b] = 3; // NTFF table/accumulator/params (slice 6)
  return group;
})();

/** Entry points whose binding usage the driver needs layouts for. */
const ENTRY_POINTS = new Set([
  "update_hx", "update_hy", "update_hz",
  "update_ex", "update_ey", "update_ez",
  "cpml_e_x", "cpml_e_y", "cpml_e_z",
  "cpml_h_x", "cpml_h_y", "cpml_h_z",
  "damp_ex", "damp_ey", "damp_ez",
  "damp_hx", "damp_hy", "damp_hz",
  "wire_update", "wire_deposit",
  "pec_ex", "pec_ey", "pec_ez",
  "source_step",
  "ntff_accumulate",
]);

function extractConst(src: string, name: string): string {
  const m = new RegExp(`const ${name}: &str = r#"(.*?)"#;`, "s").exec(src);
  if (!m?.[1]) throw new Error(`gpu.rs: WGSL const ${name} not found`);
  return m[1];
}

function renumberGroups(wgsl: string): string {
  return wgsl.replace(/@group\(0\) @binding\((\d+)\)/g, (_whole, digits: string) => {
    const binding = Number(digits);
    const group = BINDING_GROUP[binding];
    if (group === undefined) {
      throw new Error(
        `gpu.rs WGSL uses @binding(${binding}), which has no bind-group class; ` +
          `classify it in fdtd-shader-extract.ts (and webgpu-bench/build/gen_shaders.py)`,
      );
    }
    return `@group(${group}) @binding(${binding})`;
  });
}

function parseDecls(src: string): Record<string, FDTDShaderDecl> {
  const decl: Record<string, FDTDShaderDecl> = {};
  const re = /@group\(\d+\) @binding\((\d+)\) var<(\w+)(?:,\s*(\w+))?> (\w+):/g;
  for (const m of src.matchAll(re)) {
    const binding = Number(m[1]);
    const group = BINDING_GROUP[binding];
    if (group === undefined) {
      throw new Error(
        `gpu.rs WGSL uses @binding(${binding}), which has no bind-group class; ` +
          `classify it in fdtd-shader-extract.ts (and webgpu-bench/build/gen_shaders.py)`,
      );
    }
    const entry = {
      binding,
      group,
      kind: m[2] as string,
      rw: m[3] === "read_write",
    };
    const prev = decl[m[4] as string];
    if (
      prev &&
      (prev.binding !== entry.binding ||
        prev.group !== entry.group ||
        prev.kind !== entry.kind ||
        prev.rw !== entry.rw)
    ) {
      // Within one module a variable must be declared identically
      // every time. Across modules only the access mode may differ
      // (see moduleDecl) — that check lives in the merge below.
      throw new Error(
        `gpu.rs WGSL variable ${m[4]} redeclared inconsistently ` +
          `(${JSON.stringify(prev)} vs ${JSON.stringify(entry)})`,
      );
    }
    decl[m[4] as string] = entry;
  }
  return decl;
}

/** Function name -> body text (braces included) for every fn in a module. */
function fnBodies(wgsl: string): Map<string, string> {
  const out = new Map<string, string>();
  for (const m of wgsl.matchAll(/fn (\w+)\s*\(/g)) {
    const open = wgsl.indexOf("{", m.index + m[0].length);
    let depth = 0;
    let j = open;
    for (;;) {
      const c = wgsl[j];
      if (c === "{") depth++;
      else if (c === "}") {
        depth--;
        if (depth === 0) break;
      }
      j++;
    }
    out.set(m[1] as string, wgsl.slice(open, j + 1));
  }
  return out;
}

function moduleUsage(
  wgsl: string,
  decl: Record<string, FDTDShaderDecl>,
): Record<string, string[]> {
  const bodies = fnBodies(wgsl);
  const result: Record<string, string[]> = {};
  for (const entry of bodies.keys()) {
    const isCompute = new RegExp(`@compute[^}]*fn ${entry}`).test(wgsl);
    if (!isCompute && !ENTRY_POINTS.has(entry)) continue;
    const seen = new Set<string>();
    const stack = [entry];
    const used = new Set<string>();
    while (stack.length > 0) {
      const f = stack.pop() as string;
      if (seen.has(f) || !bodies.has(f)) continue;
      seen.add(f);
      for (const tok of (bodies.get(f) as string).matchAll(/[A-Za-z_][A-Za-z0-9_]*/g)) {
        if (tok[0] in decl) used.add(tok[0]);
        if (bodies.has(tok[0]) && tok[0] !== f) stack.push(tok[0]);
      }
    }
    result[entry] = [...used].sort();
  }
  return result;
}

/**
 * Rewrite the three PEC mask kernels as grid-stride loops over a capped
 * dispatch; semantics identical (each set element visited once). Fails
 * loudly if a kernel body no longer matches the expected shape, so a
 * gpu.rs edit cannot silently drop the transform.
 */
function pecStride(wgsl: string): string {
  let out = wgsl;
  for (const [comp, mask] of [["ex", "pec_x"], ["ey", "pec_y"], ["ez", "pec_z"]] as const) {
    const pat = new RegExp(
      `fn pec_${comp}\\(@builtin\\(global_invocation_id\\) gid: vec3<u32>\\) \\{\\n` +
        `    let n = gid\\.x;\\n` +
        `    if \\(n >= arrayLength\\(&${comp}\\)\\) \\{ return; \\}\\n` +
        `    if \\(${mask}\\[n\\] != 0u\\) \\{ ${comp}\\[n\\] = 0\\.0; \\}\\n\\}`,
    );
    const rep =
      `fn pec_${comp}(@builtin(global_invocation_id) gid: vec3<u32>) {\n` +
      `    let total = arrayLength(&${comp});\n` +
      `    for (var n = gid.x; n < total; n += 16776960u) {\n` +
      `        if (${mask}[n] != 0u) { ${comp}[n] = 0.0; }\n` +
      `    }\n}`;
    if (!pat.test(out)) {
      throw new Error(`pec_${comp} body not found for stride transform`);
    }
    out = out.replace(pat, rep);
  }
  return out;
}

/** Extract and transform all WGSL from gpu.rs source text. */
export function extractFDTDShaders(gpuRsSource: string): FDTDShaderExtraction {
  const shaders = {} as Record<FDTDShaderModuleKey, string>;
  const usage = {} as Record<FDTDShaderModuleKey, Record<string, string[]>>;
  const moduleDecl = {} as Record<
    FDTDShaderModuleKey,
    Record<string, FDTDShaderDecl>
  >;
  const decl: Record<string, FDTDShaderDecl> = {};
  const rawParts: string[] = [];
  for (const [key, constName] of FDTD_SHADER_MODULES) {
    const raw = extractConst(gpuRsSource, constName);
    rawParts.push(`${constName}\n${raw}`);
    shaders[key] = renumberGroups(raw);
    const own = parseDecls(raw);
    moduleDecl[key] = own;
    usage[key] = moduleUsage(raw, own);
    // Merge into the global table: binding/group/kind must agree
    // across modules; access merges by OR (buffer planning needs
    // to know if ANY module writes the buffer). Per-module access
    // for layouts stays in moduleDecl.
    for (const [name, entry] of Object.entries(own)) {
      const prev = decl[name];
      if (
        prev &&
        (prev.binding !== entry.binding ||
          prev.group !== entry.group ||
          prev.kind !== entry.kind)
      ) {
        throw new Error(
          `gpu.rs WGSL variable ${name} redeclared inconsistently across modules ` +
            `(${JSON.stringify(prev)} vs ${JSON.stringify(entry)} in ${key})`,
        );
      }
      decl[name] = prev ? { ...prev, rw: prev.rw || entry.rw } : entry;
    }
  }
  shaders.misc = pecStride(shaders.misc);
  return { shaders, decl, moduleDecl, usage, rawSource: rawParts.join("\n") };
}

function sortedRecord<V>(record: Record<string, V>): Record<string, V> {
  const out: Record<string, V> = {};
  for (const key of Object.keys(record).sort()) out[key] = record[key] as V;
  return out;
}

/**
 * Render the checked-in generated module. Deterministic: sorted keys,
 * JSON-escaped WGSL. `sourceSha256` is the hex SHA-256 of
 * `extraction.rawSource`, computed by the caller (Node crypto lives
 * outside this pure module).
 */
export function renderGeneratedShadersModule(
  extraction: FDTDShaderExtraction,
  sourceSha256: string,
): string {
  const decl = sortedRecord(extraction.decl);
  const moduleDecl: Record<string, Record<string, FDTDShaderDecl>> = {};
  const usage: Record<string, Record<string, string[]>> = {};
  for (const [key] of FDTD_SHADER_MODULES) {
    moduleDecl[key] = sortedRecord(extraction.moduleDecl[key]);
    usage[key] = sortedRecord(extraction.usage[key]);
  }
  const lines: string[] = [
    "/**",
    " * AUTO-GENERATED from wasm/fdtd/src/gpu.rs — do not edit by hand.",
    " * Regenerate with `npm run gen:shaders` (frontend/scripts/gen-fdtd-shaders.mjs).",
    " * The freshness test (__tests__/fdtd-shaders-freshness.test.ts) fails",
    " * if this file drifts from the Rust WGSL source of truth.",
    " */",
    'import type { FDTDShaderDecl, FDTDShaderModuleKey } from "./fdtd-shader-extract";',
    "",
    "/** SHA-256 of the raw SHADER_* consts in gpu.rs at generation time. */",
    `export const FDTD_SHADERS_SOURCE_SHA256 = ${JSON.stringify(sourceSha256)};`,
    "",
    "/** WGSL modules, bind groups renumbered by class, PEC kernels grid-strided. */",
    "export const FDTD_SHADERS: Record<FDTDShaderModuleKey, string> = {",
  ];
  for (const [key] of FDTD_SHADER_MODULES) {
    lines.push(`  ${key}: ${JSON.stringify(extraction.shaders[key])},`);
  }
  lines.push(
    "};",
    "",
    "/** Declared WGSL variables: name -> binding/group/kind/access,",
    " * merged across modules (access = OR). Buffer planning only. */",
    `export const FDTD_SHADER_DECL: Record<string, FDTDShaderDecl> = ${JSON.stringify(decl)};`,
    "",
    "/** Per-module declarations: module -> name -> binding/group/kind/access",
    " * as that module declares it. Bind-group layouts derive from this,",
    " * so a module that only reads a buffer binds it read-only. */",
    `export const FDTD_SHADER_MODULE_DECL: Record<FDTDShaderModuleKey, Record<string, FDTDShaderDecl>> = ${JSON.stringify(moduleDecl)};`,
    "",
    "/** Per-entry-point declared-variable usage, for minimal bind-group layouts. */",
    `export const FDTD_SHADER_USAGE: Record<FDTDShaderModuleKey, Record<string, string[]>> = ${JSON.stringify(usage)};`,
    "",
  );
  return lines.join("\n");
}
