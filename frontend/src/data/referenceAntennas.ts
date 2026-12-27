/**
 * Reference-antennas catalog — the data behind the Reference Antennas page.
 *
 * SOURCE OF TRUTH: ~/workspace/your_files/reference-antennas/
 * reference-antennas-report.html (report v2, 1 Nov 2026) and its source
 * ~/workspace/reference-antennas-build/report-v2-src.html. The two files'
 * text is identical; the delivered file only adds embedded renders.
 *
 * The report's 14 numbered antennas are `kind: "numbered"`. Four further
 * cards are `kind: "additional"` — items the campaign tracks but the
 * report explicitly excludes from its 14 (the 908 MHz own design, the
 * 5.8 GHz DGS freeze, the 900 MHz circular RFID lead, and the secondary
 * Rana mention). Each additional card says so on its face.
 *
 * RULES enforced by the catalog test:
 * - An expected value appears ONLY where the report actually states it.
 *   A bar may exist without a literature expected value (e.g. Snyder's
 *   S11 bar); the verdict math handles that.
 * - A modeled entry's DSL builds ModelIR without error and its sweep band
 *   contains its expected f0.
 * - A gap/pending entry has NO dslSource and a non-empty list of what is
 *   missing. Nothing is fabricated to fill a gap.
 * - Report inconsistencies are preserved in notes, not resolved here:
 *   Snyder measured BW 62–63 MHz (§1) vs 72 MHz (summary table); circular
 *   "2 flagged items" (summary) vs 3 listed in §6; Yagi 1.06 mm diameter
 *   vs the global "frozen wires are 1.0 mm" picture note.
 * Post-v2 update (2026-11-01 evening): monopole, circular, and dgs-58
 * carry standing campaign results newer than report v2; see their
 * standingResult fields. The dgs-58 freeze has landed, so that card
 * is modeled now, not pending.
 */

import type { ReferenceBars, ReferenceExpected } from "../utils/referenceResults";
import SNYDER_SRC from "../dsl/examples/snyder_coax.js?raw";
import PATCH908_SRC from "../dsl/examples/patch_908_directional.js?raw";
import ANSOF_SRC from "../dsl/examples/ansof_probe_patch.js?raw";
import DIPOLE_SRC from "../dsl/examples/dipole_fat_bar.js?raw";
import DGS58_SRC from "../dsl/examples/dgs58_patch.js?raw";

export interface ReferenceMeshOption {
  id: string;
  label: string;
  meshSizeM: number;
  steps: number;
  /**
   * DSL parameter overrides for this mesh preset (merged over schema
   * defaults and the card's dslParams). Quick presets use this to coarsen
   * the substrate xy hint together with meshSizeM.
   */
  dslParams?: Record<string, number>;
  /**
   * Grade pure-air mesh intervals away from the geometry. Quick presets
   * are browser-sized (≤ ~200k tets, 2026-12-17): uniform air at the
   * substrate resolution meshed the Snyder card to 1,123,584 tets and
   * trapped the solver on allocation failure.
   */
  airGrading?: boolean;
  /**
   * Phone preset: deliberately coarse + few points so a phone finishes
   * well inside a screen timeout (2026-12-26). Rough, not
   * literature-grade; auto-selected as the default on phones.
   */
  rough?: boolean;
  /** Optional looser Krylov tolerance for this preset (phone speed). */
  krylovTolerance?: number;
}

export interface ReferenceSweepBand {
  startMhz: number;
  stopMhz: number;
}

export interface ReferenceGap {
  /** Primary, result-changing dimensions or decisions that are missing. */
  missing: string[];
}

export interface ReferenceAntenna {
  id: string;
  title: string;
  /** Paper, author, year, or "textbook/analytical" provenance. */
  source: string;
  /** "numbered" = one of the report's 14; "additional" = tracked extra. */
  kind: "numbered" | "additional";
  status: "modeled" | "gap" | "pending";
  /** Bundled DSL source (?raw import). Absent for gap/pending entries. */
  dslSource?: string;
  /** Non-default DSL parameter values for the model. */
  dslParams?: Record<string, number>;
  /** Optional card-level parameter selector (dipole length). */
  paramSelect?: {
    key: string;
    label: string;
    options: { value: number; label: string }[];
  };
  expected: ReferenceExpected;
  bars: ReferenceBars;
  /** Stated modeling decisions and assumptions, plainly worded. */
  assumptions: string[];
  /** Standing results, caveats, and preserved inconsistencies. */
  notes: string[];
  gap?: ReferenceGap;
  /**
   * When set, the card shows this flag INSTEAD of a pass/fail chip: the
   * reference itself is uncertain, or a verdict already stands and this
   * page must not re-litigate it. Deltas are still shown.
   */
  uncertaintyNote?: string;
  /** Campaign result that already stands for this antenna, if any. */
  standingResult?: string;
  /** Quick-sweep band (modeled entries only). */
  sweepBand?: ReferenceSweepBand;
  /** Mesh presets: Quick first (desktop default), Phone second (phone default), Fine last. */
  meshOptions?: ReferenceMeshOption[];
}

const PATCH_BARS: ReferenceBars = {
  f0TolerancePct: 0.03,
  rinRangeOhms: [25, 75],
  s11MaxDb: -12,
  bandwidthRangeMhz: [72, 95],
};

export const REFERENCE_ANTENNAS: ReferenceAntenna[] = [
  {
    id: "snyder",
    title: "Snyder 2.44 GHz patch",
    source: "Snyder, Cal Poly SLO senior project (2010)",
    kind: "numbered",
    status: "modeled",
    dslSource: SNYDER_SRC,
    expected: { f0Mhz: 2437, bandwidthMhz: 54, rinOhms: 50 },
    bars: PATCH_BARS,
    assumptions: [
      "No geometry was tuned to hit its target.",
      "FEM feed is the solver's shared coax model (1.3 mm square pin + PTFE/frame); the report does not state Snyder's original probe diameter or shape.",
      "Substrate lateral size comes from the ground size in a figure caption (101.6 × 101.6 mm), not from a stated substrate dimension.",
      "62-mil (1.575 mm) FR-4, εr 4.4.",
    ],
    notes: [
      "HFSS reference: 2.437 GHz, 50 Ω match, 54 MHz bandwidth. Fabricated board: 2.4406 GHz; its S11 depth is NOT a valid target (probe-hole drilling error).",
      "Measured bandwidth is 62–63 MHz in §1 but 72 MHz in the summary table — preserved, not resolved.",
      "No literature S11 depth is published; the S11 row is judged by the patch-class bar (−12 dB) alone.",
      "Campaign FEM (Task 2 pass): 2406.53 MHz (−1.25%), Rin 40.28 Ω, S11min −23.56 dB, bandwidth 51.32 MHz. Campaign FDTD (production keep-out N=24): 2395.5 MHz (−1.70%), Rin 38.45 Ω, S11min −21.21 dB, bandwidth ~50 MHz.",
      "Air-side-z 1.25 refinement is RAM-blocked (~10.4 GB estimated vs ~10.27 GB on Anvil).",
      "Browser Quick mesh (2.5 mm with graded air/board margins, 192,372 tets; re-graded 2026-12-17): S11 dip 2275 MHz (−6.7% vs HFSS; X=0 crossing 2292 MHz), Rin 39.6 Ω at the dip, S11min −14.74 dB, −10 dB bandwidth 44.6 MHz. Coarse-mesh f0 reads low against the Task 2 anchor; Rin/S11/BW are in family. Quick previously meshed uniform air to 1,123,584 tets and trapped the browser solver on allocation failure.",
      "Phone preset (10 mm air mesh, substrate xy hint kept at 2.5 mm, graded air, 92,400 tets, 5 points, Krylov tol 1e-5; measured 2026-12-26 in Node, classic single-thread WASM): coarsening the substrate xy hint to 3.5 mm or more, or the air mesh to 20 mm, collapses Zin to single digits with no dip in band, so 10 mm/2.5 mm is the coarsest recognizable-dip mesh found. 5-point sweep dip at the 2250 MHz band edge, S11 −14.2 dB, Zin 38.8+j13.5 Ω (Quick dip 2275 MHz, −14.7 dB, Rin 39.6 Ω); 249 s single-thread in Node vs ~79 s for one Quick point at the same tolerance. Rough only.",
    ],
    sweepBand: { startMhz: 2250, stopMhz: 2550 },
    meshOptions: [
      { id: "quick", label: "Quick (2.5 mm)", meshSizeM: 0.0025, steps: 13, airGrading: true },
      { id: "phone", label: "Phone (fast, rough, 10 mm)", meshSizeM: 0.01, steps: 5, airGrading: true, rough: true, krylovTolerance: 1e-5 },
      { id: "fine", label: "Fine (1.25 mm)", meshSizeM: 0.00125, steps: 25 },
    ],
  },
  {
    id: "ansof",
    title: "AN-SOF probe-fed patch",
    source: "AN-SOF knowledge base, “Rectangular Microstrip Patch Antennas” (no author/year printed)",
    kind: "numbered",
    status: "modeled",
    dslSource: ANSOF_SRC,
    expected: { f0Mhz: 2400, rinOhms: 44, directivityDbi: 2.3 },
    bars: { f0TolerancePct: 0.03, rinRangeOhms: [25, 75], s11MaxDb: -12 },
    assumptions: [
      "Geometry and targets were frozen before the first solve (blind test).",
      "Feed-model difference, stated not hidden: this model uses the shared coax port (1.3 mm square pin + PTFE/frame); AN-SOF's literature feed is a bare 0.5 mm round probe wire.",
      "Target Zin 44+j5 Ω is for the FINITE model. The quoted 7.9 dBi belongs to the infinite-substrate model; finite directivity is ~2.3 dBi.",
      "Finite 100 × 100 mm lossless substrate (tanδ 0), εr 4.4, h 1.6 mm.",
    ],
    notes: [
      "Patch 30 (x) × 38 (y) mm; probe 6.8 mm from the −x edge (centre x = −8.2 mm).",
      "No literature S11 depth or bandwidth is published for this antenna.",
      "Browser Quick mesh (2.5 mm with graded air/board margins, 197,064 tets) is sized to run in the browser; the standing verdict above is unchanged.",
    ],
    uncertaintyNote:
      "Standing result: triple miss after the full refinement ladder (combined L4 + air-z 2.5: 2227.1 MHz, ~97 Ω, ~−9.9 dB). New runs show deltas only — this page does not re-litigate that verdict.",
    standingResult:
      "AN-SOF triple miss stands: 2227.1 MHz (−7.2% vs 2.400 GHz), ~97 Ω, ~−9.9 dB. The ±3% band edge is 2328 MHz; stacking more z/air-z refinement cannot close the ~101 MHz gap (combined step only +4.0 MHz over L4 alone).",
    sweepBand: { startMhz: 2150, stopMhz: 2500 },
    meshOptions: [
      { id: "quick", label: "Quick (2.5 mm)", meshSizeM: 0.0025, steps: 15, airGrading: true },
      { id: "phone", label: "Phone (fast, rough, 10 mm)", meshSizeM: 0.01, steps: 5, airGrading: true, rough: true, krylovTolerance: 1e-5 },
      { id: "fine", label: "Fine (1.25 mm)", meshSizeM: 0.00125, steps: 29 },
    ],
  },
  {
    id: "efs",
    title: "openEMS tutorial patch (“efs” oracle)",
    source: "openEMS tutorial, reproduced deterministically (oracle: ~/workspace/efs-oracle/PATCH_REFERENCE.md)",
    kind: "numbered",
    status: "gap",
    expected: { f0Mhz: 2430, s11Db: -24.9, rinOhms: 45.45, directivityDbi: 6.92 },
    bars: {},
    assumptions: [
      "The oracle is an exact-replica target: undriven cavity ringdown of the same geometry.",
    ],
    notes: [
      "Fixture: patch 32 (x) × 40 (y) mm PEC at z = 1.524 mm; substrate 60 × 60 × 1.524 mm, εr 3.38; 50 Ω lumped port at (−6, 0) mm.",
      "−10 dB band 2.415–2.450 GHz (35 MHz by arithmetic, not printed as a single number).",
      "Report verdict is SPLIT: ringdown 2.449 GHz (+0.8%, fields right) vs driven port near-short at 2.430 GHz (terminal reading wrong, even after the span-8 fix).",
      "Ruled out: the whole source-law family, narrow anti-resonance, the scatterer theory. Surviving suspect: driven substrate bulk-mode coupling. The next discriminator is the user's call and has not run.",
    ],
    gap: {
      missing: [
        "Lumped-port span/geometry (only the point location and 50 Ω are stated).",
        "Patch and ground metal thickness.",
        "Whether substrate and ground are coextensive beyond the shared 60 × 60 mm caption.",
      ],
    },
  },
  {
    id: "dipole",
    title: "Half-wave dipole, free space (fat square-bar fixture, as run)",
    source: "Textbook/analytical (no paper cited in the report)",
    kind: "numbered",
    status: "modeled",
    dslSource: DIPOLE_SRC,
    paramSelect: {
      key: "totalLengthMm",
      label: "Bar length",
      options: [
        { value: 60, label: "60 mm (arms 29 mm)" },
        { value: 55.6, label: "55.6 mm (arms 26.8 mm)" },
      ],
    },
    expected: { f0Mhz: 2400, rinOhms: 70, directivityDbi: 2.15 },
    bars: {},
    assumptions: [
      "This card models the fixture actually run, NOT the frozen thin-wire spec: the mesher has no cylinders, so the build uses 2 × 2 mm square bars with a real 2 mm air gap and a lumped gap port.",
      "Fat-bar shortening is expected physics, not a solver miss: a fat bar resonates shorter than a thin wire.",
      "The 2 mm gap belongs to the square-bar fixture, not to the thin-wire spec.",
      "30 mm radiation padding, 4 mm mesh (campaign fixture).",
    ],
    notes: [
      "Thin-wire analytical reference: total λ/2 = 62.46 mm at 2.400 GHz, resonant ≈ 0.48λ = 59.96 mm; Zin(λ/2) ≈ 73+j42.5 Ω, ≈ 70 Ω real at resonance, directivity 2.15 dBi.",
      "Fat-bar results: 60 mm bar crosses X = 0 at ≈ 2222 MHz (0.445λ), Rin ≈ 76.3 Ω, S11 ≈ −13.6 dB; 55.6 mm bar at ≈ 2373 MHz, Rin ≈ 74.9 Ω, S11 ≈ −14.0 dB. Length scaling held to 1.1%.",
      "The naive “60 mm bar resonates at 2.4 GHz” target fails (−7.4%) only because 60 mm is the thin-wire length — a spec error, explicitly disowned in the report. No formal pass bar is printed for the dipole, so this card shows deltas and no chip.",
      "Far-field gain (~2.8 dBi at the crossings) stays caveated: computed efficiency is 1.04–1.15 (>1), the known first-order Silver–Müller boundary artifact. The impedance verdict does not depend on it.",
      "Thin-wire spec NOT YET TESTED: a 1 × 1 mm-bar build is still needed, and its feed gap width is not stated in the report.",
    ],
    sweepBand: { startMhz: 2000, stopMhz: 2550 },
    meshOptions: [
      { id: "quick", label: "Quick (4 mm)", meshSizeM: 0.004, steps: 12 },
      { id: "phone", label: "Phone (fast, rough, 5 mm)", meshSizeM: 0.005, steps: 5, airGrading: true, rough: true, krylovTolerance: 1e-5 },
      { id: "fine", label: "Fine (2 mm)", meshSizeM: 0.002, steps: 23 },
    ],
  },
  {
    id: "monopole",
    title: "Quarter-wave monopole over ground plane",
    source: "Textbook/analytical, infinite ground (no paper cited in the report)",
    kind: "numbered",
    status: "gap",
    expected: { f0Mhz: 2400, rinOhms: 36.5, directivityDbi: 5.15 },
    bars: {},
    assumptions: [
      "Finite 250 × 250 mm (2λ) square PEC ground is a freeze ASSUMPTION — theory assumes an infinite plane.",
      "Feed is the existing coax port's home case, reused verbatim (centre conductor to the wire, shield to ground).",
    ],
    notes: [
      "Textbook targets (infinite ground): Zin(λ/4) ≈ 36.5+j21.25 Ω; ≈ 36.5 Ω real at resonance; directivity 3.28 = 5.15 dBi; pattern is the upper hemisphere of the dipole pattern.",
      "No S11 depth or bandwidth is published for this antenna.",
      "Pass bar NOT settled: a widened bar (e.g. Rin 25–60 Ω, f0 within ±3%) is proposed in the report only as an example, or a finite-ground openEMS/NEC cross-check — neither is frozen, so this card carries no bars.",
      "Supersedes the report-time queue note: the Anvil split verdict below is now the standing result (bracketed, not extrapolated).",
      "No DSL model yet, so this card's Run stays disabled; the standing result is the Anvil campaign result, not a browser run.",
    ],
    standingResult:
      "Campaign FEM (Anvil, split verdict): bracketed crossing 2147.3 MHz, Rin ~31.8 Ω, S11 ~−13.05 dB — frequency −6.6% vs ~2.30 GHz; impedance inside the proposed (not frozen) 25–60 Ω bar. Points: 2100 MHz 28.03−j6.99 Ω, 2200 MHz 35.97+j7.79 Ω.",
    gap: {
      missing: [
        "Element diameter: frozen spec says 1.0 mm wire, but the run plan says “extend the pin above ground as the element” (1.3 mm square pin) — the report does not reconcile the two.",
        "First-build length: λ/4 = 31.23 mm vs resonant ≈ 0.24λ = 29.98 mm — no run-length choice is stated.",
        "Ground thickness.",
        "Feasibility estimate (~1.6M DOF, ~4 GB, ~20 min/point) was computed for a 100 × 100 mm ground and must be re-estimated for the frozen 250 × 250 mm ground before launch.",
      ],
    },
  },
  {
    id: "circular",
    title: "Circular microstrip patch",
    source: "Mohammed & Al Taan, “Design and Construction of a Circular Microstrip Patch Antenna for Bluetooth Band Applications”, Int. J. Latest Eng. Mgmt. Res. 7(10), Oct 2022",
    kind: "numbered",
    status: "gap",
    expected: { f0Mhz: 2405.6, s11Db: -29.3, bandwidthMhz: 100, directivityDbi: 6.2 },
    bars: { f0TolerancePct: 0.03, s11MaxDb: -12 },
    assumptions: [
      "Frozen geometry is the paper's CST-optimized / fabricated dimensions, NOT its first-calculated ones.",
      "FR-4 εr 4.3, h 1.5 mm, tanδ 0.025; radius a = 17.78 mm (effective ae = 17.68 mm); feed point 5.85 mm from centre.",
      "Feed-mapping DECISION, not the paper's feed: the paper feeds with an inset microstrip line (width 2.94 mm, inset cut 1.47 mm); the solvers map this to a coax probe at 5.85 mm, to be reported with any result.",
    ],
    notes: [
      "Measured: f0 2.4056 GHz, S11min −29.323 dB, BW 100 MHz. Simulated (CST): f0 2.400 GHz, S11 −29.82 dB, BW 78 MHz, directivity 6.2 dB (printed “dB”), efficiency 0.976.",
      "Blind-test bar: f0 within 2333.4–2477.8 MHz (±3% of measured); S11min ≤ −12 dB; bandwidth vs both 100 MHz (measured) and 78 MHz (simulated) — no single bandwidth range is stated, so no bandwidth bar is encoded.",
      "Zin at resonance is NOT published; “≈ 50 Ω by match” is INFERRED from the S11 depth, not a published Zin.",
      "The summary table says “2 flagged items” while §6 lists three — preserved, not resolved.",
      "Known modeling path once the flags close: the report's run plan uses a staircase of sheetRect strips (edges snapped to grid planes, mandatory, else slots in the PEC) plus a strip-resolution convergence check. That construction is not built or validated here.",
      "No DSL model yet (no circle primitive), so this card's Run stays disabled; the standing result is the Anvil campaign result, not a browser run.",
    ],
    standingResult:
      "60 mm ground: crossing ~2242.7 MHz, Rin ~33.2 Ω, S11 ~−13.9 dB vs 2243.2 MHz for the 50 mm ground — a −0.5 MHz difference, so ground size is immaterial and the ~−6.8% miss vs measured 2405.6 MHz is not a ground-size artifact. Points: 2150 MHz 9.29+j25.62 Ω, 2200 MHz 27.46+j27.72 Ω, 2250 MHz 34.18−j4.71 Ω.",
    gap: {
      missing: [
        "Ground/substrate lateral size: NOT stated in the paper text (figures only) — the 60 mm case has now been run and differs from the 50 mm case by only −0.5 MHz, so the size question no longer drives the verdict, but the paper still states no size.",
        "Metal thickness and microstrip feed-line length.",
        "A DSL circle primitive: the DSL has box and sheetRect only, so a true disc cannot be expressed as a single model (see the staircase-strip note).",
      ],
    },
  },
  {
    id: "yagi",
    title: "Yagi-Uda, NBS Technical Note 688",
    source: "Viezbicke, NBS TN 688 (Dec 1976), via Balanis Table 10.6 — frozen 0.8λ-boom design",
    kind: "numbered",
    status: "gap",
    expected: { directivityDbi: 11.35 },
    bars: {},
    assumptions: [
      "Headline metric is far-field directivity; the coax_ams CLI does not print the far-field blob the solver computes, so this is an FDTD candidate.",
      "Wire builds must use fat cylinders (frozen diameters) or planar strip equivalents, recorded at build — otherwise a wire-meshing artifact will be misread as a solver physics miss.",
    ],
    notes: [
      "Frozen numbers: reflector 60.21 mm; driven 58.71 mm (convention, see gap); directors 53.46 / 52.96 / 53.46 mm; all spacings 24.98 mm; element diameter 1.06 mm; dielectric boom; total boom 99.93 mm.",
      "Published directivity 9.2 dBd = 11.35 dBi (Table 10.6, 0.8λ column). No tolerance is stated.",
      "Zin is NOT frozen — only a typical range 15–70 Ω without matching. F/B is NOT in Table 10.6. No f0, S11, or bandwidth single values are stated.",
      "Element diameter 1.06 mm vs the global picture note “frozen wires are 1.0 mm diameter” — preserved, not reconciled.",
    ],
    gap: {
      missing: [
        "Driven-element length is NOT in Table 10.6 (parasitics only) — the freeze substitutes the convention l2 = 0.47λ = 58.71 mm, to be replaced by the Fig. 10.25 curve (B) value if extracted.",
        "Matching network: gamma/T-match, or folded dipole + 4:1 balun — must be recorded at build, currently unspecified.",
        "Boom cross-section and boom permittivity.",
      ],
    },
  },
  {
    id: "loop",
    title: "Full-wave loop (1λ circumference)",
    source: "Analytical/range target (no paper cited in the report)",
    kind: "numbered",
    status: "gap",
    expected: {},
    bars: {},
    assumptions: [
      "Explicitly a loose sanity check, not a tight bar: shape (circle/square/delta) moves Zin across the whole stated range.",
    ],
    notes: [
      "Representative geometry: circular loop, circumference 124.91 mm (radius 19.88 mm) at 2.400 GHz, 1.0 mm wire, single feed gap.",
      "Ranges only: Zin ~100–200 Ω depending on shape and feed position; gain ~2 dB over a dipole (~4.2 dBi class); pattern maximum broadside to the loop plane.",
      "No single f0, S11 depth, bandwidth, or directivity value is stated.",
    ],
    gap: {
      missing: [
        "Feed gap width and feed position around the loop (result-changing: they span the whole 100–200 Ω range).",
        "Wire material and loop-plane orientation.",
        "Any single published measured design with a complete geometry — none was frozen.",
      ],
    },
  },
  {
    id: "helix",
    title: "Axial-mode helical antenna, Kraus-style",
    source: "Kraus-style / Kraus targets (no year or paper title printed)",
    kind: "numbered",
    status: "gap",
    expected: { rinOhms: 140, directivityDbi: 15.74 },
    bars: {},
    assumptions: [
      "Kraus directivity is lossless — compare directivity to directivity, not to realized gain.",
    ],
    notes: [
      "Geometry: N = 10 turns, circumference 124.91 mm (diameter 39.76 mm), spacing 31.23 mm (pitch 14.0°), axial length 312.3 mm, circular ground Ø125 mm.",
      "Kraus: D = 15·N·(C/λ)²·(S/λ) = 37.5 = 15.74 dBi, HPBW ≈ 32.9°, axial ratio 1.05, Zin ≈ 140 Ω. No tolerance is stated.",
      "No S11 depth, bandwidth, or separate (lossy) gain value is stated.",
    ],
    gap: {
      missing: [
        "Wire diameter — absent entirely, and critical.",
        "Feed decision: a 140 Ω feed needs a λ/4 transformer decision (√(140×50) ≈ 84 Ω) or testing at the 140 Ω reference.",
        "Turn handedness/direction and ground thickness.",
      ],
    },
  },
  {
    id: "horn",
    title: "Pyramidal horn / standard-gain horn",
    source: "Optimum-gain design calculation (not a published measured horn; no paper cited)",
    kind: "numbered",
    status: "gap",
    expected: { gainDbi: 15 },
    bars: {},
    assumptions: [
      "Aperture efficiency eap ≈ 0.5 assumed in the aperture-area calculation.",
      "Electrically large at 2.4 GHz (aperture ≈ 2.5λ), mesh-heavy — an FDTD far-field test for later.",
    ],
    notes: [
      "Geometry: WR-340 feed (86.36 × 43.18 mm), optimum-gain aperture 310 × 253 mm, axial flare length 257 mm.",
      "Design gain 15 dBi is a design INPUT, not an independent test value. Independent checks are VSWR (< 1.5 typical) and pattern (HPBW ≈ 28° H / 35° E, estimates).",
      "No S11 depth in dB, bandwidth, Zin/Rin, or separate directivity value is stated.",
    ],
    gap: {
      missing: [
        "Which aperture side is E vs H (310 vs 253 assignment not labelled).",
        "Flare angles (derivable from feed/aperture/length but not printed).",
        "Waveguide length behind the flare, wall thickness, and feed probe/transition.",
        "Any calibrated measured horn — none was frozen (upgrade path: a commercial WR-340 standard-gain horn with a calibrated gain-vs-frequency table).",
      ],
    },
  },
  {
    id: "slot",
    title: "Slot antenna (Babinet ideal + published anchor)",
    source: "Babinet analytical ideal; plus a “quad-band” microstrip-fed slot anchor (no author/year/title printed)",
    kind: "numbered",
    status: "gap",
    expected: { rinOhms: 487, directivityDbi: 2.15 },
    bars: {},
    assumptions: [
      "The Babinet comparison is exact only for the infinite plane, zero thickness, no substrate — any finite plane or substrate shifts f0 and Zin and must be reported as a deviation from the ideal.",
      "The slot picture's finite 100 × 60 mm plate is a picture-only deviation, not a frozen build size.",
    ],
    notes: [
      "Babinet ideal: half-wave slot 62.46 × 6.25 mm; Zin = 377²/(4×73) ≈ 487 Ω; directivity 2.15 dBi; pattern = dipole pattern with E and H interchanged; polarization perpendicular to the slot's long axis.",
      "Published anchor: 32 × 28 × 1.6 mm, low band ≈ 2.4 GHz, BW 130 MHz, gain ~2.2 dBi. No exact f0, S11 depth, or Zin is stated for the anchor.",
    ],
    gap: {
      missing: [
        "Babinet exact build is impossible as specified (infinite, zero-thickness PEC plane required).",
        "Published anchor: its full figure is required first — feed position/method and layout are not stated.",
        "Finite-plate size and plate thickness for any real build.",
      ],
    },
  },
  {
    id: "logperiodic",
    title: "Log-periodic dipole array (Carrel)",
    source: "Carrel design, representative/computed (not a published measured table; no year/title printed)",
    kind: "numbered",
    status: "gap",
    expected: {},
    bars: {},
    assumptions: [
      "The freeze is a computed representative design, not a published measured table; wideband bars (flatness over a band) discriminate less than a single-frequency resonance.",
    ],
    notes: [
      "Geometry: τ = 0.9, σ = 0.05, band 2.0–3.0 GHz; elements 75.00 / 67.50 / 60.75 / 54.68 / 49.21 / 44.29 mm; spacings 7.50 / 6.75 / 6.08 / 5.47 / 4.92 mm; boom ≈ 30.7 mm; constant 1.0 mm wire.",
      "Ranges only: VSWR < 2 across the band, gain 6–8 dBi class, F/B ≈ 15 dB class. No single f0, S11 depth, Zin/Rin, or directivity point value is stated.",
    ],
    gap: {
      missing: [
        "Feed/boom construction (crossed boom, phasing, feed point) — the feed determines log-periodic behaviour and is unspecified.",
        "Boom cross-section/material and apex angle as a printed number.",
        "Carrel point directivity for this τ/σ pair — explicitly NOT extracted.",
      ],
    },
  },
  {
    id: "vivaldi",
    title: "Vivaldi / tapered-slot antenna",
    source: "Anchor: Appl. Sci. 2022, 12, 528, wide-beam element (authors not named in the report)",
    kind: "numbered",
    status: "gap",
    expected: {},
    bars: {},
    assumptions: [
      "A traveling-wave wideband antenna has no single f0 by design; the bar is band match plus gain/HPBW class.",
    ],
    notes: [
      "Published anchor (partial): 150 × 150 × 1.6 mm FR4 (εr 4.3), exponential slot from 2 mm to 50 mm.",
      "Anchor bar: S11 < −10 dB over 1.4–8 GHz after feed optimization, HPBW > 90° over 2.5–5 GHz, gain > 3.26 dBi. No single f0, Zin/Rin, S11 depth, or directivity is stated.",
    ],
    gap: {
      missing: [
        "Taper factor — did NOT survive text extraction.",
        "Feed dimensions and cavity dimensions — did NOT survive text extraction.",
        "tanδ, slot length / taper profile beyond the “2 mm to 50 mm” phrase, feed-line width/transition, cavity diameter/shape, metallization thickness.",
        "A blind freeze REQUIRES extracting the paper's Tables 1/3 from the PDF first.",
      ],
    },
  },
  {
    id: "pifa",
    title: "PIFA (planar inverted-F)",
    source: "No frozen published design (anchors named only descriptively: “dual-band healthcare PIFA; miniaturized printed IFA for IoT”)",
    kind: "numbered",
    status: "gap",
    expected: {},
    bars: {},
    assumptions: [
      "PIFA characteristics move strongly with ground-plane size — a ground-size difference would masquerade as a solver error, which is exactly what makes it a weak blind reference.",
    ],
    notes: [
      "Picture is REPRESENTATIVE ONLY (explicitly “no frozen geometry”): ground 60 × 40 mm, plate 30 × 20 mm at 6 mm height, shorting wall, feed probe.",
      "Canonical rules only: plate length + width ≈ λ/4; feed-to-short spacing sets the match.",
      "No f0, S11, bandwidth, Zin, gain, or directivity number is printed for either the representative picture or the published anchors.",
    ],
    gap: {
      missing: [
        "Any published design's plate/shorting/feed dimensions.",
        "Shorting-wall width/position, feed-probe position/diameter, feed-to-short spacing as a number.",
        "Plate orientation (which side is 30 vs 20 relative to the ground), whether the 6 mm height is air or a substrate, ground thickness, operating frequency/band.",
        "A full-figure retrieval must be done before any PIFA is frozen.",
      ],
    },
  },
  {
    id: "dgs-58",
    title: "5.8 GHz DGS patch (frozen baseline)",
    source: "Hasan & Rana, TELKOMNIKA 23(5), Oct 2025, pp. 1147–1154 (no-DGS baseline version)",
    kind: "additional",
    status: "modeled",
    dslSource: DGS58_SRC,
    expected: { f0Mhz: 5950, s11Db: -23, bandwidthMhz: 270, gainDbi: 3.95 },
    bars: { f0TolerancePct: 0.03, rinRangeOhms: [25, 75], s11MaxDb: -12 },
    assumptions: [
      "Frozen baseline (user-approved freeze, 2026-11-01): substrate 28 × 31.5 × 1.6 mm, FR-4 εr 4.3, tanδ 0.002 as published (flagged: 10× below typical FR-4, used as published to match the CST setup). Full 28 × 31.5 mm ground; patch 15.88 × 11.88 mm.",
      "Notch depth ASSUMED 2.5 mm — not published, stated openly. Fy = 4.44 mm is fixed from the figure, so the bottom gap derives to 1.94 mm and the pin stays fixed at −11.31 mm.",
      "Feed-mapping DECISION, not the paper's feed: the paper feeds with an inset microstrip line; the solvers map this to a coax probe at the feed point (same caveat class as AN-SOF/circular).",
      "Browser-replica layout assumptions (not from the paper): patch centered in x, notch centered on the feed edge, substrate centered at origin, feed axis along y with the board edge at y = −15.75 mm. If the campaign generator's layout differs, a browser Run may differ from the standing result.",
    ],
    notes: [
      "Baseline target is simulated only (CST), never fabricated: 5.95 GHz, S11 −23 dB, BW 270 MHz, gain 3.95 dBi. The paper's measured data (5.8 GHz, S11 −21 dB, gain 4.85 dBi) belongs to the DGS version, not this baseline.",
      "Standing Anvil result at depth 2.5 mm: crossing ~5151 MHz, Rin ~71 Ω, S11 ~−15.2 dB — frequency miss −13.4% vs 5.95 GHz; resistance and S11 pass their bars.",
      "Depth sensitivity (Anvil): 1.5 mm → ~5131 MHz, Rin ~120 Ω, S11 ~−7.7 dB (frequency AND impedance miss); 3.5 mm → no crossing in 5000–5325 MHz. Depth moves f0 only ~20 MHz/mm — the −13.4% miss is firm, not a notch-depth artifact.",
      "Six of six geometries now read low on resonance (Snyder −2.9%, AN-SOF −7.9%, monopole −6.6%, circular −6.8%, dipole ~−11%, 5.8 GHz −13.4%).",
      "No bandwidth bar is encoded: the 270 MHz target is CST-simulated, and the browser quick sweep's interpolated bandwidth is shown as a delta only.",
      "Browser Quick mesh (1.5 mm with graded air/board margins, 191,520 tets) is sized to run in the browser; the standing verdict above is unchanged.",
    ],
    standingResult:
      "5.8 GHz verdict FIRM: frequency miss −13.4% (crossing ~5151 MHz at depth 2.5 mm vs simulated 5.95 GHz); resistance and S11 pass. Depth sensitivity (1.5 mm → ~5131 MHz; 3.5 mm → no crossing) moves f0 only ~20 MHz/mm, so the miss is not a notch-depth artifact.",
    sweepBand: { startMhz: 5000, stopMhz: 6100 },
    meshOptions: [
      { id: "quick", label: "Quick (1.5 mm)", meshSizeM: 0.0015, steps: 45, dslParams: { xyMm: 1.5 }, airGrading: true },
      { id: "phone", label: "Phone (fast, rough, 5 mm)", meshSizeM: 0.005, steps: 5, dslParams: { xyMm: 1.5 }, airGrading: true, rough: true, krylovTolerance: 1e-5 },
      { id: "fine", label: "Fine (1.25 mm)", meshSizeM: 0.00125, steps: 89 },
    ],
  },
  {
    id: "patch-908",
    title: "908 MHz directional patch (own tuned design)",
    source: "Campaign's own design (TS reference solver, 2026-10-29) — NOT a literature reference",
    kind: "additional",
    status: "modeled",
    dslSource: PATCH908_SRC,
    expected: { f0Mhz: 908, s11Db: -20.3, bandwidthMhz: 40, rinOhms: 59.16, gainDbi: 7.9 },
    bars: {},
    assumptions: [
      "Own tuned design, not a literature reference: the report explicitly excludes it from its 14 (“our own tuned designs … are not reference antennas”).",
      "88 mm resonant length (retuned from 92 mm; the 92 mm default matched best near 880 MHz instead, SWR 2.28 at 908 MHz).",
      "10 mm Rogers-5880-like substrate (εr 2.2), 350 mm ground plane, 34 mm probe inset.",
    ],
    notes: [
      "TS reference solver: 908 MHz Zin 59.16−j5.19 Ω, S11 −20.32 dB, SWR 1.21; −10 dB band roughly 895–935 MHz covering the 902–928 MHz ISM band; broadside gain ~7.9 dBi with ~19 dB front-to-back; efficiency ~0.960.",
      "Verified in the TypeScript reference solver only — WASM verification of the retune is a separate open check.",
    ],
    sweepBand: { startMhz: 850, stopMhz: 960 },
    meshOptions: [
      { id: "quick", label: "Quick (15 mm)", meshSizeM: 0.015, steps: 12 },
      { id: "phone", label: "Phone (fast, rough, 20 mm)", meshSizeM: 0.02, steps: 5, airGrading: true, rough: true, krylovTolerance: 1e-5 },
      { id: "fine", label: "Fine (7.5 mm)", meshSizeM: 0.0075, steps: 23 },
    ],
  },
  {
    id: "rfid-900-circular",
    title: "900 MHz circular RFID patch (lead)",
    source: "900 MHz circular RFID patch lead (not in report v2)",
    kind: "additional",
    status: "gap",
    expected: {},
    bars: {},
    assumptions: [],
    notes: [
      "A campaign lead alongside the 5.8 GHz DGS patch. Neither lead was freezable from snippets.",
    ],
    gap: {
      missing: [
        "All geometry: patch radius, substrate properties/thickness, ground size, and feed are not available from the retrieved snippets.",
        "A full-figure retrieval is required before any model can be built.",
      ],
    },
  },
  {
    id: "rana-2023",
    title: "Rana et al. 2023 (secondary, untested)",
    source: "Rana et al. 2023, 2.45 GHz FR-4 patch (secondary mention in report v2)",
    kind: "additional",
    status: "gap",
    expected: { f0Mhz: 2450, s11Db: -20.4, bandwidthMhz: 74.6, gainDbi: 2.592, directivityDbi: 7.471 },
    bars: {},
    assumptions: [
      "Secondary only and untested — explicitly NOT one of the report's 14 numbered antennas.",
    ],
    notes: [
      "Published extract: S11 −20.40 dB, BW 74.6 MHz, gain 2.592 dB, directivity 7.471 dBi, efficiency 34.69%.",
    ],
    gap: {
      missing: [
        "Patch size, substrate thickness/permittivity value, ground size, and feed position — none printed in the report.",
        "Feed width and tanδ — explicitly named as missing in the report.",
        "Retrieving the full paper is a prerequisite before any solve.",
      ],
    },
  },
];
