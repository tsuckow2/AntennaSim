// ---------------------------------------------------------------------------
// Full-solver core for the WebGPU bench (page v5): runs the REAL AntennaSim
// fdtd solver (gpu.rs WGSL, bind groups split per entry point) on the
// Snyder patch. The geometry/materials/CPML builder below is a faithful
// f32 port of geometry.rs `build_snyder`, material.rs, cpml.rs and the
// gpu.rs host packing; build checksums in the job result are verified
// against the Rust reference (examples/snyder_ref.rs).
// ---------------------------------------------------------------------------
const F = Math.fround;
// Snyder geometry variants (z-convergence ladder). Base: dz = 0.525 mm
// (3 substrate layers); zref: dz/2 (6 layers); zref2: dz/4 (12);
// zref3: dz/8 (24). k-planes follow Z0 = -(k_ground + 0.5) * dz; the
// post starts one Ez sample above the source cell in every variant.
// Graded z-mesh — a line-for-line f32 port of geometry.rs
// graded_z_mesh / grade_run (verified bit-for-bit against the Rust
// dump for N=12). Ground/patch are Ex/Ey CELL CENTRES
// (ze[kGround]=0, ze[kPatch]=SUB_H); cells kGround..=kPatch are
// dz_fine = SUB_H/N; outside grades geometrically (ratio <= 1.5) to
// dz_coarse and stays coarse to the domain ends, so the outermost 12
// cells (the PML) are uniform dz_coarse.
// Frozen patch specs (mirrors Rust geometry.rs PatchSpec — same
// literals, same f32 op order; the JS mirror must stay bit-identical
// to the Rust builder or the checksums diverge).
// shape: { rects: [[x0,x1,y0,y1], ...] } or { circle: r }.
// mesh: [nSub, dFineMM, dCoarseMM, marginMM, keepoutMM] (frozen);
// domain is sub_half + 7.2 mm per side, z [Z_LO, Z_HI] (Snyder
// pattern) — see Rust patch_grid_default().
const PATCH_SPECS = {
  snyder: { name: 'snyder', subHx: F(F(101.6e-3) / 2), subHy: F(F(101.6e-3) / 2), subH: F(1.575e-3),
    epsR: F(4.4), tand: F(0.02), fSigma: F(2.5e9),
    shape: { rects: [[F(F(-28.2084e-3) / 2), F(F(28.2084e-3) / 2), F(F(-37.5789e-3) / 2), F(F(37.5789e-3) / 2)]] },
    probeX: F(F(-14.1042e-3) + F(7.5658e-3)), probeY: F(0), probeHalf: F(0.65e-3),
    patchLoX: F(F(-28.2084e-3) / 2), patchHiX: F(F(28.2084e-3) / 2),
    patchLoY: F(F(-37.5789e-3) / 2), patchHiY: F(F(37.5789e-3) / 2),
    mesh: [24, 0.25, 1.0, 10, 2] },
  rana: { name: 'rana', subHx: F(50.0e-3), subHy: F(50.0e-3), subH: F(1.5e-3),
    epsR: F(4.3), tand: F(0.025), fSigma: F(2.45e9),
    shape: { rects: [[F(-8.22e-3), F(14.22e-3), F(-20.0e-3), F(20.0e-3)],
                     [F(-14.22e-3), F(-8.22e-3), F(2.97e-3), F(20.0e-3)],
                     [F(-14.22e-3), F(-8.22e-3), F(-20.0e-3), F(-2.97e-3)]] },
    probeX: F(-8.22e-3), probeY: F(0), probeHalf: F(0.65e-3),
    patchLoX: F(-14.22e-3), patchHiX: F(14.22e-3), patchLoY: F(-20.0e-3), patchHiY: F(20.0e-3),
    mesh: [24, 0.25, 1.0, 10, 2] },
  ansof: { name: 'ansof', subHx: F(50.0e-3), subHy: F(50.0e-3), subH: F(1.6e-3),
    epsR: F(4.4), tand: F(0), fSigma: F(2.4e9),
    shape: { rects: [[F(-15.0e-3), F(15.0e-3), F(-19.0e-3), F(19.0e-3)]] },
    probeX: F(-8.2e-3), probeY: F(0), probeHalf: F(0.65e-3),
    patchLoX: F(-15.0e-3), patchHiX: F(15.0e-3), patchLoY: F(-19.0e-3), patchHiY: F(19.0e-3),
    mesh: [24, 0.25, 1.0, 10, 2] },
  circ: { name: 'circ', subHx: F(25.0e-3), subHy: F(25.0e-3), subH: F(1.5e-3),
    epsR: F(4.3), tand: F(0.025), fSigma: F(2.4e9),
    shape: { circle: F(17.78e-3) },
    probeX: F(-5.85e-3), probeY: F(0), probeHalf: F(0.65e-3),
    patchLoX: F(-17.78e-3), patchHiX: F(17.78e-3), patchLoY: F(-17.78e-3), patchHiY: F(17.78e-3),
    mesh: [24, 0.25, 1.0, 5, 2] },
  parthiban: { name: 'parthiban', subHx: F(95.0e-3), subHy: F(75.0e-3), subH: F(6.0e-3),
    epsR: F(2.5), tand: F(0.0005), fSigma: F(0.915e9),
    shape: { rects: [[F(-80.0e-3), F(20.45e-3), F(-63.45e-3), F(63.45e-3)],
                     [F(20.45e-3), F(80.45e-3), F(-3.54e-3), F(3.54e-3)]] },
    probeX: F(80.45e-3), probeY: F(0), probeHalf: F(0.65e-3),
    patchLoX: F(-80.0e-3), patchHiX: F(80.45e-3), patchLoY: F(-63.45e-3), patchHiY: F(63.45e-3),
    mesh: [24, 1.0, 2.0, 10, 2] },
  patch58: { name: 'patch58', subHx: F(15.75e-3), subHy: F(14.0e-3), subH: F(1.6e-3),
    epsR: F(4.3), tand: F(0.002), fSigma: F(5.8e9),
    shape: { rects: [[F(-13.81e-3), F(-1.93e-3), F(-7.94e-3), F(-1.59e-3)],
                     [F(-13.81e-3), F(-1.93e-3), F(1.59e-3), F(7.94e-3)],
                     [F(-11.31e-3), F(-1.93e-3), F(-7.94e-3), F(7.94e-3)]] },
    probeX: F(-11.31e-3), probeY: F(0), probeHalf: F(0.65e-3),
    patchLoX: F(-13.81e-3), patchHiX: F(-1.93e-3), patchLoY: F(-7.94e-3), patchHiY: F(7.94e-3),
    mesh: [24, 0.25, 1.0, 1, 2] },
  // Othman et al. 2014, 5.8 GHz inset-fed patch (frozen geometry, see
  // Rust geometry.rs othman58_spec): patch 11.8 (x) x 16.48 (y) mm,
  // substrate 37.6 (x) x 42.28 (y) mm, h 1.6 mm, epsr 3.92, tand 0.02
  // ASSUMED; notch 4.979 mm wide (y) x 3.7617 mm deep (x); feed line
  // 3.359 mm wide from the notch top to the board edge (farend-r0
  // topology: line + edge port); probe (SMA) at the line far end,
  // x = -18.15 mm (pin outer face flush with the board edge).
  // Patch = 4-rect union. mesh margin 5.0 mm (fine region starts
  // outside the substrate — the edge-fed branch above).
  othman58: { name: 'othman58', subHx: F(18.8e-3), subHy: F(21.14e-3), subH: F(1.6e-3),
    epsR: F(3.92), tand: F(0.02), fSigma: F(5.8e9),
    shape: { rects: [[F(-2.1383e-3), F(5.9e-3), F(-8.24e-3), F(8.24e-3)],
                     [F(-5.9e-3), F(-2.1383e-3), F(2.4895e-3), F(8.24e-3)],
                     [F(-5.9e-3), F(-2.1383e-3), F(-8.24e-3), F(-2.4895e-3)],
                     [F(-18.8e-3), F(-2.1383e-3), F(-1.6795e-3), F(1.6795e-3)]] },
    probeX: F(-18.15e-3), probeY: F(0), probeHalf: F(0.65e-3),
    patchLoX: F(-18.8e-3), patchHiX: F(5.9e-3), patchLoY: F(-8.24e-3), patchHiY: F(8.24e-3),
    mesh: [24, 0.25, 1.0, 5, 2] },
  // Othman first-design point (paper Table 1): L = 12.44 mm,
  // y0 = 3.760 mm, W0 = 3.360 mm, slot 1 mm; paper CST f0 5.566 GHz.
  // Same board/feed topology as othman58.
  othman58_first: { name: 'othman58_first', subHx: F(18.8e-3), subHy: F(21.14e-3), subH: F(1.6e-3),
    epsR: F(3.92), tand: F(0.02), fSigma: F(5.566e9),
    shape: { rects: [[F(-2.46e-3), F(6.22e-3), F(-8.24e-3), F(8.24e-3)],
                     [F(-6.22e-3), F(-2.46e-3), F(2.68e-3), F(8.24e-3)],
                     [F(-6.22e-3), F(-2.46e-3), F(-8.24e-3), F(-2.68e-3)],
                     [F(-18.8e-3), F(-2.46e-3), F(-1.68e-3), F(1.68e-3)]] },
    probeX: F(-18.15e-3), probeY: F(0), probeHalf: F(0.65e-3),
    patchLoX: F(-18.8e-3), patchHiX: F(6.22e-3), patchLoY: F(-8.24e-3), patchHiY: F(8.24e-3),
    mesh: [24, 0.25, 1.0, 5, 2] },
  // Othman round-3 retune (2026-11-21): L = 12.15 mm (+0.35 mm on
  // the frozen 11.8 mm), symmetric — patch x in [-6.075, +6.075] mm,
  // notch top -2.3133 mm (inset depth 3.7617 mm kept); slot 0.81 mm,
  // feed 3.359 mm, substrate, epsr 3.92, probe -18.15 mm unchanged.
  // Paper basis: Table 3 + Table 1 -> Fig. 3 L-slopes (-300..-366
  // MHz/mm); 12.15 mm is inside the paper's own [11.8, 12.44] mm
  // bracket. See Rust geometry.rs othman58_L1215_spec.
  othman58_L1215: { name: 'othman58_L1215', subHx: F(18.8e-3), subHy: F(21.14e-3), subH: F(1.6e-3),
    epsR: F(3.92), tand: F(0.02), fSigma: F(5.8e9),
    shape: { rects: [[F(-2.3133e-3), F(6.075e-3), F(-8.24e-3), F(8.24e-3)],
                     [F(-6.075e-3), F(-2.3133e-3), F(2.4895e-3), F(8.24e-3)],
                     [F(-6.075e-3), F(-2.3133e-3), F(-8.24e-3), F(-2.4895e-3)],
                     [F(-18.8e-3), F(-2.3133e-3), F(-1.6795e-3), F(1.6795e-3)]] },
    probeX: F(-18.15e-3), probeY: F(0), probeHalf: F(0.65e-3),
    patchLoX: F(-18.8e-3), patchHiX: F(6.075e-3), patchLoY: F(-8.24e-3), patchHiY: F(8.24e-3),
    mesh: [24, 0.25, 1.0, 5, 2] },
};
function patchSpec(name) {
  const s = PATCH_SPECS[name || 'snyder'];
  if (!s) throw new Error('unknown patch spec ' + name);
  return s;
}
// PEC test for a point (x, y) on the patch plane (mirrors Rust
// PatchSpec::patch_contains, same f32 op order).
function patchContains(spec, x, y) {
  const sh = spec.shape;
  if (sh.circle !== undefined) return F(F(x * x) + F(y * y)) <= F(sh.circle * sh.circle);
  for (const r of sh.rects) if (x >= r[0] && x <= r[1] && y >= r[2] && y <= r[3]) return true;
  return false;
}

function gradeRun(dzStart, dzCoarse, target, ratio) {
  const sizes = [];
  let d = dzStart;
  let remaining = target;
  while (d < dzCoarse && remaining > 0) {
    const next = Math.min(F(d * ratio), dzCoarse);
    if (next >= remaining) break;
    sizes.push(next);
    remaining = F(remaining - next);
    d = next;
  }
  const nCoarse = Math.max(0, Math.round(F(remaining / dzCoarse)));
  for (let i = 0; i < nCoarse; i++) sizes.push(dzCoarse);
  return sizes;
}
function gradedZMesh(nSub, dzFine, dzCoarse, zLo, zHi, subH) {
  const RATIO = F(1.5);
  const depthBelow = F(F(F(-dzFine) / 2) - zLo);
  const depthAbove = F(zHi - F(subH + F(dzFine / 2)));
  const below = gradeRun(dzFine, dzCoarse, depthBelow, RATIO);
  const above = gradeRun(dzFine, dzCoarse, depthAbove, RATIO);
  const nBelow = below.length, nSubCells = nSub + 1, nAbove = above.length;
  const nz = nBelow + nSubCells + nAbove;
  const kGround = nBelow, kPatch = nBelow + nSub;
  const dzc = [];
  for (let i = below.length - 1; i >= 0; i--) dzc.push(below[i]);
  for (let i = 0; i < nSubCells; i++) dzc.push(dzFine);
  for (const d of above) dzc.push(d);
  const zb = new Array(nz + 1).fill(0);
  zb[kGround] = F(F(-dzFine) / 2);
  for (let k = kGround; k < nz; k++) zb[k + 1] = F(zb[k] + dzc[k]);
  for (let k = kGround - 1; k >= 0; k--) zb[k] = F(zb[k + 1] - dzc[k]);
  return { zb, dzc, kGround, kPatch, nz };
}
// Graded x/y-mesh — a line-for-line f32 port of geometry.rs
// graded_axis / graded_run_exact / uniform_run_exact / graded_xy_mesh
// (verified against the Rust dump for the 0.25/1.0/10 mm case).
// Segment layout per axis (boundaries are required mesh planes):
// lo ──[coarse]── -sub_half ──[graded]── -(patch_half+margin)
//    ──[fine]── -patch_half ──[fine]── +patch_half ──[fine]──
//    +(patch_half+margin) ──[graded]── +sub_half ──[coarse]── hi.
// The patch edges (±patch_half) and substrate edges (±sub_half) land
// on mesh planes, so the PEC sheets and the substrate box are placed
// exactly, not snapped to the nearest sample. The fine cells are
// ~d_fine; the graded segments grow by ratio <= 1.5 (openEMS
// SmoothMesh cap) from d_fine out to d_coarse; the outer segments
// are coarse. NOTE the PML overlap (see the Rust note): the
// production 7.2 mm air gap (sub_half 50.8 -> domain 58) fits only
// ~7 coarse cells, so the 12-cell PML extends ~5 cells into the
// graded segment — all 12 PML cells are still coarse (~d_coarse),
// but the inner PML cells sit inside the substrate footprint.
// If d_fine == d_coarse the axis is uniform (boundaries by
// multiplication from lo, cells exactly d_fine) — the production
// uniform mesh, bit-identical.
function uniformRunExact(length, dTarget) {
  const n = Math.max(1, Math.round(F(length / dTarget)));
  const size = F(length / n);
  return new Array(n).fill(size);
}
function gradedRunExact(dStart, dCoarse, length, ratio) {
  const sizes = [];
  let d = dStart;
  let remaining = length;
  while (d < dCoarse && remaining > 0) {
    const next = Math.min(F(d * ratio), dCoarse);
    if (next >= remaining) break;
    sizes.push(next);
    remaining = F(remaining - next);
    d = next;
  }
  // Coarse tail: n = round(remaining/d_coarse) cells sharing the
  // residual evenly (n >= 1 while remaining > 0). EXCEPTION: a
  // residual smaller than the starting (fine) cell would become a
  // cell finer than any in the mesh and collapse the Courant dt;
  // fold such a residual into the last graded cell instead (mirrors
  // Rust graded_run_exact).
  if (remaining > 0) {
    if (remaining < dStart && sizes.length > 0) {
      sizes[sizes.length - 1] = F(sizes[sizes.length - 1] + remaining);
    } else {
      const nCoarse = Math.max(1, Math.round(F(remaining / dCoarse)));
      const size = F(remaining / nCoarse);
      for (let i = 0; i < nCoarse; i++) sizes.push(size);
    }
  }
  return sizes;
}
// Fill [a, b] with uniform cells, using dKeep inside the keep-out
// interval [kc-kh, kc+kh] (clipped to [a, b]) and dFine elsewhere.
// keepout is null or [kc, kh, dk]. Line-for-line f32 port of Rust
// geometry.rs fill_fine. NOTE the 2:1 step at a keep-out boundary is
// by design (see the Rust note); the Yee update is exact for
// arbitrary positive cell sizes.
function fillFine(a, b, dFine, keepout) {
  if (!keepout) return uniformRunExact(F(b - a), dFine);
  const kc = keepout[0], kh = keepout[1], dk = keepout[2];
  const klo = Math.max(F(kc - kh), a);
  const khi = Math.min(F(kc + kh), b);
  if (klo >= khi) return uniformRunExact(F(b - a), dFine);
  const cells = [];
  if (klo > a) cells.push(...uniformRunExact(F(klo - a), dFine));
  cells.push(...uniformRunExact(F(khi - klo), dk));
  if (khi < b) cells.push(...uniformRunExact(F(b - khi), dFine));
  return cells;
}
function gradedAxisInterval(lo, hi, patchLo, patchHi, subHalf, margin, dFine, dCoarse, keepout, thirds, short) {
  const RATIO = F(1.5);
  if (thirds && short) throw new Error('thirds and short are mutually exclusive');
  if (dFine === dCoarse) {
    const n = Math.max(1, Math.round(F(F(hi - lo) / dFine)));
    const b = [];
    for (let i = 0; i <= n; i++) b.push(F(lo + F(i * dFine)));
    return { b, cells: new Array(n).fill(dFine) };
  }
  const fineLo = F(patchLo - margin), fineHi = F(patchHi + margin);
  const cells = [];
  if (fineLo <= -subHalf) {
    // Edge-fed branch (Othman — mirrors Rust graded_axis_interval):
    // the fine region starts outside the substrate (past -subHalf),
    // so there is no graded-left segment (its length would be
    // negative). Outer-left [lo, fineLo] is coarse; the substrate
    // edge -subHalf falls inside the fine region instead of on a
    // mesh plane (dielectric edge placed by sub-cell blending).
    // Taken ONLY when fineLo <= -subHalf, which no existing spec
    // does, so every existing mesh is bit-identical.
    cells.push(...uniformRunExact(F(fineLo - lo), dCoarse));
  } else {
    // Outer-left [lo, -sub_half]: coarse.
    cells.push(...uniformRunExact(F(F(-subHalf) - lo), dCoarse));
    // Graded-left [-sub_half, fine_lo]: graded_run_exact builds
    // away from the fine end, so reverse it.
    const gl = gradedRunExact(dFine, dCoarse, F(fineLo + subHalf), RATIO);
    gl.reverse();
    cells.push(...gl);
  }
  // Fine region [fine_lo, fine_hi]: fine cells, except the
  // keep-out interval (if any) at d_keep.
  if (thirds) {
    // Thirds Rule (experiment 1, bench v6.30): each patch edge is
    // straddled by one fine cell of width d_fine, the edge 1/3 of
    // the cell inside the metal and 2/3 outside (openEMS wiki/docs
    // Thirds Rule). Mirrors Rust graded_axis_interval(..., thirds).
    const t1 = F(dFine / 3), t2 = F(dFine - t1);
    cells.push(...fillFine(fineLo, F(patchLo - t2), dFine, keepout));
    cells.push(dFine);
    cells.push(...fillFine(F(patchLo + t1), F(patchHi - t1), dFine, keepout));
    cells.push(dFine);
    cells.push(...fillFine(F(patchHi + t2), fineHi, dFine, keepout));
  } else if (short) {
    // Two-thirds shortening placement (round 8, bench v6.40): the
    // mirror of the Thirds Rule — each patch edge straddled by one
    // fine cell, the edge 2/3 inside the metal and 1/3 outside.
    // Straddle spans [patchLo - t1, patchLo + t2] / [patchHi - t2,
    // patchHi + t1]; centres fall INSIDE the patch (unlike thirds).
    // Mirrors Rust graded_axis_interval(..., short).
    const t1 = F(dFine / 3), t2 = F(dFine - t1);
    cells.push(...fillFine(fineLo, F(patchLo - t1), dFine, keepout));
    cells.push(dFine);
    cells.push(...fillFine(F(patchLo + t2), F(patchHi - t2), dFine, keepout));
    cells.push(dFine);
    cells.push(...fillFine(F(patchHi + t1), fineHi, dFine, keepout));
  } else {
    cells.push(...fillFine(fineLo, patchLo, dFine, keepout));
    cells.push(...fillFine(patchLo, patchHi, dFine, keepout));
    cells.push(...fillFine(patchHi, fineHi, dFine, keepout));
  }
  // Graded-right [fine_hi, +sub_half]: fine at fine_hi,
  // coarse at +sub_half.
  cells.push(...gradedRunExact(dFine, dCoarse, F(subHalf - fineHi), RATIO));
  // Outer-right [+sub_half, hi]: coarse.
  cells.push(...uniformRunExact(F(hi - subHalf), dCoarse));
  // Boundaries by cumulative sum from lo (exact at both ends: the
  // segment totals sum to hi-lo by construction).
  const n = cells.length;
  const b = [lo];
  for (let i = 0; i < n; i++) b.push(F(b[b.length - 1] + cells[i]));
  // Force the last boundary to hi exactly (cumulative f32 rounding
  // drifts ~1e-6 over ~300 cells; the cell list is unchanged).
  b[n] = hi;
  return { b, cells };
}
function gradedAxis(lo, hi, patchHalf, subHalf, margin, dFine, dCoarse, keepout, thirds, short) {
  return gradedAxisInterval(lo, hi, F(-patchHalf), patchHalf, subHalf, margin, dFine, dCoarse, keepout, thirds, short);
}
// Port keep-out cell size: production 0.5 mm (Rust KEEPOUT_D).
const KEEPOUT_D = F(0.5e-3);
// Graded x/y mesh for a patch spec (mirrors Rust patch_xy_mesh):
// domain ±domHx/±domHy (frozen: sub_half + 7.2 mm per side), fine
// region = patch interval ± margin, keep-out box around the probe
// at `keepoutD` cells (default KEEPOUT_D = 0.5 mm; the K1
// experiment passes 1.0 mm — a coarser port region at the same
// keep-out width, so the 5-cell post is 3.0 mm across).
function gradedXyMesh(spec, dFine, dCoarse, margin, keepoutHalf, domHx, domHy, thirds, keepoutD, short) {
  const koD = (keepoutD !== undefined && keepoutD !== null) ? keepoutD : KEEPOUT_D;
  const koX = (keepoutHalf > 0) ? [spec.probeX, keepoutHalf, koD] : null;
  const koY = (keepoutHalf > 0) ? [spec.probeY, keepoutHalf, koD] : null;
  const x = gradedAxisInterval(F(-domHx), domHx, spec.patchLoX, spec.patchHiX, spec.subHx, margin, dFine, dCoarse, koX, thirds, short);
  const y = gradedAxisInterval(F(-domHy), domHy, spec.patchLoY, spec.patchHiY, spec.subHy, margin, dFine, dCoarse, koY, thirds, short);
  return { xb: x.b, dxc: x.cells, yb: y.b, dyc: y.cells };
}
function snyderGeom(variant, cfl, zgraded, xygraded, xykeepout, patchName, thirdsRule, keepoutD, thirdsShort, airGapMM) {
  const SPEC = patchSpec(patchName);
  const LADDER = {
    '': { dz: 5.25e-4, nz: 61, kg: 31, layers: 3 },
    zref: { dz: 2.625e-4, nz: 123, kg: 63, layers: 6 },
    zref2: { dz: 1.3125e-4, nz: 245, kg: 127, layers: 12 },
    zref3: { dz: 6.5625e-5, nz: 492, kg: 255, layers: 24 },
  };
  const L = LADDER[variant || ''];
  const DZc = F(5.25e-4); // coarse dz (uniform ladder base / graded air)
  // x/y-mesh: xygraded "dFine,dCoarse,margin" (mm) builds a graded
  // axis via gradedXyMesh (Rust graded_xy_mesh); absent/empty keeps
  // the uniform 0.5 mm production mesh. xykeepout (half-width in mm,
  // 0/absent = off) keeps a box of that half-width around the probe
  // at 0.5 mm cells (port keep-out; Rust SNYDER_KEEPOUT). The uniform
  // path builds xb/xe/dxc/... with the EXACT formulas the old code
  // used inline (xb[i]=i*DX+X0, xe[i]=(i+0.5)*DX+X0), so its checksums
  // are bit-identical — the zb-average form differs by 1 ulp in some
  // planes and must NOT be used for uniform meshes (same trap as
  // ze). The graded path uses the Rust formulas (xe[i] =
  // (xb[i]+xb[i+1])/2, xb by cumulative sum), matching geometry.rs.
  let NX, NY, X0, Y0, xb, xe, dxc, idxc, idxn, yb, ye, dyc, idyc, idyn;
  let DX, DY;
  if (xygraded) {
    const parts = String(xygraded).split(',').map(v => F(parseFloat(v) * 1e-3));
    const koHalf = xykeepout ? F(parseFloat(xykeepout) * 1e-3) : F(0);
    const koD = keepoutD ? F(parseFloat(keepoutD) * 1e-3) : KEEPOUT_D;
    // Round-8 air-gap knob (v6.41): mm of air beyond the substrate edge
    // per side; absent keeps the exact 7.2 mm literal, so the default
    // path is bit-identical. airGapMM 15.2 -> domain ±66 mm, the smallest
    // domain putting the NTFF faces outside both substrate and PML.
    const airGap = airGapMM !== undefined ? F(airGapMM * 1e-3) : F(7.2e-3);
    const domHx = F(SPEC.subHx + airGap), domHy = F(SPEC.subHy + airGap);
    const m = gradedXyMesh(SPEC, parts[0], parts[1], parts[2], koHalf, domHx, domHy, thirdsRule && !patchName, koD, thirdsShort && !patchName);
    xb = Float32Array.from(m.xb); dxc = Float32Array.from(m.dxc);
    yb = Float32Array.from(m.yb); dyc = Float32Array.from(m.dyc);
    NX = dxc.length; NY = dyc.length;
    X0 = xb[0]; Y0 = yb[0];
    DX = dxc[0]; DY = dyc[0]; // coarse (params dx/dy; no WGSL kernel reads them)
    xe = new Float32Array(NX); ye = new Float32Array(NY);
    for (let i = 0; i < NX; i++) xe[i] = F(F(xb[i] + xb[i + 1]) / 2);
    for (let j = 0; j < NY; j++) ye[j] = F(F(yb[j] + yb[j + 1]) / 2);
  } else {
    DX = F(5.0e-4); DY = F(5.0e-4);
    NX = 232; NY = 232;
    X0 = F(-58.0e-3); Y0 = F(-58.0e-3);
    xb = new Float32Array(NX + 1); xe = new Float32Array(NX);
    dxc = new Float32Array(NX); idxc = new Float32Array(NX); idxn = new Float32Array(NX + 1);
    yb = new Float32Array(NY + 1); ye = new Float32Array(NY);
    dyc = new Float32Array(NY); idyc = new Float32Array(NY); idyn = new Float32Array(NY + 1);
    for (let i = 0; i <= NX; i++) xb[i] = F(F(i * DX) + X0);
    for (let i = 0; i < NX; i++) xe[i] = F(F((i + 0.5) * DX) + X0);
    dxc.fill(DX);
    for (let j = 0; j <= NY; j++) yb[j] = F(F(j * DY) + Y0);
    for (let j = 0; j < NY; j++) ye[j] = F(F((j + 0.5) * DY) + Y0);
    dyc.fill(DY);
  }
  idxc = new Float32Array(NX);
  idxn = new Float32Array(NX + 1);
  idyc = new Float32Array(NY);
  idyn = new Float32Array(NY + 1);
  for (let i = 0; i < NX; i++) idxc[i] = F(1 / dxc[i]);
  idxn[0] = F(1 / dxc[0]);
  for (let i = 1; i < NX; i++) idxn[i] = F(1 / F(F(dxc[i - 1] + dxc[i]) / 2));
  idxn[NX] = F(1 / dxc[NX - 1]);
  for (let j = 0; j < NY; j++) idyc[j] = F(1 / dyc[j]);
  idyn[0] = F(1 / dyc[0]);
  for (let j = 1; j < NY; j++) idyn[j] = F(1 / F(F(dyc[j - 1] + dyc[j]) / 2));
  idyn[NY] = F(1 / dyc[NY - 1]);
  const EPS0 = F(8.854187817e-12);
  // z-mesh: zb (boundaries, NZ+1), ze (cell centres, NZ), dzc (cell
  // sizes, NZ), idzc (1/dzc), idzn (inverse dual-cell size, NZ+1),
  // dzn (dual-cell size, NZ+1). The uniform path builds them with the
  // EXACT formulas the old code used inline (zb[k]=k*DZ+Z0,
  // ze[k]=(k+0.5)*DZ+Z0), so its checksums are bit-identical — the
  // zb-average form differs by 1 ulp in 33/61 planes and must NOT be
  // used for uniform meshes. The graded path uses the Rust formulas
  // (ze[k]=(zb[k]+zb[k+1])/2, zb by cumulative sum from the ground
  // cell), matching geometry.rs bit-for-bit.
  let NZ, kGround, subLayers, DZ, Z0, zb, ze, dzc;
  const N = (zgraded | 0);
  if (N > 0) {
    const dzFine = F(SPEC.subH / N);
    const zLo = F(F(-31.5) * DZc);
    const zHi = F(zLo + F(61 * DZc));
    const m = gradedZMesh(N, dzFine, DZc, zLo, zHi, SPEC.subH);
    NZ = m.nz; kGround = m.kGround; subLayers = N;
    DZ = m.dzc[0]; // coarse (params dz/idz; no WGSL kernel reads them)
    zb = Float32Array.from(m.zb);
    dzc = Float32Array.from(m.dzc);
    ze = new Float32Array(NZ);
    for (let k = 0; k < NZ; k++) ze[k] = F(F(zb[k] + zb[k + 1]) / 2);
    Z0 = zb[0];
  } else {
    const DZl = F(L.dz);
    NZ = L.nz; kGround = L.kg; subLayers = L.layers;
    DZ = DZl;
    Z0 = F(-(kGround + 0.5) * DZl);
    zb = new Float32Array(NZ + 1);
    ze = new Float32Array(NZ);
    dzc = new Float32Array(NZ);
    for (let k = 0; k <= NZ; k++) zb[k] = F(F(k * DZl) + Z0);
    for (let k = 0; k < NZ; k++) ze[k] = F(F((k + 0.5) * DZl) + Z0);
    dzc.fill(DZl);
  }
  const idzc = new Float32Array(NZ);
  const idzn = new Float32Array(NZ + 1);
  const dzn = new Float32Array(NZ + 1);
  for (let k = 0; k < NZ; k++) idzc[k] = F(1 / dzc[k]);
  idzn[0] = F(1 / dzc[0]);
  for (let k = 1; k < NZ; k++) idzn[k] = F(1 / F(F(dzc[k - 1] + dzc[k]) / 2));
  idzn[NZ] = F(1 / dzc[NZ - 1]);
  for (let k = 0; k <= NZ; k++) dzn[k] = F(1 / idzn[k]);
  // Courant dt uses the FINEST cell on ANY axis — same as the Rust
  // courant_dt (uniform: dxMin == DX, dyMin == DY, dzMin == DZ,
  // identical to the old formula). The CFL is rounded to f32 first,
  // mirroring courant_dt(cfl: f32).
  const dxMin = Math.min(...dxc), dyMin = Math.min(...dyc), dzMin = Math.min(...dzc);
  const inv = F(Math.sqrt(F(F(1 / F(dxMin * dxMin)) + F(1 / F(dyMin * dyMin))) + F(1 / F(dzMin * dzMin))));
  const dt = F(F(cfl || 0.2) / F(F(299792458.0) * inv));
  return {
    DX, DY, DZ, NX, NY, NZ, X0, Y0, Z0, EPS0, dt, kGround,
    kPatch: kGround + subLayers, kSrc: kGround + 1,
    postLo: kGround + 2, postHi: kGround + subLayers,
    thickA: kGround, thickB: kGround - 1,
    zb, ze, dzc, idzc, idzn, dzn, zgraded: N, spec: SPEC,
    xb, xe, dxc, idxc, idxn, yb, ye, dyc, idyc, idyn,
    xygraded: xygraded || '', xykeepout: xykeepout || 0, thirdsRule: !!thirdsRule, thirdsShort: !!thirdsShort,
    airGapMM: airGapMM !== undefined ? airGapMM : 7.2,
    keepoutD: keepoutD ? parseFloat(keepoutD) : 0.5,
  };
}
// The default grid (production default as of 2026-11-11: keep-out
// N=24 — graded z N=24, graded x/y 0.25→1.0 mm, 2.0 mm port keep-out).
// The globals below are bound to it; they are legacy (buildSnyderSolver
// uses locals from its own G) but stay consistent with the default.
const SNY = snyderGeom('', 0.1, 24, '0.25,1.0,10', 2);
const exIdx = (i, j, k) => (k * SNY.NY + j) * (SNY.NX + 1) + i;
const eyIdx = (i, j, k) => (k * (SNY.NY + 1) + j) * SNY.NX + i;
const ezIdx = (i, j, k) => (k * SNY.NY + j) * SNY.NX + i;
const hxIdx = (i, j, k) => (k * (SNY.NY + 1) + j) * SNY.NX + i;
const hyIdx = (i, j, k) => (k * SNY.NY + j) * (SNY.NX + 1) + i;
const hzIdx = (i, j, k) => (k * (SNY.NY + 1) + j) * (SNY.NX + 1) + i;

// Tangential-damping mask variants (job config key dampMode, default
// 'full' = the v6.4 behaviour). The mask lives entirely in the host
// factor construction in buildSnyderSolver — the damp WGSL kernels
// only multiply by the factor buffer. Mirrors gpu.rs DampMode
// (env CPML_DAMP_MODE).
//   full:     whole shell damped, σ as graded.
//   zband:    a shell cell is damped only if the component's own z
//             index k lies in the slab band [kGround−2, kPatch+2] —
//             the guided mode's habitat. Applied uniformly by k, so
//             the z-face shells (their cells' k IS the PML cap depth,
//             far outside the band) end up undamped, and only the
//             slab-height rows of the lateral shells are damped.
//   deep:     σ weighted by interface-depth q = npml−1−p, where p is
//             the cpml.rs depth index (p = 0 is the OUTERMOST layer):
//             w = 0 for q < npml/2, then a linear ramp
//             (q − npml/2 + 1)/(npml/2), so w = 1 at the outer edge —
//             only the deep half of each shell is damped.
//   zbanddeep: both restrictions.
//   zlow:     one-sided band — a shell cell is damped only if its own
//             k satisfies k ≤ kPatch+2, with NO lower bound. The zband
//             probe failed because mode 2 also lives in the
//             below-ground channel (lateral shells, k = 0..kGround),
//             which zband left undamped; zlow covers it. Applied
//             uniformly by k: z-face top-cap cells (k ≥ NZ−npml) stay
//             undamped, bottom-cap cells (k < npml) are damped.
function dampModeOf(cfg) {
  const m = cfg && cfg.dampMode;
  return (m === 'zband' || m === 'deep' || m === 'zbanddeep' || m === 'zlow') ? m : 'full';
}
function dampDeepWeight(mode, p, npml) {
  if (mode !== 'deep' && mode !== 'zbanddeep') return 1;
  const half = Math.floor(npml / 2);
  const q = npml - 1 - p;
  return q < half ? 0 : (q - half + 1) / half;
}

function buildSnyderSolver(cfg) {
  // Production default (2026-11-11): keep-out N=24 — graded z N=24,
  // graded x/y 0.25→1.0 mm, 2.0 mm port keep-out. Applies ONLY when
  // the caller specifies NO mesh fields (key presence, not truthiness:
  // an explicit zgraded: 0 still selects the uniform grid). Any
  // explicit mesh field is respected as given (graded-z N=48 stays
  // selectable). The old uniform grid is superseded as the default,
  // not deleted. Mirrors Rust snyder_grid_default().
  if (!['zgraded', 'xygraded', 'xykeepout', 'zref', 'zref2', 'zref3'].some(k => k in cfg)) {
    if (cfg.patch) {
      // Frozen mesh for this patch (mirrors Rust PatchSpec::mesh).
      const pm = patchSpec(cfg.patch).mesh;
      cfg.zgraded = pm[0]; cfg.xygraded = pm[1] + ',' + pm[2] + ',' + pm[3]; cfg.xykeepout = pm[4];
    } else {
      cfg.zgraded = 24; cfg.xygraded = '0.25,1.0,10'; cfg.xykeepout = 2;
    }
  }
  const G = snyderGeom(cfg.zref3 ? 'zref3' : cfg.zref2 ? 'zref2' : cfg.zref ? 'zref' : '', cfg.cfl, cfg.zgraded, cfg.xygraded, cfg.xykeepout, cfg.patch, cfg.thirdsRule, cfg.keepoutD, cfg.thirdsShort, cfg.airGapMM);
  const { NX, NY, NZ, DX, DY, X0, Y0, EPS0, dt, zb, ze, dzc, idzc, idzn, dzn } = G;
  const { xb, xe, dxc, idxc, idxn, yb, ye, dyc, idyc, idyn } = G;
  // Dual-cell sizes (1/idxn, 1/idyn) — the local size an Ex/Ey edge
  // spans in its own direction (mirrors grid.rs dxn/dyn_cell).
  const dxn = i => F(1 / idxn[i]);
  const dyn = j => F(1 / idyn[j]);
  const dznK = k => F(1 / idzn[k]);
  // Local index functions from this geometry. The globals exI/eyI/...
  // are bound to the default 232 grid via SNY; a graded x/y mesh (or a
  // non-default domain) needs indices from G (the bench page has had
  // these since v6.14; solver_core.js was still using the globals —
  // harmless while NX=NY=232, wrong once the x/y mesh grades).
  const exI = (i, j, k) => (k * NY + j) * (NX + 1) + i;
  const eyI = (i, j, k) => (k * (NY + 1) + j) * NX + i;
  const ezI = (i, j, k) => (k * NY + j) * NX + i;
  const hxI = (i, j, k) => (k * (NY + 1) + j) * NX + i;
  const hyI = (i, j, k) => (k * NY + j) * (NX + 1) + i;
  const hzI = (i, j, k) => (k * (NY + 1) + j) * (NX + 1) + i;
  const SPEC = G.spec;
  const SUB_H = SPEC.subH, subHx = SPEC.subHx, subHy = SPEC.subHy;
  const PROBE_X = SPEC.probeX, PROBE_Y = SPEC.probeY, PROBE_HALF = SPEC.probeHalf;
  const EPS_R = F(cfg.er !== undefined ? cfg.er : SPEC.epsR);
  const sigmaSub = F(F(F(F(F(2.0 * F(Math.PI)) * F(SPEC.fSigma)) * EPS0) * EPS_R) * F(SPEC.tand));
  // Blend mode for the substrate sub-cell averaging (mirrors Rust
  // geometry.rs substrate_fill): 0 = arithmetic (production),
  // 1 = harmonic along-edge, 2 = harmonic transverse,
  // 3 = pure cell-centre assignment (averaging-swap control arm).
  // Default 0.
  const blendMode = cfg.blendMode || 0;
  // Thin-wire feed (config.wire): the Holland/Simpson filament
  // replaces the physical PEC post + volumetric ground entirely —
  // mirroring Rust build_patch with production=false. The wire is an
  // opt-in variant; the production default (PEC post, blend mode 0)
  // is untouched. See the wire-params block below the params object.
  const useWire = !!cfg.wire;
  const kGround = G.kGround, kPatch = G.kPatch, kSrc = G.kSrc;
  // Probe footprint: the Ez cell centre nearest the probe position
  // (PROBE_X, PROBE_Y) among cells whose centre lies on patch metal
  // (patchContains) — mirrors Rust build_patch (joint min_by, first
  // on ties). The probe sits exactly on a patch edge for the notched
  // antennas (Rana: notch top edge; patch58: notch inner edge), and
  // the plain nearest centre can land on the void side — the PEC post
  // then stands in the notch void, unconnected to the patch, and the
  // port sees only stub capacitance (Rana mode 0, bench v6.26: no X=0
  // crossing, Rin < 1 ohm, S11min 0 dB). The physical pin is 1.3 mm
  // square and straddles the edge, so the discrete source must sit on
  // metal. For probes well inside the patch this is the same cell as
  // the plain search, so Snyder/AN-SOF/circ/Parthiban are unchanged.
  let pcI = -1, pcJ = -1, pcD2 = Infinity;
  for (let i = 0; i < NX; i++) for (let j = 0; j < NY; j++) {
    if (!patchContains(SPEC, xe[i], ye[j])) continue;
    const d2 = F(F(F(F(xe[i] - PROBE_X) * F(xe[i] - PROBE_X))) + F(F(F(ye[j] - PROBE_Y) * F(ye[j] - PROBE_Y))));
    if (d2 < pcD2) { pcD2 = d2; pcI = i; pcJ = j; }
  }
  if (pcI < 0) throw new Error('no patch-covered Ez cell near probe');

  const nEx = (NX + 1) * NY * NZ, nEy = NX * (NY + 1) * NZ, nEz = NX * NY * (NZ + 1);
  const cbVac = F(dt / EPS0);
  const ca = [new Float32Array(nEx).fill(1), new Float32Array(nEy).fill(1), new Float32Array(nEz).fill(1)];
  const cb = [new Float32Array(nEx).fill(cbVac), new Float32Array(nEy).fill(cbVac), new Float32Array(nEz).fill(cbVac)];
  const pec = [new Uint32Array(nEx), new Uint32Array(nEy), new Uint32Array(nEz)];
  function setDielectric(comp, idx, epsR, sigma) {
    const eps = F(EPS0 * epsR);
    const s = F(F(sigma * dt) / F(2 * eps));
    ca[comp][idx] = F(F(1 - s) / F(1 + s));
    cb[comp][idx] = F(F(dt / eps) / F(1 + s));
  }
  // Sub-cell material blending (openEMS-style quarter-cell probing,
  // reimplemented from first principles): each E-sample's effective
  // (eps, sigma) is the arithmetic mean over its four quarter-cell
  // probes in the two transverse directions (Ex -> y,z; Ey -> x,z;
  // Ez -> x,y), multiplied by the ALONG-EDGE overlap fraction. The
  // along-edge factor matters because a Yee edge spans a full cell in
  // its own direction: an Ez edge at the patch plane (z = SUB_H) spans
  // [SUB_H-dz/2, SUB_H+dz/2], half of it in air. Without it the top Ez
  // layer keeps full epsr and f0 stays low. See Rust geometry.rs.
  // Local sizes (mirrors geometry.rs substrate_fill): dzLoc is the
  // local z size at this sample (dzc[k] for an Ex/Ey cell sample, the
  // dual-cell size dzn[k] for an Ez plane sample); dxLoc/dyLoc are
  // the local x/y sizes — the dual-cell size in the component's own
  // direction (dxn[i] for Ex, dyn[j] for Ey), the cell size
  // transverse (dyc[j] for Ex, dxc[i] for Ey, dxc[i]/dyc[j] for Ez).
  function substrateFill(comp, x, y, z, k, dzLoc, dxLoc, dyLoc, blendMode) {
    const isDiel = (px, py, pz) => {
      if (Math.abs(px) > subHx || Math.abs(py) > subHy || pz < 0 || pz > SUB_H) return false;
      if (Math.abs(F(px - PROBE_X)) < F(PROBE_HALF + dxLoc) && Math.abs(F(py - PROBE_Y)) < F(PROBE_HALF + dyLoc) &&
          (comp !== 0 || (k >= kGround && k <= kPatch))) return false;
      return true;
    };
    const ox = F(dxLoc / 4), oy = F(dyLoc / 4), oz = F(dzLoc / 4);
    if (blendMode === 3) {
      // Pure cell-centre assignment (averaging-swap control arm,
      // residual-gap hypothesis 2026-11-20): f = 1 iff the sample
      // centre is inside the substrate box and outside the probe air
      // column, else 0. Same isDiel test as the probe rule, so the
      // ONLY difference from mode 0 is the probing. Mirrors Rust
      // geometry.rs substrate_fill.
      const f = isDiel(x, y, z) ? 1 : 0;
      return [1 + f * (EPS_R - 1), f * sigmaSub];
    }
    let n = 0;
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      let px, py, pz;
      if (comp === 0) { px = x; py = F(y + F(sy * oy)); pz = F(z + F(sx * oz)); }
      else if (comp === 1) { px = F(x + F(sx * ox)); py = y; pz = F(z + F(sy * oz)); }
      else { px = F(x + F(sx * ox)); py = F(y + F(sy * oy)); pz = z; }
      if (isDiel(px, py, pz)) n++;
    }
    const fTrans = n / 4;
    let lo, hi, a, b;
    if (comp === 0) { lo = F(x - dxLoc / 2); hi = F(x + dxLoc / 2); a = -subHx; b = subHx; }
    else if (comp === 1) { lo = F(y - dyLoc / 2); hi = F(y + dyLoc / 2); a = -subHy; b = subHy; }
    else { lo = F(z - dzLoc / 2); hi = F(z + dzLoc / 2); a = 0; b = SUB_H; }
    const overlap = Math.max(0, Math.min(hi, b) - Math.max(lo, a));
    const fAlong = overlap / (hi - lo);
    const f = fTrans * fAlong;
    if (blendMode === 1) {
      // Harmonic along-edge: the component normal to the interface
      // it crosses along its length is two capacitors in series.
      const epsIn = 1 + fTrans * (EPS_R - 1);
      return [1 / (fAlong / epsIn + (1 - fAlong)), f * sigmaSub];
    }
    if (blendMode === 2) {
      // Harmonic transverse: the four quarter-cell probes combine
      // as a series (harmonic) mean across the interface.
      const epsTrans = 1 / (fTrans / EPS_R + (1 - fTrans));
      return [1 + fAlong * (epsTrans - 1), f * sigmaSub];
    }
    return [1 + f * (EPS_R - 1), f * sigmaSub];
  }
  // Substrate dielectric — Ex loop (channel skip includes k range test).
  for (let k = 0; k < NZ; k++) {
    const zc = ze[k];
    if (zc < F(-dzc[k] / 4) || zc > F(SUB_H + dzc[k] / 4)) continue;
    for (let j = 0; j < NY; j++) {
      const y = ye[j];
      if (Math.abs(y) > F(subHy + dyc[j] / 4)) continue;
      for (let i = 0; i <= NX; i++) {
        const x = xb[i];
        if (Math.abs(x) > subHx) continue;
        const [eps, sig] = substrateFill(0, x, y, zc, k, dzc[k], dxn(i), dyc[j], blendMode);
        if (eps > 1 || sig > 0) setDielectric(0, exI(i, j, k), F(eps), F(sig));
      }
    }
  }
  // Ey substrate.
  for (let k = 0; k < NZ; k++) {
    for (let j = 0; j <= NY; j++) {
      const y = yb[j];
      if (Math.abs(y) > subHy) continue;
      const zc = ze[k];
      if (zc < F(-dzc[k] / 4) || zc > F(SUB_H + dzc[k] / 4)) continue;
      for (let i = 0; i < NX; i++) {
        const x = xe[i];
        if (Math.abs(x) > F(subHx + dxc[i] / 4)) continue;
        const [eps, sig] = substrateFill(1, x, y, zc, k, dzc[k], dxc[i], dyn(j), blendMode);
        if (eps > 1 || sig > 0) setDielectric(1, eyI(i, j, k), F(eps), F(sig));
      }
    }
  }
  // Ez substrate.
  for (let k = 0; k <= NZ; k++) {
    const z = zb[k];
    if (z < 0 || z > SUB_H) continue;
    for (let j = 0; j < NY; j++) {
      const y = ye[j];
      if (Math.abs(y) > F(subHy + dyc[j] / 4)) continue;
      for (let i = 0; i < NX; i++) {
        const x = xe[i];
        if (Math.abs(x) > F(subHx + dxc[i] / 4)) continue;
        const [eps, sig] = substrateFill(2, x, y, z, k, dznK(k), dxc[i], dyc[j], blendMode);
        if (eps > 1 || sig > 0) setDielectric(2, ezI(i, j, k), F(eps), F(sig));
      }
    }
  }
  // Ground sheet (Ex/Ey at k=31), patch sheet (k=34).
  for (let j = 0; j < NY; j++) {
    const y = ye[j];
    if (Math.abs(y) > subHy) continue;
    for (let i = 0; i <= NX; i++) {
      const x = xb[i];
      if (Math.abs(x) <= subHx) pec[0][exI(i, j, kGround)] = 1;
    }
  }
  for (let j = 0; j <= NY; j++) {
    const y = yb[j];
    if (Math.abs(y) > subHy) continue;
    for (let i = 0; i < NX; i++) {
      const x = xe[i];
      if (Math.abs(x) <= subHx) pec[1][eyI(i, j, kGround)] = 1;
    }
  }
  for (let j = 0; j < NY; j++) {
    const y = ye[j];
    if (y < SPEC.patchLoY || y > SPEC.patchHiY) continue;
    for (let i = 0; i <= NX; i++) {
      const x = xb[i];
      if (patchContains(SPEC, x, y)) pec[0][exI(i, j, kPatch)] = 1;
    }
  }
  for (let j = 0; j <= NY; j++) {
    const y = yb[j];
    if (y < SPEC.patchLoY || y > SPEC.patchHiY) continue;
    for (let i = 0; i < NX; i++) {
      const x = xe[i];
      if (patchContains(SPEC, x, y)) pec[1][eyI(i, j, kPatch)] = 1;
    }
  }
  // PEC post (config.post): plus-cross of Ez columns over the probe span,
  // radius config.postRadius in cells (default 1 = the production
  // 5-cell cross; 3 = 13 cells, the K2' experiment; 0 = NO post, the
  // lumped-sheet feed of the residual-gap hypothesis 2026-11-20
  // experiment 2). The wire variant replaces the post — no post PEC
  // when useWire.
  if (cfg.post && !useWire) {
    // Key-presence check: postRadius 0 is a real value, not "absent"
    // (the old `cfg.postRadius ? … : 1` treated 0 as 1).
    const postRadius = cfg.postRadius !== undefined ? (cfg.postRadius | 0) : 1;
    if (postRadius > 0) {
      const postCells = [[0, 0]];
      for (let d = 1; d <= postRadius; d++) postCells.push([d, 0], [-d, 0], [0, d], [0, -d]);
      for (const [di, dj] of postCells) {
        for (let k = G.postLo; k <= G.postHi; k++) pec[2][ezI(pcI + di, pcJ + dj, k)] = 1;
      }
    }
  }
  // Volumetric ground (config.thick): Ez PEC at the two layers at/below
  // the ground sheet over the ground footprint — the Ez centres within
  // the substrate footprint (mirrors Rust snyder_ez_footprint;
  // production uniform: 14..218 on both axes). The wire variant has
  // no volumetric ground either (sheet ground only, as in Rust).
  if (cfg.thick && !useWire) {
    let iLo = 0, iHi = 0, jLo = 0, jHi = 0;
    for (let i = 0; i < NX; i++) if (xe[i] >= -subHx) { iLo = i; break; }
    for (let i = NX - 1; i >= 0; i--) if (xe[i] <= subHx) { iHi = i + 1; break; }
    for (let j = 0; j < NY; j++) if (ye[j] >= -subHy) { jLo = j; break; }
    for (let j = NY - 1; j >= 0; j--) if (ye[j] <= subHy) { jHi = j + 1; break; }
    for (let j = jLo; j < jHi; j++) for (let i = iLo; i < iHi; i++) {
      pec[2][ezI(i, j, G.thickA)] = 1;
      pec[2][ezI(i, j, G.thickB)] = 1;
    }
  }
  // CPML faces (xlo, xhi, ylo, yhi, zlo, zhi), npml=12.
  const NPML = 12;
  const faceDims = [
    { axis: 0, lo: 1, n1: NY, n2: NZ, delta: dxc[0] }, { axis: 0, lo: 0, n1: NY, n2: NZ, delta: dxc[NX - 1] },
    { axis: 1, lo: 1, n1: NX, n2: NZ, delta: dyc[0] }, { axis: 1, lo: 0, n1: NX, n2: NZ, delta: dyc[NY - 1] },
    { axis: 2, lo: 1, n1: NX, n2: NY, delta: dzc[0] }, { axis: 2, lo: 0, n1: NX, n2: NY, delta: dzc[NZ - 1] },
  ];
  const coeff = [];
  const faceWords = [];
  const faceSigmas = [];
  let psiTotal = 0;
  for (const fd of faceDims) {
    const m = 3.0, kappaMax = 7.0, alphaMax = 0.3;
    const sigmaMax = F(F(m + 1) / F(F(150.0 * F(Math.PI)) * fd.delta));
    const be = [], ae = [], kinv = [], sig = [];
    for (let p = 0; p < NPML; p++) {
      const rho = F(F(NPML - p) / NPML);
      const sigma = F(sigmaMax * Math.pow(rho, m));
      sig.push(sigma);
      const kappa = F(1 + F(F(kappaMax - 1) * Math.pow(rho, m)));
      const alpha = F(alphaMax * F(p / NPML));
      const b = F(Math.exp(F(F(-F(F(sigma / kappa) + alpha)) * dt) / EPS0));
      const a = (sigma + F(kappa * alpha)) > 0
        ? F(F(F(b - 1) * sigma) / F(kappa * F(sigma + F(kappa * alpha)))) : 0;
      be.push(b); ae.push(a); kinv.push(F(1 / kappa));
    }
    faceSigmas.push(sig);
    const coeffBase = coeff.length;
    coeff.push(...be, ...ae, ...be, ...ae, ...kinv); // b_e, a_e, b_h(=b_e), a_h(=a_e), kinv
    const psiBase = psiTotal;
    psiTotal += 4 * NPML * fd.n1 * fd.n2;
    faceWords.push([fd.axis, fd.lo, NPML, fd.n1, fd.n2, psiBase, coeffBase, 0]);
  }
  // Tangential damping (CPML mode-2 fix; config key tangentialRatio,
  // default 0 = off): per-component factor arrays concatenated in
  // field order, mirroring cpml.rs damp_tangential — a sample at
  // depth p (from the component's own outermost sample along a face
  // normal) is scaled by exp(−R·σ_face(p)·dt/ε₀) per owning face;
  // edge/corner overlaps multiply. Config key dampMode selects the
  // spatial mask (see dampModeOf): 'full' (default) is the v6.4
  // behaviour, bit-identical; 'zband'/'deep'/'zbanddeep'/'zlow'
  // restrict the factors in the construction only.
  let dampFac = null;
  const TR = cfg.tangentialRatio || 0;
  const DMODE = dampModeOf(cfg);
  if (TR > 0) {
    const banded = DMODE === 'zband' || DMODE === 'zbanddeep';
    const zlow = DMODE === 'zlow'; // one-sided: upper edge only
    const bandLo = kGround - 2, bandHi = kPatch + 2;
    const compDims = [
      [NX + 1, NY, NZ], [NX, NY + 1, NZ], [NX, NY, NZ + 1],
      [NX, NY + 1, NZ + 1], [NX + 1, NY, NZ + 1], [NX + 1, NY + 1, NZ],
    ];
    const parts = [];
    for (const [ni, nj, nk] of compDims) {
      const fac = new Float32Array(ni * nj * nk).fill(1);
      faceDims.forEach((fd, fi) => {
        const sig = faceSigmas[fi];
        const [na, nb, nc] = fd.axis === 0 ? [ni, nj, nk]
          : fd.axis === 1 ? [nj, ni, nk] : [nk, ni, nj];
        for (let a = 0; a < na; a++) {
          let p;
          if (fd.lo) { if (a < NPML) p = a; else continue; }
          else if (a + NPML >= na) p = na - 1 - a; else continue;
          const wgt = dampDeepWeight(DMODE, p, NPML);
          // wgt === 1 keeps the exact v6.4 expression (bit-identical
          // 'full'); the deep branch mirrors gpu.rs's op order
          // ((−R·w)·σ·dt/ε₀, one f32 rounding per step).
          const fv = wgt === 1
            ? F(Math.exp(F(F(F(-TR * sig[p]) * dt) / EPS0)))
            : F(Math.exp(F(F(F(F(-TR * wgt) * sig[p]) * dt) / EPS0)));
          if (fv === 1) continue;
          for (let c = 0; c < nc; c++) {
            for (let b = 0; b < nb; b++) {
              const [i, j, k] = fd.axis === 0 ? [a, b, c]
                : fd.axis === 1 ? [b, a, c] : [b, c, a];
              if ((banded || zlow) && k > bandHi) continue;
              if (banded && k < bandLo) continue;
              const ix = (k * nj + j) * ni + i;
              fac[ix] = F(fac[ix] * fv);
            }
          }
        }
      });
      parts.push(fac);
    }
    dampFac = new Float32Array(parts.reduce((s, a) => s + a.length, 0));
    let off = 0;
    for (const a of parts) { dampFac.set(a, off); off += a.length; }
  }
  // Gaussian source (2.5 GHz peak, v0 = 1) — GaussianSource::new.
  // Round-7 excitation knob (v6.39): config.srcPeakGHz overrides the
  // peak frequency (GHz); absent it keeps the exact 2.5 GHz literal
  // path below, so default behaviour is bit-identical to v6.38.
  // The pulse family couples centre and bandwidth (both scale with
  // tau); a truly independent bandwidth knob would need a different
  // pulse shape. Rs stays 50 Ohm, V0 stays 1 V.
  if (cfg.srcPeakGHz !== undefined && !(cfg.srcPeakGHz > 0))
    throw new Error('srcPeakGHz must be > 0 (GHz)');
  const tau = cfg.srcPeakGHz
    ? F(1 / F(F(F(Math.PI) * F(cfg.srcPeakGHz * 1e9)) * F(Math.SQRT2)))
    : F(1 / F(F(F(Math.PI) * F(2.5e9)) * F(Math.SQRT2)));
  const t0 = F(4 * tau);
  // Params (GpuParams layout, 128 bytes written by caller).
  const mu0 = F(4.0e-7 * Math.PI);
  // Thin-wire params (config.wire): Holland/Simpson filament over the
  // sheet ground, mirroring Rust ThinWire::new (thin_wire.rs) + the
  // gpu.rs host packing. The wire spans the probe column from the
  // first Ez cell above the ground sheet (G.postLo = k_ground+2) to
  // the patch plane (G.postHi = k_patch); dx/dy/dz are the LOCAL cells
  // at the probe column (the keep-out keeps the probe cell at 0.5 mm).
  // f32 op order mirrors Rust exactly (one F() per op; F(0.23)/F(0.2)
  // so the literals are the f32 values Rust multiplies with). The
  // only inexact step is Math.log (f64, rounded once) vs Rust's
  // f32::ln — verified to ≤1 ulp against the Rust reference in
  // verify_wire.js; a 1-ulp shift in dt_over_l is ~1e-7 relative and
  // cannot move f0. wireDeposit is unused by the kernels (legacy).
  let wireP = {
    wireEzBase: 0, wireNseg: 0, wireNnodes: 0, wireTopPec: 0,
    wireDtOverL: 0.0, wireCap: 1.0, wireDeposit: 0.0, wireFeed: 0,
  };
  if (useWire) {
    const nseg = G.postHi - G.postLo + 1;
    const dxL = dxc[pcI], dyL = dyc[pcJ], dzL = dzc[G.postLo];
    const rCoup = F(F(0.23) * dxL);
    const radius = Math.min(F(0.1e-3), F(F(0.2) * dxL));
    const lPrime = F(F(mu0 * F(Math.log(F(rCoup / radius)))) / F(2 * F(Math.PI)));
    const cPrime = F(F(mu0 * EPS0) / lPrime);
    wireP = {
      wireEzBase: ezI(pcI, pcJ, G.postLo), wireNseg: nseg, wireNnodes: nseg + 1,
      wireTopPec: 1,
      wireDtOverL: F(dt / F(lPrime * dzL)),
      wireCap: F(cPrime * dzL),
      wireDeposit: F(dt / F(F(EPS0 * dxc[0]) * dyc[0])),
      wireFeed: 1,
    };
  }
  const params = {
    nx: NX, ny: NY, nz: NZ, dx: dxc[0], dy: dyc[0], dz: dzc[0], dt,
    ch: F(dt / mu0), idx: F(1 / dxc[0]), idy: F(1 / dyc[0]), idz: F(1 / dzc[0]),
    rs: 50.0, srcEzIdx: ezI(pcI, pcJ, kSrc), hasWire: useWire ? 1 : 0,
    tlHxBot: hxI(pcI, pcJ - 1, kSrc), tlHxTop: hxI(pcI, pcJ, kSrc),
    tlHyLft: hyI(pcI - 1, pcJ, kSrc), tlHyRgt: hyI(pcI, pcJ, kSrc),
    wireEzBase: wireP.wireEzBase, wireEzStride: NX * NY, wireNseg: wireP.wireNseg, wireNnodes: wireP.wireNnodes,
    wireTopPec: wireP.wireTopPec, wireDtOverL: wireP.wireDtOverL, wireCap: wireP.wireCap, wireDeposit: wireP.wireDeposit,
    srcV0: 1.0, srcT0: t0, srcTau: tau, wireFeed: wireP.wireFeed,
  };
  // Checksums (mirror examples/snyder_ref.rs).
  const wsum = a => {
    let s = 0, w = 0;
    for (let i = 0; i < a.length; i++) { s += a[i]; w += a[i] * (i + 1); }
    return [s, w];
  };
  const checksums = {};
  const names = ['ca_x', 'ca_y', 'ca_z'];
  const cbn = ['cb_x', 'cb_y', 'cb_z'];
  for (let c = 0; c < 3; c++) {
    checksums[names[c]] = wsum(ca[c]);
    checksums[cbn[c]] = wsum(cb[c]);
    let cnt = 0;
    for (let i = 0; i < pec[c].length; i++) cnt += pec[c][i];
    checksums['pec_' + 'xyz'[c]] = cnt;
  }
  checksums.coeff = wsum(Float32Array.from(coeff));
  if (dampFac) {
    checksums.dampFac = wsum(dampFac);
    checksums.dampFacLen = dampFac.length;
  }
  checksums.psiLen = psiTotal;
  checksums.srcCell = [pcI, pcJ, kSrc];
  checksums.dt = dt;
  return {
    ca, cb, pec, coeff: Float32Array.from(coeff), psiLen: psiTotal, dampFac,
    faceWords, params, checksums, dzc, idzc, idzn,
    dxc, idxc, idxn, dyc, idyc, idyn,
    dims: { NX, NY, NZ, dt },
    sizes: { ex: nEx, ey: nEy, ez: nEz, hx: NX * (NY + 1) * (NZ + 1), hy: (NX + 1) * NY * (NZ + 1), hz: (NX + 1) * (NY + 1) * NZ },
  };
}

function paramsBytes(p) {
  const buf = new ArrayBuffer(128);
  const v = new DataView(buf);
  const u = (o, x) => v.setUint32(o, x, true);
  const f = (o, x) => v.setFloat32(o, x, true);
  u(0, p.nx); u(4, p.ny); u(8, p.nz);
  f(16, p.dx); f(20, p.dy); f(24, p.dz); f(28, p.dt);
  f(32, p.ch); f(36, p.idx); f(40, p.idy); f(44, p.idz);
  f(48, p.rs); u(52, p.srcEzIdx); u(56, p.hasWire);
  u(64, p.tlHxBot); u(68, p.tlHxTop); u(72, p.tlHyLft); u(76, p.tlHyRgt);
  u(80, p.wireEzBase); u(84, p.wireEzStride); u(88, p.wireNseg); u(92, p.wireNnodes);
  u(96, p.wireTopPec); f(100, p.wireDtOverL); f(104, p.wireCap); f(108, p.wireDeposit);
  f(112, p.srcV0); f(116, p.srcT0); f(120, p.srcTau); u(124, p.wireFeed);
  return buf;
}

// ---------------------------------------------------------------------------
// NTFF (Huygens-box near-to-far-field) — JS/WGSL port of
// wasm/fdtd/src/ntff.rs (see that file for the physics and the
// solver-stores-(−H) sign convention: H phasors are negated wherever
// they are consumed). GPU side: per-step DFT phasor accumulation in
// two kernels (E comps / H comps — split to stay under the
// 8-storage-buffer floor), phases computed in-kernel from the state
// step counter (source_step has already incremented it, so
// t_e = state[0]·dt, t_h = t_e − dt/2, exactly as the CPU driver's
// accumulate-after-step). Far field: one kernel evaluates U(θ,φ)
// per frequency from the raw accumulators; box flux, sphere
// integration and P_acc run in JS (f64) over the read-back phasors.
// ---------------------------------------------------------------------------
const NTFF_WGSL = `
struct NtffU { dt: f32, nfreq: u32, nsamp: u32, _p: u32, omega: vec4<f32> };
struct FarU { freq: u32, nsamp: u32, nth: u32, nph: u32, kk: f32, scale: f32, _p0: u32, _p1: u32 };
@group(0) @binding(2) var<storage, read_write> ex: array<f32>;
@group(0) @binding(3) var<storage, read_write> ey: array<f32>;
@group(0) @binding(4) var<storage, read_write> ez: array<f32>;
@group(0) @binding(5) var<storage, read_write> hx: array<f32>;
@group(0) @binding(6) var<storage, read_write> hy: array<f32>;
@group(0) @binding(7) var<storage, read_write> hz: array<f32>;
@group(3) @binding(20) var<storage, read_write> state: array<u32>;
@group(3) @binding(22) var<storage, read> tbl: array<u32>;
@group(3) @binding(23) var<storage, read_write> acc: array<f32>;
@group(3) @binding(24) var<storage, read> geom: array<f32>;
@group(3) @binding(25) var<storage, read_write> farout: array<f32>;
@group(3) @binding(26) var<uniform> nu: NtffU;
@group(3) @binding(27) var<uniform> fu: FarU;

fn getE(a: u32, ix: u32) -> f32 {
  if (a == 0u) { return ex[ix]; }
  if (a == 1u) { return ey[ix]; }
  return ez[ix];
}
fn getH(a: u32, ix: u32) -> f32 {
  if (a == 0u) { return hx[ix]; }
  if (a == 1u) { return hy[ix]; }
  return hz[ix];
}

@compute @workgroup_size(256)
fn ntff_accum_e(@builtin(global_invocation_id) gid: vec3<u32>) {
  let si = gid.x;
  if (si >= nu.nsamp) { return; }
  let t_e = f32(state[0]) * nu.dt;
  let b = si * 16u;
  let ea = 0.25 * (getE(tbl[b], tbl[b + 1u]) + getE(tbl[b], tbl[b + 2u]) +
                   getE(tbl[b], tbl[b + 3u]) + getE(tbl[b], tbl[b + 4u]));
  let eb = 0.25 * (getE(tbl[b + 5u], tbl[b + 6u]) + getE(tbl[b + 5u], tbl[b + 7u]) +
                   getE(tbl[b + 5u], tbl[b + 8u]) + getE(tbl[b + 5u], tbl[b + 9u]));
  for (var f = 0u; f < nu.nfreq; f++) {
    let ph = nu.omega[f] * t_e;
    let c = cos(ph); let s = sin(ph);
    let o = ((f * nu.nsamp) + si) * 8u;
    acc[o] += ea * c;        acc[o + 1u] -= ea * s;
    acc[o + 2u] += eb * c;   acc[o + 3u] -= eb * s;
  }
}

@compute @workgroup_size(256)
fn ntff_accum_h(@builtin(global_invocation_id) gid: vec3<u32>) {
  let si = gid.x;
  if (si >= nu.nsamp) { return; }
  let t_h = f32(state[0]) * nu.dt - 0.5 * nu.dt;
  let b = si * 16u;
  let ha = 0.5 * (getH(tbl[b + 10u], tbl[b + 11u]) + getH(tbl[b + 10u], tbl[b + 12u]));
  let hb = 0.5 * (getH(tbl[b + 13u], tbl[b + 14u]) + getH(tbl[b + 13u], tbl[b + 15u]));
  for (var f = 0u; f < nu.nfreq; f++) {
    let ph = nu.omega[f] * t_h;
    let c = cos(ph); let s = sin(ph);
    let o = ((f * nu.nsamp) + si) * 8u;
    acc[o + 4u] += ha * c;   acc[o + 5u] -= ha * s;
    acc[o + 6u] += hb * c;   acc[o + 7u] -= hb * s;
  }
}

// Complex helpers as vec2 (re, im).
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

@compute @workgroup_size(16, 16)
fn ntff_far(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ti = gid.y; let pi = gid.x;
  if (ti >= fu.nth || pi >= fu.nph) { return; }
  let th = 3.14159265358979 * f32(ti) / f32(fu.nth - 1u);
  let ph = 6.28318530717959 * f32(pi) / f32(fu.nph);
  let st = sin(th); let ct = cos(th); let sp = sin(ph); let cp = cos(ph);
  let r = vec3<f32>(st * cp, st * sp, ct);
  let thh = vec3<f32>(ct * cp, ct * sp, -st);
  let phh = vec3<f32>(-sp, cp, 0.0);
  var nv = array<vec2<f32>, 3>(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
  var lv = array<vec2<f32>, 3>(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
  for (var si = 0u; si < fu.nsamp; si++) {
    let o = ((fu.freq * fu.nsamp) + si) * 8u;
    let ea = vec2<f32>(acc[o], acc[o + 1u]) * fu.scale;
    let eb = vec2<f32>(acc[o + 2u], acc[o + 3u]) * fu.scale;
    let ha = -vec2<f32>(acc[o + 4u], acc[o + 5u]) * fu.scale;
    let hb = -vec2<f32>(acc[o + 6u], acc[o + 7u]) * fu.scale;
    let g = si * 13u;
    let pos = vec3<f32>(geom[g], geom[g + 1u], geom[g + 2u]);
    let n = vec3<f32>(geom[g + 3u], geom[g + 4u], geom[g + 5u]);
    let a = vec3<f32>(geom[g + 6u], geom[g + 7u], geom[g + 8u]);
    let b = vec3<f32>(geom[g + 9u], geom[g + 10u], geom[g + 11u]);
    let da = geom[g + 12u];
    var e = array<vec2<f32>, 3>();
    var h = array<vec2<f32>, 3>();
    for (var c = 0u; c < 3u; c++) {
      e[c] = ea * a[c] + eb * b[c];
      h[c] = ha * a[c] + hb * b[c];
    }
    // Js = n x h (cross_fv), Ms = e x n (cross_vf) — ntff.rs forms.
    let js = array<vec2<f32>, 3>(
      h[2] * n.y - h[1] * n.z, h[0] * n.z - h[2] * n.x, h[1] * n.x - h[0] * n.y);
    let ms = array<vec2<f32>, 3>(
      e[1] * n.z - e[2] * n.y, e[2] * n.x - e[0] * n.z, e[0] * n.y - e[1] * n.x);
    let phz = fu.kk * dot(r, pos);
    let w = vec2<f32>(cos(phz), sin(phz)) * da;
    for (var c = 0u; c < 3u; c++) {
      nv[c] += cmul(js[c], w);
      lv[c] += cmul(ms[c], w);
    }
  }
  let nth_ = nv[0] * thh.x + nv[1] * thh.y + nv[2] * thh.z;
  let nph_ = nv[0] * phh.x + nv[1] * phh.y + nv[2] * phh.z;
  let lth = lv[0] * thh.x + lv[1] * thh.y + lv[2] * thh.z;
  let lph = lv[0] * phh.x + lv[1] * phh.y + lv[2] * phh.z;
  let eta = 376.730313668;
  let fac = fu.kk / (4.0 * 3.14159265358979);
  let eth = (lph + nth_ * eta) * fac;
  let eph = (lth - nph_ * eta) * fac;
  farout[ti * fu.nph + pi] =
    (dot(eth, eth) + dot(eph, eph)) / (2.0 * eta);
}
`;
SOLVER_SHADERS.ntff = NTFF_WGSL;
Object.assign(SOLVER_DECL, {
  ntff_tbl: { binding: 22, kind: 'storage', rw: false },
  ntff_acc: { binding: 23, kind: 'storage', rw: true },
  ntff_geom: { binding: 24, kind: 'storage', rw: false },
  ntff_far: { binding: 25, kind: 'storage', rw: true },
  ntff_u: { binding: 26, kind: 'uniform', rw: false },
  ntff_fu: { binding: 27, kind: 'uniform', rw: false },
});
SOLVER_USAGE.ntff = {
  ntff_accum_e: ['ex', 'ey', 'ez', 'state', 'ntff_tbl', 'ntff_acc', 'ntff_u'],
  ntff_accum_h: ['hx', 'hy', 'hz', 'state', 'ntff_tbl', 'ntff_acc', 'ntff_u'],
  ntff_far: ['ntff_acc', 'ntff_geom', 'ntff_far', 'ntff_fu'],
};

// Sample/gather tables for the Huygens box — a line-for-line port of
// Ntff::new (push order [+z, −z, +x, −x, +y, −y]; index functions are
// the grid's own, parameterized by the variant dims — NOT the globals
// in solver_core, which are bound to the base variant).
// z positions/areas come from the mesh itself (zb/ze/dzc) — for a
// graded mesh the z-face is at zb[kplane], the x/y-face centre at
// ze[k] and its area uses dzc[k] (mirrors ntff.rs).
function buildNtffTables(G, bx) {
  const NX = G.NX, NY = G.NY;
  // Face positions from the mesh arrays (xe/ye/xb/yb/zb/ze) and areas
  // from the local cell sizes (dxc*dyc for z faces, dyc*dzc for x,
  // dxc*dzc for y) — mirrors Rust ntff.rs. For a uniform mesh these
  // are the old (i+0.5)*dx+ox / dx*dy formulas.
  const xb = G.xb, xe = G.xe, dxc = G.dxc;
  const yb = G.yb, ye = G.ye, dyc = G.dyc;
  const zb = G.zb, ze = G.ze, dzc = G.dzc;
  const exI = (i, j, k) => (k * NY + j) * (NX + 1) + i;
  const eyI = (i, j, k) => (k * (NY + 1) + j) * NX + i;
  const ezI = (i, j, k) => (k * NY + j) * NX + i;
  const hxI = (i, j, k) => (k * (NY + 1) + j) * NX + i;
  const hyI = (i, j, k) => (k * NY + j) * (NX + 1) + i;
  const hzI = (i, j, k) => (k * (NY + 1) + j) * (NX + 1) + i;
  const tbl = [], geom = [];
  const push = (pos, da, n, a, b, ea, eb, ha, hb) => {
    // ea/eb: [arrayCode, i0..i3]; ha/hb: [arrayCode, i0, i1].
    tbl.push(ea[0], ea[1], ea[2], ea[3], ea[4],
             eb[0], eb[1], eb[2], eb[3], eb[4],
             ha[0], ha[1], ha[2], hb[0], hb[1], hb[2]);
    geom.push(pos[0], pos[1], pos[2], n[0], n[1], n[2],
              a[0], a[1], a[2], b[0], b[1], b[2], da);
  };
  const A4 = idxs => idxs; // array code prepended by caller
  // z faces: a=+x (Ex, code 0), b=+y (Ey, code 1); H: a=Hx(0), b=Hy(1)
  for (const [kplane, ns] of [[bx.k1, 1], [bx.k0, -1]]) {
    for (let j = bx.j0; j < bx.j1; j++) for (let i = bx.i0; i < bx.i1; i++) {
      push([xe[i], ye[j], zb[kplane]], dxc[i] * dyc[j],
        [0, 0, ns], [1, 0, 0], [0, 1, 0],
        A4([0, exI(i, j, kplane - 1), exI(i + 1, j, kplane - 1), exI(i, j, kplane), exI(i + 1, j, kplane)]),
        A4([1, eyI(i, j, kplane - 1), eyI(i, j + 1, kplane - 1), eyI(i, j, kplane), eyI(i, j + 1, kplane)]),
        [0, hxI(i, j, kplane - 1), hxI(i, j - 1, kplane - 1)],
        [1, hyI(i, j, kplane - 1), hyI(i - 1, j, kplane - 1)]);
    }
  }
  // x faces: a=+y (Ey, 1), b=+z (Ez, 2); H: a=Hy(1), b=Hz(2)
  for (const [iplane, ns] of [[bx.i1, 1], [bx.i0, -1]]) {
    for (let k = bx.k0; k < bx.k1; k++) for (let j = bx.j0; j < bx.j1; j++) {
      push([xb[iplane], ye[j], ze[k]], dyc[j] * dzc[k],
        [ns, 0, 0], [0, 1, 0], [0, 0, 1],
        A4([1, eyI(iplane - 1, j, k), eyI(iplane, j, k), eyI(iplane - 1, j + 1, k), eyI(iplane, j + 1, k)]),
        A4([2, ezI(iplane - 1, j, k), ezI(iplane, j, k), ezI(iplane - 1, j, k + 1), ezI(iplane, j, k + 1)]),
        [1, hyI(iplane - 1, j, k), hyI(iplane - 1, j, k - 1)],
        [2, hzI(iplane - 1, j, k), hzI(iplane - 1, j - 1, k)]);
    }
  }
  // y faces: a=+z (Ez, 2), b=+x (Ex, 0); H: a=Hz(2), b=Hx(0)
  for (const [jplane, ns] of [[bx.j1, 1], [bx.j0, -1]]) {
    for (let k = bx.k0; k < bx.k1; k++) for (let i = bx.i0; i < bx.i1; i++) {
      push([xe[i], yb[jplane], ze[k]], dxc[i] * dzc[k],
        [0, ns, 0], [0, 0, 1], [1, 0, 0],
        A4([2, ezI(i, jplane - 1, k), ezI(i, jplane, k), ezI(i, jplane - 1, k + 1), ezI(i, jplane, k + 1)]),
        A4([0, exI(i, jplane - 1, k), exI(i + 1, jplane - 1, k), exI(i, jplane, k), exI(i + 1, jplane, k)]),
        [2, hzI(i, jplane - 1, k), hzI(i - 1, jplane - 1, k)],
        [0, hxI(i, jplane - 1, k), hxI(i, jplane - 1, k - 1)]);
    }
  }
  return {
    n: tbl.length / 16,
    tbl: Uint32Array.from(tbl),
    geom: Float32Array.from(geom),
  };
}

// DFT phasors of the recorded (V, I) series at one frequency — the
// same Goertzel recurrence and conventions as the band DFT below and
// DftProbe::dft: X = Σ x·e^(−iωt). Returns [[vr, vi], [ir, ii]].
function dftAtFreq(V, I, fhz, dt) {
  const wdt = 2 * Math.PI * fhz * dt;
  const cw = Math.cos(wdt), sw = Math.sin(wdt);
  let c = 1, s = 0, vr = 0, vi = 0, ir = 0, ii = 0;
  for (let n = 0; n < V.length; n++) {
    vr += V[n] * c; vi -= V[n] * s; ir += I[n] * c; ii -= I[n] * s;
    const cn = c * cw - s * sw; s = s * cw + c * sw; c = cn;
  }
  return [[vr, vi], [ir, ii]];
}

// Windowed Goertzel DFT of one record channel over steps [s0, s1):
// X = Σ w[k]·x[stride·(s0+k)+off]·e^(−iωt_k), t_k = k·dt (phase reference
// is the window start, the same for every channel in the window, so
// cross-channel phase differences inside a window are exact). hann=true
// applies a Hann window (early probe DFT only); otherwise rectangular.
// Same recurrence and conventions as dftAtFreq.
function dftWindowed(rec, stride, off, s0, s1, fhz, dt, hann) {
  const wdt = 2 * Math.PI * fhz * dt;
  const cw = Math.cos(wdt), sw = Math.sin(wdt);
  let c = 1, s = 0, re = 0, im = 0;
  const n = s1 - s0;
  for (let k = 0; k < n; k++) {
    const w = hann ? 0.5 * (1 - Math.cos(2 * Math.PI * k / (n - 1))) : 1;
    const v = rec[stride * (s0 + k) + off] * w;
    re += v * c; im -= v * s;
    const cn = c * cw - s * sw; s = s * cw + c * sw; c = cn;
  }
  return [re, im];
}

// Port-field probe index builder (round 8, bench v6.42): 12 Hy flat
// indices — 6 x-positions on the centreline (j = src j) × 2 k-levels
// straddling the patch sheet (kPatch−1 below, kPatch+1 above). Hy lives
// on x-planes (xb), so each target x picks the nearest xb plane and the
// ACTUAL sample x is reported in xMm (the analyzer's TM10 reference is
// evaluated at those positions). Feed target = the source-column centre
// xe[pcI]. Channel order is [x0_lo, x0_hi, x1_lo, x1_hi, ...].
// Targets (m): feed, −3, 0, +7, +13, −13 mm.
function portProbeIndices(G, srcCell) {
  const { NX, NY, xb, xe, zb } = G;
  const [pcI, pcJ] = srcCell;
  const kPatch = G.kPatch;
  // Fail loud on a dead geometry (round 8 v6.42: the page called
  // snyderGeom with the core's 10-arg signature, so xb was empty,
  // NX was NaN and every index collapsed to 0 — silently sampling
  // the domain corner). A real probe mesh has finite dims and
  // full-length plane arrays.
  if (!xb || !xe || !zb || !Number.isFinite(NX) || !Number.isFinite(NY) || !Number.isFinite(G.NZ) || !Number.isFinite(kPatch))
    throw new Error('port probe: geometry missing mesh arrays/dims');
  if (xb.length !== NX + 1 || xe.length !== NX) throw new Error('port probe: x-plane arrays do not match NX');
  const kLo = kPatch - 1, kHi = kPatch + 1;
  if (kLo < 0 || kHi > G.NZ) throw new Error('port probe k-levels outside grid');
  const targetsM = [xe[pcI], -0.003, 0, 0.007, 0.013, -0.013];
  const hyI = (i, j, k) => (k * NY + j) * (NX + 1) + i;
  const hyLen = (NX + 1) * NY * (G.NZ + 1);
  const idx = new Uint32Array(12), xMm = [], ijk = [];
  for (let t = 0; t < 6; t++) {
    let bi = 0, bd = Infinity;
    for (let i = 0; i <= NX; i++) {
      const d = Math.abs(xb[i] - targetsM[t]);
      if (d < bd) { bd = d; bi = i; }
    }
    xMm.push(+(xb[bi] * 1000).toFixed(4));
    idx[2 * t] = hyI(bi, pcJ, kLo); idx[2 * t + 1] = hyI(bi, pcJ, kHi);
    ijk.push([bi, pcJ, kLo], [bi, pcJ, kHi]);
  }
  for (let t = 0; t < 6; t++) if (!Number.isFinite(xMm[t])) throw new Error('port probe: NaN sample x');
  for (let q = 0; q < 12; q++) if (idx[q] === 0) throw new Error('port probe: zero index (dead geometry)');
  for (let q = 0; q < 12; q++) if (idx[q] >= hyLen) throw new Error('port probe index out of range');
  return { idx, xMm, ijk, kLo, kHi, zLoMm: +(zb[kLo] * 1000).toFixed(4), zHiMm: +(zb[kHi] * 1000).toFixed(4) };
}

// 2-D field map (round 9, bench v6.44): 9 x-positions x 5 y-positions
// = 45 sample points under the drive, the FDTD analogue of efs's
// round-15 fieldmap. Per point: Ez just below the patch sheet
// (kPatch-1, the Vc analogue), Hy straddling the sheet (kPatch-1 /
// kPatch+1, Jx = Hy_lo - Hy_hi), Ez at mid-substrate (kMid, the
// displacement analogue). Plus 9 centreline ground points: Hx/Hy
// straddling the ground sheet (kGround-1 / kGround+1, Jg). Point order
// is y-major: p = b*9 + a (b = y row, a = x column). x targets (m):
// -13, -10, -7 (feed column), -3, 0, +3, +7, +10, +13. y targets (m):
// -16, -8, 0, +8, +16. Ez uses xe/ye centres; Hy uses xb planes x ye
// centres; Hx uses xe centres x yb planes — so x indices are carried
// separately for xb (Hy/Hx) and xe (Ez), and the ground centreline is
// yb's exact y=0 plane for Hx but the source j (ye) for Hy.
function fieldMapIndices(G, srcCell) {
  const { NX, NY, xb, xe, yb, ye, zb, dxc, dyc } = G;
  const [pcI, pcJ] = srcCell;
  const kPatch = G.kPatch, kGround = G.kGround;
  // Fail loud on a dead geometry (same v6.42 lesson as the probe).
  if (!xb || !xe || !yb || !ye || !zb || !dxc || !dyc || !Number.isFinite(NX) || !Number.isFinite(NY) || !Number.isFinite(G.NZ) || !Number.isFinite(kPatch) || !Number.isFinite(kGround))
    throw new Error('field map: geometry missing mesh arrays/dims');
  if (xb.length !== NX + 1 || xe.length !== NX || yb.length !== NY + 1 || ye.length !== NY || dxc.length !== NX || dyc.length !== NY)
    throw new Error('field map: plane arrays do not match NX/NY');
  const kPlo = kPatch - 1, kPhi = kPatch + 1, kMid = (kGround + kPatch) / 2;
  const kGlo = kGround - 1, kGhi = kGround + 1;
  if (kPlo < 0 || kPhi > G.NZ || kGlo < 0 || kGhi > G.NZ || !Number.isInteger(kMid))
    throw new Error('field map k-levels outside grid');
  const xT = [-0.013, -0.010, -0.007, -0.003, 0, 0.003, 0.007, 0.010, 0.013];
  const yT = [-0.016, -0.008, 0, 0.008, 0.016];
  const ezI = (i, j, k) => (k * NY + j) * NX + i;
  const hyI = (i, j, k) => (k * NY + j) * (NX + 1) + i;
  const hxI = (i, j, k) => (k * (NY + 1) + j) * NX + i;
  const ezLen = NX * NY * (G.NZ + 1), hyLen = (NX + 1) * NY * (G.NZ + 1), hxLen = NX * (NY + 1) * (G.NZ + 1);
  const nearest = (arr, t) => { let bi = 0, bd = Infinity; for (let n = 0; n < arr.length; n++) { const d = Math.abs(arr[n] - t); if (d < bd) { bd = d; bi = n; } } return bi; };
  const xB = [], xE = [], yE = [], xMm = [], xMmE = [], yMm = [], dxMm = [], dyMm = [];
  for (let a = 0; a < 9; a++) {
    const ib = nearest(xb, xT[a]), ie = nearest(xe, xT[a]);
    xB.push(ib); xE.push(ie);
    xMm.push(+(xb[ib] * 1000).toFixed(4)); xMmE.push(+(xe[ie] * 1000).toFixed(4));
    dxMm.push(+(dxc[ie] * 1000).toFixed(4));
  }
  for (let b = 0; b < 5; b++) {
    const j = nearest(ye, yT[b]);
    yE.push(j); yMm.push(+(ye[j] * 1000).toFixed(4)); dyMm.push(+(dyc[j] * 1000).toFixed(4));
  }
  const gJ = nearest(yb, 0); // Hx ground centreline: yb plane at y=0
  const ez = new Uint32Array(90), hy = new Uint32Array(108), hx = new Uint32Array(18);
  for (let b = 0; b < 5; b++) for (let a = 0; a < 9; a++) {
    const p = b * 9 + a;
    ez[2 * p] = ezI(xE[a], yE[b], kPlo); ez[2 * p + 1] = ezI(xE[a], yE[b], kMid);
    hy[2 * p] = hyI(xB[a], yE[b], kPlo); hy[2 * p + 1] = hyI(xB[a], yE[b], kPhi);
  }
  for (let g = 0; g < 9; g++) {
    hy[90 + 2 * g] = hyI(xB[g], pcJ, kGlo); hy[90 + 2 * g + 1] = hyI(xB[g], pcJ, kGhi);
    hx[2 * g] = hxI(xE[g], gJ, kGlo); hx[2 * g + 1] = hxI(xE[g], gJ, kGhi);
  }
  for (let q = 0; q < 90; q++) if (ez[q] === 0 || ez[q] >= ezLen) throw new Error('field map Ez index out of range');
  for (let q = 0; q < 108; q++) if (hy[q] === 0 || hy[q] >= hyLen) throw new Error('field map Hy index out of range');
  for (let q = 0; q < 18; q++) if (hx[q] === 0 || hx[q] >= hxLen) throw new Error('field map Hx index out of range');
  for (let a = 0; a < 9; a++) if (!Number.isFinite(xMm[a]) || !Number.isFinite(xMmE[a]) || dxMm[a] <= 0) throw new Error('field map: bad x sample');
  for (let b = 0; b < 5; b++) if (!Number.isFinite(yMm[b]) || dyMm[b] <= 0) throw new Error('field map: bad y sample');
  return { ez, hy, hx, xMm, xMmE, yMm, yMmB: +(yb[gJ] * 1000).toFixed(4),
    xB, xE, yE, gJ, pcJ, kPlo, kPhi, kMid, kGlo, kGhi,
    zPloMm: +(zb[kPlo] * 1000).toFixed(4), zPhiMm: +(zb[kPhi] * 1000).toFixed(4),
    zMidMm: +(zb[kMid] * 1000).toFixed(4), zGloMm: +(zb[kGlo] * 1000).toFixed(4),
    zGhiMm: +(zb[kGhi] * 1000).toFixed(4), dxMm, dyMm };
}

// Box Poynting flux from read-back raw accumulators (port of
// Ntff::box_flux / flux_at; phasors scaled 2/N, H negated).
function ntffBoxFlux(acc, geom, nsamp, fi, steps) {
  const sc = 2 / steps;
  let total = 0;
  for (let si = 0; si < nsamp; si++) {
    const o = (fi * nsamp + si) * 8;
    const ea = [acc[o] * sc, acc[o + 1] * sc], eb = [acc[o + 2] * sc, acc[o + 3] * sc];
    const ha = [-acc[o + 4] * sc, -acc[o + 5] * sc], hb = [-acc[o + 6] * sc, -acc[o + 7] * sc];
    const g = si * 13;
    const n = [geom[g + 3], geom[g + 4], geom[g + 5]];
    const a = [geom[g + 6], geom[g + 7], geom[g + 8]];
    const b = [geom[g + 9], geom[g + 10], geom[g + 11]];
    const da = geom[g + 12];
    const E = [0, 1, 2].map(c => [ea[0] * a[c] + eb[0] * b[c], ea[1] * a[c] + eb[1] * b[c]]);
    const H = [0, 1, 2].map(c => [ha[0] * a[c] + hb[0] * b[c], ha[1] * a[c] + hb[1] * b[c]]);
    // S = E x conj(H); flux comp c uses Re of the cyclic products.
    const sx = E[1][0] * H[2][0] + E[1][1] * H[2][1] - (E[2][0] * H[1][0] + E[2][1] * H[1][1]);
    const sy = E[2][0] * H[0][0] + E[2][1] * H[0][1] - (E[0][0] * H[2][0] + E[0][1] * H[2][1]);
    const sz = E[0][0] * H[1][0] + E[0][1] * H[1][1] - (E[1][0] * H[0][0] + E[1][1] * H[0][1]);
    total += 0.5 * (sx * n[0] + sy * n[1] + sz * n[2]) * da;
  }
  return total;
}

// ---------------------------------------------------------------------------
// Solver runner: builds buffers + pipelines from SOLVER_SHADERS/SOLVER_USAGE
// (one minimal bind-group layout per entry point), then steps in the exact
// native order (gpu.rs GpuFdtd::run): H, CPML-H (face order), wire_update,
// E, CPML-E, tangential damping (only when config.tangentialRatio > 0),
// wire_deposit, PEC, source. Chunks of 64 steps per submission.
// ---------------------------------------------------------------------------
const SOLVER_ENTRIES = {
  h: ['update_hx', 'update_hy', 'update_hz'],
  e: ['update_ex', 'update_ey', 'update_ez'],
  cpml: ['cpml_e_x', 'cpml_e_y', 'cpml_e_z', 'cpml_h_x', 'cpml_h_y', 'cpml_h_z'],
  damp: ['damp_ex', 'damp_ey', 'damp_ez', 'damp_hx', 'damp_hy', 'damp_hz'],
  misc: ['wire_update', 'wire_deposit', 'pec_ex', 'pec_ey', 'pec_ez', 'source_step'],
  ntff: ['ntff_accum_e', 'ntff_accum_h', 'ntff_far'],
};
const BINDING_GROUP = b => (b === 0 || (b >= 2 && b <= 7)) ? 0 : (b >= 8 && b <= 16) ? 1 : (b === 1 || b === 17 || b === 18) ? 2 : 3;

async function coreSolver(job) {
  const cfg = Object.assign({ post: true, thick: true }, job.config || {});
  cfg.dampMode = dampModeOf(cfg); // effective mode; lands in result.config
  const steps = job.steps || 1000;
  const chunkMax = job.chunk || 64;
  log(`Solver job: patch=${cfg.patch || 'snyder'} post=${cfg.post} thick=${cfg.thick} wire=${!!cfg.wire} domain=${cfg.domainMM || 116}mm portSpan=${cfg.portSpan || 1} hardSrc=${cfg.hardSource ? 1 : 0} zgraded=${cfg.zgraded || 0} xygraded=${cfg.xygraded || '-'} xykeepout=${cfg.xykeepout || '-'} keepoutD=${cfg.keepoutD || 0.5}mm postRadius=${cfg.postRadius || 1} thirdsRule=${cfg.thirdsRule ? 'on' : 'off'} thirdsShort=${cfg.thirdsShort ? 'on' : 'off'} portProbe=${cfg.portProbe ? 'on' : 'off'} fieldMap=${cfg.fieldMap ? 'on' : 'off'} airGap=${cfg.airGapMM !== undefined ? cfg.airGapMM : 7.2}mm blendMode=${cfg.blendMode || 0} tangentialR=${cfg.tangentialRatio || 0} dampMode=${cfg.dampMode}, ${steps} steps — building geometry…`);
  const tBuild = performance.now();
  const B = buildSnyderSolver(cfg);
  log(`Geometry built in ${((performance.now() - tBuild) / 1000).toFixed(1)} s. src cell ${B.checksums.srcCell}, dt=${B.checksums.dt.toExponential(4)}`);
  // Port-field probe (round 8, bench v6.42): 12 Hy samples on the patch
  // centreline straddling the sheet (see portProbeIndices). Indices are
  // computed from the mesh; the probe buffer always exists (zeros when
  // off) so the source_step bind-group layout stays valid.
  const PORT_PROBE = !!cfg.portProbe;
  let probeGeom = null;
  if (PORT_PROBE) {
    const Gp = snyderGeom(cfg.zref3 ? 'zref3' : cfg.zref2 ? 'zref2' : cfg.zref ? 'zref' : '', cfg.cfl, cfg.zgraded, cfg.xygraded, cfg.xykeepout, cfg.patch, cfg.thirdsRule, cfg.keepoutD, cfg.thirdsShort, cfg.airGapMM);
    probeGeom = portProbeIndices(Gp, B.checksums.srcCell);
    log(`Port probe: ${probeGeom.xMm.map(x => x.toFixed(2)).join('/')} mm, k ${probeGeom.kLo}/${probeGeom.kHi} (z ${probeGeom.zLoMm}/${probeGeom.zHiMm} mm)`);
  }
  // 2-D field map (round 9, bench v6.44): 45 Ez/Hy samples + 9 ground
  // points (see fieldMapIndices). Mutually exclusive with the port
  // probe — both would write the same record channels. Indices are
  // computed from the mesh; the map buffers always exist (zeros when
  // off) so the source_step bind-group layout stays valid.
  const FIELD_MAP = !!cfg.fieldMap;
  if (FIELD_MAP && PORT_PROBE) throw new Error('fieldMap and portProbe are mutually exclusive');
  let fmapGeom = null;
  if (FIELD_MAP) {
    const Gm = snyderGeom(cfg.zref3 ? 'zref3' : cfg.zref2 ? 'zref2' : cfg.zref ? 'zref' : '', cfg.cfl, cfg.zgraded, cfg.xygraded, cfg.xykeepout, cfg.patch, cfg.thirdsRule, cfg.keepoutD, cfg.thirdsShort, cfg.airGapMM);
    fmapGeom = fieldMapIndices(Gm, B.checksums.srcCell);
    log(`Field map: ${fmapGeom.xMm.map(x => x.toFixed(2)).join('/')} mm x ${fmapGeom.yMm.map(y => y.toFixed(2)).join('/')} mm, kPatch ${fmapGeom.kPlo}/${fmapGeom.kPhi} kMid ${fmapGeom.kMid} kGnd ${fmapGeom.kGlo}/${fmapGeom.kGhi}`);
  }
  const { NX, NY, NZ } = B.dims;
  const S = B.sizes;
  const usageRW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const usageRO = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const mkBuf = (label, size, usage) => device.createBuffer({ label, size, usage });
  const putBuf = (label, data, usage) => {
    const b = mkBuf(label, data.byteLength, usage);
    device.queue.writeBuffer(b, 0, data);
    return b;
  };
  const fieldBufs = [2, 3, 4, 5, 6, 7].map((b, i) =>
    mkBuf('field' + b, [S.ex, S.ey, S.ez, S.hx, S.hy, S.hz][i] * 4, usageRW));
  const bufByBinding = {};
  [2, 3, 4, 5, 6, 7].forEach((b, i) => { bufByBinding[b] = fieldBufs[i]; });
  bufByBinding[8] = putBuf('ca_x', B.ca[0], usageRO);
  bufByBinding[9] = putBuf('ca_y', B.ca[1], usageRO);
  bufByBinding[10] = putBuf('ca_z', B.ca[2], usageRO);
  bufByBinding[11] = putBuf('cb_x', B.cb[0], usageRO);
  bufByBinding[12] = putBuf('cb_y', B.cb[1], usageRO);
  bufByBinding[13] = putBuf('cb_z', B.cb[2], usageRO);
  bufByBinding[14] = putBuf('pec_x', B.pec[0], usageRO);
  bufByBinding[15] = putBuf('pec_y', B.pec[1], usageRO);
  bufByBinding[16] = putBuf('pec_z', B.pec[2], usageRO);
  bufByBinding[17] = putBuf('coeff', B.coeff, usageRO);
  bufByBinding[18] = mkBuf('psi', B.psiLen * 4, usageRW);
  // Wire state (binding 19): currents (nseg) + node charges (nnodes);
  // sized from the params — the old hardcoded 4 words silently dropped
  // every wire write past index 3 (WebGPU robust buffer access), which
  // would leave the wire's node charges at zero. No-wire jobs keep 4.
  const wireWords = Math.max(4, (B.params.wireNseg || 0) + (B.params.wireNnodes || 0));
  bufByBinding[19] = putBuf('wire', new Float32Array(wireWords), usageRW);
  bufByBinding[20] = putBuf('state', new Uint32Array([0, 0, FIELD_MAP ? 2 : PORT_PROBE ? 1 : 0, 0]), usageRW);
  bufByBinding[21] = mkBuf('record', (FIELD_MAP ? 220 : PORT_PROBE ? 16 : 4) * steps * 4, usageRW);
  // Port-field probe indices (binding 38): always bound (zeros when the
  // probe is off) so the source_step layout stays valid. Binding 22 is
  // NTFF's ntff_tbl — the probe deliberately does NOT use it.
  bufByBinding[38] = putBuf('probe_idx', probeGeom ? probeGeom.idx : new Uint32Array(12), usageRO);
  // 2-D field-map indices (bindings 39/40/41): always bound (zeros when
  // the map is off) so the source_step layout stays valid.
  bufByBinding[39] = putBuf('fmap_ez', fmapGeom ? fmapGeom.ez : new Uint32Array(90), usageRO);
  bufByBinding[40] = putBuf('fmap_hy', fmapGeom ? fmapGeom.hy : new Uint32Array(108), usageRO);
  bufByBinding[41] = putBuf('fmap_hx', fmapGeom ? fmapGeom.hx : new Uint32Array(18), usageRO);
  // Tangential damping factors (binding 28, group 3) — present only
  // when config.tangentialRatio > 0.
  const DAMP = !!B.dampFac;
  if (DAMP) bufByBinding[28] = putBuf('damp_fac', B.dampFac, usageRO);
  // Graded-mesh buffers (group 3): z (29/30/31) and x/y (32-37).
  // Created unconditionally — the pipeline layouts reference them
  // for uniform and graded meshes alike.
  bufByBinding[29] = putBuf('dzc', B.dzc, usageRO);
  bufByBinding[30] = putBuf('idzc', B.idzc, usageRO);
  bufByBinding[31] = putBuf('idzn', B.idzn, usageRO);
  bufByBinding[32] = putBuf('dxc', B.dxc, usageRO);
  bufByBinding[33] = putBuf('idxc', B.idxc, usageRO);
  bufByBinding[34] = putBuf('idxn', B.idxn, usageRO);
  bufByBinding[35] = putBuf('dyc', B.dyc, usageRO);
  bufByBinding[36] = putBuf('idyc', B.idyc, usageRO);
  bufByBinding[37] = putBuf('idyn', B.idyn, usageRO);
  const paramsBuf = mkBuf('params', 128, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(paramsBuf, 0, paramsBytes(B.params));
  bufByBinding[0] = paramsBuf;
  const faceBuf = mkBuf('faces', 6 * 256, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  {
    const fb = new ArrayBuffer(6 * 256);
    const dv = new DataView(fb);
    B.faceWords.forEach((w, fi) => w.forEach((x, wi) => dv.setUint32(fi * 256 + wi * 4, x, true)));
    device.queue.writeBuffer(faceBuf, 0, fb);
  }
  bufByBinding[1] = faceBuf;

  // NTFF setup (job.ntff = { freqs: [Hz...], box: {i0,i1,j0,j1,k0,k1} }).
  let NT = null;
  if (job.ntff) {
    const G = snyderGeom(cfg.zref3 ? 'zref3' : cfg.zref2 ? 'zref2' : cfg.zref ? 'zref' : '', cfg.cfl, cfg.zgraded, cfg.xygraded, cfg.xykeepout, cfg.patch, cfg.thirdsRule, cfg.keepoutD, cfg.thirdsShort, cfg.airGapMM);
    const bx = Object.assign({ i0: 13, i1: 219, j0: 13, j1: 219, k0: 13, k1: 48 }, job.ntff.box || {});
    const freqs = job.ntff.freqs || [2.00e9, 2.01e9, 2.02e9, 2.03e9];
    const T = buildNtffTables(G, bx);
    NT = { freqs, nsamp: T.n, geom: T.geom, nth: 91, nph: 180 };
    bufByBinding[22] = putBuf('ntff_tbl', T.tbl, usageRO);
    bufByBinding[23] = mkBuf('ntff_acc', freqs.length * T.n * 8 * 4, usageRW);
    bufByBinding[24] = putBuf('ntff_geom', T.geom, usageRO);
    bufByBinding[25] = mkBuf('ntff_far', NT.nth * NT.nph * 4, usageRW);
    const nuBuf = mkBuf('ntff_u', 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    {
      const ab = new ArrayBuffer(32); const dv = new DataView(ab);
      dv.setFloat32(0, B.dims.dt, true);
      dv.setUint32(4, freqs.length, true);
      dv.setUint32(8, T.n, true);
      freqs.forEach((f, i) => dv.setFloat32(16 + 4 * i, 2 * Math.PI * f, true));
      device.queue.writeBuffer(nuBuf, 0, ab);
    }
    bufByBinding[26] = nuBuf;
    bufByBinding[27] = mkBuf('ntff_fu', 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    log(`NTFF: ${T.n} samples, freqs ${freqs.map(f => (f / 1e9).toFixed(2)).join('/')} GHz`);
  }

  // Shader modules + compilation check.
  const modules = {};
  for (const key of Object.keys(SOLVER_ENTRIES)) {
    const mod = device.createShaderModule({ code: SOLVER_SHADERS[key], label: 'solver-' + key });
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter(m => m.type === 'error');
    info.messages.filter(m => m.type === 'warning')
      .forEach(m => log(`WGSL[${key}] warning (line ${m.lineNum}): ${m.message}`));
    if (errs.length) throw new Error(`WGSL[${key}] compile error: ` +
      errs.map(m => 'line ' + m.lineNum + ': ' + m.message).join('; '));
    modules[key] = mod;
  }
  // Pipelines with per-entry-point minimal layouts.
  const emptyLayout = device.createBindGroupLayout({ entries: [] });
  const pipes = {};
  for (const [key, entries] of Object.entries(SOLVER_ENTRIES)) {
    if (key === 'ntff' && !NT) continue; // NTFF buffers exist only for ntff jobs
    if (key === 'damp' && !DAMP) continue; // damp buffer exists only when R > 0
    for (const entry of entries) {
      const names = SOLVER_USAGE[key][entry];
      const groupLayouts = [], groupEntries = [[], [], [], []];
      for (let g = 0; g < 4; g++) {
        const inGroup = names.filter(n => BINDING_GROUP(SOLVER_DECL[n].binding) === g);
        if (!inGroup.length) { groupLayouts.push(emptyLayout); continue; }
        groupLayouts.push(device.createBindGroupLayout({
          entries: inGroup.map(n => {
            const d = SOLVER_DECL[n];
            return {
              binding: d.binding, visibility: GPUShaderStage.COMPUTE,
              buffer: d.kind === 'uniform'
                ? (d.binding === 1 ? { type: 'uniform', hasDynamicOffset: true } : { type: 'uniform' })
                : { type: d.rw ? 'storage' : 'read-only-storage' },
            };
          }),
        }));
        for (const n of inGroup) {
          const d = SOLVER_DECL[n];
          groupEntries[g].push({
            binding: d.binding,
            resource: d.binding === 1
              ? { buffer: faceBuf, offset: 0, size: 32 }
              : { buffer: bufByBinding[d.binding] },
          });
        }
      }
      const layout = device.createPipelineLayout({ bindGroupLayouts: groupLayouts });
      const pipe = device.createComputePipeline({
        layout, compute: { module: modules[key], entryPoint: entry } });
      const groups = groupEntries.map((ents, g) => ents.length
        ? device.createBindGroup({ layout: groupLayouts[g], entries: ents }) : null);
      pipes[entry] = { pipe, groups };
    }
  }
  const setP = (pass, name, faceIdx) => {
    const P = pipes[name];
    pass.setPipeline(P.pipe);
    for (let g = 0; g < 4; g++) {
      if (!P.groups[g]) continue;
      if (g === 2 && faceIdx !== undefined) pass.setBindGroup(g, P.groups[g], [faceIdx * 256]);
      else pass.setBindGroup(g, P.groups[g]);
    }
  };
  const wg3 = (x, y, z) => [Math.ceil(x / 8), Math.ceil(y / 8), Math.ceil(z / 4)];
  const dimsH = [wg3(NX, NY + 1, NZ + 1), wg3(NX + 1, NY, NZ + 1), wg3(NX + 1, NY + 1, NZ)];
  const dimsE = [wg3(NX + 1, NY, NZ), wg3(NX, NY + 1, NZ), wg3(NX, NY, NZ + 1)];
  const faceDisp = B.faceWords.map(w => wg3(w[4], w[3], w[2]));
  const pecDisp = [S.ex, S.ey, S.ez].map(s => [Math.min(Math.ceil(s / 256), 65535), 1, 1]);
  const disp = (pass, d) => pass.dispatchWorkgroups(d[0], d[1], d[2]);

  log(`Solver: running ${steps} steps…`);
  const t0 = performance.now();
  let done = 0;
  while (done < steps) {
    if (stopRequested) { log(`Solver stopped at step ${done}.`); break; }
    const n = Math.min(chunkMax, steps - done);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (let s = 0; s < n; s++) {
      setP(pass, 'update_hx'); disp(pass, dimsH[0]);
      setP(pass, 'update_hy'); disp(pass, dimsH[1]);
      setP(pass, 'update_hz'); disp(pass, dimsH[2]);
      for (let fi = 0; fi < 6; fi++) { setP(pass, 'cpml_h_' + 'xyz'[B.faceWords[fi][0]], fi); disp(pass, faceDisp[fi]); }
      setP(pass, 'wire_update'); pass.dispatchWorkgroups(1, 1, 1);
      setP(pass, 'update_ex'); disp(pass, dimsE[0]);
      setP(pass, 'update_ey'); disp(pass, dimsE[1]);
      setP(pass, 'update_ez'); disp(pass, dimsE[2]);
      for (let fi = 0; fi < 6; fi++) { setP(pass, 'cpml_e_' + 'xyz'[B.faceWords[fi][0]], fi); disp(pass, faceDisp[fi]); }
      if (DAMP) {
        setP(pass, 'damp_ex'); disp(pass, dimsE[0]);
        setP(pass, 'damp_ey'); disp(pass, dimsE[1]);
        setP(pass, 'damp_ez'); disp(pass, dimsE[2]);
        setP(pass, 'damp_hx'); disp(pass, dimsH[0]);
        setP(pass, 'damp_hy'); disp(pass, dimsH[1]);
        setP(pass, 'damp_hz'); disp(pass, dimsH[2]);
      }
      setP(pass, 'wire_deposit'); pass.dispatchWorkgroups(1, 1, 1);
      setP(pass, 'pec_ex'); disp(pass, pecDisp[0]);
      setP(pass, 'pec_ey'); disp(pass, pecDisp[1]);
      setP(pass, 'pec_ez'); disp(pass, pecDisp[2]);
      setP(pass, 'source_step'); pass.dispatchWorkgroups(1, 1, 1);
      if (NT) {
        const nd = Math.ceil(NT.nsamp / 256);
        setP(pass, 'ntff_accum_e'); pass.dispatchWorkgroups(nd, 1, 1);
        setP(pass, 'ntff_accum_h'); pass.dispatchWorkgroups(nd, 1, 1);
      }
    }
    pass.end();
    device.queue.submit([enc.finish()]);
    done += n;
    await device.queue.onSubmittedWorkDone();
    const el = (performance.now() - t0) / 1000;
    log(`Solver: step ${done}/${steps} (${(NX * NY * NZ * done / el / 1e6).toFixed(1)} Mcell/s)`);
  }
  const seconds = (performance.now() - t0) / 1000;
  // Readback: record buffer + Ez checksum.
  async function readback(buf, count) {
    const staging = device.createBuffer({
      size: count * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(buf, 0, staging, 0, count * 4);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap(); staging.destroy();
    return out;
  }
  const rec = await readback(bufByBinding[21], (FIELD_MAP ? 220 : PORT_PROBE ? 16 : 4) * done);
  const ez = await readback(bufByBinding[4], S.ez);
  let ezAbsSum = 0;
  for (let i = 0; i < ez.length; i++) ezAbsSum += Math.abs(ez[i]);
  // Ez diagnostics (v6.2): localize the field mass — argmax cell, the
  // CPML-shell vs interior split, per-k slab sums, and the top coarse
  // blocks. Readback-only; the solver kernels are untouched. Built for
  // the late-time-instability hunt (a localized parasitic mode grows
  // past ~14 ns in the Snyder configuration).
  const ezDiag = (() => {
    const Gd = snyderGeom(cfg.zref3 ? 'zref3' : cfg.zref2 ? 'zref2' : cfg.zref ? 'zref' : '', cfg.cfl, cfg.zgraded, cfg.xygraded, cfg.xykeepout, cfg.patch, cfg.thirdsRule, cfg.keepoutD, cfg.thirdsShort, cfg.airGapMM);
    const NPML = 12;
    let amIdx = 0, amVal = 0, sumPml = 0, sumInt = 0;
    const kSums = new Float64Array(NZ + 1);
    const NB = 8, nbx = Math.ceil(NX / NB), nby = Math.ceil(NY / NB), nbk = Math.ceil((NZ + 1) / NB);
    const blocks = new Float64Array(nbx * nby * nbk);
    for (let idx = 0; idx < ez.length; idx++) {
      const a = Math.abs(ez[idx]);
      if (a > amVal) { amVal = a; amIdx = idx; }
      const i = idx % NX;
      const jk = (idx / NX) | 0;
      const j = jk % NY;
      const k = (jk / NY) | 0;
      kSums[k] += a;
      if (i < NPML || i >= NX - NPML || j < NPML || j >= NY - NPML || k < NPML || k > NZ - NPML) sumPml += a;
      else sumInt += a;
      blocks[(((k / NB) | 0) * nby + ((j / NB) | 0)) * nbx + ((i / NB) | 0)] += a;
    }
    const ai = amIdx % NX, ajk = (amIdx / NX) | 0, aj = ajk % NY, ak = (ajk / NY) | 0;
    const top = [...blocks.entries()].sort((p, q) => q[1] - p[1]).slice(0, 8)
      .map(([b, s]) => ({ b: [b % nbx, ((b / nbx) | 0) % nby, (b / (nbx * nby)) | 0], sum: s }));
    return {
      argmax: {
        ijk: [ai, aj, ak], value: amVal,
        xyz_mm: [
          +((Gd.X0 + ai * Gd.DX) * 1e3).toFixed(2),
          +((Gd.Y0 + (aj + 0.5) * Gd.DY) * 1e3).toFixed(2),
          +((Gd.zb[ak]) * 1e3).toFixed(2),
        ],
        inPml: ai < NPML || ai >= NX - NPML || aj < NPML || aj >= NY - NPML || ak < NPML || ak > NZ - NPML,
        zBand: ak < Gd.kGround ? 'below-ground' : ak <= Gd.kPatch ? 'substrate' : 'above-patch',
      },
      sumPml, sumInt,
      kSums: [...kSums],
      topBlocks: top,
      geom: { kGround: Gd.kGround, kPatch: Gd.kPatch },
    };
  })();
  // Record stride: 16 wide when the port probe is on (4 base channels +
  // 12 Hy probe values), else the usual 4 (matches the page, which fixed
  // the core's stale stride-3 readback when the 4th channel landed).
  const REC = FIELD_MAP ? 220 : PORT_PROBE ? 16 : 4;
  const V = new Float64Array(done), I = new Float64Array(done), Iloop = new Float64Array(done);
  let sumAbsV = 0, sumAbsI = 0, sumAbsIloop = 0, maxAbsV = 0, maxAbsIloop = 0;
  for (let s = 0; s < done; s++) {
    V[s] = rec[REC * s]; I[s] = rec[REC * s + 1]; Iloop[s] = rec[REC * s + 2];
    sumAbsV += Math.abs(V[s]); sumAbsI += Math.abs(I[s]); sumAbsIloop += Math.abs(Iloop[s]);
    if (Math.abs(V[s]) > maxAbsV) maxAbsV = Math.abs(V[s]);
    if (Math.abs(Iloop[s]) > maxAbsIloop) maxAbsIloop = Math.abs(Iloop[s]);
  }
  let tailMax = 0;
  for (let s = Math.max(0, done - 100); s < done; s++) tailMax = Math.max(tailMax, Math.abs(V[s]));
  // NTFF evaluation: far-field per frequency on the GPU, flux +
  // sphere integration + accepted power in JS (mirrors snyder_ntff.rs).
  let ntffResults = null, ntffProbe = null;
  if (NT) {
    const acc = await readback(bufByBinding[23], NT.freqs.length * NT.nsamp * 8);
    const scale = 2 / done;
    ntffResults = [];
    for (let fi = 0; fi < NT.freqs.length; fi++) {
      const f = NT.freqs[fi];
      {
        const ab = new ArrayBuffer(32); const dv = new DataView(ab);
        dv.setUint32(0, fi, true); dv.setUint32(4, NT.nsamp, true);
        dv.setUint32(8, NT.nth, true); dv.setUint32(12, NT.nph, true);
        dv.setFloat32(16, 2 * Math.PI * f / 299792458.0, true);
        dv.setFloat32(20, scale, true);
        device.queue.writeBuffer(bufByBinding[27], 0, ab);
      }
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      setP(pass, 'ntff_far');
      pass.dispatchWorkgroups(Math.ceil(NT.nph / 16), Math.ceil(NT.nth / 16), 1);
      pass.end();
      device.queue.submit([enc.finish()]);
      const U = await readback(bufByBinding[25], NT.nth * NT.nph);
      let prad = 0, umax = 0, atT = 0;
      const dth = Math.PI / (NT.nth - 1), dph = 2 * Math.PI / NT.nph;
      for (let ti = 0; ti < NT.nth; ti++) {
        const wt = (ti === 0 || ti === NT.nth - 1) ? 0.5 : 1;
        const th = Math.PI * ti / (NT.nth - 1);
        for (let pi = 0; pi < NT.nph; pi++) {
          const uu = U[ti * NT.nph + pi];
          prad += uu * Math.sin(th) * wt * dth * dph;
          if (uu > umax) { umax = uu; atT = th; }
        }
      }
      const flux = ntffBoxFlux(acc, NT.geom, NT.nsamp, fi, done);
      const [[vr, vi], [ir, ii]] = dftAtFreq(V, I, f, B.dims.dt);
      const pAcc = 0.5 * scale * scale * (vr * ir + vi * ii);
      const dlin = 4 * Math.PI * umax / prad;
      const gain = 4 * Math.PI * umax / pAcc;
      ntffResults.push({
        freqMHz: +(f / 1e6).toFixed(1), pAcc, flux, prad,
        eff: +(prad / pAcc).toFixed(4),
        dmaxDbi: +(10 * Math.log10(dlin)).toFixed(2),
        gainDbi: +(10 * Math.log10(gain)).toFixed(2),
        thetaMaxDeg: +(atT * 180 / Math.PI).toFixed(1),
        fluxOverPrad: +(flux / prad).toFixed(3),
      });
    }
    // Parity-gate probe: scaled phasors (H negated) of a few samples
    // at freq 0 + raw |acc| sums per frequency.
    const probeIdx = [0, 1, 1000, 50000, NT.nsamp - 1];
    ntffProbe = {
      samples: probeIdx.map(si => {
        const o = si * 8; // freq 0 block
        const ph = [];
        for (let c = 0; c < 4; c++) {
          let re = acc[o + c * 2] * scale, im = acc[o + c * 2 + 1] * scale;
          if (c >= 2) { re = -re; im = -im; }
          ph.push([+re.toFixed(6), +im.toFixed(6)]);
        }
        return [si, ph];
      }),
      accAbsSum: NT.freqs.map((_, fi) => {
        let s = 0;
        for (let i = fi * NT.nsamp * 8; i < (fi + 1) * NT.nsamp * 8; i++) s += Math.abs(acc[i]);
        return +s.toExponential(5);
      }),
    };
  }
  // DFT (Goertzel recurrence, mirrors DftProbe::dft); band from the job
  // (default 2000..3000 MHz in 101 points).
  const fA = (job.freqs && job.freqs[0]) || 2.0e9;
  const fB = (job.freqs && job.freqs[1]) || 3.0e9;
  const nF = (job.freqs && job.freqs[2]) || 101;
  const zin = [];
  for (let m = 0; m < nF; m++) {
    const fhz = fA + (fB - fA) * (nF === 1 ? 0 : m / (nF - 1));
    const wdt = 2 * Math.PI * fhz * B.dims.dt;
    const cw = Math.cos(wdt), sw = Math.sin(wdt);
    let c = 1, s = 0, vr = 0, vi = 0, ir = 0, ii = 0;
    for (let n = 0; n < done; n++) {
      vr += V[n] * c; vi -= V[n] * s; ir += I[n] * c; ii -= I[n] * s;
      const cn = c * cw - s * sw; s = s * cw + c * sw; c = cn;
    }
    const den = ir * ir + ii * ii;
    const zr = den > 0 ? (vr * ir + vi * ii) / den : 0;
    const zi = den > 0 ? (vi * ir - vr * ii) / den : 0;
    const gr = (zr - 50) * (zr + 50) + zi * zi, gi = 2 * 50 * zi; // (Z-50)/(Z+50) num
    const gd = (zr + 50) * (zr + 50) + zi * zi;
    const gmag = gd > 0 ? Math.sqrt((gr * gr + gi * gi)) / gd : 0;
    zin.push([+(fhz / 1e6).toFixed(0), +zr.toFixed(3), +zi.toFixed(3),
              +(20 * Math.log10(Math.max(gmag, 1e-12))).toFixed(2)]);
  }
  // Loop-current extraction (experiment 3, bench v6.31): the same band
  // DFT over (V, Iloop) — the Ampere-loop current recorded alongside
  // the delivered current on the same run, so the two extractions can
  // be compared directly. The primary zin above is untouched.
  const zinLoop = [];
  for (let m = 0; m < nF; m++) {
    const fhz = fA + (fB - fA) * (nF === 1 ? 0 : m / (nF - 1));
    const wdt = 2 * Math.PI * fhz * B.dims.dt;
    const cw = Math.cos(wdt), sw = Math.sin(wdt);
    let c = 1, s = 0, vr = 0, vi = 0, ir = 0, ii = 0;
    for (let n = 0; n < done; n++) {
      vr += V[n] * c; vi -= V[n] * s; ir += Iloop[n] * c; ii -= Iloop[n] * s;
      const cn = c * cw - s * sw; s = s * cw + c * sw; c = cn;
    }
    const den = ir * ir + ii * ii;
    const zr = den > 0 ? (vr * ir + vi * ii) / den : 0;
    const zi = den > 0 ? (vi * ir - vr * ii) / den : 0;
    const gr = (zr - 50) * (zr + 50) + zi * zi, gi = 2 * 50 * zi; // (Z-50)/(Z+50) num
    const gd = (zr + 50) * (zr + 50) + zi * zi;
    const gmag = gd > 0 ? Math.sqrt((gr * gr + gi * gi)) / gd : 0;
    zinLoop.push([+(fhz / 1e6).toFixed(0), +zr.toFixed(3), +zi.toFixed(3),
              +(20 * Math.log10(Math.max(gmag, 1e-12))).toFixed(2)]);
  }
  // Port-field probe DFT (round 8): Goertzel-DFT each of the 12 Hy
  // channels at f0 — the FIRST X=0 crossing of the zin table, same
  // interpolation as the offline analyzer, so host and analyzer agree
  // exactly — over an EARLY window (steps 0..30000: drive + early
  // ringdown, Hann window) and a LATE window (steps 150000..199000:
  // pure ringdown, rectangular). No 2380 MHz reference set: the
  // analyzer's schema is f0-only (design-doc deviation, recorded in
  // the round-8 leg note). Jx = Hy_lo − Hy_hi per x is formed offline.
  let portProbe = null;
  if (PORT_PROBE) {
    let f0MHz = null;
    for (let m = 0; m + 1 < zin.length; m++) {
      const [fa, Ra, Xa] = zin[m], [fb, Rb, Xb] = zin[m + 1];
      if (Xa === 0) { f0MHz = fa; break; }
      if (Xa * Xb < 0) { const t = -Xa / (Xb - Xa); f0MHz = fa + t * (fb - fa); break; }
    }
    const f0Hz = (f0MHz !== null ? f0MHz : 2433.07) * 1e6;
    const winEarly = [0, Math.min(30000, done)];
    const winLate = done > 150000 ? [150000, Math.min(199000, done)] : null;
    const rnd6 = ([re, im]) => [+re.toFixed(6), +im.toFixed(6)];
    const dftWin = (s0, s1, hann) => {
      const lo = [], hi = [];
      for (let t = 0; t < 6; t++) {
        lo.push(rnd6(dftWindowed(rec, 16, 4 + 2 * t, s0, s1, f0Hz, B.dims.dt, hann)));
        hi.push(rnd6(dftWindowed(rec, 16, 4 + 2 * t + 1, s0, s1, f0Hz, B.dims.dt, hann)));
      }
      return { hyLo: lo, hyHi: hi };
    };
    portProbe = {
      on: true, x_mm: probeGeom.xMm, ijk: probeGeom.ijk,
      kLo: probeGeom.kLo, kHi: probeGeom.kHi,
      zLoMm: probeGeom.zLoMm, zHiMm: probeGeom.zHiMm,
      f0MHz: f0MHz !== null ? +f0MHz.toFixed(2) : null,
      winEarly, winLate,
      early: dftWin(winEarly[0], winEarly[1], true),
      late: winLate ? dftWin(winLate[0], winLate[1], false) : null,
    };
    log(`Port probe: f0=${portProbe.f0MHz} MHz, early |Jx| computed offline from ${winEarly}, late ${winLate ? winLate.join('-') : 'n/a'}`);
  }
  // 2-D field map (round 9): Goertzel DFTs of every map channel at f0
  // (first X=0 crossing of zin, fallback 2433.07 MHz — same as the
  // probe), over the same EARLY [0,30000] Hann and LATE [150000,199000]
  // rect windows. Jx = Hy_lo - Hy_hi and Jg are formed offline.
  let fieldMap = null;
  if (FIELD_MAP) {
    let f0MHz = null;
    for (let m = 0; m + 1 < zin.length; m++) {
      const [fa, Ra, Xa] = zin[m], [fb, Rb, Xb] = zin[m + 1];
      if (Xa === 0) { f0MHz = fa; break; }
      if (Xa * Xb < 0) { const t = -Xa / (Xb - Xa); f0MHz = fa + t * (fb - fa); break; }
    }
    const f0Hz = (f0MHz !== null ? f0MHz : 2433.07) * 1e6;
    const winEarly = [0, Math.min(30000, done)];
    const winLate = done > 150000 ? [150000, Math.min(199000, done)] : null;
    const rnd6 = ([re, im]) => [+re.toFixed(6), +im.toFixed(6)];
    const dftWin = (s0, s1, hann) => {
      const ez = [], hyLo = [], hyHi = [], ezMid = [];
      for (let p = 0; p < 45; p++) {
        ez.push(rnd6(dftWindowed(rec, 220, 4 + 4 * p, s0, s1, f0Hz, B.dims.dt, hann)));
        hyLo.push(rnd6(dftWindowed(rec, 220, 5 + 4 * p, s0, s1, f0Hz, B.dims.dt, hann)));
        hyHi.push(rnd6(dftWindowed(rec, 220, 6 + 4 * p, s0, s1, f0Hz, B.dims.dt, hann)));
        ezMid.push(rnd6(dftWindowed(rec, 220, 7 + 4 * p, s0, s1, f0Hz, B.dims.dt, hann)));
      }
      const gHxLo = [], gHxHi = [], gHyLo = [], gHyHi = [];
      for (let g = 0; g < 9; g++) {
        gHxLo.push(rnd6(dftWindowed(rec, 220, 184 + 4 * g, s0, s1, f0Hz, B.dims.dt, hann)));
        gHxHi.push(rnd6(dftWindowed(rec, 220, 185 + 4 * g, s0, s1, f0Hz, B.dims.dt, hann)));
        gHyLo.push(rnd6(dftWindowed(rec, 220, 186 + 4 * g, s0, s1, f0Hz, B.dims.dt, hann)));
        gHyHi.push(rnd6(dftWindowed(rec, 220, 187 + 4 * g, s0, s1, f0Hz, B.dims.dt, hann)));
      }
      // Delivered-current phasor (record channel 1, i_src) at f0 in the
      // same window — the |I_pin| normalizer for rho_D and S_g offline.
      // Same window and phase reference as the map channels, so the
      // ratios are meaningful.
      return { ez, hyLo, hyHi, ezMid, gHxLo, gHxHi, gHyLo, gHyHi,
        iSrc: rnd6(dftWindowed(rec, 220, 1, s0, s1, f0Hz, B.dims.dt, hann)) };
    };
    fieldMap = {
      on: true, x_mm: fmapGeom.xMm, x_mm_ez: fmapGeom.xMmE, y_mm: fmapGeom.yMm, y_mm_gnd: fmapGeom.yMmB,
      kPlo: fmapGeom.kPlo, kPhi: fmapGeom.kPhi, kMid: fmapGeom.kMid, kGlo: fmapGeom.kGlo, kGhi: fmapGeom.kGhi,
      zPloMm: fmapGeom.zPloMm, zPhiMm: fmapGeom.zPhiMm, zMidMm: fmapGeom.zMidMm, zGloMm: fmapGeom.zGloMm, zGhiMm: fmapGeom.zGhiMm,
      dxMm: fmapGeom.dxMm, dyMm: fmapGeom.dyMm,
      f0MHz: f0MHz !== null ? +f0MHz.toFixed(2) : null,
      winEarly, winLate,
      early: dftWin(winEarly[0], winEarly[1], true),
      late: winLate ? dftWin(winLate[0], winLate[1], false) : null,
    };
    log(`Field map: f0=${fieldMap.f0MHz} MHz, early |Ez|/|Jx| computed offline from ${winEarly}, late ${winLate ? winLate.join('-') : 'n/a'}`);
  }
  Object.values(bufByBinding).forEach(b => b.destroy());
  const result = {
    job: 'solver', config: cfg, steps: done, seconds,
    mcellPerSec: NX * NY * NZ * done / seconds / 1e6,
    checksums: B.checksums,
    series: { sumAbsV, sumAbsI, sumAbsIloop, maxAbsV, maxAbsIloop, lastV: V[done - 1], lastI: I[done - 1], lastIloop: Iloop[done - 1],
              tailRatio: maxAbsV > 0 ? tailMax / maxAbsV : 0 },
    ezAbsSum, ezDiag, zin, zinLoop, portProbe, fieldMap,
    ntff: ntffResults, ntffProbe,
    adapter: adapterSnapshot, when: new Date().toISOString(),
  };
  results.runs.push(result);
  log(`Solver done: ${seconds.toFixed(1)} s, ${result.mcellPerSec.toFixed(1)} Mcell/s, ` +
      `sumAbsV=${sumAbsV.toExponential(4)}, ezAbsSum=${ezAbsSum.toExponential(4)}`);
  return result;
}
