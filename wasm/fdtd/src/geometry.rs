//! Snyder 2.44 GHz probe-fed patch voxelization.
//!
//! Geometry (from `frontend/scripts/snyder-layer-sweep.ts`):
//! - FR-4 substrate: 101.6 × 101.6 × 1.575 mm, εr = 4.4, tanδ = 0.02
//! - Ground: PEC at z = 0 (101.6 × 101.6 mm)
//! - Patch: zero-thickness PEC sheet at z = 1.575 mm (28.2084 × 37.5789 mm)
//! - Probe: 1.3 mm square copper pin at x = −6.5384 mm, z ∈ [0.525, 1.575] mm
//! - Feed gap: 1 cell (dz = 0.525 mm) between ground and probe bottom;
//!   the FEM's 0.5 mm gap is snapped to the grid.
//!
//! Two feed/ground constructions share the substrate and sheets:
//! - `build_snyder` (production): a grid-faithful PEC post (Ez PEC in a
//!   plus-cross at the probe column) driven by the Norton gap port, over
//!   a VOLUMETRIC ground (Ez PEC at k=30 and k=31). The original
//!   sheet ground mirrors the gap cell's Ez across its plane
//!   (Ez(k=31) ≈ −Ez(k=32)), cancelling the port voltage — the cavity
//!   saw ~1% of the drive (see snyder_diag / MEMORY.md). The post
//!   delivers ~370× the port energy of the thin wire on this grid.
//! - `build_snyder_wire`: the original Holland/Simpson thin-wire probe
//!   (0.1 mm filament — it cannot represent the 1.3 mm pin on a
//!   0.5 mm grid) over the zero-thickness sheet ground. Retained for
//!   comparison studies; the wire-era drivers use it explicitly.
//!
//! Grid: dx = dy = 0.5 mm, dz = 0.525 mm (3 cells = 1.575 mm exactly, so
//! both PEC sheets land on Ex/Ey sample planes). Domain ±58 mm in x/y,
//! z ∈ [−16.5375, 15.4875] mm (61 cells).

use crate::grid::YeeGrid;
use crate::material::Materials;
use crate::source::Feed;
use crate::thin_wire::ThinWire;

pub const DX: f32 = 0.5e-3;
pub const DY: f32 = 0.5e-3;
pub const DZ: f32 = 0.525e-3;
pub const NX: usize = 232;
pub const NY: usize = 232;
pub const NZ: usize = 61;
pub const X0: f32 = -58.0e-3;
pub const Y0: f32 = -58.0e-3;
/// Chosen so the ground sheet (z=0) lands on the Ex/Ey k=31 plane and the
/// patch sheet (z=1.575 mm) on k=34: z0 = −31.5·dz.
pub const Z0: f32 = -31.5 * DZ;

/// Locate the Ex/Ey k-planes of the ground (z=0) and patch (z=sub_h)
/// sheets on a grid whose zb carries absolute z. Searches the cell
/// centres ze[k] for the closest match (tolerance 1e-6 m — the f32
/// build of zb leaves ze off by ~1e-9, far below any cell size).
/// Panics if either plane is not on a cell centre: the mesh builder
/// must place them there.
pub fn z_planes(g: &YeeGrid, sub_h: f32) -> (usize, usize) {
    fn find(g: &YeeGrid, target: f32) -> usize {
        let mut best = 0usize;
        let mut best_err = f32::INFINITY;
        for k in 0..g.nz {
            let err = (g.ze(k) - target).abs();
            if err < best_err {
                best_err = err;
                best = k;
            }
        }
        assert!(
            best_err < 1e-6,
            "no Ex/Ey cell centre at z={target} (closest ze={} err={best_err});              the z-mesh must place the ground/patch planes on cell centres",
            g.ze(best)
        );
        best
    }
    (find(g, 0.0), find(g, sub_h))
}

pub fn snyder_z_planes(g: &YeeGrid) -> (usize, usize) {
    z_planes(g, SUB_H)
}

/// Build a graded z-mesh (cell boundaries, absolute z) with `n_sub`
/// fine layers in the substrate of height `sub_h`.
///
/// The ground plane (z=0) and patch plane (z=sub_h) are Ex/Ey CELL
/// CENTRES: ze[k_ground]=0 and ze[k_patch]=sub_h with
/// k_patch−k_ground = n_sub, and the n_sub+1 cells k_ground..=k_patch
/// are all dz_fine = sub_h/n_sub. Outside the substrate, dz grades
/// geometrically (ratio ≤ 1.5, the openEMS SmoothMesh cap) out to
/// dz_coarse and stays coarse to the domain ends (z_lo, z_hi), so the
/// outermost 12 cells (the PML) are uniform dz_coarse.
/// Returns (zb, dzc, k_ground, k_patch); dzc is the exact cell-size
/// list (zb is built from it by cumulative sum from the ground cell).
pub fn graded_z_mesh(
    n_sub: usize,
    dz_fine: f32,
    dz_coarse: f32,
    z_lo: f32,
    z_hi: f32,
    sub_h: f32,
) -> (Vec<f32>, Vec<f32>, usize, usize) {
    const RATIO: f32 = 1.5;
    assert!(n_sub >= 1, "need at least 1 substrate layer");
    assert!(dz_fine <= dz_coarse, "fine cells must not exceed coarse");
    // Cells below the ground cell (first = just below ground) and
    // above the patch cell (first = just above patch), each grading
    // from dz_fine up to dz_coarse then staying coarse.
    let depth_below = -dz_fine / 2.0 - z_lo;
    let below = grade_run(dz_fine, dz_coarse, depth_below, RATIO);
    let depth_above = z_hi - (sub_h + dz_fine / 2.0);
    let above = grade_run(dz_fine, dz_coarse, depth_above, RATIO);
    assert!(
        below.iter().filter(|&&d| d == dz_coarse).count() >= 12
            && above.iter().filter(|&&d| d == dz_coarse).count() >= 12,
        "need >=12 coarse cells at each z end for the PML"
    );
    let n_below = below.len();
    let n_sub_cells = n_sub + 1;
    let n_above = above.len();
    let nz = n_below + n_sub_cells + n_above;
    let k_ground = n_below;
    let k_patch = n_below + n_sub;
    // Cell sizes bottom-to-top: coarse..graded below, fine substrate,
    // graded..coarse above.
    let mut dzc = Vec::with_capacity(nz);
    for &d in below.iter().rev() {
        dzc.push(d);
    }
    for _ in 0..n_sub_cells {
        dzc.push(dz_fine);
    }
    for &d in above.iter() {
        dzc.push(d);
    }
    // Boundaries anchored so the ground cell centre is exactly 0:
    // zb[k_ground] = -dz_fine/2.
    let mut zb = vec![0.0f32; nz + 1];
    zb[k_ground] = -dz_fine / 2.0;
    for k in k_ground..nz {
        zb[k + 1] = zb[k] + dzc[k];
    }
    for k in (0..k_ground).rev() {
        zb[k] = zb[k + 1] - dzc[k];
    }
    (zb, dzc, k_ground, k_patch)
}

/// One grading run: cell sizes starting adjacent to the fine region,
/// growing geometrically by `ratio` per cell up to `dz_coarse`, then
/// constant coarse cells, totalling approximately `target`. Returns
/// sizes in order away from the fine region.
fn grade_run(dz_start: f32, dz_coarse: f32, target: f32, ratio: f32) -> Vec<f32> {
    let mut sizes = Vec::new();
    let mut d = dz_start;
    let mut remaining = target;
    while d < dz_coarse && remaining > 0.0 {
        let next = (d * ratio).min(dz_coarse);
        if next >= remaining {
            break;
        }
        sizes.push(next);
        remaining -= next;
        d = next;
    }
    let n_coarse = (remaining / dz_coarse).round().max(0.0) as usize;
    for _ in 0..n_coarse {
        sizes.push(dz_coarse);
    }
    sizes
}

/// Uniform cells summing EXACTLY to `length`: n = round(length/d_target)
/// cells of size length/n (within ~d_target/2 of d_target each). Used
/// for the fine/coarse segments of a graded axis, where the segment
/// boundaries are required mesh planes.
pub(crate) fn uniform_run_exact(length: f32, d_target: f32) -> Vec<f32> {
    assert!(length > 0.0 && d_target > 0.0);
    let n = (length / d_target).round().max(1.0) as usize;
    vec![length / n as f32; n]
}

/// One grading run summing EXACTLY to `length`: cell sizes starting at
/// `d_start` adjacent to the fine region, growing geometrically by
/// `ratio` per cell up to `d_coarse`, then constant coarse cells. The
/// coarse run is sized by round(remaining/d_coarse) and its cells share
/// the residual evenly, so the total is exactly `length` and no cell
/// is smaller than ~d_coarse/2 or larger than ~1.5·d_coarse. Returns
/// sizes in order away from the fine region.
pub(crate) fn graded_run_exact(d_start: f32, d_coarse: f32, length: f32, ratio: f32) -> Vec<f32> {
    assert!(d_start > 0.0 && d_coarse >= d_start && length > 0.0);
    let mut sizes = Vec::new();
    let mut d = d_start;
    let mut remaining = length;
    while d < d_coarse && remaining > 0.0 {
        let next = (d * ratio).min(d_coarse);
        if next >= remaining {
            break;
        }
        sizes.push(next);
        remaining -= next;
        d = next;
    }
    // Coarse tail: n = round(remaining/d_coarse) cells sharing the
    // residual evenly (n >= 1 while remaining > 0). EXCEPTION: a
    // residual smaller than the starting (fine) cell would become a
    // cell finer than any in the mesh and collapse the Courant dt
    // (e.g. a 0.94 mm graded segment leaves a 0.065 mm residual);
    // fold such a residual into the last graded cell instead (its
    // size grows by < d_start, ratio to its neighbour stays < ~2).
    if remaining > 0.0 {
        if remaining < d_start && !sizes.is_empty() {
            let last = sizes.len() - 1;
            sizes[last] += remaining;
        } else {
            let n_coarse = (remaining / d_coarse).round().max(1.0) as usize;
            let size = remaining / n_coarse as f32;
            for _ in 0..n_coarse {
                sizes.push(size);
            }
        }
    }
    sizes
}

/// Fill [a, b] with uniform cells, using `d_keep` inside the keep-out
/// interval [kc−kh, kc+kh] (clipped to [a, b]) and `d_fine` elsewhere.
/// `keepout` is (centre, half_width, d_keep); None fills with d_fine.
/// The keep-out boundaries are mesh planes by construction. NOTE the
/// step at a keep-out boundary is d_keep/d_fine (2:1 for the 0.5 mm
/// port keep-out vs 0.25 mm fine cells) — a deliberate discontinuity:
/// the feed cannot tolerate refined cells (see the port-offset
/// investigation), and the Yee update is exact for arbitrary positive
/// cell sizes, so the step is a smoothness trade, not a stability or
/// consistency issue. The ratio ≤ 1.5 cap applies to the graded runs
/// only, not to keep-out boundaries.
fn fill_fine(a: f32, b: f32, d_fine: f32, keepout: Option<(f32, f32, f32)>) -> Vec<f32> {
    let (kc, kh, dk) = match keepout {
        Some(k) => k,
        None => return uniform_run_exact(b - a, d_fine),
    };
    let klo = (kc - kh).max(a);
    let khi = (kc + kh).min(b);
    if klo >= khi {
        return uniform_run_exact(b - a, d_fine);
    }
    let mut cells = Vec::new();
    if klo > a {
        cells.extend(uniform_run_exact(klo - a, d_fine));
    }
    cells.extend(uniform_run_exact(khi - klo, dk));
    if khi < b {
        cells.extend(uniform_run_exact(b - khi, d_fine));
    }
    cells
}

/// Build one graded axis (x or y) for a patch whose PEC interval on
/// this axis is [patch_lo, patch_hi] (need NOT be centred on the
/// board — the Parthiban strip and the patch58 offset patch are
/// asymmetric), returning (boundaries, cell sizes) with
/// boundaries[0] = lo exactly and boundaries[n] = hi exactly.
///
/// Segment layout (boundaries are required mesh planes):
/// ```text
/// lo ──[coarse]── -sub_half ──[graded]── (patch_lo-margin)
///    ──[fine]── patch_lo ──[fine]── patch_hi ──[fine]──
///    (patch_hi+margin) ──[graded]── +sub_half ──[coarse]── hi
/// ```
/// The patch edges (patch_lo/patch_hi) and substrate edges
/// (±sub_half) land on mesh planes, so the PEC sheets and the
/// substrate box are placed exactly, not snapped to the nearest
/// sample. The fine cells are ~d_fine (the patch segment's size is
/// (patch_hi−patch_lo)/round((patch_hi−patch_lo)/d_fine), within a
/// fraction of a percent of d_fine); the graded segments grow by
/// ratio ≤ 1.5 (openEMS SmoothMesh cap) from d_fine out to d_coarse;
/// the outer segments are coarse. The outermost cells are the PML:
/// with the production 7.2 mm air gap (sub_half 50.8 → domain 58)
/// the outer coarse segment is only ~7 cells, so the 12-cell PML
/// extends ~5 cells into the graded segment — all 12 PML cells are
/// still coarse (~d_coarse), but the inner PML cells sit inside the
/// substrate footprint. (Production's uniform 0.5 mm PML fits the air
/// gap; a graded 1.0 mm PML cannot. If that overlap ever matters, the
/// lever is a wider domain or a smaller d_coarse.)
///
/// EDGE-FED BRANCH (Othman): when the feed line runs to the board
/// edge, patch_lo is −sub_half and the fine region
/// [patch_lo−margin, patch_hi+margin] starts OUTSIDE the substrate
/// (fine_lo ≤ −sub_half), so there is no graded-left segment — its
/// length would be negative. The outer-left segment is then
/// [lo, fine_lo] (coarse), the fine region starts at fine_lo in the
/// air gap, and the substrate edge −sub_half falls INSIDE the fine
/// region instead of on a mesh plane: the dielectric edge there is
/// placed by the sub-cell blending (quarter-cell probes), not
/// exactly, and the PEC line end is snapped to the nearest Ez
/// centre (within d_fine/2). The branch is taken ONLY when
/// fine_lo ≤ −sub_half, which no existing spec does, so every
/// existing mesh is bit-identical. (The mirror in solver_core.js
/// gradedAxisInterval carries the same branch.)
///
/// `keepout` (Some((centre, half_width, d_keep))) keeps the cells
/// around `centre` at `d_keep` inside the fine region — the port
/// keep-out: the probe/feed post stays at production 0.5 mm cells
/// while the patch edges refine to d_fine. None leaves the fine
/// region uniform at d_fine.
///
/// If d_fine == d_coarse the axis is uniform: boundaries by
/// multiplication from lo and cell sizes exactly d_fine — the
/// production uniform mesh, bit-identical (the patch/substrate edges
/// are then NOT planes, matching production). The keep-out is ignored
/// in the uniform case (there is nothing to keep out from).
/// The Thirds Rule (openEMS wiki/docs, FDTD Mesh): two mesh lines
/// straddling each conductor edge, 1/3 of the local edge-cell width
/// inside the metal, 2/3 outside. A single line ON the edge leaves
/// +Δ/2 overhang on both ends, lengthening the cavity and shifting
/// f0 down; the thirds rule removes about half of that bias
/// (Fairbeam validation: −8.0% → −3.9% at their mesh density).
/// `thirds` selects it: when true, each patch edge is straddled by
/// one fine cell of width `d_fine`, the edge 1/3 of the cell inside
/// the metal (2/3 outside). The fine region is then five pieces:
/// [fine_lo, patch_lo − 2Δ/3], one straddle cell,
/// [patch_lo + Δ/3, patch_hi − Δ/3], one straddle cell,
/// [patch_hi + 2Δ/3, fine_hi]. When false, the fine region is the
/// original three segments split exactly at the patch edges, so the
/// edges sit ON mesh planes. Experiment 1 (bench v6.30); the
/// production default keeps `thirds` false.
/// `short` selects the MIRROR placement (round 8, bench v6.40): the
/// edge 2/3 of the cell inside the metal (1/3 outside) — the
/// "two-thirds" shortening placement, the geometric mirror of the
/// thirds rule about each patch edge. Straddle spans
/// [patch_lo − Δ/3, patch_lo + 2Δ/3] / [patch_hi − 2Δ/3,
/// patch_hi + Δ/3]; the straddle centres fall INSIDE the patch (unlike
/// thirds, whose centres fall outside by Δ/6 — see the round-8 design
/// note §0.1.2). `thirds` and `short` are mutually exclusive; both
/// false is the production default.
pub fn graded_axis_interval(
    lo: f32,
    hi: f32,
    patch_lo: f32,
    patch_hi: f32,
    sub_half: f32,
    margin: f32,
    d_fine: f32,
    d_coarse: f32,
    keepout: Option<(f32, f32, f32)>,
    thirds: bool,
    short: bool,
) -> (Vec<f32>, Vec<f32>) {
    const RATIO: f32 = 1.5;
    assert!(!(thirds && short), "thirds and short are mutually exclusive");
    // patch_lo may EQUAL -sub_half (edge-fed: the line runs to the
    // board edge); the strict form excluded that case. patch_hi
    // stays strictly inside (no edge-fed case on the + side).
    assert!(lo < -sub_half && -sub_half <= patch_lo && patch_lo < patch_hi && patch_hi < sub_half && sub_half < hi);
    assert!(margin > 0.0 && d_fine > 0.0 && d_coarse >= d_fine);
    if d_fine == d_coarse {
        let n = ((hi - lo) / d_fine).round().max(1.0) as usize;
        let b: Vec<f32> = (0..=n).map(|i| lo + i as f32 * d_fine).collect();
        return (b, vec![d_fine; n]);
    }
    let fine_lo = patch_lo - margin;
    let fine_hi = patch_hi + margin;
    assert!(
        fine_hi < sub_half,
        "margin must fit inside (sub_half - patch extent): fine region [{fine_lo}, {fine_hi}] exceeds substrate ±{sub_half}"
    );
    assert!(
        fine_lo > lo,
        "fine region [{fine_lo}, {fine_hi}] exceeds domain [{lo}, {hi}]"
    );
    // Cells left→right.
    let mut cells: Vec<f32> = Vec::new();
    if fine_lo <= -sub_half {
        // Edge-fed branch (see the doc comment): the fine region
        // starts outside the substrate; outer-left [lo, fine_lo]
        // is coarse and there is no graded-left segment.
        cells.extend(uniform_run_exact(fine_lo - lo, d_coarse));
    } else {
        // Outer-left [lo, -sub_half]: coarse.
        cells.extend(uniform_run_exact(-sub_half - lo, d_coarse));
        // Graded-left [-sub_half, fine_lo]: coarse at -sub_half, fine
        // at fine_lo; graded_run_exact builds away from the fine end,
        // so reverse it.
        let mut gl = graded_run_exact(d_fine, d_coarse, fine_lo + sub_half, RATIO);
        gl.reverse();
        cells.extend(gl);
    }
    // Fine region [fine_lo, fine_hi]: fine cells, except the
    // keep-out interval (if any) at d_keep.
    if thirds {
        // Thirds Rule: each patch edge straddled by one fine cell
        // of width d_fine (see the doc comment on this function).
        let t1 = d_fine / 3.0;
        let t2 = d_fine - t1;
        cells.extend(fill_fine(fine_lo, patch_lo - t2, d_fine, keepout));
        cells.push(d_fine);
        cells.extend(fill_fine(patch_lo + t1, patch_hi - t1, d_fine, keepout));
        cells.push(d_fine);
        cells.extend(fill_fine(patch_hi + t2, fine_hi, d_fine, keepout));
    } else if short {
        // Two-thirds shortening placement (round 8, bench v6.40):
        // the mirror of the Thirds Rule — each patch edge straddled
        // by one fine cell, the edge 2/3 inside the metal (1/3
        // outside). Straddle spans [patch_lo − Δ/3, patch_lo + 2Δ/3]
        // / [patch_hi − 2Δ/3, patch_hi + Δ/3]; centres inside.
        let t1 = d_fine / 3.0;
        let t2 = d_fine - t1;
        cells.extend(fill_fine(fine_lo, patch_lo - t1, d_fine, keepout));
        cells.push(d_fine);
        cells.extend(fill_fine(patch_lo + t2, patch_hi - t2, d_fine, keepout));
        cells.push(d_fine);
        cells.extend(fill_fine(patch_hi + t1, fine_hi, d_fine, keepout));
    } else {
        cells.extend(fill_fine(fine_lo, patch_lo, d_fine, keepout));
        cells.extend(fill_fine(patch_lo, patch_hi, d_fine, keepout));
        cells.extend(fill_fine(patch_hi, fine_hi, d_fine, keepout));
    }
    // Graded-right [fine_hi, +sub_half]: fine at fine_hi,
    // coarse at +sub_half.
    cells.extend(graded_run_exact(d_fine, d_coarse, sub_half - fine_hi, RATIO));
    // Outer-right [+sub_half, hi]: coarse.
    cells.extend(uniform_run_exact(hi - sub_half, d_coarse));
    // Boundaries by cumulative sum from lo (exact at both ends: the
    // segment totals sum to hi-lo by construction).
    let n = cells.len();
    let mut b = Vec::with_capacity(n + 1);
    b.push(lo);
    for &d in &cells {
        b.push(b.last().unwrap() + d);
    }
    // Force the last boundary to hi exactly (cumulative f32 rounding
    // drifts ~1e-6 over ~300 cells; the cell list is unchanged).
    *b.last_mut().unwrap() = hi;
    (b, cells)
}

pub fn graded_axis(
    lo: f32,
    hi: f32,
    patch_half: f32,
    sub_half: f32,
    margin: f32,
    d_fine: f32,
    d_coarse: f32,
    keepout: Option<(f32, f32, f32)>,
    thirds: bool,
    short: bool,
) -> (Vec<f32>, Vec<f32>) {
    graded_axis_interval(lo, hi, -patch_half, patch_half, sub_half, margin, d_fine, d_coarse, keepout, thirds, short)
}

/// Port keep-out cell size: production 0.5 mm. The keep-out holds the
/// cells around the probe at production resolution while the patch
/// edges refine (see the port-offset investigation: a refined port
/// region adds ~+0.21 nH of series inductance and kills the crossing).
pub const KEEPOUT_D: f32 = DX;

/// Graded x/y mesh for the Snyder geometry: (xb, dxc, yb, dyc) with
/// dx_fine/dy_fine = `d_fine` near the patch (patch ± `margin`) grading
/// to `d_coarse` at the domain ends, domain ±58 mm. The x patch half
/// is PATCH_L/2 (14.1042 mm), the y patch half PATCH_W/2 (18.78945 mm);
/// the substrate half is SUB_XY/2 (50.8 mm) on both axes.
/// `keepout_half` (mm, 0 = off) keeps a box of that half-width around
/// the probe at `keepout_d` cells (production KEEPOUT_D = 0.5 mm; the
/// K1 experiment uses 1.0 mm — a coarser port region at the same
/// keep-out width, so the 5-cell post is 3.0 mm across).
/// `thirds` selects the Thirds Rule edge mesh (see
/// `graded_axis_interval`); false is the production default.
/// `short` selects the two-thirds shortening placement (round 8);
/// mutually exclusive with `thirds`, false is the default.
pub fn graded_xy_mesh(
    d_fine: f32,
    d_coarse: f32,
    margin: f32,
    keepout_half: f32,
    thirds: bool,
    short: bool,
    keepout_d: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let ko_x = if keepout_half > 0.0 {
        Some((PROBE_X, keepout_half, keepout_d))
    } else {
        None
    };
    let ko_y = if keepout_half > 0.0 {
        Some((0.0, keepout_half, keepout_d))
    } else {
        None
    };
    let (xb, dxc) = graded_axis(X0, -X0, PATCH_L / 2.0, SUB_XY / 2.0, margin, d_fine, d_coarse, ko_x, thirds, short);
    let (yb, dyc) = graded_axis(Y0, -Y0, PATCH_W / 2.0, SUB_XY / 2.0, margin, d_fine, d_coarse, ko_y, thirds, short);
    (xb, dxc, yb, dyc)
}

/// The production default Snyder grid (as of 2026-11-11): graded z-mesh
/// with 24 substrate layers + graded x/y (0.25 mm fine near the patch,
/// 1.0 mm coarse, 10 mm margin) + a 2.0 mm port keep-out around the
/// probe at 0.5 mm cells. Supersedes the uniform `snyder_grid()`
/// (232×232×61, f0 ≈2020 MHz) as the production default; the uniform
/// grid is retained as the historical baseline / comparison reference.
/// Verified (cw-r10, bench v6.23): X=0 crossing 2395.5 MHz, Rin 38.45 Ω,
/// S11min −21.21 dB at 2380 MHz, −10 dB band 2360–2410 MHz.
pub fn snyder_grid_default() -> YeeGrid {
    snyder_grid_graded_xy(24, 0.25e-3, 1.0e-3, 10.0e-3, 2.0e-3, false, false, KEEPOUT_D)
}

/// The production uniform Snyder grid (dz=DZ, nz=NZ, absolute zb with
/// the Z0 offset). zb is built by multiplication (zb[k] = Z0 + k·DZ,
/// exactly the positions the old uniform code used) and dzc is exactly
/// DZ, so the reference checksums reproduce bit-for-bit.
/// HISTORICAL BASELINE: superseded as the production default by
/// `snyder_grid_default()` (keep-out N=24) on 2026-11-11; retained for
/// comparison / regression (its f0 ≈2020 MHz anchor is superseded).
pub fn snyder_grid() -> YeeGrid {
    let zb: Vec<f32> = (0..=NZ).map(|k| Z0 + k as f32 * DZ).collect();
    let dzc = vec![DZ; NZ];
    YeeGrid::new_with_zb_dzc(NX, NY, zb, dzc, DX, DY, X0, Y0)
}

/// A graded Snyder grid with `n_sub` substrate layers
/// (dz_fine = SUB_H/n_sub), coarse dz=DZ in air, same ~32 mm z-extent
/// as production.
pub fn snyder_grid_graded(n_sub: usize) -> YeeGrid {
    let dz_fine = SUB_H / n_sub as f32;
    let (zb, dzc, _, _) = graded_z_mesh(n_sub, dz_fine, DZ, Z0, Z0 + NZ as f32 * DZ, SUB_H);
    YeeGrid::new_with_zb_dzc(NX, NY, zb, dzc, DX, DY, X0, Y0)
}

/// A Snyder grid with graded x/y (dx_fine `d_fine` near the patch,
/// grading to `d_coarse` at the domain ends, patch ± `margin`) composed
/// with graded z (`n_sub` substrate layers, dz_fine = SUB_H/n_sub,
/// coarse dz=DZ in air). With d_fine == d_coarse == DX this reduces to
/// `snyder_grid_graded(n_sub)` (uniform x/y, bit-identical); with
/// d_fine < d_coarse the patch/substrate edges land on mesh planes
/// (see `graded_axis`). `keepout_half` (0 = off) keeps a box of that
/// half-width around the probe at `keepout_d` cells (port keep-out;
/// production KEEPOUT_D = 0.5 mm).
/// `thirds` selects the Thirds Rule edge mesh (see
/// `graded_axis_interval`); false is the production default.
/// `short` selects the two-thirds shortening placement (round 8);
/// mutually exclusive with `thirds`, false is the default.
pub fn snyder_grid_graded_xy(
    n_sub: usize,
    d_fine: f32,
    d_coarse: f32,
    margin: f32,
    keepout_half: f32,
    thirds: bool,
    short: bool,
    keepout_d: f32,
) -> YeeGrid {
    let dz_fine = SUB_H / n_sub as f32;
    let (zb, dzc, _, _) = graded_z_mesh(n_sub, dz_fine, DZ, Z0, Z0 + NZ as f32 * DZ, SUB_H);
    let (xb, dxc, yb, dyc) = graded_xy_mesh(d_fine, d_coarse, margin, keepout_half, thirds, short, keepout_d);
    let nx = dxc.len();
    let ny = dyc.len();
    YeeGrid::new_graded_xyz(nx, ny, xb, dxc, yb, dyc, zb, dzc)
}

const SUB_XY: f32 = 101.6e-3;
const SUB_H: f32 = 1.575e-3;
const PATCH_L: f32 = 28.2084e-3;
const PATCH_W: f32 = 37.5789e-3;
const PROBE_X: f32 = -14.1042e-3 + 7.5658e-3; // −L/2 + FEED_FROM_EDGE
const PROBE_HALF: f32 = 0.65e-3;
const EPS_R: f32 = 4.4;
const LOSS_TANGENT: f32 = 0.02;
const F0: f32 = 2.5e9; // conductivity evaluated here

/// z extent of the Snyder-pattern domain (ground-relative): z_lo =
/// −16.5375 mm, z_hi = +15.4875 mm (~32 mm total). Reused for every
/// patch: the D1 domain experiment exonerated PML proximity for f0
/// (+1.5 MHz for 1 mm → 27 mm clearance), so the z extent is NOT
/// grown with wavelength — see the Parthiban note in
/// `parthiban_spec`.
pub const Z_LO: f32 = -16.5375e-3;
pub const Z_HI: f32 = 15.4875e-3;

/// A probe-fed patch antenna, frozen. `shape` is the PEC patch at
/// z = sub_h: either a union of axis-aligned rectangles (plain rects,
/// notched patches as a rect union, patch + transformer strip) or a
/// circle predicate. `patch_lo/hi_*` is the patch's bounding interval
/// per axis (the mesh builder's fine region is this interval ±
/// margin). All lengths in metres, all f32 (the JS mirror must use
/// the same literals and op order).
#[derive(Clone, Debug)]
pub enum PatchShape {
    /// Rects as [x0, x1, y0, y1], absolute coords (patch-centre
    /// offsets are carried by the rects themselves).
    Rects(Vec<[f32; 4]>),
    /// Circle of radius `r` centred at the origin.
    Circle(f32),
}

#[derive(Clone, Debug)]
pub struct PatchSpec {
    /// Substrate/ground half-extents (x, y) and height.
    pub sub_hx: f32,
    pub sub_hy: f32,
    pub sub_h: f32,
    pub eps_r: f32,
    pub tand: f32,
    /// Frequency at which the single-frequency conductivity
    /// σ = 2πf·ε0·εr·tanδ is evaluated.
    pub f_sigma: f32,
    pub shape: PatchShape,
    pub probe_x: f32,
    pub probe_y: f32,
    /// Probe air-column half-width (0.65 mm = the 1.3 mm square pin).
    pub probe_half: f32,
    pub patch_lo_x: f32,
    pub patch_hi_x: f32,
    pub patch_lo_y: f32,
    pub patch_hi_y: f32,
    /// Frozen name ("snyder" | "rana" | ...); selects the mesh in
    /// `mesh()` and the spec in `patch_spec()`.
    pub name: &'static str,
}

impl PatchSpec {
    /// Frozen mesh for this patch (the blend-mode-2 campaign):
    /// (n_sub, d_fine, d_coarse, margin, keepout_half). Domain is
    /// sub_half + 7.2 mm per side (the Snyder pattern); z is
    /// [Z_LO, Z_HI].
    pub fn mesh(&self) -> (usize, f32, f32, f32, f32) {
        match self.name {
            "circ" => (24, 0.25e-3, 1.0e-3, 5.0e-3, 2.0e-3),
            "patch58" => (24, 0.25e-3, 1.0e-3, 1.0e-3, 2.0e-3),
            // Othman: the feed line runs to the board edge, so the
            // mesh fine region starts outside the substrate (the
            // graded_axis_interval edge-fed branch). Margin 5.0 mm
            // (< the 7.2 mm domain gap, so the fine region stays
            // inside the domain: fine_lo = −23.8 mm > −26.0 mm).
            "othman58" | "othman58_first" | "othman58_L1215" => (24, 0.25e-3, 1.0e-3, 5.0e-3, 2.0e-3),
            // Parthiban: d_fine/d_coarse are wavelength-scaled (915
            // MHz, λ = 328 mm): 1.0 mm is λ/328, coarser in λ than
            // Snyder's 0.25 mm (λ/492) — the common 0.25 mm mesh
            // would need ~44M cells for the 190×150 mm board. See
            // the Parthiban note in `parthiban_spec`.
            "parthiban" => (24, 1.0e-3, 2.0e-3, 10.0e-3, 2.0e-3),
            _ => (24, 0.25e-3, 1.0e-3, 10.0e-3, 2.0e-3),
        }
    }

    /// PEC test for a point (x, y) on the patch plane: inside any
    /// rect of the union, or within the circle radius.
    pub fn patch_contains(&self, x: f32, y: f32) -> bool {
        match &self.shape {
            PatchShape::Rects(rects) => rects
                .iter()
                .any(|r| x >= r[0] && x <= r[1] && y >= r[2] && y <= r[3]),
            PatchShape::Circle(r) => x * x + y * y <= r * r,
        }
    }
}

/// Snyder 2.44 GHz (the production default spec; every wrapper below
/// builds from this, so existing checksums are untouched).
pub fn snyder_spec() -> PatchSpec {
    PatchSpec {
        sub_hx: SUB_XY / 2.0,
        sub_hy: SUB_XY / 2.0,
        sub_h: SUB_H,
        eps_r: EPS_R,
        tand: LOSS_TANGENT,
        f_sigma: F0,
        shape: PatchShape::Rects(vec![[
            -PATCH_L / 2.0,
            PATCH_L / 2.0,
            -PATCH_W / 2.0,
            PATCH_W / 2.0,
        ]]),
        probe_x: PROBE_X,
        probe_y: 0.0,
        probe_half: PROBE_HALF,
        patch_lo_x: -PATCH_L / 2.0,
        patch_hi_x: PATCH_L / 2.0,
        patch_lo_y: -PATCH_W / 2.0,
        patch_hi_y: PATCH_W / 2.0,
        name: "snyder",
    }
}

/// Rana et al. 2023, 2.45 GHz. Patch 28.44 (x) × 40 (y) mm; substrate
/// 100×100×1.5 mm, εr 4.3, tanδ 0.025 INFERRED from the CST FR-4
/// library value (flagged, not published). Notch 5.94 mm wide (y) ×
/// 6 mm deep (x) from the −x edge; probe at the notch top edge
/// (−8.22, 0). Patch = 3-rect union; the 2.94 mm feed line is NOT
/// drawn. FEED DELTA: paper uses an inset microstrip line; we map to
/// a coax probe at the feed point.
pub fn rana_spec() -> PatchSpec {
    PatchSpec {
        sub_hx: 50.0e-3,
        sub_hy: 50.0e-3,
        sub_h: 1.5e-3,
        eps_r: 4.3,
        tand: 0.025,
        f_sigma: 2.45e9,
        shape: PatchShape::Rects(vec![
            [-8.22e-3, 14.22e-3, -20.0e-3, 20.0e-3],
            [-14.22e-3, -8.22e-3, 2.97e-3, 20.0e-3],
            [-14.22e-3, -8.22e-3, -20.0e-3, -2.97e-3],
        ]),
        probe_x: -8.22e-3,
        probe_y: 0.0,
        probe_half: PROBE_HALF,
        patch_lo_x: -14.22e-3,
        patch_hi_x: 14.22e-3,
        patch_lo_y: -20.0e-3,
        patch_hi_y: 20.0e-3,
        name: "rana",
    }
}

/// AN-SOF 2.4 GHz. Patch 30 (x, resonant, L) × 38 (y, W) mm —
/// NOT 38×30: the generator's COAX_MODE=ansof has patchHalfX = LA/2
/// (±15) and patchHalfY = WA/2 (±19), probeXA = −LA/2 + 6.8 mm.
/// (The "38×30" shorthand in the task text transposed the axes; the
/// "(6.8 mm from −x edge)" parenthetical is only true for x∈[−15,15].
/// The transposed build ran on v6.27 as jobs f5816c44ec13/e9a0d08430e5
/// and showed no resonance — R≈0 across the band — because the probe
/// then sat on the wrong axis. Those records are superseded.)
/// Substrate 100×100×1.6 mm, εr 4.4, tanδ 0 (lossless, σ = 0). Probe
/// at (−8.2, 0) (6.8 mm from the −x edge). No notch. FEED DELTA:
/// paper's 0.5 mm round probe vs our 1.3 mm square pin.
pub fn ansof_spec() -> PatchSpec {
    PatchSpec {
        sub_hx: 50.0e-3,
        sub_hy: 50.0e-3,
        sub_h: 1.6e-3,
        eps_r: 4.4,
        tand: 0.0,
        f_sigma: 2.4e9,
        shape: PatchShape::Rects(vec![[-15.0e-3, 15.0e-3, -19.0e-3, 19.0e-3]]),
        probe_x: -8.2e-3,
        probe_y: 0.0,
        probe_half: PROBE_HALF,
        patch_lo_x: -15.0e-3,
        patch_hi_x: 15.0e-3,
        patch_lo_y: -19.0e-3,
        patch_hi_y: 19.0e-3,
        name: "ansof",
    }
}

/// Circular patch, Mohammed & Al Taan 2022 (2.4056 GHz measured).
/// Radius a = 17.78 mm; substrate/ground 50×50×1.5 mm (PRIMARY —
/// Fig. 6 ground-size check closed 2026-11-01; 60×60 is the
/// sensitivity variant, not primary), εr 4.3, tanδ 0.025. Probe
/// 5.85 mm from centre, on −x (the circle is symmetric; direction is
/// arbitrary). PEC test: centre within radius a of the origin (the
/// cleaner equivalent of the FEM's 56-strip 0.625 mm staircase).
/// FEED DELTA: paper uses an inset microstrip line; we map to a coax
/// probe at Po.
pub fn circ_spec() -> PatchSpec {
    PatchSpec {
        sub_hx: 25.0e-3,
        sub_hy: 25.0e-3,
        sub_h: 1.5e-3,
        eps_r: 4.3,
        tand: 0.025,
        f_sigma: 2.4e9,
        shape: PatchShape::Circle(17.78e-3),
        probe_x: -5.85e-3,
        probe_y: 0.0,
        probe_half: PROBE_HALF,
        patch_lo_x: -17.78e-3,
        patch_hi_x: 17.78e-3,
        patch_lo_y: -17.78e-3,
        patch_hi_y: 17.78e-3,
        name: "circ",
    }
}

/// Parthiban 2019, 915 MHz. Patch 100.45 (x) × 126.9 (y) mm;
/// substrate/ground 190×150 mm (ASSUMPTION, flagged — the paper never
/// states the board size); HDPE εr 2.5, tanδ 0.0005, h 6 mm. Feed:
/// 7.08 mm wide × 60 mm long transformer strip centred on the
/// patch's +x edge, running outward; probe (port) at the strip far
/// end (80.45, 0). Patch = rect union (patch + strip).
///
/// Z-EXTENT DECISION (explicit, not guessed): the Snyder ~32 mm z
/// extent is ~λ/10 at 915 MHz (λ = 328 mm) and the top PML sits
/// ~9.5 mm above the patch vs the λ/4 ≈ 82 mm clearance guidance.
/// It is NOT grown, for two measured reasons: (1) the D1 domain
/// experiment exonerated PML proximity for f0 (1 mm vs 27 mm
/// clearance moved f0 +1.5 MHz at 2.4 GHz — the resonance does not
/// care where the PML sits); growing z to ±82 mm would cost cells
/// without an f0 benefit. (2) The binding constraint is xy, not z:
/// at the common 0.25 mm fine mesh the 190×150 mm board needs
/// ~780×640×88 ≈ 44M cells — beyond a browser tab. The mesh is
/// therefore wavelength-scaled (d_fine 1.0 mm = λ/328, d_coarse
/// 2.0 mm; see `PatchSpec::mesh`), which brings the grid to
/// ~210×175×88 ≈ 3.2M cells at the same ~32 mm z extent. Far-field
/// (not measured here) would want the larger z clearance; the
/// impedance-side result stands on the D1 exoneration.
pub fn parthiban_spec() -> PatchSpec {
    PatchSpec {
        sub_hx: 95.0e-3,
        sub_hy: 75.0e-3,
        sub_h: 6.0e-3,
        eps_r: 2.5,
        tand: 0.0005,
        f_sigma: 0.915e9,
        shape: PatchShape::Rects(vec![
            [-80.0e-3, 20.45e-3, -63.45e-3, 63.45e-3],
            [20.45e-3, 80.45e-3, -3.54e-3, 3.54e-3],
        ]),
        probe_x: 80.45e-3,
        probe_y: 0.0,
        probe_half: PROBE_HALF,
        patch_lo_x: -80.0e-3,
        patch_hi_x: 80.45e-3,
        patch_lo_y: -63.45e-3,
        patch_hi_y: 63.45e-3,
        name: "parthiban",
    }
}

/// 5.8 GHz patch, Hasan & Rana (TELKOMNIKA 23(5) 2025, no-DGS
/// baseline, SIMULATED target only). Geometry read verbatim from
/// `frontend/scripts/snyder-coax-gen.ts` COAX_MODE=patch58 (generator
/// coords: the paper's vertical Sy axis is the generator x-axis):
/// substrate 31.5 (x) × 28 (y) × 1.6 mm, εr 4.3, tanδ 0.002 as
/// published; patch 11.88 (x) × 15.88 (y) mm, x ∈ [−13.81, −1.93]
/// (bottom gap 1.94 mm = Fy 4.44 − depth 2.5), y ∈ [−7.94, 7.94];
/// notch 3.18 mm wide (y) × 2.5 mm deep (ASSUMED depth, NOT
/// published); pin at the notch top edge (−11.31, 0). Patch =
/// 3-rect union. f_sigma = 5.8 GHz (target band; not in the paper).
pub fn patch58_spec() -> PatchSpec {
    PatchSpec {
        sub_hx: 15.75e-3,
        sub_hy: 14.0e-3,
        sub_h: 1.6e-3,
        eps_r: 4.3,
        tand: 0.002,
        f_sigma: 5.8e9,
        shape: PatchShape::Rects(vec![
            [-13.81e-3, -1.93e-3, -7.94e-3, -1.59e-3],
            [-13.81e-3, -1.93e-3, 1.59e-3, 7.94e-3],
            [-11.31e-3, -1.93e-3, -7.94e-3, 7.94e-3],
        ]),
        probe_x: -11.31e-3,
        probe_y: 0.0,
        probe_half: PROBE_HALF,
        patch_lo_x: -13.81e-3,
        patch_hi_x: -1.93e-3,
        patch_lo_y: -7.94e-3,
        patch_hi_y: 7.94e-3,
        name: "patch58",
    }
}

/// Othman et al. 2014, 5.8 GHz inset-fed patch (AJBAS 8(4), pp.
/// 604–611). Frozen geometry from the campaign freeze
/// (expansion-phase2-othman58.md, re-verified against Fig. 3 in
/// open-questions-synthesis-2026-11-18 §(d)): patch W 16.48 (y) ×
/// L 11.8 (x) mm; substrate/ground 42.28 (y) × 37.6 (x) mm, FR-4
/// h 1.6 mm, εr 3.92 as printed, tanδ 0.02 ASSUMED (paper says only
/// "FR-4 (lossy)"); inset depth y0 3.7617 mm, slot width 0.81 mm
/// each side, feed-line width W0 3.359 mm (notch width 4.979 mm);
/// feed-line length 12.9 mm DERIVED (12.9 top margin + 11.8 patch +
/// 12.9 feed = 37.6); patch lateral position ASSUMED centred.
/// THIS SPEC MODELS THE PAPER'S FEED FAITHFULLY (the deciding
/// check of synthesis §(d)): the 3.359 mm line is drawn as a
/// fourth rect from the notch top to the board edge, and the probe
/// (the SMA) sits at the line's far end, x = −18.15 mm — the
/// 1.3 mm pin's outer face flush with the board edge (x = −18.8 mm).
/// The line + edge port is the farend-r0 topology of the openEMS leg
/// (the only run that got close on match: S11min −12.03 dB at
/// 6064 MHz, Rin 57.51 Ω). Patch = 4-rect union. f_sigma = 5.8 GHz
/// (measured f0). Slots are 0.81 mm wide = 3.24 fine cells at
/// d_fine 0.25 mm (≥3 cells, verified by the slot test below).
pub fn othman58_spec() -> PatchSpec {
    PatchSpec {
        sub_hx: 18.8e-3,
        sub_hy: 21.14e-3,
        sub_h: 1.6e-3,
        eps_r: 3.92,
        tand: 0.02,
        f_sigma: 5.8e9,
        shape: PatchShape::Rects(vec![
            [-2.1383e-3, 5.9e-3, -8.24e-3, 8.24e-3],
            [-5.9e-3, -2.1383e-3, 2.4895e-3, 8.24e-3],
            [-5.9e-3, -2.1383e-3, -8.24e-3, -2.4895e-3],
            [-18.8e-3, -2.1383e-3, -1.6795e-3, 1.6795e-3],
        ]),
        probe_x: -18.15e-3,
        probe_y: 0.0,
        probe_half: PROBE_HALF,
        patch_lo_x: -18.8e-3,
        patch_hi_x: 5.9e-3,
        patch_lo_y: -8.24e-3,
        patch_hi_y: 8.24e-3,
        name: "othman58",
    }
}

/// Othman first-design point (paper Table 1): L = 12.44 mm,
/// y0 = 3.760 mm, W0 = 3.360 mm, slot 1 mm (synthesis §(d));
/// W 16.48 mm and the 42.28 × 37.6 mm board as in the final
/// design. Paper CST first-design f0 = 5.566 GHz. Notch width =
/// 3.360 + 2×1.0 = 5.360 mm; line from the notch top
/// (x = −6.22 + 3.76 = −2.46 mm) to the board edge; probe at the
/// line far end as in `othman58_spec`. Same mesh as the final
/// design. f_sigma = 5.566 GHz (the paper's CST f0 for this point).
pub fn othman58_first_spec() -> PatchSpec {
    PatchSpec {
        sub_hx: 18.8e-3,
        sub_hy: 21.14e-3,
        sub_h: 1.6e-3,
        eps_r: 3.92,
        tand: 0.02,
        f_sigma: 5.566e9,
        shape: PatchShape::Rects(vec![
            [-2.46e-3, 6.22e-3, -8.24e-3, 8.24e-3],
            [-6.22e-3, -2.46e-3, 2.68e-3, 8.24e-3],
            [-6.22e-3, -2.46e-3, -8.24e-3, -2.68e-3],
            [-18.8e-3, -2.46e-3, -1.68e-3, 1.68e-3],
        ]),
        probe_x: -18.15e-3,
        probe_y: 0.0,
        probe_half: PROBE_HALF,
        patch_lo_x: -18.8e-3,
        patch_hi_x: 6.22e-3,
        patch_lo_y: -8.24e-3,
        patch_hi_y: 8.24e-3,
        name: "othman58_first",
    }
}

/// Othman round-3 retune (iteration round 3, 2026-11-21): patch
/// resonant length L = 12.15 mm (+0.35 mm on the frozen 11.8 mm),
/// symmetric extension — patch x ∈ [−6.075, +6.075] mm, notch top
/// moves with the −x edge (−2.1383 → −2.3133 mm) so the inset depth
/// stays 3.7617 mm; slot 0.81 mm, feed width 3.359 mm, substrate
/// 37.6 × 42.28, εr 3.92, probe at −18.15 mm — all unchanged.
/// Paper basis (Othman et al. 2014, read from the PDF this round):
/// the paper's own tuning narrative says decreasing L raises f0
/// (Table 3: −0.01 mm → +3 MHz, ≈ −300 MHz/mm; Table 1 → Fig. 3:
/// L 12.44 → 11.8 raised CST f0 5.566 → 5.800 GHz, ≈ −366 MHz/mm),
/// so the +130 MHz dip offset on combined+mode-3 (5930 vs 5800 MHz)
/// calls for L UP by ≈0.36–0.43 mm; 12.15 mm is the midpoint of the
/// two paper-slope estimates and sits INSIDE the paper's own bracket
/// [11.8 final (Fig. 3), 12.44 calculated (Table 1)]. The slot-width
/// alternative is excluded by the paper's Table 4 (narrower slot
/// raises f0 — wrong way; wider slot ≈ −105 MHz/mm would need
/// ≈2.05 mm, far outside the paper's 0.7–0.9 mm study). NOT a
/// freeze change: the frozen othman58 spec is untouched; this is a
/// separate retune spec. Same mesh as the final design. f_sigma =
/// 5.8 GHz (the measured f0 target).
pub fn othman58_L1215_spec() -> PatchSpec {
    PatchSpec {
        sub_hx: 18.8e-3,
        sub_hy: 21.14e-3,
        sub_h: 1.6e-3,
        eps_r: 3.92,
        tand: 0.02,
        f_sigma: 5.8e9,
        shape: PatchShape::Rects(vec![
            [-2.3133e-3, 6.075e-3, -8.24e-3, 8.24e-3],
            [-6.075e-3, -2.3133e-3, 2.4895e-3, 8.24e-3],
            [-6.075e-3, -2.3133e-3, -8.24e-3, -2.4895e-3],
            [-18.8e-3, -2.3133e-3, -1.6795e-3, 1.6795e-3],
        ]),
        probe_x: -18.15e-3,
        probe_y: 0.0,
        probe_half: PROBE_HALF,
        patch_lo_x: -18.8e-3,
        patch_hi_x: 6.075e-3,
        patch_lo_y: -8.24e-3,
        patch_hi_y: 8.24e-3,
        name: "othman58_L1215",
    }
}

/// Look a frozen spec up by name: "snyder" | "rana" | "ansof" |
/// "circ" | "parthiban" | "patch58". Panics on an unknown name.
pub fn patch_spec(name: &str) -> PatchSpec {
    match name {
        "snyder" => snyder_spec(),
        "rana" => rana_spec(),
        "ansof" => ansof_spec(),
        "circ" => circ_spec(),
        "parthiban" => parthiban_spec(),
        "patch58" => patch58_spec(),
        "othman58" => othman58_spec(),
        "othman58_first" => othman58_first_spec(),
        "othman58_L1215" => othman58_L1215_spec(),
        _ => panic!("unknown patch spec {name:?}"),
    }
}

/// Graded x/y mesh for a patch spec: (xb, dxc, yb, dyc) with
/// dx_fine/dy_fine = `d_fine` near the patch (patch interval ±
/// `margin`) grading to `d_coarse` at the domain ends, domain
/// ±`domain_hx` / ±`domain_hy`. `keepout_half` (mm, 0 = off) keeps a
/// box of that half-width around the probe at KEEPOUT_D cells.
pub fn patch_xy_mesh(
    spec: &PatchSpec,
    d_fine: f32,
    d_coarse: f32,
    margin: f32,
    keepout_half: f32,
    domain_hx: f32,
    domain_hy: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let ko_x = if keepout_half > 0.0 {
        Some((spec.probe_x, keepout_half, KEEPOUT_D))
    } else {
        None
    };
    let ko_y = if keepout_half > 0.0 {
        Some((spec.probe_y, keepout_half, KEEPOUT_D))
    } else {
        None
    };
    let (xb, dxc) = graded_axis_interval(
        -domain_hx,
        domain_hx,
        spec.patch_lo_x,
        spec.patch_hi_x,
        spec.sub_hx,
        margin,
        d_fine,
        d_coarse,
        ko_x,
        false,
        false,
    );
    let (yb, dyc) = graded_axis_interval(
        -domain_hy,
        domain_hy,
        spec.patch_lo_y,
        spec.patch_hi_y,
        spec.sub_hy,
        margin,
        d_fine,
        d_coarse,
        ko_y,
        false,
        false,
    );
    (xb, dxc, yb, dyc)
}

/// A grid for `spec`: graded z (`n_sub` substrate layers,
/// dz_fine = sub_h/n_sub, coarse dz = DZ in air) over the Snyder
/// z extent [z_lo, z_hi], composed with the graded x/y mesh
/// (`d_fine` near the patch, grading to `d_coarse`, patch ±
/// `margin`, `keepout_half` port keep-out around the probe).
/// Domain: ±`domain_hx` / ±`domain_hy` (frozen: sub_half + 7.2 mm
/// per side, the Snyder pattern).
pub fn patch_grid(
    spec: &PatchSpec,
    n_sub: usize,
    d_fine: f32,
    d_coarse: f32,
    margin: f32,
    keepout_half: f32,
    domain_hx: f32,
    domain_hy: f32,
    z_lo: f32,
    z_hi: f32,
) -> YeeGrid {
    let dz_fine = spec.sub_h / n_sub as f32;
    let (zb, dzc, _, _) = graded_z_mesh(n_sub, dz_fine, DZ, z_lo, z_hi, spec.sub_h);
    let (xb, dxc, yb, dyc) =
        patch_xy_mesh(spec, d_fine, d_coarse, margin, keepout_half, domain_hx, domain_hy);
    let nx = dxc.len();
    let ny = dyc.len();
    YeeGrid::new_graded_xyz(nx, ny, xb, dxc, yb, dyc, zb, dzc)
}

/// The frozen grid for a named patch: `patch_grid` with the spec's
/// own mesh (see `PatchSpec::mesh`), domain sub_half + 7.2 mm per
/// side, z [Z_LO, Z_HI].
pub fn patch_grid_default(name: &str) -> YeeGrid {
    let spec = patch_spec(name);
    let (n_sub, d_fine, d_coarse, margin, keepout_half) = spec.mesh();
    patch_grid(
        &spec,
        n_sub,
        d_fine,
        d_coarse,
        margin,
        keepout_half,
        spec.sub_hx + 7.2e-3,
        spec.sub_hy + 7.2e-3,
        Z_LO,
        Z_HI,
    )
}

/// Production default blend mode (see `substrate_fill`): 2 =
/// harmonic transverse. Decided 2026-12-12; the WebGPU bench made
/// absent `blendMode` mean 2 in v6.54 (2026-12-15), explicit values
/// including 0 respected. The no-blend entry points below
/// (`build_snyder`, `build_snyder_wire`, `build_patch_wire`) use
/// this so the Rust and bench defaults agree.
pub const DEFAULT_BLEND_MODE: u8 = 2;

/// Sub-cell material blending (openEMS-style quarter-cell probing,
/// reimplemented from first principles — see the openEMS docs note
/// `fdtd-rework/openems-algorithms-docs.md` §2.3; no GPL source read).
///
/// For an E-sample, probe the material at the four quarter-cell positions
/// in the two directions transverse to the component (Ex → y,z; Ey → x,z;
/// Ez → x,y) and return the fraction inside dielectric, multiplied by
/// the ALONG-EDGE overlap fraction. The along-edge factor matters
/// because a Yee edge spans a full cell in its own direction: an Ez edge
/// at the patch plane (z = SUB_H) spans [SUB_H−dz/2, SUB_H+dz/2], half
/// of it in air, so its fill is 0.5 even though all four transverse
/// probes (at z = SUB_H, on the boundary) test as inside. Without the
/// along-edge factor the top Ez layer keeps full εr=4.4 and f0 stays low
/// — this was the dominant error (see the z-refinement ladder:
/// 3→6→12 layers moved f0 2020→2203→2317 MHz).
/// The effective permittivity/conductivity is the arithmetic mean over
/// the probes: eps_eff = 1 + f·(EPS_R−1), sigma_eff = f·sigma_sub.
/// `dz_loc` is the local z size at this sample: dzc[k] for an Ex/Ey
/// cell sample, the dual-cell size 1/idzn[k] for an Ez plane sample.
/// `dx_loc`/`dy_loc` are the local x/y sizes: the dual-cell size
/// 1/idxn[i] (resp. 1/idyn[j]) for the component's own direction
/// (Ex → dxn, Ey → dyn), the cell size dxc[i] (resp. dyc[j]) for a
/// transverse direction. `k_ground`/`k_patch` are the mesh's
/// ground/patch Ex/Ey planes.
///
/// Returns (eps_eff, sigma_eff). `blend_mode` selects the combination
/// rule (0 = arithmetic mean over the total fill fraction
/// f = f_trans·f_along). Mode 1 (harmonic along-edge): the edge's
/// length segments are in series, so the along-edge combination is
/// harmonic — 1/eps = f_along/eps_in + (1−f_along), with eps_in the
/// transverse-arithmetic eps — while the transverse combination stays
/// arithmetic. This is the standard series/parallel-capacitor
/// treatment for the field component normal to the interface it
/// crosses along its length (notably Ez at the substrate top/bottom
/// planes, where f_along = 1/2). Mode 2 (harmonic transverse): the
/// four quarter-cell probes combine harmonically, then the along-edge
/// factor applies arithmetically. Mode 3 (pure cell-centre assignment,
/// the averaging-swap control arm — residual-gap hypothesis 2026-11-20):
/// no probing at all; f = 1 iff the sample centre is inside the
/// substrate box and outside the probe air column, else 0. Sigma stays
/// arithmetic (fill-fraction weighted) in all modes — its effect on f0 is
/// negligible and a series treatment of a lossy dielectric needs the
/// complex permittivity, out of scope here.
fn substrate_fill(
    spec: &PatchSpec,
    comp: usize,
    x: f32,
    y: f32,
    z: f32,
    k: isize,
    dz_loc: f32,
    dx_loc: f32,
    dy_loc: f32,
    k_ground: isize,
    k_patch: isize,
    sigma_sub: f32,
    blend_mode: u8,
) -> (f32, f32) {
    let sub_hx = spec.sub_hx;
    let sub_hy = spec.sub_hy;
    let sub_h = spec.sub_h;
    let eps_r = spec.eps_r;
    // Probe point is dielectric iff inside the substrate box and outside
    // the probe air column (same test as the per-sample loops, applied
    // per probe; the Ex k-range rule uses the sample's k).
    let is_diel = |px: f32, py: f32, pz: f32| -> bool {
        if px.abs() > sub_hx || py.abs() > sub_hy || pz < 0.0 || pz > sub_h {
            return false;
        }
        // Air column under the probe (same test as the per-sample loops;
        // the Ex k-range rule uses the sample's k).
        if (px - spec.probe_x).abs() < spec.probe_half + dx_loc
            && (py - spec.probe_y).abs() < spec.probe_half + dy_loc
            && (comp != 0 || (k >= k_ground && k <= k_patch))
        {
            return false;
        }
        true
    };
    // Mode 3: pure cell-centre assignment (no quarter-cell probing) —
    // the averaging-swap control arm (residual-gap hypothesis
    // 2026-11-20). f = 1 iff the sample centre is inside the substrate
    // box and outside the probe air column, else 0. Same is_diel test
    // as the probe rule (including the Ex k-range rule and the
    // local-size air-column padding), so the ONLY difference from
    // mode 0 is the probing.
    if blend_mode == 3 {
        let f = if is_diel(x, y, z) { 1.0 } else { 0.0 };
        return (1.0 + f * (eps_r - 1.0), f * sigma_sub);
    }
    let (ox, oy, oz) = match comp {
        0 => (0.0, dy_loc / 4.0, dz_loc / 4.0), // Ex: transverse y, z
        1 => (dx_loc / 4.0, 0.0, dz_loc / 4.0), // Ey: transverse x, z
        _ => (dx_loc / 4.0, dy_loc / 4.0, 0.0), // Ez: transverse x, y
    };
    let mut n = 0;
    for sx in [-1.0f32, 1.0] {
        for sy in [-1.0f32, 1.0] {
            // The two transverse offsets; the along-edge offset is 0.
            let (px, py, pz) = match comp {
                0 => (x, y + sy * oy, z + sx * oz),
                1 => (x + sx * ox, y, z + sy * oz),
                _ => (x + sx * ox, y + sy * oy, z),
            };
            if is_diel(px, py, pz) {
                n += 1;
            }
        }
    }
    let f_trans = n as f32 / 4.0;
    // Along-edge overlap: the edge spans a full cell in its own direction.
    // (Ex → x vs ±sub_hx; Ey → y vs ±sub_hy; Ez → z vs [0, sub_h].)
    let (lo, hi, a, b) = match comp {
        0 => (x - dx_loc / 2.0, x + dx_loc / 2.0, -sub_hx, sub_hx),
        1 => (y - dy_loc / 2.0, y + dy_loc / 2.0, -sub_hy, sub_hy),
        _ => (z - dz_loc / 2.0, z + dz_loc / 2.0, 0.0, sub_h),
    };
    let overlap = (hi.min(b) - lo.max(a)).max(0.0);
    let f_along = overlap / (hi - lo);
    let f = f_trans * f_along;
    let eps = match blend_mode {
        1 => {
            // Harmonic along-edge (series): 1/eps = f_along/eps_in +
            // (1-f_along), eps_in the transverse-arithmetic eps.
            let eps_in = 1.0 + f_trans * (eps_r - 1.0);
            1.0 / (f_along / eps_in + (1.0 - f_along))
        }
        2 => {
            // Harmonic transverse: eps_trans from the harmonic mean of
            // the four probes, then the along-edge factor arithmetically.
            let eps_trans = 1.0 / (f_trans / eps_r + (1.0 - f_trans));
            1.0 + f_along * (eps_trans - 1.0)
        }
        _ => 1.0 + f * (eps_r - 1.0),
    };
    (eps, f * sigma_sub)
}

/// Voxelize the Snyder patch into `mat` (production construction):
/// PEC post + Norton gap port over a volumetric ground. Returns the
/// feed descriptor and no thin wire. Blend mode
/// `DEFAULT_BLEND_MODE` (2, harmonic transverse).
pub fn build_snyder(g: &YeeGrid, mat: &mut Materials, dt: f32) -> (Feed, Option<ThinWire>) {
    let (feed, _) = build_patch(g, mat, dt, &snyder_spec(), true, DEFAULT_BLEND_MODE, 1);
    (feed, None)
}

/// `build_snyder` with an explicit blend mode (see `substrate_fill`):
/// 0 = arithmetic, 1 = harmonic along-edge,
/// 2 = harmonic transverse (production default).
pub fn build_snyder_blend(
    g: &YeeGrid,
    mat: &mut Materials,
    dt: f32,
    blend_mode: u8,
) -> (Feed, Option<ThinWire>) {
    let (feed, _) = build_patch(g, mat, dt, &snyder_spec(), true, blend_mode, 1);
    (feed, None)
}

/// The original thin-wire construction: Holland/Simpson filament over
/// the zero-thickness sheet ground. Retained for comparison studies.
/// Blend mode `DEFAULT_BLEND_MODE` (2, harmonic transverse).
pub fn build_snyder_wire(g: &YeeGrid, mat: &mut Materials, dt: f32) -> (Feed, ThinWire) {
    let (feed, wire) = build_patch(g, mat, dt, &snyder_spec(), false, DEFAULT_BLEND_MODE, 1);
    (feed, wire.expect("wire construction returns a wire"))
}

/// `build_snyder_wire` with an explicit blend mode (see
/// `substrate_fill`).
pub fn build_snyder_wire_blend(
    g: &YeeGrid,
    mat: &mut Materials,
    dt: f32,
    blend_mode: u8,
) -> (Feed, ThinWire) {
    let (feed, wire) = build_patch(g, mat, dt, &snyder_spec(), false, blend_mode, 1);
    (feed, wire.expect("wire construction returns a wire"))
}

/// Voxelize an arbitrary frozen patch `spec` into `mat`
/// (production construction): PEC post + Norton gap port over a
/// volumetric ground, with an explicit blend mode.
pub fn build_patch_blend(
    g: &YeeGrid,
    mat: &mut Materials,
    dt: f32,
    spec: &PatchSpec,
    blend_mode: u8,
) -> (Feed, Option<ThinWire>) {
    let (feed, _) = build_patch(g, mat, dt, spec, true, blend_mode, 1);
    (feed, None)
}

/// `build_patch` with an explicit PEC post radius (cells): radius 1
/// is the production 5-cell plus-cross; radius 3 is 13 cells (the
/// K2' experiment — a physical-size post at fine probe cells).
pub fn build_patch_post(
    g: &YeeGrid,
    mat: &mut Materials,
    dt: f32,
    spec: &PatchSpec,
    production: bool,
    blend_mode: u8,
    post_radius: usize,
) -> (Feed, Option<ThinWire>) {
    build_patch(g, mat, dt, spec, production, blend_mode, post_radius)
}

/// `build_patch_blend` with an explicit PEC post radius (cells).
pub fn build_patch_blend_post(
    g: &YeeGrid,
    mat: &mut Materials,
    dt: f32,
    spec: &PatchSpec,
    blend_mode: u8,
    post_radius: usize,
) -> (Feed, Option<ThinWire>) {
    let (feed, _) = build_patch(g, mat, dt, spec, true, blend_mode, post_radius);
    (feed, None)
}

/// The thin-wire construction for an arbitrary patch spec:
/// Holland/Simpson filament over the zero-thickness sheet ground.
/// Blend mode `DEFAULT_BLEND_MODE` (2, harmonic transverse).
pub fn build_patch_wire(
    g: &YeeGrid,
    mat: &mut Materials,
    dt: f32,
    spec: &PatchSpec,
) -> (Feed, ThinWire) {
    let (feed, wire) = build_patch(g, mat, dt, spec, false, DEFAULT_BLEND_MODE, 1);
    (feed, wire.expect("wire construction returns a wire"))
}

/// `build_patch_wire` with an explicit blend mode (see
/// `substrate_fill`).
pub fn build_patch_wire_blend(
    g: &YeeGrid,
    mat: &mut Materials,
    dt: f32,
    spec: &PatchSpec,
    blend_mode: u8,
) -> (Feed, ThinWire) {
    let (feed, wire) = build_patch(g, mat, dt, spec, false, blend_mode, 1);
    (feed, wire.expect("wire construction returns a wire"))
}

/// The Ez-centre index range within the substrate footprint
/// (|xe| <= SUB_XY/2, |ye| <= SUB_XY/2), as (i_lo, i_hi, j_lo, j_hi)
/// with half-open ends. The volumetric ground covers this range.
/// (Production uniform mesh: 14..218 on both axes.)
pub fn patch_ez_footprint(
    g: &YeeGrid,
    sub_hx: f32,
    sub_hy: f32,
) -> (usize, usize, usize, usize) {
    let i_lo = (0..g.nx).find(|&i| g.xe(i) >= -sub_hx).unwrap_or(0);
    let i_hi = (0..g.nx)
        .rev()
        .find(|&i| g.xe(i) <= sub_hx)
        .map(|i| i + 1)
        .unwrap_or(0);
    let j_lo = (0..g.ny).find(|&j| g.ye(j) >= -sub_hy).unwrap_or(0);
    let j_hi = (0..g.ny)
        .rev()
        .find(|&j| g.ye(j) <= sub_hy)
        .map(|j| j + 1)
        .unwrap_or(0);
    (i_lo, i_hi, j_lo, j_hi)
}

pub fn snyder_ez_footprint(g: &YeeGrid) -> (usize, usize, usize, usize) {
    patch_ez_footprint(g, SUB_XY / 2.0, SUB_XY / 2.0)
}

/// Generalize `build_snyder` to an arbitrary frozen patch `spec`:
/// the substrate box, ground/patch sheets, probe column and blend
/// all come from the spec; the feed (PEC post + Norton gap port over
/// a volumetric ground, or the Holland/Simpson thin wire when
/// `production` is false) is identical. `post_radius` is the PEC
/// post plus-cross radius in cells (1 = the production 5-cell cross,
/// 3 = 13 cells; the K2' experiment). The Snyder wrappers above
/// pass `snyder_spec()`, so the Snyder voxelization is unchanged.
pub fn build_patch(
    g: &YeeGrid,
    mat: &mut Materials,
    dt: f32,
    spec: &PatchSpec,
    production: bool,
    blend_mode: u8,
    post_radius: usize,
) -> (Feed, Option<ThinWire>) {
    // The mesh may be uniform (production) or graded in x/y and z; all
    // positions below come from the grid itself (xb/yb/zb, cell centres),
    // never from uniform (i+0.5)*DX+X0 formulas. The domain must cover
    // the substrate on both axes.
    assert!(
        g.xb[0] <= -spec.sub_hx && g.xb[g.nx] >= spec.sub_hx
            && g.yb[0] <= -spec.sub_hy && g.yb[g.ny] >= spec.sub_hy,
        "mesh x/y domain must cover the substrate (xb=[{}, {}], yb=[{}, {}])",
        g.xb[0],
        g.xb[g.nx],
        g.yb[0],
        g.yb[g.ny]
    );
    // z-planes from the mesh itself (uniform: 31/34; graded: wherever
    // the builder put the ground/patch cell centres).
    let (k_ground, k_patch) = z_planes(g, spec.sub_h);
    let eps0 = 8.854_187_817e-12f32;
    let sigma_sub =
        2.0 * std::f32::consts::PI * spec.f_sigma * eps0 * spec.eps_r * spec.tand;

    // Probe footprint in Ez indices (cell-centered x,y): the Ez cell
    // centre nearest the probe position (spec.probe_x, spec.probe_y)
    // among cells whose centre lies on patch metal
    // (spec.patch_contains). The probe sits exactly on a patch edge
    // for the notched antennas (Rana: notch top edge; patch58: notch
    // inner edge), and the plain nearest centre can land on the void
    // side of the edge — the PEC post then stands in the notch void,
    // unconnected to the patch, and the port sees only stub
    // capacitance (Rana mode 0, bench v6.26: no X=0 crossing,
    // Rin < 1 ohm, S11min 0 dB). The physical pin is 1.3 mm square
    // and straddles the edge, so the discrete source must sit on
    // metal. For probes well inside the patch this is the same cell
    // as the plain nearest-centre search (the separable argmin is
    // already patch-covered), so Snyder/AN-SOF/circ/Parthiban
    // checksums are unchanged.
    let (pc_i, pc_j) = (0..g.nx)
        .flat_map(|i| (0..g.ny).map(move |j| (i, j)))
        .filter(|&(i, j)| spec.patch_contains(g.xe(i), g.ye(j)))
        .min_by(|&(ai, aj), &(bi, bj)| {
            let da = (g.xe(ai) - spec.probe_x).powi(2)
                + (g.ye(aj) - spec.probe_y).powi(2);
            let db = (g.xe(bi) - spec.probe_x).powi(2)
                + (g.ye(bj) - spec.probe_y).powi(2);
            da.partial_cmp(&db).unwrap()
        })
        .map(|(i, j)| (i as isize, j as isize))
        .expect("no patch-covered Ez cell near probe");
    // Thin-wire model: single-cell (1×1) wire instead of 3×3 block.
    // The Taflove/Umashankar correction accounts for the wire radius.
    let pr: isize = 0; // 1x1 thin wire (was 3x3 block)

    // Probe z-range in Ez indices. Per research (Boonzaaier & Pistorius via
    // Douglas et al.): the via's top Ez=0 cell must have its upper edge
    // COINCIDENT with the patch Ex/Ey=0 plane. The top via cell's centre
    // ze[k_patch] is the patch plane (1.575 mm); the cell above it would
    // jump OVER the plane.
    let k_probe_lo = k_ground + 2;
    let k_probe_hi = k_patch;
    // Gap/source cell: first Ez plane above the ground cell centre,
    // between ground and via.
    let k_src = k_ground + 1;

    // --- Substrate dielectric, sub-cell blended (all three E components) ---
    // Each sample's effective (eps, sigma) is the arithmetic mean over its
    // four quarter-cell probes (see substrate_fill). Samples just outside
    // the box (within a quarter cell) are included so boundary cells pick
    // up their partial fill; interior samples get f=1 and are unchanged.
    for k in 0..g.nz {
        let zc = g.ze(k); // Ex/Ey plane height (cell centre)
        if zc < -g.dzc[k] / 4.0 || zc > spec.sub_h + g.dzc[k] / 4.0 {
            continue;
        }
        for j in 0..g.ny {
            let y = g.ye(j);
            if y.abs() > spec.sub_hy + g.dyc[j] / 4.0 {
                continue;
            }
            for i in 0..=g.nx {
                let x = g.xb_at(i);
                if x < -spec.sub_hx || x > spec.sub_hx {
                    continue;
                }
                let (eps, sig) = substrate_fill(
                    spec,
                    0,
                    x,
                    y,
                    zc,
                    k as isize,
                    g.dzc[k],
                    g.dxn(i),
                    g.dyc[j],
                    k_ground as isize,
                    k_patch as isize,
                    sigma_sub,
                    blend_mode,
                );
                if eps > 1.0 || sig > 0.0 {
                    mat.set_dielectric(0, g.ex_idx(i, j, k), eps, sig, dt);
                }
            }
        }
    }
    // Ey and Ez substrate: same footprint (sample positions differ by < dx/2;
    // the box test below is per-component for correctness).
    for k in 0..g.nz {
        for j in 0..=g.ny {
            let y = g.yb_at(j);
            if y < -spec.sub_hy || y > spec.sub_hy {
                continue;
            }
            let zc = g.ze(k);
            if zc < -g.dzc[k] / 4.0 || zc > spec.sub_h + g.dzc[k] / 4.0 {
                continue;
            }
            for i in 0..g.nx {
                let x = g.xe(i);
                if x.abs() > spec.sub_hx + g.dxc[i] / 4.0 {
                    continue;
                }
                let (eps, sig) = substrate_fill(
                    spec,
                    1,
                    x,
                    y,
                    zc,
                    k as isize,
                    g.dzc[k],
                    g.dxc[i],
                    g.dyn_cell(j),
                    k_ground as isize,
                    k_patch as isize,
                    sigma_sub,
                    blend_mode,
                );
                if eps > 1.0 || sig > 0.0 {
                    mat.set_dielectric(1, g.ey_idx(i, j, k), eps, sig, dt);
                }
            }
        }
    }
    for k in 0..=g.nz {
        let z = g.zb[k];
        if z < 0.0 || z > spec.sub_h {
            continue;
        }
        for j in 0..g.ny {
            let y = g.ye(j);
            if y.abs() > spec.sub_hy + g.dyc[j] / 4.0 {
                continue;
            }
            for i in 0..g.nx {
                let x = g.xe(i);
                if x.abs() > spec.sub_hx + g.dxc[i] / 4.0 {
                    continue;
                }
                let (eps, sig) = substrate_fill(
                    spec,
                    2,
                    x,
                    y,
                    z,
                    k as isize,
                    g.dzn(k),
                    g.dxc[i],
                    g.dyc[j],
                    k_ground as isize,
                    k_patch as isize,
                    sigma_sub,
                    blend_mode,
                );
                if eps > 1.0 || sig > 0.0 {
                    mat.set_dielectric(2, g.ez_idx(i, j, k), eps, sig, dt);
                }
            }
        }
    }

    // --- Ground PEC sheet (z=0): tangential E = 0 ---
    for j in 0..g.ny {
        let y = g.ye(j);
        if y < -spec.sub_hy || y > spec.sub_hy {
            continue;
        }
        for i in 0..=g.nx {
            let x = g.xb_at(i);
            if x >= -spec.sub_hx && x <= spec.sub_hx {
                mat.set_pec(0, g.ex_idx(i, j, k_ground));
            }
        }
    }
    for j in 0..=g.ny {
        let y = g.yb_at(j);
        if y < -spec.sub_hy || y > spec.sub_hy {
            continue;
        }
        for i in 0..g.nx {
            let x = g.xe(i);
            if x >= -spec.sub_hx && x <= spec.sub_hx {
                mat.set_pec(1, g.ey_idx(i, j, k_ground));
            }
        }
    }

    // --- Patch PEC sheet (z=sub_h): the spec's shape (rect union / circle) ---
    for j in 0..g.ny {
        let y = g.ye(j);
        if y < spec.patch_lo_y || y > spec.patch_hi_y {
            continue;
        }
        for i in 0..=g.nx {
            let x = g.xb_at(i);
            if spec.patch_contains(x, y) {
                mat.set_pec(0, g.ex_idx(i, j, k_patch));
            }
        }
    }
    for j in 0..=g.ny {
        let y = g.yb_at(j);
        if y < spec.patch_lo_y || y > spec.patch_hi_y {
            continue;
        }
        for i in 0..g.nx {
            let x = g.xe(i);
            if spec.patch_contains(x, y) {
                mat.set_pec(1, g.ey_idx(i, j, k_patch));
            }
        }
    }

    let thin_wire = if production {
        // --- PEC post (production feed) ---
        // Ez PEC in a plus-cross of radius `post_radius` at the probe
        // column, k_probe_lo..=hi — the voxelized pin. Radius 1 is
        // the production 5-cell cross (1.5 mm across at 0.5 mm
        // cells); radius 3 is 13 cells (K2': a physical-size post
        // at fine probe cells, testing whether post size drives the
        // resonance weakening). Radius 0 is NO post (the lumped-sheet
        // feed, residual-gap hypothesis 2026-11-20 experiment 2):
        // the probe column stays vacuum and the port is distributed
        // over it by port_span; the volumetric ground below is
        // unaffected. Generated programmatically so any radius is the
        // same plus-cross family. The Norton source drives the gap
        // cell below it (k_src) against the volumetric ground.
        if post_radius > 0 {
            let mut post_cells = vec![(0isize, 0isize)];
            for d in 1..=post_radius as isize {
                post_cells.push((d, 0));
                post_cells.push((-d, 0));
                post_cells.push((0, d));
                post_cells.push((0, -d));
            }
            for (di, dj) in post_cells {
                let ii = (pc_i + di) as usize;
                let jj = (pc_j + dj) as usize;
                for k in k_probe_lo..=k_probe_hi {
                    mat.set_pec(2, g.ez_idx(ii, jj, k));
                }
            }
        }
        // --- Volumetric ground ---
        // Ez PEC at k=30 and k=31 over the ground footprint: kills the
        // sheet's mirror image of the gap cell (see module docs). The
        // index range is the Ez centres within the substrate footprint,
        // computed from the mesh (production: 14..218).
        let (i_lo, i_hi, j_lo, j_hi) =
            patch_ez_footprint(g, spec.sub_hx, spec.sub_hy);
        for j in j_lo..j_hi {
            for i in i_lo..i_hi {
                mat.set_pec(2, g.ez_idx(i, j, k_ground));
                mat.set_pec(2, g.ez_idx(i, j, k_ground - 1));
            }
        }
        None
    } else {
        // --- Probe thin wire (Holland/Simpson subcell model) ---
        // The wire is NOT a PEC cell. The Holland/Simpson model represents it as
        // an auxiliary 1D transmission-line system coupled bidirectionally to the
        // FDTD grid (samples Ez EMF, deposits current back). No side-wall Ex/Ey
        // PEC (thin wire has no resolved side walls).
        let pi0 = (pc_i - pr).max(0) as usize;
        let pj0 = (pc_j - pr).max(0) as usize;
        // Thin-wire model for the probe. Physical probe is 1.3mm square, but
        // the thin-wire subcell model requires a < Δ/2. Using a=0.1mm as a
        // starting point.
        const WIRE_RADIUS: f32 = 0.1e-3; // 0.1 mm
        // The Holland/Simpson coupling distance is 0.23·dx and the radius
        // must stay below it. On a fine mesh (dx=0.25 mm) the 0.1 mm
        // radius exceeds it (0.23·0.25 = 0.0575 mm), so clamp to
        // 0.2·dx_local. Uniform mesh (dx=0.5): 0.2·dx = 0.1 mm, unchanged.
        let wire_radius = WIRE_RADIUS.min(0.2 * g.dxc[pc_i as usize]);
        Some(ThinWire::new(
            pi0, // i0 (pc_i since pr=0)
            pj0, // j0 (pc_j since pr=0)
            k_probe_lo,
            k_probe_hi,
            // Local cell sizes at the probe column (uniform: DX, DY).
            g.dxc[pc_i as usize],
            g.dyc[pc_j as usize],
            // All wire cells lie in the substrate, where dzc is the
            // single fine size (dz_fine); the wire's one dz is exact.
            g.dzc[k_probe_lo],
            wire_radius,
            true, // top terminates on the patch (PEC, V=0)
        ))
    };
    // --- Feed descriptor ---
    let src_i = pc_i as usize;
    let src_j = pc_j as usize;
    // Ampère loop at the gap H-plane, enclosing the probe.
    // (pc_i,pc_j) is the probe cell; loop extends ±2 cells around it.
    let pi0 = pc_i.max(0) as usize;
    let pj0 = pc_j.max(0) as usize;
    let li0 = pi0.saturating_sub(2);
    let li1 = (pi0 + 3).min(g.nx);
    let lj0 = pj0.saturating_sub(2);
    let lj1 = (pj0 + 3).min(g.ny);
    let feed = Feed {
        src_i,
        src_j,
        src_k: k_src,
        k_loop: k_src,
        hx_j_lo: lj0,
        hx_j_hi: lj1.min(g.ny),
        hx_i0: li0,
        hx_i1: li1,
        hy_i_lo: li0,
        hy_i_hi: li1.min(g.nx),
        hy_j0: lj0,
        hy_j1: lj1,
    };
    (feed, thin_wire)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sums(mat: &Materials) -> (f64, f64, usize, usize, usize) {
        let s = |v: &Vec<f32>| v.iter().map(|&x| x as f64).sum::<f64>();
        let c = |v: &Vec<u8>| v.iter().filter(|&&x| x != 0).count();
        (s(&mat.ca_x), s(&mat.cb_z), c(&mat.pec_x), c(&mat.pec_y), c(&mat.pec_z))
    }

    /// The HISTORICAL uniform Snyder geometry must reproduce the
    /// validated reference construction (examples/snyder_ref.rs
    /// checksums at CFL 0.1, matched exactly by the WebGPU builder):
    /// PEC post + volumetric ground over the shared substrate/sheets.
    /// This pins the uniform baseline (232×232×61, f0 ≈2020 MHz);
    /// it is SUPERSEDED as the production default by
    /// `snyder_grid_default()` (keep-out N=24, see
    /// `default_snyder_is_keepout24`) as of 2026-11-11, and is
    /// retained here as the comparison / regression reference.
    /// Blend mode pinned to explicit 0 (arithmetic): these checksums
    /// predate the blend-2 production default (2026-12-15 bench
    /// v6.54; Rust mirror 2026-12-16).
    #[test]
    fn uniform_snyder_matches_reference_checksums() {
        let g = snyder_grid();
        let dt = g.courant_dt(0.1);
        let mut mat = Materials::vacuum(NX, NY, NZ, dt);
        let (feed, wire) = build_snyder_blend(&g, &mut mat, dt, 0);
        assert!(wire.is_none());
        assert_eq!((feed.src_i, feed.src_j, feed.src_k), (102, 115, 32));
        let (ca_x, cb_z, pec_x, pec_y, pec_z) = sums(&mat);
        assert_eq!((pec_x, pec_y, pec_z), (45744, 45612, 83242));
        assert!((ca_x - 3.297412e6).abs() / 3.297412e6 < 1e-5, "ca_x {ca_x}");
        // cb_z at CFL 0.1 with quarter-cell blending (35806.007); the
        // pre-blending expectation 35802.07 is stale. Consistent with
        // snyder_ref's cb_z 7.161200e4 at CFL 0.2.
        assert!((cb_z - 3.580601e4).abs() / 3.580601e4 < 1e-5, "cb_z {cb_z}");
    }

    /// The production default grid (`snyder_grid_default()`, keep-out
    /// N=24 as of 2026-11-11) must reproduce the verified anchor
    /// checksums (examples/snyder_ref.rs with NO env vars, CFL 0.2;
    /// matched exactly by the WebGPU builder and the cw-r10 default
    /// job): grid 255×282×88, source cell (100,140,35), PEC counts
    /// 79498/79498/129291. The old uniform production numbers
    /// (232×232×61, src (102,115,32), pec 45744/45612/83242) are
    /// SUPERSEDED — see `uniform_snyder_matches_reference_checksums`,
    /// which now pins the historical baseline only. ca/cb pins are
    /// blend-2 (`DEFAULT_BLEND_MODE`, production default since bench
    /// v6.54 2026-12-15, Rust mirror 2026-12-16; blend-0 pins were
    /// ca_x 6.352876e6 / cb_z 2.410778e4).
    #[test]
    fn default_snyder_is_keepout24() {
        let g = snyder_grid_default();
        assert_eq!((g.nx, g.ny, g.nz), (255, 282, 88));
        let dt = g.courant_dt(0.2);
        assert!((dt - 4.102904e-14).abs() / 4.102904e-14 < 1e-5, "dt {dt}");
        let mut mat = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        let (feed, wire) = build_snyder(&g, &mut mat, dt);
        assert!(wire.is_none());
        assert_eq!((feed.src_i, feed.src_j, feed.src_k), (100, 140, 35));
        let (ca_x, cb_z, pec_x, pec_y, pec_z) = sums(&mat);
        assert_eq!((pec_x, pec_y, pec_z), (79498, 79498, 129291));
        assert!((ca_x - 6.352875e6).abs() / 6.352875e6 < 1e-5, "ca_x {ca_x}");
        assert!((cb_z - 2.410828e4).abs() / 2.410828e4 < 1e-5, "cb_z {cb_z}");
    }

    /// Blend-default parity (Rust mirror of bench v6.54, 2026-12-16):
    /// the no-blend entry points must be bit-identical to explicit
    /// blend mode 2 in every material array, and explicit mode 0
    /// must actually differ (the default is not silently 0). This is
    /// the Rust analogue of the bench Proof B (absent blendMode zin
    /// md5 78d2020224b7 == explicit blendMode:2); blend enters only
    /// through the material fill, so identical Materials imply
    /// identical solver output.
    #[test]
    fn default_blend_is_explicit_mode_2_bit_identical() {
        assert_eq!(DEFAULT_BLEND_MODE, 2);
        let g = snyder_grid_default();
        let dt = g.courant_dt(0.2);
        let build = |mode: Option<u8>| {
            let mut mat = Materials::vacuum(g.nx, g.ny, g.nz, dt);
            match mode {
                None => {
                    build_snyder(&g, &mut mat, dt);
                }
                Some(m) => {
                    build_snyder_blend(&g, &mut mat, dt, m);
                }
            }
            mat
        };
        let (def, exp2, exp0) = (build(None), build(Some(2)), build(Some(0)));
        assert_eq!(def.ca_x, exp2.ca_x);
        assert_eq!(def.ca_y, exp2.ca_y);
        assert_eq!(def.ca_z, exp2.ca_z);
        assert_eq!(def.cb_x, exp2.cb_x);
        assert_eq!(def.cb_y, exp2.cb_y);
        assert_eq!(def.cb_z, exp2.cb_z);
        assert_eq!(def.pec_x, exp2.pec_x);
        assert_eq!(def.pec_y, exp2.pec_y);
        assert_eq!(def.pec_z, exp2.pec_z);
        assert_ne!(def.cb_z, exp0.cb_z, "explicit 0 must differ from default");
        // Wire entry points carry the same default.
        let mut mat_def = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        build_patch_wire(&g, &mut mat_def, dt, &snyder_spec());
        let mut mat_2 = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        build_patch_wire_blend(&g, &mut mat_2, dt, &snyder_spec(), 2);
        assert_eq!(mat_def.cb_z, mat_2.cb_z);
        assert_eq!(mat_def.ca_x, mat_2.ca_x);
    }

    /// The wire variant keeps the sheet ground: no Ez PEC anywhere
    /// (the post's 10 cells + the thick ground's 83,232 are absent),
    /// and the same substrate/sheets/feed as the uniform reference.
    /// Blend pinned to explicit 0 to match
    /// `uniform_snyder_matches_reference_checksums`.
    #[test]
    fn wire_variant_keeps_sheet_ground() {
        let g = snyder_grid();
        let dt = g.courant_dt(0.1);
        let mut mat = Materials::vacuum(NX, NY, NZ, dt);
        let (feed, wire) = build_snyder_wire_blend(&g, &mut mat, dt, 0);
        assert_eq!((feed.src_i, feed.src_j, feed.src_k), (102, 115, 32));
        assert_eq!(wire.n_segments, 2);
        let (ca_x, cb_z, pec_x, pec_y, pec_z) = sums(&mat);
        assert_eq!((pec_x, pec_y, pec_z), (45744, 45612, 0));
        assert!((ca_x - 3.297412e6).abs() / 3.297412e6 < 1e-5, "ca_x {ca_x}");
        assert!((cb_z - 3.580601e4).abs() / 3.580601e4 < 1e-5, "cb_z {cb_z}");
    }

    /// The thin-wire variant on the PRODUCTION default grid
    /// (`snyder_grid_default()`, keep-out N=24): the wire spans the
    /// probe column from the first Ez cell above the ground sheet to
    /// the patch plane (k_lo = k_ground+2 = 36, k_hi = k_patch = 58,
    /// 23 segments), radius clamped to 0.1 mm (probe column is a
    /// 0.5 mm keep-out cell), no Ez PEC anywhere, and the same
    /// substrate/sheets/ca/cb as the production post variant. These
    /// are the values the WebGPU builder must reproduce (params +
    /// checksums) for the thin-wire port comparison (GAP-2).
    #[test]
    fn keepout_n24_wire_variant() {
        let g = snyder_grid_default();
        let dt = g.courant_dt(0.2);
        let mut mat = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        let (feed, wire) = build_patch_wire(&g, &mut mat, dt, &snyder_spec());
        assert_eq!((feed.src_i, feed.src_j, feed.src_k), (100, 140, 35));
        assert_eq!((wire.i0, wire.j0), (100, 140));
        assert_eq!((wire.k_lo, wire.k_hi), (36, 58));
        assert_eq!((wire.n_segments, wire.n_nodes), (23, 24));
        assert!(wire.top_pec);
        assert!((wire.radius - 0.1e-3).abs() < 1e-12, "radius {}", wire.radius);
        let (ca_x, cb_z, pec_x, pec_y, pec_z) = sums(&mat);
        assert_eq!((pec_x, pec_y, pec_z), (79498, 79498, 0));
        // ca/cb identical to the production post variant
        // (`default_snyder_is_keepout24`, blend-2 default): the wire
        // changes only the pec_z mask, never the material fill.
        assert!((ca_x - 6.352875e6).abs() / 6.352875e6 < 1e-5, "ca_x {ca_x}");
        assert!((cb_z - 2.410828e4).abs() / 2.410828e4 < 1e-5, "cb_z {cb_z}");
        // Reference values for the WebGPU params packing (printed
        // for the node verification; asserted only loosely here —
        // the exact f32 comparison happens in verify_wire.js).
        println!(
            "wire keepout24: seg_ind={:.9e} node_cap={:.9e} dt_over_l={:.9e} ez_base={} r_coup={:.9e}",
            wire.seg_inductance,
            wire.node_capacitance,
            dt / wire.seg_inductance,
            g.ez_idx(wire.i0, wire.j0, wire.k_lo),
            0.23f32 * g.dxc[wire.i0],
        );
    }

    /// Graded mesh (N=12 substrate layers): the ground/patch planes
    /// land on cell centres, the substrate cells are dz_fine, the
    /// outermost 12 cells at each end are coarse, and the build finds
    /// the source cell. PEC counts stay close to production (the
    /// ground/patch sheets cover the same footprints).
    #[test]
    fn graded_mesh_n12_builds_and_voxellizes() {
        let g = snyder_grid_graded(12);
        let (k_ground, k_patch) = snyder_z_planes(&g);
        assert_eq!(k_patch - k_ground, 12, "12 substrate layers");
        let dz_fine = SUB_H / 12.0;
        for k in k_ground..=k_patch {
            assert!(
                (g.dzc[k] - dz_fine).abs() < 1e-12,
                "substrate cell {k} dzc={} != dz_fine={dz_fine}",
                g.dzc[k]
            );
        }
        for k in 0..12 {
            assert_eq!(g.dzc[k], DZ, "bottom PML cell {k} must be coarse");
            assert_eq!(g.dzc[g.nz - 1 - k], DZ, "top PML cell {k} must be coarse");
        }
        assert!((g.ze(k_ground)).abs() < 1e-6, "ground centre at 0");
        assert!((g.ze(k_patch) - SUB_H).abs() < 1e-6, "patch centre at SUB_H");
        // Grading ratios ≤ 1.5 between adjacent cells.
        for k in 1..g.nz {
            let r = g.dzc[k] / g.dzc[k - 1];
            assert!(r <= 1.5 + 1e-6 && r >= 1.0 / 1.5 - 1e-6, "ratio {r} at {k}");
        }
        let dt = g.courant_dt(0.1);
        let mut mat = Materials::vacuum(NX, NY, g.nz, dt);
        let (feed, wire) = build_snyder(&g, &mut mat, dt);
        assert!(wire.is_none());
        assert_eq!(feed.src_k, k_ground + 1);
        let (ca_x, cb_z, pec_x, pec_y, pec_z) = sums(&mat);
        // Same footprints as production; the finer z only changes the
        // dielectric fill slightly (more substrate cells).
        assert_eq!((pec_x, pec_y), (45744, 45612));
        assert!(
            pec_z > 80000 && pec_z < 90000,
            "pec_z {pec_z} (production 83242)"
        );
        assert!(ca_x > 0.0 && cb_z > 0.0, "ca_x {ca_x} cb_z {cb_z}");
    }

    /// Graded x/y mesh (dx_fine 0.25 mm, coarse 1.0 mm, 10 mm margin)
    /// composed with graded z N=12: the patch/substrate edges land on
    /// mesh planes, the fine region is ~dx_fine, grading ratios ≤ 1.5,
    /// the outermost 12 cells at each x/y end are coarse (the PML),
    /// and the build finds the source cell next to the probe.
    #[test]
    fn graded_xy_n12_builds_and_voxellizes() {
        let g = snyder_grid_graded_xy(12, 0.25e-3, 1.0e-3, 10.0e-3, 0.0, false, false, KEEPOUT_D);
        // Domain ends exact.
        assert!((g.xb[0] - X0).abs() < 1e-9, "xb[0]={}", g.xb[0]);
        assert!((g.xb[g.nx] + X0).abs() < 1e-9, "xb[nx]={}", g.xb[g.nx]);
        assert!((g.yb[0] - Y0).abs() < 1e-9, "yb[0]={}", g.yb[0]);
        assert!((g.yb[g.ny] + Y0).abs() < 1e-9, "yb[ny]={}", g.yb[g.ny]);
        // Patch/substrate edges are mesh planes (within f32 rounding
        // of the cumulative-sum boundaries, ~1e-6).
        let on_plane = |b: &[f32], target: f32| -> bool {
            b.iter().any(|&v| (v - target).abs() < 1e-6)
        };
        let patch_hx = PATCH_L / 2.0;
        let patch_hy = PATCH_W / 2.0;
        let sub_half = SUB_XY / 2.0;
        for &t in &[-patch_hx, patch_hx, -sub_half, sub_half] {
            assert!(on_plane(&g.xb, t), "x edge {t} not on a plane");
        }
        for &t in &[-patch_hy, patch_hy, -sub_half, sub_half] {
            assert!(on_plane(&g.yb, t), "y edge {t} not on a plane");
        }
        // Fine region: cells straddling the patch are ~dx_fine.
        let fine = |d: &[f32]| d.iter().filter(|&&v| (v - 0.25e-3).abs() < 0.01e-3).count();
        assert!(fine(&g.dxc) > 100, "x fine cells {}", fine(&g.dxc));
        assert!(fine(&g.dyc) > 100, "y fine cells {}", fine(&g.dyc));
        // Outermost 12 cells at each x/y end are coarse (the PML).
        for i in 0..12 {
            assert!(
                (g.dxc[i] - 1.0e-3).abs() < 0.05e-3,
                "x lo PML cell {i} dxc={}",
                g.dxc[i]
            );
            assert!(
                (g.dxc[g.nx - 1 - i] - 1.0e-3).abs() < 0.05e-3,
                "x hi PML cell {i} dxc={}",
                g.dxc[g.nx - 1 - i]
            );
            assert!(
                (g.dyc[i] - 1.0e-3).abs() < 0.05e-3,
                "y lo PML cell {i} dyc={}",
                g.dyc[i]
            );
            assert!(
                (g.dyc[g.ny - 1 - i] - 1.0e-3).abs() < 0.05e-3,
                "y hi PML cell {i} dyc={}",
                g.dyc[g.ny - 1 - i]
            );
        }
        // Grading ratios ≤ 1.5 between adjacent cells on both axes.
        for i in 1..g.nx {
            let r = g.dxc[i] / g.dxc[i - 1];
            assert!(r <= 1.5 + 1e-6 && r >= 1.0 / 1.5 - 1e-6, "x ratio {r} at {i}");
        }
        for j in 1..g.ny {
            let r = g.dyc[j] / g.dyc[j - 1];
            assert!(r <= 1.5 + 1e-6 && r >= 1.0 / 1.5 - 1e-6, "y ratio {r} at {j}");
        }
        // Build + voxelize: source cell next to the probe.
        let dt = g.courant_dt(0.1);
        let mut mat = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        let (feed, wire) = build_snyder(&g, &mut mat, dt);
        assert!(wire.is_none());
        let (k_ground, k_patch) = snyder_z_planes(&g);
        assert_eq!(feed.src_k, k_ground + 1);
        assert_eq!(k_patch - k_ground, 12);
        let px = g.xe(feed.src_i);
        assert!(
            (px - PROBE_X).abs() < 0.25e-3,
            "src x {px} not next to probe {PROBE_X}"
        );
        assert!(g.ye(feed.src_j).abs() < 0.25e-3, "src y {}", g.ye(feed.src_j));
        let (ca_x, cb_z, pec_x, pec_y, pec_z) = sums(&mat);
        assert!(ca_x > 0.0 && cb_z > 0.0, "ca_x {ca_x} cb_z {cb_z}");
        assert!(pec_x > 0 && pec_y > 0 && pec_z > 0, "pec {pec_x} {pec_y} {pec_z}");
    }

    /// Port keep-out (2.0 mm half-width) on the graded-x/y N=12 mesh:
    /// the cells covering the probe/feed post are 0.5 mm (production),
    /// so the 5-cell plus-cross post is 1.5 mm across as in production,
    /// while the patch edges still get ~0.25 mm fine cells. The
    /// keep-out boundaries are mesh planes; the 2:1 step at each
    /// keep-out boundary is by design (the ≤1.5 ratio cap applies to
    /// the graded runs, not to keep-out boundaries). The source cell
    /// stays next to the probe and the mesh still builds + voxelizes.
    #[test]
    fn graded_xy_keepout_n12() {
        let g = snyder_grid_graded_xy(12, 0.25e-3, 1.0e-3, 10.0e-3, 2.0e-3, false, false, KEEPOUT_D);
        // Fewer cells than the no-keep-out mesh (263x290): the keep-out
        // replaces 0.25 mm cells with 0.5 mm cells in the probe box.
        assert!(g.nx < 263 && g.ny < 290, "nx {} ny {}", g.nx, g.ny);
        assert_eq!(g.nz, 74);
        // Domain ends exact; patch/substrate edges still on planes.
        assert!((g.xb[0] - X0).abs() < 1e-9, "xb[0]={}", g.xb[0]);
        assert!((g.xb[g.nx] + X0).abs() < 1e-9, "xb[nx]={}", g.xb[g.nx]);
        let on_plane = |b: &[f32], target: f32| -> bool {
            b.iter().any(|&v| (v - target).abs() < 1e-6)
        };
        for &t in &[-PATCH_L / 2.0, PATCH_L / 2.0, -SUB_XY / 2.0, SUB_XY / 2.0] {
            assert!(on_plane(&g.xb, t), "x edge {t} not on a plane");
        }
        for &t in &[-PATCH_W / 2.0, PATCH_W / 2.0, -SUB_XY / 2.0, SUB_XY / 2.0] {
            assert!(on_plane(&g.yb, t), "y edge {t} not on a plane");
        }
        // Keep-out boundaries are mesh planes too.
        for &t in &[PROBE_X - 2.0e-3, PROBE_X + 2.0e-3] {
            assert!(on_plane(&g.xb, t), "x keep-out edge {t} not on a plane");
        }
        for &t in &[-2.0e-3, 2.0e-3] {
            assert!(on_plane(&g.yb, t), "y keep-out edge {t} not on a plane");
        }
        // Patch edges still get ~0.25 mm fine cells.
        let fine = |d: &[f32]| d.iter().filter(|&&v| (v - 0.25e-3).abs() < 0.01e-3).count();
        assert!(fine(&g.dxc) > 100, "x fine cells {}", fine(&g.dxc));
        assert!(fine(&g.dyc) > 100, "y fine cells {}", fine(&g.dyc));
        // Build + voxelize: source cell next to the probe.
        let dt = g.courant_dt(0.1);
        let mut mat = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        let (feed, wire) = build_snyder(&g, &mut mat, dt);
        assert!(wire.is_none());
        let (k_ground, k_patch) = snyder_z_planes(&g);
        assert_eq!(feed.src_k, k_ground + 1);
        assert_eq!(k_patch - k_ground, 12);
        let px = g.xe(feed.src_i);
        assert!(
            (px - PROBE_X).abs() < 0.25e-3,
            "src x {px} not next to probe {PROBE_X}"
        );
        assert!(g.ye(feed.src_j).abs() < 0.25e-3, "src y {}", g.ye(feed.src_j));
        // The post's plus-cross cells are all 0.5 mm: the post is
        // 1.5 mm across in x and y, exactly as in production.
        for di in -1..=1 {
            assert!(
                (g.dxc[(feed.src_i as isize + di) as usize] - 0.5e-3).abs() < 1e-9,
                "post x cell di={di} dxc={}",
                g.dxc[(feed.src_i as isize + di) as usize]
            );
        }
        for dj in -1..=1 {
            assert!(
                (g.dyc[(feed.src_j as isize + dj) as usize] - 0.5e-3).abs() < 1e-9,
                "post y cell dj={dj} dyc={}",
                g.dyc[(feed.src_j as isize + dj) as usize]
            );
        }
        let (_, _, pec_x, pec_y, pec_z) = sums(&mat);
        assert!(pec_x > 0 && pec_y > 0 && pec_z > 0, "pec {pec_x} {pec_y} {pec_z}");
    }

    /// Port keep-out with keepout_d = 1.0 mm (the K1 experiment):
    /// the same 2.0 mm keep-out box around the probe, but its cells
    /// are 1.0 mm, so the 5-cell plus-cross post is 3.0 mm across
    /// (ratio 2.0 to production) while the patch edges still get
    /// ~0.25 mm fine cells. Fewer cells than the 0.5 mm keep-out
    /// default (255×282 at N=24); the mesh still builds + voxelizes
    /// with the source cell next to the probe.
    #[test]
    fn graded_xy_keepout_d_1p0_builds() {
        let g = snyder_grid_graded_xy(24, 0.25e-3, 1.0e-3, 10.0e-3, 2.0e-3, false, false, 1.0e-3);
        assert!(g.nx < 255 && g.ny < 282, "nx {} ny {}", g.nx, g.ny);
        assert_eq!(g.nz, 88);
        // Keep-out boundaries are still mesh planes.
        let on_plane = |b: &[f32], target: f32| -> bool {
            b.iter().any(|&v| (v - target).abs() < 1e-6)
        };
        for &t in &[PROBE_X - 2.0e-3, PROBE_X + 2.0e-3] {
            assert!(on_plane(&g.xb, t), "x keep-out edge {t} not on a plane");
        }
        for &t in &[-2.0e-3, 2.0e-3] {
            assert!(on_plane(&g.yb, t), "y keep-out edge {t} not on a plane");
        }
        // Build + voxelize: source cell next to the probe.
        let dt = g.courant_dt(0.1);
        let mut mat = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        let (feed, wire) = build_snyder(&g, &mut mat, dt);
        assert!(wire.is_none());
        let px = g.xe(feed.src_i);
        assert!(
            (px - PROBE_X).abs() < 0.5e-3,
            "src x {px} not next to probe {PROBE_X}"
        );
        assert!(g.ye(feed.src_j).abs() < 0.5e-3, "src y {}", g.ye(feed.src_j));
        // The post's plus-cross cells are all 1.0 mm: the post is
        // 3.0 mm across in x and y (5 cells × 1.0 mm), ratio 2.0 to
        // the production 1.5 mm post.
        for di in -1..=1 {
            assert!(
                (g.dxc[(feed.src_i as isize + di) as usize] - 1.0e-3).abs() < 1e-9,
                "post x cell di={di} dxc={}",
                g.dxc[(feed.src_i as isize + di) as usize]
            );
        }
        for dj in -1..=1 {
            assert!(
                (g.dyc[(feed.src_j as isize + dj) as usize] - 1.0e-3).abs() < 1e-9,
                "post y cell dj={dj} dyc={}",
                g.dyc[(feed.src_j as isize + dj) as usize]
            );
        }
        let (_, _, pec_x, pec_y, pec_z) = sums(&mat);
        assert!(pec_x > 0 && pec_y > 0 && pec_z > 0, "pec {pec_x} {pec_y} {pec_z}");
    }

    /// Post radius 3 (the K2' experiment): the plus-cross grows from
    /// 5 cells (radius 1, production) to 13 cells, adding exactly 8
    /// post cells × the post's k-planes = 16 Ez PEC cells on the
    /// uniform grid (2 planes) and 8 × 23 = 184 on the graded-z N=24
    /// default (post spans k_ground+2..=k_patch), and nothing else —
    /// pec_x/pec_y and the ca/cb sums are unchanged.
    #[test]
    fn post_radius_3_adds_eight_cells() {
        let g = snyder_grid_default();
        let dt = g.courant_dt(0.1);
        let (k_ground, k_patch) = snyder_z_planes(&g);
        let nplanes = k_patch - (k_ground + 2) + 1;
        let mut mat1 = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        let (feed1, _) = build_patch_blend(&g, &mut mat1, dt, &snyder_spec(), 0);
        let (ca1, cb1, px1, py1, pz1) = sums(&mat1);
        let mut mat3 = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        let (feed3, _) = build_patch_blend_post(&g, &mut mat3, dt, &snyder_spec(), 0, 3);
        let (ca3, cb3, px3, py3, pz3) = sums(&mat3);
        assert_eq!((feed3.src_i, feed3.src_j, feed3.src_k), (feed1.src_i, feed1.src_j, feed1.src_k));
        assert_eq!((px3, py3), (px1, py1), "post radius must not touch pec_x/pec_y");
        assert_eq!(pz3 - pz1, 8 * nplanes, "radius 3 adds 8 cells x {nplanes} planes, got {}", pz3 - pz1);
        assert!((ca3 - ca1).abs() < 1e-3, "ca_x changed {ca1} -> {ca3}");
        assert!((cb3 - cb1).abs() < 1e-3, "cb_z changed {cb1} -> {cb3}");
        // The radius-3 arms are PEC; the radius-4 arms are not.
        let (pi, pj) = (feed3.src_i, feed3.src_j);
        for k in (k_ground + 2)..=k_patch {
            assert_eq!(mat3.pec_z[g.ez_idx(pi + 3, pj, k)], 1, "r=3 arm missing at k={k}");
            assert_eq!(mat3.pec_z[g.ez_idx(pi, pj + 3, k)], 1, "r=3 arm missing at k={k}");
            assert_eq!(mat3.pec_z[g.ez_idx(pi + 4, pj, k)], 0, "r=4 arm present at k={k}");
            assert_eq!(mat3.pec_z[g.ez_idx(pi, pj + 4, k)], 0, "r=4 arm present at k={k}");
        }
    }

    /// Post radius 0 (the lumped-sheet experiment — residual-gap
    /// hypothesis 2026-11-20, feed-construction swap): the post block
    /// is skipped entirely, removing exactly the 5 production post
    /// cells × the post's k-planes = 5 × 23 = 115 Ez PEC cells on the
    /// graded-z N=24 default, and nothing else — pec_x/pec_y and the
    /// ca/cb sums are unchanged, and the centre probe cell is NOT PEC.
    /// (The JS mirror pins the same drop: verify_lumped_geom.js.)
    #[test]
    fn post_radius_0_removes_post() {
        let g = snyder_grid_default();
        let dt = g.courant_dt(0.1);
        let (k_ground, k_patch) = snyder_z_planes(&g);
        let nplanes = k_patch - (k_ground + 2) + 1;
        let mut mat1 = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        let (feed1, _) = build_patch_blend(&g, &mut mat1, dt, &snyder_spec(), 0);
        let (ca1, cb1, px1, py1, pz1) = sums(&mat1);
        let mut mat0 = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        let (feed0, _) = build_patch_blend_post(&g, &mut mat0, dt, &snyder_spec(), 0, 0);
        let (ca0, cb0, px0, py0, pz0) = sums(&mat0);
        assert_eq!((feed0.src_i, feed0.src_j, feed0.src_k), (feed1.src_i, feed1.src_j, feed1.src_k));
        assert_eq!((px0, py0), (px1, py1), "post removal must not touch pec_x/pec_y");
        assert_eq!(pz1 - pz0, 5 * nplanes, "radius 0 removes 5 cells x {nplanes} planes, got {}", pz1 - pz0);
        assert!((ca0 - ca1).abs() < 1e-3, "ca_x changed {ca1} -> {ca0}");
        assert!((cb0 - cb1).abs() < 1e-3, "cb_z changed {cb1} -> {cb0}");
        let (pi, pj) = (feed0.src_i, feed0.src_j);
        for k in (k_ground + 2)..=k_patch {
            assert_eq!(mat0.pec_z[g.ez_idx(pi, pj, k)], 0, "post cell still PEC at k={k}");
        }
    }

    /// Blend mode 3 (pure cell-centre assignment, the averaging-swap
    /// control arm — residual-gap hypothesis 2026-11-20): PEC counts
    /// are identical to mode 0 (PEC is not blended); ca/cb move only
    /// at boundary cells. Values pinned against the JS builder
    /// (verify_blend.js, CFL 0.2) at 1e-5 relative, the same standard
    /// as the mode-0 pins; mode 3 must differ from mode 0 in cb_x (the
    /// arm actually changes the material assignment).
    #[test]
    fn blend_mode_3_centre_assignment_checksums() {
        let sum = |v: &Vec<f32>| v.iter().map(|&x| x as f64).sum::<f64>();
        // Uniform grid, CFL 0.2 (JS verify_blend.js values).
        let g = snyder_grid();
        let dt = g.courant_dt(0.2);
        let mut mat0 = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        build_patch_blend(&g, &mut mat0, dt, &snyder_spec(), 0);
        let mut mat3 = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        build_patch_blend(&g, &mut mat3, dt, &snyder_spec(), 3);
        let (ca0, _cbz0, px0, py0, pz0) = sums(&mat0);
        let (ca3, cbz3, px3, py3, pz3) = sums(&mat3);
        assert_eq!((px3, py3, pz3), (px0, py0, pz0));
        assert_eq!((px3, py3, pz3), (45744, 45612, 83242));
        assert!((ca3 - 3.297408e6).abs() / 3.297408e6 < 1e-5, "ca_x mode 3 {ca3}");
        assert!((cbz3 - 7.160414e4).abs() / 7.160414e4 < 1e-5, "cb_z mode 3 {cbz3}");
        let (cbx0, cbx3) = (sum(&mat0.cb_x), sum(&mat3.cb_x));
        assert!((cbx3 - 7.073821e4).abs() / 7.073821e4 < 1e-5, "cb_x mode 3 {cbx3}");
        assert!((cbx3 - cbx0).abs() / cbx0 > 1e-3, "mode 3 must move cb_x vs mode 0");
        assert!((ca3 - ca0).abs() / ca0 < 1e-4, "mode 3 ca_x must stay near mode 0");
        // Keep-out N=24 default, CFL 0.2.
        let g = snyder_grid_default();
        let dt = g.courant_dt(0.2);
        let mut mat0 = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        build_patch_blend(&g, &mut mat0, dt, &snyder_spec(), 0);
        let mut mat3 = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        build_patch_blend(&g, &mut mat3, dt, &snyder_spec(), 3);
        let (_ca0, _cbz0, px0, py0, pz0) = sums(&mat0);
        let (ca3, cbz3, px3, py3, pz3) = sums(&mat3);
        assert_eq!((px3, py3, pz3), (px0, py0, pz0));
        assert_eq!((px3, py3, pz3), (79498, 79498, 129291));
        assert!((ca3 - 6.352875e6).abs() / 6.352875e6 < 1e-5, "ca_x mode 3 {ca3}");
        assert!((cbz3 - 2.410750e4).abs() / 2.410750e4 < 1e-5, "cb_z mode 3 {cbz3}");
        let cbx3 = sum(&mat3.cb_x);
        assert!((cbx3 - 2.365842e4).abs() / 2.365842e4 < 1e-5, "cb_x mode 3 {cbx3}");
    }

    /// Uniform x/y special case: snyder_grid_graded_xy with
    /// d_fine == d_coarse == 0.5 mm must reproduce the uniform-x/y
    /// graded-z mesh (same dims, same source cell, same PEC counts).
    #[test]
    fn graded_xy_uniform_reproduces_graded_z() {
        let a = snyder_grid_graded(12);
        let b = snyder_grid_graded_xy(12, 0.5e-3, 0.5e-3, 10.0e-3, 0.0, false, false, KEEPOUT_D);
        assert_eq!((b.nx, b.ny, b.nz), (a.nx, a.ny, a.nz));
        assert_eq!(b.dxc, a.dxc);
        assert_eq!(b.dyc, a.dyc);
        assert_eq!(b.xb, a.xb);
        assert_eq!(b.yb, a.yb);
        let dt = b.courant_dt(0.1);
        let mut mat = Materials::vacuum(b.nx, b.ny, b.nz, dt);
        let (feed, _) = build_snyder(&b, &mut mat, dt);
        assert_eq!((feed.src_i, feed.src_j, feed.src_k), (102, 115, 34));
        let (_, _, pec_x, pec_y, pec_z) = sums(&mat);
        assert_eq!((pec_x, pec_y, pec_z), (45744, 45612, 83287));
    }

    /// Keep-out off (half-width 0) reproduces the no-keep-out graded-x/y
    /// mesh exactly (same boundaries and cells on both axes).
    #[test]
    fn graded_xy_keepout_off_reproduces() {
        let a = snyder_grid_graded_xy(12, 0.25e-3, 1.0e-3, 10.0e-3, 0.0, false, false, KEEPOUT_D);
        let b = snyder_grid_graded_xy(12, 0.25e-3, 1.0e-3, 10.0e-3, 0.0, false, false, KEEPOUT_D);
        assert_eq!(a.xb, b.xb);
        assert_eq!(a.dxc, b.dxc);
        assert_eq!(a.yb, b.yb);
        assert_eq!(a.dyc, b.dyc);
        assert_eq!((a.nx, a.ny, a.nz), (263, 290, 74));
    }

    /// Thirds Rule edge mesh (experiment 1, bench v6.30): with
    /// `thirds` true, each patch edge is straddled by one 0.25 mm
    /// fine cell, the edge 1/3 of the cell inside the metal and 2/3
    /// outside — so NO patch edge sits on a mesh plane, the
    /// straddling cells are exactly d_fine wide, and the keep-out
    /// still holds the probe cells at 0.5 mm. The mesh still builds
    /// + voxelizes with the source cell next to the probe.
    #[test]
    fn graded_xy_thirds_rule_n12() {
        let g = snyder_grid_graded_xy(12, 0.25e-3, 1.0e-3, 10.0e-3, 2.0e-3, true, false, KEEPOUT_D);
        // Domain ends exact.
        assert!((g.xb[0] - X0).abs() < 1e-9, "xb[0]={}", g.xb[0]);
        assert!((g.xb[g.nx] + X0).abs() < 1e-9, "xb[nx]={}", g.xb[g.nx]);
        // Each patch edge is straddled by one cell of exactly
        // d_fine, the edge 1/3 of the cell inside the metal: for a
        // lo edge the cell spans [edge − 2Δ/3, edge + Δ/3]; for a hi
        // edge it spans [edge − Δ/3, edge + 2Δ/3]. No patch edge sits
        // on a mesh plane.
        let d = 0.25e-3f32;
        let check_edge = |b: &[f32], dcs: &[f32], target: f32, inside_hi: bool| {
            // The cell containing target.
            let i = (0..dcs.len())
                .find(|&i| b[i] <= target && target <= b[i + 1])
                .expect("edge inside a cell");
            assert!(
                (dcs[i] - d).abs() < 1e-9,
                "straddle cell width {} at edge {target}",
                dcs[i]
            );
            // Distance from the edge to the cell boundary on the
            // metal side is Δ/3; to the air side, 2Δ/3.
            let (metal, air) = if inside_hi {
                (b[i + 1] - target, target - b[i])
            } else {
                (target - b[i], b[i + 1] - target)
            };
            assert!(
                (metal - d / 3.0).abs() < 1e-6,
                "metal-side straddle {metal} at edge {target}"
            );
            assert!(
                (air - 2.0 * d / 3.0).abs() < 1e-6,
                "air-side straddle {air} at edge {target}"
            );
            // The edge is strictly inside the cell, not on a plane.
            assert!(b[i] < target && target < b[i + 1], "edge {target} on a plane");
        };
        // x edges: patch is the hi side of the lo edge, the lo side
        // of the hi edge.
        check_edge(&g.xb, &g.dxc, -PATCH_L / 2.0, true);
        check_edge(&g.xb, &g.dxc, PATCH_L / 2.0, false);
        check_edge(&g.yb, &g.dyc, -PATCH_W / 2.0, true);
        check_edge(&g.yb, &g.dyc, PATCH_W / 2.0, false);
        // Substrate edges are still on planes; keep-out boundaries
        // are still planes.
        let on_plane = |b: &[f32], target: f32| -> bool {
            b.iter().any(|&v| (v - target).abs() < 1e-6)
        };
        for &t in &[-SUB_XY / 2.0, SUB_XY / 2.0] {
            assert!(on_plane(&g.xb, t), "x substrate edge {t} not on a plane");
            assert!(on_plane(&g.yb, t), "y substrate edge {t} not on a plane");
        }
        for &t in &[PROBE_X - 2.0e-3, PROBE_X + 2.0e-3] {
            assert!(on_plane(&g.xb, t), "x keep-out edge {t} not on a plane");
        }
        for &t in &[-2.0e-3, 2.0e-3] {
            assert!(on_plane(&g.yb, t), "y keep-out edge {t} not on a plane");
        }
        // Build + voxelize: source cell next to the probe; the
        // post's plus-cross cells are all 0.5 mm (keep-out intact).
        let dt = g.courant_dt(0.1);
        let mut mat = Materials::vacuum(g.nx, g.ny, g.nz, dt);
        let (feed, wire) = build_snyder(&g, &mut mat, dt);
        assert!(wire.is_none());
        let (k_ground, k_patch) = snyder_z_planes(&g);
        assert_eq!(feed.src_k, k_ground + 1);
        assert_eq!(k_patch - k_ground, 12);
        let px = g.xe(feed.src_i);
        assert!(
            (px - PROBE_X).abs() < 0.25e-3,
            "src x {px} not next to probe {PROBE_X}"
        );
        assert!(g.ye(feed.src_j).abs() < 0.25e-3, "src y {}", g.ye(feed.src_j));
        for di in -1..=1 {
            assert!(
                (g.dxc[(feed.src_i as isize + di) as usize] - 0.5e-3).abs() < 1e-9,
                "post x cell di={di} dxc={}",
                g.dxc[(feed.src_i as isize + di) as usize]
            );
        }
        for dj in -1..=1 {
            assert!(
                (g.dyc[(feed.src_j as isize + dj) as usize] - 0.5e-3).abs() < 1e-9,
                "post y cell dj={dj} dyc={}",
                g.dyc[(feed.src_j as isize + dj) as usize]
            );
        }
    }

    /// Two-thirds shortening placement (round 8, bench v6.40): the
    /// mirror of the Thirds Rule — with `short` true, each patch edge
    /// is straddled by one 0.25 mm fine cell, the edge 2/3 of the cell
    /// inside the metal and 1/3 outside (metal-side straddle 2Δ/3,
    /// air-side Δ/3), so the straddle-cell CENTRES fall inside the
    /// patch (thirds' centres fall outside by Δ/6). Same mesh
    /// invariants as thirds otherwise: no patch edge on a plane,
    /// straddle cells exactly d_fine wide, substrate edges and
    /// keep-out boundaries still on planes.
    #[test]
    fn graded_xy_thirds_short_n12() {
        let g = snyder_grid_graded_xy(12, 0.25e-3, 1.0e-3, 10.0e-3, 2.0e-3, false, true, KEEPOUT_D);
        assert!((g.xb[0] - X0).abs() < 1e-9, "xb[0]={}", g.xb[0]);
        assert!((g.xb[g.nx] + X0).abs() < 1e-9, "xb[nx]={}", g.xb[g.nx]);
        let d = 0.25e-3f32;
        let check_edge = |b: &[f32], dcs: &[f32], target: f32, inside_hi: bool| {
            let i = (0..dcs.len())
                .find(|&i| b[i] <= target && target <= b[i + 1])
                .expect("edge inside a cell");
            assert!((dcs[i] - d).abs() < 1e-9, "straddle cell width {} at edge {target}", dcs[i]);
            let (metal, air) = if inside_hi {
                (b[i + 1] - target, target - b[i])
            } else {
                (target - b[i], b[i + 1] - target)
            };
            assert!((metal - 2.0 * d / 3.0).abs() < 1e-6, "metal-side straddle {metal} at edge {target}");
            assert!((air - d / 3.0).abs() < 1e-6, "air-side straddle {air} at edge {target}");
            assert!(b[i] < target && target < b[i + 1], "edge {target} on a plane");
            // Mirror property: the straddle-cell centre is INSIDE the
            // patch (on the metal side of the edge).
            let centre = (b[i] + b[i + 1]) / 2.0;
            if inside_hi {
                assert!(centre > target, "short straddle centre {centre} outside at edge {target}");
            } else {
                assert!(centre < target, "short straddle centre {centre} outside at edge {target}");
            }
        };
        check_edge(&g.xb, &g.dxc, -PATCH_L / 2.0, true);
        check_edge(&g.xb, &g.dxc, PATCH_L / 2.0, false);
        check_edge(&g.yb, &g.dyc, -PATCH_W / 2.0, true);
        check_edge(&g.yb, &g.dyc, PATCH_W / 2.0, false);
        let on_plane = |b: &[f32], target: f32| -> bool {
            b.iter().any(|&v| (v - target).abs() < 1e-6)
        };
        for &t in &[-SUB_XY / 2.0, SUB_XY / 2.0] {
            assert!(on_plane(&g.xb, t), "x substrate edge {t} not on a plane");
            assert!(on_plane(&g.yb, t), "y substrate edge {t} not on a plane");
        }
        for &t in &[PROBE_X - 2.0e-3, PROBE_X + 2.0e-3] {
            assert!(on_plane(&g.xb, t), "x keep-out edge {t} not on a plane");
        }
        for &t in &[-2.0e-3, 2.0e-3] {
            assert!(on_plane(&g.yb, t), "y keep-out edge {t} not on a plane");
        }
        // Mirror mesh grid size: 256x282 at N=12/0.25 mm — two MORE
        // x-cells than thirds (254x282). The outer fine pieces are
        // longer in the mirror ([fine_lo, patch_lo − Δ/3] = 9.9167 mm
        // vs thirds' 9.8333 mm), so uniformRunExact rounds each up
        // 39 → 40 cells, while the middle piece stays 112; y rounds
        // the same in both variants. A legitimate mesh consequence
        // (like thirds' 255 → 254), not a defect.
        assert_eq!((g.nx, g.ny), (256, 282));
    }

    /// The generalized patch grid for the Snyder spec reproduces the
    /// production default grid exactly (same boundaries/cells on all
    /// axes) — the generalization did not move the Snyder mesh.
    #[test]
    fn patch_grid_snyder_reproduces_default() {
        let a = snyder_grid_default();
        let b = patch_grid_default("snyder");
        assert_eq!((b.nx, b.ny, b.nz), (a.nx, a.ny, a.nz));
        assert_eq!(b.xb, a.xb);
        assert_eq!(b.dxc, a.dxc);
        assert_eq!(b.yb, a.yb);
        assert_eq!(b.dyc, a.dyc);
        assert_eq!(b.zb, a.zb);
        assert_eq!(b.dzc, a.dzc);
    }

    /// Frozen patch specs: rect-union / circle containment.
    #[test]
    fn patch_spec_contains() {
        let rana = rana_spec();
        // Notch void (x in the notch, |y| < 2.97) is NOT patch.
        assert!(!rana.patch_contains(-11.0e-3, 0.0));
        // Patch body above/below the notch, and right of it, IS patch.
        assert!(rana.patch_contains(-11.0e-3, 10.0e-3));
        assert!(rana.patch_contains(0.0, 0.0));
        assert!(!rana.patch_contains(-14.5e-3, 0.0)); // off the patch
        let circ = circ_spec();
        assert!(circ.patch_contains(0.0, 0.0));
        assert!(circ.patch_contains(17.0e-3, 0.0));
        assert!(!circ.patch_contains(18.0e-3, 0.0));
        assert!(!circ.patch_contains(12.6e-3, 12.6e-3)); // r=17.82 > 17.78
        let p58 = patch58_spec();
        assert!(!p58.patch_contains(-12.5e-3, 0.0)); // notch void
        assert!(p58.patch_contains(-12.5e-3, 5.0e-3));
        assert!(p58.patch_contains(-5.0e-3, 0.0));
        let parth = parthiban_spec();
        assert!(parth.patch_contains(50.0e-3, 0.0)); // strip
        assert!(!parth.patch_contains(50.0e-3, 10.0e-3)); // off the strip
        assert!(parth.patch_contains(-50.0e-3, 0.0)); // patch body
        let oth = othman58_spec();
        assert!(!oth.patch_contains(-4.0e-3, 2.0e-3)); // slot void
        assert!(!oth.patch_contains(-4.0e-3, -2.0e-3)); // slot void
        assert!(oth.patch_contains(-4.0e-3, 5.0e-3)); // wing
        assert!(oth.patch_contains(0.0, 0.0)); // patch body
        assert!(oth.patch_contains(-18.0e-3, 0.0)); // feed line
        assert!(!oth.patch_contains(-18.0e-3, 2.0e-3)); // off the line
        assert!(!oth.patch_contains(-19.0e-3, 0.0)); // off the board
        let oth1 = othman58_first_spec();
        assert!(!oth1.patch_contains(-4.0e-3, 2.0e-3)); // slot void
        assert!(oth1.patch_contains(-4.0e-3, 5.0e-3)); // wing
        assert!(oth1.patch_contains(-18.0e-3, 0.0)); // feed line
        let othL = othman58_L1215_spec();
        assert!(!othL.patch_contains(-4.0e-3, 2.0e-3)); // slot void
        assert!(!othL.patch_contains(-4.0e-3, -2.0e-3)); // slot void
        assert!(othL.patch_contains(-4.0e-3, 5.0e-3)); // wing
        assert!(othL.patch_contains(0.0, 0.0)); // patch body
        assert!(othL.patch_contains(6.0e-3, 0.0)); // extended +x edge
        assert!(!othL.patch_contains(6.2e-3, 0.0)); // past the +x edge
        assert!(othL.patch_contains(-18.0e-3, 0.0)); // feed line
        assert!(!othL.patch_contains(-18.0e-3, 2.0e-3)); // off the line
    }

    /// Every frozen patch builds a grid whose ground/patch planes land
    /// on cell centres, whose source cell sits next to the probe, and
    /// whose voxelization is non-empty. (Checksum values themselves are
    /// pinned by examples/snyder_ref.rs with FDTD_PATCH set and by the
    /// JS verify script — see the campaign note.)
    #[test]
    fn patch_grids_build_and_voxelize() {
        for name in [
            "rana",
            "ansof",
            "circ",
            "patch58",
            "parthiban",
            "othman58",
            "othman58_first",
            "othman58_L1215",
        ] {
            let spec = patch_spec(name);
            let g = patch_grid_default(name);
            let (k_ground, k_patch) = z_planes(&g, spec.sub_h);
            assert_eq!(k_patch - k_ground, 24, "{name}: 24 substrate layers");
            assert!((g.ze(k_ground)).abs() < 1e-6, "{name}: ground at 0");
            assert!(
                (g.ze(k_patch) - spec.sub_h).abs() < 1e-6,
                "{name}: patch at sub_h"
            );
            let dt = g.courant_dt(0.2);
            let mut mat = Materials::vacuum(g.nx, g.ny, g.nz, dt);
            let (feed, wire) = build_patch_blend(&g, &mut mat, dt, &spec, 0);
            assert!(wire.is_none(), "{name}: production has no wire");
            assert_eq!(feed.src_k, k_ground + 1, "{name}: src k");
            let px = g.xe(feed.src_i);
            assert!(
                (px - spec.probe_x).abs() < 0.5e-3,
                "{name}: src x {px} not next to probe {}",
                spec.probe_x
            );
            assert!(
                (g.ye(feed.src_j) - spec.probe_y).abs() < 0.5e-3,
                "{name}: src y {}",
                g.ye(feed.src_j)
            );
            // The source cell must sit on patch metal: a probe on a
            // notch edge whose nearest centre lands in the void leaves
            // the post unconnected (Rana v6.26: no resonance).
            assert!(
                spec.patch_contains(g.xe(feed.src_i), g.ye(feed.src_j)),
                "{name}: src cell ({}, {}) not on patch metal",
                g.xe(feed.src_i),
                g.ye(feed.src_j)
            );
            let (_, _, pec_x, pec_y, pec_z) = sums(&mat);
            assert!(
                pec_x > 0 && pec_y > 0 && pec_z > 0,
                "{name}: pec {pec_x} {pec_y} {pec_z}"
            );
            // The probe column's plus-cross post is PEC at k_patch.
            assert!(
                mat.pec_z[g.ez_idx(feed.src_i, feed.src_j, k_patch)] == 1,
                "{name}: post missing at patch plane"
            );
        }
    }

    /// Othman notch slots are ≥3 cells across (the synthesis §(d)
    /// requirement): count the distinct Ez y-centres inside each
    /// slot at an x inside the notch, and the distinct Ez x-centres
    /// along the slot. The slot's inner edge (y = ±1.6795 mm) sits
    /// inside the 0.5 mm port keep-out, so the count is exactly 3,
    /// not 4 — the requirement is met, barely.
    #[test]
    fn othman58_slots_resolved() {
        for (name, slot_lo, slot_hi) in [
            ("othman58", 1.6795e-3, 2.4895e-3),
            ("othman58_first", 1.68e-3, 2.68e-3),
            ("othman58_L1215", 1.6795e-3, 2.4895e-3),
        ] {
            let spec = patch_spec(name);
            let g = patch_grid_default(name);
            let mut ys: Vec<f32> = (0..g.ny)
                .map(|j| g.ye(j))
                .filter(|&y| y > slot_lo && y < slot_hi)
                .collect();
            ys.dedup();
            assert!(
                ys.len() >= 3,
                "{name}: slot has {} y-centres ({ys:?}), need >= 3",
                ys.len()
            );
            // The slot y-centres must all be void (not patch metal).
            for &y in &ys {
                assert!(
                    !spec.patch_contains(-4.0e-3, y),
                    "{name}: slot centre y={y} tests as patch metal"
                );
            }
            // The feed line itself is resolved: ≥5 y-centres across
            // its 3.359 mm width at the board edge.
            let line_ys: Vec<f32> = (0..g.ny)
                .map(|j| g.ye(j))
                .filter(|&y| y.abs() < 1.6795e-3)
                .collect();
            assert!(
                line_ys.len() >= 5,
                "{name}: line has {} y-centres, need >= 5",
                line_ys.len()
            );
        }
    }
}
