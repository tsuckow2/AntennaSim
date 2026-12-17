//! Reference aggregates for the WebGPU solver page (post + thick
//! ground Snyder configuration): material/CPML checksums the JS
//! builder must reproduce, plus the CPU (V,I) series aggregates for
//! the first N steps that the GPU page run must match.
//!
//! Usage: `cargo run --release --example snyder_ref -- [steps]`

use fdtd::cpml::Cpml;
use fdtd::geometry::{
    build_patch_blend_post, build_snyder_wire_blend, patch_grid_default, patch_spec,
    DEFAULT_BLEND_MODE,
    snyder_ez_footprint, snyder_grid, snyder_grid_default, snyder_grid_graded,
    snyder_grid_graded_xy, snyder_z_planes,
};
use fdtd::material::Materials;
use fdtd::solver::Fdtd;
use fdtd::source::{DftProbe, GaussianSource, ResistiveSource};

fn wsum(a: &[f32]) -> (f64, f64) {
    // (sum, index-weighted sum) in f64 over f32 data.
    let mut s = 0.0f64;
    let mut w = 0.0f64;
    for (i, &x) in a.iter().enumerate() {
        s += x as f64;
        w += x as f64 * (i as f64 + 1.0);
    }
    (s, w)
}

fn main() {
    let steps: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);
    // Mesh selection. No env vars: the PRODUCTION DEFAULT grid
    // (keep-out N=24 as of 2026-11-11): graded z N=24 + graded x/y
    // 0.25→1.0 mm + 2.0 mm port keep-out. The old uniform grid
    // (232×232×61, f0 ≈2020 MHz) is superseded as the default and is
    // selected explicitly with SNYDER_UNIFORM=1 (historical baseline /
    // comparison reference — retained, not deleted).
    // SNYDER_GRADED=N selects the graded z-mesh (N substrate layers).
    // SNYDER_GRADED_XY=dx_fine,dx_coarse,margin (mm) additionally grades
    // x/y (composes with SNYDER_GRADED; defaults 0.25, 1.0, 10 mm).
    // SNYDER_KEEPOUT=half_width (mm, 0/absent = off) keeps a box of
    // that half-width around the probe at 0.5 mm cells (port keep-out).
    // SNYDER_KEEPOUT_D=d (mm, default 0.5) is the keep-out cell size
    // (K1 experiment: 1.0 — the 5-cell post becomes 3.0 mm across).
    // SNYDER_POST_RADIUS=r (default 1) is the PEC post plus-cross
    // radius in cells (K2' experiment: 3 — 13 cells; 0 = NO post,
    // the lumped-sheet feed of the residual-gap hypothesis 2026-11-20
    // experiment 2).
    // SNYDER_THIRDS=1 selects the Thirds Rule edge mesh (experiment
    // 1, bench v6.30): each patch edge straddled by one fine cell,
    // the edge 1/3 of the cell inside the metal, 2/3 outside.
    // With dx_fine == dx_coarse == 0.5 the x/y mesh is uniform and the
    // result must equal the SNYDER_GRADED-only run bit-for-bit.
    // FDTD_PATCH=name selects a frozen non-Snyder patch
    // (rana/ansof/circ/parthiban/patch58) with its own frozen mesh
    // (PatchSpec::mesh, domain sub_half + 7.2 mm, z [Z_LO, Z_HI]) and
    // builds it with build_patch_blend (production post + thick
    // ground included — no manual post/thick step below).
    let patch_name: Option<String> = std::env::var("FDTD_PATCH").ok();
    let n_sub: Option<usize> = std::env::var("SNYDER_GRADED")
        .ok()
        .and_then(|v| v.parse().ok());
    let keepout_half: f32 = std::env::var("SNYDER_KEEPOUT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0)
        * 1e-3;
    let thirds: bool = std::env::var("SNYDER_THIRDS").is_ok_and(|v| v != "0");
    let short: bool = std::env::var("SNYDER_SHORT").is_ok_and(|v| v != "0");
    let keepout_d: f32 = std::env::var("SNYDER_KEEPOUT_D")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.5)
        * 1e-3;
    let post_radius: usize = std::env::var("SNYDER_POST_RADIUS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    println!("keepout_d: {keepout_d:.6e} post_radius: {post_radius}");
    let grid = if let Some(name) = patch_name.as_deref() {
        patch_grid_default(name)
    } else if std::env::var("SNYDER_UNIFORM").is_ok() {
        snyder_grid()
    } else if std::env::var("SNYDER_GRADED_XY").is_ok()
        || n_sub.is_some()
        || std::env::var("SNYDER_KEEPOUT").is_ok()
    {
        match std::env::var("SNYDER_GRADED_XY") {
            Ok(v) => {
                let parts: Vec<f32> = v
                    .split(',')
                    .map(|s| s.trim().parse().expect("SNYDER_GRADED_XY: dx_fine,dx_coarse,margin in mm"))
                    .collect();
                assert_eq!(parts.len(), 3, "SNYDER_GRADED_XY: dx_fine,dx_coarse,margin in mm");
                let (dx_fine, dx_coarse, margin) = (parts[0] * 1e-3, parts[1] * 1e-3, parts[2] * 1e-3);
                let n = n_sub.unwrap_or(3);
                snyder_grid_graded_xy(n, dx_fine, dx_coarse, margin, keepout_half, thirds, short, keepout_d)
            }
            Err(_) => match n_sub {
                Some(n) => snyder_grid_graded(n),
                // SNYDER_KEEPOUT alone (no graded mesh selected): the
                // keep-out only has meaning on a graded-x/y mesh, so
                // fall back to the production default.
                None => snyder_grid_default(),
            },
        }
    } else {
        snyder_grid_default()
    };
    println!(
        "grid: {}x{}x{} cells={} dt will follow",
        grid.nx,
        grid.ny,
        grid.nz,
        grid.nx * grid.ny * grid.nz
    );
    let cfl: f32 = std::env::var("SNYDER_CFL")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.1);
    // Blend mode for the substrate sub-cell averaging (see
    // geometry.rs `substrate_fill`): 0 = arithmetic,
    // 1 = harmonic along-edge, 2 = harmonic transverse
    // (production default), 3 = pure cell-centre assignment
    // (averaging-swap control). Absent env var means
    // DEFAULT_BLEND_MODE, mirroring the bench's absent blendMode;
    // an explicit value including 0 is respected.
    let blend_mode: u8 = std::env::var("SNYDER_BLEND_MODE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_BLEND_MODE);
    let dt = grid.courant_dt(cfl);
    println!("dt: {dt:.6e}");
    let mut mat = Materials::vacuum(grid.nx, grid.ny, grid.nz, dt);
    let (feed, _tw) = if let Some(name) = patch_name.as_deref() {
        let spec = patch_spec(name);
        build_patch_blend_post(&grid, &mut mat, dt, &spec, blend_mode, post_radius)
    } else {
        let (feed, tw) = build_snyder_wire_blend(&grid, &mut mat, dt, blend_mode);
        // Production post + thick ground (manual: the wire builder
        // leaves them out; the patch path builds them directly).
        let (pi, pj) = (feed.src_i, feed.src_j);
        let (k_ground, k_patch) = snyder_z_planes(&grid);
        let (i_lo, i_hi, j_lo, j_hi) = snyder_ez_footprint(&grid);
        println!("footprint: i {i_lo}..{i_hi} j {j_lo}..{j_hi}");
        let mut post_cells = vec![(0isize, 0isize)];
        for d in 1..=post_radius as isize {
            post_cells.push((d, 0));
            post_cells.push((-d, 0));
            post_cells.push((0, d));
            post_cells.push((0, -d));
        }
        for (di, dj) in post_cells {
            let (ii, jj) = ((pi as isize + di) as usize, (pj as isize + dj) as usize);
            for k in (k_ground + 2)..=k_patch {
                mat.set_pec(2, grid.ez_idx(ii, jj, k));
            }
        }
        for j in j_lo..j_hi {
            for i in i_lo..i_hi {
                mat.set_pec(2, grid.ez_idx(i, j, k_ground));
                mat.set_pec(2, grid.ez_idx(i, j, k_ground - 1));
            }
        }
        (feed, Some(tw))
    };
    let (pi, pj) = (feed.src_i, feed.src_j);
    println!("src cell: ({pi},{pj},{})", feed.src_k);
    for (nm, a) in [
        ("ca_x", &mat.ca_x),
        ("ca_y", &mat.ca_y),
        ("ca_z", &mat.ca_z),
        ("cb_x", &mat.cb_x),
        ("cb_y", &mat.cb_y),
        ("cb_z", &mat.cb_z),
    ] {
        let (s, w) = wsum(a);
        println!("{nm}: sum={s:.6e} wsum={w:.6e}");
    }
    for (nm, a) in [
        ("pec_x", &mat.pec_x),
        ("pec_y", &mat.pec_y),
        ("pec_z", &mat.pec_z),
    ] {
        let c: u64 = a.iter().map(|&x| x as u64).sum();
        println!("{nm}: count={c}");
    }
    let cpml = Cpml::new(&grid, 12, dt);
    let snap = cpml.snapshot();
    let mut coeff: Vec<f32> = Vec::new();
    let mut psi_len = 0usize;
    for f in &snap {
        coeff.extend_from_slice(&f.b_e);
        coeff.extend_from_slice(&f.a_e);
        coeff.extend_from_slice(&f.b_h);
        coeff.extend_from_slice(&f.a_h);
        coeff.extend_from_slice(&f.kinv);
        psi_len += f.psi_a.len() + f.psi_b.len() + f.psi_c.len() + f.psi_d.len();
        println!(
            "face axis={} lo={} npml={} n1={} n2={}",
            f.axis, f.lo, f.npml, f.n1, f.n2
        );
    }
    let (s, w) = wsum(&coeff);
    println!("cpml coeff: sum={s:.6e} wsum={w:.6e} psi_len={psi_len}");

    // CPU series aggregates for `steps` steps of the post config.
    let source = GaussianSource::new(2.5e9, 1.0);
    let rsource = ResistiveSource { rs: 50.0 };
    let freqs: Vec<f64> = (0..=100).map(|m| 2.0e9 + m as f64 * 10e6).collect();
    let probe = DftProbe::new(freqs, dt);
    let mut sim = Fdtd::new(grid, mat, cpml, dt, feed, source, rsource, probe, None);
    sim.run(steps);
    let (v, i) = sim.probe.series();
    // Optional full V/I series dump (SNYDER_DUMP_VI=path): step, t (s), V, I.
    // Added 2026-11-16 for the openEMS port-series comparison; the bench
    // page only persists summary scalars, so the native CPU run is the
    // source of our full series.
    if let Ok(path) = std::env::var("SNYDER_DUMP_VI") {
        use std::io::Write;
        let mut f =
            std::fs::File::create(&path).expect("SNYDER_DUMP_VI: create output file");
        for (n, (&vv, &ii)) in v.iter().zip(i.iter()).enumerate() {
            writeln!(f, "{},{:.9e},{:.9e},{:.9e}", n, n as f64 * dt as f64, vv, ii)
                .expect("SNYDER_DUMP_VI: write sample");
        }
        println!("dumped {} V/I samples to {path}", v.len());
    }
    let sa: f64 = v.iter().map(|x| (*x as f64).abs()).sum();
    let sb: f64 = i.iter().map(|x| (*x as f64).abs()).sum();
    let mx = v.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    println!(
        "series[{steps}]: sumAbsV={sa:.6e} sumAbsI={sb:.6e} maxAbsV={mx:.6e} lastV={:.6e} lastI={:.6e}",
        v[steps - 1], i[steps - 1]
    );
}
