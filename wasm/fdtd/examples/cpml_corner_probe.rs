//! CPML substrate-corner probe: a scaled replica of the Snyder
//! configuration that produces the late-time "mode 2" instability —
//! a grounded FR-4 slab whose edges terminate a few cells from the
//! CPML, excited by a field blob (no patch, no feed). If the corner
//! mode grows here, the mechanism lives in the slab/ground/CPML
//! interaction and PML parameters can be swept in minutes instead of
//! the ~2 h a full Snyder run needs per point.
//!
//! Snyder reference signature (CPU + GPU, CFL 0.2): physical tail to
//! ~9 ns, then growth x1.0006/step with argmax|Ez| hopping between
//! the substrate corner columns, ~70-75% of the |Ez| mass inside the
//! PML shell.
//!
//! Usage: `cargo run --release --example cpml_corner_probe -- [t_ns]`
//! Env: PROBE_N (92), PROBE_NZ (44), PROBE_CFL (0.2), PROBE_NPML (12),
//! PROBE_GAP (3, air cells between slab edge and PML interface),
//! PROBE_LOSS (1), PROBE_BLOB (corner|center|both), PROBE_EVERY (250),
//! PROBE_GEOM (corner|full|edge|noground — structural discriminators:
//! `full` extends slab+ground over the whole xy domain (no slab edges),
//! `edge` spans x fully and terminates only in y (edges, no corners),
//! `noground` drops the ground PEC sheet), plus the CPML grading
//! overrides CPML_ALPHA_MAX / CPML_KAPPA_MAX / CPML_M and the
//! tangential-damping prototype ratio CPML_TANGENTIAL_RATIO read by
//! cpml.rs.

use fdtd::cpml::Cpml;
use fdtd::grid::YeeGrid;
use fdtd::material::Materials;
use fdtd::solver::{apply_pec, update_e, update_e_ade, update_h, update_h_ade};

fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}
fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let t_end_ns: f32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(15.0);
    let n = env_usize("PROBE_N", 92);
    let nz = env_usize("PROBE_NZ", 44);
    let cfl = env_f32("PROBE_CFL", 0.2);
    let npml = env_usize("PROBE_NPML", 12);
    let gap = env_usize("PROBE_GAP", 3);
    let loss = env_usize("PROBE_LOSS", 1) != 0;
    let every = env_usize("PROBE_EVERY", 250);
    let blob_mode = std::env::var("PROBE_BLOB").unwrap_or_else(|_| "corner".into());
    let geom = std::env::var("PROBE_GEOM").unwrap_or_else(|_| "corner".into());

    let (dx, dy, dz) = (0.5e-3f32, 0.5e-3f32, 0.525e-3f32);
    let mut g = YeeGrid::new(n, n, nz, dx, dy, dz);
    let dt = g.courant_dt(cfl);
    let mut mat = Materials::vacuum(n, n, nz, dt);

    // Slab footprint: GAP air cells between the PML interface (index
    // npml) and the slab edge, mirroring Snyder's 3-cell gap.
    let i0 = npml + gap;
    let i1 = n - npml - gap; // exclusive, Ez/Ex-cell indices
    // Structural variants (PROBE_GEOM): footprint bounds are exclusive
    // Ez-style ranges per axis (fx for i, fy for j); `ground` toggles
    // the PEC sheet. `corner` is the baseline and must stay bit-equal.
    let (fx0, fx1, fy0, fy1, ground) = match geom.as_str() {
        "full" => (0, n, 0, n, true),
        "edge" => (0, n, i0, i1, true),
        "noground" => (i0, i1, i0, i1, false),
        _ => (i0, i1, i0, i1, true),
    };
    let kg = nz / 2; // ground plane (Ex/Ey PEC plane index)
    let eps_r = 4.4f32;
    let sigma_sub = if loss {
        2.0 * std::f32::consts::PI * 2.0e9 * 8.854_187_817e-12 * eps_r * 0.02
    } else {
        0.0
    };
    // Substrate dielectric, Snyder-style layer assignment: Ex/Ey
    // planes k in [kg, kg+3), Ez cells k in [kg, kg+3] (z in [0, 1.575]).
    for k in kg..kg + 3 {
        for j in fy0..fy1 {
            for i in fx0..=fx1 {
                let idx = g.ex_idx(i, j, k);
                mat.set_dielectric(0, idx, eps_r, sigma_sub, dt);
            }
        }
        for j in fy0..=fy1 {
            for i in fx0..fx1 {
                let idx = g.ey_idx(i, j, k);
                mat.set_dielectric(1, idx, eps_r, sigma_sub, dt);
            }
        }
    }
    for k in kg..=kg + 3 {
        for j in fy0..fy1 {
            for i in fx0..fx1 {
                let idx = g.ez_idx(i, j, k);
                mat.set_dielectric(2, idx, eps_r, sigma_sub, dt);
            }
        }
    }
    // Ground PEC sheet at k = kg over the slab footprint only.
    if ground {
        for j in fy0..fy1 {
            for i in fx0..=fx1 {
                let idx = g.ex_idx(i, j, kg);
                mat.set_pec(0, idx);
            }
        }
        for j in fy0..=fy1 {
            for i in fx0..fx1 {
                let idx = g.ey_idx(i, j, kg);
                mat.set_pec(1, idx);
            }
        }
    }

    let mut cpml = Cpml::new(&g, npml, dt);

    // Excitation: Gaussian Ez blob(s) inside the slab.
    let put_blob = |g: &mut YeeGrid, bi: usize, bj: usize| {
        for k in 0..nz {
            for j in 0..n {
                for i in 0..n {
                    let r2 = (i as f32 - bi as f32).powi(2)
                        + (j as f32 - bj as f32).powi(2)
                        + ((k as f32 - (kg + 1) as f32) * 2.0).powi(2);
                    let idx = g.ez_idx(i, j, k);
                    g.ez[idx] += (-r2 / 9.0).exp();
                }
            }
        }
    };
    // "Corner" blob sits 3 cells inside the slab corner; for `edge`
    // there is no corner, so it sits by the y-edge midpoint instead.
    let blob_corner = if geom == "edge" {
        (n / 2, fy0 + 3)
    } else {
        (i0 + 3, i0 + 3)
    };
    if blob_mode == "corner" || blob_mode == "both" {
        put_blob(&mut g, blob_corner.0, blob_corner.1);
    }
    if blob_mode == "center" || blob_mode == "both" {
        put_blob(&mut g, n / 2, n / 2);
    }

    let n_steps = (t_end_ns * 1e-9 / dt).ceil() as usize;
    let (mpml_r, mpml_rz) = cpml.mpml_ratios();
    println!(
        "corner probe: n={n} nz={nz} npml={npml} gap={gap} cfl={cfl} dt={dt:.4e} steps={n_steps} blob={blob_mode} loss={loss} slab=[{i0},{i1}) kg={kg} geom={geom} footprint=[{fx0},{fx1})x[{fy0},{fy1}) ground={ground} mpml_ratio={mpml_r} mpml_ratio_z={mpml_rz} mpml_ramp={} mpml_form={} mpml_alpha={} tang_ratio={} cpml_form={}",
        cpml.mpml_ramp(),
        cpml.mpml_form(),
        cpml.mpml_alpha(),
        cpml.tangential_ratio(),
        cpml.form()
    );
    let in_pml = |i: usize, j: usize, k: usize| {
        i < npml || i >= n - npml || j < npml || j >= n - npml || k < npml || k >= nz - npml
    };
    for step in 1..=n_steps {
        // Phase 3a: ADE branch (CPML_FORM=ade) folds the stretching
        // into the updates; the correction-form sequence is the
        // default and unchanged.
        if cpml.ade_enabled() {
            update_h_ade(&mut g, dt, cpml.ade_mut().expect("ade form without state"));
            update_e_ade(&mut g, &mat, cpml.ade_mut().expect("ade form without state"));
        } else {
            update_h(&mut g, dt);
            cpml.correct_h(&mut g, dt);
            update_e(&mut g, &mat);
            cpml.correct_e(&mut g, &mat.cb_x, &mat.cb_y, &mat.cb_z);
        }
        cpml.damp_tangential(&mut g, dt);
        apply_pec(&mut g, &mat);
        if step % every == 0 || step == n_steps {
            let mut sum = 0.0f64;
            let mut sum_pml = 0.0f64;
            let mut mx = 0.0f32;
            let mut arg = 0usize;
            for (idx, v) in g.ez.iter().enumerate() {
                let a = v.abs() as f64;
                sum += a;
                let i = idx % n;
                let j = (idx / n) % n;
                let k = idx / (n * n);
                if in_pml(i, j, k) {
                    sum_pml += a;
                }
                if v.abs() > mx {
                    mx = v.abs();
                    arg = idx;
                }
            }
            let (ai, aj, ak) = (arg % n, (arg / n) % n, arg / (n * n));
            println!(
                "step {step} t={:.3} ns ezAbsSum={sum:.6e} argmax={mx:.4e} at ({ai},{aj},{ak}) pml={} sumPml={sum_pml:.6e} fracPml={:.3}",
                step as f32 * dt * 1e9,
                in_pml(ai, aj, ak),
                sum_pml / sum.max(1e-300)
            );
            if !sum.is_finite() || mx > 1e12 {
                println!("BLOWN UP at step {step}");
                break;
            }
        }
    }
}
