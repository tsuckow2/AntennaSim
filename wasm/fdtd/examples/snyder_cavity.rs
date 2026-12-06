//! Snyder-geometry cavity probe (2026-10-15): undriven ringdown of
//! the EXACT build_snyder voxelization (no source, no wire), raw
//! kernels. Bisects the Snyder driven-response failure: if a TM10 IC
//! in the substrate slab propagates and rings near 2.44 GHz, the slab
//! build is sound and the defect is in the drive path (gap cell /
//! post junction); if the IC stays frozen at the feed region or dies
//! immediately, the slab voxelization itself blocks propagation.
//!
//! Usage: `cargo run --release --example snyder_cavity -- [t_ns]`

use fdtd::cpml::Cpml;
use fdtd::geometry::{build_snyder, snyder_grid, DX, DZ, NX, NY, NZ};
use fdtd::material::Materials;
use fdtd::solver::{apply_pec, update_e, update_h};

fn main() {
    let t_end_ns: f32 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(3.0);
    let grid = snyder_grid();
    let dt = grid.courant_dt(0.9);
    let mut mat = Materials::vacuum(NX, NY, NZ, dt);
    let no_pml = std::env::var("SNYDER_CAV_NOPML").is_ok();
    let vac = std::env::var("SNYDER_CAV_VAC").is_ok();
    if vac {
        println!("VAC mode: no build_snyder materials (free space everywhere)");
    } else {
        let (_feed, _wire) = build_snyder(&grid, &mut mat, dt);
    }
    if no_pml {
        println!("NOPML mode: CPML corrections skipped");
    }
    let mut cpml = Cpml::new(&grid, 12, dt);
    let mut g = grid;
    let n_steps = (t_end_ns * 1e-9 / dt).ceil() as usize;
    println!("dt={dt:.4e}  steps={n_steps} ({t_end_ns} ns)");

    // TM10 initial condition: Ez in the slab (k=32..=34), under the
    // patch footprint, Ez(x) = -sin(pi*x/L) (node at x=0, antinodes
    // of opposite sign at the radiating edges), uniform in y.
    let l = 28.2084e-3f32;
    for k in 32..=34usize {
        for j in 78..154usize {
            for i in 84..148usize {
                let x = (i as f32 + 0.5) * DX - 58.0e-3;
                let v = -(std::f32::consts::PI * x / l).sin();
                let idx = g.ez_idx(i, j, k);
                g.ez[idx] = v;
            }
        }
    }
    apply_pec(&mut g, &mat);

    let prof_i = [88usize, 102, 116, 130, 143];
    let cj = 116usize;
    let audit_every = 512usize;
    let mut prev_edge = 0.0f32;
    let mut crossings: Vec<f64> = Vec::new();
    for s in 0..n_steps {
        update_h(&mut g, dt);
        if !no_pml {
            cpml.correct_h(&mut g, dt);
        }
        update_e(&mut g, &mat);
        if !no_pml {
            cpml.correct_e(&mut g, &mat.cb_x, &mat.cb_y, &mat.cb_z);
        }
        apply_pec(&mut g, &mat);
        // zero crossings of the edge-column voltage (i=88)
        let ve: f32 = (32..=34).map(|k| -g.ez[g.ez_idx(88, cj, k)] * DZ).sum();
        if prev_edge != 0.0 && ve.signum() != prev_edge.signum() {
            crossings.push((s + 1) as f64 * dt as f64);
        }
        prev_edge = ve;
        if s % audit_every == audit_every - 1 || s + 1 == n_steps {
            let prof: Vec<String> = prof_i
                .iter()
                .map(|&ii| {
                    let v: f32 = (32..=34).map(|k| -g.ez[g.ez_idx(ii, cj, k)] * DZ).sum();
                    format!("{v:+.3e}")
                })
                .collect();
            let (mut mx, mut mloc) = (0.0f32, (0, 0, 0));
            for k in 32..=34 {
                for j in 78..154 {
                    for i in 84..148 {
                        let v = g.ez[g.ez_idx(i, j, k)].abs();
                        if v > mx {
                            mx = v;
                            mloc = (i, j, k);
                        }
                    }
                }
            }
            println!(
                "  step {}/{n_steps} t={:.2} ns  Vprof=[{}]  maxEz_slab={mx:.3e} at {mloc:?}",
                s + 1,
                (s + 1) as f64 * dt as f64 * 1e9,
                prof.join(",")
            );
        }
    }
    if crossings.len() >= 4 {
        let tail = &crossings[crossings.len() / 2..];
        let periods: Vec<f64> = tail
            .windows(3)
            .map(|w| (w[2] - w[0]) / 2.0)
            .collect();
        let med = periods[periods.len() / 2];
        println!(
            "edge-column zero crossings: {}  median period {:.3} ns -> f = {:.3} GHz",
            crossings.len(),
            med * 1e9,
            1.0 / med / 1e9
        );
    } else {
        println!("edge-column zero crossings: {} (no clean ringdown)", crossings.len());
    }
}
