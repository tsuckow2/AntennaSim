//! kernel_min scaled to the exact Snyder grid/spacings/materials-free
//! configuration with the TM10 IC and the same audits as
//! snyder_cavity.rs. Bisects grid-size/spacing vs materials/CPML.

use fdtd::geometry::{DX, DY, DZ, NX, NY, NZ};
use fdtd::grid::YeeGrid;
use fdtd::material::Materials;
use fdtd::solver::{update_e, update_h};

fn main() {
    let mut g = YeeGrid::new(NX, NY, NZ, DX, DY, DZ);
    let dt = g.courant_dt(0.9);
    let mat = Materials::vacuum(NX, NY, NZ, dt);
    println!("dt={dt:.4e}  (vacuum, no CPML, no PEC)");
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
    let prof_i = [88usize, 102, 116, 130, 143];
    let cj = 116usize;
    let mut prev_edge = 0.0f32;
    let mut crossings = 0usize;
    for s in 0..1704 {
        update_h(&mut g, dt);
        update_e(&mut g, &mat);
        let ve: f32 = (32..=34).map(|k| -g.ez[g.ez_idx(88, cj, k)] * DZ).sum();
        if prev_edge != 0.0 && ve.signum() != prev_edge.signum() {
            crossings += 1;
        }
        prev_edge = ve;
        if s % 512 == 511 || s + 1 == 1704 {
            let prof: Vec<String> = prof_i
                .iter()
                .map(|&ii| {
                    let v: f32 = (32..=34).map(|k| -g.ez[g.ez_idx(ii, cj, k)] * DZ).sum();
                    format!("{v:+.3e}")
                })
                .collect();
            let mh = g.hy.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            println!(
                "  step {} t={:.2} ns  Vprof=[{}]  max|Hy|={mh:.3e}  crossings={crossings}",
                s + 1,
                (s + 1) as f64 * dt as f64 * 1e9,
                prof.join(",")
            );
        }
    }
}
