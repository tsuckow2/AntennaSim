//! Minimal kernel sanity: tiny vacuum grid, Ez blob IC, raw
//! update_h/update_e only. If this freezes, the kernels themselves
//! are broken in the current build; if it propagates, the Snyder
//! probes' harness/grid is at fault.

use fdtd::grid::YeeGrid;
use fdtd::material::Materials;
use fdtd::solver::{update_e, update_h};

fn main() {
    let (nx, ny, nz) = (21usize, 21usize, 21usize);
    let (dx, dy, dz) = (1.0e-3f32, 1.0e-3f32, 1.0e-3f32);
    let mut g = YeeGrid::new(nx, ny, nz, dx, dy, dz);
    let dt = g.courant_dt(0.9);
    let mat = Materials::vacuum(nx, ny, nz, dt);
    println!("dt={dt:.4e}");
    // Blob: Ez = 1 in a 3x3x3 block at the center.
    for k in 9..=11 {
        for j in 9..=11 {
            for i in 9..=11 {
                let idx = g.ez_idx(i, j, k);
                g.ez[idx] = 1.0;
            }
        }
    }
    for s in 0..200 {
        update_h(&mut g, dt);
        update_e(&mut g, &mat);
        if s % 50 == 49 {
            let c = g.ez[g.ez_idx(10, 10, 10)];
            let n5 = g.ez[g.ez_idx(15, 10, 10)];
            let mx = g.ez.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            let mh = g.hy.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            println!(
                "step {}: Ez(center)={c:+.4e}  Ez(+5x)={n5:+.4e}  max|Ez|={mx:.4e}  max|Hy|={mh:.4e}",
                s + 1
            );
        }
    }
}
