//! Wave-speed probe: isotropic vacuum grid, Ez blob at the center,
//! record Ez at the center and at +10 cells along x and z; report the
//! pulse-peak arrival delay -> measured c vs the true c0.
//!
//! Usage: `cargo run --release --example c_speed -- [cfl]`

use fdtd::cpml::Cpml;
use fdtd::grid::YeeGrid;
use fdtd::material::Materials;
use fdtd::solver::{update_e, update_h};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cfl: f32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(0.5);
    let (nx, ny, nz) = (61usize, 61usize, 61usize);
    let d = 2.0e-3f32;
    let mut g = YeeGrid::new(nx, ny, nz, d, d, d);
    let dt = g.courant_dt(cfl);
    let mat = Materials::vacuum(nx, ny, nz, dt);
    let mut cpml = Cpml::new(&g, 8, dt);
    let (ci, cj, ck) = (30usize, 30usize, 30usize);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let r2 = (i as f32 - ci as f32).powi(2)
                    + (j as f32 - cj as f32).powi(2)
                    + (k as f32 - ck as f32).powi(2);
                let idx = g.ez_idx(i, j, k);
                g.ez[idx] = (-r2 / 8.0).exp();
            }
        }
    }
    let n_steps = 400usize;
    let mut sc = Vec::new();
    let mut sx = Vec::new();
    let mut sz = Vec::new();
    for _ in 0..n_steps {
        update_h(&mut g, dt);
        cpml.correct_h(&mut g, dt);
        update_e(&mut g, &mat);
        cpml.correct_e(&mut g, &mat.cb_x, &mat.cb_y, &mat.cb_z);
        sc.push(g.ez[g.ez_idx(ci, cj, ck)]);
        sx.push(g.ez[g.ez_idx(ci + 10, cj, ck)]);
        sz.push(g.ez[g.ez_idx(ci, cj, ck + 10)]);
    }
    println!("dt={dt:.4e} cfl={cfl}");
    // The blob's Ez at an offset point: a dip (image of the radiated
    // pulse) whose extremum marks the wavefront passage. Report the
    // step of min Ez at each offset point vs the center's decay.
    let imin = |v: &Vec<f32>| v.iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
    let ix = imin(&sx);
    let iz = imin(&sz);
    println!(
        "min-Ez step: x+10 -> {ix}, z+10 -> {iz} (10 cells = 20 mm)"
    );
    println!(
        "c_x = {:.4e} m/s, c_z = {:.4e} m/s (true c0 = 2.99792458e8)",
        0.02 / (ix as f32 * dt),
        0.02 / (iz as f32 * dt)
    );
    // Also dump the three series for offline cross-correlation.
    let mut out = String::new();
    for n in 0..n_steps {
        out.push_str(&format!("{},{:.6e},{:.6e},{:.6e}\n", n, sc[n], sx[n], sz[n]));
    }
    std::fs::write("/tmp/cspeed.csv", out).expect("write cspeed");
}
