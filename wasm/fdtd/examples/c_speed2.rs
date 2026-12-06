//! Wave-speed probe v2: drive a single cell in free space through the
//! real solver (Gaussian source, Norton port), record Ez at two points
//! 20 mm apart along +x, cross-correlate for the propagation delay.
//!
//! Usage: `cargo run --release --example c_speed2 -- [cfl]`

use fdtd::cpml::Cpml;
use fdtd::grid::YeeGrid;
use fdtd::material::Materials;
use fdtd::solver::Fdtd;
use fdtd::source::{DftProbe, Feed, GaussianSource, ResistiveSource};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cfl: f32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(0.5);
    let (nx, ny, nz) = (91usize, 61usize, 61usize);
    let d = 2.0e-3f32;
    let grid = YeeGrid::new(nx, ny, nz, d, d, d);
    let dt = grid.courant_dt(cfl);
    let mat = Materials::vacuum(nx, ny, nz, dt);
    let cpml = Cpml::new(&grid, 8, dt);
    let feed = Feed {
        src_i: 25,
        src_j: 30,
        src_k: 30,
        k_loop: 30,
        hx_j_lo: 28,
        hx_j_hi: 33,
        hx_i0: 23,
        hx_i1: 28,
        hy_i_lo: 23,
        hy_i_hi: 28,
        hy_j0: 28,
        hy_j1: 33,
    };
    let source = GaussianSource::new(2.5e9, 1.0);
    let rsource = ResistiveSource { rs: 50.0 };
    let probe = DftProbe::new(vec![2.5e9], dt);
    let mut sim = Fdtd::new(grid, mat, cpml, dt, feed, source, rsource, probe, None);
    let n_steps = 500usize;
    let mut s1 = Vec::new();
    let mut s2 = Vec::new();
    for _ in 0..n_steps {
        sim.step();
        s1.push(sim.grid.ez[sim.grid.ez_idx(45, 30, 30)]);
        s2.push(sim.grid.ez[sim.grid.ez_idx(55, 30, 30)]);
    }
    println!("dt={dt:.4e} cfl={cfl}");
    // Cross-correlate s1 (at 40 mm from source) and s2 (at 60 mm).
    let mut best = (0isize, f32::MIN);
    for lag in 0..60isize {
        let mut acc = 0.0f32;
        for n in 0..n_steps - 60 {
            acc += s1[n] * s2[n + lag as usize];
        }
        if acc > best.1 {
            best = (lag, acc);
        }
    }
    let lag = best.0 as f32;
    let c_meas = 0.02 / (lag * dt);
    println!(
        "best lag = {lag} steps over 20 mm -> c = {c_meas:.4e} ({:.3} c0)",
        c_meas / 2.99792458e8
    );
    let mut out = String::new();
    for n in 0..n_steps {
        out.push_str(&format!("{},{:.6e},{:.6e}\n", n, s1[n], s2[n]));
    }
    std::fs::write("/tmp/cspeed2.csv", out).expect("write cspeed2");
}
