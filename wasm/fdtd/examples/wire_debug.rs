//! Step-by-step debug of the thin-wire feed: prints the wire state
//! (node voltages, segment currents, Ez at the wire cells) every 100
//! steps through the Gaussian pulse, to find why the wire current
//! stays ~100x below the expected ~0.02 A.
//!
//! Usage: `cargo run --release --example wire_debug -- [steps]`

use fdtd::cpml::Cpml;
use fdtd::geometry::{build_snyder_wire_blend, snyder_grid};
use fdtd::material::Materials;
use fdtd::solver::Fdtd;
use fdtd::source::{DftProbe, GaussianSource, ResistiveSource};

fn main() {
    let steps: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(3000);
    let grid = snyder_grid();
    let dt = grid.courant_dt(0.2);
    let mut mat = Materials::vacuum(grid.nx, grid.ny, grid.nz, dt);
    let (feed, tw) = build_snyder_wire_blend(&grid, &mut mat, dt, 0);
    let (i0, j0) = (tw.i0, tw.j0);
    let (k_lo, k_hi) = (tw.k_lo, tw.k_hi);
    let cap = tw.node_capacitance;
    let ez_base = grid.ez_idx(i0, j0, k_lo);
    let ez_top = grid.ez_idx(i0, j0, k_hi);
    let cpml = Cpml::new(&grid, 12, dt);
    let source = GaussianSource::new(2.5e9, 1.0);
    let rsource = ResistiveSource { rs: 50.0 };
    let freqs: Vec<f64> = vec![2.4e9];
    let probe = DftProbe::new(freqs, dt);
    let mut sim = Fdtd::new(grid, mat, cpml, dt, feed, source, rsource, probe, Some(tw));
    println!("step t_ns vs v0 v1 I0 I1 Ez_base Ez_top");
    for s in 0..steps {
        sim.step();
        if s % 100 == 0 || s == steps - 1 {
            let tw = sim.thin_wire.as_ref().unwrap();
            let t = (s as f32 + 1.0) * dt;
            let vs = sim.source.value(t);
            let v0 = tw.charges[0] / cap;
            let v1 = tw.charges[1] / cap;
            println!(
                "{} {:.4} {:.4e} {:.4e} {:.4e} {:.4e} {:.4e} {:.4e} {:.4e}",
                s,
                t * 1e9,
                vs,
                v0,
                v1,
                tw.currents[0],
                tw.currents[1],
                sim.grid.ez[ez_base],
                sim.grid.ez[ez_top],
            );
        }
    }
    let (v, i) = sim.probe.series();
    let sb: f64 = i.iter().map(|x| (*x as f64).abs()).sum();
    let mxi = i.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    println!("series[{steps}]: sumAbsI={sb:.6e} maxAbsI={mxi:.6e}");
}
