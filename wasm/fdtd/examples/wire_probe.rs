//! Short CPU probe of the thin-wire Snyder variant: is the wire alive?
//! Runs the Holland/Simpson wire (build_snyder_wire_blend) on the
//! UNIFORM grid and prints the (V, I) series aggregates + DFT Zin at a
//! few frequencies. The aliveness discriminator is sumAbsI / maxAbsI:
//! a live wire feeding the patch carries ~0.01-0.02 A during the pulse
//! (sumAbsI over 2000 steps ~ 10+); a dead wire stays ~0.1.
//!
//! Usage: `cargo run --release --example wire_probe -- [steps]`

use fdtd::cpml::Cpml;
use fdtd::geometry::{build_snyder_wire_blend, snyder_grid};
use fdtd::material::Materials;
use fdtd::solver::Fdtd;
use fdtd::source::{DftProbe, GaussianSource, ResistiveSource};

fn main() {
    let steps: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(2000);
    let grid = snyder_grid();
    let dt = grid.courant_dt(0.2);
    let mut mat = Materials::vacuum(grid.nx, grid.ny, grid.nz, dt);
    let (feed, tw) = build_snyder_wire_blend(&grid, &mut mat, dt, 0);
    println!(
        "wire uniform: nseg={} nnode={} src=({},{},{}) dt={:.6e} seg_ind={:.6e} node_cap={:.6e}",
        tw.n_segments,
        tw.n_nodes,
        feed.src_i,
        feed.src_j,
        feed.src_k,
        dt,
        tw.seg_inductance,
        tw.node_capacitance
    );
    let cpml = Cpml::new(&grid, 12, dt);
    let source = GaussianSource::new(2.5e9, 1.0);
    let rsource = ResistiveSource { rs: 50.0 };
    let freqs: Vec<f64> = (0..=100).map(|m| 2.0e9 + m as f64 * 10e6).collect();
    let probe = DftProbe::new(freqs, dt);
    let t0 = std::time::Instant::now();
    let mut sim = Fdtd::new(grid, mat, cpml, dt, feed, source, rsource, probe, Some(tw));
    sim.run(steps);
    let el = t0.elapsed().as_secs_f64();
    let (v, i) = sim.probe.series();
    let sa: f64 = v.iter().map(|x| (*x as f64).abs()).sum();
    let sb: f64 = i.iter().map(|x| (*x as f64).abs()).sum();
    let mx = v.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    let mxi = i.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    println!(
        "series[{steps}]: sumAbsV={sa:.6e} sumAbsI={sb:.6e} maxAbsV={mx:.6e} maxAbsI={mxi:.6e} lastV={:.6e} lastI={:.6e} ({el:.1}s, {:.1} Mcell/s)",
        v[steps - 1],
        i[steps - 1],
        232.0 * 232.0 * 61.0 * steps as f64 / el / 1e6,
    );
    let (vf, cf) = sim.probe.dft();
    for (fi, f) in [20usize, 40, 50, 60, 100].iter().enumerate() {
        let _ = fi;
        let (vr, vi) = vf[*f];
        let (ir, ii) = cf[*f];
        let den = ir * ir + ii * ii;
        let (zr, zi) = if den > 0.0 {
            ((vr * ir + vi * ii) / den, (vi * ir - vr * ii) / den)
        } else {
            (f64::NAN, f64::NAN)
        };
        println!(
            "  DFT {:.1} GHz: Zin {zr:.2}{zi:+.2}j (|V| {:.3e} |I| {:.3e})",
            2.0 + *f as f64 * 0.01,
            (vr * vr + vi * vi).sqrt(),
            (ir * ir + ii * ii).sqrt(),
        );
    }
}
