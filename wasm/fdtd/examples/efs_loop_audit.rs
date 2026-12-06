//! Driven loop-current audit at the efs feed junction (derived from
//! `efs_patch.rs`; geometry/build code copied verbatim, run loop
//! replaced by per-step Ampère-loop sampling).
//!
//! Question (characterization note §7, next step (i)): in the driven
//! PIN configuration (span 1, subcells 8, thick ground), where does
//! the port's current actually close at 2.165 / 2.430 / 2.825 GHz?
//!
//! Instrumentation (measurement only; no solver/fixture change):
//! after every step, record generalized Ampère loops around the feed
//! column (si, sj) = (27, 30):
//!   I(k, w) = sum_{i=si-w}^{si+w} [Hx(i, sj-w-1, k) - Hx(i, sj+w, k)]*dx
//!           + sum_{j=sj-w}^{sj+w} [Hy(si+w, j, k) - Hy(si-w-1, j, k)]*dy
//! which is Feed::measure_i_tight generalized to half-width w (w = 0
//! reproduces it exactly; verified in-run). I(k, w) is the total
//! vertical current (conduction + displacement) crossing the
//! horizontal plane at Ez-layer k's centre inside the (2w+1)^2-cell
//! footprint centred on the feed column. +I is upward.
//!
//! Series recorded (CSV columns):
//!   v_port, i_port      the probe's recorded terminal pair
//!   i_k{k}_w0           k = k_ground ..= k_patch+1 (column profile)
//!   i_k{gap,patch-1,patch}_w{1,2,3,5,8}   radial spread at 3 heights
//!   i_k{patch+1}_w{1,2}  displacement current above the patch plane
//!
//! Usage: EFS_CFL=0.5 cargo run --release --example efs_loop_audit -- [t_end_ns] [series_csv]

use fdtd::cpml::Cpml;
use fdtd::grid::YeeGrid;
use fdtd::material::Materials;
use fdtd::solver::Fdtd;
use fdtd::source::{cdiv, DftProbe, Feed, GaussianSource, ResistiveSource};

const DX: f32 = 2.0e-3;
const DY: f32 = 2.0e-3;
const NX: usize = 61;
const NY: usize = 61;
const X0: f32 = -61.0e-3;
const Y0: f32 = -61.0e-3;

const SUB_HALF: f32 = 30.0e-3;
const SUB_H: f32 = 1.524e-3;
const PATCH_HX: f32 = 16.0e-3;
const PATCH_HY: f32 = 20.0e-3;
const FEED_X: f32 = -6.0e-3;
const EPS_R: f32 = 3.38;
const SIGMA: f32 = 4.61e-4;

/// Generalized tight Ampère loop around column (si, sj) at Ez layer k,
/// half-width w cells. w = 0 is exactly Feed::measure_i_tight.
fn loop_i(g: &YeeGrid, si: usize, sj: usize, k: usize, w: usize) -> f32 {
    let (i0, i1) = (si - w, si + w);
    let (j0, j1) = (sj - w, sj + w);
    let mut s = 0.0f32;
    for i in i0..=i1 {
        s += (g.hx[g.hx_idx(i, j0 - 1, k)] - g.hx[g.hx_idx(i, j1, k)]) * g.dxc[i];
    }
    for j in j0..=j1 {
        s += (g.hy[g.hy_idx(i1, j, k)] - g.hy[g.hy_idx(i0 - 1, j, k)]) * g.dyc[j];
    }
    s
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let t_end_ns: f32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let series_out: String = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "loop_audit_series.csv".to_string());
    let t_end = t_end_ns * 1e-9;

    // --- Mesh (verbatim from efs_patch.rs) ---
    let subcells: usize = std::env::var("EFS_SUBCELLS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let k_ground: usize = std::env::var("EFS_KG")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3 * subcells);
    let NZ: usize = 30 * subcells + 1;
    let DZ: f32 = SUB_H / subcells as f32;
    let Z0: f32 = -(k_ground as f32 + 0.5) * DZ;

    let grid = YeeGrid::new(NX, NY, NZ, DX, DY, DZ);
    let cfl: f32 = std::env::var("EFS_CFL")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.9);
    let dt = grid.courant_dt(cfl);
    println!("grid {NX}x{NY}x{NZ}  dx={DX:.3e} dy={DY:.3e} dz={DZ:.3e}");
    println!("dt = {dt:.4e} s  (cfl {cfl}, no thin wire)");

    let k_patch = k_ground + subcells;
    let z_ex = |k: usize| (k as f32 + 0.5) * DZ + Z0;
    assert!(z_ex(k_ground).abs() < 1e-6, "ground plane at {}", z_ex(k_ground));
    assert!(
        (z_ex(k_patch) - SUB_H).abs() < 1e-6,
        "patch plane at {}",
        z_ex(k_patch)
    );

    let mut mat = Materials::vacuum(NX, NY, NZ, dt);

    // --- Substrate dielectric (verbatim) ---
    for k in 0..NZ {
        let zc = (k as f32 + 0.5) * DZ + Z0;
        if zc <= 0.0 || zc >= SUB_H {
            continue;
        }
        for j in 0..NY {
            let y = (j as f32 + 0.5) * DY + Y0;
            if y.abs() > SUB_HALF {
                continue;
            }
            for i in 0..=NX {
                let x = i as f32 * DX + X0;
                if x.abs() <= SUB_HALF {
                    mat.set_dielectric(0, grid.ex_idx(i, j, k), EPS_R, SIGMA, dt);
                }
            }
        }
    }
    for k in 0..NZ {
        let zc = (k as f32 + 0.5) * DZ + Z0;
        if zc <= 0.0 || zc >= SUB_H {
            continue;
        }
        for j in 0..=NY {
            let y = j as f32 * DY + Y0;
            if y.abs() > SUB_HALF {
                continue;
            }
            for i in 0..NX {
                let x = (i as f32 + 0.5) * DX + X0;
                if x.abs() <= SUB_HALF {
                    mat.set_dielectric(1, grid.ey_idx(i, j, k), EPS_R, SIGMA, dt);
                }
            }
        }
    }
    for k in 0..NZ {
        let z = k as f32 * DZ + Z0;
        if z < 0.0 || z >= SUB_H {
            continue;
        }
        for j in 0..NY {
            let y = (j as f32 + 0.5) * DY + Y0;
            if y.abs() > SUB_HALF {
                continue;
            }
            for i in 0..NX {
                let x = (i as f32 + 0.5) * DX + X0;
                if x.abs() <= SUB_HALF {
                    mat.set_dielectric(2, grid.ez_idx(i, j, k), EPS_R, SIGMA, dt);
                }
            }
        }
    }

    // --- Ground PEC sheet (verbatim) ---
    for j in 0..NY {
        let y = (j as f32 + 0.5) * DY + Y0;
        if y.abs() > SUB_HALF {
            continue;
        }
        for i in 0..=NX {
            let x = i as f32 * DX + X0;
            if x.abs() <= SUB_HALF {
                mat.set_pec(0, grid.ex_idx(i, j, k_ground));
            }
        }
    }
    for j in 0..=NY {
        let y = j as f32 * DY + Y0;
        if y.abs() > SUB_HALF {
            continue;
        }
        for i in 0..NX {
            let x = (i as f32 + 0.5) * DX + X0;
            if x.abs() <= SUB_HALF {
                mat.set_pec(1, grid.ey_idx(i, j, k_ground));
            }
        }
    }

    // --- Volumetric (thick) ground (verbatim; default on) ---
    if std::env::var("EFS_THICK_GROUND").map_or(true, |v| v != "0") {
        for &kk in &[k_ground, k_ground - 1] {
            for j in 0..NY {
                let y = (j as f32 + 0.5) * DY + Y0;
                if y.abs() > SUB_HALF {
                    continue;
                }
                for i in 0..NX {
                    let x = (i as f32 + 0.5) * DX + X0;
                    if x.abs() <= SUB_HALF {
                        mat.set_pec(2, grid.ez_idx(i, j, kk));
                    }
                }
            }
        }
    }

    // --- Patch PEC sheet (verbatim; no EFS_SHORT in the audit) ---
    for j in 0..NY {
        let y = (j as f32 + 0.5) * DY + Y0;
        if y.abs() > PATCH_HY {
            continue;
        }
        for i in 0..=NX {
            let x = i as f32 * DX + X0;
            if x.abs() <= PATCH_HX {
                mat.set_pec(0, grid.ex_idx(i, j, k_patch));
            }
        }
    }
    for j in 0..=NY {
        let y = j as f32 * DY + Y0;
        if y.abs() > PATCH_HY {
            continue;
        }
        for i in 0..NX {
            let x = (i as f32 + 0.5) * DX + X0;
            if x.abs() <= PATCH_HX {
                mat.set_pec(1, grid.ey_idx(i, j, k_patch));
            }
        }
    }

    // --- Feed pin (verbatim; span 1) ---
    let src_i = ((FEED_X - X0) / DX - 0.5).round() as usize;
    let src_j = ((0.0f32 - Y0) / DY - 0.5).round() as usize;
    let feed_x_actual = (src_i as f32 + 0.5) * DX + X0;
    let feed_y_actual = (src_j as f32 + 0.5) * DY + Y0;
    println!(
        "feed Ez column ({src_i},{src_j}) at x={:.4} m, y={:.4} m (target −6 mm, 0)",
        feed_x_actual, feed_y_actual
    );
    assert!((feed_x_actual - FEED_X).abs() < 1e-6 && feed_y_actual.abs() < 1e-6);
    let k_src = k_ground + 1;
    let port_span: usize = std::env::var("EFS_PORT_SPAN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    assert_eq!(port_span, 1, "loop audit is defined for the pin (span-1) config");
    for k in (k_src + 1)..=k_patch {
        mat.set_pec(2, grid.ez_idx(src_i, src_j, k));
    }
    let li0 = src_i.saturating_sub(2);
    let li1 = (src_i + 3).min(NX);
    let lj0 = src_j.saturating_sub(2);
    let lj1 = (src_j + 3).min(NY);
    let feed = Feed {
        src_i,
        src_j,
        src_k: k_src,
        k_loop: k_src,
        hx_j_lo: lj0,
        hx_j_hi: lj1.min(NY),
        hx_i0: li0,
        hx_i1: li1,
        hy_i_lo: li0,
        hy_i_hi: li1.min(NX),
        hy_j0: lj0,
        hy_j1: lj1,
    };
    println!("source Ez cell ({src_i},{src_j},{k_src})");

    let cpml = Cpml::new(&grid, 12, dt);
    let source = GaussianSource::new(2.2e9, 1.0);
    let rsource = ResistiveSource { rs: 50.0 };
    let freqs: Vec<f64> = (0..=400).map(|m| 1.0e9 + m as f64 * 5e6).collect();
    let probe = DftProbe::new(freqs.clone(), dt);

    let mut sim = Fdtd::new(grid, mat, cpml, dt, feed, source, rsource, probe, None);
    sim.port_span = port_span;

    // --- Audit sampler spec ---
    // Column profile heights: ground layer .. one above patch.
    let prof_ks: Vec<usize> = (k_ground..=(k_patch + 1)).collect();
    // Radial-spread heights: gap, one below patch, patch layer.
    let spread_ks: Vec<usize> = vec![k_src, k_patch - 1, k_patch];
    let spread_ws: Vec<usize> = vec![1, 2, 3, 5, 8];
    let above_ws: Vec<usize> = vec![1, 2];

    let mut header = String::from("step,v_port,i_port");
    for &k in &prof_ks {
        header.push_str(&format!(",i_k{k}_w0"));
    }
    for &k in &spread_ks {
        for &w in &spread_ws {
            header.push_str(&format!(",i_k{k}_w{w}"));
        }
    }
    for &w in &above_ws {
        header.push_str(&format!(",i_k{}_w{w}", k_patch + 1));
    }
    let ncol = 3 + prof_ks.len() + spread_ks.len() * spread_ws.len() + above_ws.len();
    println!(
        "audit: {} loop series over k={}..={}, spread at k={:?}",
        ncol - 3,
        prof_ks[0],
        *prof_ks.last().unwrap(),
        spread_ks
    );

    let n_steps = (t_end / dt).ceil() as usize;
    println!("running {n_steps} steps ({t_end_ns} ns)...");
    let t_start = std::time::Instant::now();
    let mut out = String::with_capacity(n_steps * ncol * 14);
    out.push_str(&header);
    out.push('\n');
    for s in 0..n_steps {
        sim.step();
        let g = &sim.grid;
        let (vs_, is_) = sim.probe.series();
        let n = vs_.len();
        let mut line = format!("{},{:.6e},{:.6e}", n, vs_[n - 1], is_[n - 1]);
        for &k in &prof_ks {
            line.push_str(&format!(",{:.6e}", loop_i(g, src_i, src_j, k, 0)));
        }
        for &k in &spread_ks {
            for &w in &spread_ws {
                line.push_str(&format!(",{:.6e}", loop_i(g, src_i, src_j, k, w)));
            }
        }
        for &w in &above_ws {
            line.push_str(&format!(",{:.6e}", loop_i(g, src_i, src_j, k_patch + 1, w)));
        }
        out.push_str(&line);
        out.push('\n');
        if s == 100 {
            // In-run identity check: w=0 loop at the gap layer must
            // equal Feed::measure_i_tight on the same field state.
            let mine = loop_i(g, src_i, src_j, k_src, 0);
            let theirs = sim.feed.measure_i_tight(g);
            println!("loop identity check @step {s}: mine={mine:.6e} tight={theirs:.6e}");
            assert!((mine - theirs).abs() <= 1e-6 * theirs.abs().max(1.0),
                "loop_i(w=0) != measure_i_tight");
        }
        if (s + 1) % 4000 == 0 {
            let el = t_start.elapsed().as_secs_f64();
            println!(
                "  step {}/{n_steps}  ({:.1}s, {:.1} steps/s)",
                s + 1,
                el,
                (s + 1) as f64 / el
            );
        }
    }
    std::fs::write(&series_out, out).expect("write series csv");
    println!("wrote {series_out}");
    println!("wall: {:.1}s", t_start.elapsed().as_secs_f64());

    // --- Terminal readout at the audit frequencies (reproduction check) ---
    let (vf, cf) = sim.probe.dft();
    let (vs_, is_) = sim.probe.series();
    let e_port: f64 = vs_
        .iter()
        .zip(is_.iter())
        .map(|(v, i)| (*v as f64) * (*i as f64))
        .sum::<f64>()
        * dt as f64;
    println!("# port energy int(V*I)dt = {e_port:.4e} J");
    for target in [2.165e9f64, 2.430e9, 2.825e9] {
        let m = freqs
            .iter()
            .position(|&f| (f - target).abs() < 1.0)
            .expect("audit frequency on the DFT grid");
        let (vr, vi) = vf[m];
        let (ir, ii) = cf[m];
        let (zr, zi) = cdiv(vr, vi, ir, ii);
        let (sr, si) = cdiv(zr - 50.0, zi, zr + 50.0, zi);
        let s11_db = 10.0 * (sr * sr + si * si).log10();
        println!(
            "# Zin({:.3} GHz) = {:.2} {:+.2}j ohm   S11 = {:.2} dB",
            target / 1e9,
            zr,
            zi,
            s11_db
        );
    }
}
