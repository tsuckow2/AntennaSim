//! Mechanism probe for the driven feed-point voltage collapse at
//! 2.430 GHz (derived from `efs_patch.rs` via `efs_loop_audit.rs`;
//! geometry/build code copied verbatim, run loop replaced by
//! per-step column-voltage sampling).
//!
//! Characterization note §§5–8 + loop-current audit established: in
//! BOTH port configs the port current delivers healthily at
//! 2.430 GHz while the feed-point cavity voltage collapses IN THE
//! FIELDS (neighbour-column phasor 129.1 → 4.4 across
//! 2.165 → 2.430 GHz, span-8), and no terminal redefinition
//! recovers Re in the tens. This probe runs the discriminators
//! aimed at the semi-implicit Norton deposit law
//! i_src = (vs − v_port)/(Rs + G), the leading suspect:
//!
//!   E1  Rs sweep:      MECH_RS = 5 / 50 / 500 (Gaussian pulse).
//!   E2  Ideal current: MECH_IDEAL_I=1 — the deposit is a fixed
//!       waveform i(t) = vs(t)/(Rs + G), the current the Norton
//!       source would deliver into a zero port voltage. (NOT the
//!       recorded baseline i_src(t): the fields are a function of
//!       the deposit history alone, so re-injecting the recorded
//!       waveform would reproduce the baseline fields by
//!       construction — a null experiment.) Uses Fdtd::i_table.
//!   E3  CW drive:      MECH_CW=1 — vs_table with a 2.430 GHz sine,
//!       2 ns smoothstep ramp, amplitude 1 V, Rs = 50. Uses
//!       Fdtd::vs_table.
//!
//! Round 2 (the note's proposed discriminator, run 2026-10-24):
//!   R1/R2  CW under the ideal current drive: MECH_CW=1 +
//!       MECH_IDEAL_I=1 compose — the CW waveform becomes the
//!       prescribed current i(t) = vs_cw(t)/(Rs + G) via
//!       Fdtd::i_table. MECH_CW_FREQ_HZ overrides the CW
//!       frequency (default 2.430 GHz; R1 uses 2.449 GHz, the
//!       undriven ringdown frequency).
//!   R3  Deposit spread: MECH_DEPOSIT_SPREAD=1 (+ MECH_IDEAL_I=1)
//!       — the prescribed current is deposited over the full feed
//!       column (port_span = subcells, cells k_src..=k_patch)
//!       instead of the single gap cell, same i(t) table as E2.
//!
//! Series recorded per step (CSV): v_port, i_port (the probe's
//! recorded terminal pair), and substrate column voltages
//! V_col(i,j) = −Σ_{k=k_src..k_patch} Ez(i,j,k)·dz at the feed
//! column, the mean of its 4 neighbours, patch centre (30,30),
//! and the ringdown's edge column (45,30). For the pin config
//! V_col(feed) ≡ v_port (the pin cells are PEC, Ez = 0) — checked
//! in-run at step 100.
//!
//! Usage: EFS_CFL=0.5 cargo run --release --example efs_mech -- [t_end_ns] [series_csv] [zin_csv]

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

const CW_FREQ: f64 = 2.430e9;
const CW_RAMP: f64 = 2.0e-9;

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let t_end_ns: f32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let series_out: String = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "mech_series.csv".to_string());
    let zin_out: Option<String> = args.get(3).cloned();
    let t_end = t_end_ns * 1e-9;

    let rs = env_f32("MECH_RS", 50.0);
    let ideal_i = std::env::var("MECH_IDEAL_I").is_ok();
    let cw = std::env::var("MECH_CW").is_ok();
    // Round 2: MECH_CW and MECH_IDEAL_I compose (CW waveform as a
    // prescribed current); MECH_CW_FREQ_HZ retunes the CW drive.
    let cw_freq: f64 = std::env::var("MECH_CW_FREQ_HZ")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(CW_FREQ);
    let spread = std::env::var("MECH_DEPOSIT_SPREAD").is_ok();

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
    // Round-4 bulk-mode discriminator (2026-10-29): EFS_SUB_LAYERS
    // thins the substrate without touching dz — the patch plane drops
    // to k_ground + sub_layers and the dielectric box ends at
    // sub_h = DZ * sub_layers. Default off (sub_layers == subcells):
    // the stock fixture is reproduced exactly.
    let sub_layers: usize = std::env::var("EFS_SUB_LAYERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(subcells);
    let sub_h: f32 = DZ * sub_layers as f32;
    if sub_layers != subcells {
        println!(
            "EFS_SUB_LAYERS: thinned substrate {sub_layers} layers, sub_h={sub_h:.4e} m, dz unchanged"
        );
    }

    let grid = YeeGrid::new(NX, NY, NZ, DX, DY, DZ);
    // Standard mechanism runs are CFL 0.5 (the §5/§7/§8 parameters);
    // default it here AND in the driver so a missing env is visible
    // in the printed dt rather than silent.
    let cfl: f32 = env_f32("EFS_CFL", 0.5);
    let dt = grid.courant_dt(cfl);
    println!("grid {NX}x{NY}x{NZ}  dx={DX:.3e} dy={DY:.3e} dz={DZ:.3e}");
    println!("dt = {dt:.4e} s  (cfl {cfl}, no thin wire)");
    println!(
        "mode: rs={rs} ideal_i={ideal_i} cw={cw} cw_freq={:.4} GHz spread={spread}",
        cw_freq / 1e9
    );

    let k_patch = k_ground + sub_layers;
    let z_ex = |k: usize| (k as f32 + 0.5) * DZ + Z0;
    assert!(z_ex(k_ground).abs() < 1e-6, "ground plane at {}", z_ex(k_ground));
    assert!(
        (z_ex(k_patch) - sub_h).abs() < 1e-6,
        "patch plane at {}",
        z_ex(k_patch)
    );

    let mut mat = Materials::vacuum(NX, NY, NZ, dt);

    // --- Substrate dielectric (verbatim) ---
    for k in 0..NZ {
        let zc = (k as f32 + 0.5) * DZ + Z0;
        if zc <= 0.0 || zc >= sub_h {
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
        if zc <= 0.0 || zc >= sub_h {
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
        if z < 0.0 || z >= sub_h {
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

    // --- Patch PEC sheet (verbatim) ---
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
    let rsource = ResistiveSource { rs };
    let freqs: Vec<f64> = (0..=400).map(|m| 1.0e9 + m as f64 * 5e6).collect();
    let probe = DftProbe::new(freqs.clone(), dt);

    let mut sim = Fdtd::new(grid, mat, cpml, dt, feed, source, rsource, probe, None);
    // R3: spread the deposit over the full feed column (the solver
    // deposits the same impressed current density in each of the
    // span cells k_src..k_src+span-1 = k_src..=k_patch). Default
    // (gate unset) is the established span-1 gap-cell deposit.
    sim.port_span = if spread { subcells } else { 1 };
    if spread {
        println!(
            "deposit spread: port_span={subcells} (cells {k_src}..={k_patch})"
        );
    }

    let n_steps = (t_end / dt).ceil() as usize;

    // Deposit self-impedance of the gap cell (span 1):
    // G = cb_z * dz / (dx*dy), the solver's own g_dep.
    let gap_idx = sim.grid.ez_idx(src_i, src_j, k_src);
    let g_dep = sim.mat.cb_z[gap_idx] * DZ / (DX * DY);
    println!("gap-cell deposit impedance G = {g_dep:.4} ohm (Rs = {rs})");

    // --- Experimental drive tables (default-off solver hooks) ---
    if ideal_i && cw {
        // Round 2 (R1/R2): the CW waveform as a prescribed current,
        // i(t) = vs_cw(t)/(Rs + G) — the E2 construction applied to
        // the E3 waveform. vs_table stays unset, so step() takes
        // the i_table branch and the deposit has no feedback.
        let amp = env_f32("MECH_CW_AMP", 1.0) as f64;
        let tab: Vec<f32> = (0..n_steps)
            .map(|m| {
                let t = (m + 1) as f64 * dt as f64;
                let r = (t / CW_RAMP).min(1.0);
                let ramp = r * r * (3.0 - 2.0 * r);
                (amp * (2.0 * std::f64::consts::PI * cw_freq * t).sin() * ramp) as f32
                    / (rs + g_dep)
            })
            .collect();
        let pk = tab.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        println!(
            "CW ideal-I table: {n_steps} samples, f = {:.4} GHz, peak |i| = {pk:.4e} A",
            cw_freq / 1e9
        );
        sim.i_table = Some(std::sync::Arc::new(tab));
    } else if ideal_i {
        // i(t) = vs(t)/(Rs + G): the Norton source's delivered
        // current if the port voltage were pinned at zero. Same
        // Gaussian instance parameters as the fixture's source;
        // sampled at (m+1)*dt to mirror step()'s vs evaluation.
        let gauss = GaussianSource::new(2.2e9, 1.0);
        let tab: Vec<f32> = (0..n_steps)
            .map(|m| gauss.value((m + 1) as f32 * dt) / (rs + g_dep))
            .collect();
        let pk = tab.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        println!("ideal-I table: {n_steps} samples, peak |i| = {pk:.4e} A");
        sim.i_table = Some(std::sync::Arc::new(tab));
    } else if cw {
        let amp = env_f32("MECH_CW_AMP", 1.0) as f64;
        let tab: Vec<f32> = (0..n_steps)
            .map(|m| {
                let t = (m + 1) as f64 * dt as f64;
                let r = (t / CW_RAMP).min(1.0);
                let ramp = r * r * (3.0 - 2.0 * r);
                (amp * (2.0 * std::f64::consts::PI * cw_freq * t).sin() * ramp) as f32
            })
            .collect();
        println!(
            "CW table: {n_steps} samples, f = {:.3} GHz, amp = {amp} V, ramp = {} ns",
            cw_freq / 1e9,
            CW_RAMP * 1e9
        );
        sim.vs_table = Some(std::sync::Arc::new(tab));
    }

    // --- Column-voltage sampler ---
    let v_col = |g: &YeeGrid, i: usize, j: usize| -> f64 {
        let mut s = 0.0f64;
        for k in k_src..=k_patch {
            s += g.ez[g.ez_idx(i, j, k)] as f64;
        }
        -s * DZ as f64
    };

    println!("running {n_steps} steps ({t_end_ns} ns)...");
    let t_start = std::time::Instant::now();
    let mut out = String::with_capacity(n_steps * 110);
    out.push_str("step,v_port,i_port,v_feed,v_neigh,v_centre,v_edge\n");
    for s in 0..n_steps {
        sim.step();
        let g = &sim.grid;
        let (vs_, is_) = sim.probe.series();
        let n = vs_.len();
        let v_feed = v_col(g, src_i, src_j);
        let v_neigh = 0.25
            * (v_col(g, src_i - 1, src_j)
                + v_col(g, src_i + 1, src_j)
                + v_col(g, src_i, src_j - 1)
                + v_col(g, src_i, src_j + 1));
        let v_centre = v_col(g, 30, 30);
        let v_edge = v_col(g, 45, 30);
        out.push_str(&format!(
            "{},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}\n",
            n, vs_[n - 1], is_[n - 1], v_feed, v_neigh, v_centre, v_edge
        ));
        if s == 100 && !spread {
            // Identity check: for the pin config the feed column
            // integral must equal the recorded terminal voltage.
            // (Skipped under deposit spread: the recorded terminal
            // voltage is then the span-(subcells-1) integral of the
            // §8 definition, not the full column integral.)
            let vp = vs_[n - 1] as f64;
            println!(
                "column identity check @step {s}: v_feed={v_feed:.6e} v_port={vp:.6e}"
            );
            assert!(
                (v_feed - vp).abs() <= 1e-6 * vp.abs().max(1.0),
                "v_feed != v_port in pin config"
            );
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

    // --- Fixture-style terminal readout ---
    let (vf, cf) = sim.probe.dft();
    let (vs_, is_) = sim.probe.series();
    let e_port: f64 = vs_
        .iter()
        .zip(is_.iter())
        .map(|(v, i)| (*v as f64) * (*i as f64))
        .sum::<f64>()
        * dt as f64;
    println!("# port energy int(V*I)dt = {e_port:.4e} J");
    let mut rows: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(freqs.len());
    for (m, &f) in freqs.iter().enumerate() {
        let (vr, vi) = vf[m];
        let (ir, ii) = cf[m];
        let (zr, zi) = cdiv(vr, vi, ir, ii);
        let (sr, si) = cdiv(zr - 50.0, zi, zr + 50.0, zi);
        let s11_db = 10.0 * (sr * sr + si * si).log10();
        rows.push((f, zr, zi, s11_db));
    }
    if let Some(path) = &zin_out {
        let mut zout = String::from("freq_hz,zin_re,zin_im,s11_db\n");
        for (f, zr, zi, s) in &rows {
            zout.push_str(&format!("{f:.0},{zr:.6},{zi:.6},{s:.4}\n"));
        }
        std::fs::write(path, zout).expect("write zin csv");
        println!("wrote {path}");
    }
    for target in [2.165e9f64, 2.300e9, 2.400e9, 2.430e9, 2.825e9] {
        let m = freqs
            .iter()
            .position(|&f| (f - target).abs() < 1.0)
            .expect("mechanism frequency on the DFT grid");
        let (_, zr, zi, s) = rows[m];
        println!(
            "# Zin({:.3} GHz) = {:.4} {:+.4}j ohm   S11 = {:.2} dB",
            target / 1e9,
            zr,
            zi,
            s
        );
    }
}
