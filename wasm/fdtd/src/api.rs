//! Pure-Rust session API for the FDTD-in-UI slice: JSON-shaped
//! request/response structs plus a chunked [`Session`] the host can
//! step incrementally (progress + cancellation live in the host; the
//! raw `extern "C"` surface is in [`crate::ffi`]).
//!
//! Contract (fixed by the slice-1 brief):
//!
//! ```text
//! request  { preset?: string,
//!            patch?: { sub_hx_mm, sub_hy_mm, sub_h_mm, eps_r, tand,
//!                      patch_l_mm, patch_w_mm, probe_x_mm, probe_y_mm },
//!            f_start_mhz, f_stop_mhz, n_freq, steps, cfl? }
//! response { engine: "fdtd-wasm",
//!            points: [{ frequency_mhz, impedance_real_ohms,
//!                       impedance_imag_ohms, s11_db }],
//!            resonant_frequency_mhz, rin_ohms, s11min_db,
//!            bandwidth_mhz, tail_ratio, cells, steps, dt_s }
//!          | { error: string }
//! ```
//!
//! The `{ error }` form is produced by the FFI layer; this module
//! returns `Result<_, String>` instead. Summary fields that have no
//! answer in the sampled band (`resonant_frequency_mhz`/`rin_ohms`
//! with no reactance zero-crossing, `bandwidth_mhz` with no complete
//! −10 dB span) serialize as JSON `null`.
//!
//! Construction mirrors the production bench run: frozen patch spec
//! (or a custom rectangular patch on the default mesh ladder),
//! domain substrate half-extent + 7.2 mm per side, z ∈ [Z_LO, Z_HI],
//! blend mode [`DEFAULT_BLEND_MODE`], PEC post radius 1, CPML with
//! 12 cells, differentiated-Gaussian source peaked at band centre,
//! 50 Ω resistive (Norton) port, on-the-fly DFT of the terminal
//! (V, I) pair. Default CFL 0.2 — the bench production value
//! (`solver_core.js`: `cfl || 0.2`; on the Snyder keep-out N=24 grid
//! that gives dt = 4.102904e-14 s, pinned in `geometry.rs` tests).

use serde::{Deserialize, Serialize};

use crate::cpml::Cpml;
use crate::geometry::{
    build_patch_blend_post, patch_grid, patch_grid_default, patch_spec, PatchShape, PatchSpec,
    DEFAULT_BLEND_MODE, Z_HI, Z_LO,
};
use crate::material::Materials;
use crate::solver::Fdtd;
use crate::source::{cdiv, DftProbe, GaussianSource, ResistiveSource};

/// Bench production CFL (see module docs).
pub const DEFAULT_CFL: f64 = 0.2;

/// Frozen preset names accepted in [`Request::preset`] (the
/// `patch_spec` table; validated here because `patch_spec` panics on
/// an unknown name).
pub const PRESET_NAMES: [&str; 9] = [
    "snyder",
    "rana",
    "ansof",
    "circ",
    "parthiban",
    "patch58",
    "othman58",
    "othman58_first",
    "othman58_L1215",
];

/// Probe air-column half-width for a custom patch: the 1.3 mm square
/// pin every frozen spec uses (`PROBE_HALF` in `geometry.rs`).
const CUSTOM_PROBE_HALF_M: f32 = 0.65e-3;

/// Domain margin beyond the substrate half-extent, per side (the
/// Snyder pattern every frozen grid uses).
const DOMAIN_MARGIN_M: f32 = 7.2e-3;

/// Custom rectangular patch, all lengths in millimetres. The patch is
/// centred on the origin: `patch_l_mm` along x (resonant length),
/// `patch_w_mm` along y; the probe sits at (`probe_x_mm`,
/// `probe_y_mm`) relative to the patch centre.
#[derive(Clone, Debug, Deserialize)]
pub struct PatchRequest {
    pub sub_hx_mm: f64,
    pub sub_hy_mm: f64,
    pub sub_h_mm: f64,
    pub eps_r: f64,
    pub tand: f64,
    pub patch_l_mm: f64,
    pub patch_w_mm: f64,
    pub probe_x_mm: f64,
    pub probe_y_mm: f64,
}

/// One FDTD run request. Exactly one of `preset` / `patch` must be
/// present.
#[derive(Clone, Debug, Deserialize)]
pub struct Request {
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub patch: Option<PatchRequest>,
    pub f_start_mhz: f64,
    pub f_stop_mhz: f64,
    pub n_freq: usize,
    pub steps: usize,
    #[serde(default)]
    pub cfl: Option<f64>,
}

/// One sampled frequency point.
#[derive(Clone, Debug, Serialize)]
pub struct Point {
    pub frequency_mhz: f64,
    pub impedance_real_ohms: f64,
    pub impedance_imag_ohms: f64,
    pub s11_db: f64,
}

/// Run result. `steps` is the number of steps actually run when
/// [`Session::finish`] was called (== requested steps for a completed
/// run); `cells` is nx·ny·nz of the Yee grid.
#[derive(Clone, Debug, Serialize)]
pub struct Response {
    pub engine: &'static str,
    pub points: Vec<Point>,
    pub resonant_frequency_mhz: Option<f64>,
    pub rin_ohms: Option<f64>,
    pub s11min_db: f64,
    pub bandwidth_mhz: Option<f64>,
    pub tail_ratio: f64,
    pub cells: u64,
    pub steps: usize,
    pub dt_s: f64,
}

/// A built FDTD run, stepped in chunks by the host.
pub struct Session {
    sim: Fdtd,
    total_steps: usize,
    freqs_mhz: Vec<f64>,
    cells: u64,
    dt_s: f64,
}

impl Session {
    /// Validate `req` and build the grid/materials/source. This is
    /// the expensive setup step (grid + voxelization); stepping is
    /// separate so the host can report progress.
    pub fn new(req: &Request) -> Result<Session, String> {
        validate_request(req)?;
        let cfl = req.cfl.unwrap_or(DEFAULT_CFL);
        let f_centre_mhz = 0.5 * (req.f_start_mhz + req.f_stop_mhz);

        let (spec, grid) = match (&req.preset, &req.patch) {
            (Some(name), None) => {
                if !PRESET_NAMES.contains(&name.as_str()) {
                    return Err(format!(
                        "unknown preset {name:?} (known: {})",
                        PRESET_NAMES.join(", ")
                    ));
                }
                (patch_spec(name), patch_grid_default(name))
            }
            (None, Some(p)) => {
                let spec = custom_spec(p, f_centre_mhz)?;
                // Default mesh ladder: PatchSpec::mesh() falls through
                // to (24, 0.25 mm, 1.0 mm, 10 mm, 2.0 mm) for the
                // "custom" name.
                let (n_sub, d_fine, d_coarse, margin, keepout_half) = spec.mesh();
                let grid = patch_grid(
                    &spec,
                    n_sub,
                    d_fine,
                    d_coarse,
                    margin,
                    keepout_half,
                    spec.sub_hx + DOMAIN_MARGIN_M,
                    spec.sub_hy + DOMAIN_MARGIN_M,
                    Z_LO,
                    Z_HI,
                );
                (spec, grid)
            }
            (Some(_), Some(_)) => {
                return Err("request must give exactly one of preset / patch, not both".into())
            }
            (None, None) => return Err("request must give one of preset / patch".into()),
        };

        let cells = grid.nx as u64 * grid.ny as u64 * grid.nz as u64;
        let dt = grid.courant_dt(cfl as f32);
        let mut mat = Materials::vacuum(grid.nx, grid.ny, grid.nz, dt);
        let (feed, _wire) =
            build_patch_blend_post(&grid, &mut mat, dt, &spec, DEFAULT_BLEND_MODE, 1);
        let cpml = Cpml::new(&grid, 12, dt);
        let source = GaussianSource::new((f_centre_mhz * 1e6) as f32, 1.0);
        let rsource = ResistiveSource { rs: 50.0 };

        let freqs_mhz: Vec<f64> = (0..req.n_freq)
            .map(|m| {
                req.f_start_mhz
                    + (req.f_stop_mhz - req.f_start_mhz) * m as f64 / (req.n_freq - 1) as f64
            })
            .collect();
        let freqs_hz: Vec<f64> = freqs_mhz.iter().map(|f| f * 1e6).collect();
        let probe = DftProbe::new(freqs_hz, dt);

        let sim = Fdtd::new(grid, mat, cpml, dt, feed, source, rsource, probe, None);
        Ok(Session {
            sim,
            total_steps: req.steps,
            freqs_mhz,
            cells,
            dt_s: dt as f64,
        })
    }

    /// Run up to `n` more steps (clamped at the requested total).
    /// Returns `(done, total)`.
    pub fn step_chunk(&mut self, n: usize) -> (usize, usize) {
        let done = self.sim.steps_done();
        let run = n.min(self.total_steps.saturating_sub(done));
        self.sim.run(run);
        (self.sim.steps_done(), self.total_steps)
    }

    /// Total steps requested.
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Steps run so far.
    pub fn steps_done(&self) -> usize {
        self.sim.steps_done()
    }

    /// DFT the recorded (V, I) series and summarize. Callable at any
    /// point (a partial run yields a partial-record response with
    /// `steps` = steps actually run); idempotent.
    pub fn finish(&self) -> Response {
        let (vf, cf) = self.sim.probe.dft();
        let mut points = Vec::with_capacity(self.freqs_mhz.len());
        let mut zin = Vec::with_capacity(self.freqs_mhz.len());
        let mut s11_db = Vec::with_capacity(self.freqs_mhz.len());
        for (m, &f_mhz) in self.freqs_mhz.iter().enumerate() {
            let (zr, zi) = cdiv(vf[m].0, vf[m].1, cf[m].0, cf[m].1);
            // A zero/denormal current DFT (band edge far outside the
            // source spectrum, or a near-empty record) would make Zin
            // non-finite; JSON has no inf/nan, so report 0 Ω there
            // rather than emitting nulls inside a point.
            let (zr, zi) = if zr.is_finite() && zi.is_finite() {
                (zr, zi)
            } else {
                (0.0, 0.0)
            };
            let (sr, si) = cdiv(zr - 50.0, zi, zr + 50.0, zi);
            let mag2 = sr * sr + si * si;
            // Clamp the log: an exact match is −inf dB, a numerical
            // blow-up +inf; both are reported at the clamp bounds.
            let db = if mag2 > 0.0 && mag2.is_finite() {
                (10.0 * mag2.log10()).clamp(-300.0, 300.0)
            } else if mag2 == 0.0 {
                -300.0
            } else {
                300.0
            };
            zin.push((zr, zi));
            s11_db.push(db);
            points.push(Point {
                frequency_mhz: f_mhz,
                impedance_real_ohms: zr,
                impedance_imag_ohms: zi,
                s11_db: db,
            });
        }
        let summary = summarize(&self.freqs_mhz, &zin, &s11_db);
        Response {
            engine: "fdtd-wasm",
            points,
            resonant_frequency_mhz: summary.resonant_frequency_mhz,
            rin_ohms: summary.rin_ohms,
            s11min_db: summary.s11min_db,
            bandwidth_mhz: summary.bandwidth_mhz,
            tail_ratio: self.sim.probe.tail_ratio() as f64,
            cells: self.cells,
            steps: self.sim.steps_done(),
            dt_s: self.dt_s,
        }
    }
}

fn validate_request(req: &Request) -> Result<(), String> {
    let finite = |name: &str, v: f64| -> Result<(), String> {
        if v.is_finite() {
            Ok(())
        } else {
            Err(format!("{name} must be finite, got {v}"))
        }
    };
    finite("f_start_mhz", req.f_start_mhz)?;
    finite("f_stop_mhz", req.f_stop_mhz)?;
    if req.f_start_mhz <= 0.0 {
        return Err(format!("f_start_mhz must be > 0, got {}", req.f_start_mhz));
    }
    if req.f_stop_mhz <= req.f_start_mhz {
        return Err(format!(
            "f_stop_mhz ({}) must be > f_start_mhz ({})",
            req.f_stop_mhz, req.f_start_mhz
        ));
    }
    if req.n_freq < 2 {
        return Err(format!("n_freq must be >= 2, got {}", req.n_freq));
    }
    if req.n_freq > 100_001 {
        return Err(format!("n_freq must be <= 100001, got {}", req.n_freq));
    }
    if req.steps == 0 {
        return Err("steps must be >= 1".into());
    }
    if req.steps > u32::MAX as usize {
        return Err(format!("steps must fit u32, got {}", req.steps));
    }
    if let Some(cfl) = req.cfl {
        finite("cfl", cfl)?;
        if cfl <= 0.0 || cfl > 1.0 {
            return Err(format!("cfl must be in (0, 1], got {cfl}"));
        }
    }
    Ok(())
}

/// Build the [`PatchSpec`] for a custom rectangular patch. The
/// conductivity evaluation frequency `f_sigma` is the band centre
/// (frozen presets carry their own).
fn custom_spec(p: &PatchRequest, f_centre_mhz: f64) -> Result<PatchSpec, String> {
    let pos = |name: &str, v: f64| -> Result<f32, String> {
        if v.is_finite() && v > 0.0 {
            Ok((v * 1e-3) as f32)
        } else {
            Err(format!("patch.{name} must be finite and > 0, got {v}"))
        }
    };
    let sub_hx = pos("sub_hx_mm", p.sub_hx_mm)?;
    let sub_hy = pos("sub_hy_mm", p.sub_hy_mm)?;
    let sub_h = pos("sub_h_mm", p.sub_h_mm)?;
    let patch_l = pos("patch_l_mm", p.patch_l_mm)?;
    let patch_w = pos("patch_w_mm", p.patch_w_mm)?;
    if !p.eps_r.is_finite() || p.eps_r < 1.0 {
        return Err(format!(
            "patch.eps_r must be finite and >= 1, got {}",
            p.eps_r
        ));
    }
    if !p.tand.is_finite() || p.tand < 0.0 {
        return Err(format!(
            "patch.tand must be finite and >= 0, got {}",
            p.tand
        ));
    }
    if !p.probe_x_mm.is_finite() || !p.probe_y_mm.is_finite() {
        return Err("patch.probe_x_mm / probe_y_mm must be finite".into());
    }
    let probe_x = (p.probe_x_mm * 1e-3) as f32;
    let probe_y = (p.probe_y_mm * 1e-3) as f32;
    if patch_l / 2.0 > sub_hx || patch_w / 2.0 > sub_hy {
        return Err("patch must fit inside the substrate footprint".into());
    }
    if probe_x.abs() > patch_l / 2.0 || probe_y.abs() > patch_w / 2.0 {
        return Err("probe must lie on the patch".into());
    }
    Ok(PatchSpec {
        sub_hx,
        sub_hy,
        sub_h,
        eps_r: p.eps_r as f32,
        tand: p.tand as f32,
        f_sigma: (f_centre_mhz * 1e6) as f32,
        shape: PatchShape::Rects(vec![[
            -patch_l / 2.0,
            patch_l / 2.0,
            -patch_w / 2.0,
            patch_w / 2.0,
        ]]),
        probe_x,
        probe_y,
        probe_half: CUSTOM_PROBE_HALF_M,
        patch_lo_x: -patch_l / 2.0,
        patch_hi_x: patch_l / 2.0,
        patch_lo_y: -patch_w / 2.0,
        patch_hi_y: patch_w / 2.0,
        name: "custom",
    })
}

/// Summary scalars derived from sampled Zin(f) / S11(f).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    pub resonant_frequency_mhz: Option<f64>,
    pub rin_ohms: Option<f64>,
    pub s11min_db: f64,
    pub bandwidth_mhz: Option<f64>,
}

/// Summarize sampled points (all slices the same length, frequencies
/// ascending):
///
/// - resonance: the FIRST reactance zero-crossing, linearly
///   interpolated in frequency; `rin_ohms` is Re(Zin) interpolated
///   at the same crossing. `None` if X never crosses zero.
/// - `s11min_db`: the sampled minimum (no interpolation).
/// - `bandwidth_mhz`: direct −10 dB bandwidth — walk out from the
///   S11 minimum sample to the first −10 dB crossing on each side,
///   linearly interpolated; `None` if the minimum is above −10 dB
///   or either crossing falls outside the sampled band.
pub fn summarize(freqs_mhz: &[f64], zin: &[(f64, f64)], s11_db: &[f64]) -> Summary {
    debug_assert_eq!(freqs_mhz.len(), zin.len());
    debug_assert_eq!(freqs_mhz.len(), s11_db.len());

    let mut resonant_frequency_mhz = None;
    let mut rin_ohms = None;
    for m in 0..zin.len() {
        let x = zin[m].1;
        if x == 0.0 {
            resonant_frequency_mhz = Some(freqs_mhz[m]);
            rin_ohms = Some(zin[m].0);
            break;
        }
        if m + 1 < zin.len() {
            let x_next = zin[m + 1].1;
            if (x < 0.0 && x_next > 0.0) || (x > 0.0 && x_next < 0.0) {
                let t = x / (x - x_next);
                resonant_frequency_mhz = Some(freqs_mhz[m] + t * (freqs_mhz[m + 1] - freqs_mhz[m]));
                rin_ohms = Some(zin[m].0 + t * (zin[m + 1].0 - zin[m].0));
                break;
            }
        }
    }

    let (mut min_idx, mut s11min_db) = (0usize, f64::INFINITY);
    for (m, &db) in s11_db.iter().enumerate() {
        if db < s11min_db {
            s11min_db = db;
            min_idx = m;
        }
    }
    if s11_db.is_empty() {
        s11min_db = 0.0;
    }

    let bandwidth_mhz = if s11min_db <= -10.0 {
        let cross = |a: usize, b: usize| -> f64 {
            // s11_db[a] is on the far side of −10 (or exactly on it),
            // s11_db[b] inside; interpolate the crossing frequency.
            let (fa, fb) = (freqs_mhz[a], freqs_mhz[b]);
            let (da, db) = (s11_db[a], s11_db[b]);
            if da == db {
                return fa;
            }
            fa + (-10.0 - da) / (db - da) * (fb - fa)
        };
        let mut f_lo = None;
        let mut m = min_idx;
        while m > 0 {
            if s11_db[m - 1] >= -10.0 {
                f_lo = Some(cross(m - 1, m));
                break;
            }
            m -= 1;
        }
        let mut f_hi = None;
        let mut m = min_idx;
        while m + 1 < s11_db.len() {
            if s11_db[m + 1] >= -10.0 {
                f_hi = Some(cross(m + 1, m));
                break;
            }
            m += 1;
        }
        match (f_lo, f_hi) {
            (Some(lo), Some(hi)) => Some(hi - lo),
            _ => None,
        }
    } else {
        None
    };

    Summary {
        resonant_frequency_mhz,
        rin_ohms,
        s11min_db,
        bandwidth_mhz,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic() -> (Vec<f64>, Vec<(f64, f64)>, Vec<f64>) {
        // f = 2000..=3000 step 100. X crosses zero between 2400
        // (X=-10) and 2500 (X=+30): t = 0.25 → f0 = 2425, Rin
        // interpolates 40 → 48 at t=0.25 → 42. A second crossing
        // later (2600 X=+5, 2700 X=-5) must be ignored (first wins).
        let freqs: Vec<f64> = (0..=10).map(|m| 2000.0 + 100.0 * m as f64).collect();
        let zin = vec![
            (20.0, -80.0),
            (25.0, -60.0),
            (30.0, -40.0),
            (35.0, -25.0),
            (40.0, -10.0),
            (48.0, 30.0),
            (52.0, 5.0),
            (50.0, -5.0),
            (45.0, -20.0),
            (40.0, -35.0),
            (35.0, -50.0),
        ];
        // S11 min -20 dB at 2400. Left -10 crossing between 2200
        // (-6) and 2300 (-14): t=(−10+6)/(−14+6)=0.5 → 2250. Right
        // crossing between 2600 (-12) and 2700 (-4): from 2700 side
        // t=(−10+4)/(−12+4)=0.75 → 2700−75=2625. BW = 375.
        let s11 = vec![
            -1.0, -3.0, -6.0, -14.0, -20.0, -16.0, -12.0, -4.0, -2.0, -1.0, -0.5,
        ];
        (freqs, zin, s11)
    }

    #[test]
    fn summary_interpolates_first_crossing_and_bandwidth() {
        let (f, z, s) = synthetic();
        let sum = summarize(&f, &z, &s);
        assert_eq!(sum.resonant_frequency_mhz, Some(2425.0));
        assert_eq!(sum.rin_ohms, Some(42.0));
        assert_eq!(sum.s11min_db, -20.0);
        assert_eq!(sum.bandwidth_mhz, Some(375.0));
    }

    #[test]
    fn summary_exact_zero_and_no_crossing() {
        let f = vec![1000.0, 1100.0, 1200.0];
        let z = vec![(30.0, -5.0), (44.0, 0.0), (40.0, 5.0)];
        let s = vec![-3.0, -15.0, -3.0];
        let sum = summarize(&f, &z, &s);
        assert_eq!(sum.resonant_frequency_mhz, Some(1100.0));
        assert_eq!(sum.rin_ohms, Some(44.0));
        // -10 dB crossings: left at 1000 + 100·7/12, right symmetric
        // at 1200 − 100·7/12 → BW = 200 − 1400/12 = 83.333...
        let bw = sum.bandwidth_mhz.expect("bw");
        assert!((bw - 250.0 / 3.0).abs() < 1e-9, "bw {bw}");

        // X never crosses; S11 never reaches -10.
        let z2 = vec![(30.0, -5.0), (44.0, -1.0), (40.0, -9.0)];
        let s2 = vec![-3.0, -9.0, -3.0];
        let sum2 = summarize(&f, &z2, &s2);
        assert_eq!(sum2.resonant_frequency_mhz, None);
        assert_eq!(sum2.rin_ohms, None);
        assert_eq!(sum2.s11min_db, -9.0);
        assert_eq!(sum2.bandwidth_mhz, None);
    }

    #[test]
    fn summary_bandwidth_open_at_band_edge_is_none() {
        // Minimum below -10 but the dip runs off the right edge.
        let f = vec![1000.0, 1100.0, 1200.0];
        let z = vec![(30.0, -5.0), (44.0, 0.0), (40.0, 5.0)];
        let s = vec![-3.0, -15.0, -12.0];
        assert_eq!(summarize(&f, &z, &s).bandwidth_mhz, None);
        // Minimum at the edge sample itself.
        let s_edge = vec![-20.0, -15.0, -3.0];
        assert_eq!(summarize(&f, &z, &s_edge).bandwidth_mhz, None);
    }

    fn snyder_request(steps: usize) -> Request {
        Request {
            preset: Some("snyder".into()),
            patch: None,
            f_start_mhz: 1800.0,
            f_stop_mhz: 3000.0,
            n_freq: 13,
            steps,
            cfl: None,
        }
    }

    #[test]
    fn session_snyder_tiny_run() {
        let mut session = Session::new(&snyder_request(10)).expect("session");
        assert_eq!(session.total_steps(), 10);
        // Production keep-out N=24 grid.
        assert_eq!(session.cells, 255 * 282 * 88);
        // Default CFL 0.2 → the pinned bench dt.
        assert!(
            (session.dt_s - 4.102904e-14).abs() / 4.102904e-14 < 1e-5,
            "dt {}",
            session.dt_s
        );
        assert_eq!(session.step_chunk(4), (4, 10));
        // Overshoot clamps at the total; further chunks are no-ops.
        assert_eq!(session.step_chunk(100), (10, 10));
        assert_eq!(session.step_chunk(5), (10, 10));

        let resp = session.finish();
        assert_eq!(resp.engine, "fdtd-wasm");
        assert_eq!(resp.points.len(), 13);
        assert_eq!(resp.points[0].frequency_mhz, 1800.0);
        assert_eq!(resp.points[12].frequency_mhz, 3000.0);
        assert_eq!(resp.steps, 10);
        assert_eq!(resp.cells, 255 * 282 * 88);
        for p in &resp.points {
            assert!(p.impedance_real_ohms.is_finite());
            assert!(p.impedance_imag_ohms.is_finite());
            assert!(p.s11_db.is_finite());
        }
        // Serializes to the contract shape.
        let json = serde_json::to_value(&resp).expect("json");
        assert_eq!(json["engine"], "fdtd-wasm");
        assert!(json["points"][0]["frequency_mhz"].is_number());
        assert!(json["dt_s"].is_number());
    }

    #[test]
    fn session_rejects_bad_requests() {
        let mut req = snyder_request(10);
        req.preset = Some("nope".into());
        assert!(Session::new(&req).err().unwrap().contains("unknown preset"));

        let mut req = snyder_request(10);
        req.preset = None;
        assert!(Session::new(&req).is_err());

        let mut req = snyder_request(10);
        req.f_stop_mhz = req.f_start_mhz;
        assert!(Session::new(&req).is_err());

        let mut req = snyder_request(0);
        req.steps = 0;
        assert!(Session::new(&req).is_err());

        let mut req = snyder_request(10);
        req.cfl = Some(1.5);
        assert!(Session::new(&req).is_err());
    }

    #[test]
    fn session_custom_patch_tiny_run() {
        // Snyder dimensions as a custom patch: same mesh ladder, so
        // the grid matches the preset's cell count.
        let req = Request {
            preset: None,
            patch: Some(PatchRequest {
                sub_hx_mm: 50.8,
                sub_hy_mm: 50.8,
                sub_h_mm: 1.575,
                eps_r: 4.4,
                tand: 0.02,
                patch_l_mm: 28.2084,
                patch_w_mm: 37.5789,
                probe_x_mm: -14.1042 + 7.5658,
                probe_y_mm: 0.0,
            }),
            f_start_mhz: 2000.0,
            f_stop_mhz: 2800.0,
            n_freq: 5,
            steps: 3,
            cfl: None,
        };
        let mut session = Session::new(&req).expect("custom session");
        assert_eq!(session.step_chunk(3), (3, 3));
        let resp = session.finish();
        assert_eq!(resp.points.len(), 5);
        assert_eq!(resp.steps, 3);

        // Probe off the patch is rejected before any grid build.
        let mut bad = req.clone();
        bad.patch.as_mut().unwrap().probe_x_mm = 100.0;
        assert!(Session::new(&bad).is_err());
    }
}
