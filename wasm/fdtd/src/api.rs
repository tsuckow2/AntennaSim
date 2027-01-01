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
//!            model_ir?: ModelIR, port_id?: string,
//!            cell_size_m?: number,
//!            far_field?: { frequency_mhz?: number },
//!            f_start_mhz, f_stop_mhz, n_freq, steps, cfl? }
//! response { engine: "fdtd-wasm" | "fdtd-webgpu",
//!            points: [{ frequency_mhz, impedance_real_ohms,
//!                       impedance_imag_ohms, s11_db }],
//!            resonant_frequency_mhz, rin_ohms, s11min_db,
//!            bandwidth_mhz, tail_ratio, cells, steps, dt_s,
//!            reference_impedance_ohms, far_field? }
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
    build_patch_blend_post, patch_grid, patch_spec, PatchShape, PatchSpec,
    DEFAULT_BLEND_MODE, Z_HI, Z_LO,
};
use crate::material::Materials;
use crate::model_ir::{derive, ModelIr};
use crate::ntff::{Ntff, NtffBox};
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

/// One FDTD run request. Exactly one of `preset` / `patch` /
/// `model_ir` must be present.
#[derive(Clone, Debug, Deserialize)]
pub struct Request {
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub patch: Option<PatchRequest>,
    /// Parametric-builder ModelIR (see [`crate::model_ir`]).
    #[serde(default)]
    pub model_ir: Option<ModelIr>,
    /// Driven port id within `model_ir` (single-port models only).
    #[serde(default)]
    pub port_id: Option<String>,
    /// Target fine cell size for `model_ir` derivation; omitted =
    /// auto-derive from wavelength/geometry.
    #[serde(default)]
    pub cell_size_m: Option<f64>,
    /// Derived-grid cell cap (device-aware, set by the host);
    /// omitted = 16M default in model_ir.
    #[serde(default)]
    pub max_cells: Option<u64>,
    /// Far-field (NTFF) pattern request; omitted = no pattern.
    #[serde(default)]
    pub far_field: Option<FarFieldRequest>,
    pub f_start_mhz: f64,
    pub f_stop_mhz: f64,
    pub n_freq: usize,
    pub steps: usize,
    #[serde(default)]
    pub cfl: Option<f64>,
}

/// Far-field pattern request (slice 6): Huygens-box NTFF phasors
/// accumulated during stepping at one frequency (default: band
/// centre), evaluated on a 5° θ/φ grid in the final response.
/// Provisional snapshots omit the pattern (evaluation is
/// O(samples × directions), far too costly at snapshot cadence).
#[derive(Clone, Debug, Deserialize)]
pub struct FarFieldRequest {
    #[serde(default)]
    pub frequency_mhz: Option<f64>,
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
    /// Port/source resistance the S11 values are referenced to
    /// (50 Ω for preset/patch, the ModelIR port impedance otherwise).
    pub reference_impedance_ohms: f64,
    /// Far-field pattern, when requested and the run is complete
    /// (`steps == total`); `None` on provisional snapshots and when
    /// not requested. `available: false` carries the reason (box
    /// would cut material, non-positive accepted/radiated power on
    /// a short record, …) instead of failing the whole run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub far_field: Option<FarField>,
}

/// NTFF far-field result at one frequency. Gain is IEEE gain
/// (4πU/P_acc, P_acc = ½·Re{V·I*} at the port); directivity is
/// 4πU/P_rad with P_rad the sphere integral. `box_flux_w` is the
/// independent Huygens-box Poynting flux and `flux_ratio` =
/// box_flux/P_rad is the NTFF self-check (≈1 when the box and
/// record are sound; the 2026-10-17 Snyder run read ≈0.86 with a
/// box that cut through the substrate — this API refuses such
/// boxes, see `derive_ntff_box`).
#[derive(Clone, Debug, Serialize)]
pub struct FarField {
    pub available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// Set when the pattern is reported but its self-checks say
    /// not to trust the absolute gain (flux ratio far from 1,
    /// efficiency above 1 — typically a too-short record).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
    pub frequency_mhz: f64,
    /// Polar angles, degrees, 0..=180 step 5 (37 values).
    pub theta_deg: Vec<f64>,
    /// Azimuth angles, degrees, 0..<360 step 5 (72 values).
    pub phi_deg: Vec<f64>,
    /// Gain dBi on the [theta][phi] grid (empty when unavailable).
    pub gain_dbi: Vec<Vec<f64>>,
    /// Directivity dBi on the [theta][phi] grid.
    pub directivity_dbi: Vec<Vec<f64>>,
    pub max_gain_dbi: Option<f64>,
    pub max_gain_theta_deg: Option<f64>,
    pub max_gain_phi_deg: Option<f64>,
    pub max_directivity_dbi: Option<f64>,
    pub radiated_power_w: Option<f64>,
    pub accepted_power_w: Option<f64>,
    /// P_rad / P_acc (can exceed 1 on a short/biased record; the
    /// flux ratio says how much to trust it).
    pub radiation_efficiency: Option<f64>,
    pub box_flux_w: Option<f64>,
    pub flux_ratio: Option<f64>,
    /// Huygens-box surface samples accumulated.
    pub ntff_samples: usize,
}

impl FarField {
    fn unavailable(frequency_mhz: f64, message: String, ntff_samples: usize) -> Self {
        Self {
            available: false,
            message: Some(message),
            warning: None,
            frequency_mhz,
            theta_deg: Vec::new(),
            phi_deg: Vec::new(),
            gain_dbi: Vec::new(),
            directivity_dbi: Vec::new(),
            max_gain_dbi: None,
            max_gain_theta_deg: None,
            max_gain_phi_deg: None,
            max_directivity_dbi: None,
            radiated_power_w: None,
            accepted_power_w: None,
            radiation_efficiency: None,
            box_flux_w: None,
            flux_ratio: None,
            ntff_samples,
        }
    }
}

/// A built FDTD run, stepped in chunks by the host.
pub struct Session {
    sim: Fdtd,
    total_steps: usize,
    freqs_mhz: Vec<f64>,
    cells: u64,
    dt_s: f64,
    /// Engine label reported by [`Session::finish`]: `"fdtd-wasm"`
    /// for the CPU stepper, `"fdtd-webgpu"` once a GPU-produced
    /// probe record has been imported via
    /// [`Session::import_probe`].
    engine: &'static str,
    /// NTFF accumulator when `far_field` was requested and a sound
    /// Huygens box exists; `ntff_error` carries the reason when it
    /// was requested but no sound box exists.
    ntff: Option<Ntff>,
    ntff_error: Option<String>,
    ntff_freq_mhz: Option<f64>,
    /// Packed GPU gather table (see `Ntff::gpu_table`), built once
    /// at construction so the descriptor can point into it.
    ntff_table: Vec<u32>,
}

impl Session {
    /// Validate `req` and build the grid/materials/source. This is
    /// the expensive setup step (grid + voxelization); stepping is
    /// separate so the host can report progress.
    pub fn new(req: &Request) -> Result<Session, String> {
        validate_request(req)?;
        let cfl = req.cfl.unwrap_or(DEFAULT_CFL);
        let f_centre_mhz = 0.5 * (req.f_start_mhz + req.f_stop_mhz);

        let n_sources = req.preset.is_some() as usize
            + req.patch.is_some() as usize
            + req.model_ir.is_some() as usize;
        if n_sources != 1 {
            return Err(
                "request must give exactly one of preset / patch / model_ir".into(),
            );
        }
        // (grid, materials, feed, port_span, rs, dt)
        let (grid, mat, feed, port_span, rs, dt) = if let Some(model) = &req.model_ir {
            let d = derive(
                model,
                req.port_id.as_deref(),
                req.cell_size_m,
                f_centre_mhz * 1e6,
                req.f_stop_mhz * 1e6,
                cfl,
                req.max_cells,
            )?;
            (d.grid, d.mat, d.feed, d.port_span, d.rs, d.dt)
        } else {
            // Far-field runs widen the xy domain margin: the frozen
            // 7.2 mm margin puts the substrate/ground edge ~7 cells
            // from the domain boundary, inside the 12-cell CPML, so
            // no Huygens box inside the CPML can enclose the
            // material — a box cutting the substrate is exactly the
            // ~14% flux shortfall measured 2026-10-17. 20 coarse
            // cells of margin puts the material edge ~20 cells in,
            // clear of the box face at 13. Zin on a far-field run
            // therefore comes from a slightly larger domain than
            // the frozen preset grid (cells count in the result
            // says so); without far_field the grid is untouched.
            let domain_margin = |d_coarse: f32| {
                if req.far_field.is_some() {
                    (20.0 * d_coarse).max(DOMAIN_MARGIN_M)
                } else {
                    DOMAIN_MARGIN_M
                }
            };
            let (spec, grid) = match (&req.preset, &req.patch) {
                (Some(name), None) => {
                    if !PRESET_NAMES.contains(&name.as_str()) {
                        return Err(format!(
                            "unknown preset {name:?} (known: {})",
                            PRESET_NAMES.join(", ")
                        ));
                    }
                    let spec = patch_spec(name);
                    let (n_sub, d_fine, d_coarse, margin, keepout_half) = spec.mesh();
                    let m = domain_margin(d_coarse);
                    let grid = patch_grid(
                        &spec,
                        n_sub,
                        d_fine,
                        d_coarse,
                        margin,
                        keepout_half,
                        spec.sub_hx + m,
                        spec.sub_hy + m,
                        Z_LO,
                        Z_HI,
                    );
                    (spec, grid)
                }
                (None, Some(p)) => {
                    let spec = custom_spec(p, f_centre_mhz)?;
                    // Default mesh ladder: PatchSpec::mesh() falls
                    // through to (24, 0.25 mm, 1.0 mm, 10 mm, 2.0 mm)
                    // for the "custom" name.
                    let (n_sub, d_fine, d_coarse, margin, keepout_half) = spec.mesh();
                    let m = domain_margin(d_coarse);
                    let grid = patch_grid(
                        &spec,
                        n_sub,
                        d_fine,
                        d_coarse,
                        margin,
                        keepout_half,
                        spec.sub_hx + m,
                        spec.sub_hy + m,
                        Z_LO,
                        Z_HI,
                    );
                    (spec, grid)
                }
                _ => unreachable!("exactly one source checked above"),
            };
            let dt = grid.courant_dt(cfl as f32);
            let mut mat = Materials::vacuum(grid.nx, grid.ny, grid.nz, dt);
            let (feed, _wire) =
                build_patch_blend_post(&grid, &mut mat, dt, &spec, DEFAULT_BLEND_MODE, 1);
            (grid, mat, feed, 1, 50.0, dt)
        };

        let cells = grid.nx as u64 * grid.ny as u64 * grid.nz as u64;
        let cpml = Cpml::new(&grid, 12, dt);
        let source = GaussianSource::new((f_centre_mhz * 1e6) as f32, 1.0);
        let rsource = ResistiveSource { rs: rs as f32 };

        let freqs_mhz: Vec<f64> = (0..req.n_freq)
            .map(|m| {
                req.f_start_mhz
                    + (req.f_stop_mhz - req.f_start_mhz) * m as f64 / (req.n_freq - 1) as f64
            })
            .collect();
        let freqs_hz: Vec<f64> = freqs_mhz.iter().map(|f| f * 1e6).collect();
        let probe = DftProbe::new(freqs_hz, dt);

        // Far-field NTFF (slice 6): derive the Huygens box from the
        // material bounding box BEFORE the grid/materials move into
        // the solver. A box that would cut material is refused
        // (reported unavailable in the result, run proceeds).
        let (ntff, ntff_error, ntff_freq_mhz, ntff_table) = match &req.far_field {
            None => (None, None, None, Vec::new()),
            Some(ff) => {
                let f_mhz = ff.frequency_mhz.unwrap_or(f_centre_mhz);
                match derive_ntff_box(&grid, &mat) {
                    Ok(bx) => {
                        let ntff = Ntff::new(&grid, bx, (0.0, 0.0, 0.0), vec![f_mhz * 1e6], dt);
                        let table = ntff.gpu_table();
                        (Some(ntff), None, Some(f_mhz), table)
                    }
                    Err(e) => (None, Some(e), Some(f_mhz), Vec::new()),
                }
            }
        };

        let mut sim = Fdtd::new(grid, mat, cpml, dt, feed, source, rsource, probe, None);
        sim.port_span = port_span;
        Ok(Session {
            sim,
            total_steps: req.steps,
            freqs_mhz,
            cells,
            dt_s: dt as f64,
            engine: "fdtd-wasm",
            ntff,
            ntff_error,
            ntff_freq_mhz,
            ntff_table,
        })
    }

    /// Run up to `n` more steps (clamped at the requested total).
    /// Returns `(done, total)`.
    pub fn step_chunk(&mut self, n: usize) -> (usize, usize) {
        let done = self.sim.steps_done();
        let run = n.min(self.total_steps.saturating_sub(done));
        if let Some(ntff) = &mut self.ntff {
            // NTFF phasors accumulate every step (E at its time
            // level, H phased at t − dt/2 inside `accumulate`).
            let dt = self.dt_s;
            for s in 0..run {
                self.sim.step();
                ntff.accumulate(&self.sim.grid, (done + s + 1) as f64 * dt);
            }
        } else {
            self.sim.run(run);
        }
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

    /// JSON grid preview for the mesh view: dims, cell count, and
    /// the graded axis boundary arrays (metres, absolute IR
    /// coordinates) so the host can draw the actual Yee grid lines
    /// without re-deriving the mesh in TypeScript.
    pub fn grid_preview_json(&self) -> String {
        let g = &self.sim.grid;
        serde_json::json!({
            "nx": g.nx, "ny": g.ny, "nz": g.nz,
            "cells": self.cells,
            "dt_s": self.dt_s,
            "xb": g.xb, "yb": g.yb, "zb": g.zb,
        })
        .to_string()
    }

    /// Import a probe record produced outside the CPU stepper (the
    /// WebGPU driver): `record` is `n` interleaved samples of
    /// `stride` f32 channels each, channel 0 = terminal voltage,
    /// channel 1 = terminal current, any further channels ignored
    /// (the GPU record is 4-wide). Replaces the probe series, sets
    /// the step clock to `n`, and labels the session
    /// `"fdtd-webgpu"` for [`Session::finish`]. Returns `n`.
    pub fn import_probe(&mut self, record: &[f32], stride: usize) -> Result<usize, String> {
        if stride < 2 {
            return Err(format!(
                "import_probe: stride must be >= 2 (v, i channels), got {stride}"
            ));
        }
        if record.len() % stride != 0 {
            return Err(format!(
                "import_probe: record length {} is not a multiple of stride {stride}",
                record.len()
            ));
        }
        let n = record.len() / stride;
        if n > self.total_steps {
            return Err(format!(
                "import_probe: {n} samples exceeds the requested {} steps",
                self.total_steps
            ));
        }
        let mut v = Vec::with_capacity(n);
        let mut i = Vec::with_capacity(n);
        for sample in record.chunks_exact(stride) {
            v.push(sample[0]);
            i.push(sample[1]);
        }
        self.sim.probe.import_series(v, i);
        self.sim.restore_clock(n);
        self.engine = "fdtd-webgpu";
        Ok(n)
    }

    /// Import NTFF accumulator state produced by the WebGPU
    /// accumulate kernel: `data` is the kernel's struct-of-arrays
    /// layout — 8 planes of `samples` f32 (components
    /// [E_a, E_b, H_a, H_b] × re/im raw DFT sums, plane-major) for
    /// `n_steps` accumulated steps. Deinterleaved on import into
    /// the same state `Ntff::export_state` produces. Replaces any
    /// CPU-accumulated state (the GPU path never steps the CPU
    /// session). Returns the sample count.
    pub fn import_ntff(&mut self, data: &[f32], n_steps: usize) -> Result<usize, String> {
        let ntff = self
            .ntff
            .as_mut()
            .ok_or("import_ntff: session has no NTFF accumulator (far_field not requested or box unavailable)")?;
        let expect = ntff.n_samples() * 8;
        if data.len() != expect {
            return Err(format!(
                "import_ntff: {} f32 values, expected {expect} ({} samples × 4 comps × re/im)",
                data.len(),
                ntff.n_samples()
            ));
        }
        if n_steps > self.total_steps {
            return Err(format!(
                "import_ntff: {n_steps} steps exceeds the requested {} steps",
                self.total_steps
            ));
        }
        ntff.import_state_soa(n_steps, data);
        Ok(ntff.n_samples())
    }

    /// JSON descriptor for the WebGPU driver (slice 3): everything
    /// the host needs to upload this session's initial state into
    /// GPU buffers and dispatch the extracted WGSL kernels —
    /// grid dims, the 32-word `GpuParams` uniform as u32 bit
    /// patterns (mirroring `gpu.rs`'s `try_new` fill), the six
    /// CPML faces with their coeff/psi word bases, and one entry
    /// per source array in WASM linear memory (`ptr`/`len` in
    /// elements; coeff/psi entries carry `offset_words` into the
    /// packed GPU coeff/psi buffers, packed per face as
    /// `[b_e|a_e|b_h|a_h|kinv]` / `[psi_a|psi_b|psi_c|psi_d]`
    /// exactly as `gpu.rs` packs them). Field and psi entries are
    /// `zero_initial` (the host may zero-fill instead of copying);
    /// that is only sound before any stepping, so a stepped
    /// session is an error, as are the solver configurations the
    /// WGSL kernels do not implement (ADE/M-PML/tangential CPML,
    /// thin wire, prescribed source tables) and a feed on the
    /// domain edge (the tight-loop indices would underflow).
    pub fn gpu_descriptor_json(&self) -> Result<String, String> {
        let sim = &self.sim;
        if sim.steps_done() != 0 {
            return Err(format!(
                "gpu descriptor: session already stepped ({} of {} steps done); \
                 describe a fresh session",
                sim.steps_done(),
                self.total_steps
            ));
        }
        if sim.cpml.ade_enabled() {
            return Err(
                "gpu descriptor: ADE CPML form is not supported by the WebGPU kernels".into(),
            );
        }
        let (mpml_ratio, mpml_ratio_z) = sim.cpml.mpml_ratios();
        if mpml_ratio != 0.0 || mpml_ratio_z != 0.0 {
            return Err(format!(
                "gpu descriptor: M-PML ratios ({mpml_ratio}, {mpml_ratio_z}) are not \
                 supported by the WebGPU kernels"
            ));
        }
        if sim.cpml.tangential_ratio() != 0.0 {
            return Err(format!(
                "gpu descriptor: tangential CPML ratio {} is not supported by the \
                 WebGPU kernels",
                sim.cpml.tangential_ratio()
            ));
        }
        if sim.thin_wire.is_some() {
            return Err("gpu descriptor: thin wire is not supported by the WebGPU driver".into());
        }
        if sim.vs_table.is_some() {
            return Err(
                "gpu descriptor: prescribed vs_table is not supported by the WebGPU kernels".into(),
            );
        }
        if sim.i_table.is_some() {
            return Err(
                "gpu descriptor: prescribed i_table is not supported by the WebGPU kernels".into(),
            );
        }
        let feed = &sim.feed;
        if feed.src_i < 1 || feed.src_j < 1 {
            return Err(format!(
                "gpu descriptor: feed cell ({}, {}) is on the domain edge; the \
                 tight-loop indices need src_i, src_j >= 1",
                feed.src_i, feed.src_j
            ));
        }

        let g = &sim.grid;
        let (nx, ny, nz) = (g.nx, g.ny, g.nz);
        let dt = sim.dt;
        // Same formula as gpu.rs try_new.
        let mu0 = 4.0e-7 * std::f32::consts::PI;
        let (src_v0, src_t0, src_tau) = sim.source.params();
        let params_words: [u32; 32] = [
            nx as u32,
            ny as u32,
            nz as u32,
            sim.hard_source as u32,
            g.dxc[0].to_bits(),
            g.dyc[0].to_bits(),
            g.dzc[0].to_bits(),
            dt.to_bits(),
            (dt / mu0).to_bits(),
            (1.0 / g.dxc[0]).to_bits(),
            (1.0 / g.dyc[0]).to_bits(),
            (1.0 / g.dzc[0]).to_bits(),
            sim.rsource.rs.to_bits(),
            g.ez_idx(feed.src_i, feed.src_j, feed.src_k) as u32,
            0, // has_wire (gated above)
            sim.port_span.max(1) as u32,
            g.hx_idx(feed.src_i, feed.src_j - 1, feed.src_k) as u32,
            g.hx_idx(feed.src_i, feed.src_j, feed.src_k) as u32,
            g.hy_idx(feed.src_i - 1, feed.src_j, feed.src_k) as u32,
            g.hy_idx(feed.src_i, feed.src_j, feed.src_k) as u32,
            0,                // wire_ez_base
            (nx * ny) as u32, // wire_ez_stride
            0,                // wire_nseg
            0,                // wire_nnodes
            0,                // wire_top_pec
            0.0f32.to_bits(), // wire_dt_over_l
            1.0f32.to_bits(), // wire_cap
            0.0f32.to_bits(), // wire_deposit
            src_v0.to_bits(),
            src_t0.to_bits(),
            src_tau.to_bits(),
            0, // wire_feed
        ];

        let face_refs = sim.cpml.face_refs();
        let mut faces = Vec::with_capacity(face_refs.len());
        let mut coeff_buffers = Vec::with_capacity(face_refs.len() * 5);
        let mut psi_buffers = Vec::with_capacity(face_refs.len() * 4);
        let (mut coeff_base, mut psi_base) = (0usize, 0usize);
        for f in &face_refs {
            faces.push(GpuFace {
                axis: f.axis,
                lo: f.lo,
                npml: f.npml,
                n1: f.n1,
                n2: f.n2,
                psi_base,
                coeff_base,
            });
            for (part, coeff) in [f.b_e, f.a_e, f.b_h, f.a_h, f.kinv].into_iter().enumerate() {
                coeff_buffers.push(gpu_buffer(
                    "coeff",
                    coeff,
                    "f32",
                    coeff_base + part * f.npml,
                    false,
                ));
            }
            for (part, psi) in [f.psi_a, f.psi_b, f.psi_c, f.psi_d].into_iter().enumerate() {
                psi_buffers.push(gpu_buffer(
                    "psi",
                    psi,
                    "f32",
                    psi_base + part * f.npml * f.n1 * f.n2,
                    true,
                ));
            }
            coeff_base += 5 * f.npml;
            psi_base += 4 * f.npml * f.n1 * f.n2;
        }

        let mut buffers = Vec::with_capacity(78);
        for (name, field) in [
            ("ex", &g.ex),
            ("ey", &g.ey),
            ("ez", &g.ez),
            ("hx", &g.hx),
            ("hy", &g.hy),
            ("hz", &g.hz),
        ] {
            buffers.push(gpu_buffer(name, field, "f32", 0, true));
        }
        for (name, coeff) in [
            ("ca_x", &sim.mat.ca_x),
            ("ca_y", &sim.mat.ca_y),
            ("ca_z", &sim.mat.ca_z),
            ("cb_x", &sim.mat.cb_x),
            ("cb_y", &sim.mat.cb_y),
            ("cb_z", &sim.mat.cb_z),
        ] {
            buffers.push(gpu_buffer(name, coeff, "f32", 0, false));
        }
        for (name, pec) in [
            ("pec_x", &sim.mat.pec_x),
            ("pec_y", &sim.mat.pec_y),
            ("pec_z", &sim.mat.pec_z),
        ] {
            buffers.push(gpu_buffer(name, pec, "u8", 0, false));
        }
        buffers.extend(coeff_buffers);
        buffers.extend(psi_buffers);
        // NTFF (slice 6): gather table uploaded, accumulator
        // zero-initial. Both buffers are always declared in the
        // WGSL; without far_field they are 1-element dummies and
        // the ntff_accumulate entry is never dispatched.
        if self.ntff.is_some() {
            buffers.push(gpu_buffer("ntff_table", &self.ntff_table, "u32", 0, false));
            buffers.push(GpuBuffer {
                name: "ntff_acc",
                ptr: 0,
                len: self.ntff.as_ref().map_or(1, |n| n.n_samples() * 8),
                elem: "f32",
                offset_words: 0,
                zero_initial: true,
            });
        }
        for (name, graded) in [
            ("dzc", &g.dzc),
            ("idzc", &g.idzc),
            ("idzn", &g.idzn),
            ("dxc", &g.dxc),
            ("idxc", &g.idxc),
            ("idxn", &g.idxn),
            ("dyc", &g.dyc),
            ("idyc", &g.idyc),
            ("idyn", &g.idyn),
        ] {
            buffers.push(gpu_buffer(name, graded, "f32", 0, false));
        }

        let ntff = self.ntff.as_ref().map(|n| GpuNtff {
            samples: n.n_samples(),
            frequency_hz: n.freqs()[0],
            // Phase increment per step, ω·dt; the kernel rotates by
            // step count from the on-GPU state counter.
            omega_dt: 2.0 * std::f64::consts::PI * n.freqs()[0] * self.dt_s,
        });
        let descriptor = GpuDescriptor {
            version: 1,
            nx,
            ny,
            nz,
            total_steps: self.total_steps,
            dt_s: self.dt_s,
            cells: self.cells,
            params_words,
            faces,
            buffers,
            ntff,
        };
        serde_json::to_string(&descriptor)
            .map_err(|e| format!("gpu descriptor serialization failed: {e}"))
    }

    /// DFT the recorded (V, I) series and summarize. Callable at any
    /// point (a partial run yields a partial-record response with
    /// `steps` = steps actually run); idempotent. This is also the
    /// live-snapshot path: `&self` only, it neither consumes nor
    /// perturbs the session, so a host may snapshot at chunk
    /// boundaries (provisional result, `tail_ratio` shows how far
    /// the ringdown has decayed) and keep stepping — the final
    /// response is bit-identical to an uninterrupted run's. Cost is
    /// O(n_freq · steps_done) for the DFT plus the summary scan;
    /// for the Snyder preset (61 points, 30k steps) that is ~1.8M
    /// multiply-adds, negligible next to a stepping chunk.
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
            let z0 = self.sim.rsource.rs as f64;
            let (sr, si) = cdiv(zr - z0, zi, zr + z0, zi);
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
        let far_field = self.far_field_result();
        Response {
            engine: self.engine,
            points,
            resonant_frequency_mhz: summary.resonant_frequency_mhz,
            rin_ohms: summary.rin_ohms,
            s11min_db: summary.s11min_db,
            bandwidth_mhz: summary.bandwidth_mhz,
            tail_ratio: self.sim.probe.tail_ratio() as f64,
            cells: self.cells,
            steps: self.sim.steps_done(),
            dt_s: self.dt_s,
            reference_impedance_ohms: self.sim.rsource.rs as f64,
            far_field,
        }
    }

    /// Evaluate the NTFF pattern for a completed run. `None` when
    /// far_field was not requested or the record is partial
    /// (provisional snapshot — evaluation is O(samples × 2664
    /// directions) and snapshots run at ~4/s).
    fn far_field_result(&self) -> Option<FarField> {
        let f_mhz = self.ntff_freq_mhz?;
        if self.sim.steps_done() < self.total_steps {
            return None;
        }
        if let Some(err) = &self.ntff_error {
            return Some(FarField::unavailable(f_mhz, err.clone(), 0));
        }
        let ntff = self.ntff.as_ref()?;
        let samples = ntff.n_samples();
        if ntff.steps() == 0 {
            return Some(FarField::unavailable(
                f_mhz,
                "NTFF accumulator has no steps (GPU accumulators not imported?)".into(),
                samples,
            ));
        }
        // Accepted power at the NTFF frequency from the port
        // record: raw DFT sums scaled by (2/N)², P = ½·Re{V·I*}.
        let (v, i) = self.sim.probe.series();
        let n = v.len();
        if n == 0 {
            return Some(FarField::unavailable(
                f_mhz,
                "no port record to normalize gain against".into(),
                samples,
            ));
        }
        let omega_dt = 2.0 * std::f64::consts::PI * f_mhz * 1e6 * self.dt_s;
        let (mut vr, mut vi, mut ir, mut ii) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for m in 0..n {
            // Same phase convention as DftProbe::dft: sample m
            // carries e^(−iω·m·dt) (its recurrence starts at 1).
            // P_acc = ½·Re{V·I*} is phase-convention invariant, and
            // matching DftProbe keeps this identical to computing
            // it from probe.dft() at a sweep point.
            let ph = omega_dt * m as f64;
            let (c, s) = (ph.cos(), -ph.sin());
            vr += v[m] as f64 * c;
            vi += v[m] as f64 * s;
            ir += i[m] as f64 * c;
            ii += i[m] as f64 * s;
        }
        let scale = 2.0 / n as f64;
        let p_acc = 0.5 * scale * scale * (vr * ir + vi * ii);
        if !(p_acc > 0.0) || !p_acc.is_finite() {
            return Some(FarField::unavailable(
                f_mhz,
                format!(
                    "accepted power at {f_mhz:.1} MHz is not positive ({p_acc:.3e} W); \
                     record too short or frequency outside the source spectrum"
                ),
                samples,
            ));
        }
        // 5° grid, matching the FEM pattern convention.
        let (thetas, phis, u) = ntff.far_field(0, 37, 72);
        let mut prad = 0.0f64;
        let mut umax = 0.0f64;
        let mut at = (0usize, 0usize);
        let dth = std::f64::consts::PI / 36.0;
        let dph = 2.0 * std::f64::consts::PI / 72.0;
        for ti in 0..thetas.len() {
            let wt = if ti == 0 || ti == thetas.len() - 1 { 0.5 } else { 1.0 };
            for pi in 0..phis.len() {
                let uu = u[ti * phis.len() + pi];
                prad += uu * thetas[ti].sin() * wt * dth * dph;
                if uu > umax {
                    umax = uu;
                    at = (ti, pi);
                }
            }
        }
        if !(prad > 0.0) || !prad.is_finite() || !(umax > 0.0) {
            return Some(FarField::unavailable(
                f_mhz,
                format!(
                    "radiated power is not positive ({prad:.3e} W); record too short \
                     or frequency outside the source spectrum"
                ),
                samples,
            ));
        }
        let flux = ntff.box_flux(0);
        let gain_grid = |denom: f64| -> Vec<Vec<f64>> {
            thetas
                .iter()
                .enumerate()
                .map(|(ti, _)| {
                    phis.iter()
                        .enumerate()
                        .map(|(pi, _)| {
                            let uu = u[ti * phis.len() + pi];
                            if uu > 0.0 {
                                10.0 * (4.0 * std::f64::consts::PI * uu / denom).log10()
                            } else {
                                -999.0
                            }
                        })
                        .collect()
                })
                .collect()
        };
        let dmax = 4.0 * std::f64::consts::PI * umax / prad;
        let gmax = 4.0 * std::f64::consts::PI * umax / p_acc;
        let flux_ratio = flux / prad;
        let efficiency = prad / p_acc;
        // A sound NTFF has flux_ratio ≈ 1 (dipole validation:
        // 0.959) and efficiency ≤ 1. Far outside that, the record
        // is too short or the frequency is outside the source
        // spectrum — report the pattern with the measured
        // magnitude attached, never as a clean number. (A
        // 2000-step Snyder record gives flux_ratio ≈ 37 and
        // max gain ≈ −109 dBi: fields have barely reached the box.)
        let warning = if !(0.85..=1.15).contains(&flux_ratio) || efficiency > 1.0 {
            Some(format!(
                "NTFF self-check is off (box flux / radiated power = {flux_ratio:.3}, \
                 efficiency = {efficiency:.3}); the record is probably too short \
                 for the fields to have rung down — treat absolute gain as unreliable"
            ))
        } else {
            None
        };
        Some(FarField {
            available: true,
            message: None,
            warning,
            frequency_mhz: f_mhz,
            theta_deg: thetas.iter().map(|t| t.to_degrees()).collect(),
            phi_deg: phis.iter().map(|p| p.to_degrees()).collect(),
            gain_dbi: gain_grid(p_acc),
            directivity_dbi: gain_grid(prad),
            max_gain_dbi: Some(10.0 * gmax.log10()),
            max_gain_theta_deg: Some(thetas[at.0].to_degrees()),
            max_gain_phi_deg: Some(phis[at.1].to_degrees()),
            max_directivity_dbi: Some(10.0 * dmax.log10()),
            radiated_power_w: Some(prad),
            accepted_power_w: Some(p_acc),
            radiation_efficiency: Some(efficiency),
            box_flux_w: Some(flux),
            flux_ratio: Some(flux_ratio),
            ntff_samples: samples,
        })
    }
}

/// Derive the Huygens box: the largest box inside the CPML
/// (12 cells) with one cell to spare, refused when any material
/// (dielectric or PEC) reaches it — a box cutting through the
/// substrate/ground under-reads the flux (measured ≈14% low on
/// the 2026-10-17 Snyder run) and biases gain, so it is an
/// unavailable-pattern error, never a silent approximation.
fn derive_ntff_box(
    grid: &crate::grid::YeeGrid,
    mat: &Materials,
) -> Result<NtffBox, String> {
    let bx = NtffBox {
        i0: 13,
        i1: grid.nx.saturating_sub(13),
        j0: 13,
        j1: grid.ny.saturating_sub(13),
        k0: 13,
        k1: grid.nz.saturating_sub(13),
    };
    if bx.i1 <= bx.i0 + 2 || bx.j1 <= bx.j0 + 2 || bx.k1 <= bx.k0 + 2 {
        return Err(format!(
            "grid {}×{}×{} is too small for a Huygens box inside the CPML",
            grid.nx, grid.ny, grid.nz
        ));
    }
    // Material bounding box over the three E components. A sample
    // is material when PEC-masked or its Ca/Cb differ from vacuum.
    // Vacuum Cb = dt/eps0 is the largest Cb in each array
    // (dielectric scales it down by ~1/eps_r, loss further), and
    // Ca != 1 marks lossy dielectric; PEC is its own mask.
    let comps: [(&[f32], &[f32], &[u8]); 3] = [
        (&mat.ca_x, &mat.cb_x, &mat.pec_x),
        (&mat.ca_y, &mat.cb_y, &mat.pec_y),
        (&mat.ca_z, &mat.cb_z, &mat.pec_z),
    ];
    // Index layouts (grid.rs): i fastest, then j, then k, for all
    // three components; dims are the per-component array extents.
    let dims = [
        (grid.nx + 1, grid.ny, grid.nz),
        (grid.nx, grid.ny + 1, grid.nz),
        (grid.nx, grid.ny, grid.nz + 1),
    ];
    let mut lo = [usize::MAX; 3];
    let mut hi = [0usize; 3];
    let mut any = false;
    for (c, (ca, cb, pec)) in comps.iter().enumerate() {
        let cb_vac = cb.iter().fold(0.0f32, |a, &b| a.max(b));
        let (d0, d1, _d2) = dims[c];
        for (idx, ((&ca_v, &cb_v), &pec_v)) in ca.iter().zip(cb.iter()).zip(pec.iter()).enumerate() {
            if pec_v == 0 && ca_v == 1.0 && cb_v == cb_vac {
                continue;
            }
            any = true;
            let i = idx % d0;
            let j = (idx / d0) % d1;
            let k = idx / (d0 * d1);
            // Component axes are already (x, y, z) in array order
            // for all three comps (see grid.rs layout).
            for (axis, v) in [i, j, k].into_iter().enumerate() {
                lo[axis] = lo[axis].min(v);
                hi[axis] = hi[axis].max(v);
            }
        }
    }
    if !any {
        return Err("no material in the grid; nothing to enclose".into());
    }
    // The box faces must clear the material by at least one cell.
    let clear = lo[0] > bx.i0 && hi[0] < bx.i1 && lo[1] > bx.j0 && hi[1] < bx.j1 && lo[2] > bx.k0 && hi[2] < bx.k1;
    if !clear {
        return Err(format!(
            "material bounding box x {}..={}, y {}..={}, z {}..={} reaches the \
             Huygens box (x {}..{}, y {}..{}, z {}..{}) inside the CPML; \
             a box cutting material biases gain, so no pattern is reported — \
             increase the domain padding",
            lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], bx.i0, bx.i1, bx.j0, bx.j1, bx.k0, bx.k1
        ));
    }
    Ok(bx)
}

/// WebGPU driver descriptor (see [`Session::gpu_descriptor_json`]).
#[derive(Serialize)]
struct GpuDescriptor {
    version: u32,
    nx: usize,
    ny: usize,
    nz: usize,
    total_steps: usize,
    dt_s: f64,
    cells: u64,
    params_words: [u32; 32],
    faces: Vec<GpuFace>,
    buffers: Vec<GpuBuffer>,
    /// NTFF accumulate parameters, present only when far_field was
    /// requested and a sound box exists.
    #[serde(skip_serializing_if = "Option::is_none")]
    ntff: Option<GpuNtff>,
}

/// WebGPU NTFF accumulate parameters (slice 6).
#[derive(Serialize)]
struct GpuNtff {
    samples: usize,
    frequency_hz: f64,
    omega_dt: f64,
}

/// One CPML face in the descriptor; `psi_base` / `coeff_base` are
/// f32-word offsets into the packed GPU psi / coeff buffers.
#[derive(Serialize)]
struct GpuFace {
    axis: u8,
    lo: bool,
    npml: usize,
    n1: usize,
    n2: usize,
    psi_base: usize,
    coeff_base: usize,
}

/// One source array in WASM linear memory: `ptr` is the element
/// pointer, `len` the element count, `elem` `"f32"` or `"u8"`.
/// `offset_words` is the destination word offset for the packed
/// coeff/psi buffers (0 for whole-buffer uploads); `zero_initial`
/// marks arrays known to be all-zero at describe time.
#[derive(Serialize)]
struct GpuBuffer {
    name: &'static str,
    ptr: usize,
    len: usize,
    elem: &'static str,
    offset_words: usize,
    zero_initial: bool,
}

fn gpu_buffer<T>(
    name: &'static str,
    data: &[T],
    elem: &'static str,
    offset_words: usize,
    zero_initial: bool,
) -> GpuBuffer {
    GpuBuffer {
        name,
        ptr: data.as_ptr() as usize,
        len: data.len(),
        elem,
        offset_words,
        zero_initial,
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
    if let Some(ff) = &req.far_field {
        if let Some(f) = ff.frequency_mhz {
            finite("far_field.frequency_mhz", f)?;
            if f < req.f_start_mhz || f > req.f_stop_mhz {
                return Err(format!(
                    "far_field.frequency_mhz ({f}) must lie in the sweep band {}..={}",
                    req.f_start_mhz, req.f_stop_mhz
                ));
            }
        }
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
            model_ir: None,
            port_id: None,
            cell_size_m: None,
            max_cells: None,
            f_start_mhz: 1800.0,
            f_stop_mhz: 3000.0,
            n_freq: 13,
            steps,
            cfl: None,
            far_field: None,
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
    fn gpu_descriptor_snyder_shape_and_gating() {
        let mut session = Session::new(&snyder_request(10)).expect("session");
        let json: serde_json::Value =
            serde_json::from_str(&session.gpu_descriptor_json().expect("descriptor"))
                .expect("json");
        assert_eq!(json["version"], 1);
        assert_eq!(json["nx"], 255);
        assert_eq!(json["ny"], 282);
        assert_eq!(json["nz"], 88);
        assert_eq!(json["total_steps"], 10);
        assert_eq!(json["cells"], 255 * 282 * 88);
        assert!((json["dt_s"].as_f64().unwrap() - session.dt_s).abs() < 1e-20);

        // Params words mirror GpuParams (gpu.rs try_new fill).
        let words: Vec<u64> = json["params_words"]
            .as_array()
            .expect("params_words")
            .iter()
            .map(|w| w.as_u64().expect("u32 word"))
            .collect();
        assert_eq!(words.len(), 32);
        assert_eq!(&words[0..4], &[255, 282, 88, 0]); // nx, ny, nz, hard_src
        assert_eq!(words[4], session.sim.grid.dxc[0].to_bits() as u64);
        assert_eq!(words[7], session.sim.dt.to_bits() as u64);
        let mu0 = 4.0e-7 * std::f32::consts::PI;
        assert_eq!(words[8], (session.sim.dt / mu0).to_bits() as u64); // ch
        assert_eq!(words[12], 50.0f32.to_bits() as u64); // rs
        let feed = &session.sim.feed;
        assert_eq!(
            words[13],
            session.sim.grid.ez_idx(feed.src_i, feed.src_j, feed.src_k) as u64
        );
        assert_eq!(words[14], 0); // has_wire
        assert_eq!(words[15], 1); // port_span
        assert_eq!(words[21], 255 * 282); // wire_ez_stride
        assert_eq!(words[26], 1.0f32.to_bits() as u64); // wire_cap
        assert!(f32::from_bits(words[30] as u32) > 0.0); // src_tau
        assert_eq!(words[31], 0); // wire_feed

        // Six faces, xlo..zhi, with the packed coeff/psi bases.
        let faces = json["faces"].as_array().expect("faces");
        assert_eq!(faces.len(), 6);
        let expect_faces = [
            (0, true, 282, 88, 0, 0),
            (0, false, 282, 88, 1_191_168, 60),
            (1, true, 255, 88, 2_382_336, 120),
            (1, false, 255, 88, 3_459_456, 180),
            (2, true, 255, 282, 4_536_576, 240),
            (2, false, 255, 282, 7_988_256, 300),
        ];
        for (face, &(axis, lo, n1, n2, psi_base, coeff_base)) in
            faces.iter().zip(expect_faces.iter())
        {
            assert_eq!(face["axis"], axis);
            assert_eq!(face["lo"], lo);
            assert_eq!(face["npml"], 12);
            assert_eq!(face["n1"], n1);
            assert_eq!(face["n2"], n2);
            assert_eq!(face["psi_base"], psi_base);
            assert_eq!(face["coeff_base"], coeff_base);
        }

        // Buffers: 6 fields + 6 ca/cb + 3 pec + 30 coeff + 24 psi
        // + 9 graded, in contract order.
        let buffers = json["buffers"].as_array().expect("buffers");
        assert_eq!(buffers.len(), 78);
        let names: Vec<&str> = buffers
            .iter()
            .map(|b| b["name"].as_str().expect("name"))
            .collect();
        assert_eq!(
            &names[0..15],
            &[
                "ex", "ey", "ez", "hx", "hy", "hz", "ca_x", "ca_y", "ca_z", "cb_x", "cb_y", "cb_z",
                "pec_x", "pec_y", "pec_z"
            ]
        );
        assert!(names[15..45].iter().all(|&n| n == "coeff"));
        assert!(names[45..69].iter().all(|&n| n == "psi"));
        assert_eq!(
            &names[69..78],
            &["dzc", "idzc", "idzn", "dxc", "idxc", "idxn", "dyc", "idyc", "idyn"]
        );
        fn buf<'a>(buffers: &'a [serde_json::Value], name: &str) -> &'a serde_json::Value {
            buffers
                .iter()
                .find(|b| b["name"] == name)
                .unwrap_or_else(|| panic!("no buffer {name}"))
        }
        assert_eq!(buf(buffers, "ca_x")["len"], 6_352_896);
        assert_eq!(buf(buffers, "ex")["len"], 6_352_896);
        assert_eq!(buf(buffers, "pec_z")["len"], 6_399_990);
        assert_eq!(buf(buffers, "pec_z")["elem"], "u8");
        assert_eq!(buf(buffers, "ez")["len"], 6_399_990);
        for (name, len) in [
            ("dzc", 88),
            ("idzc", 88),
            ("idzn", 89),
            ("dxc", 255),
            ("idxc", 255),
            ("idxn", 256),
            ("dyc", 282),
            ("idyc", 282),
            ("idyn", 283),
        ] {
            assert_eq!(buf(buffers, name)["len"], len, "{name}");
            assert_eq!(buf(buffers, name)["elem"], "f32", "{name}");
            assert_eq!(buf(buffers, name)["zero_initial"], false, "{name}");
            assert_eq!(buf(buffers, name)["offset_words"], 0, "{name}");
        }
        // Pointers are the live arrays' element pointers.
        assert_eq!(
            buf(buffers, "ex")["ptr"].as_u64().unwrap(),
            session.sim.grid.ex.as_ptr() as u64
        );
        assert_eq!(
            buf(buffers, "pec_z")["ptr"].as_u64().unwrap(),
            session.sim.mat.pec_z.as_ptr() as u64
        );
        let face_refs = session.sim.cpml.face_refs();
        assert_eq!(
            buffers[15]["ptr"].as_u64().unwrap(),
            face_refs[0].b_e.as_ptr() as u64
        );
        assert_eq!(
            buffers[45]["ptr"].as_u64().unwrap(),
            face_refs[0].psi_a.as_ptr() as u64
        );
        // zero_initial only on fields and psi.
        for (idx, b) in buffers.iter().enumerate() {
            let expect_zero = idx < 6 || (45..69).contains(&idx);
            assert_eq!(b["zero_initial"], expect_zero, "buffer {idx} {}", b["name"]);
            if !(15..69).contains(&idx) {
                assert_eq!(b["offset_words"], 0, "buffer {idx}");
            }
            assert!(b["ptr"].as_u64().unwrap() != 0, "buffer {idx}");
        }
        // Coeff offsets run 0, 12, ..., 348 (face-major, 5×npml per
        // face); psi offsets follow each face's base + part·area.
        let coeff_offsets: Vec<u64> = buffers[15..45]
            .iter()
            .map(|b| b["offset_words"].as_u64().unwrap())
            .collect();
        assert_eq!(coeff_offsets, (0..30).map(|k| k * 12).collect::<Vec<u64>>());
        assert!(buffers[15..45].iter().all(|b| b["len"] == 12));
        let mut expect_psi_offsets = Vec::new();
        for &(base, area) in &[
            (0u64, 297_792u64),
            (1_191_168, 297_792),
            (2_382_336, 269_280),
            (3_459_456, 269_280),
            (4_536_576, 862_920),
            (7_988_256, 862_920),
        ] {
            for part in 0..4 {
                expect_psi_offsets.push(base + part * area);
            }
        }
        let psi_offsets: Vec<u64> = buffers[45..69]
            .iter()
            .map(|b| b["offset_words"].as_u64().unwrap())
            .collect();
        assert_eq!(psi_offsets, expect_psi_offsets);

        // Gating: once stepped, the zero-initial field/psi uploads
        // would be wrong, so describing is an error.
        assert_eq!(session.step_chunk(1), (1, 10));
        let err = session.gpu_descriptor_json().expect_err("stepped");
        assert!(err.contains("already stepped"), "{err}");
    }

    #[test]
    fn import_probe_matches_cpu_run() {
        // CPU-run a session, then import its (V, I) series as a
        // stride-4 GPU-style record (junk in channels 2/3) into a
        // fresh session: finish() must reproduce the CPU response
        // bit-for-bit, labelled fdtd-webgpu.
        let mut cpu = Session::new(&snyder_request(50)).expect("cpu session");
        assert_eq!(cpu.step_chunk(50), (50, 50));
        let cpu_resp = cpu.finish();
        assert_eq!(cpu_resp.engine, "fdtd-wasm");
        let (v, i) = cpu.sim.probe.series();
        assert_eq!(v.len(), 50);
        let mut record = Vec::with_capacity(50 * 4);
        for m in 0..50 {
            record.extend_from_slice(&[v[m], i[m], 999.0, -999.0]);
        }
        drop(cpu);

        let mut gpu = Session::new(&snyder_request(50)).expect("gpu session");
        assert!(gpu.import_probe(&record, 1).is_err(), "stride < 2");
        assert!(
            gpu.import_probe(&record[..record.len() - 1], 4).is_err(),
            "length not a multiple of stride"
        );
        assert!(
            gpu.import_probe(&vec![0.0f32; 51 * 2], 2).is_err(),
            "more samples than total steps"
        );
        assert_eq!(gpu.import_probe(&record, 4).expect("import"), 50);
        assert_eq!(gpu.steps_done(), 50);

        let resp = gpu.finish();
        assert_eq!(resp.engine, "fdtd-webgpu");
        assert_eq!(resp.steps, 50);
        assert_eq!(resp.points.len(), cpu_resp.points.len());
        for (a, b) in resp.points.iter().zip(cpu_resp.points.iter()) {
            assert_eq!(a.frequency_mhz.to_bits(), b.frequency_mhz.to_bits());
            assert_eq!(
                a.impedance_real_ohms.to_bits(),
                b.impedance_real_ohms.to_bits()
            );
            assert_eq!(
                a.impedance_imag_ohms.to_bits(),
                b.impedance_imag_ohms.to_bits()
            );
            assert_eq!(a.s11_db.to_bits(), b.s11_db.to_bits());
            assert!(a.impedance_real_ohms.is_finite());
            assert!(a.s11_db.is_finite());
        }
        assert_eq!(resp.s11min_db.to_bits(), cpu_resp.s11min_db.to_bits());
        assert_eq!(resp.tail_ratio.to_bits(), cpu_resp.tail_ratio.to_bits());
        assert_eq!(resp.resonant_frequency_mhz, cpu_resp.resonant_frequency_mhz);
        assert_eq!(resp.bandwidth_mhz, cpu_resp.bandwidth_mhz);
    }

    fn assert_response_bits_equal(a: &Response, b: &Response) {
        assert_eq!(a.engine, b.engine);
        assert_eq!(a.steps, b.steps);
        assert_eq!(a.cells, b.cells);
        assert_eq!(a.dt_s.to_bits(), b.dt_s.to_bits());
        assert_eq!(a.s11min_db.to_bits(), b.s11min_db.to_bits());
        assert_eq!(a.tail_ratio.to_bits(), b.tail_ratio.to_bits());
        assert_eq!(a.resonant_frequency_mhz, b.resonant_frequency_mhz);
        assert_eq!(a.rin_ohms, b.rin_ohms);
        assert_eq!(a.bandwidth_mhz, b.bandwidth_mhz);
        assert_eq!(a.points.len(), b.points.len());
        for (x, y) in a.points.iter().zip(b.points.iter()) {
            assert_eq!(x.frequency_mhz.to_bits(), y.frequency_mhz.to_bits());
            assert_eq!(
                x.impedance_real_ohms.to_bits(),
                y.impedance_real_ohms.to_bits()
            );
            assert_eq!(
                x.impedance_imag_ohms.to_bits(),
                y.impedance_imag_ohms.to_bits()
            );
            assert_eq!(x.s11_db.to_bits(), y.s11_db.to_bits());
        }
    }

    #[test]
    fn snapshot_mid_run_does_not_perturb_final() {
        // Live snapshots (finish() at chunk boundaries) must leave
        // the run untouched: the final response is bit-identical to
        // an uninterrupted run's.
        let mut snapped = Session::new(&snyder_request(60)).expect("session");
        assert_eq!(snapped.step_chunk(20), (20, 60));
        let snap20 = snapped.finish();
        assert_eq!(snap20.engine, "fdtd-wasm");
        assert_eq!(snap20.steps, 20);
        assert_eq!(snap20.points.len(), 13);
        assert!((0.0..=1.0).contains(&snap20.tail_ratio));
        for p in &snap20.points {
            assert!(p.impedance_real_ohms.is_finite());
            assert!(p.impedance_imag_ohms.is_finite());
            assert!(p.s11_db.is_finite());
        }
        // Idempotent: a second snapshot at the same point is the
        // same response bit-for-bit.
        assert_response_bits_equal(&snap20, &snapped.finish());

        assert_eq!(snapped.step_chunk(20), (40, 60));
        let snap40 = snapped.finish();
        assert_eq!(snap40.steps, 40);
        assert_eq!(snapped.step_chunk(20), (60, 60));
        let snapped_final = snapped.finish();
        assert_eq!(snapped_final.steps, 60);
        drop(snapped);

        let mut plain = Session::new(&snyder_request(60)).expect("session");
        assert_eq!(plain.step_chunk(60), (60, 60));
        assert_response_bits_equal(&snapped_final, &plain.finish());
    }

    #[test]
    fn import_partial_then_full_matches_uninterrupted() {
        // The WebGPU live-snapshot path: import a partial record,
        // snapshot, then import the full record — the final
        // response must be bit-identical to importing the full
        // record into a fresh session (the partial import is pure
        // scratch; the GPU record itself is never disturbed).
        let mut cpu = Session::new(&snyder_request(50)).expect("cpu session");
        assert_eq!(cpu.step_chunk(50), (50, 50));
        let (v, i) = cpu.sim.probe.series();
        let record: Vec<f32> = (0..50)
            .flat_map(|m| [v[m], i[m], 0.0, 0.0])
            .collect();
        drop(cpu);

        let mut gpu = Session::new(&snyder_request(50)).expect("gpu session");
        assert_eq!(gpu.import_probe(&record[..20 * 4], 4).expect("partial"), 20);
        let snap = gpu.finish();
        assert_eq!(snap.engine, "fdtd-webgpu");
        assert_eq!(snap.steps, 20);
        assert_eq!(snap.points.len(), 13);
        for p in &snap.points {
            assert!(p.impedance_real_ohms.is_finite());
            assert!(p.s11_db.is_finite());
        }
        assert_eq!(gpu.import_probe(&record, 4).expect("full"), 50);
        let snapped_final = gpu.finish();
        drop(gpu);

        let mut plain = Session::new(&snyder_request(50)).expect("gpu session");
        assert_eq!(plain.import_probe(&record, 4).expect("full"), 50);
        assert_response_bits_equal(&snapped_final, &plain.finish());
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
            model_ir: None,
            port_id: None,
            cell_size_m: None,
            max_cells: None,
            f_start_mhz: 2000.0,
            f_stop_mhz: 2800.0,
            n_freq: 5,
            steps: 3,
            cfl: None,
            far_field: None,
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

    fn far_field_request(steps: usize) -> Request {
        let mut req = snyder_request(steps);
        req.far_field = Some(FarFieldRequest { frequency_mhz: None });
        req
    }

    #[test]
    fn far_field_frequency_validation() {
        for bad in [Some(1000.0), Some(3000.1), Some(f64::NAN), Some(f64::INFINITY)] {
            let mut req = far_field_request(10);
            req.far_field = Some(FarFieldRequest { frequency_mhz: bad });
            assert!(Session::new(&req).is_err(), "freq {bad:?} must reject");
        }
        // Band edges are inside.
        for ok in [1800.0, 2400.0, 3000.0] {
            let mut req = far_field_request(10);
            req.far_field = Some(FarFieldRequest { frequency_mhz: Some(ok) });
            assert!(Session::new(&req).is_ok(), "freq {ok} must accept");
        }
    }

    #[test]
    fn far_field_provisional_none_and_tiny_final_honest() {
        let mut session = Session::new(&far_field_request(10)).expect("session");
        assert!(session.ntff.is_some(), "Snyder box must derive: {:?}", session.ntff_error);
        assert_eq!(session.ntff_freq_mhz, Some(2400.0), "band centre default");
        assert_eq!(session.step_chunk(4), (4, 10));
        // Provisional snapshot: no pattern (evaluation is final-only).
        assert!(session.finish().far_field.is_none());
        assert_eq!(session.step_chunk(6), (10, 10));
        assert_eq!(session.ntff.as_ref().unwrap().steps(), 10);
        let resp = session.finish();
        let ff = resp.far_field.expect("final far_field present");
        assert_eq!(ff.frequency_mhz, 2400.0);
        assert!(ff.ntff_samples > 0);
        if ff.available {
            assert_eq!(ff.gain_dbi.len(), 37);
            assert_eq!(ff.gain_dbi[0].len(), 72);
            assert!(ff.max_gain_dbi.unwrap().is_finite());
        } else {
            // 10 steps cannot carry energy to the box; the refusal
            // must say why rather than ship a biased pattern.
            assert!(ff.message.is_some());
            assert!(ff.gain_dbi.is_empty());
        }
        // Without far_field the response omits it entirely.
        let mut plain = Session::new(&snyder_request(10)).expect("plain");
        plain.step_chunk(10);
        assert!(plain.finish().far_field.is_none());
    }

    #[test]
    fn far_field_gpu_descriptor_carries_ntff() {
        let session = Session::new(&far_field_request(10)).expect("session");
        let json: serde_json::Value =
            serde_json::from_str(&session.gpu_descriptor_json().expect("descriptor"))
                .expect("json");
        let samples = json["ntff"]["samples"].as_u64().expect("ntff.samples") as usize;
        assert!(samples > 0);
        assert_eq!(json["ntff"]["frequency_hz"].as_f64().unwrap(), 2.4e9);
        assert!(json["ntff"]["omega_dt"].as_f64().unwrap() > 0.0);
        let buffers = json["buffers"].as_array().expect("buffers");
        let table = buffers.iter().find(|b| b["name"] == "ntff_table").expect("table");
        assert_eq!(table["len"].as_u64().unwrap() as usize, samples * 14);
        assert_eq!(table["elem"], "u32");
        let acc = buffers.iter().find(|b| b["name"] == "ntff_acc").expect("acc");
        assert_eq!(acc["len"].as_u64().unwrap() as usize, samples * 8);
        assert_eq!(acc["zero_initial"], true);

        // No far_field: no ntff block, no ntff buffers.
        let plain = Session::new(&snyder_request(10)).expect("plain");
        let json: serde_json::Value =
            serde_json::from_str(&plain.gpu_descriptor_json().expect("descriptor"))
                .expect("json");
        assert!(json.get("ntff").is_none());
        assert!(json["buffers"]
            .as_array()
            .unwrap()
            .iter()
            .all(|b| !b["name"].as_str().unwrap().starts_with("ntff")));
    }

    #[test]
    fn import_ntff_synthetic_pattern_deterministic() {
        // Deterministic pseudo-random accumulators + a synthetic
        // port record with positive accepted power: the import path
        // must produce an available, reproducible pattern. (Physics
        // validation lives in the dipole/Snyder example runs; this
        // pins the plumbing and the f32 import contract.)
        let steps = 2000usize;
        let make = || {
            let mut session = Session::new(&far_field_request(steps)).expect("session");
            let samples = session.ntff.as_ref().unwrap().n_samples();
            let mut acc = vec![0.0f32; samples * 8];
            let mut state = 0x1234_5678u32;
            for x in acc.iter_mut() {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *x = ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 1e-3;
            }
            // Port record: V and I in phase at the NTFF frequency.
            let omega_dt = 2.0 * std::f64::consts::PI * 2.4e9 * session.dt_s;
            let mut record = Vec::with_capacity(steps * 4);
            for m in 0..steps {
                let v = (omega_dt * m as f64).cos() as f32;
                record.extend_from_slice(&[v, v / 50.0, 0.0, 0.0]);
            }
            session.import_probe(&record, 4).expect("probe import");
            assert!(session.import_ntff(&acc[..acc.len() - 1], steps).is_err());
            assert!(session.import_ntff(&acc, steps + 1).is_err());
            assert_eq!(session.import_ntff(&acc, steps).expect("ntff import"), samples);
            session.finish().far_field.expect("far_field")
        };
        let a = make();
        let b = make();
        assert!(a.available, "synthetic pattern: {:?}", a.message);
        assert_eq!(a.gain_dbi.len(), 37);
        assert_eq!(a.max_gain_dbi, b.max_gain_dbi);
        assert_eq!(a.flux_ratio, b.flux_ratio);
        assert!(a.max_directivity_dbi.unwrap() >= a.max_gain_dbi.unwrap() - 40.0);
        assert!(a.radiation_efficiency.unwrap() > 0.0);

        // Import without far_field requested is an error.
        let mut plain = Session::new(&snyder_request(10)).expect("plain");
        assert!(plain.import_ntff(&[0.0; 8], 10).is_err());
    }
}
