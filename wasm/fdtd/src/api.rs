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
//!            f_start_mhz, f_stop_mhz, n_freq, steps, cfl? }
//! response { engine: "fdtd-wasm" | "fdtd-webgpu",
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
use crate::model_ir::{derive, ModelIr};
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
    /// Port/source resistance the S11 values are referenced to
    /// (50 Ω for preset/patch, the ModelIR port impedance otherwise).
    pub reference_impedance_ohms: f64,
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
            )?;
            (d.grid, d.mat, d.feed, d.port_span, d.rs, d.dt)
        } else {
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
                    // Default mesh ladder: PatchSpec::mesh() falls
                    // through to (24, 0.25 mm, 1.0 mm, 10 mm, 2.0 mm)
                    // for the "custom" name.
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

        let mut sim = Fdtd::new(grid, mat, cpml, dt, feed, source, rsource, probe, None);
        sim.port_span = port_span;
        Ok(Session {
            sim,
            total_steps: req.steps,
            freqs_mhz,
            cells,
            dt_s: dt as f64,
            engine: "fdtd-wasm",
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
        }
    }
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
