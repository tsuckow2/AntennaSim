//! Time-stepping: Yee E/H updates, CPML, PEC, resistive source, V/I sampling.
//!
//! The non-ADE H and E updates run as per-component k-slab kernels
//! (`hx_slab` … `ez_slab`): on native targets each component's slabs
//! are distributed over rayon (`par_chunks_mut`); on wasm32, and
//! natively with `FDTD_SERIAL=1`, the identical kernels run serially
//! slab by slab. Every cell's arithmetic is independent of the slab
//! schedule, so serial and parallel results are bit-identical (pinned
//! by `parallel_matches_serial_bit_exact`). The ADE form
//! (`update_h_ade`/`update_e_ade`) stays serial.

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::cpml::{ade_terms, AdeCpml, Cpml};
use crate::grid::YeeGrid;
use crate::material::Materials;
use crate::source::{DftProbe, Feed, GaussianSource, ResistiveSource};
use crate::thin_wire::{ThinWire, WireCoupling};

pub struct Fdtd {
    pub grid: YeeGrid,
    pub mat: Materials,
    pub cpml: Cpml,
    pub dt: f32,
    pub feed: Feed,
    pub source: GaussianSource,
    pub rsource: ResistiveSource,
    pub probe: DftProbe,
    pub thin_wire: Option<ThinWire>,
    /// Number of Ez cells in the lumped-port column (no-wire path).
    /// 1 = single gap cell at the feed point (probe-pin models put PEC
    /// cells above it). >1 distributes the Norton port over the column
    /// src_k .. src_k+span — the openEMS-style lumped port, where the
    /// port voltage is the line integral over the whole column.
    pub port_span: usize,
    /// Hard-source probe (default false): pure overwrite excitation —
    /// Ez over the port span is forced to the uniform imposed field
    /// −Vs/L_span (Rs=0, NO feedback; the Ampère-loop current is only
    /// measured, never fed back). Distinct from the CLOSED feedback
    /// overwrite (Luebbers form + de-embedded variant, efs fixture v8):
    /// a prescribed Dirichlet value on a passive system cannot amplify.
    /// See source.rs and hard-soft-lumped-interaction-2026-11-20.md §2.
    pub hard_source: bool,
    /// EXPERIMENTAL (default None; set only by derived mechanism
    /// probes such as examples/efs_mech.rs): prescribed source-voltage
    /// table replacing `GaussianSource::value` — table[m] is the vs
    /// used by step m (the stock path evaluates the Gaussian at
    /// t + dt, so table authors sample their waveform at (m+1)·dt).
    /// None reproduces the stock behaviour bit-for-bit.
    pub vs_table: Option<std::sync::Arc<Vec<f32>>>,
    /// EXPERIMENTAL (default None): prescribed delivered-current
    /// table for the no-wire lumped port — table[m] replaces the
    /// semi-implicit Norton solve i_src = (vs − v_port)/(Rs + G) in
    /// step m; the deposit and the (v_term, i_src) recording then
    /// proceed exactly as in the stock path. This is an ideal
    /// current-source drive: the deposit no longer depends on the
    /// port voltage it produces. None = stock Norton port.
    pub i_table: Option<std::sync::Arc<Vec<f32>>>,
    t: f32,
    step: usize,
}

impl Fdtd {
    pub fn new(
        grid: YeeGrid,
        mat: Materials,
        cpml: Cpml,
        dt: f32,
        feed: Feed,
        source: GaussianSource,
        rsource: ResistiveSource,
        probe: DftProbe,
        thin_wire: Option<ThinWire>,
    ) -> Self {
        // The wire's base node carries the Thévenin source (see
        // ThinWire::update_current): wire its resistance in here so
        // callers can't forget. The coupling mode comes from the
        // environment (WIRE_COUPLING=ampere selects the experimental
        // Ampère form; default is the stable E-deposit form — the
        // Ampère form is unstable as of 2026-11-12, see
        // thin-wire-ampere-rework.md).
        let mut thin_wire = thin_wire;
        if let Some(tw) = thin_wire.as_mut() {
            tw.feed_rs = Some(rsource.rs);
            tw.coupling = WireCoupling::from_env();
        }
        Self {
            grid,
            mat,
            cpml,
            dt,
            feed,
            source,
            rsource,
            probe,
            thin_wire,
            port_span: 1,
            hard_source: false,
            vs_table: None,
            i_table: None,
            t: 0.0,
            step: 0,
        }
    }

    /// One full step: H^{n+½}, wire current, E^{n+1}, wire coupling, source + DFT.
    ///
    /// With the Holland/Simpson thin-wire model, the terminal current is the
    /// wire's bottom-segment current (not the H-field Ampère loop).
    ///
    /// Leapfrog sequence (wire path):
    /// 1. H^{n+1/2} from E^n (update_h)
    /// 2. I^{n+1/2} from E^n and q^n (wire.update_current); in Ampère
    ///    mode this also adds the wire current's H-field to the four
    ///    loop components around each segment
    /// 3. E^{n+1} = E^n + dt/eps*curl(H^{n+1/2}) (update_e)
    /// 4. Wire coupling into E^{n+1} (wire.deposit_current): E-deposit
    ///    mode deposits I^{n+1/2} into the wire cells' Ez; Ampère mode
    ///    imposes the wire cells' Ez from the node voltages
    /// 5. q^{n+1} from I^{n+1/2} (done in wire.update_current)
    ///
    /// Source sequencing: with a thin wire, the Thévenin source lives
    /// on the wire's base node (set before `update_current`); the gap
    /// cell's field is never overwritten, so the deposit stands. The
    /// probe records the wire's terminal pair (V_base, I_bottom).
    /// Without a wire, the lumped port uses the Norton form below.
    pub fn step(&mut self) {
        let dt = self.dt;
        // Phase 3a (env CPML_FORM=ade): the ADE branch folds the
        // CPML stretching into the update loops and skips the
        // face-local correction passes. The correction-form
        // branch is the production default and is unchanged.
        if self.cpml.ade_enabled() {
            let ade = self.cpml.ade_mut().expect("ade form without state");
            update_h_ade(&mut self.grid, dt, ade);
        } else {
            update_h(&mut self.grid, dt);
            self.cpml.correct_h(&mut self.grid, dt);
        }

        // Source voltage at the E-step time level (used by both paths).
        let vs_next = match &self.vs_table {
            Some(tab) => tab.get(self.step).copied().unwrap_or(0.0),
            None => self.source.value(self.t + dt),
        };

        // Thin-wire: advance current from E^n (does not modify grid yet,
        // except the Ampère H-coupling, which adds the wire current's
        // magnetic field to the loop H components).
        let (i_wire, v_wire) = if let Some(ref mut tw) = self.thin_wire {
            tw.feed_vs = vs_next;
            tw.update_current(&mut self.grid, dt)
        } else {
            // No wire: fall back to the H-field Ampère loop.
            (self.feed.measure_i_tight(&self.grid), 0.0)
        };

        if self.cpml.ade_enabled() {
            let ade = self.cpml.ade_mut().expect("ade form without state");
            update_e_ade(&mut self.grid, &self.mat, ade);
        } else {
            update_e(&mut self.grid, &self.mat);
            self.cpml
                .correct_e(&mut self.grid, &self.mat.cb_x, &self.mat.cb_y, &self.mat.cb_z);
        }
        // Tangential-damping prototype (no-op unless
        // CPML_TANGENTIAL_RATIO is set; see cpml.rs).
        self.cpml.damp_tangential(&mut self.grid, dt);

        // Thin-wire: couple I^{n+1/2} into E^{n+1} (E-deposit mode) or
        // impose the wire cells' Ez from the node voltages (Ampère mode).
        if let Some(ref tw) = self.thin_wire {
            tw.deposit_current(&mut self.grid, &self.mat);
        }

        apply_pec(&mut self.grid, &self.mat);

        // Source bookkeeping at the E-step time level.
        self.t += dt;
        let vs = vs_next;
        if self.thin_wire.is_some() {
            // Wire path: the source was applied on the wire's base
            // node inside update_current; record its terminal pair.
            self.probe.push(v_wire, i_wire);
        } else if self.hard_source {
            // Pure-overwrite hard source (see the hard_source field
            // docs): uniform imposed E over the span, no feedback.
            // V_term uses the same top-cell-excluded terminal plane
            // as the Norton path (span > 1 only); the recorded current
            // is the tight Ampère-loop current measured at step top
            // from H^{n+1/2} (the i_wire binding, no-wire path).
            // There is no delivered current in hard mode.
            let (si, sj, sk) = (self.feed.src_i, self.feed.src_j, self.feed.src_k);
            let span = self.port_span.max(1);
            let l_span: f32 = (0..span).map(|m| self.grid.dzc[sk + m]).sum();
            let e_hard = -vs / l_span;
            for m in 0..span {
                let idx = self.grid.ez_idx(si, sj, sk + m);
                self.grid.ez[idx] = e_hard;
            }
            let v_term = if span > 1 {
                -(0..span - 1)
                    .map(|m| e_hard * self.grid.dzc[sk + m])
                    .sum::<f32>()
            } else {
                -e_hard * self.grid.dzc[sk]
            };
            self.probe.push(v_term, i_wire);
        } else {
            // Lumped port: Norton impressed-current form. (The
            // Luebbers imposed-field/overwrite form is unstable on
            // thin gap cells — the Ampère-loop current contains the
            // cell's own displacement current, whose feedback through
            // Rs has gain ω·C·Rs ≫ 1 at grid frequencies; an
            // imposed-field variant with the displacement current
            // de-embedded also blew up in the efs fixture v8 test,
            // so the feedback-overwrite family is closed. The pure
            // no-feedback overwrite is the separate hard_source probe
            // above. See source.rs.)
            // The port may span several Ez cells in the column (openEMS-
            // style): the port voltage is the line integral over the
            // span, and the same impressed current density is deposited
            // in each cell (series cells share the port current).
            let (si, sj, sk) = (self.feed.src_i, self.feed.src_j, self.feed.src_k);
            let span = self.port_span.max(1);
            // Port voltage is the line integral over the span; each Ez
            // cell contributes its own local cell size dzc (graded
            // z-mesh: the span cells need not share one dz).
            let v_port = -(0..span)
                .map(|m| self.grid.ez[self.grid.ez_idx(si, sj, sk + m)] * self.grid.dzc[sk + m])
                .sum::<f32>();
            // Semi-implicit deposit: the impressed current is solved
            // against the port voltage it produces, not the pre-deposit
            // voltage. The deposit itself changes the port voltage by
            // i_src * G, where G = Σ(cb_z[m]·dzc[sk+m]) / (dxc·dyc) is the
            // deposit's own impedance (dt/C_span), so the exact
            // terminal relation is i_src = (vs - v_port) / (Rs + G).
            // The explicit form divides by Rs alone: its feedback gain
            // G/Rs is O(1) for a thin vacuum gap cell (0.93 at CFL 0.2,
            // 2.3 at CFL 0.5 for the Snyder feed), which rings the gap
            // cell against its PEC sandwich — the late-time instability
            // (growth x1.07/step at CFL 0.5, x1.0006/step at CFL 0.2).
            // With (Rs + G) the local loop gain is Rs/(Rs+G) < 1 at any
            // CFL and the recorded (V_term, i_src) pair satisfies
            // V_term = Vs - i_src * Rs exactly.
            let g_dep: f32 = (0..span)
                .map(|m| {
                    self.mat.cb_z[self.grid.ez_idx(si, sj, sk + m)] * self.grid.dzc[sk + m]
                })
                .sum::<f32>()
                / (self.grid.dxc[si] * self.grid.dyc[sj]);
            let i_src = match &self.i_table {
                Some(tab) => tab.get(self.step).copied().unwrap_or(0.0),
                None => (vs - v_port) / (self.rsource.rs + g_dep),
            };
            let mut v_term = 0.0f32;
            for m in 0..span {
                let idx = self.grid.ez_idx(si, sj, sk + m);
                let cb_src = self.mat.cb_z[idx];
                let eps = dt / cb_src;
                self.grid.ez[idx] -= dt * i_src / (eps * self.grid.dxc[si] * self.grid.dyc[sj]);
                v_term -= self.grid.ez[idx] * self.grid.dzc[sk + m];
            }
            if span > 1 {
                // Distributed-port terminal plane (span > 1 only; the
                // excitation above is unchanged). The recorded voltage
                // EXCLUDES the topmost port cell's drop: measured on
                // the efs fixture (characterization note §5/§8), that
                // one cell carries the port's whole self-reactance —
                // a ~660 fF series signature (≈ one dielectric cell)
                // that is present with a shorted load and masks the
                // load's own response; the remaining span−1 cells read
                // clean. Defining the terminal plane at the top cell's
                // lower face de-embeds it: the top cell becomes part
                // of the feed structure, not of the source's terminals.
                // (Excluding the BOTTOM cell was measured to change
                // nothing; the H-loop currents around the port cells
                // carry no independent information — they return
                // ≈ −i_src at every height. See note §8.)
                let idx_top = self.grid.ez_idx(si, sj, sk + span - 1);
                v_term += self.grid.ez[idx_top] * self.grid.dzc[sk + span - 1];
            }
            // Record the DELIVERED current i_src, not the Ampère loop:
            // the loop around a cell containing the impressed source
            // measures i_src + the cell's displacement current, whose
            // deposit-driven part anti-correlates with i_src (measured
            // corr = -0.999, ratio -0.77, and int(V*I_loop)dt < 0 —
            // nonphysical for a passive load), while (v_term, i_src)
            // gives int(V*I)dt > 0 and a physical Zin sign structure.
            self.probe.push(v_term, i_src);
        }

        self.step += 1;
    }

    pub fn run(&mut self, n_steps: usize) {
        for _ in 0..n_steps {
            self.step();
        }
    }

    pub fn steps_done(&self) -> usize {
        self.step
    }

    /// Restore the step clock after a checkpoint resume: sets the
    /// step counter and t = step·dt. (The live clock accumulates
    /// t += dt in f32; the difference is far below any timescale
    /// the source or DFT cares about after the excitation pulse.)
    pub fn restore_clock(&mut self, step: usize) {
        self.step = step;
        self.t = step as f32 * self.dt;
    }

    pub fn sim_time(&self) -> f32 {
        self.t
    }
}

/// Fused H update: Hx, Hy, Hz in one z-parallel pass.
///
/// - Hx(i,j,k) −= c·[(Ey(k)−Ey(k−1))/dz − (Ez(j)−Ez(j−1))/dy]
/// - Hy(i,j,k) −= c·[(Ez(i)−Ez(i−1))/dx − (Ex(k)−Ex(k−1))/dz]
/// - Hz(i,j,k) −= c·[(Ex(j)−Ex(j−1))/dy − (Ey(i)−Ey(i−1))/dx]
/// Out-of-bounds E = 0.
///
/// Standard Yee update (no thin-wire H correction; the Holland/Simpson wire
/// couples via the E-field, not via modified H updates).
///
/// Native: k-slab parallel via rayon unless `FDTD_SERIAL` is set
/// (to anything but `0`/empty), which forces the serial driver —
/// the testing/timing baseline. wasm32: always serial. Both drivers
/// call the same slab kernels, so results are bit-identical either
/// way.
pub fn update_h(g: &mut YeeGrid, dt: f32) {
    #[cfg(not(target_arch = "wasm32"))]
    if !serial_forced() {
        update_h_parallel(g, dt);
        return;
    }
    update_h_serial(g, dt);
}

/// `FDTD_SERIAL` env gate (native only; read once). Set and not
/// `0`/empty forces the serial update drivers and serial
/// `apply_pec`, for bit-exactness tests and serial timing baselines.
#[cfg(not(target_arch = "wasm32"))]
fn serial_forced() -> bool {
    static FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCED
        .get_or_init(|| std::env::var_os("FDTD_SERIAL").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// Phase-3a ADE form of `update_h` (env CPML_FORM=ade): the CPML
/// stretching is folded into the update — each difference inside
/// a shell is replaced by (1/κ)·d + ψ with ψ advanced at the same
/// site (see `AdeCpml`). Algebraically the correction form's
/// operator; used only on the ADE branch of `Fdtd::step`.
pub fn update_h_ade(g: &mut YeeGrid, dt: f32, ade: &mut AdeCpml) {
    update_h_impl::<true>(g, dt, &mut Some(ade));
}

/// Phase-3a ADE hook for the update loops: with ADE off this is
/// the identity and the const-generic branch folds away (the
/// production update is unchanged); with ADE on it advances the
/// term's ψ at the addressed shell point and returns the
/// stretched derivative (1/κ)·d + ψ. `m` is the component index
/// along the derivative axis, `trans` the component's transverse
/// flat index (see `AdeTerm`'s slot layout).
#[inline(always)]
fn stretch<const ADE: bool>(
    ade: &mut Option<&mut AdeCpml>,
    term: usize,
    m: usize,
    trans: usize,
    d: f32,
) -> f32 {
    if ADE {
        ade.as_deref_mut()
            .expect("ADE update without ADE state")
            .stretch(term, m, trans, d)
    } else {
        d
    }
}

/// Read-only context for the non-ADE H slab kernels: the E arrays
/// and inverse-spacing tables every Hx/Hy/Hz slab reads. The
/// per-cell expressions in the kernels are the `ADE = false`
/// instance of `update_h_impl` below, verbatim (the `stretch`
/// identity dropped); only the index arithmetic is slab-local.
#[derive(Clone, Copy)]
struct HCtx<'a> {
    nx: usize,
    ny: usize,
    nz: usize,
    c: f32,
    ex: &'a [f32],
    ey: &'a [f32],
    ez: &'a [f32],
    idxn: &'a [f32],
    idyn: &'a [f32],
    idzn: &'a [f32],
}


/// Hx slab k (0..=nz): `nx × (ny+1)`, row j at `j·nx`.
/// Hx(i,j,k) −= c·[(Ey(k+1)−Ey(k))·idzn − (Ez(j+1)−Ez(j))·idyn],
/// out-of-bounds E = 0.
fn hx_slab(ctx: &HCtx, k: usize, slab: &mut [f32]) {
    let (nx, ny, nz) = (ctx.nx, ctx.ny, ctx.nz);
    let idzn = ctx.idzn[(k + 1).min(nz)];
    for j in 0..=ny {
        let idyn = ctx.idyn[(j + 1).min(ny)];
        // Row bases in ey (slab stride (ny+1)·nx) / ez (ny·nx);
        // None = the out-of-bounds plane the serial guards zero.
        let ey_k = (k < nz).then_some((k * (ny + 1) + j) * nx);
        let ey_kp = (k + 1 < nz).then_some(((k + 1) * (ny + 1) + j) * nx);
        let ez_j = (j < ny).then_some((k * ny + j) * nx);
        let ez_jp = (j + 1 < ny).then_some((k * ny + j + 1) * nx);
        for i in 0..nx {
            let ey_k = ey_k.map_or(0.0, |b| ctx.ey[b + i]);
            let ey_kp = ey_kp.map_or(0.0, |b| ctx.ey[b + i]);
            let ez_j = ez_j.map_or(0.0, |b| ctx.ez[b + i]);
            let ez_jp = ez_jp.map_or(0.0, |b| ctx.ez[b + i]);
            let d1 = (ey_kp - ey_k) * idzn;
            let d2 = (ez_jp - ez_j) * idyn;
            slab[j * nx + i] -= ctx.c * (d1 - d2);
        }
    }
}

/// Hy slab k (0..=nz): `(nx+1) × ny`, row j at `j·(nx+1)`.
/// Hy(i,j,k) −= c·[(Ez(i+1)−Ez(i))·idxn − (Ex(k+1)−Ex(k))·idzn],
/// out-of-bounds E = 0.
fn hy_slab(ctx: &HCtx, k: usize, slab: &mut [f32]) {
    let (nx, ny, nz) = (ctx.nx, ctx.ny, ctx.nz);
    let idzn = ctx.idzn[(k + 1).min(nz)];
    for j in 0..ny {
        let ez_row = (k * ny + j) * nx;
        let ex_k = (k < nz).then_some((k * ny + j) * (nx + 1));
        let ex_kp = (k + 1 < nz).then_some(((k + 1) * ny + j) * (nx + 1));
        for i in 0..=nx {
            let ez_i = if i < nx { ctx.ez[ez_row + i] } else { 0.0 };
            let ez_ip = if i + 1 < nx {
                ctx.ez[ez_row + i + 1]
            } else {
                0.0
            };
            let ex_k = ex_k.map_or(0.0, |b| ctx.ex[b + i]);
            let ex_kp = ex_kp.map_or(0.0, |b| ctx.ex[b + i]);
            let d1 = (ez_ip - ez_i) * ctx.idxn[(i + 1).min(nx)];
            let d2 = (ex_kp - ex_k) * idzn;
            slab[j * (nx + 1) + i] -= ctx.c * (d1 - d2);
        }
    }
}

/// Hz slab k (0..nz): `(nx+1) × (ny+1)`, row j at `j·(nx+1)`.
/// Hz(i,j,k) −= c·[(Ex(j+1)−Ex(j))·idyn − (Ey(i+1)−Ey(i))·idxn],
/// out-of-bounds E = 0 (the j = ny / i = nx fringe re-reads the
/// last interior row/column, exactly as `update_h_impl` does).
fn hz_slab(ctx: &HCtx, k: usize, slab: &mut [f32]) {
    let (nx, ny) = (ctx.nx, ctx.ny);
    for j in 0..=ny {
        let idyn = ctx.idyn[(j + 1).min(ny)];
        let ex_j = (k * ny + j.min(ny - 1)) * (nx + 1);
        let ex_jp = (j + 1 < ny).then_some((k * ny + j + 1) * (nx + 1));
        let ey_row = (k * (ny + 1) + j) * nx;
        for i in 0..=nx {
            let ex_j = ctx.ex[ex_j + i];
            let ex_jp = ex_jp.map_or(0.0, |b| ctx.ex[b + i]);
            let ey_i = ctx.ey[ey_row + i.min(nx - 1)];
            let ey_ip = if i + 1 < nx {
                ctx.ey[ey_row + i + 1]
            } else {
                0.0
            };
            let d1 = (ex_jp - ex_j) * idyn;
            let d2 = (ey_ip - ey_i) * ctx.idxn[(i + 1).min(nx)];
            slab[j * (nx + 1) + i] -= ctx.c * (d1 - d2);
        }
    }
}

/// Serial H driver: the slab kernels in k order, component by
/// component (the wasm32 path, and the native `FDTD_SERIAL` path).
fn update_h_serial(g: &mut YeeGrid, dt: f32) {
    // Field-level borrows so the E slices in ctx coexist with the
    // &mut H slabs below (disjoint fields).
    let mu0 = 4.0e-7 * std::f32::consts::PI;
    let ctx = HCtx {
        nx: g.nx,
        ny: g.ny,
        nz: g.nz,
        c: dt / mu0,
        ex: &g.ex,
        ey: &g.ey,
        ez: &g.ez,
        idxn: &g.idxn,
        idyn: &g.idyn,
        idzn: &g.idzn,
    };
    let (nx, ny) = (g.nx, g.ny);
    for (k, slab) in g.hx.chunks_mut(nx * (ny + 1)).enumerate() {
        hx_slab(&ctx, k, slab);
    }
    for (k, slab) in g.hy.chunks_mut((nx + 1) * ny).enumerate() {
        hy_slab(&ctx, k, slab);
    }
    for (k, slab) in g.hz.chunks_mut((nx + 1) * (ny + 1)).enumerate() {
        hz_slab(&ctx, k, slab);
    }
}

/// Parallel H driver (native): each component's k-slabs are
/// independent (reads only E, writes only its own slab), so rayon
/// distributes them; per-cell arithmetic is unchanged.
#[cfg(not(target_arch = "wasm32"))]
fn update_h_parallel(g: &mut YeeGrid, dt: f32) {
    // Field-level borrows so the E slices in ctx coexist with the
    // &mut H slabs below (disjoint fields).
    let mu0 = 4.0e-7 * std::f32::consts::PI;
    let ctx = HCtx {
        nx: g.nx,
        ny: g.ny,
        nz: g.nz,
        c: dt / mu0,
        ex: &g.ex,
        ey: &g.ey,
        ez: &g.ez,
        idxn: &g.idxn,
        idyn: &g.idyn,
        idzn: &g.idzn,
    };
    let (nx, ny) = (g.nx, g.ny);
    g.hx.par_chunks_mut(nx * (ny + 1))
        .enumerate()
        .for_each(|(k, slab)| hx_slab(&ctx, k, slab));
    g.hy.par_chunks_mut((nx + 1) * ny)
        .enumerate()
        .for_each(|(k, slab)| hy_slab(&ctx, k, slab));
    g.hz.par_chunks_mut((nx + 1) * (ny + 1))
        .enumerate()
        .for_each(|(k, slab)| hz_slab(&ctx, k, slab));
}

/// ADE-form H update (serial; the non-ADE path uses the slab
/// kernels above). Only instantiated with `ADE = true`.
fn update_h_impl<const ADE: bool>(g: &mut YeeGrid, dt: f32, ade: &mut Option<&mut AdeCpml>) {
    let mu0 = 4.0e-7 * std::f32::consts::PI;
    let c = dt / mu0;
    let (nx, ny, nz) = (g.nx, g.ny, g.nz);
    // x/y-derivatives difference adjacent E CENTRES (xe[i], xe[i+1]),
    // whose spacing is the dual cell (dxc[i]+dxc[i+1])/2 = 1/idxn[i+1].
    // (Hy(i) sits at xb[i+1]; see grid.rs.) Likewise y with idyn[j+1].
    // z-derivatives difference adjacent Ex/Ey CENTRES (ze[k], ze[k+1]),
    // whose spacing is the dual cell (dzc[k]+dzc[k+1])/2 = 1/idzn[k+1].
    // (Hx(k) sits at zb[k+1]; see grid.rs.)

    // Hx: nx * (ny+1) * (nz+1)
    // For each (i,j,k), compute curl E
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..nx {
                // Ey at (i, j, k) and (i, j, k+1)
                // Ey dimensions: nx * (ny+1) * nz, so k must be < nz
                let ey_k = if k < nz {
                    g.ey[g.ey_idx(i, j.min(ny), k)]
                } else {
                    0.0
                };
                let ey_kp = if k + 1 < nz {
                    g.ey[g.ey_idx(i, j.min(ny), k + 1)]
                } else {
                    0.0
                };
                // Ez at (i, j, k) and (i, j+1, k)
                // Ez dimensions: nx * ny * (nz+1), so j must be < ny, k <= nz
                let ez_j = if j < ny && k <= nz {
                    g.ez[g.ez_idx(i, j, k.min(nz))]
                } else {
                    0.0
                };
                let ez_jp = if j + 1 < ny && k <= nz {
                    g.ez[g.ez_idx(i, j + 1, k.min(nz))]
                } else {
                    0.0
                };
                let hx_idx = g.hx_idx(i, j, k);
                let idzn = g.idzn[(k + 1).min(nz)];
                let d1 = stretch::<ADE>(ade, ade_terms::HX_Z, k, j * nx + i, (ey_kp - ey_k) * idzn);
                let d2 = stretch::<ADE>(ade, ade_terms::HX_Y, j, k * nx + i, (ez_jp - ez_j) * g.idyn[(j + 1).min(ny)]);
                g.hx[hx_idx] -= c * (d1 - d2);
            }
        }
    }

    // Hy: (nx+1) * ny * (nz+1)
    for k in 0..=nz {
        for j in 0..ny {
            for i in 0..=nx {
                // Ez at (i, j, k) and (i+1, j, k)
                let ez_i = if i < nx && k <= nz {
                    g.ez[g.ez_idx(i.min(nx - 1), j, k.min(nz))]
                } else {
                    0.0
                };
                let ez_ip = if i + 1 < nx && k <= nz {
                    g.ez[g.ez_idx(i + 1, j, k.min(nz))]
                } else {
                    0.0
                };
                // Ex at (i, j, k) and (i, j, k+1)
                // Ex dimensions: (nx+1) * ny * nz, so k < nz
                let ex_k = if k < nz {
                    g.ex[g.ex_idx(i.min(nx), j, k)]
                } else {
                    0.0
                };
                let ex_kp = if k + 1 < nz {
                    g.ex[g.ex_idx(i.min(nx), j, k + 1)]
                } else {
                    0.0
                };
                let hy_idx = g.hy_idx(i, j, k);
                let d1 = stretch::<ADE>(ade, ade_terms::HY_X, i, k * ny + j, (ez_ip - ez_i) * g.idxn[(i + 1).min(nx)]);
                let d2 = stretch::<ADE>(ade, ade_terms::HY_Z, k, j * (nx + 1) + i, (ex_kp - ex_k) * g.idzn[(k + 1).min(nz)]);
                g.hy[hy_idx] -= c * (d1 - d2);
            }
        }
    }

    // Hz: (nx+1) * (ny+1) * nz
    for k in 0..nz {
        for j in 0..=ny {
            for i in 0..=nx {
                // Ex at (i, j, k) and (i, j+1, k)
                let ex_j = g.ex[g.ex_idx(i.min(nx), j.min(ny - 1), k)];
                let ex_jp = if j + 1 < ny {
                    g.ex[g.ex_idx(i.min(nx), j + 1, k)]
                } else {
                    0.0
                };
                // Ey at (i, j, k) and (i+1, j, k)
                let ey_i = g.ey[g.ey_idx(i.min(nx - 1), j.min(ny), k)];
                let ey_ip = if i + 1 < nx {
                    g.ey[g.ey_idx(i + 1, j.min(ny), k)]
                } else {
                    0.0
                };
                let hz_idx = g.hz_idx(i, j, k);
                let d1 = stretch::<ADE>(ade, ade_terms::HZ_Y, j, k * (nx + 1) + i, (ex_jp - ex_j) * g.idyn[(j + 1).min(ny)]);
                let d2 = stretch::<ADE>(ade, ade_terms::HZ_X, i, k * (ny + 1) + j, (ey_ip - ey_i) * g.idxn[(i + 1).min(nx)]);
                g.hz[hz_idx] -= c * (d1 - d2);
            }
        }
    }
}

/// Standard Yee E update. Native: k-slab parallel via rayon
/// unless `FDTD_SERIAL` forces serial; wasm32: always serial.
/// Same slab kernels either way, so bit-identical (see
/// `update_h`).
pub fn update_e(g: &mut YeeGrid, m: &Materials) {
    #[cfg(not(target_arch = "wasm32"))]
    if !serial_forced() {
        update_e_parallel(g, m);
        return;
    }
    update_e_serial(g, m);
}

/// Phase-3a ADE form of `update_e` (env CPML_FORM=ade); see
/// `update_h_ade`.
pub fn update_e_ade(g: &mut YeeGrid, m: &Materials, ade: &mut AdeCpml) {
    update_e_impl::<true>(g, m, &mut Some(ade));
}

/// Read-only context for the non-ADE E slab kernels: the H arrays
/// and inverse-spacing tables. Per-cell expressions are the
/// `ADE = false` instance of `update_e_impl` below, verbatim; the
/// ca/cb coefficient slabs travel with each field slab.
#[derive(Clone, Copy)]
struct ECtx<'a> {
    nx: usize,
    ny: usize,
    hx: &'a [f32],
    hy: &'a [f32],
    hz: &'a [f32],
    idxc: &'a [f32],
    idyc: &'a [f32],
    idzc: &'a [f32],
}


/// Ex slab k (0..nz): `(nx+1) × ny`, row j at `j·(nx+1)`.
/// Ex = ca·Ex + cb·[(Hy(k)−Hy(k−1))·idzc − (Hz(j)−Hz(j−1))·idyc],
/// out-of-bounds H = 0.
fn ex_slab(ctx: &ECtx, k: usize, slab: &mut [f32], ca: &[f32], cb: &[f32]) {
    let (nx, ny) = (ctx.nx, ctx.ny);
    let idzc = ctx.idzc[k];
    for j in 0..ny {
        let idyc = ctx.idyc[j];
        let hz_j = (k * (ny + 1) + j) * (nx + 1);
        let hz_jm = (j > 0).then_some((k * (ny + 1) + j - 1) * (nx + 1));
        let hy_k = (k * ny + j) * (nx + 1);
        let hy_km = (k > 0).then_some(((k - 1) * ny + j) * (nx + 1));
        for i in 0..=nx {
            let hz_j = ctx.hz[hz_j + i];
            let hz_jm = hz_jm.map_or(0.0, |b| ctx.hz[b + i]);
            let hy_k = ctx.hy[hy_k + i];
            let hy_km = hy_km.map_or(0.0, |b| ctx.hy[b + i]);
            let idx = j * (nx + 1) + i;
            let d1 = (hy_k - hy_km) * idzc;
            let d2 = (hz_j - hz_jm) * idyc;
            slab[idx] = ca[idx] * slab[idx] + cb[idx] * (d1 - d2);
        }
    }
}

/// Ey slab k (0..nz): `nx × (ny+1)`, row j at `j·nx`.
/// Ey = ca·Ey + cb·[(Hz(i)−Hz(i−1))·idxc − (Hx(k)−Hx(k−1))·idzc],
/// out-of-bounds H = 0.
fn ey_slab(ctx: &ECtx, k: usize, slab: &mut [f32], ca: &[f32], cb: &[f32]) {
    let (nx, ny) = (ctx.nx, ctx.ny);
    let idzc = ctx.idzc[k];
    for j in 0..=ny {
        let hx_k = (k * (ny + 1) + j) * nx;
        let hx_km = (k > 0).then_some(((k - 1) * (ny + 1) + j) * nx);
        let hz_row = (k * (ny + 1) + j) * (nx + 1);
        for i in 0..nx {
            let hx_k = ctx.hx[hx_k + i];
            let hx_km = hx_km.map_or(0.0, |b| ctx.hx[b + i]);
            let hz_i = ctx.hz[hz_row + i];
            let hz_im = if i > 0 { ctx.hz[hz_row + i - 1] } else { 0.0 };
            let idx = j * nx + i;
            let d1 = (hz_i - hz_im) * ctx.idxc[i];
            let d2 = (hx_k - hx_km) * idzc;
            slab[idx] = ca[idx] * slab[idx] + cb[idx] * (d1 - d2);
        }
    }
}

/// Ez slab k (0..=nz): `nx × ny`, row j at `j·nx`.
/// Ez = ca·Ez + cb·[(Hx(j)−Hx(j−1))·idyc − (Hy(i)−Hy(i−1))·idxc],
/// out-of-bounds H = 0.
fn ez_slab(ctx: &ECtx, k: usize, slab: &mut [f32], ca: &[f32], cb: &[f32]) {
    let (nx, ny) = (ctx.nx, ctx.ny);
    for j in 0..ny {
        let idyc = ctx.idyc[j];
        let hy_row = (k * ny + j) * (nx + 1);
        let hx_j = (k * (ny + 1) + j) * nx;
        let hx_jm = (j > 0).then_some((k * (ny + 1) + j - 1) * nx);
        for i in 0..nx {
            let hy_i = ctx.hy[hy_row + i];
            let hy_im = if i > 0 { ctx.hy[hy_row + i - 1] } else { 0.0 };
            let hx_j = ctx.hx[hx_j + i];
            let hx_jm = hx_jm.map_or(0.0, |b| ctx.hx[b + i]);
            let idx = j * nx + i;
            let d1 = (hx_j - hx_jm) * idyc;
            let d2 = (hy_i - hy_im) * ctx.idxc[i];
            slab[idx] = ca[idx] * slab[idx] + cb[idx] * (d1 - d2);
        }
    }
}

/// Serial E driver: the slab kernels in k order, component by
/// component (the wasm32 path, and the native `FDTD_SERIAL` path).
fn update_e_serial(g: &mut YeeGrid, m: &Materials) {
    // Field-level borrows so the H slices in ctx coexist with the
    // &mut E slabs below (disjoint fields).
    let ctx = ECtx {
        nx: g.nx,
        ny: g.ny,
        hx: &g.hx,
        hy: &g.hy,
        hz: &g.hz,
        idxc: &g.idxc,
        idyc: &g.idyc,
        idzc: &g.idzc,
    };
    let (nx, ny) = (g.nx, g.ny);
    let ex_slab_len = (nx + 1) * ny;
    for (k, ((slab, ca), cb)) in g
        .ex
        .chunks_mut(ex_slab_len)
        .zip(m.ca_x.chunks(ex_slab_len))
        .zip(m.cb_x.chunks(ex_slab_len))
        .enumerate()
    {
        ex_slab(&ctx, k, slab, ca, cb);
    }
    let ey_slab_len = nx * (ny + 1);
    for (k, ((slab, ca), cb)) in g
        .ey
        .chunks_mut(ey_slab_len)
        .zip(m.ca_y.chunks(ey_slab_len))
        .zip(m.cb_y.chunks(ey_slab_len))
        .enumerate()
    {
        ey_slab(&ctx, k, slab, ca, cb);
    }
    let ez_slab_len = nx * ny;
    for (k, ((slab, ca), cb)) in g
        .ez
        .chunks_mut(ez_slab_len)
        .zip(m.ca_z.chunks(ez_slab_len))
        .zip(m.cb_z.chunks(ez_slab_len))
        .enumerate()
    {
        ez_slab(&ctx, k, slab, ca, cb);
    }
}

/// Parallel E driver (native): each component's k-slabs are
/// independent (reads only H and the slab's own ca/cb, writes only
/// its own slab), so rayon distributes them; per-cell arithmetic
/// is unchanged.
#[cfg(not(target_arch = "wasm32"))]
fn update_e_parallel(g: &mut YeeGrid, m: &Materials) {
    // Field-level borrows so the H slices in ctx coexist with the
    // &mut E slabs below (disjoint fields).
    let ctx = ECtx {
        nx: g.nx,
        ny: g.ny,
        hx: &g.hx,
        hy: &g.hy,
        hz: &g.hz,
        idxc: &g.idxc,
        idyc: &g.idyc,
        idzc: &g.idzc,
    };
    let (nx, ny) = (g.nx, g.ny);
    let ex_slab_len = (nx + 1) * ny;
    g.ex.par_chunks_mut(ex_slab_len)
        .zip(m.ca_x.par_chunks(ex_slab_len))
        .zip(m.cb_x.par_chunks(ex_slab_len))
        .enumerate()
        .for_each(|(k, ((slab, ca), cb))| ex_slab(&ctx, k, slab, ca, cb));
    let ey_slab_len = nx * (ny + 1);
    g.ey.par_chunks_mut(ey_slab_len)
        .zip(m.ca_y.par_chunks(ey_slab_len))
        .zip(m.cb_y.par_chunks(ey_slab_len))
        .enumerate()
        .for_each(|(k, ((slab, ca), cb))| ey_slab(&ctx, k, slab, ca, cb));
    let ez_slab_len = nx * ny;
    g.ez.par_chunks_mut(ez_slab_len)
        .zip(m.ca_z.par_chunks(ez_slab_len))
        .zip(m.cb_z.par_chunks(ez_slab_len))
        .enumerate()
        .for_each(|(k, ((slab, ca), cb))| ez_slab(&ctx, k, slab, ca, cb));
}

/// ADE-form E update (serial; the non-ADE path uses the slab
/// kernels above). Only instantiated with `ADE = true`.
fn update_e_impl<const ADE: bool>(g: &mut YeeGrid, m: &Materials, ade: &mut Option<&mut AdeCpml>) {
    let (nx, ny, nz) = (g.nx, g.ny, g.nz);
    // x/y-derivatives difference adjacent H PLANES (xb[i-1], xb[i]),
    // whose spacing is the cell size dxc[i] = 1/idxc[i]. (Hy(i) sits at
    // xb[i+1], so Ey(i) pairs Hz(i) with Hz(i-1) across cell i; see
    // grid.rs.) Likewise y with idyc[j].
    // z-derivatives difference adjacent Hx/Hy PLANES (zb[k-1], zb[k]),
    // whose spacing is the cell size dzc[k] = 1/idzc[k].
    // (Hx(k) sits at zb[k+1], so Ex(k) pairs Hy(k) with Hy(k-1) across
    // cell k; see grid.rs.)

    // Ex: (nx+1) * ny * nz
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..=nx {
                // Hz at (i, j, k) and (i, j-1, k)
                // Hz dimensions: (nx+1)*(ny+1)*nz
                let hz_j = g.hz[g.hz_idx(i, j, k)];
                let hz_jm = if j > 0 {
                    g.hz[g.hz_idx(i, j - 1, k)]
                } else {
                    0.0
                };
                // Hy at (i, j, k) and (i, j, k-1)
                // Hy dimensions: (nx+1)*ny*(nz+1)
                let hy_k = g.hy[g.hy_idx(i, j, k)];
                let hy_km = if k > 0 {
                    g.hy[g.hy_idx(i, j, k - 1)]
                } else {
                    0.0
                };
                let ex_idx = g.ex_idx(i, j, k);
                let ca = m.ca_x[ex_idx];
                let cb = m.cb_x[ex_idx];
                // (∇×H)_x = ∂Hy/∂z - ∂Hz/∂y
                let d1 = stretch::<ADE>(ade, ade_terms::EX_Z, k, j * (nx + 1) + i, (hy_k - hy_km) * g.idzc[k]);
                let d2 = stretch::<ADE>(ade, ade_terms::EX_Y, j, k * (nx + 1) + i, (hz_j - hz_jm) * g.idyc[j]);
                g.ex[ex_idx] = ca * g.ex[ex_idx] + cb * (d1 - d2);
            }
        }
    }

    // Ey: nx * (ny+1) * nz
    for k in 0..nz {
        for j in 0..=ny {
            for i in 0..nx {
                // Hx at (i, j, k) and (i, j, k-1)
                let hx_k = g.hx[g.hx_idx(i, j, k)];
                let hx_km = if k > 0 {
                    g.hx[g.hx_idx(i, j, k - 1)]
                } else {
                    0.0
                };
                // Hz at (i, j, k) and (i-1, j, k)
                let hz_i = g.hz[g.hz_idx(i, j, k)];
                let hz_im = if i > 0 {
                    g.hz[g.hz_idx(i - 1, j, k)]
                } else {
                    0.0
                };
                let ey_idx = g.ey_idx(i, j, k);
                let ca = m.ca_y[ey_idx];
                let cb = m.cb_y[ey_idx];
                // (∇×H)_y = ∂Hz/∂x - ∂Hx/∂z
                let d1 = stretch::<ADE>(ade, ade_terms::EY_X, i, k * (ny + 1) + j, (hz_i - hz_im) * g.idxc[i]);
                let d2 = stretch::<ADE>(ade, ade_terms::EY_Z, k, j * nx + i, (hx_k - hx_km) * g.idzc[k]);
                g.ey[ey_idx] = ca * g.ey[ey_idx] + cb * (d1 - d2);
            }
        }
    }

    // Ez: nx * ny * (nz+1)
    for k in 0..=nz {
        for j in 0..ny {
            for i in 0..nx {
                // Hy at (i, j, k) and (i-1, j, k)
                let hy_i = g.hy[g.hy_idx(i, j, k)];
                let hy_im = if i > 0 {
                    g.hy[g.hy_idx(i - 1, j, k)]
                } else {
                    0.0
                };
                // Hx at (i, j, k) and (i, j-1, k)
                let hx_j = g.hx[g.hx_idx(i, j, k)];
                let hx_jm = if j > 0 {
                    g.hx[g.hx_idx(i, j - 1, k)]
                } else {
                    0.0
                };
                let ez_idx = g.ez_idx(i, j, k);
                let ca = m.ca_z[ez_idx];
                let cb = m.cb_z[ez_idx];
                // (∇×H)_z = ∂Hx/∂y - ∂Hy/∂x
                let d1 = stretch::<ADE>(ade, ade_terms::EZ_Y, j, k * nx + i, (hx_j - hx_jm) * g.idyc[j]);
                let d2 = stretch::<ADE>(ade, ade_terms::EZ_X, i, k * nx + j, (hy_i - hy_im) * g.idxc[i]);
                g.ez[ez_idx] = ca * g.ez[ez_idx] + cb * (d1 - d2);
            }
        }
    }
}

/// Zero the E samples on PEC cells. Rayon-parallel natively
/// (unless `FDTD_SERIAL` forces serial); plain sequential on
/// wasm32 (single-threaded slice-1 build — no
/// wasm-bindgen-rayon/atomics pool, and rayon is not linked there).
/// Per-cell independent, so either schedule is bit-identical.
pub fn apply_pec(g: &mut YeeGrid, m: &Materials) {
    #[cfg(not(target_arch = "wasm32"))]
    if !serial_forced() {
        g.ex.par_iter_mut()
            .zip(m.pec_x.par_iter())
            .for_each(|(e, &p)| {
                if p != 0 {
                    *e = 0.0;
                }
            });
        g.ey.par_iter_mut()
            .zip(m.pec_y.par_iter())
            .for_each(|(e, &p)| {
                if p != 0 {
                    *e = 0.0;
                }
            });
        g.ez.par_iter_mut()
            .zip(m.pec_z.par_iter())
            .for_each(|(e, &p)| {
                if p != 0 {
                    *e = 0.0;
                }
            });
        return;
    }
    for (e, &p) in g.ex.iter_mut().zip(m.pec_x.iter()) {
        if p != 0 {
            *e = 0.0;
        }
    }
    for (e, &p) in g.ey.iter_mut().zip(m.pec_y.iter()) {
        if p != 0 {
            *e = 0.0;
        }
    }
    for (e, &p) in g.ez.iter_mut().zip(m.pec_z.iter()) {
        if p != 0 {
            *e = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_cell_h_update() {
        let mut grid = YeeGrid::new(2, 2, 2, 1.0, 1.0, 1.0);
        let dt = 1e-9;
        let mu0 = 4.0e-7 * std::f32::consts::PI;
        let c = dt / mu0;
        // Ez=1 at (0,0,0)
        let ez_idx = grid.ez_idx(0, 0, 0);
        grid.ez[ez_idx] = 1.0;
        update_h(&mut grid, dt);
        // Hx(0,0,0): -(Ey(1)-Ey(0))/dz + (Ez(1)-Ez(0))/dy
        // Ey=0, Ez(0,1,0)=0, Ez(0,0,0)=1 → -c*(0 - (0-1)) = -c
        let hx = grid.hx[grid.hx_idx(0, 0, 0)];
        assert!((hx - (-c)).abs() < 1e-10, "Hx={}, expected {}", hx, -c);
        // Hy(0,0,0): (Ez(1)-Ez(0))/dx - (Ex(1)-Ex(0))/dz
        // Ez(1,0,0)=0, Ez(0,0,0)=1 → c*((0-1)) = -c? Wait...
        // Hy -= c*((Ez(i+1)-Ez(i))/dx - ...)
        // Ez(1,0,0)=0, Ez(0,0,0)=1 → (0-1)/1 = -1 → Hy -= c*(-1) = +c
        let hy = grid.hy[grid.hy_idx(0, 0, 0)];
        assert!((hy - c).abs() < 1e-10, "Hy={}, expected {}", hy, c);
    }

    #[test]
    fn free_propagation_stable() {
        let (nx, ny, nz) = (20, 20, 20);
        let mut grid = YeeGrid::new(nx, ny, nz, 1e-3, 1e-3, 1e-3);
        let dt = grid.courant_dt(0.5);
        let mat = Materials::vacuum(nx, ny, nz, dt);
        // Gaussian pulse
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let r2 = (i as f32 - 10.0).powi(2)
                        + (j as f32 - 10.0).powi(2)
                        + (k as f32 - 10.0).powi(2);
                    let val = (-r2 / 8.0).exp();
                    let idx = grid.ez_idx(i, j, k);
                    grid.ez[idx] = val;
                }
            }
        }
        let mut max_e = 0.0f32;
        for _ in 0..200 {
            update_h(&mut grid, dt);
            update_e(&mut grid, &mat);
            let m = grid
                .ez
                .iter()
                .map(|x| x.abs())
                .fold(0.0f32, f32::max);
            max_e = max_e.max(m);
            assert!(!m.is_nan(), "NaN detected");
            assert!(m < 10.0, "Unstable: max|Ez|={}", m);
        }
        println!("Stable: max|Ez| over 200 steps = {}", max_e);
    }

    #[test]
    fn hard_source_overwrites_span_uniformly() {
        // Pure-overwrite hard source: Ez over the span is forced to the
        // uniform imposed field −Vs/L_span each step, V_term uses the
        // top-cell-excluded terminal plane, and the recorded current is
        // the tight Ampère-loop current. The Norton control on the same
        // grid must NOT hold Ez uniform across the span (the branch
        // actually switches behaviour).
        let (nx, ny, nz) = (24, 24, 24);
        let grid = YeeGrid::new(nx, ny, nz, 1e-3, 1e-3, 1e-3);
        let dt = grid.courant_dt(0.2);
        let mat = Materials::vacuum(nx, ny, nz, dt);
        let cpml = Cpml::new(&grid, 8, dt);
        let feed = Feed {
            src_i: 12,
            src_j: 12,
            src_k: 10,
            k_loop: 10,
            hx_j_lo: 11,
            hx_j_hi: 13,
            hx_i0: 12,
            hx_i1: 13,
            hy_i_lo: 11,
            hy_i_hi: 13,
            hy_j0: 12,
            hy_j1: 13,
        };
        let source = GaussianSource::new(2.5e9, 1.0);
        let expect = GaussianSource::new(2.5e9, 1.0);
        let rsource = ResistiveSource { rs: 50.0 };
        let probe = DftProbe::new(vec![2.0e9, 2.5e9], dt);
        let mut sim = Fdtd::new(grid, mat, cpml, dt, feed, source, rsource, probe, None);
        sim.port_span = 3;
        sim.hard_source = true;
        // Uniform 1 mm cells: L_span = 3 mm, top cell excluded from V.
        // Mirror the solver's own f32 accumulation exactly (t += dt per
        // step; L_span summed from dzc in order) so the expected Ez is
        // bit-identical, not just close.
        let l_span: f32 = (0..3).map(|k| sim.grid.dzc[10 + k]).sum();
        let mut t_acc = 0.0f32;
        for m in 0..50 {
            let vs = expect.value(t_acc + dt);
            sim.step();
            t_acc += dt;
            let e_hard = -vs / l_span;
            for k in 0..3 {
                let ez = sim.grid.ez[sim.grid.ez_idx(12, 12, 10 + k)];
                assert!(
                    (ez - e_hard).abs() < 1e-9,
                    "step {m}: span Ez[{k}]={ez}, expected uniform {e_hard}"
                );
            }
            let (v_series, i_series) = sim.probe.series();
            let v_expect = vs * (2.0 / 3.0);
            assert!(
                (v_series[m] - v_expect).abs() < 1e-6,
                "step {m}: V_term={}, expected {v_expect}",
                v_series[m]
            );
            assert!(v_series[m].is_finite() && i_series[m].is_finite());
        }
        // Norton control: same grid, hard off — after 50 steps the
        // E-update (H varies with k once the pulse propagates) must
        // have broken span uniformity.
        let grid2 = YeeGrid::new(nx, ny, nz, 1e-3, 1e-3, 1e-3);
        let mat2 = Materials::vacuum(nx, ny, nz, dt);
        let cpml2 = Cpml::new(&grid2, 8, dt);
        let feed2 = Feed {
            src_i: 12,
            src_j: 12,
            src_k: 10,
            k_loop: 10,
            hx_j_lo: 11,
            hx_j_hi: 13,
            hx_i0: 12,
            hx_i1: 13,
            hy_i_lo: 11,
            hy_i_hi: 13,
            hy_j0: 12,
            hy_j1: 13,
        };
        let probe2 = DftProbe::new(vec![2.0e9, 2.5e9], dt);
        let mut sim2 = Fdtd::new(
            grid2,
            mat2,
            cpml2,
            dt,
            feed2,
            GaussianSource::new(2.5e9, 1.0),
            ResistiveSource { rs: 50.0 },
            probe2,
            None,
        );
        sim2.port_span = 3;
        for _ in 0..50 {
            sim2.step();
        }
        let ezs: Vec<f32> = (0..3)
            .map(|k| sim2.grid.ez[sim2.grid.ez_idx(12, 12, 10 + k)])
            .collect();
        let spread = ezs.iter().fold(0.0f32, |a, &x| a.max(x))
            - ezs.iter().fold(f32::MAX, |a, &x| a.min(x));
        assert!(
            spread > 1e-9,
            "Norton control should break span uniformity, Ez={ezs:?}"
        );
    }
    /// Parallel k-slab drivers must reproduce the serial drivers
    /// bit-for-bit: same per-cell arithmetic, only the slab
    /// schedule differs. Graded mesh (spacing tables vary per
    /// index), perturbed ca/cb, PEC masks, and deterministic
    /// pseudo-random fields including every boundary/fringe cell;
    /// several H/E/PEC rounds so slab-boundary reads (k±1 planes)
    /// feed back. Odd and degenerate dimensions included.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn parallel_matches_serial_bit_exact() {
        fn axis(n: usize, seed: u32) -> (Vec<f32>, Vec<f32>) {
            // Cell sizes 0.7–1.3 mm, boundaries by cumulative sum.
            let mut state = seed;
            let mut dc = Vec::with_capacity(n);
            for _ in 0..n {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                dc.push((0.7 + 0.6 * ((state >> 8) as f32 / 16_777_216.0)) * 1e-3);
            }
            let mut b = vec![0.0f32];
            for &d in &dc {
                b.push(b.last().unwrap() + d);
            }
            (b, dc)
        }
        fn make(nx: usize, ny: usize, nz: usize) -> (YeeGrid, Materials, f32) {
            let (xb, dxc) = axis(nx, 11);
            let (yb, dyc) = axis(ny, 22);
            let (zb, dzc) = axis(nz, 33);
            let mut g = YeeGrid::new_graded_xyz(nx, ny, xb, dxc, yb, dyc, zb, dzc);
            let dt = g.courant_dt(0.5);
            let mut mat = Materials::vacuum(nx, ny, nz, dt);
            let mut state = 0x1234_5678u32;
            let mut next = move || {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as f32 / 16_777_216.0 // [0, 1)
            };
            for arr in [&mut g.ex, &mut g.ey, &mut g.ez] {
                for v in arr.iter_mut() {
                    *v = next() * 2.0 - 1.0;
                }
            }
            for arr in [&mut g.hx, &mut g.hy, &mut g.hz] {
                for v in arr.iter_mut() {
                    *v = (next() * 2.0 - 1.0) * 2.6e-3;
                }
            }
            for arr in [&mut mat.ca_x, &mut mat.ca_y, &mut mat.ca_z] {
                for v in arr.iter_mut() {
                    *v = 0.95 + 0.05 * next();
                }
            }
            for arr in [&mut mat.cb_x, &mut mat.cb_y, &mut mat.cb_z] {
                for v in arr.iter_mut() {
                    *v *= 0.3 + 0.7 * next();
                }
            }
            for arr in [&mut mat.pec_x, &mut mat.pec_y, &mut mat.pec_z] {
                for (idx, v) in arr.iter_mut().enumerate() {
                    *v = u8::from(idx % 7 == 3);
                }
            }
            (g, mat, dt)
        }
        for (nx, ny, nz) in [(37, 29, 23), (16, 16, 16), (3, 2, 1), (5, 1, 4), (1, 1, 1)] {
            let (mut gs, ms, dt) = make(nx, ny, nz);
            let (mut gp, mp, _) = make(nx, ny, nz);
            for _ in 0..12 {
                update_h_serial(&mut gs, dt);
                update_e_serial(&mut gs, &ms);
                apply_pec(&mut gs, &ms);
                update_h_parallel(&mut gp, dt);
                update_e_parallel(&mut gp, &mp);
                apply_pec(&mut gp, &mp);
            }
            for (name, a, b) in [
                ("ex", &gs.ex, &gp.ex),
                ("ey", &gs.ey, &gp.ey),
                ("ez", &gs.ez, &gp.ez),
                ("hx", &gs.hx, &gp.hx),
                ("hy", &gs.hy, &gp.hy),
                ("hz", &gs.hz, &gp.hz),
            ] {
                assert_eq!(a.len(), b.len(), "{name} len");
                for (idx, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{name}[{idx}] differs at {nx}x{ny}x{nz}: serial {x} vs parallel {y}"
                    );
                }
            }
        }
    }
}
