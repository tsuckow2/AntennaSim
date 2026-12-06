//! Holland/Simpson thin-wire subcell model for a z-directed wire.
//!
//! The wire is an auxiliary 1D transmission-line system coupled
//! bidirectionally to the 3D FDTD grid, with per-unit-length L' and C'
//! from the Holland/Simpson coupling radius R ≈ 0.23·dx:
//! - `L' = mu0 * ln(R/a) / (2*pi)` (inductance per unit length)
//! - `C' = mu0 * eps0 / L'` (capacitance per unit length)
//! where `a` is the physical wire radius. The wire current is advanced
//! by the telegrapher's equation and the node charges by continuity,
//! with a Thévenin source optionally attached at the base node.
//!
//! Two coupling modes (`WireCoupling`) connect the wire to the grid:
//!
//! * `EDeposit` — the original Holland/Simpson form: the wire current
//!   is deposited into the Ez cell at the wire (`Ez -= cb_z·I/(dx·dy)`)
//!   and the EMF is sampled from that same cell. DEFECTIVE on this
//!   grid (2026-11-12, thin-wire-port-comparison.md): the deposit
//!   charges a single Yee cell's capacitance (33.7 fF, ~1.9 kΩ at
//!   2.5 GHz), so the deposited back-EMF cancels the drive and the
//!   wire carries ~100x too little current (it looks like an open
//!   circuit). The self-inductance is double-counted (once via L',
//!   once via the deposited Ez). Retained only for A/B comparison
//!   (`WIRE_COUPLING=edeposit`).
//! * `Ampere` (EXPERIMENTAL, unstable as of 2026-11-12 — opt-in
//!   only, `WIRE_COUPLING=ampere`; do NOT make it the default) — the
//!   H-field (Ampère) form: the wire current is NOT deposited into
//!   any Ez cell. Instead (a) the wire current's magnetic field is added to the four H components circulating
//!   around each wire segment (the H-update, Ampère's law — the
//!   magnetic energy then carries the self-inductance from the
//!   coupling radius R outward, while L' carries it from the wire
//!   radius a to R, so the two do not double-count); (b) the E-field
//!   along the wire is set by the wire's node voltages
//!   (`Ez = (V_tail − V_head)/dz` per segment), never by the FDTD
//!   E-update; (c) the EMF driving the telegrapher update is sampled
//!   from the four neighbouring Ez cells, MINUS the wire's own
//!   radiated self-field `Ez_rad = q_rad·(1/dx + 1/dy)/(4π·ε₀·R)`
//!   (q_rad = ∫I dt per segment), plus the explicit voltage drop
//!   `V_tail − V_head` — the neighbours' Ez does NOT contain the
//!   voltage gradient, so the voltage term must be added (with it
//!   removed the current is exactly zero). The self-field subtraction
//!   is essential: the H-coupling's loop H integrates through the
//!   E-update to a capacitive self-field at the neighbours (~10 kΩ
//!   at 2.5 GHz — the E-deposit choke routed through H), and its curl
//!   is positive outside the loop (the neighbours) while the
//!   back-EMF is negative inside it (the centre cell), so feeding it
//!   back gives I += G·I with G ≈ +0.41 (non-finite by step ~165).
//!   (d) An H-update exclusion subtracts the wire cells'
//!   Ez-gradient contribution from the loop H components, so the
//!   imposed Ez cannot drive H through Faraday's law. DESPITE (c)
//!   and (d) the form is UNSTABLE: the subtraction removes only
//!   part of the positive feedback (G ≈ +0.22 with it, ≈ +0.11
//!   with twice it — a secondary loop, likely the wire's H driving
//!   Ey/Ex, sets a floor the subtraction cannot remove). Measured:
//!   non-finite by step ~161–362 on a small vacuum grid and NaN on
//!   the full Snyder probe with CPML. See
//!   thin-wire-ampere-rework.md for the full record. The E-deposit
//!   form stays the default until this is fixed.
//!
//! The wire is NOT a PEC cell in either mode. The Ez field at the wire
//! location evolves normally in `EDeposit` mode (with the wire current
//! deposited as a source term); in `Ampere` mode it is imposed from
//! the node voltages after each E-update.
//!
//! Reference: Holland & Simpson, "Finite-difference analysis of EMP
//! coupling to thin struts and wires," IEEE Trans. EMC, 1981.

use crate::grid::YeeGrid;
use crate::material::Materials;

/// Physical constants.
const MU0: f32 = 1.25663706212e-6;
const EPS0: f32 = 8.8541878128e-12;

/// How the thin wire couples to the 3D grid.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WireCoupling {
    /// Original Holland/Simpson E-deposit form (default, stable):
    /// the deposit charges a single cell's capacitance and chokes
    /// the wire (see module docs), but the form is numerically
    /// stable and is what bench v6.29 runs.
    EDeposit,
    /// H-field (Ampère) form (EXPERIMENTAL, unstable as of
    /// 2026-11-12 — see the module docs and
    /// thin-wire-ampere-rework.md): the wire current enters the
    /// H-field circulation around the wire column and the E-field
    /// along the wire is set by the node voltages. Opt-in only
    /// (`WIRE_COUPLING=ampere`); do not make it the default until
    /// it is proven stable and draws current.
    Ampere,
}

impl WireCoupling {
    /// Coupling mode from the environment: `WIRE_COUPLING=ampere`
    /// selects the experimental Ampère form; anything else
    /// (including unset) selects the E-deposit form (the stable
    /// default — the Ampère form is unstable as of 2026-11-12, see
    /// the module docs and thin-wire-ampere-rework.md, so it is
    /// opt-in only).
    pub fn from_env() -> Self {
        match std::env::var("WIRE_COUPLING").as_deref() {
            Ok("ampere") => WireCoupling::Ampere,
            _ => WireCoupling::EDeposit,
        }
    }
}

/// Thin-wire model for a z-directed wire using the Holland/Simpson formulation.
pub struct ThinWire {
    /// Ez index of the wire (i0, j0).
    pub i0: usize,
    /// Ez index of the wire (i0, j0).
    pub j0: usize,
    /// First k-index of the wire (inclusive).
    pub k_lo: usize,
    /// Last k-index of the wire (inclusive).
    pub k_hi: usize,
    /// Physical wire radius in meters.
    pub radius: f32,
    /// Number of wire segments (one per Ez cell).
    pub n_segments: usize,
    /// Number of wire nodes (segments + 1).
    pub n_nodes: usize,
    /// Segment inductance (L' * dz) in Henries.
    pub seg_inductance: f32,
    /// Node capacitance (C' * dz) in Farads (for interior nodes).
    pub node_capacitance: f32,
    /// Wire currents at half-step (one per segment), in Amperes.
    /// Positive = flowing in +z (upward).
    pub currents: Vec<f32>,
    /// Node charges at integer step (one per node), in Coulombs.
    pub charges: Vec<f32>,
    /// Per-step current change (one per segment), in Amperes:
    /// `d_currents[s] = I_s^{n+1/2} − I_s^{n−1/2}` from the most
    /// recent `update_current` call. The Ampère H-coupling adds
    /// `d_currents[s] / (2πR)` to the H components around segment s.
    pub d_currents: Vec<f32>,
    /// Accumulated charge per segment (one per segment), in Coulombs:
    /// `q_rad[s] = ∫ I_s dt` up to the current step. Ampère mode
    /// only: the neighbours' Ez contains the wire's own radiated
    /// field, which the H-coupling + E-update integrate to
    /// `Ez_rad = q_rad·(1/dx + 1/dy)/(4π·ε₀·R)` — a capacitive
    /// self-field (~10 kΩ at 2.5 GHz for the Snyder wire) that must
    /// be SUBTRACTED from the sampled EMF, or the neighbours' Ez
    /// feeds the current back with positive gain (the loop
    /// `I += G·I` grows as (1+G)^n for any G > 0; measured G ≈ +0.41,
    /// i.e. 1.41^165 ≈ 10^24 by step 165). Subtracting it leaves the
    /// incident field. (The subtraction alone does not stabilise
    /// the form — see thin-wire-ampere-rework.md.) Updated in
    /// `update_current` AFTER the EMF sampling (the sampled E^n
    /// carries the charge up to the previous step).
    pub q_rad: Vec<f32>,
    /// Coupling mode (see `WireCoupling`): how the wire talks to the
    /// grid. Default `Ampere`; `Fdtd::new` overrides from the
    /// `WIRE_COUPLING` environment variable.
    pub coupling: WireCoupling,
    /// Holland/Simpson coupling radius R = 0.23·dx (m). The wire's
    /// azimuthal H-field at R is I/(2πR); L' carries the inductance
    /// from the wire radius a to R, the grid's H-field from R outward.
    pub r_coupling: f32,
    /// Cell sizes (for deposition).
    dx: f32,
    dy: f32,
    dz: f32,
    /// If true, the top node is tied to 0V (PEC termination, e.g., patch).
    /// If false, the top is open (current = 0 at the end).
    pub top_pec: bool,
    /// Resistance of a Thévenin source attached at the base node
    /// (node 0), if any. The source injects `(feed_vs - V_0)/feed_rs`
    /// into node 0; see `update_current`. Set by the solver from its
    /// `ResistiveSource`; `None` leaves node 0 a free charge node.
    pub feed_rs: Option<f32>,
    /// Source voltage for the current step (set by the solver before
    /// each `update_current` call when `feed_rs` is `Some`).
    pub feed_vs: f32,
}

impl ThinWire {
    /// Create a Holland/Simpson thin-wire model.
    ///
    /// * `i0, j0`: Ez indices of the wire axis.
    /// * `k_lo, k_hi`: inclusive k-range of the wire (one segment per k).
    /// * `dx, dy, dz`: cell sizes in meters.
    /// * `radius`: physical wire radius in meters.
    /// * `top_pec`: if true, the top node voltage is fixed at 0 (wire
    ///   terminates on a PEC like a patch); if false, the top is open.
    pub fn new(
        i0: usize,
        j0: usize,
        k_lo: usize,
        k_hi: usize,
        dx: f32,
        dy: f32,
        dz: f32,
        radius: f32,
        top_pec: bool,
    ) -> Self {
        assert!(k_hi >= k_lo, "wire must span at least one cell");
        let n_segments = k_hi - k_lo + 1;
        let n_nodes = n_segments + 1;

        // Coupling distance: equivalent radius of the Yee cell.
        // For a square cell, R ≈ 0.23 * dx (Holland & Simpson).
        let r_coupling = 0.23 * dx;
        assert!(
            radius < r_coupling,
            "wire radius must be below coupling distance"
        );

        // Per-unit-length parameters.
        let l_prime = MU0 * (r_coupling / radius).ln() / (2.0 * std::f32::consts::PI);
        let c_prime = MU0 * EPS0 / l_prime;

        // Length-integrated coefficients.
        let seg_inductance = l_prime * dz;
        let node_capacitance = c_prime * dz;

        Self {
            i0,
            j0,
            k_lo,
            k_hi,
            radius,
            n_segments,
            n_nodes,
            seg_inductance,
            node_capacitance,
            currents: vec![0.0; n_segments],
            charges: vec![0.0; n_nodes],
            d_currents: vec![0.0; n_segments],
            q_rad: vec![0.0; n_segments],
            coupling: WireCoupling::EDeposit,
            r_coupling,
            dx,
            dy,
            dz,
            top_pec,
            feed_rs: None,
            feed_vs: 0.0,
        }
    }

    /// Node voltage in Volts. The top node is 0V if `top_pec`.
    fn node_voltage(&self, n: usize) -> f32 {
        if self.top_pec && n == self.n_nodes - 1 {
            0.0
        } else {
            self.charges[n] / self.node_capacitance
        }
    }

    /// Advance the wire current by one step (half-step update).
    ///
    /// Samples the EMF, updates `currents` to the next half-step, and
    /// updates `charges` via continuity. In `Ampere` mode it also
    /// adds the wire current's magnetic field to the four H
    /// components circulating around each segment (so the grid takes
    /// `&mut`); in `EDeposit` mode the grid is only read here and the
    /// caller must deposit the current into Ez afterwards
    /// (`deposit_current`).
    ///
    /// EMF sampling and current update, by coupling mode:
    /// * `EDeposit`: the classic Holland/Simpson form — the EMF is the
    ///   wire cell's own Ez times the local dz, and the current
    ///   update is `I += dt/L·(EMF + V_tail − V_head)`. The deposit
    ///   charges the cell capacitance, so this form is choked (see
    ///   the module docs); a self-field subtraction was tried and
    ///   reverted (it destabilises the form).
    /// * `Ampere`: the EMF is the average Ez of the four cells
    ///   neighbouring the wire column, MINUS the wire's own radiated
    ///   self-field `Ez_rad = q_rad·(1/dx + 1/dy)/(4π·ε₀·R)`,
    ///   times the local dz, and the current update is the classic
    ///   `I += dt/L·(EMF + V_tail − V_head)`. The neighbours' Ez
    ///   does NOT contain the wire's own voltage gradient (that lives
    ///   in the wire cells' imposed Ez), so the voltage term must be
    ///   added explicitly — with it removed the current is exactly
    ///   zero (proven 2026-11-12). The self-field subtraction is
    ///   essential: the H-coupling's loop H integrates through the
    ///   E-update to a capacitive self-field at the neighbours (~10 kΩ
    ///   at 2.5 GHz for the Snyder wire — the E-deposit choke routed
    ///   through H), and its curl is POSITIVE outside the loop (the
    ///   neighbours) while the back-EMF is negative inside it (the
    ///   centre cell), so feeding it back gives I += G·I with
    ///   G ≈ +0.41, growing as 1.41^n (non-finite by step ~165).
    ///   Subtracting Ez_rad leaves the incident field. Sampling the
    ///   wire's own cell is forbidden here: in Ampère mode that
    ///   cell's Ez is imposed from the node voltages
    ///   (`deposit_current`), so sampling it would feed the wire's
    ///   own voltage drop back as the EMF.
    ///
    /// H-coupling (`Ampere` mode only): after the current update, for
    /// each segment the change `dI = I^{n+1/2} − I^{n−1/2}` adds
    /// `dI/(2πR)` to the four H components of the loop the E-update
    /// uses for that segment's Ez cell — Hx(i0,j0,k) and Hy(i0,j0,k)
    /// with a minus sign, Hx(i0,j0−1,k) and Hy(i0−1,j0,k) with a plus
    /// sign (right-hand rule for a +z current: the field circles
    /// counter-clockwise viewed from above, so Hx is −x north of the
    /// wire and +x south of it, Hy is +y east and −y west). The
    /// increment form (not an assignment) keeps a steady current's
    /// H-field steady: the H components track the wire's field as I
    /// changes, while the incident/radiated field still evolves by
    /// Faraday's law. Only the change is added, so a steady I adds
    /// nothing and the coupling cannot run away.
    ///
    /// When a Thévenin source is attached at the base node
    /// (`feed_rs = Some(Rs)`, `feed_vs` set for this step), node 0's
    /// charge update is NOT the free continuity step: the source
    /// injects `I_feed = (Vs - V_0)/Rs` into node 0, so
    /// `C dV_0/dt = I_feed - I_0`, integrated with the source term
    /// backward-Euler (implicit in V_0, explicit in I_0):
    /// `V_0^{n+1} = (C V_0^n/dt + Vs/Rs - I_0) / (C/dt + 1/Rs)`.
    /// This replaces the historical approach of overwriting the gap
    /// cell's Ez with `Vs - I*Rs` after the deposit: the overwrite
    /// ERASED the bottom segment's just-deposited current kick every
    /// step, breaking field<->wire power balance at the feed segment
    /// and pumping the wire's top discrete mode (growth ~5.1/ns even
    /// at Rs = 0, ~8.2/ns at Rs = 50, rate independent of dt — a
    /// semi-discrete coupling instability, measured 2026-10-15).
    /// With the source on the node, the field in the gap cell evolves
    /// naturally (E update + deposit) and nothing is discarded.
    ///
    /// Returns `(I_bottom, V_base)`: the bottom-segment current
    /// (terminal current, +z upward) and the base-node voltage after
    /// the charge update (the terminal voltage the source sees).
    pub fn update_current(&mut self, grid: &mut YeeGrid, dt: f32) -> (f32, f32) {
        let dt_over_l = dt / self.seg_inductance;

        // 1. Sample EMF and update currents.
        for s in 0..self.n_segments {
            let k = self.k_lo + s;
            let dz_k = grid.dzc[k];
            let i_old = self.currents[s];
            match self.coupling {
                WireCoupling::EDeposit => {
                    // The wire cell's own Ez (E^n) times dz. The
                    // deposit charges the cell capacitance (C_cell =
                    // ε·dx·dy/dz, 33.7 fF for the Snyder wire cells),
                    // so the cell's Ez contains a back-EMF that
                    // cancels the drive (the choke: ~1.9 kΩ per
                    // segment at 2.5 GHz) and the wire carries ~100x
                    // too little current. Subtracting that self-field
                    // (Ez_self = −q_rad/(ε₀·dx·dy)) was tried
                    // 2026-11-12 and REVERTED: it removes the
                    // negative feedback that stabilises this form,
                    // and the wire goes non-finite by step ~248 (the
                    // radiated field, which the subtraction does not
                    // remove, feeds back positively). The choke is
                    // therefore a known, stable defect of this form,
                    // not something to subtract away here. See
                    // thin-wire-ampere-rework.md.
                    let ez_idx = grid.ez_idx(self.i0, self.j0, k);
                    let emf = grid.ez[ez_idx] * dz_k;
                    let v_tail = self.node_voltage(s);
                    let v_head = self.node_voltage(s + 1);
                    self.currents[s] += dt_over_l * (emf + v_tail - v_head);
                }
                WireCoupling::Ampere => {
                    // EMF from the four neighbouring Ez cells (E^n):
                    // the incident + radiated field. The neighbours'
                    // Ez does NOT contain the wire's own voltage
                    // gradient (that lives in the wire cells' imposed
                    // Ez and does not reach the neighbours except
                    // through the H-field — proven 2026-11-12: with
                    // the voltage term removed the current is exactly
                    // zero), so the voltage drop along the segment
                    // must be added explicitly. The classic
                    // telegrapher drive, no double-counting: the
                    // neighbours' Ez is the external field, V_tail −
                    // V_head is the wire's own drop.
                    //
                    // SELF-FIELD SUBTRACTION (2026-11-12): the
                    // neighbours' Ez also contains the wire's own
                    // radiated field. The H-coupling sets the loop H
                    // to I/(2πR); the E-update integrates its curl
                    // at the neighbours to
                    //   Ez_rad = q_rad·(1/dx + 1/dy)/(4π·ε₀·R),
                    // a capacitive self-field (~10 kΩ at 2.5 GHz for
                    // the Snyder wire — the E-deposit choke routed
                    // through H). Its sign is POSITIVE feedback: the
                    // loop H's curl is negative inside the loop (the
                    // centre cell, where the back-EMF lives) but
                    // positive outside it (the neighbours). Feeding
                    // it back gives I += G·I with G ≈ +0.41, which
                    // grows as 1.41^n (non-finite by step ~165).
                    // Subtracting Ez_rad leaves the incident field,
                    // so the current is driven by the patch's
                    // response and the wire's own drop only. q_rad
                    // is the charge up to the previous step, matching
                    // the E^n the EMF is sampled from. Assumes the
                    // neighbouring cells are air (ε₀) — true for the
                    // Snyder wire (air gap between ground and patch).
                    let mut ez_sum = 0.0f32;
                    let mut ez_cnt = 0u32;
                    for (di, dj) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                        let ii = self.i0 as isize + di;
                        let jj = self.j0 as isize + dj;
                        if ii >= 0
                            && jj >= 0
                            && (ii as usize) < grid.nx
                            && (jj as usize) < grid.ny
                        {
                            ez_sum +=
                                grid.ez[grid.ez_idx(ii as usize, jj as usize, k)];
                            ez_cnt += 1;
                        }
                    }
                    let ez_avg = if ez_cnt > 0 {
                        ez_sum / ez_cnt as f32
                    } else {
                        0.0
                    };
                    let ez_self = self.q_rad[s] * (1.0 / self.dx + 1.0 / self.dy)
                        / (4.0 * std::f32::consts::PI * EPS0 * self.r_coupling);
                    let emf = (ez_avg - ez_self) * dz_k;
                    let v_tail = self.node_voltage(s);
                    let v_head = self.node_voltage(s + 1);
                    self.currents[s] += dt_over_l * (emf + v_tail - v_head);
                }
            }
            self.d_currents[s] = self.currents[s] - i_old;
        }

        // 1a. Ampère H-update exclusion: the imposed Ez at the wire
        // cells must not drive H through Faraday's law. update_h has
        // just added c·(Ez gradient) to the four loop components; the
        // wire cells' Ez there is the imposed voltage gradient
        // (deposit_current, previous step), so the gradient drives a
        // spurious H that feeds the neighbours' Ez, the EMF, the
        // current, and the voltage — a three-integrator loop
        // (V_drop → Ez_wire → H → Ez_neighbour → I → V_drop) whose
        // per-step gain product is ~1.8e-4, 4th root ~0.115/step
        // (the residual blow-up after the self-field subtraction).
        // Subtract the Ez-gradient contribution update_h added, so
        // the loop H comes only from the H-coupling (the wire's
        // current) plus the incident field (Ey/Ex z-derivatives,
        // which are NOT removed). This is the correction-form
        // formula (c = dt/μ₀ with μ₀ = 4e-7·π, exactly as update_h
        // computes it); exact for the production CPML, and for ADE
        // interior points, where stretch() is the identity. Uses
        // E^n — grid.ez is still E^n here. Skipped at the domain
        // edge, like the H-coupling.
        if self.coupling == WireCoupling::Ampere && self.i0 > 0 && self.j0 > 0 {
            let mu0 = 4.0e-7 * std::f32::consts::PI;
            let c = dt / mu0;
            let (nx, ny) = (grid.nx, grid.ny);
            for s in 0..self.n_segments {
                let k = self.k_lo + s;
                let ez_w = grid.ez[grid.ez_idx(self.i0, self.j0, k)];
                // North Hx(i0,j0,k): update_h added
                // +c·(Ez_north − Ez_wire)·idyn[j0+1].
                let ez_n = if self.j0 + 1 < ny {
                    grid.ez[grid.ez_idx(self.i0, self.j0 + 1, k)]
                } else {
                    0.0
                };
                let hx_n = grid.hx_idx(self.i0, self.j0, k);
                grid.hx[hx_n] -= c * (ez_n - ez_w) * grid.idyn[(self.j0 + 1).min(ny)];
                // South Hx(i0,j0−1,k): +c·(Ez_wire − Ez_south)·idyn[j0].
                let ez_s = grid.ez[grid.ez_idx(self.i0, self.j0 - 1, k)];
                let hx_s = grid.hx_idx(self.i0, self.j0 - 1, k);
                grid.hx[hx_s] -= c * (ez_w - ez_s) * grid.idyn[self.j0];
                // East Hy(i0,j0,k): update_h added
                // −c·(Ez_east − Ez_wire)·idxn[i0+1].
                let ez_e = if self.i0 + 1 < nx {
                    grid.ez[grid.ez_idx(self.i0 + 1, self.j0, k)]
                } else {
                    0.0
                };
                let hy_e = grid.hy_idx(self.i0, self.j0, k);
                grid.hy[hy_e] += c * (ez_e - ez_w) * grid.idxn[(self.i0 + 1).min(nx)];
                // West Hy(i0−1,j0,k): −c·(Ez_wire − Ez_west)·idxn[i0].
                let ez_wst = grid.ez[grid.ez_idx(self.i0 - 1, self.j0, k)];
                let hy_w = grid.hy_idx(self.i0 - 1, self.j0, k);
                grid.hy[hy_w] += c * (ez_w - ez_wst) * grid.idxn[self.i0];
            }
        }

        // 1b. Ampère H-coupling: the wire current's magnetic field
        // enters the H-update (the grid's H is H^{n+1/2} here —
        // update_current runs after update_h and before update_e).
        // Per segment, add dI/(2πR) to the four loop components (see
        // the doc comment above for the signs). Skipped when the wire
        // is at the domain edge (no loop to couple to).
        if self.coupling == WireCoupling::Ampere && self.i0 > 0 && self.j0 > 0 {
            let h_coef = 1.0 / (2.0 * std::f32::consts::PI * self.r_coupling);
            for s in 0..self.n_segments {
                let k = self.k_lo + s;
                let dh = self.d_currents[s] * h_coef;
                if dh != 0.0 {
                    // North (−x) / south (+x) Hx, east (+y) / west (−y) Hy.
                    let hx_n = grid.hx_idx(self.i0, self.j0, k);
                    let hx_s = grid.hx_idx(self.i0, self.j0 - 1, k);
                    let hy_e = grid.hy_idx(self.i0, self.j0, k);
                    let hy_w = grid.hy_idx(self.i0 - 1, self.j0, k);
                    grid.hx[hx_n] -= dh;
                    grid.hx[hx_s] += dh;
                    grid.hy[hy_e] += dh;
                    grid.hy[hy_w] -= dh;
                }
            }
        }

        // 1c. Self-field charge accumulation: q_rad[s] += dt·I_s
        // for the Ampère self-field subtraction in the next step's
        // EMF sampling. (E-deposit mode does not use q_rad — its
        // self-field subtraction was tried and reverted, see the
        // E-deposit branch above.) Done AFTER the sampling above so
        // the E^n just sampled matches the charge up to the previous
        // step.
        if self.coupling == WireCoupling::Ampere {
            for s in 0..self.n_segments {
                self.q_rad[s] += dt * self.currents[s];
            }
        }

        // 2. Update charges via continuity.
        //    q^{n+1} = q^n - dt * (I_out - I_in)
        let mut dq = vec![0.0f32; self.n_nodes];
        for n in 0..self.n_nodes {
            let i_out = if n < self.n_segments {
                self.currents[n]
            } else {
                0.0
            };
            let i_in = if n > 0 {
                self.currents[n - 1]
            } else {
                0.0
            };
            dq[n] = -dt * (i_out - i_in);
        }
        // Don't accumulate charge on the PEC-terminated top node.
        if self.top_pec {
            dq[self.n_nodes - 1] = 0.0;
            self.charges[self.n_nodes - 1] = 0.0;
        }
        for n in 0..self.n_nodes {
            if n == 0 && self.feed_rs.is_some() {
                continue; // node 0 handled by the source solve below
            }
            self.charges[n] += dq[n];
        }
        // Thévenin source at the base node (replaces node 0's free
        // continuity step): solve
        // C*(V0^{n+1} - V0^n)/dt = (Vs - V0^{n+1})/Rs - I_0^{n+1/2}.
        if let Some(rs) = self.feed_rs {
            let c = self.node_capacitance;
            if rs <= 0.0 {
                // Ideal voltage source: the base node is pinned to Vs.
                self.charges[0] = c * self.feed_vs;
            } else {
                let v0_n = self.charges[0] / c;
                let v0_new = (c * v0_n / dt + self.feed_vs / rs - self.currents[0])
                    / (c / dt + 1.0 / rs);
                self.charges[0] = c * v0_new;
            }
        }

        // Return the terminal pair: bottom-segment current and the
        // base-node voltage after the update.
        (self.currents[0], self.node_voltage(0))
    }

    /// Couple the wire state back into the grid after the FDTD E-update.
    ///
    /// * `EDeposit`: deposit the wire current into the Ez field as a
    ///   current source: `Ez -= cb_z * I / (dx * dy)` for each wire
    ///   segment, where `cb_z` is the segment cell's own Ampère
    ///   coefficient (dt/ε_cell). Depositing with ε0 instead (the
    ///   pre-2026-10-15 form) over-kicks dielectric cells by εr; the
    ///   cb_z form is the consistent one (for the Snyder geometry the
    ///   wire cells are air, so the two forms coincide there).
    /// * `Ampere`: NO deposit. Instead impose the E-field along the
    ///   wire from the node voltages: `Ez = (V_tail − V_head)/dz`
    ///   per segment, overwriting whatever the E-update computed for
    ///   the wire cells. The wire cells' Ez is a constraint (the
    ///   voltage gradient along the conductor), not a dynamic field —
    ///   the E-update's value for those cells would be the
    ///   self-capacitance field the Ampère form exists to avoid. The
    ///   neighbouring cells keep their E-update values (they carry
    ///   the radiated field). Must run after the E-update (and after
    ///   the CPML-E correction, which does not touch the wire cells —
    ///   the wire is deep inside the domain) and before the next
    ///   H-update, so the next H-update sees the imposed Ez.
    pub fn deposit_current(&self, grid: &mut YeeGrid, mat: &Materials) {
        match self.coupling {
            WireCoupling::EDeposit => {
                let inv_area = 1.0 / (self.dx * self.dy);
                for s in 0..self.n_segments {
                    let k = self.k_lo + s;
                    let ez_idx = grid.ez_idx(self.i0, self.j0, k);
                    grid.ez[ez_idx] -= mat.cb_z[ez_idx] * inv_area * self.currents[s];
                }
            }
            WireCoupling::Ampere => {
                for s in 0..self.n_segments {
                    let k = self.k_lo + s;
                    let ez_idx = grid.ez_idx(self.i0, self.j0, k);
                    grid.ez[ez_idx] =
                        (self.node_voltage(s) - self.node_voltage(s + 1)) / grid.dzc[k];
                }
            }
        }
    }

    /// Advance the wire state by one step, coupled to the E-field.
    ///
    /// DEPRECATED: Use `update_current` + `deposit_current` separately to
    /// ensure the deposition happens at the correct point in the leapfrog
    /// sequence (after the FDTD E-update, not before).
    pub fn step(&mut self, grid: &mut YeeGrid, mat: &Materials, dt: f32) -> f32 {
        let (i, _) = self.update_current(grid, dt);
        self.deposit_current(grid, mat);
        i
    }

    /// Maximum stable timestep for the wire subsystem alone.
    /// From the reference: dt_max = 2 / omega_max, where omega_max is the
    /// highest eigenfrequency of the coupled wire operator.
    /// For a uniform wire, this is approximately dz / v_wire, where
    /// v_wire = 1/sqrt(L'C') is the wave speed on the wire.
    pub fn max_stable_dt(&self) -> f32 {
        let l_prime = self.seg_inductance / self.dz;
        let c_prime = self.node_capacitance / self.dz;
        let v_wire = 1.0 / (l_prime * c_prime).sqrt();
        // CFL for the 1D wave equation: dt < dz / v.
        // Use a safety factor of 0.9.
        0.9 * self.dz / v_wire
    }

    /// Total wire energy (for validation): 0.5*L*I^2 + 0.5*q^2/C.
    pub fn energy(&self) -> f32 {
        let mut e = 0.0;
        for &i in &self.currents {
            e += 0.5 * self.seg_inductance * i * i;
        }
        for n in 0..self.n_nodes {
            if !(self.top_pec && n == self.n_nodes - 1) {
                e += 0.5 * self.charges[n] * self.charges[n] / self.node_capacitance;
            }
        }
        e
    }

    /// Reset the wire state (zero currents and charges).
    pub fn reset(&mut self) {
        for i in &mut self.currents {
            *i = 0.0;
        }
        for q in &mut self.charges {
            *q = 0.0;
        }
        for d in &mut self.d_currents {
            *d = 0.0;
        }
        for q in &mut self.q_rad {
            *q = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_parameters_positive() {
        let tw = ThinWire::new(10, 10, 5, 8, 0.5e-3, 0.5e-3, 0.525e-3, 0.1e-3, true);
        assert!(tw.seg_inductance > 0.0);
        assert!(tw.node_capacitance > 0.0);
        assert_eq!(tw.n_segments, 4);
        assert_eq!(tw.n_nodes, 5);
    }

    #[test]
    fn wire_wave_speed_near_c() {
        // The wave speed on the wire should be close to c (it's in vacuum).
        let tw = ThinWire::new(10, 10, 5, 8, 0.5e-3, 0.5e-3, 0.525e-3, 0.1e-3, true);
        let l_prime = tw.seg_inductance / 0.525e-3;
        let c_prime = tw.node_capacitance / 0.525e-3;
        let v = 1.0 / (l_prime * c_prime).sqrt();
        let c = 1.0 / (MU0 * EPS0).sqrt();
        // Should be within 1% of c (the model is quasi-static, not exact).
        assert!((v - c).abs() / c < 0.01, "v={} c={}", v, c);
    }

    #[test]
    fn top_pec_voltage_zero() {
        let mut tw = ThinWire::new(10, 10, 5, 6, 0.5e-3, 0.5e-3, 0.525e-3, 0.1e-3, true);
        tw.charges[2] = 1e-12; // Try to put charge on top node
        assert_eq!(tw.node_voltage(2), 0.0);
        // Interior node has non-zero voltage
        tw.charges[1] = 1e-12;
        assert!(tw.node_voltage(1) != 0.0);
    }

    #[test]
    fn base_source_charges_wire_to_vs() {
        // DC Thévenin source at the base node, no field: the wire
        // equalizes to Vs with zero steady current (open at DC into
        // node capacitances; top node is PEC here, which pins the far
        // end to 0 — so instead use top_pec = false and check V_0
        // rises toward Vs while I_0 stays small after transients).
        let mut grid = YeeGrid::new(8, 8, 12, 0.5e-3, 0.5e-3, 0.525e-3);
        let mut tw = ThinWire::new(4, 4, 4, 6, 0.5e-3, 0.5e-3, 0.525e-3, 0.1e-3, false);
        tw.feed_rs = Some(50.0);
        tw.feed_vs = 1.0;
        let dt = 1e-13;
        let mut v = 0.0;
        for _ in 0..200_000 {
            let (_, vv) = tw.update_current(&mut grid, dt);
            v = vv;
        }
        assert!((v - 1.0).abs() < 1e-4, "V_base should settle to Vs=1, got {v}");
    }

    #[test]
    fn max_stable_dt_positive() {
        let tw = ThinWire::new(10, 10, 5, 8, 0.5e-3, 0.5e-3, 0.525e-3, 0.1e-3, true);
        let dt_max = tw.max_stable_dt();
        assert!(dt_max > 0.0);
        // Should be on the order of dz/c ≈ 1.75ps
        assert!(dt_max < 10e-12 && dt_max > 0.1e-12, "dt_max={}", dt_max);
    }

    #[test]
    fn ampere_h_coupling_signs_and_magnitude() {
        // A known EMF on one segment (neighbours' Ez) must change that
        // segment's current by dt/L·EMF and add dI/(2πR) to the four
        // loop H components with the right-hand-rule signs (Hx north
        // −, Hx south +, Hy east +, Hy west −). The other segments
        // (zero EMF) must leave their H components untouched.
        let mut grid = YeeGrid::new(10, 10, 30, 1.0e-3, 1.0e-3, 1.0e-3);
        let mut tw = ThinWire::new(5, 5, 5, 8, 1.0e-3, 1.0e-3, 1.0e-3, 0.1e-3, false);
        tw.coupling = WireCoupling::Ampere;
        assert_eq!(tw.coupling, WireCoupling::Ampere);
        let dt = 0.5e-12;
        // Drive segment 1 (k=6) only: all four neighbours' Ez = 1000 V/m.
        for (di, dj) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let idx = grid.ez_idx((5isize + di) as usize, (5isize + dj) as usize, 6);
            grid.ez[idx] = 1000.0;
        }
        // Set the wire cell's own Ez to 1000 V/m as well, so the
        // H-update exclusion (which subtracts the Ez-gradient
        // contribution from the loop H) sees a zero gradient and is a
        // no-op here — this test isolates the H-coupling, not the
        // exclusion.
        let wire_idx = grid.ez_idx(5, 5, 6);
        grid.ez[wire_idx] = 1000.0;
        let (i_bot, _) = tw.update_current(&mut grid, dt);
        let _ = i_bot;
        // dI for segment 1: dt/L·(1000·dz); the rest are zero.
        let want_di = dt / tw.seg_inductance * 1000.0 * 1.0e-3;
        assert!((tw.d_currents[1] - want_di).abs() / want_di < 1e-6,
                "dI[1]={} want {}", tw.d_currents[1], want_di);
        for s in [0usize, 2, 3] {
            assert_eq!(tw.d_currents[s], 0.0, "dI[{s}] should be zero");
        }
        // H-coupling: dI/(2πR) with R = 0.23·dx.
        let h = want_di / (2.0 * std::f32::consts::PI * tw.r_coupling);
        let tol = h * 1e-6 + 1e-12;
        assert!((grid.hx[grid.hx_idx(5, 5, 6)] - (-h)).abs() < tol,
                "Hx north: {} want {}", grid.hx[grid.hx_idx(5, 5, 6)], -h);
        assert!((grid.hx[grid.hx_idx(5, 4, 6)] - h).abs() < tol,
                "Hx south: {} want {}", grid.hx[grid.hx_idx(5, 4, 6)], h);
        assert!((grid.hy[grid.hy_idx(5, 5, 6)] - h).abs() < tol,
                "Hy east: {} want {}", grid.hy[grid.hy_idx(5, 5, 6)], h);
        assert!((grid.hy[grid.hy_idx(4, 5, 6)] - (-h)).abs() < tol,
                "Hy west: {} want {}", grid.hy[grid.hy_idx(4, 5, 6)], -h);
        // No H change at the other segments' loops.
        assert_eq!(grid.hx[grid.hx_idx(5, 5, 5)], 0.0);
        assert_eq!(grid.hy[grid.hy_idx(5, 5, 7)], 0.0);
    }

    #[test]
    fn ampere_ez_imposed_from_node_voltages() {
        // In Ampère mode deposit_current imposes Ez = (V_tail −
        // V_head)/dz per segment, overwriting the E-update's value.
        let mut grid = YeeGrid::new(10, 10, 30, 1.0e-3, 1.0e-3, 1.0e-3);
        let mut tw = ThinWire::new(5, 5, 5, 8, 1.0e-3, 1.0e-3, 1.0e-3, 0.1e-3, false);
        tw.coupling = WireCoupling::Ampere;
        assert_eq!(tw.coupling, WireCoupling::Ampere);
        // V_n = n volts (charges[n] = C·n); top node is NOT pec here.
        let c = tw.node_capacitance;
        for n in 0..tw.n_nodes {
            tw.charges[n] = c * n as f32;
        }
        // Poison the wire cells' Ez so the test can tell an overwrite
        // from a no-op.
        for s in 0..tw.n_segments {
            let idx = grid.ez_idx(5, 5, 5 + s);
            grid.ez[idx] = 12345.0;
        }
        let mat = Materials::vacuum(10, 10, 30, 1.0e-12);
        tw.deposit_current(&mut grid, &mat);
        for s in 0..tw.n_segments {
            let got = grid.ez[grid.ez_idx(5, 5, 5 + s)];
            // V_s − V_{s+1} = −1 V over dz = 1 mm → Ez = −1000 V/m.
            assert!((got - (-1000.0)).abs() < 1e-3, "segment {s}: Ez={got}");
        }
    }

    #[test]
    fn edeposit_wire_stable_and_choked() {
        // The 2026-11-12 defect, as a regression test: the same small
        // driven wire (source Rs=50, top pinned to 0 V, no patch) run
        // through the FDTD loop in E-deposit mode must stay finite
        // and draw only the choked current (the deposit's back-EMF
        // cancels the drive): max|I| of order 1e-4 A, not the ~0.02 A
        // a live wire would carry. (The Ampère form was meant to fix
        // this, but it is unstable — non-finite by step ~161–362 on
        // this grid — so no Ampère draw assertion is made here; see
        // thin-wire-ampere-rework.md. The two Ampère mechanics tests
        // above cover the H-coupling signs and the Ez-impose in
        // isolation.)
        use crate::solver::{apply_pec, update_e, update_h};
        fn run(coupling: WireCoupling, steps: usize) -> (f32, f32) {
            let mut grid = YeeGrid::new(12, 12, 16, 0.5e-3, 0.5e-3, 0.5e-3);
            let dt = grid.courant_dt(0.2);
            let mat = Materials::vacuum(12, 12, 16, dt);
            let mut tw = ThinWire::new(6, 6, 4, 10, 0.5e-3, 0.5e-3, 0.5e-3, 0.1e-3, true);
            tw.coupling = coupling;
            tw.feed_rs = Some(50.0);
            let mut max_i: f32 = 0.0;
            let mut max_v: f32 = 0.0;
            for m in 0..steps {
                let t = m as f32 * dt;
                // Differentiated Gaussian, peak 2.5 GHz (same shape as
                // GaussianSource::new(2.5e9, 1.0) with tau from the
                // solver's source).
                let tau = 1.0 / (2.0 * std::f32::consts::PI * 2.5e9);
                let x = (t + dt - 4.0 * tau) / tau;
                tw.feed_vs = -1.0 * x * (-x * x).exp();
                update_h(&mut grid, dt);
                let (i0, v0) = tw.update_current(&mut grid, dt);
                update_e(&mut grid, &mat);
                tw.deposit_current(&mut grid, &mat);
                apply_pec(&mut grid, &mat);
                assert!(i0.is_finite() && v0.is_finite(), "non-finite at step {m}");
                max_i = max_i.max(i0.abs());
                max_v = max_v.max(v0.abs());
            }
            (max_i, max_v)
        }
        let (i_dep, v_dep) = run(WireCoupling::EDeposit, 2000);
        assert!(i_dep.is_finite() && v_dep.is_finite(), "non-finite current");
        // Choked: ~2.6e-4 A (measured 2026-11-12), two orders below
        // the ~0.02 A a live wire carries. Bound it loosely so a
        // future fix that un-chokes it fails loudly here instead.
        assert!(
            i_dep > 1e-5 && i_dep < 1e-3,
            "E-deposit max|I|={i_dep:.3e} outside the choked band"
        );
    }
}
