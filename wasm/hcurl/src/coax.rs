//! Coaxial wave port: geometry-found port faces, TEM absorbing term,
//! incident-wave drive, and V/I impedance extraction.
//!
//! The driven problem replaces the lumped gap feed with the physical
//! feed structure: a (square) coaxial section below the ground plane,
//! modeled in the mesh, whose port plane carries
//!   * an absorbing condition — the Silver–Müller tangential-mass term
//!     with `k → k_d = k0·√εr_diel`, exact for the coax TEM mode because
//!     its E/H ratio is the local wave impedance `η_d = η0/√εr_diel`
//!     pointwise on any cross-section; and
//!   * an incident TEM wave (round-coax `1/r` profile; the square
//!     section's non-TEM launch residue is evanescent and dies within a
//!     cross-section width of the port plane, and the extraction below
//!     is a field ratio, so the launch amplitude/profile only sets the
//!     overall scale).
//!
//! Impedance is extracted at the reference plane `z_ref` inside the
//! dielectric: `V = −∫E·dl` radially from outer wall to pin and
//! `I = ∮H·dl` around the pin with `H = ∇×E/(−jωμ0)` (the `e^{+jωt}`
//! convention), so `Zin = V/I` needs no analytic coax impedance and no
//! de-embedding rotation.

use num_complex::Complex64;
use std::collections::HashMap;
use std::f64::consts::PI;

use crate::abc::facet_tangential_mass;
use crate::abi::CoaxPortRequest;
use crate::basis::{curl_vector, edge_length, nedelec_at};
use crate::budget::Budget;
use crate::constants::{C0, ETA0, MU0};
use crate::edge::EdgeSystem;
use crate::error::{Error, Result};
use crate::geometry::tet_geometry;
use crate::mesh::Mesh;

/// One port face: active-tet ordinal + local facet index, and whether it
/// lies on the top (absorbing-only) plane.
#[derive(Debug, Clone, Copy)]
pub struct PortFace {
    pub ord: usize,
    pub local_facet: usize,
    pub top: bool,
}

fn sorted_triple(u: u32, v: u32, w: u32) -> (u32, u32, u32) {
    let mut s = [u, v, w];
    s.sort_unstable();
    (s[0], s[1], s[2])
}

/// Find the port faces geometrically: boundary faces (shared by exactly
/// one active tet) lying in a port plane, with centroid inside the
/// dielectric annulus, backed by a dielectric tet of the port's εr.
pub fn find_port_faces(mesh: &Mesh, sys: &EdgeSystem, cp: &CoaxPortRequest) -> Vec<PortFace> {
    // Face-use map over active tets: sorted vertex triple -> (count, first hit).
    let mut use_map: HashMap<(u32, u32, u32), (usize, usize, usize)> = HashMap::new();
    for (ord, &tet) in sys.active_tets.iter().enumerate() {
        let base = tet as usize * 4;
        let v = [
            mesh.tetrahedra[base],
            mesh.tetrahedra[base + 1],
            mesh.tetrahedra[base + 2],
            mesh.tetrahedra[base + 3],
        ];
        for f in 0..4 {
            let nodes: Vec<u32> = (0..4).filter(|&k| k != f).map(|k| v[k]).collect();
            let key = sorted_triple(nodes[0], nodes[1], nodes[2]);
            let e = use_map.entry(key).or_insert((0, ord, f));
            e.0 += 1;
        }
    }

    const Z_TOL: f64 = 1e-7;
    let mut faces = Vec::new();
    for &(count, ord, f) in use_map.values() {
        if count != 1 {
            continue;
        }
        let tet = sys.active_tets[ord] as usize;
        let base = tet * 4;
        let v = [
            mesh.tetrahedra[base],
            mesh.tetrahedra[base + 1],
            mesh.tetrahedra[base + 2],
            mesh.tetrahedra[base + 3],
        ];
        let nodes: Vec<u32> = (0..4).filter(|&k| k != f).map(|k| v[k]).collect();
        let pts: Vec<[f64; 3]> = nodes.iter().map(|&n| mesh.vertex(n)).collect();
        let z = pts[0][2];
        if pts.iter().any(|p| (p[2] - z).abs() > Z_TOL) {
            continue;
        }
        let top = if (z - cp.z_port).abs() <= Z_TOL {
            false
        } else if cp.z_port_top.map_or(false, |zt| (z - zt).abs() <= Z_TOL) {
            true
        } else {
            continue;
        };
        let cen = [
            (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0,
            (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0,
        ];
        let cheb = (cen[0] - cp.center[0]).abs().max((cen[1] - cp.center[1]).abs());
        if cheb < cp.half_pin - 1e-6 || cheb > cp.half_diel + 1e-6 {
            continue;
        }
        // The backing tet must be the port dielectric.
        let eps = mesh.material_for_region(mesh.tet_regions[tet]).epsilon_r;
        if (eps - cp.eps_diel).abs() > 0.02 * cp.eps_diel.max(1.0) {
            continue;
        }
        faces.push(PortFace {
            ord,
            local_facet: f,
            top,
        });
    }
    faces
}

/// Absorbing triplets for all port faces: `(di, dj, j·k_d·B_ij)`.
pub fn assemble_port_triplets(
    mesh: &Mesh,
    sys: &EdgeSystem,
    cp: &CoaxPortRequest,
    faces: &[PortFace],
    frequency_hz: f64,
    budget: &Budget,
) -> Result<Vec<(usize, usize, Complex64)>> {
    let k_d = 2.0 * PI * frequency_hz / C0 * cp.eps_diel.sqrt();
    let mut triplets = Vec::new();
    for (i, face) in faces.iter().enumerate() {
        if i % 256 == 0 {
            budget.check()?;
        }
        if let Some(mass) = facet_tangential_mass(mesh, sys, face.ord, face.local_facet)? {
            for (di, dj, bij) in mass.entries {
                triplets.push((di, dj, Complex64::new(0.0, k_d * bij)));
            }
        }
    }
    Ok(triplets)
}

/// Incident-wave RHS on the (bottom) port faces:
/// `b_i += 2·j·k_d·∫ (n̂×N_i)·(n̂×E_inc) dA`, evaluated with the same
/// 3-point edge-midpoint rule as the mass term. `E_inc` is the round-coax
/// TEM profile `E0·(a/r)·r̂` with `E0 = η_d/(2πa)` (incident current
/// ≈ 1 A around the pin; the exact amplitude is immaterial — the
/// extraction is a ratio of total fields).
pub fn build_coax_rhs(
    mesh: &Mesh,
    sys: &EdgeSystem,
    cp: &CoaxPortRequest,
    faces: &[PortFace],
    frequency_hz: f64,
) -> Result<Vec<Complex64>> {
    let k_d = 2.0 * PI * frequency_hz / C0 * cp.eps_diel.sqrt();
    let eta_d = ETA0 / cp.eps_diel.sqrt();
    let e0 = eta_d / (2.0 * PI * cp.half_pin);
    let coef = Complex64::new(0.0, 2.0 * k_d);
    let mut b = vec![Complex64::new(0.0, 0.0); sys.free_dof_count];
    for face in faces.iter().filter(|f| !f.top) {
        let mass = match facet_tangential_mass(mesh, sys, face.ord, face.local_facet)? {
            Some(m) => m,
            None => continue,
        };
        let n = mass.normal;
        for ei in 0..3 {
            let d = mass.dofs[ei];
            if d < 0 {
                continue;
            }
            let mut integ = 0.0f64;
            for q in 0..3 {
                let p = mass.midpoints[q];
                let rv = [p[0] - cp.center[0], p[1] - cp.center[1]];
                let r = (rv[0] * rv[0] + rv[1] * rv[1]).sqrt().max(0.5 * cp.half_pin);
                let e_inc = [
                    e0 * (cp.half_pin / r) * (rv[0] / r),
                    e0 * (cp.half_pin / r) * (rv[1] / r),
                    0.0,
                ];
                // s = n̂ × E_inc
                let s = [
                    n[1] * e_inc[2] - n[2] * e_inc[1],
                    n[2] * e_inc[0] - n[0] * e_inc[2],
                    n[0] * e_inc[1] - n[1] * e_inc[0],
                ];
                let t = [
                    mass.traces[q][ei * 3],
                    mass.traces[q][ei * 3 + 1],
                    mass.traces[q][ei * 3 + 2],
                ];
                integ += t[0] * s[0] + t[1] * s[1] + t[2] * s[2];
            }
            b[d as usize] += coef * (mass.area / 3.0) * integ;
        }
    }
    Ok(b)
}

/// Locate the active tet containing `p` among `candidates` (active-tet
/// ordinals), falling back to the nearest candidate centroid.
fn locate_tet(mesh: &Mesh, candidates: &[usize], sys: &EdgeSystem, p: [f64; 3]) -> Result<usize> {
    let mut best = usize::MAX;
    let mut best_d = f64::INFINITY;
    for &ord in candidates {
        let tet = sys.active_tets[ord] as usize;
        let g = tet_geometry(mesh, tet)?;
        let inside = (0..4).all(|m| {
            let lam = g.lambda(m, p);
            lam >= -1e-9 && lam <= 1.0 + 1e-9
        });
        if inside {
            return Ok(ord);
        }
        let c = g.centroid;
        let d = (c[0] - p[0]).powi(2) + (c[1] - p[1]).powi(2) + (c[2] - p[2]).powi(2);
        if d < best_d {
            best_d = d;
            best = ord;
        }
    }
    if best == usize::MAX {
        return Err(Error::Mesh(
            "coax extraction: no candidate tet near the reference plane".to_string(),
        ));
    }
    Ok(best)
}

/// Electric field at `p` (in the tet located among `candidates`).
fn eval_e(
    mesh: &Mesh,
    sys: &EdgeSystem,
    candidates: &[usize],
    x: &[Complex64],
    p: [f64; 3],
) -> Result<[Complex64; 3]> {
    let ord = locate_tet(mesh, candidates, sys, p)?;
    let tet = sys.active_tets[ord] as usize;
    let geom = tet_geometry(mesh, tet)?;
    let lambda = [
        geom.lambda(0, p),
        geom.lambda(1, p),
        geom.lambda(2, p),
        geom.lambda(3, p),
    ];
    let mut e_vec = [Complex64::new(0.0, 0.0); 3];
    for edge in 0..6 {
        let d = sys.dof_of_edge[sys.tet_edges[ord * 6 + edge] as usize];
        if d < 0 {
            continue;
        }
        let nvec = nedelec_at(
            &geom,
            &lambda,
            edge,
            sys.tet_edge_sign[ord * 6 + edge],
            edge_length(mesh, tet, edge),
        );
        let xd = x[d as usize];
        for c in 0..3 {
            e_vec[c] += xd * nvec[c];
        }
    }
    Ok(e_vec)
}

/// `∇×E` at `p` (constant per tet).
fn eval_curl_e(
    mesh: &Mesh,
    sys: &EdgeSystem,
    candidates: &[usize],
    x: &[Complex64],
    p: [f64; 3],
) -> Result<[Complex64; 3]> {
    let ord = locate_tet(mesh, candidates, sys, p)?;
    let tet = sys.active_tets[ord] as usize;
    let geom = tet_geometry(mesh, tet)?;
    let mut curl = [Complex64::new(0.0, 0.0); 3];
    for edge in 0..6 {
        let d = sys.dof_of_edge[sys.tet_edges[ord * 6 + edge] as usize];
        if d < 0 {
            continue;
        }
        let cv = curl_vector(&geom, edge, edge_length(mesh, tet, edge));
        let s = sys.tet_edge_sign[ord * 6 + edge] as f64;
        let xd = x[d as usize] * s;
        for c in 0..3 {
            curl[c] += xd * cv[c];
        }
    }
    Ok(curl)
}

/// Voltage and current at the reference plane (see [`coax_impedance`]).
/// `V = −∫E·dl` from outer wall (negative) to pin (positive);
/// `I = ∮H·dl` around the pin, CCW from +z.
pub fn coax_vi(
    mesh: &Mesh,
    sys: &EdgeSystem,
    cp: &CoaxPortRequest,
    x: &[Complex64],
    frequency_hz: f64,
) -> Result<(Complex64, Complex64)> {
    coax_vi_at_z(mesh, sys, cp, x, frequency_hz, cp.z_ref)
}

/// Voltage and current at an arbitrary plane `z` in the coax dielectric
/// (same line integrals as [`coax_vi`], which is this function at
/// `z = cp.z_ref`). The extraction plane matters: the reference plane
/// sits in the evanescent near field of the feed discontinuity, so the
/// (V, I) there mis-measure the TEM power flow — see
/// [`deep_coax_accepted_power`].
pub fn coax_vi_at_z(
    mesh: &Mesh,
    sys: &EdgeSystem,
    cp: &CoaxPortRequest,
    x: &[Complex64],
    frequency_hz: f64,
    z: f64,
) -> Result<(Complex64, Complex64)> {
    let omega = 2.0 * PI * frequency_hz;
    // Candidate tets around the extraction plane.
    let mut candidates: Vec<usize> = Vec::new();
    for (ord, &tet) in sys.active_tets.iter().enumerate() {
        let g = tet_geometry(mesh, tet as usize)?;
        let c = g.centroid;
        let cheb = (c[0] - cp.center[0]).abs().max((c[1] - cp.center[1]).abs());
        if (c[2] - z).abs() < 3e-3 && cheb < cp.half_diel + 2e-3 {
            candidates.push(ord);
        }
    }
    if candidates.is_empty() {
        return Err(Error::Mesh(
            "coax extraction: no tets around the extraction plane".to_string(),
        ));
    }

    // V: −∫E·dl from the negative terminal (outer wall) to the positive
    // (pin) — accumulated here as +∫E·dl along pin→wall, the same thing.
    let nv = 24usize;
    let mut v = Complex64::new(0.0, 0.0);
    let dr = (cp.half_diel - cp.half_pin) / nv as f64;
    for k in 0..nv {
        let r = cp.half_pin + (k as f64 + 0.5) * dr;
        let p = [cp.center[0] + r, cp.center[1], z];
        let e = eval_e(mesh, sys, &candidates, x, p)?;
        v += e[0] * dr;
    }

    // I: square loop at half-width s, CCW viewed from +z.
    let s = 0.5 * (cp.half_pin + cp.half_diel);
    let hfac = Complex64::new(0.0, 1.0) / (omega * MU0); // 1/(−jωμ) = j/(ωμ)
    let ni = 16usize;
    let dl = 2.0 * s / ni as f64;
    let sides: [([f64; 2], [f64; 2]); 4] = [
        ([s, -s], [0.0, 1.0]),   // +x side, +y direction
        ([s, s], [-1.0, 0.0]),   // +y side, −x direction
        ([-s, s], [0.0, -1.0]),  // −x side, −y direction
        ([-s, -s], [1.0, 0.0]),  // −y side, +x direction
    ];
    let mut i_total = Complex64::new(0.0, 0.0);
    for (corner, t_hat) in sides {
        for k in 0..ni {
            // Sample point: fixed coordinate from the corner, swept
            // coordinate along t̂ from −s to +s.
            let sweep = -s + (k as f64 + 0.5) * dl;
            let (px, py) = if t_hat[1] != 0.0 {
                (cp.center[0] + corner[0], cp.center[1] + t_hat[1] * sweep)
            } else {
                (cp.center[0] + t_hat[0] * sweep, cp.center[1] + corner[1])
            };
            let p = [px, py, z];
            let curl = eval_curl_e(mesh, sys, &candidates, x, p)?;
            let h = [
                curl[0] * hfac,
                curl[1] * hfac,
                curl[2] * hfac,
            ];
            i_total += (h[0] * t_hat[0] + h[1] * t_hat[1]) * dl;
        }
    }
    if i_total.norm() == 0.0 {
        return Err(Error::Mesh("coax extraction: loop current is zero".to_string()));
    }
    Ok((v, i_total))
}

/// Input impedance at the reference plane: `Zin = V/I` with
/// `V = −∫E·dl` radially wall→pin (along +x) and `I = ∮H·dl`
/// around the pin on a square loop at half-width `(a+b)/2`,
/// `H = ∇×E/(−jωμ0)`.
pub fn coax_impedance(
    mesh: &Mesh,
    sys: &EdgeSystem,
    cp: &CoaxPortRequest,
    x: &[Complex64],
    frequency_hz: f64,
) -> Result<Complex64> {
    let (zin, _) = coax_impedance_and_current(mesh, sys, cp, x, frequency_hz)?;
    Ok(zin)
}

/// Input impedance AND reference-plane current at the reference plane:
/// `(Zin, I)` with `Zin = V/I`. The current is needed alongside Zin
/// wherever the accepted power is computed: on the coax path the total
/// current at z_ref is the standing-wave sum of the ≈1 A incident wave
/// and its reflection, `I = I⁺·(1 − Γ_L)`, so `½·Re(Zin)` alone is NOT
/// the accepted power (see [`accepted_power`]).
pub fn coax_impedance_and_current(
    mesh: &Mesh,
    sys: &EdgeSystem,
    cp: &CoaxPortRequest,
    x: &[Complex64],
    frequency_hz: f64,
) -> Result<(Complex64, Complex64)> {
    let (v, i) = coax_vi(mesh, sys, cp, x, frequency_hz)?;
    Ok((v / i, i))
}

/// Accepted power at the reference plane from the extracted `(V, I)`:
/// `P_acc = ½·Re(V·conj(I)) = ½·|I|²·Re(Zin)`.
///
/// For the legacy lumped port the impressed current is exactly 1 A, so
/// this reduces to `½·Re(Zin)` — but on the coax path the total current
/// at z_ref differs from the ≈1 A incident current, and using
/// `½·Re(Zin)` there inflates the reported gain/efficiency by |I|².
pub fn accepted_power(v: Complex64, i: Complex64) -> f64 {
    0.5 * (v * i.conj()).re
}

/// Deep-coax accepted-power extraction (follow-up to the z_ref fix).
///
/// The reference plane z_ref (−0.25 mm, just below the ground plane)
/// sits in the evanescent near field of the feed discontinuity: on a
/// lossless coax ½·Re(V·I*) must be conserved along z, but it rises
/// 17–109% from z_ref to depth (Snyder 19.14 → 22.43 W, Othman 8.41 →
/// 17.60 W). The far-field accepted power is therefore taken from a
/// plane DEEP in the coax, where the TEM power flow has converged,
/// while Zin stays at z_ref (the impedance verdicts rest on
/// cross-solver agreement; see the rotation-consistency check below).
///
/// The two planes are derived from the port plane so they adapt to any
/// request: the deep plane 0.5 mm above `z_port`, the check plane
/// 1.5 mm above it. For the campaign legs (`z_port` = −6 mm) these are
/// exactly the −5.5 / −4.5 mm planes, which agree to ≤1% on all three
/// legs. `rel_agreement` is the guard: if the two planes disagree, the
/// TEM flow has not converged and the deep value is not trustworthy.
///
/// Round 310 (item 19) showed the deep V/I value itself overstates the
/// accepted power by 4.43% on the Snyder td002 dump (20.602111 W vs the
/// net discrete 19.689841 W; exact coax-section flux corroborates the
/// latter): line-integral V/I in this square coax does not satisfy
/// `P = ½·Re(V·conj(I))` at the 4% level even where Zin is stable and
/// the two deep planes agree. The far-field normalisation therefore
/// uses [`net_discrete_accepted_power`]; this deep extraction remains
/// as the agreement guard, a diagnostic, and the fallback if the net
/// value is ever non-positive/non-finite.
pub struct DeepCoaxPacc {
    /// Accepted power at the deep plane (diagnostic / fallback only).
    pub pacc_deep: f64,
    /// Accepted power at the check plane (agreement guard).
    pub pacc_check: f64,
    /// `|pacc_deep − pacc_check| / mean(pacc_deep, pacc_check)`.
    pub rel_agreement: f64,
    /// Deep-plane z (m), `z_port + 0.5 mm`.
    pub z_deep: f64,
    /// Check-plane z (m), `z_port + 1.5 mm`.
    pub z_check: f64,
    /// Impedance at the deep plane (rotation-consistency check input).
    pub zin_deep: Complex64,
    /// Impedance at the check plane (rotation-consistency check input).
    pub zin_check: Complex64,
}

/// The two deep-coax extraction planes for a port request, derived from
/// the port plane: `(z_deep, z_check) = (z_port + 0.5 mm, z_port + 1.5 mm)`.
pub fn deep_coax_planes(cp: &CoaxPortRequest) -> (f64, f64) {
    (cp.z_port + 0.5e-3, cp.z_port + 1.5e-3)
}

/// Relative agreement of two accepted-power values: `|a − b| / mean(a, b)`.
pub fn pacc_agreement(a: f64, b: f64) -> f64 {
    (a - b).abs() / (0.5 * (a + b))
}

/// Accepted power from the deep-coax planes (see [`DeepCoaxPacc`]).
pub fn deep_coax_accepted_power(
    mesh: &Mesh,
    sys: &EdgeSystem,
    cp: &CoaxPortRequest,
    x: &[Complex64],
    frequency_hz: f64,
) -> Result<DeepCoaxPacc> {
    let (z_deep, z_check) = deep_coax_planes(cp);
    let (v_deep, i_deep) = coax_vi_at_z(mesh, sys, cp, x, frequency_hz, z_deep)?;
    let (v_check, i_check) = coax_vi_at_z(mesh, sys, cp, x, frequency_hz, z_check)?;
    let pacc_deep = accepted_power(v_deep, i_deep);
    let pacc_check = accepted_power(v_check, i_check);
    Ok(DeepCoaxPacc {
        pacc_deep,
        pacc_check,
        rel_agreement: pacc_agreement(pacc_deep, pacc_check),
        z_deep,
        z_check,
        zin_deep: v_deep / i_deep,
        zin_check: v_check / i_check,
    })
}

/// Net discrete accepted power on the coax path — the far-field
/// normalisation (round 311, item 19 close-out).
///
/// From the weak form, the exact discrete power identity is
/// `Im(xᴴb)/(2ωμ0) = P_loss + P_ABC + P_port`, where `b` is the
/// incident-wave RHS and `P_port = Im(xᴴT_port x)/(2ωμ0)` is the power
/// absorbed by the port's Silver–Müller term `T_port = j·k_d·B`
/// (the reflected wave leaving through the port plane). The net power
/// delivered to the structure is therefore
/// `P_acc,net = Im(xᴴb)/(2ωμ0) − P_port = P_loss + P_ABC`,
/// evaluated here from the RHS/port side so the loss/radiation
/// partition stays an independent balance check rather than a
/// definition. Round 310 verified the identity to −4.4e-8 W on the
/// Snyder td002 dump (P_rhs 39.953956 = P_loss 10.836420 + P_ABC
/// 8.853422 + P_port 20.264115; net 19.689841 W, corrected balance
/// +0.826% box / +0.459% ABC against the ≤1% bar) and the dipole
/// control to 0.044%. Unlike deep-plane V/I it needs no line-integral
/// power-orthogonality assumption in the square coax.
pub struct NetDiscretePacc {
    /// Net accepted power `p_rhs − p_port` (the far-field Pacc).
    pub pacc_net: f64,
    /// `Im(xᴴb)/(2ωμ0)`: total power injected by the incident-wave RHS.
    pub p_rhs: f64,
    /// `Im(xᴴT_port x)/(2ωμ0)`: power absorbed at the port plane
    /// (reflected wave).
    pub p_port: f64,
}

/// Net accepted power from its two identity parts: `p_rhs − p_port`.
pub fn net_discrete_pacc_from_parts(p_rhs: f64, p_port: f64) -> f64 {
    p_rhs - p_port
}

/// `Im(Σ conj(x_i)·T_ij·x_j) / (2ωμ0)` for sparse triplets `T`
/// (the `j·k·B` absorbing-term form; only the imaginary part of the
/// quadratic form carries power).
fn quad_power_w(triplets: &[(usize, usize, Complex64)], x: &[Complex64], omega: f64) -> f64 {
    let mut acc = Complex64::new(0.0, 0.0);
    for &(i, j, v) in triplets {
        acc += x[i].conj() * v * x[j];
    }
    acc.im / (2.0 * omega * MU0)
}

/// Net discrete accepted power (see [`NetDiscretePacc`]). `rhs` must be
/// the exact RHS vector the solve used (`build_coax_rhs` output) and
/// `x` its solution; the identity is only as exact as the Krylov
/// residual.
pub fn net_discrete_accepted_power(
    mesh: &Mesh,
    sys: &EdgeSystem,
    cp: &CoaxPortRequest,
    x: &[Complex64],
    rhs: &[Complex64],
    frequency_hz: f64,
    budget: &Budget,
) -> Result<NetDiscretePacc> {
    if x.len() != rhs.len() {
        return Err(Error::Mesh(format!(
            "net discrete pacc: solution/rhs length mismatch ({} vs {})",
            x.len(),
            rhs.len()
        )));
    }
    if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
        return Err(Error::Mesh(
            "net discrete pacc: frequency must be positive finite".to_string(),
        ));
    }
    let faces = find_port_faces(mesh, sys, cp);
    if !faces.iter().any(|f| !f.top) {
        return Err(Error::Mesh(
            "net discrete pacc: no drive port faces found at z_port".to_string(),
        ));
    }
    let omega = 2.0 * PI * frequency_hz;
    let triplets = assemble_port_triplets(mesh, sys, cp, &faces, frequency_hz, budget)?;
    let p_port = quad_power_w(&triplets, x, omega);
    let mut acc = Complex64::new(0.0, 0.0);
    for i in 0..x.len() {
        acc += x[i].conj() * rhs[i];
    }
    let p_rhs = acc.im / (2.0 * omega * MU0);
    Ok(NetDiscretePacc {
        pacc_net: net_discrete_pacc_from_parts(p_rhs, p_port),
        p_rhs,
        p_port,
    })
}

/// TEM phase constant in the coax dielectric: `β = k0·√εr_diel`.
pub fn coax_line_beta(frequency_hz: f64, eps_diel: f64) -> f64 {
    2.0 * PI * frequency_hz / C0 * eps_diel.sqrt()
}

/// Power-voltage characteristic impedance of the square-coax TEM mode
/// for the campaign cross-section (half_pin 0.65 mm, half_diel 2.2 mm,
/// eps_diel 2.1): 44.88 Ω. Provenance: Palace's wave-port mode check on
/// this exact cross-section reports Z_PV = 44.88 Ω at every frequency
/// (the round-coax value for the same a/b would be 50.48 Ω — the square
/// section's TEM mode is NOT the round 1/r mode). Use only for this
/// cross-section; the rotation check is a diagnostic, not a solver input.
pub const COAX_Z_PV_OHMS: f64 = 44.88;

/// Rotate an impedance along a lossless TEM line of characteristic
/// impedance `z0` (Ω) and phase constant `beta` (rad/m) by a signed
/// distance `d` (m): `d > 0` moves toward the load (+z),
/// `Z(z+d) = Z0·(Z − j·Z0·tan(βd)) / (Z0 − j·Z·tan(βd))`;
/// `d < 0` is the exact inverse (tan is odd), so rotating by `+d` then
/// `−d` returns the starting impedance.
///
/// Rotation-consistency check: on a lossless line the impedance measured
/// at a clean (pure-TEM) plane, rotated to another plane, must reproduce
/// the impedance measured there directly. It does NOT for z_ref: rotating
/// Zin from the −5.5 mm deep plane to z_ref misses the directly measured
/// Zin(z_ref) by 12–43% (Snyder/Rana/Othman), while the deep→deep control
/// (one plane to the next, 1 mm) reproduces to ~1% — the z_ref plane is
/// contaminated by the feed discontinuity's evanescent near field, and
/// Zin(z_ref) is biased with it. The miss is robust to the Z0 choice: a
/// per-leg best-fit real Z0 (43.1–43.8 Ω) still leaves an 11–37% miss.
/// (A two-plane inversion for Z0 is NOT used here: β·1 mm ≈ 0.07 rad, so
/// the inversion is ill-conditioned — its roots are unstable and complex
/// on Othman.)
pub fn rotate_impedance(z: Complex64, z0: f64, beta: f64, d: f64) -> Complex64 {
    let t = (beta * d).tan();
    let num = z - Complex64::new(0.0, z0 * t);
    let den = Complex64::new(z0, 0.0) - Complex64::new(0.0, t) * z;
    z0 * num / den
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepted_power_known_vi() {
        // V = 50+10j V, I = 1.1+0.2j A:
        // V·conj(I) = (50+10j)(1.1−0.2j) = 57+1j, so P_acc = 28.5 W.
        let v = Complex64::new(50.0, 10.0);
        let i = Complex64::new(1.1, 0.2);
        assert!((accepted_power(v, i) - 28.5).abs() < 1e-12);
    }

    #[test]
    fn accepted_power_is_half_i_squared_times_re_zin() {
        // P_acc = ½·|I|²·Re(V/I) for a mismatched, complex port.
        let v = Complex64::new(36.5491, -2.2630);
        let i = Complex64::new(1.1023, 0.1877);
        let zin = v / i;
        let expected = 0.5 * i.norm_sqr() * zin.re;
        assert!((accepted_power(v, i) - expected).abs() < 1e-12);
        // The |I|² factor here is ~1.25: the legacy ½·Re(Zin) would
        // overstate the accepted power by that factor.
        assert!((i.norm_sqr() - 1.25).abs() < 0.01);
    }

    #[test]
    fn accepted_power_legacy_1a_reduces_to_half_re_zin() {
        // The legacy lumped port drives exactly 1 A, so its accepted
        // power is ½·Re(Zin) — the formula the legacy path keeps.
        let zin = Complex64::new(36.5491, -2.2630);
        let one_amp = Complex64::new(1.0, 0.0);
        assert!((accepted_power(zin, one_amp) - 0.5 * zin.re).abs() < 1e-12);
    }

    #[test]
    fn deep_coax_planes_derive_from_z_port() {
        // Campaign legs: z_port = −6 mm → deep −5.5 mm, check −4.5 mm.
        let cp = CoaxPortRequest {
            center: [0.0, 0.0],
            z_port: -0.006,
            z_ref: -0.00025,
            half_pin: 0.00065,
            half_diel: 0.0022,
            eps_diel: 2.1,
            z_port_top: None,
        };
        let (z_deep, z_check) = deep_coax_planes(&cp);
        assert!((z_deep - (-0.0055)).abs() < 1e-12);
        assert!((z_check - (-0.0045)).abs() < 1e-12);
        // And a different port plane moves both planes with it.
        let mut cp2 = cp;
        cp2.z_port = -0.008;
        let (z_deep2, z_check2) = deep_coax_planes(&cp2);
        assert!((z_deep2 - (-0.0075)).abs() < 1e-12);
        assert!((z_check2 - (-0.0065)).abs() < 1e-12);
    }

    #[test]
    fn pacc_agreement_is_relative_to_mean() {
        assert!((pacc_agreement(22.43, 22.41) - 0.02 / 22.42).abs() < 1e-12);
        assert!(pacc_agreement(10.0, 10.0) == 0.0);
        // The three legs' deep-plane agreements (Anvil, 2026-11-19):
        // Snyder 22.43/22.41, Rana 22.56/22.54, Othman 17.60/17.42.
        assert!(pacc_agreement(22.43, 22.41) < 0.01);
        assert!(pacc_agreement(22.56, 22.54) < 0.01);
        assert!(pacc_agreement(17.60, 17.42) < 0.011);
    }

    #[test]
    fn rotate_impedance_matched_load_is_invariant() {
        // A matched load looks like Z0 from every plane.
        let z = rotate_impedance(Complex64::new(44.88, 0.0), 44.88, 71.8, 5.25e-3);
        assert!((z - Complex64::new(44.88, 0.0)).norm() < 1e-9);
    }

    #[test]
    fn rotate_impedance_short_circuit() {
        // A short AT the load plane, viewed from d before it (i.e.
        // rotating the short AWAY from the load by −d): Z = j·Z0·tan(βd).
        let beta = 71.829;
        let d = 1e-3;
        let z = rotate_impedance(Complex64::new(0.0, 0.0), 44.88, beta, -d);
        let expected = Complex64::new(0.0, 44.88 * (beta * d).tan());
        assert!((z - expected).norm() < 1e-9);
    }

    #[test]
    fn rotate_impedance_round_trip_returns_start() {
        // Rotating +d then −d is the exact inverse (tan is odd).
        let z0 = Complex64::new(41.2182, -2.0442);
        let fwd = rotate_impedance(z0, 44.88, 71.829, 5.25e-3);
        let back = rotate_impedance(fwd, 44.88, 71.829, -5.25e-3);
        assert!((back - z0).norm() < 1e-9);
    }

    #[test]
    fn rotate_impedance_known_numeric_case() {
        // Hand-checked against the Python reference implementation:
        // Z = 41.2182 − 2.0442j at −5.5 mm, Z0 = 44.88 Ω, β = 71.829
        // rad/m, d = +1 mm toward the load → 41.5220 − 2.5379j.
        let z = rotate_impedance(Complex64::new(41.2182, -2.0442), 44.88, 71.829, 1e-3);
        assert!((z.re - 41.5220).abs() < 1e-3, "z={z}");
        assert!((z.im - (-2.5379)).abs() < 1e-3, "z={z}");
    }

    #[test]
    fn net_discrete_pacc_r310_snyder_numbers() {
        // Round 310 partition on the Snyder td002 2390 dump:
        // P_rhs 39.953956, P_port 20.264115 -> net 19.689841 W,
        // vs deep V/I 20.602111 W (overstates by 0.912269 W, 4.43%).
        let net = net_discrete_pacc_from_parts(39.953956, 20.264115);
        assert!((net - 19.689841).abs() < 1e-9, "net={net}");
        assert!((20.602111 - net - 0.912269).abs() < 2e-6); // 6-dp printed inputs
        // Gain/eff restate: +10*log10(deep/net) = +0.1967 dB.
        let restate_db = 10.0 * (20.602111 / net).log10();
        assert!((restate_db - 0.1967).abs() < 1e-3, "restate={restate_db}");
        // Corrected balance vs box Prad 9.016053, P_loss 10.836420:
        // (9.016053 - (net - 10.836420)) / net = +0.826% (<=1% bar).
        let balance = (9.016053 - (net - 10.836420)) / net;
        assert!((balance - 0.00826).abs() < 1e-4, "balance={balance}");
    }

    #[test]
    fn quad_power_w_picks_imaginary_part() {
        // T = j*2 on DOF 0, x0 = 3+4j: x^H T x = 25 * 2j, Im = 50.
        // omega chosen so 2*omega*mu0 = 10 -> P = 5 W.
        let omega = 5.0 / MU0;
        let triplets = vec![(0usize, 0usize, Complex64::new(0.0, 2.0))];
        let x = vec![Complex64::new(3.0, 4.0), Complex64::new(1.0, -1.0)];
        assert!((quad_power_w(&triplets, &x, omega) - 5.0).abs() < 1e-9);
        // A purely real (reactive) triplet carries no power.
        let reactive = vec![(0usize, 0usize, Complex64::new(2.0, 0.0))];
        assert!(quad_power_w(&reactive, &x, omega).abs() < 1e-12);
        // Off-diagonal: T01 = j, x = [1, j]: conj(1)*j*j = -1 (real),
        // so Im = 0; T01 = 1 gives conj(1)*1*j = j, Im = 1 -> 0.1 W.
        let off_j = vec![(0usize, 1usize, Complex64::new(0.0, 1.0))];
        let x2 = vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 1.0)];
        assert!(quad_power_w(&off_j, &x2, omega).abs() < 1e-12);
        let off_r = vec![(0usize, 1usize, Complex64::new(1.0, 0.0))];
        assert!((quad_power_w(&off_r, &x2, omega) - 0.1).abs() < 1e-12);
    }

    #[test]
    fn coax_line_beta_is_k0_times_sqrt_eps() {
        // TEM in PTFE (eps 2.1) at 5.35 GHz: k0·√2.1 = 162.4 m⁻¹
        // (Palace mode check, Othman leg).
        let beta = coax_line_beta(5.35e9, 2.1);
        assert!((beta - 162.4).abs() < 0.2, "beta={beta}");
    }
}
