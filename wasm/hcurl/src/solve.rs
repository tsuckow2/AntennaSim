//! End-to-end single-frequency solve orchestration.
//!
//! Pipeline: request → validated mesh → global edges (PEC eliminated) →
//! H(curl) assembly (volume + Silver–Müller ABC) → gap or coax feed →
//! BiCGSTAB/AMS (SGS fallback) → port impedance → S11 → best-effort
//! Stratton–Chu far-field.
//!
//! Mirrors the TypeScript `solveFEMPoint` stage order and failure semantics:
//! hard input errors are [`Err`]; solver non-convergence and non-finite
//! impedance/S11 come back as [`Ok`] responses with a non-zero status code,
//! exactly like the reference's `"solver_error"` / `"non_finite"` results.

use num_complex::Complex64;

use crate::clock::Stopwatch;

use crate::abi::{FarFieldBlob, PointRequest, PointResponse, TimingMs};
use crate::ams::AmsPreconditioner;
use crate::assembly::assemble_hcurl;
use crate::budget::Budget;
use crate::edge::build_edge_system;
use crate::error::{Error, Result};
use crate::farfield::{compute_far_field, FarFieldOptions};
use crate::krylov::{bicgstab, Preconditioner, DEFAULT_MAX_ITER};
use crate::mesh::Mesh;
use crate::port::{
    build_port_rhs, port_voltage, reflection_coefficient, select_gap_feed, terminals_from_facets,
};

/// Solver-failure status code on the wire (matches the worker's
/// `"solver_error"` / `"non_finite"` mapping).
const STATUS_SOLVER_ERROR: u32 = 6;

fn failed_point(
    message: String,
    residual_norm: Option<f64>,
    iteration_count: Option<u32>,
    timing: TimingMs,
) -> PointResponse {
    PointResponse {
        status: STATUS_SOLVER_ERROR,
        residual_norm,
        iteration_count,
        zin: None,
        s11: None,
        timing,
        field_blob: Vec::new(),
        message: Some(message),
    }
}

/// Solve one driven frequency point; see the module docs for the pipeline.
pub fn solve_point(request: &PointRequest, budget: &Budget) -> Result<PointResponse> {
    let mut timing = TimingMs::default();

    let frequency_hz = request.frequency_hz;
    if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
        return Err(Error::InvalidRequest(
            "frequency_hz must be a positive finite value".to_string(),
        ));
    }
    let z0 = request.metadata.reference_impedance_ohms();
    if !z0.is_finite() || z0 <= 0.0 {
        return Err(Error::InvalidRequest(
            "reference_impedance_ohms must be a positive finite value".to_string(),
        ));
    }

    let t0 = Stopwatch::start();
    let mesh = Mesh::from_request(request)?;
    budget.check()?;
    let sys = build_edge_system(&mesh)?;
    if sys.free_dof_count == 0 {
        return Err(Error::Mesh(
            "no free edge DOFs remain after PEC elimination".to_string(),
        ));
    }
    let matrix = assemble_hcurl(&mesh, &sys, frequency_hz, budget)?;
    timing.assembly = t0.elapsed_ms();
    let t1 = Stopwatch::start();

    let coax = mesh.coax_port;
    let rhs = if let Some(cp) = &coax {
        if !(cp.half_pin > 0.0 && cp.half_diel > cp.half_pin && cp.eps_diel >= 1.0) {
            return Err(Error::InvalidRequest(
                "coax_port: require half_diel > half_pin > 0 and eps_diel >= 1".to_string(),
            ));
        }
        let faces = crate::coax::find_port_faces(&mesh, &sys, cp);
        let n_drive = faces.iter().filter(|f| !f.top).count();
        if n_drive == 0 {
            return Err(Error::Mesh(
                "coax_port: no port faces found at z_port (check geometry/exclusions)".to_string(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        eprintln!(
            "coax port: {} faces ({} drive, {} absorbing-only)",
            faces.len(),
            n_drive,
            faces.len() - n_drive
        );
        crate::coax::build_coax_rhs(&mesh, &sys, cp, &faces, frequency_hz)?
    } else {
        let (positive, negative) = terminals_from_facets(&mesh)?;
        let feed = select_gap_feed(&mesh, &sys, positive, negative)?;
        build_port_rhs(&mesh, &sys, &feed, frequency_hz)?
    };
    // AMS (auxiliary-space Maxwell) preconditioning is the production
    // default: SGS does not converge on Snyder-class meshes at all
    // (12,000 iterations to residual 1.2e-5 where AMS needs ~400), for
    // both the gap and coax feeds. If the AMS build itself fails
    // (degenerate auxiliary space), fall back to SGS so small or
    // unusual problems keep the historical behavior.
    let tol = request.metadata.krylov_tolerance();
    let kry = match AmsPreconditioner::build(&mesh, &sys, &matrix) {
        Ok(ams) => bicgstab(
            &matrix,
            &rhs,
            tol,
            DEFAULT_MAX_ITER,
            Preconditioner::Ams(ams),
            budget,
        )?,
        Err(_) => bicgstab(
            &matrix,
            &rhs,
            tol,
            DEFAULT_MAX_ITER,
            Preconditioner::Sgs,
            budget,
        )?,
    };
    timing.solve = t1.elapsed_ms();
    let t2 = Stopwatch::start();

    if !kry.converged {
        let residual = kry.residual_norm.is_finite().then_some(kry.residual_norm);
        return Ok(failed_point(
            format!(
                "BiCGSTAB did not converge (relative residual {:.3e})",
                kry.residual_norm
            ),
            residual,
            Some(kry.iterations),
            timing,
        ));
    }

    // Legacy path: the impressed current is exactly 1 A, so Zin = V and
    // the accepted power is ½·Re(Zin).
    // Coax path: Zin = V/I at the reference plane from the total fields,
    // but the accepted power is the NET DISCRETE power
    // Im(xᴴb)/(2ωμ0) − P_port (see coax::net_discrete_accepted_power).
    // History: ½·Re(V·I*) at z_ref mis-measures the TEM flow (z_ref sits
    // in the feed discontinuity's evanescent near field; the value rises
    // 17–109% to depth), and the deep-plane V/I replacement still
    // overstates accepted power by 4.43% on the Snyder td002 dump
    // (round 310: deep 20.602111 W vs net discrete 19.689841 W, exact
    // section flux corroborating the latter; corrected balance passes
    // at +0.826% box / +0.459% ABC). The deep extraction stays as the
    // plane-agreement guard and as fallback if the net value is ever
    // non-positive/non-finite. Zin itself stays at z_ref (see the
    // rotation-consistency check in coax.rs).
    let (zin, pacc) = if let Some(cp) = &coax {
        let (v, i) = crate::coax::coax_vi(&mesh, &sys, cp, &kry.x, frequency_hz)?;
        let deep = crate::coax::deep_coax_accepted_power(&mesh, &sys, cp, &kry.x, frequency_hz)?;
        #[cfg(not(target_arch = "wasm32"))]
        if deep.rel_agreement > 0.01 {
            eprintln!(
                "coax pacc: deep planes disagree by {:.2}% (z={:.2} mm: {:.4e} W, z={:.2} mm: {:.4e} W) — TEM flow not converged",
                100.0 * deep.rel_agreement,
                deep.z_deep * 1e3,
                deep.pacc_deep,
                deep.z_check * 1e3,
                deep.pacc_check
            );
        }
        let net = crate::coax::net_discrete_accepted_power(
            &mesh,
            &sys,
            cp,
            &kry.x,
            &rhs,
            frequency_hz,
            budget,
        );
        // Guard against catastrophic cancellation: when the structure
        // accepts almost nothing (matched/short calibration fixtures,
        // net ~1e-8 W from two ~45 W terms), the difference is Krylov-
        // residual noise; deep V/I is the stabler fallback there. Real
        // antennas accept an O(1) fraction of p_rhs (Snyder: 0.49).
        let pacc = match net {
            Ok(n)
                if n.pacc_net.is_finite()
                    && n.pacc_net > 1e-6 * n.p_rhs.abs().max(n.p_port.abs()) =>
            {
                #[cfg(not(target_arch = "wasm32"))]
                eprintln!(
                    "coax pacc: net-discrete {:.6e} W (rhs {:.6e} - port {:.6e}); deep V/I {:.6e} W ({:+.2}% vs net)",
                    n.pacc_net,
                    n.p_rhs,
                    n.p_port,
                    deep.pacc_deep,
                    100.0 * (deep.pacc_deep - n.pacc_net) / n.pacc_net
                );
                n.pacc_net
            }
            other => {
                let _ = &other;
                #[cfg(not(target_arch = "wasm32"))]
                eprintln!(
                    "coax pacc: net-discrete unavailable ({:?}); falling back to deep V/I {:.6e} W",
                    other.map(|n| n.pacc_net),
                    deep.pacc_deep
                );
                deep.pacc_deep
            }
        };
        (v / i, pacc)
    } else {
        let (positive, negative) = terminals_from_facets(&mesh)?;
        let feed = select_gap_feed(&mesh, &sys, positive, negative)?;
        let zin = port_voltage(&mesh, &sys, &feed, negative, &kry.x)?;
        (zin, 0.5 * zin.re)
    };
    if !zin.re.is_finite() || !zin.im.is_finite() {
        return Ok(failed_point(
            "port impedance is non-finite".to_string(),
            Some(kry.residual_norm),
            Some(kry.iterations),
            timing,
        ));
    }
    let den = (zin.re + z0) * (zin.re + z0) + zin.im * zin.im;
    if !(den > 0.0) || !den.is_finite() {
        return Ok(failed_point(
            "S11 denominator is non-positive or non-finite".to_string(),
            Some(kry.residual_norm),
            Some(kry.iterations),
            timing,
        ));
    }
    let s11 = reflection_coefficient(zin, z0);
    if !s11.re.is_finite() || !s11.im.is_finite() {
        return Ok(failed_point(
            "S11 is non-finite".to_string(),
            Some(kry.residual_norm),
            Some(kry.iterations),
            timing,
        ));
    }

    // Far-field is best-effort: impedance/S11 stay valid when it is skipped
    // or fails, exactly like the reference.
    let mut field_blob = Vec::new();
    if let Some(ff_meta) = &request.metadata.far_field {
        if zin.re > 0.0 {
            let options = FarFieldOptions {
                theta_step_deg: ff_meta.theta_step_deg.unwrap_or(5.0),
                phi_step_deg: ff_meta.phi_step_deg.unwrap_or(5.0),
            };
            if let Ok(ff) = compute_far_field(
                &mesh,
                &sys,
                &kry.x,
                frequency_hz,
                pacc,
                &options,
                budget,
            ) {
                field_blob = FarFieldBlob::from_result(&ff).serialize();
            }
        }
    }

    timing.post = t2.elapsed_ms();

    Ok(PointResponse {
        status: 0,
        residual_norm: Some(kry.residual_norm),
        iteration_count: Some(kry.iterations),
        zin: Some(Complex64::new(zin.re, zin.im)),
        s11: Some(Complex64::new(s11.re, s11.im)),
        timing,
        field_blob,
        message: None,
    })
}
