//! Coax wave-port solve with the AMS preconditioner: BiCGSTAB + AMS on a
//! request carrying `coax_port` metadata. The SGS fixture tool
//! (`coax_fixture`) needs ~11k iterations on a 68k-DOF fixture; the Snyder
//! coax mesh is ~500k tets, so production-size coax solves go through AMS.
//!
//! ```sh
//! cargo run --release --example coax_ams -- /path/to/2447.req
//! ```
//!
//! Prints: DOFs, port faces, AMS build stats, iterations, wall time,
//! residual, and Zin at the reference plane plus a short z-sweep of V/I/Z
//! down the coax section (a clean port shows Z constant along z).

use hcurl_fem::abi::PointRequest;
use hcurl_fem::ams::AmsPreconditioner;
use hcurl_fem::assembly::assemble_hcurl;
use hcurl_fem::budget::Budget;
use hcurl_fem::coax::{
    accepted_power, build_coax_rhs, coax_line_beta, coax_vi, coax_vi_at_z,
    deep_coax_accepted_power, find_port_faces, rotate_impedance, COAX_Z_PV_OHMS,
};
use hcurl_fem::edge::build_edge_system;
use hcurl_fem::farfield::{compute_far_field, FarFieldOptions};
use hcurl_fem::krylov::{bicgstab, Preconditioner, DEFAULT_MAX_ITER, DEFAULT_TOL};
use hcurl_fem::mesh::Mesh;
use hcurl_fem::port::reflection_coefficient;
use num_complex::Complex64;
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("usage: coax_ams <request.req>");
    let bytes = std::fs::read(&path).expect("read request file");
    let request = PointRequest::parse(&bytes).expect("parse request");
    let frequency_hz = request.frequency_hz;
    let budget = Budget::none();

    let mesh = Mesh::from_request(&request).expect("mesh");
    let cp = mesh.coax_port.expect("request must carry coax_port metadata");
    let sys = build_edge_system(&mesh).expect("edge system");
    let faces = find_port_faces(&mesh, &sys, &cp);
    let n_drive = faces.iter().filter(|f| !f.top).count();
    println!(
        "tets={} active={} dofs={} port faces: {} ({} drive, {} absorbing-only)",
        mesh.tet_count(),
        sys.active_tet_count,
        sys.free_dof_count,
        faces.len(),
        n_drive,
        faces.len() - n_drive
    );

    let t = Instant::now();
    let matrix = assemble_hcurl(&mesh, &sys, frequency_hz, &budget).expect("assembly");
    println!("assembly: {:.1}s nnz={}", t.elapsed().as_secs_f64(), matrix.nnz());

    let rhs = build_coax_rhs(&mesh, &sys, &cp, &faces, frequency_hz).expect("coax rhs");

    let t = Instant::now();
    let ams = AmsPreconditioner::build(&mesh, &sys, &matrix).expect("ams build");
    println!(
        "AMS build: {:.1}s, nodal dofs={} nodal nnz={}",
        t.elapsed().as_secs_f64(),
        ams.node_count(),
        ams.nodal_nnz()
    );

    let t = Instant::now();
    let res = bicgstab(
        &matrix,
        &rhs,
        DEFAULT_TOL,
        DEFAULT_MAX_ITER,
        Preconditioner::Ams(ams),
        &budget,
    )
    .expect("ams solve");
    println!(
        "AMS: iters={} conv={} residual={:.3e} wall={:.1}s",
        res.iterations,
        res.converged,
        res.residual_norm,
        t.elapsed().as_secs_f64()
    );

    // Accepted power is ½·Re(V·conj(I)) from the total fields — NOT
    // ½·Re(Zin): the total current at z_ref is the standing-wave sum of
    // the ≈1 A incident wave and its reflection, and ½·Re(Zin) inflates
    // gain/efficiency by |I|². But the FAR-FIELD Pacc is NOT the z_ref
    // value either: z_ref sits in the feed discontinuity's evanescent
    // near field, so ½·Re(V·I*) there mis-measures the TEM power flow
    // (it rises 17–109% from z_ref to depth on a lossless coax). The
    // far-field Pacc comes from the deep-coax planes, where the TEM flow
    // has converged; Zin stays at z_ref.
    let (v_ref, i_ref) = coax_vi(&mesh, &sys, &cp, &res.x, frequency_hz).expect("zin");
    let zin = v_ref / i_ref;
    let pacc_ref = accepted_power(v_ref, i_ref);
    let deep =
        deep_coax_accepted_power(&mesh, &sys, &cp, &res.x, frequency_hz).expect("deep pacc");
    let pacc = deep.pacc_deep;
    println!(
        "Zin(z_ref) = {:.4} {:+.4}j  |Z|={:.4}  I(z_ref) = {:.4} {:+.4}j A  |I|^2={:.4}  Pacc(z_ref)=½·Re(V·I*) = {:.4e} W",
        zin.re,
        zin.im,
        zin.norm(),
        i_ref.re,
        i_ref.im,
        i_ref.norm_sqr(),
        pacc_ref
    );
    println!(
        "Pacc deep: z={:.2} mm {:.4e} W, z={:.2} mm {:.4e} W, agreement {:.2}% -> far-field Pacc = {:.4e} W",
        deep.z_deep * 1e3,
        deep.pacc_deep,
        deep.z_check * 1e3,
        deep.pacc_check,
        100.0 * deep.rel_agreement,
        pacc
    );
    // Far-field is best-effort, mirroring solve_point: impedance stays valid
    // when it is skipped or fails. Requested via `far_field` metadata only,
    // so existing .req files are unaffected.
    if let Some(ff_meta) = &request.metadata.far_field {
        if zin.re > 0.0 {
            let options = FarFieldOptions {
                theta_step_deg: ff_meta.theta_step_deg.unwrap_or(5.0),
                phi_step_deg: ff_meta.phi_step_deg.unwrap_or(5.0),
            };
            match compute_far_field(
                &mesh,
                &sys,
                &res.x,
                frequency_hz,
                pacc,
                &options,
                &budget,
            ) {
                Ok(ff) => println!(
                    "far-field: Dmax={:.2} dBi gain_max={:.2} dBi @ ({:.1} deg, {:.1} deg) eff={:.3} Prad={:.3e} W Pacc={:.3e} W",
                    ff.max_directivity_dbi,
                    ff.max_gain_dbi,
                    ff.max_gain_theta_deg,
                    ff.max_gain_phi_deg,
                    ff.radiation_efficiency,
                    ff.radiated_power_w,
                    ff.accepted_power_w
                ),
                Err(e) => println!("far-field: skipped ({e})"),
            }
        }
    }
    // Z-sweep of V/I/Z down the coax section (a clean port shows Z
    // constant along z), collected for the rotation-consistency check.
    let mut sweep: Vec<(f64, Complex64)> = Vec::new();
    for z_mm in [-0.25f64, -1.5, -3.0, -4.5, -5.5] {
        match coax_vi_at_z(&mesh, &sys, &cp, &res.x, frequency_hz, z_mm * 1e-3) {
            Ok((v, i)) => {
                println!(
                    "z={:6.2} mm  V = {:9.4} {:+9.4}j  I = {:8.4} {:+8.4}j  Zin = {:9.4} {:+9.4}j",
                    z_mm, v.re, v.im, i.re, i.im, (v / i).re, (v / i).im
                );
                sweep.push((z_mm, v / i));
            }
            Err(e) => println!("z={:6.2} mm  extraction error: {e}", z_mm),
        }
    }
    // Rotation-consistency check: on a lossless TEM line of Z0 = Z_PV,
    // |Γ| is constant along z and Zin rotated from one plane to another
    // reproduces the directly measured Zin there. The deep→deep control
    // (1 mm) must reproduce to ~1%; the deep→z_ref rotation tests
    // whether Zin(z_ref) itself is contaminated by the feed
    // discontinuity's evanescent near field. Z_PV = 44.88 Ω is Palace's
    // modal value for this exact cross-section (half_pin 0.65 mm,
    // half_diel 2.2 mm, eps_diel 2.1); skip the check on any other
    // cross-section.
    let z_pv_applies = (cp.half_pin - 0.00065).abs() < 1e-9
        && (cp.half_diel - 0.0022).abs() < 1e-9
        && (cp.eps_diel - 2.1).abs() < 1e-9;
    if z_pv_applies {
        let beta = coax_line_beta(frequency_hz, cp.eps_diel);
        let z0 = COAX_Z_PV_OHMS;
        println!("rotation check: Z0=Z_PV={:.2} ohm beta={:.3} rad/m", z0, beta);
        for (z_mm, z) in &sweep {
            let g = reflection_coefficient(*z, z0);
            println!(
                "  |Gamma| z={:6.2} mm: {:.4} (arg {:+.1} deg)",
                z_mm,
                g.norm(),
                g.im.atan2(g.re).to_degrees()
            );
        }
        let zin_at = |z_mm: f64| -> Option<Complex64> {
            sweep
                .iter()
                .find(|(z, _)| (*z - z_mm).abs() < 1e-9)
                .map(|(_, zin)| *zin)
        };
        if let (Some(z_deep), Some(z_check)) = (zin_at(-5.5), zin_at(-4.5)) {
            let rot = rotate_impedance(z_deep, z0, beta, 1e-3);
            println!(
                "  control deep->deep: rotate Zin(-5.5) by 1 mm -> {:9.4} {:+9.4}j vs measured Zin(-4.5) {:9.4} {:+9.4}j  rel err {:.4}",
                rot.re,
                rot.im,
                z_check.re,
                z_check.im,
                (rot - z_check).norm() / z_check.norm()
            );
        }
        if let (Some(z_deep), Some(z_ref)) = (zin_at(-5.5), zin_at(-0.25)) {
            let d = (cp.z_ref - deep.z_deep).abs();
            let rot = rotate_impedance(z_deep, z0, beta, d);
            println!(
                "  deep->z_ref: rotate Zin(-5.5) by {:.2} mm -> {:9.4} {:+9.4}j vs measured Zin(z_ref) {:9.4} {:+9.4}j  rel err {:.4}",
                d * 1e3,
                rot.re,
                rot.im,
                z_ref.re,
                z_ref.im,
                (rot - z_ref).norm() / z_ref.norm()
            );
        }
    } else {
        println!("rotation check: skipped (cross-section is not the 44.88-ohm reference)");
    }
}
