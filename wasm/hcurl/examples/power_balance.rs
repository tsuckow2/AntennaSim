//! Power-balance discriminator (Diagnostic 2 of the FEM port audit).
//!
//! Solves one request with AMS, retains the field, and computes the accepted
//! power **independently of the port voltage path**:
//!
//! - `P_rad`: Stratton–Chu far-field pattern integrated over the sphere
//!   ([`compute_far_field`] is called with a dummy accepted power of 1 W;
//!   only its `radiated_power_w` — which never touches that input — is used).
//! - `P_loss`: volume integral `½·σ_eff·∫|E|² dV` per active tet, with
//!   `σ_eff = σ + ω·ε0·εr·tanδ` (the model's complex-permittivity loss).
//!   Conductors are PEC in this model (conductor tets are excluded), so
//!   there is no conductor-loss term to integrate.
//!
//! The balance target is the TRUE accepted power at the port:
//! `½·Re(V·conj(I))` from [`coax_vi`] on the coax path, `½·Re(Zin)` on
//! the legacy gap feed (whose impressed current is exactly 1 A).
//! On the coax path the (V, I) are taken from a plane DEEP in the coax
//! (see [`deep_coax_accepted_power`]): the z_ref plane sits in the feed
//! discontinuity's evanescent near field and its ½·Re(V·I*)
//! mis-measures the TEM power flow (it rises 17–109% from z_ref to
//! depth on a lossless coax). The z_ref value is still printed for
//! comparison, but the balance gate is against the deep Pacc.
//! `R_power = 2·(P_rad + P_loss)/|I|²` at the feed current. Agreement
//! with `Re(Zin)` convicts the driven port model; a value ≫ Re(Zin)
//! toward ~50 Ω would reopen the voltage path. On the coax path a
//! `P_rad + P_loss` that still exceeds `½·Re(V·I*)` by ~20–50% would
//! confirm the first-order-ABC residual behind the eff > 1 anomaly
//! (the |I|² accepted-power fix is the primary cause, this is the
//! deciding test for the secondary one).
//!
//! ```sh
//! cargo run --release --example power_balance -- /path/to/2300.req
//! ```

use hcurl_fem::abi::PointRequest;
use hcurl_fem::ams::AmsPreconditioner;
use hcurl_fem::assembly::assemble_hcurl;
use hcurl_fem::basis::{edge_length, local_matrices};
use hcurl_fem::budget::Budget;
use hcurl_fem::coax::{
    accepted_power, build_coax_rhs, coax_vi, deep_coax_accepted_power, find_port_faces,
};
use hcurl_fem::constants::EPS0;
use hcurl_fem::edge::build_edge_system;
use hcurl_fem::farfield::{compute_far_field, FarFieldOptions};
use hcurl_fem::geometry::tet_geometry;
use hcurl_fem::krylov::{bicgstab, Preconditioner, DEFAULT_MAX_ITER, DEFAULT_TOL};
use hcurl_fem::mesh::Mesh;
use hcurl_fem::port::{build_port_rhs, port_voltage, select_gap_feed, terminals_from_facets};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::time::Instant;

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: power_balance <request.req>");
    let bytes = std::fs::read(&path).expect("read request file");
    let request = PointRequest::parse(&bytes).expect("parse request");
    let frequency_hz = request.frequency_hz;
    let budget = Budget::none();
    let omega = 2.0 * PI * frequency_hz;

    let mesh = Mesh::from_request(&request).expect("mesh");
    let sys = build_edge_system(&mesh).expect("edge system");
    let matrix = assemble_hcurl(&mesh, &sys, frequency_hz, &budget).expect("assembly");

    // Coax path: incident TEM drive + V/I extraction at z_ref.
    // Legacy path: lumped gap feed, impressed current exactly 1 A.
    // Both branches keep the solved field identical in form; only the
    // drive and the accepted-power normalisation differ.
    let coax = mesh.coax_port;
    let rhs = if let Some(cp) = &coax {
        let faces = find_port_faces(&mesh, &sys, cp);
        build_coax_rhs(&mesh, &sys, cp, &faces, frequency_hz).expect("coax rhs")
    } else {
        let (positive, negative) = terminals_from_facets(&mesh).expect("terminals");
        let feed = select_gap_feed(&mesh, &sys, positive, negative).expect("feed");
        build_port_rhs(&mesh, &sys, &feed, frequency_hz).expect("rhs")
    };

    let t = Instant::now();
    let ams = AmsPreconditioner::build(&mesh, &sys, &matrix).expect("ams build");
    let res = bicgstab(
        &matrix,
        &rhs,
        DEFAULT_TOL,
        DEFAULT_MAX_ITER,
        Preconditioner::Ams(ams),
        &budget,
    )
    .expect("ams solve");
    let wall = t.elapsed().as_secs_f64();
    assert!(res.converged, "AMS did not converge");
    // True accepted power at the port: ½·Re(V·conj(I)) on the coax path
    // (total current, NOT the ≈1 A incident current), ½·Re(Zin) on the
    // legacy 1 A gap feed. On the coax path the (V, I) come from the
    // deep-coax planes — the z_ref value is printed for comparison only,
    // because z_ref sits in the feed discontinuity's evanescent near
    // field and mis-measures the TEM power flow.
    let (zin, i_norm_sqr, p_acc_true, p_acc_ref, deep_info) = if let Some(cp) = &coax {
        let (v, i) = coax_vi(&mesh, &sys, cp, &res.x, frequency_hz).expect("coax_vi");
        let deep =
            deep_coax_accepted_power(&mesh, &sys, cp, &res.x, frequency_hz).expect("deep pacc");
        (
            v / i,
            i.norm_sqr(),
            deep.pacc_deep,
            accepted_power(v, i),
            Some((deep.z_deep, deep.z_check, deep.pacc_check, deep.rel_agreement, deep.zin_deep)),
        )
    } else {
        let (positive, negative) = terminals_from_facets(&mesh).expect("terminals");
        let feed = select_gap_feed(&mesh, &sys, positive, negative).expect("feed");
        let zin = port_voltage(&mesh, &sys, &feed, negative, &res.x).expect("zin");
        (zin, 1.0, 0.5 * zin.re, 0.5 * zin.re, None)
    };
    println!(
        "AMS: iters={} residual={:.3e} wall={:.1}s Zin={:.6}-j{:.6} |I|^2={:.4} P_acc(true)=½·Re(V·I*)={:.6e} W",
        res.iterations, res.residual_norm, wall, zin.re, -zin.im, i_norm_sqr, p_acc_true
    );
    if let Some((z_deep, z_check, p_check, agree, zin_deep)) = deep_info {
        println!(
            "P_acc deep: z={:.2} mm {:.6e} W, z={:.2} mm {:.6e} W, agreement {:.2}% (z_ref P_acc={:.6e} W for comparison; Zin(deep)={:.4}-j{:.4} ohm)",
            z_deep * 1e3,
            p_acc_true,
            z_check * 1e3,
            p_check,
            100.0 * agree,
            p_acc_ref,
            zin_deep.re,
            -zin_deep.im
        );
    }

    // --- Independent radiated power (far-field integral). ---
    let ff = compute_far_field(
        &mesh,
        &sys,
        &res.x,
        frequency_hz,
        1.0, // dummy: radiated_power_w does not depend on this input
        &FarFieldOptions::default(),
        &budget,
    )
    .expect("far field");
    let p_rad = ff.radiated_power_w;
    println!(
        "P_rad (far-field integral) = {:.6e} W  (max directivity {:.2} dBi)",
        p_rad, ff.max_directivity_dbi
    );

    // --- Independent dissipated power (volume loss integral). ---
    let mut p_loss_by_attr: BTreeMap<u32, f64> = BTreeMap::new();
    for (ord, &tet) in sys.active_tets.iter().enumerate() {
        let tet = tet as usize;
        let material = mesh.material_for_region(mesh.tet_regions[tet]);
        let sigma_eff = material.conductivity_s_m
            + omega * EPS0 * material.epsilon_r * material.loss_tangent;
        if !(sigma_eff > 0.0) {
            continue;
        }
        let geom = tet_geometry(&mesh, tet).expect("geom");
        let mut lengths = [0.0f64; 6];
        let mut signs = [0i8; 6];
        for e in 0..6 {
            lengths[e] = edge_length(&mesh, tet, e);
            signs[e] = sys.tet_edge_sign[ord * 6 + e];
        }
        let (_, mass) = local_matrices(&geom, &lengths, &signs);
        // ∫|E|² dV = Σ_ij conj(x_i)·M_ij·x_j over the tet's free edges.
        let mut e2 = 0.0f64;
        for i in 0..6 {
            let di = sys.dof_of_edge[sys.tet_edges[ord * 6 + i] as usize];
            if di < 0 {
                continue;
            }
            let xi = res.x[di as usize];
            for j in 0..6 {
                let dj = sys.dof_of_edge[sys.tet_edges[ord * 6 + j] as usize];
                if dj < 0 {
                    continue;
                }
                e2 += (xi.conj() * mass[i * 6 + j] * res.x[dj as usize]).re;
            }
        }
        *p_loss_by_attr.entry(material.attribute).or_insert(0.0) += 0.5 * sigma_eff * e2;
    }
    let p_loss: f64 = p_loss_by_attr.values().sum();
    for (attr, p) in &p_loss_by_attr {
        let m = mesh.material_for_region(*attr);
        println!(
            "P_loss attr {} (er={} sigma={:e} tand={}) = {:.6e} W",
            attr, m.epsilon_r, m.conductivity_s_m, m.loss_tangent, p
        );
    }

    let p_acc_fields = p_rad + p_loss;
    let r_power = 2.0 * p_acc_fields / i_norm_sqr;
    println!(
        "P_acc(fields) = {:.6e} W  vs  P_acc(true) = {:.6e} W  ratio = {:.3}  (fields close to the true accepted power iff the ABC/prad inflation is negligible)",
        p_acc_fields,
        p_acc_true,
        p_acc_fields / p_acc_true
    );
    println!(
        "R_power = {:.4} ohm   vs   Re(Zin) = {:.4} ohm   ratio = {:.3}",
        r_power,
        zin.re,
        r_power / zin.re
    );
    if let Some((_, _, _, _, zin_deep)) = deep_info {
        // Same resistance at the deep plane: R_power(deep) =
        // 2·P_fields/|I_deep|² with |I_deep|² = 2·Pacc_deep/Re(Zin_deep),
        // i.e. P_fields·Re(Zin_deep)/Pacc_deep. Closes to Re(Zin_deep)
        // iff the fields and the deep extraction agree.
        let r_power_deep = p_acc_fields * zin_deep.re / p_acc_true;
        println!(
            "R_power(deep) = {:.4} ohm   vs   Re(Zin_deep) = {:.4} ohm   ratio = {:.3}",
            r_power_deep,
            zin_deep.re,
            r_power_deep / zin_deep.re
        );
    }
}
