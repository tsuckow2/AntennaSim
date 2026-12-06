//! Round-25 P-B adds quadrant mirror-box U_e shares (same boxes as the
//! R4 residual analysis: beyond +/-50.8 mm, within +/-80.8 mm,
//! z in [-6,0] mm), plus full-column quadrant shares, and env
//! `FEM_FIELD_MAX_ITER` (default DEFAULT_MAX_ITER); on
//! non-convergence it WARNS and still bins the energies instead of
//! asserting — the log carries the residual (leg note §0.5).
//! Field-energy extraction (FEM round 15, §8a/§8d/§8b-energy; round 17
//! Test C adds the joint lateral×z bins).
//!
//! Solves one request with AMS, retains the field, and integrates the
//! time-averaged stored electric energy `U_e = ¼·ε₀·εr·∫|E|² dV` per
//! active tet — the same analytic mass-matrix loop as
//! [`power_balance.rs`] (`∫|E|² dV = Σ_ij conj(x_i)·M_ij·x_j`),
//! re-weighted by ε instead of σ_eff — then bins each tet
//! geometrically by signed distance from the patch edge, separately
//! for substrate / air / PTFE, with the four corner squares split out
//! and z-bins in substrate and air. The curl Gram matrix from the same
//! `local_matrices` call gives `U_m = ¼·∫|curl E|² dV / (ω²·μ₀·μr)`,
//! so `Q_est = ω·(U_e + U_m)/P_loss` is printed as an internal
//! sanity check on the energy scale (a 2.4 GHz patch with ~50 MHz BW
//! has Q ≈ 40–60; a wildly different Q_est convicts the integrals).
//!
//! Test C (round 17): the joint lateral×z distribution
//! `joint[lat][z]` is accumulated alongside the separable 1-D
//! histograms, so the z-decay OF THE EDGE-BAND field specifically can
//! be read off — the round-16 Test A bins could not constrain it.
//! The edge-band aggregate (|d| ≤ 0.5 mm, lateral bins 4–7) is
//! printed per z-bin for both air and substrate.
//!
//! Also prints P_loss per material attribute with the identical loop
//! (regression cross-check against `power_balance`) and Zin (regression
//! against the solve log).
//!
//! ```sh
//! cargo run --release --example field_energy -- /path/to/2400.req [patch-half-x-mm patch-half-y-mm h-mm]
//! ```
//!
//! Patch-dimension defaults are the Snyder patch: 14.1042 / 18.78945 /
//! 1.575 mm. Material classes are identified by εr (substrate > 3,
//! PTFE 1.5–3, air ≤ 1.5); the material table is printed so the
//! classification is auditable. Bins use tet centroids; tets here are
//! ≤ 0.625 mm laterally and ≤ 0.315 mm in substrate z, so centroid
//! binning is accurate to well within one bin width.

use hcurl_fem::abi::PointRequest;
use hcurl_fem::ams::AmsPreconditioner;
use hcurl_fem::assembly::assemble_hcurl;
use hcurl_fem::basis::{edge_length, local_matrices};
use hcurl_fem::budget::Budget;
use hcurl_fem::coax::{
    build_coax_rhs, coax_vi, deep_coax_accepted_power, find_port_faces,
};
use hcurl_fem::constants::{EPS0, MU0};
use hcurl_fem::edge::build_edge_system;
use hcurl_fem::geometry::tet_geometry;
use hcurl_fem::krylov::{bicgstab, Preconditioner, DEFAULT_MAX_ITER, DEFAULT_TOL};
use hcurl_fem::mesh::Mesh;
use hcurl_fem::port::{build_port_rhs, port_voltage, select_gap_feed, terminals_from_facets};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::time::Instant;

/// Lateral bins on signed distance d (mm) from the patch rectangle
/// boundary: negative inside the footprint, positive outside.
const LAT_EDGES: [f64; 13] = [
    f64::NEG_INFINITY,
    -5.0,
    -2.0,
    -1.0,
    -0.5,
    -0.25,
    0.0,
    0.25,
    0.5,
    1.0,
    2.0,
    5.0,
    f64::INFINITY,
];
const LAT_LABELS: [&str; 12] = [
    "in  >5   ",
    "in  2-5  ",
    "in  1-2  ",
    "in  0.5-1",
    "in  0.25-0.5",
    "in  0-0.25",
    "out 0-0.25",
    "out 0.25-0.5",
    "out 0.5-1",
    "out 1-2  ",
    "out 2-5  ",
    "out >5   ",
];

/// Lateral bins of the ±0.5 mm edge band (Test C): in 0.25–0.5,
/// in 0–0.25, out 0–0.25, out 0.25–0.5 (indices into LAT_EDGES).
const EDGE_LAT: [usize; 4] = [4, 5, 6, 7];

fn lat_bin(d_mm: f64) -> usize {
    for i in 0..12 {
        if d_mm >= LAT_EDGES[i] && d_mm < LAT_EDGES[i + 1] {
            return i;
        }
    }
    11
}

/// Signed lateral distance (mm) from the patch rectangle boundary for a
/// centroid (x, y) in metres; negative inside the footprint.
fn signed_edge_distance_mm(x: f64, y: f64, hx: f64, hy: f64) -> f64 {
    let dx = x.abs() - hx;
    let dy = y.abs() - hy;
    if dx <= 0.0 && dy <= 0.0 {
        // Inside: distance to the nearest edge, negative.
        -((-dx).min(-dy)) * 1e3
    } else {
        // Outside: Euclidean distance to the rectangle.
        (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt() * 1e3
    }
}

#[derive(Default, Clone, Copy)]
struct BinAcc {
    vol_mm3: f64,
    u_j: f64,
}

#[derive(Default)]
struct ClassAcc {
    lat: [BinAcc; 12],
    /// Corner squares: inside the footprint and within 0.5 mm of BOTH an
    /// x-edge and a y-edge (4 × 0.5 × 0.5 mm). A subset of the inside
    /// lateral bins, reported separately.
    corner: BinAcc,
    /// Substrate z-layers (5 equal layers over [0, H]) or air z-bands
    /// above the patch; index by `z_bin`.
    z: Vec<BinAcc>,
    /// Joint lateral×z bins (Test C): joint[lat][z], same bin edges as
    /// `lat` and `z`. Accumulated in the same per-tet loop.
    joint: Vec<Vec<BinAcc>>,
    total_vol_mm3: f64,
    total_u_j: f64,
}

impl ClassAcc {
    /// `n_z` = number of z-bins for this class.
    fn new(n_z: usize) -> Self {
        ClassAcc {
            z: vec![BinAcc::default(); n_z],
            joint: vec![vec![BinAcc::default(); n_z]; 12],
            ..Default::default()
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: field_energy <request.req> [hx-mm hy-mm h-mm]");
    let hx_mm: f64 = args.get(2).map(|s| s.parse().expect("hx-mm")).unwrap_or(14.1042);
    let hy_mm: f64 = args.get(3).map(|s| s.parse().expect("hy-mm")).unwrap_or(18.78945);
    let h_mm: f64 = args.get(4).map(|s| s.parse().expect("h-mm")).unwrap_or(1.575);
    let hx = hx_mm * 1e-3;
    let hy = hy_mm * 1e-3;
    let h = h_mm * 1e-3;
    println!(
        "field_energy: patch half-dims {:.4} x {:.4} mm, h={:.4} mm, req={}",
        hx_mm, hy_mm, h_mm, path
    );

    let bytes = std::fs::read(path).expect("read request file");
    let request = PointRequest::parse(&bytes).expect("parse request");
    let frequency_hz = request.frequency_hz;
    let budget = Budget::none();
    let omega = 2.0 * PI * frequency_hz;

    let mesh = Mesh::from_request(&request).expect("mesh");
    for m in &mesh.materials {
        println!(
            "material attr {}: er={} mur={} sigma={:e} tand={}",
            m.attribute, m.epsilon_r, m.mu_r, m.conductivity_s_m, m.loss_tangent
        );
    }
    let sys = build_edge_system(&mesh).expect("edge system");
    let matrix = assemble_hcurl(&mesh, &sys, frequency_hz, &budget).expect("assembly");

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
    // Round-25 P-B: cap from env (default DEFAULT_MAX_ITER); on
    // non-convergence warn and continue to the binning instead of
    // asserting — the energies are then at the unconverged iterate
    // and the log carries the residual (see leg note §0.5).
    let field_max_iter: u32 = std::env::var("FEM_FIELD_MAX_ITER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_MAX_ITER);
    let res = bicgstab(
        &matrix,
        &rhs,
        DEFAULT_TOL,
        field_max_iter,
        Preconditioner::Ams(ams),
        &budget,
    )
    .expect("ams solve");
    let wall = t.elapsed().as_secs_f64();
    if !res.converged {
        println!(
            "WARNING: field_energy: AMS did not converge (iters={} residual={:.3e} cap={}); energies below are at the unconverged iterate",
            res.iterations, res.residual_norm, field_max_iter
        );
    }
    let (zin, i_norm_sqr, p_acc_true) = if let Some(cp) = &coax {
        let (v, i) = coax_vi(&mesh, &sys, cp, &res.x, frequency_hz).expect("coax_vi");
        let deep =
            deep_coax_accepted_power(&mesh, &sys, cp, &res.x, frequency_hz).expect("deep pacc");
        (
            v / i,
            i.norm_sqr(),
            deep.pacc_deep,
        )
    } else {
        let (positive, negative) = terminals_from_facets(&mesh).expect("terminals");
        let feed = select_gap_feed(&mesh, &sys, positive, negative).expect("feed");
        let zin = port_voltage(&mesh, &sys, &feed, negative, &res.x).expect("zin");
        (zin, 1.0, 0.5 * zin.re)
    };
    println!(
        "AMS: iters={} residual={:.3e} wall={:.1}s Zin={:.6}-j{:.6} |I|^2={:.4} P_acc(true)={:.6e} W",
        res.iterations, res.residual_norm, wall, zin.re, -zin.im, i_norm_sqr, p_acc_true
    );
    let _ = p_acc_true;

    // --- Per-tet energy / loss integrals (power_balance loop + ε). ---
    // z-bin layouts: substrate 5 equal layers over [0, H]; air 6 bands —
    // index 0 is air AT/BELOW the patch plane (z <= H, incl. the large
    // below-ground airbox), indices 1-5 are above the patch: H–H+1,
    // H+1–H+2.5, H+2.5–H+5, H+5–H+10, >H+10 mm. (The below-plane air
    // MUST have its own bucket: on the first build it shared bucket 0
    // with H–H+1mm, mislabelling ~940,000 mm^3 of below-ground air as
    // "H-H+1mm". Found in the L1 regression log before any Test A run.)
    let mut sub = ClassAcc::new(5);
    let mut air = ClassAcc::new(6);
    let mut ptfe = ClassAcc::new(1);
    let mut p_loss_by_attr: BTreeMap<u32, f64> = BTreeMap::new();
    let mut u_e_total = 0.0f64;
    let mut u_m_total = 0.0f64;
    let mut p_loss_total = 0.0f64;
    let mut n_tets = 0usize;
    // Round-25 P-B: quadrant mirror-box U_e (same boxes as the R4
    // residual analysis: beyond +/-50.8 mm, within +/-80.8 mm,
    // z in [-6,0] mm) and full-column quadrant U_e (all z).
    // Corner tets count in both adjacent boxes/columns, as in R4.
    #[derive(Default, Clone, Copy)]
    struct QuadAcc {
        vol_mm3: f64,
        u_j: f64,
    }
    let mut quad_box = [QuadAcc::default(); 4]; // E, W, N, S mirror boxes
    let mut quad_col = [QuadAcc::default(); 4]; // E, W, N, S full columns
    for (ord, &tet) in sys.active_tets.iter().enumerate() {
        let tet = tet as usize;
        let material = mesh.material_for_region(mesh.tet_regions[tet]);
        let sigma_eff = material.conductivity_s_m
            + omega * EPS0 * material.epsilon_r * material.loss_tangent;
        let geom = tet_geometry(&mesh, tet).expect("geom");
        let mut lengths = [0.0f64; 6];
        let mut signs = [0i8; 6];
        for e in 0..6 {
            lengths[e] = edge_length(&mesh, tet, e);
            signs[e] = sys.tet_edge_sign[ord * 6 + e];
        }
        let (curl, mass) = local_matrices(&geom, &lengths, &signs);
        // ∫|E|² dV and ∫|curl E|² dV over this tet.
        let mut e2 = 0.0f64;
        let mut c2 = 0.0f64;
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
                let xj = res.x[dj as usize];
                e2 += (xi.conj() * mass[i * 6 + j] * xj).re;
                c2 += (xi.conj() * curl[i * 6 + j] * xj).re;
            }
        }
        let vol_mm3 = geom.volume * 1e9;
        let u_e = 0.25 * EPS0 * material.epsilon_r * e2;
        let u_m = 0.25 * c2 / (omega * omega * MU0 * material.mu_r);
        let p_loss = 0.5 * sigma_eff * e2;
        u_e_total += u_e;
        u_m_total += u_m;
        p_loss_total += p_loss;
        if sigma_eff > 0.0 {
            *p_loss_by_attr.entry(material.attribute).or_insert(0.0) += p_loss;
        }
        // Geometric classification.
        let (cx, cy, cz) = (geom.centroid[0], geom.centroid[1], geom.centroid[2]);
        // Round-25 P-B quadrant accumulation (tet-centroid based).
        {
            let (x_mm, y_mm, z_mm) = (cx * 1e3, cy * 1e3, cz * 1e3);
            let in_z = z_mm >= -6.0 && z_mm < 0.0;
            let in_box = [
                in_z && x_mm > 50.8 && x_mm <= 80.8,
                in_z && x_mm < -50.8 && x_mm >= -80.8,
                in_z && y_mm > 50.8 && y_mm <= 80.8,
                in_z && y_mm < -50.8 && y_mm >= -80.8,
            ];
            let in_col = [
                x_mm > 50.8,
                x_mm < -50.8,
                y_mm > 50.8,
                y_mm < -50.8,
            ];
            for k in 0..4 {
                if in_box[k] {
                    quad_box[k].vol_mm3 += vol_mm3;
                    quad_box[k].u_j += u_e;
                }
                if in_col[k] {
                    quad_col[k].vol_mm3 += vol_mm3;
                    quad_col[k].u_j += u_e;
                }
            }
        }
        let d_mm = signed_edge_distance_mm(cx, cy, hx, hy);
        let lb = lat_bin(d_mm);
        let is_corner = cx.abs() > hx - 0.5e-3
            && cy.abs() > hy - 0.5e-3
            && d_mm < 0.0;
        // Class by εr: substrate > 3, PTFE 1.5–3, air ≤ 1.5.
        let (acc, z_idx): (&mut ClassAcc, usize) = if material.epsilon_r > 3.0 {
            // Substrate: 5 equal z-layers over [0, H].
            let zi = ((cz / h) * 5.0).floor() as usize;
            (&mut sub, zi.min(4))
        } else if material.epsilon_r > 1.5 {
            (&mut ptfe, 0)
        } else if cz > h {
            // Air above the patch: bands H–H+1, H+1–H+2.5, H+2.5–H+5,
            // H+5–H+10, >H+10 mm (z-bucket indices 1..5; index 0 is the
            // below-plane air, see above).
            let z_mm = (cz - h) * 1e3;
            let zi = if z_mm <= 1.0 {
                1
            } else if z_mm <= 2.5 {
                2
            } else if z_mm <= 5.0 {
                3
            } else if z_mm <= 10.0 {
                4
            } else {
                5
            };
            (&mut air, zi)
        } else {
            // Air at/below the patch plane (z <= H, incl. below ground):
            // counts in the lateral bins; z bucket 0 (own bucket).
            (&mut air, 0)
        };
        acc.lat[lb].vol_mm3 += vol_mm3;
        acc.lat[lb].u_j += u_e;
        acc.total_vol_mm3 += vol_mm3;
        acc.total_u_j += u_e;
        acc.z[z_idx].vol_mm3 += vol_mm3;
        acc.z[z_idx].u_j += u_e;
        // Test C joint bin: same tet, same (lat, z) pair.
        acc.joint[lb][z_idx].vol_mm3 += vol_mm3;
        acc.joint[lb][z_idx].u_j += u_e;
        if is_corner {
            acc.corner.vol_mm3 += vol_mm3;
            acc.corner.u_j += u_e;
        }
        n_tets += 1;
    }
    println!("energy: {} active tets binned", n_tets);
    for (attr, p) in &p_loss_by_attr {
        let m = mesh.material_for_region(*attr);
        println!(
            "P_loss attr {} (er={} sigma={:e} tand={}) = {:.6e} W",
            attr, m.epsilon_r, m.conductivity_s_m, m.loss_tangent, p
        );
    }
    let q_est = omega * (u_e_total + u_m_total) / p_loss_total;
    println!(
        "TOTALS: U_e={:.6e} J U_m={:.6e} J U_e+U_m={:.6e} J P_loss={:.6e} W Q_est={:.2} (omega*U/P_loss)",
        u_e_total, u_m_total, u_e_total + u_m_total, p_loss_total, q_est
    );
    // Round-25 P-B quadrant table (shares of total U_e).
    {
        let share = |u: f64| if u_e_total > 0.0 { u / u_e_total } else { 0.0 };
        println!(
            "--- QUADRANTS (round-25 P-B): U_e shares of total {:.6e} J ---",
            u_e_total
        );
        for (name, q) in ["EAST box", "WEST box", "NORTH box", "SOUTH box"]
            .iter()
            .zip(quad_box.iter())
        {
            println!(
                "    {:<10}  vol={:12.3} mm^3  U_e={:.6e} J  share={:.4}",
                name, q.vol_mm3, q.u_j, share(q.u_j)
            );
        }
        for (name, q) in ["EAST col", "WEST col", "NORTH col", "SOUTH col"]
            .iter()
            .zip(quad_col.iter())
        {
            println!(
                "    {:<10}  vol={:12.3} mm^3  U_e={:.6e} J  share={:.4}",
                name, q.vol_mm3, q.u_j, share(q.u_j)
            );
        }
        println!(
            "    QUAD E/W box ratio = {:.4}",
            if quad_box[1].u_j > 0.0 {
                quad_box[0].u_j / quad_box[1].u_j
            } else {
                f64::NAN
            }
        );
    }

    let print_class = |name: &str, acc: &ClassAcc, z_labels: &[&str]| {
        // Guarded shares: a class with zero total energy (e.g. air in
        // the lossless fixture, where the PEC frame shields it) must
        // print 0.0000, not NaN.
        let share = |u: f64| if acc.total_u_j > 0.0 { u / acc.total_u_j } else { 0.0 };
        println!(
            "--- {} : total vol={:.3} mm^3 U_e={:.6e} J ---",
            name, acc.total_vol_mm3, acc.total_u_j
        );
        println!("    lateral bin      vol[mm^3]    U_e[J]        dens[J/mm^3]  share");
        for i in 0..12 {
            let b = acc.lat[i];
            if b.vol_mm3 == 0.0 {
                continue;
            }
            println!(
                "    {}  {:10.3}  {:.6e}  {:.6e}  {:.4}",
                LAT_LABELS[i],
                b.vol_mm3,
                b.u_j,
                b.u_j / b.vol_mm3,
                share(b.u_j)
            );
        }
        println!(
            "    corner 0.5x0.5  {:10.3}  {:.6e}  {:.6e}  {:.4}",
            acc.corner.vol_mm3,
            acc.corner.u_j,
            if acc.corner.vol_mm3 > 0.0 { acc.corner.u_j / acc.corner.vol_mm3 } else { 0.0 },
            share(acc.corner.u_j)
        );
        println!("    z bin            vol[mm^3]    U_e[J]        dens[J/mm^3]  share");
        for (i, b) in acc.z.iter().enumerate() {
            if b.vol_mm3 == 0.0 {
                continue;
            }
            println!(
                "    {:<14}  {:10.3}  {:.6e}  {:.6e}  {:.4}",
                z_labels[i],
                b.vol_mm3,
                b.u_j,
                b.u_j / b.vol_mm3,
                share(b.u_j)
            );
        }
        // Bin-sum check: lateral bins must sum to the class total.
        let lat_sum: f64 = acc.lat.iter().map(|b| b.u_j).sum();
        let z_sum: f64 = acc.z.iter().map(|b| b.u_j).sum();
        println!(
            "    CHECK {}: lat-sum/total={:.6} z-sum/total={:.6}",
            name,
            share(lat_sum),
            share(z_sum)
        );
        // Test C joint lateral×z table: energy density [J/mm^3] per
        // (lateral bin, z bin). Rows with zero volume are skipped.
        println!("    JOINT lat x z density [J/mm^3]:");
        print!("    {:<10}", "lat \\ z");
        for zl in z_labels {
            print!("  {:>12}", zl);
        }
        println!();
        for i in 0..12 {
            if acc.lat[i].vol_mm3 == 0.0 {
                continue;
            }
            print!("    {:<10}", LAT_LABELS[i]);
            for b in acc.joint[i].iter() {
                if b.vol_mm3 > 0.0 {
                    print!("  {:12.6e}", b.u_j / b.vol_mm3);
                } else {
                    print!("  {:>12}", "-");
                }
            }
            println!();
        }
        // Test C edge-band aggregate (|d| <= 0.5 mm, lat bins 4-7):
        // per-z-bin vol / U_e / density / share of edge-band energy.
        let edge_total: f64 = EDGE_LAT
            .iter()
            .map(|&i| acc.joint[i].iter().map(|b| b.u_j).sum::<f64>())
            .sum();
        let edge_share = |u: f64| if edge_total > 0.0 { u / edge_total } else { 0.0 };
        println!("    EDGE-BAND |d|<=0.5mm : total U_e={:.6e} J", edge_total);
        println!("    edge z bin       vol[mm^3]    U_e[J]        dens[J/mm^3]  share-of-edge");
        for (zi, zl) in z_labels.iter().enumerate() {
            let (mut v, mut u) = (0.0f64, 0.0f64);
            for &li in EDGE_LAT.iter() {
                v += acc.joint[li][zi].vol_mm3;
                u += acc.joint[li][zi].u_j;
            }
            if v == 0.0 {
                continue;
            }
            println!(
                "    {:<14}  {:10.3}  {:.6e}  {:.6e}  {:.4}",
                zl,
                v,
                u,
                u / v,
                edge_share(u)
            );
        }
        let joint_sum: f64 = acc
            .joint
            .iter()
            .flat_map(|row| row.iter().map(|b| b.u_j))
            .sum();
        println!(
            "    CHECK {}: joint-sum/total={:.6} edge-total/total={:.6}",
            name,
            share(joint_sum),
            share(edge_total)
        );
    };
    print_class(
        "substrate (er>3)",
        &sub,
        &["z 0-0.315mm", "z 0.315-0.63", "z 0.63-0.945", "z 0.945-1.26", "z 1.26-1.575"],
    );
    print_class(
        "air (er<=1.5)",
        &air,
        &["z <=H (below plane)", "z H-H+1mm", "z H+1-H+2.5", "z H+2.5-H+5", "z H+5-H+10", "z >H+10mm"],
    );
    print_class("ptfe (1.5<er<=3)", &ptfe, &["all z"]);
}
