//! FEM round-21 probe: AMS / nodal-system diagnostics on an arbitrary
//! coax `.req` mesh.
//!
//! Generalises the dipole-fixture-only `ams_diag.rs` to a `.req` path with
//! a coax RHS, plus env-selected preconditioner / inner sweeps / cap, so
//! preconditioner variants can be compared on the SAME (non-tensor) mesh
//! at a SHORT cap instead of another multi-hour full solve.
//!
//! ```sh
//! cargo run --release --example fem_ams_diag -- <req> stats
//! cargo run --release --example fem_ams_diag -- <req> solve
//! ```
//!
//! Env: `FEM_PRE=sgs|ams` (default `ams`), `FEM_AMS_ADDITIVE=1`
//! (additive AMS fallback instead of the multiplicative cycle),
//! `FEM_INNER_SWEEPS=N`
//! (default 3, AMS only), `FEM_MAX_ITER=N` (default 2000),
//! `FEM_TOL=e` (default 1e-7), `FEM_SOLVER=gmres|bicgstab` (default
//! `bicgstab`), `FEM_GMRES_M=N` (default 30, GMRES restart),
//! `FEM_DUMP_RESIDUAL=<path>` (write the TRUE residual r = b - A·x as
//! LE f64 (re, im) pairs after the solve),
//! `FEM_DUMP_DOFMAP=<path>` (one line per free DOF:
//! `dof edge_id v_lo v_hi length_mm`),
//! `FEM_DUMP_HESSENBERG=<path>` (GMRES only: write the UNROTATED
//! Hessenberg matrix of the first Arnoldi cycle as u64 LE m, f64 LE
//! beta, then (m+1)*m complex128 LE (re, im) pairs, row-major —
//! round-23 Ritz probe).
//! `FEM_RANDOM_START=<u64 seed>` (GMRES only: start the FIRST Arnoldi
//! cycle from a deterministic pseudo-random vector instead of M^-1 b —
//! round-24 Ritz probe. The run is a probe, not a solve: its printed
//! residual is NOT a solve residual; only the Hessenberg dump is graded).
//!
//! `stats` mode: assemble A + build AMS, print A and A_n diagonal stats,
//! RHS norm and port faces, then standalone inner BiCGSTAB+SGS solves on
//! `cn = G^T rhs` at tol 1e-2 and 1e-6 (cap 2000) — the direct test of
//! whether the nodal auxiliary system itself is solvable on this mesh.
//! No outer solve.
//!
//! `solve` mode: same setup, then one outer Krylov run with the
//! env-selected solver and preconditioner. Prints the AMS line in the
//! same format as `coax_ams`; the `[krylov]` trace (every 1000 iters,
//! from the shared `bicgstab` / `gmres`) lands in stderr, so variant
//! runs compare directly with the round-20 trace (AMS-default, M2 mesh:
//! iter 1000 → 0.8625, iter 2000 → 0.4537).
//!
//! The AMS build + inner-solve preamble run only when needed (stats
//! mode, or solve with pre=ams); Jacobi/SGS/GMRES runs skip them —
//! faster, and less memory, which matters for the GMRES Arnoldi basis.
//! The bicgstab+ams path is unchanged in behaviour from round 21.
//!
//! No solver internals are touched: this file only calls the public
//! `assemble_hcurl` / `AmsPreconditioner` / `bicgstab` / `gmres` API.

use hcurl_fem::abi::PointRequest;
use hcurl_fem::ams::AmsPreconditioner;
use hcurl_fem::assembly::assemble_hcurl;
use hcurl_fem::basis::TET_EDGES;
use hcurl_fem::budget::Budget;
use hcurl_fem::coax::{build_coax_rhs, coax_vi, find_port_faces};
use hcurl_fem::csr::CsrMatrix;
use hcurl_fem::edge::build_edge_system;
use hcurl_fem::krylov::{bicgstab, gmres, Preconditioner, DEFAULT_TOL};
use hcurl_fem::mesh::Mesh;
use hcurl_fem::port::reflection_coefficient;
use num_complex::Complex64;
use std::io::Write;
use std::time::Instant;

/// Sorted |diag| quantiles + zero/tiny counts for one matrix.
fn diag_stats(name: &str, m: &CsrMatrix) {
    let diag = m.diagonal();
    let n = diag.len();
    let mut mags: Vec<f64> = diag.iter().map(|d| d.norm()).collect();
    mags.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let max = mags.last().copied().unwrap_or(0.0);
    let q = |p: f64| -> f64 {
        if n == 0 {
            return 0.0;
        }
        mags[((p * (n - 1) as f64).round() as usize).min(n - 1)]
    };
    let zeros = mags.iter().filter(|&&v| v == 0.0).count();
    let tiny = if max > 0.0 {
        mags.iter().filter(|&&v| v < 1e-12 * max).count()
    } else {
        0
    };
    let tiny8 = if max > 0.0 {
        mags.iter().filter(|&&v| v < 1e-8 * max).count()
    } else {
        0
    };
    println!(
        "diag {}: n={} nnz={} frob={:.6e} |d| min={:.6e} p0.1={:.6e} p1={:.6e} med={:.6e} max={:.6e} zeros={} tiny1e-12={} tiny1e-8={}",
        name,
        n,
        m.nnz(),
        m.frobenius_norm(),
        q(0.0),
        q(0.001),
        q(0.01),
        q(0.5),
        max,
        zeros,
        tiny,
        tiny8
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: fem_ams_diag <request.req> <stats|solve>");
    let mode = args.get(2).map(|s| s.as_str()).unwrap_or("stats");
    assert!(
        mode == "stats" || mode == "solve",
        "mode must be stats or solve"
    );
    let bytes = std::fs::read(path).expect("read request file");
    let request = PointRequest::parse(&bytes).expect("parse request");
    let frequency_hz = request.frequency_hz;
    let budget = Budget::none();

    let mesh = Mesh::from_request(&request).expect("mesh");
    let cp = mesh.coax_port.expect("request must carry coax_port metadata");
    let sys = build_edge_system(&mesh).expect("edge system");
    let faces = find_port_faces(&mesh, &sys, &cp);
    let n_drive = faces.iter().filter(|f| !f.top).count();
    println!(
        "tets={} active={} dofs={} port faces: {} ({} drive, {} absorbing-only) freq={:.4e}",
        mesh.tet_count(),
        sys.active_tet_count,
        sys.free_dof_count,
        faces.len(),
        n_drive,
        faces.len() - n_drive,
        frequency_hz
    );

    let t = Instant::now();
    let matrix = assemble_hcurl(&mesh, &sys, frequency_hz, &budget).expect("assembly");
    println!("assembly: {:.1}s nnz={}", t.elapsed().as_secs_f64(), matrix.nnz());
    diag_stats("A", &matrix);

    let rhs = build_coax_rhs(&mesh, &sys, &cp, &faces, frequency_hz).expect("coax rhs");
    let rhs_norm: f64 = rhs.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
    let rhs_nnz = rhs.iter().filter(|c| **c != Complex64::new(0.0, 0.0)).count();
    println!("rhs: norm={:.6e} nnz={} / {}", rhs_norm, rhs_nnz, rhs.len());

    // Env selection is read BEFORE the AMS build so Jacobi/SGS/GMRES
    // runs can skip it (round-22 lazy build).
    let pre_name = std::env::var("FEM_PRE").unwrap_or_else(|_| "ams".to_string());
    let solver_name = std::env::var("FEM_SOLVER").unwrap_or_else(|_| "bicgstab".to_string());
    let inner_sweeps: u32 = std::env::var("FEM_INNER_SWEEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let gmres_m: usize = std::env::var("FEM_GMRES_M")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let max_iter: u32 = std::env::var("FEM_MAX_ITER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2000);
    let tol: f64 = std::env::var("FEM_TOL")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_TOL);
    let use_ams = pre_name != "sgs" && pre_name != "jacobi";
    let need_ams = mode == "stats" || (mode == "solve" && use_ams);

    let mut ams_opt: Option<AmsPreconditioner> = None;
    if need_ams {
        let t = Instant::now();
        let mut ams = AmsPreconditioner::build(&mesh, &sys, &matrix).expect("ams build");
        println!(
            "AMS build: {:.1}s, nodal dofs={} nodal nnz={}",
            t.elapsed().as_secs_f64(),
            ams.node_count(),
            ams.nodal_nnz()
        );
        diag_stats("A_nodal", ams.nodal_matrix());

        // Standalone inner solve on the true coarse RHS: is the nodal system
        // itself solvable on this mesh?
        let cn = ams.apply_g_t(&rhs);
        let cn_norm: f64 = cn.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
        println!("||G^T rhs|| = {:.6e}", cn_norm);
        for tol in [1e-2f64, 1e-6f64] {
            let t = Instant::now();
            let inner = bicgstab(
                ams.nodal_matrix(),
                &cn,
                tol,
                2000,
                Preconditioner::Sgs,
                &budget,
            )
            .unwrap();
            println!(
                "inner tol={:e}: iters={} conv={} res={:.6e} wall={:.1}s",
                tol,
                inner.iterations,
                inner.converged,
                inner.residual_norm,
                t.elapsed().as_secs_f64()
            );
        }
        ams.inner_sweeps = inner_sweeps;
        if std::env::var("FEM_AMS_ADDITIVE").is_ok() {
            ams.multiplicative = false;
        }
        println!(
            "AMS cycle: {}",
            if ams.multiplicative {
                "multiplicative"
            } else {
                "additive (FEM_AMS_ADDITIVE)"
            }
        );
        ams_opt = Some(ams);
    } else {
        println!("AMS build: skipped (pre={} does not need it)", pre_name);
    }

    if mode != "solve" {
        println!("stats done (no outer solve)");
        return;
    }

    let pre = match pre_name.as_str() {
        "sgs" => {
            println!(
                "solve: pre=SGS solver={} max_iter={} tol={:e}",
                solver_name, max_iter, tol
            );
            Preconditioner::Sgs
        }
        "jacobi" => {
            println!(
                "solve: pre=Jacobi solver={} max_iter={} tol={:e}",
                solver_name, max_iter, tol
            );
            Preconditioner::Jacobi
        }
        _ => {
            println!(
                "solve: pre=AMS inner_sweeps={} solver={} max_iter={} tol={:e}",
                inner_sweeps, solver_name, max_iter, tol
            );
            Preconditioner::Ams(ams_opt.expect("ams required for pre=ams"))
        }
    };
    let t = Instant::now();
    let hess_path = std::env::var("FEM_DUMP_HESSENBERG").ok();
    let random_start_seed: Option<u64> = std::env::var("FEM_RANDOM_START")
        .ok()
        .and_then(|s| s.parse().ok());
    let res = if solver_name == "gmres" {
        println!("solve: gmres restart m={}", gmres_m);
        gmres(
            &matrix,
            &rhs,
            tol,
            max_iter,
            gmres_m,
            pre,
            &budget,
            hess_path.as_deref(),
            random_start_seed,
        )
        .expect("solve")
    } else {
        bicgstab(&matrix, &rhs, tol, max_iter, pre, &budget).expect("solve")
    };
    println!(
        "AMS: iters={} conv={} residual={:.3e} wall={:.1}s",
        res.iterations,
        res.converged,
        res.residual_norm,
        t.elapsed().as_secs_f64()
    );

    // Zin / S11 at the solved iterate (meaningful only if converged).
    if let Ok((v_ref, i_ref)) = coax_vi(&mesh, &sys, &cp, &res.x, frequency_hz) {
        let zin = v_ref / i_ref;
        let s11 = reflection_coefficient(zin, 50.0);
        println!(
            "Zin = {:.4} {:+.4}j ohm  S11 = {:.2} dB",
            zin.re,
            zin.im,
            20.0 * s11.norm().log10()
        );
    }

    // Dumps for the round-22 residual-mode analysis: the TRUE residual
    // r = b - A·x (one matvec; never the solver recurrence) and the
    // free-DOF -> edge map (endpoints + length in mm).
    if let Ok(path) = std::env::var("FEM_DUMP_RESIDUAL") {
        let ax = matrix.matvec(&res.x);
        let mut rtrue = Vec::with_capacity(rhs.len());
        for k in 0..rhs.len() {
            rtrue.push(rhs[k] - ax[k]);
        }
        let r_norm: f64 = rtrue.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
        let true_rel = r_norm / rhs_norm;
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(&path).expect("create residual dump"),
        );
        for c in &rtrue {
            f.write_all(&c.re.to_le_bytes()).expect("write residual");
            f.write_all(&c.im.to_le_bytes()).expect("write residual");
        }
        drop(f);
        println!(
            "dump residual: {} n={} true_rel_res={:.6e} solver_rel_res={:.6e}",
            path,
            rtrue.len(),
            true_rel,
            res.residual_norm
        );
    }
    if let Ok(path) = std::env::var("FEM_DUMP_DOFMAP") {
        // Edge endpoints, first-seen over active tets in TET_EDGES order
        // (the same order build_edge_system numbers edges in).
        let mut endpoints: Vec<Option<(u32, u32)>> = vec![None; sys.edge_count];
        for (o, &tet) in sys.active_tets.iter().enumerate() {
            let base = tet as usize * 4;
            for e in 0..6 {
                let id = sys.tet_edges[o * 6 + e] as usize;
                if endpoints[id].is_none() {
                    let [a, b] = TET_EDGES[e];
                    endpoints[id] = Some((
                        mesh.tetrahedra[base + a],
                        mesh.tetrahedra[base + b],
                    ));
                }
            }
        }
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(&path).expect("create dofmap dump"),
        );
        let mut n_free = 0usize;
        for (id, &ref ep) in endpoints.iter().enumerate() {
            let dof = sys.dof_of_edge[id];
            if dof < 0 {
                continue;
            }
            let (va, vb) = ep.expect("edge endpoint");
            let (vlo, vhi) = if va < vb { (va, vb) } else { (vb, va) };
            let pa = mesh.vertex(vlo);
            let pb = mesh.vertex(vhi);
            let len_mm = ((pb[0] - pa[0]).powi(2)
                + (pb[1] - pa[1]).powi(2)
                + (pb[2] - pa[2]).powi(2))
            .sqrt()
                * 1000.0;
            writeln!(f, "{} {} {} {} {:.6}", dof, id, vlo, vhi, len_mm)
                .expect("write dofmap");
            n_free += 1;
        }
        drop(f);
        println!(
            "dump dofmap: {} n_free={} (lengths in mm)",
            path, n_free
        );
    }
}
