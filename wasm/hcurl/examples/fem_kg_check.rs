//! FEM round-21 follow-up probe (PREPARED, not yet run): discrete de Rham
//! check `K·G ≈ 0` on an arbitrary `.req` mesh.
//!
//! The AMS preconditioner assumes the discrete gradient `G` spans the
//! near-nullspace of the curl-curl stiffness `K`: `K·G = 0` exactly (the
//! discrete de Rham sequence). If that fails on the NT mesh — e.g. through
//! the edge-sign mapping or the length scaling — the coarse correction
//! corrects the wrong space, which is consistent with an outer iteration
//! that stalls and then blows up while every diagonal / nodal-system
//! diagnostic looks healthy (round-21 R1/R2).
//!
//! `K` is isolated from two volume assemblies exactly as in the
//! `ams::tests::gradient_is_curl_free` test: with
//! `T(ω) = (1/μr)·K − k0²·εc·Q`, the combination
//! `[T(ω₁) − r·T(ω₂)]/(1−r)`, `r = (ω₁/ω₂)²`, isolates `(1/μr)·K`
//! (the ABC lives in separate triplets and never enters).
//! `K·w` is applied triplet-by-triplet WITHOUT forming `K`, so peak
//! memory is the two triplet vecs (~2 × 1.9 GB on the M2 mesh) plus `G`.
//!
//! ```sh
//! cargo run --release --example fem_kg_check -- <request.req> [f1_hz f2_hz]
//! ```
//!
//! Prints `||K·Gφ||/(||K||_F·||Gφ||)` for a deterministic pseudo-random
//! nodal φ pinned to zero on PEC nodes (the nullspace of the *constrained*
//! curl-curl operator is gradients of potentials constant on PEC).
//! On the dipole fixture the in-crate test asserts this ratio < 1e-10.
//! No solver internals are touched: public `assemble_volume_triplets`
//! / `CsrMatrix` API only; the `G` construction mirrors `ams.rs`.

use hcurl_fem::abi::PointRequest;
use hcurl_fem::assembly::assemble_volume_triplets;
use hcurl_fem::basis::TET_EDGES;
use hcurl_fem::budget::Budget;
use hcurl_fem::csr::CsrMatrix;
use hcurl_fem::edge::build_edge_system;
use hcurl_fem::mesh::Mesh;
use num_complex::Complex64;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: fem_kg_check <request.req> [f1_hz f2_hz]");
    let f1: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3.0e9);
    let f2: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2.0e9);
    assert!(f1 != f2, "frequencies must differ");
    let bytes = std::fs::read(path).expect("read request file");
    let request = PointRequest::parse(&bytes).expect("parse request");
    let budget = Budget::none();

    let mesh = Mesh::from_request(&request).expect("mesh");
    let sys = build_edge_system(&mesh).expect("edge system");
    let n_free = sys.free_dof_count;
    println!(
        "tets={} active={} dofs={} freq1={:.4e} freq2={:.4e}",
        mesh.tet_count(),
        sys.active_tet_count,
        n_free,
        f1,
        f2
    );

    // --- Discrete gradient G (free-edge-DOFs x active nodes), as in ams.rs.
    let nv = mesh.vertex_count();
    let mut edge_uv = vec![(0u32, 0u32); sys.edge_count];
    let mut seen = vec![false; sys.edge_count];
    for (ord, &tet) in sys.active_tets.iter().enumerate() {
        let base = tet as usize * 4;
        for e in 0..6 {
            let id = sys.tet_edges[ord * 6 + e] as usize;
            if !seen[id] {
                seen[id] = true;
                let [la, lb] = TET_EDGES[e];
                let va = mesh.tetrahedra[base + la];
                let vb = mesh.tetrahedra[base + lb];
                edge_uv[id] = (va.min(vb), va.max(vb));
            }
        }
    }
    let mut edge_len = vec![0.0f64; sys.edge_count];
    for (id, &(u, v)) in edge_uv.iter().enumerate() {
        let pu = mesh.vertex(u);
        let pv = mesh.vertex(v);
        let dx = pv[0] - pu[0];
        let dy = pv[1] - pu[1];
        let dz = pv[2] - pu[2];
        edge_len[id] = (dx * dx + dy * dy + dz * dz).sqrt();
    }
    let mut node_active = vec![false; nv];
    for (id, &(u, v)) in edge_uv.iter().enumerate() {
        if sys.dof_of_edge[id] >= 0 {
            node_active[u as usize] = true;
            node_active[v as usize] = true;
        }
    }
    let mut node_dof = vec![-1i32; nv];
    let mut node_count = 0usize;
    for (i, &active) in node_active.iter().enumerate() {
        if active {
            node_dof[i] = node_count as i32;
            node_count += 1;
        }
    }
    let mut g_trip = Vec::with_capacity(2 * n_free);
    for (id, &(u, v)) in edge_uv.iter().enumerate() {
        let d = sys.dof_of_edge[id];
        if d < 0 {
            continue;
        }
        let e = d as usize;
        let inv_l = 1.0 / edge_len[id];
        g_trip.push((e, node_dof[u as usize] as usize, Complex64::new(-inv_l, 0.0)));
        g_trip.push((e, node_dof[v as usize] as usize, Complex64::new(inv_l, 0.0)));
    }
    let g = CsrMatrix::from_triplets(n_free, node_count, g_trip);
    println!("G built: {} x {}, nnz={}", g.nrows(), g.ncols(), g.nnz());

    // --- Deterministic pseudo-random nodal vector, zero on PEC nodes.
    let mut pec_nodal = vec![false; node_count];
    for (id, &(u, v)) in edge_uv.iter().enumerate() {
        if sys.dof_of_edge[id] < 0 {
            let du = node_dof[u as usize];
            if du >= 0 {
                pec_nodal[du as usize] = true;
            }
            let dv = node_dof[v as usize];
            if dv >= 0 {
                pec_nodal[dv as usize] = true;
            }
        }
    }
    let mut phi = vec![Complex64::new(0.0, 0.0); node_count];
    let mut s = 0x243F6A8885A308D3u64;
    for p in phi.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = (s as f64) / (u64::MAX as f64) - 0.5;
        *p = Complex64::new(u, 0.0);
    }
    for (p, &is_pec) in phi.iter_mut().zip(pec_nodal.iter()) {
        if is_pec {
            *p = Complex64::new(0.0, 0.0);
        }
    }
    let w = g.matvec(&phi);
    let w_norm: f64 = w.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
    println!("||G phi|| = {:.6e} (phi nodal dofs={}, pec-pinned={})",
        w_norm, node_count, pec_nodal.iter().filter(|&&b| b).count());
    assert!(w_norm > 0.0, "G phi must be nonzero");

    // --- K via two volume assemblies; apply K*w triplet-by-triplet.
    println!("assembling volume triplets at f1...", );
    let t1 = assemble_volume_triplets(&mesh, &sys, f1, &budget).expect("triplets f1");
    println!("  t1 len={}", t1.len());
    println!("assembling volume triplets at f2...");
    let t2 = assemble_volume_triplets(&mesh, &sys, f2, &budget).expect("triplets f2");
    println!("  t2 len={}", t2.len());
    assert_eq!(t1.len(), t2.len(), "same sparsity pattern expected");
    let r = (f1 / f2).powi(2);
    let mut kw = vec![Complex64::new(0.0, 0.0); n_free];
    let mut k_frob2 = 0.0f64;
    for k in 0..t1.len() {
        let (i1, j1, v1) = t1[k];
        let (i2, j2, v2) = t2[k];
        assert_eq!((i1, j1), (i2, j2), "triplet order must match at {k}");
        let kval = (v1 - v2 * r) / (1.0 - r);
        k_frob2 += kval.norm_sqr();
        kw[i1] += kval * w[j1];
    }
    drop(t1);
    drop(t2);
    let k_frob = k_frob2.sqrt();
    let kw_norm: f64 = kw.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
    let rel = kw_norm / (k_frob * w_norm);
    println!("||K||_F = {:.6e}", k_frob);
    println!("||K G phi|| = {:.6e}", kw_norm);
    println!("RESULT kg: ||K G phi||/(||K||_F ||G phi||) = {:.6e}", rel);
    println!(
        "verdict: {} (dipole-fixture bar is < 1e-10)",
        if rel < 1e-10 { "DE RHAM HOLDS" } else { "DE RHAM FAILS" }
    );
}
