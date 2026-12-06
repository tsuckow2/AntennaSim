//! Compare build_snyder's Materials against a hand-rolled minimal
//! Snyder cavity (dielectric slab + ground/patch sheets, PEC post
//! cells excluded). Any ca/cb/pec-mask mismatch localizes the
//! voxelization defect that freezes the Snyder cavity.

use fdtd::geometry::{build_snyder, snyder_grid, DX, DY, DZ, NX, NY, NZ, X0, Y0, Z0};
use fdtd::material::Materials;

fn main() {
    let grid = snyder_grid();
    let dt = grid.courant_dt(0.1);
    let mut mat_a = Materials::vacuum(NX, NY, NZ, dt);
    let (_f, _w) = build_snyder(&grid, &mut mat_a, dt);

    // Hand-rolled: substrate box |x|,|y| <= 50.8mm, 0<=z<=1.575mm,
    // eps_r 4.4, sigma = 2 pi 2.5GHz eps0 4.4 0.02; ground sheets at
    // k=31, patch sheets at k=34 (patch footprint only). NO air
    // channel carve, NO probe anything.
    let mut mat_b = Materials::vacuum(NX, NY, NZ, dt);
    let eps_r = 4.4f32;
    let sigma = 2.0 * std::f32::consts::PI * 2.5e9 * 8.854_187_817e-12 * eps_r * 0.02;
    let sub_half = 101.6e-3f32 / 2.0;
    let (plx, ply) = (28.2084e-3f32 / 2.0, 37.5789e-3f32 / 2.0);
    for k in 0..NZ {
        for j in 0..NY {
            for i in 0..NX {
                // Ez center
                let (x, y, z) = (
                    (i as f32 + 0.5) * DX + X0,
                    (j as f32 + 0.5) * DY + Y0,
                    k as f32 * DZ + Z0,
                );
                if x.abs() <= sub_half && y.abs() <= sub_half && (0.0..=1.575e-3).contains(&z) {
                    mat_b.set_dielectric(2, grid.ez_idx(i, j, k), eps_r, sigma, dt);
                }
                // Ex center
                let (x, y, z) = (
                    i as f32 * DX + X0,
                    (j as f32 + 0.5) * DY + Y0,
                    (k as f32 + 0.5) * DZ + Z0,
                );
                if x.abs() <= sub_half && y.abs() <= sub_half && (0.0..=1.575e-3).contains(&z) {
                    mat_b.set_dielectric(0, grid.ex_idx(i, j, k), eps_r, sigma, dt);
                }
                // Ey center
                let (x, y, z) = (
                    (i as f32 + 0.5) * DX + X0,
                    j as f32 * DY + Y0,
                    (k as f32 + 0.5) * DZ + Z0,
                );
                if x.abs() <= sub_half && y.abs() <= sub_half && (0.0..=1.575e-3).contains(&z) {
                    mat_b.set_dielectric(1, grid.ey_idx(i, j, k), eps_r, sigma, dt);
                }
            }
        }
    }
    for j in 0..NY {
        for i in 0..=NX {
            let (x, y) = (i as f32 * DX + X0, (j as f32 + 0.5) * DY + Y0);
            if x.abs() <= sub_half && y.abs() <= sub_half {
                mat_b.set_pec(0, grid.ex_idx(i, j, 31));
            }
            if x.abs() <= plx && y.abs() <= ply {
                mat_b.set_pec(0, grid.ex_idx(i, j, 34));
            }
        }
    }
    for j in 0..=NY {
        for i in 0..NX {
            let (x, y) = ((i as f32 + 0.5) * DX + X0, j as f32 * DY + Y0);
            if x.abs() <= sub_half && y.abs() <= sub_half {
                mat_b.set_pec(1, grid.ey_idx(i, j, 31));
            }
            if x.abs() <= plx && y.abs() <= ply {
                mat_b.set_pec(1, grid.ey_idx(i, j, 34));
            }
        }
    }

    let names = ["ca_x/cb_x (Ex)", "ca_y/cb_y (Ey)", "ca_z/cb_z (Ez)"];
    let arrs_a = [
        (&mat_a.ca_x, &mat_a.cb_x),
        (&mat_a.ca_y, &mat_a.cb_y),
        (&mat_a.ca_z, &mat_a.cb_z),
    ];
    let arrs_b = [
        (&mat_b.ca_x, &mat_b.cb_x),
        (&mat_b.ca_y, &mat_b.cb_y),
        (&mat_b.ca_z, &mat_b.cb_z),
    ];
    for c in 0..3 {
        let (caa, cba) = arrs_a[c];
        let (cab, cbb) = arrs_b[c];
        let mut n_ca = 0usize;
        let mut n_cb = 0usize;
        let mut first: Vec<String> = Vec::new();
        for n in 0..caa.len() {
            if (caa[n] - cab[n]).abs() > 1e-7 {
                n_ca += 1;
                if first.len() < 4 {
                    first.push(format!("ca[{n}] {} vs {}", caa[n], cab[n]));
                }
            }
            if (cba[n] - cbb[n]).abs() > 1e-9 {
                n_cb += 1;
                if first.len() < 8 {
                    first.push(format!("cb[{n}] {} vs {}", cba[n], cbb[n]));
                }
            }
        }
        println!(
            "{}: ca mismatches {} / {}, cb mismatches {} / {}",
            names[c],
            n_ca,
            caa.len(),
            n_cb,
            cba.len()
        );
        for f in &first {
            println!("    {f}");
        }
    }
    // PEC masks
    for (nm, pa, pb) in [
        ("pec_x", &mat_a.pec_x, &mat_b.pec_x),
        ("pec_y", &mat_a.pec_y, &mat_b.pec_y),
        ("pec_z", &mat_a.pec_z, &mat_b.pec_z),
    ] {
        let mut np = 0usize;
        let mut only_a = 0usize;
        let mut only_b = 0usize;
        for n in 0..pa.len() {
            if pa[n] != pb[n] {
                np += 1;
                if pa[n] == 1 {
                    only_a += 1;
                } else {
                    only_b += 1;
                }
            }
        }
        println!("{nm} mismatches: {np} / {} (only in build_snyder: {only_a}, only in hand-rolled: {only_b})", pa.len());
    }
    // Sample values in the slab at the feed column and at an edge column
    for &(i, j, k) in &[(102usize, 115usize, 33usize), (88, 116, 33), (116, 116, 32)] {
        let idx = grid.ez_idx(i, j, k);
        println!(
            "Ez({i},{j},{k}): A ca={:.5} cb={:.6e} pec={} | B ca={:.5} cb={:.6e} pec={}",
            mat_a.ca_z[idx], mat_a.cb_z[idx], mat_a.pec_z[idx],
            mat_b.ca_z[idx], mat_b.cb_z[idx], mat_b.pec_z[idx]
        );
    }
}
