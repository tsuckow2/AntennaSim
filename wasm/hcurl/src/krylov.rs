//! Complex BiCGSTAB and restarted GMRES(m) with Jacobi / symmetric
//! Gauss–Seidel / auxiliary-space Maxwell preconditioning.
//!
//! Solves the general complex (non-Hermitian, complex-symmetric) system
//! `A·x = b` using the Hermitian inner product `⟨x,y⟩ = Σ conj(xₖ)·yₖ`.
//! Mirrors `bicgstab` in the TypeScript reference, including the exact
//! floating-point operation order, so iteration counts reproduce closely.
//!
//! Default production parameters: [`DEFAULT_TOL`] = 1e-7,
//! [`DEFAULT_MAX_ITER`] = 24000, [`Preconditioner::Sgs`].

use std::io::Write;

use num_complex::Complex64;

use crate::ams::AmsPreconditioner;
use crate::budget::Budget;
use crate::csr::CsrMatrix;
use crate::error::Result;

/// Default relative residual tolerance (validated value from the reference).
pub const DEFAULT_TOL: f64 = 1e-7;
/// Default iteration cap (raised 12000 -> 24000 in round 20: the M2
/// non-tensor mesh ran to the 12000 cap without converging, residual
/// 8.847e4; 24000 distinguishes "cap too low" from an NT-edge-system
/// cause, with the intermediate residual trace below showing the
/// decay rate past the old cap).
pub const DEFAULT_MAX_ITER: u32 = 24000;
/// Zero-division guard shared with the reference implementation.
const TINY: f64 = 1e-300;

/// Available left preconditioners.
#[derive(Debug, Clone)]
pub enum Preconditioner {
    /// Pointwise `x·conj(D)/|D|²` (kept for testing; pass-through on tiny diagonal).
    Jacobi,
    /// One symmetric sweep `M = (D+L)·D⁻¹·(D+U)` with the complex diagonal.
    Sgs,
    /// Auxiliary-space Maxwell (Hiptmair–Xu): multiplicative cycle of
    /// SGS smoother and coarse correction on the discrete-gradient
    /// (nodal) auxiliary space (additive fallback via
    /// `AmsPreconditioner::multiplicative`). Carries precomputed
    /// operator data; see [`crate::ams`].
    Ams(AmsPreconditioner),
}

/// Outcome of a BiCGSTAB run.
#[derive(Debug, Clone)]
pub struct KrylovResult {
    pub x: Vec<Complex64>,
    pub iterations: u32,
    /// Final relative residual `‖b − A·x‖₂/‖b‖₂`.
    pub residual_norm: f64,
    pub converged: bool,
}

/// Naive complex division with the reference's zero guard.
///
/// Note: this deliberately does **not** use a robust Smith-style division —
/// matching the reference's rounding behavior keeps iteration counts
/// comparable.
fn cdiv(a: Complex64, b: Complex64) -> Complex64 {
    let d = b.norm_sqr();
    if d < TINY {
        Complex64::new(0.0, 0.0)
    } else {
        Complex64::new(
            (a.re * b.re + a.im * b.im) / d,
            (a.im * b.re - a.re * b.im) / d,
        )
    }
}

fn norm2(v: &[Complex64]) -> f64 {
    // Pool-ordered reduction: a few ulps of drift vs the serial sum, well
    // inside the dipole parity tolerances.
    crate::par::sum_indexed(v.len(), |k| v[k].norm_sqr()).sqrt()
}

/// Hermitian inner product `Σ conj(aₖ)·bₖ`.
///
/// The parallel reduction order is pool-defined (see [`norm2`]).
fn dot_conj(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    crate::par::csum_indexed(a.len(), |k| {
        let (a1, a2) = (a[k].re, a[k].im);
        let (b1, b2) = (b[k].re, b[k].im);
        Complex64::new(a1 * b1 + a2 * b2, a1 * b2 - a2 * b1)
    })
}

/// Diagonal data for the pointwise smoothers (Jacobi / SGS).
///
/// `pub(crate)` so the AMS module can precompute it once for the nodal
/// auxiliary matrix instead of rebuilding it per outer iteration.
#[derive(Debug, Clone)]
pub(crate) struct PreconditionerData {
    diag: Vec<Complex64>,
    inv_diag: Vec<Complex64>, // conj(D)/|D|², or 1 on tiny diagonal
}

/// Reused work buffers for [`PreconditionerData::apply`], allocated
/// once per Krylov run: SGS forward sweep, AMS-cycle residual, and
/// AMS-cycle smoother delta.
#[derive(Debug, Clone)]
pub(crate) struct PreconditionerScratch {
    sgs: Vec<Complex64>,
    residual: Vec<Complex64>,
    delta: Vec<Complex64>,
}

impl PreconditionerScratch {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            sgs: vec![Complex64::new(0.0, 0.0); n],
            residual: vec![Complex64::new(0.0, 0.0); n],
            delta: vec![Complex64::new(0.0, 0.0); n],
        }
    }
}

impl PreconditionerData {
    pub(crate) fn new(matrix: &CsrMatrix) -> Self {
        let n = matrix.nrows();
        let mut diag = vec![Complex64::new(0.0, 0.0); n];
        let mut inv_diag = vec![Complex64::new(1.0, 0.0); n];
        for r in 0..n {
            let (cols, vals) = matrix.row(r);
            if let Ok(pos) = cols.binary_search(&r) {
                let d = vals[pos];
                diag[r] = d;
                let den = d.norm_sqr();
                if den >= TINY {
                    inv_diag[r] = Complex64::new(d.re / den, -d.im / den);
                }
            }
        }
        Self { diag, inv_diag }
    }

    /// `y = M⁻¹·x` into `out`, reusing `scratch` buffers (no per-apply
    /// allocation).
    fn apply(
        &self,
        matrix: &CsrMatrix,
        pre: &Preconditioner,
        x: &[Complex64],
        out: &mut [Complex64],
        scratch: &mut PreconditionerScratch,
        budget: &Budget,
    ) -> Result<()> {
        match pre {
            Preconditioner::Jacobi => {
                let n = matrix.nrows();
                for k in 0..n {
                    out[k] = x[k] * self.inv_diag[k];
                }
            }
            Preconditioner::Sgs => {
                self.sgs_apply(matrix, x, out, &mut scratch.sgs);
            }
            Preconditioner::Ams(ams) if !ams.multiplicative => {
                // Additive fallback: smoother and coarse correction
                // both applied to the same residual.
                self.sgs_apply(matrix, x, out, &mut scratch.sgs);
                ams.apply_correction(x, out, budget)?;
            }
            Preconditioner::Ams(ams) => {
                // Multiplicative Hiptmair–Xu cycle: SGS smoother,
                // coarse discrete-gradient correction on the
                // residual, SGS smoother on the new residual. The
                // additive form double-counts the gradient-space
                // component the smoother already partially handles
                // (measured: airgap NT hint8 diverged additive,
                // converged 2,720 iters multiplicative; Snyder
                // tensor-graded 1,270 -> 474 iters).
                self.sgs_apply(matrix, x, out, &mut scratch.sgs);
                // residual = x - A·out
                matrix.matvec_into(out, &mut scratch.residual);
                for k in 0..matrix.nrows() {
                    scratch.residual[k] = x[k] - scratch.residual[k];
                }
                ams.apply_correction(&scratch.residual, out, budget)?;
                matrix.matvec_into(out, &mut scratch.residual);
                for k in 0..matrix.nrows() {
                    scratch.residual[k] = x[k] - scratch.residual[k];
                }
                // delta = SGS(residual); out += delta.
                self.sgs_apply(
                    matrix,
                    &scratch.residual,
                    &mut scratch.delta,
                    &mut scratch.sgs,
                );
                for k in 0..matrix.nrows() {
                    out[k] += scratch.delta[k];
                }
            }
        }
        Ok(())
    }

    /// One symmetric Gauss–Seidel sweep `M = (D+L)·D⁻¹·(D+U)`.
    pub(crate) fn sgs_apply(
        &self,
        matrix: &CsrMatrix,
        x: &[Complex64],
        out: &mut [Complex64],
        scratch: &mut [Complex64],
    ) {
        let n = matrix.nrows();
        // Forward: (D + L)·y = x.
        for i in 0..n {
            let mut s = x[i];
            let (cols, vals) = matrix.row(i);
            for (&j, &a) in cols.iter().zip(vals.iter()) {
                if j < i {
                    s -= a * scratch[j];
                }
            }
            let d = self.diag[i];
            scratch[i] = if d.norm_sqr() < TINY {
                s // pass through undivided
            } else {
                cdiv(s, d)
            };
        }
        // Backward: (D + U)·z = D·y.
        for i in (0..n).rev() {
            let d = self.diag[i];
            let mut s = d * scratch[i];
            let (cols, vals) = matrix.row(i);
            for (&j, &a) in cols.iter().zip(vals.iter()) {
                if j > i {
                    s -= a * out[j];
                }
            }
            out[i] = if d.norm_sqr() < TINY {
                s // pass through undivided
            } else {
                cdiv(s, d)
            };
        }
    }
}

/// Run BiCGSTAB on `matrix·x = b`.
///
/// Returns [`Error::Cancelled`]/[`Error::Timeout`] if `budget` trips;
/// non-convergence is reported via `converged: false` (the caller maps it
/// to a solver error), never as `Err`.
pub fn bicgstab(
    matrix: &CsrMatrix,
    b: &[Complex64],
    tol: f64,
    max_iter: u32,
    pre: Preconditioner,
    budget: &Budget,
) -> Result<KrylovResult> {
    let n = matrix.nrows();
    assert_eq!(matrix.ncols(), n, "BiCGSTAB requires a square matrix");
    assert_eq!(b.len(), n, "RHS dimension mismatch");

    let done =
        |iterations: u32, residual_norm: f64, converged: bool, x: Vec<Complex64>| KrylovResult {
            x,
            iterations,
            residual_norm,
            converged,
        };

    let b_norm = norm2(b);
    if !(b_norm > 0.0) || !b_norm.is_finite() {
        return Ok(done(0, f64::NAN, false, vec![Complex64::new(0.0, 0.0); n]));
    }

    let pre_data = PreconditionerData::new(matrix);
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    let mut r = b.to_vec();
    let r_hat = b.to_vec();
    let mut p = vec![Complex64::new(0.0, 0.0); n];
    let mut v = vec![Complex64::new(0.0, 0.0); n];
    let mut s = vec![Complex64::new(0.0, 0.0); n];
    let mut t = vec![Complex64::new(0.0, 0.0); n];
    let mut z = vec![Complex64::new(0.0, 0.0); n];
    let mut ph = vec![Complex64::new(0.0, 0.0); n];
    let mut scratch = PreconditionerScratch::new(n);

    let mut rho: Complex64;
    let mut rho_prev = Complex64::new(1.0, 0.0);
    let mut alpha = Complex64::new(1.0, 0.0);
    let mut omega = Complex64::new(1.0, 0.0);

    for iter in 1..=max_iter {
        budget.check()?;

        rho = dot_conj(&r_hat, &r);
        if rho.norm() < TINY {
            return Ok(done(iter, norm2(&r) / b_norm, false, x));
        }
        let beta = cdiv(rho, rho_prev) * cdiv(alpha, omega);
        // Each k is independent: disjoint writes, bit-identical to serial.
        crate::par::for_each_indexed_mut(&mut p, |k, pk| {
            *pk = r[k] + beta * (*pk - omega * v[k]);
        });
        pre_data.apply(matrix, &pre, &p, &mut ph, &mut scratch, budget)?;
        matrix.matvec_into(&ph, &mut v);
        alpha = cdiv(rho, dot_conj(&r_hat, &v));
        crate::par::for_each_indexed_mut(&mut s, |k, sk| {
            *sk = r[k] - alpha * v[k];
        });
        let s_norm = norm2(&s) / b_norm;
        if s_norm < tol && s_norm.is_finite() {
            crate::par::for_each_indexed_mut(&mut x, |k, xk| {
                *xk += alpha * ph[k];
            });
            return Ok(done(iter, s_norm, true, x));
        }
        pre_data.apply(matrix, &pre, &s, &mut z, &mut scratch, budget)?;
        matrix.matvec_into(&z, &mut t);
        omega = cdiv(dot_conj(&t, &s), dot_conj(&t, &t));
        crate::par::for_each_indexed_mut(&mut x, |k, xk| {
            *xk += alpha * ph[k] + omega * z[k];
        });
        crate::par::for_each_indexed_mut(&mut r, |k, rk| {
            *rk = s[k] - omega * t[k];
        });
        let r_norm = norm2(&r) / b_norm;
        // Round-20 diagnostic: intermediate residual trajectory, so a
        // raised-cap run shows whether the residual is still decaying
        // at the old cap (cap too low) or has plateaued (solver/mesh
        // cause). Log-only; no effect on the iteration.
        if iter % 1000 == 0 {
            eprintln!("[krylov] iter={} residual={:.6e}", iter, r_norm);
        }
        if r_norm < tol && r_norm.is_finite() {
            return Ok(done(iter, r_norm, true, x));
        }
        if omega.norm() < TINY {
            return Ok(done(iter, r_norm, false, x));
        }
        rho_prev = rho;
    }
    Ok(done(max_iter, norm2(&r) / b_norm, false, x))
}

/// Back-substitution for the small upper-triangular system `R·y = g`
/// produced by the GMRES Givens rotations (`R[i][k] = h[i][k]`,
/// `i <= k < m`). A near-zero diagonal falls back to `y[i] = 0` via the
/// shared [`cdiv`] guard (rank-deficient subspace direction contributes
/// nothing) rather than erroring.
fn back_substitute(h: &[Vec<Complex64>], g: &[Complex64], m: usize) -> Vec<Complex64> {
    let mut y = vec![Complex64::new(0.0, 0.0); m];
    for i in (0..m).rev() {
        let mut s = g[i];
        for k in (i + 1)..m {
            s -= h[i][k] * y[k];
        }
        y[i] = cdiv(s, h[i][i]);
    }
    y
}

/// Run left-preconditioned restarted GMRES(`restart`) on `matrix·x = b`.
///
/// Round-22 probe (Jacobi/GMRES leg): a different Krylov method
/// discriminates method-breakdown from system-conditioning on the NT edge
/// system, where BiCGSTAB stalls under every preconditioner. Same result
/// contract as [`bicgstab`]: the reported residual is the TRUE relative
/// residual `‖b − A·x‖₂/‖b‖₂` recomputed by one matvec at each restart
/// (never the least-squares estimate), and `converged` only when that
/// true residual is below `tol`. Each Arnoldi step (one matvec + one
/// preconditioner apply) counts as one iteration, so a run compares
/// directly with BiCGSTAB at the same cap; the `[krylov]` trace prints
/// at multiples of 1000 steps with the true residual of the GMRES
/// iterate at that point.
///
/// Method: Arnoldi with two-pass modified Gram–Schmidt (twice is
/// enough), incremental complex Givens rotations
/// (`c = conj(f)/r`, `s = conj(g)/r`, `r = sqrt(|f|²+|g|²)`) applied to
/// the Hessenberg column and the right-hand side as each column is
/// built. A happy breakdown (`h_{j+1,j} = 0`, invariant subspace) ends
/// the cycle early and checks the true residual — the least-squares
/// solution is then exact in the subspace, so a residual above `tol`
/// means the method cannot proceed, not that it needs more iterations.
///
/// Round-23 spectrum probe (S1): when `dump_hessenberg` is `Some(path)`,
/// the UNROTATED Hessenberg matrix of the FIRST Arnoldi cycle is written
/// there (u64 LE m, f64 LE beta, then (m+1)*m complex128 LE (re, im)
/// pairs, row-major), so Ritz / harmonic Ritz values of the
/// preconditioned operator can be computed offline. The running `h` is
/// rotated in place by the Givens updates, so an unrotated copy `h_raw`
/// is kept alongside it; only the first cycle is dumped.
///
/// Round-24 spectrum probe (S2): when `random_start_seed` is
/// `Some(seed)`, the FIRST Arnoldi cycle starts from a deterministic
/// pseudo-random vector instead of M^-1 b (see `random_start_vector`).
/// The dumped Hessenberg is then the Arnoldi relation of the
/// preconditioned operator from a generic start, so Ritz / harmonic
/// Ritz values are not hostage to b-reachability. The run is a probe,
/// not a solve: the returned residual does not minimise ||b - A x||.
/// Only the first cycle is random-started.
/// Deterministic pseudo-random start vector (round-24 S2 probe).
/// xorshift64* (Vigna); uniform(-1, 1) independent real/imag parts.
/// Seed 0 maps to a fixed nonzero fallback (state 0 is absorbing).
fn random_start_vector(n: usize, seed: u64) -> Vec<Complex64> {
    let mut s = if seed == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        seed
    };
    let mut next_u64 = || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        s.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    let mut next_f64 = || {
        // 53 random bits -> [0, 1), then scaled to [-1, 1).
        let u = next_u64() >> 11;
        (u as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    (0..n)
        .map(|_| Complex64::new(next_f64(), next_f64()))
        .collect()
}

pub fn gmres(
    matrix: &CsrMatrix,
    b: &[Complex64],
    tol: f64,
    max_iter: u32,
    restart: usize,
    pre: Preconditioner,
    budget: &Budget,
    dump_hessenberg: Option<&str>,
    random_start_seed: Option<u64>,
) -> Result<KrylovResult> {
    let n = matrix.nrows();
    assert_eq!(matrix.ncols(), n, "GMRES requires a square matrix");
    assert_eq!(b.len(), n, "RHS dimension mismatch");
    assert!(restart >= 1, "GMRES restart must be >= 1");

    let done =
        |iterations: u32, residual_norm: f64, converged: bool, x: Vec<Complex64>| KrylovResult {
            x,
            iterations,
            residual_norm,
            converged,
        };

    let b_norm = norm2(b);
    if !(b_norm > 0.0) || !b_norm.is_finite() {
        return Ok(done(0, f64::NAN, false, vec![Complex64::new(0.0, 0.0); n]));
    }

    let pre_data = PreconditionerData::new(matrix);
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    let mut scratch = PreconditionerScratch::new(n);
    let mut av = vec![Complex64::new(0.0, 0.0); n];
    let mut w = vec![Complex64::new(0.0, 0.0); n];

    // True residual at x = 0 is 1.0; the first cycle starts from
    // z = M^-1 b.
    let mut r = b.to_vec();
    let mut z = vec![Complex64::new(0.0, 0.0); n];
    pre_data.apply(matrix, &pre, &r, &mut z, &mut scratch, budget)?;
    let mut beta = norm2(&z);
    if !(beta > 0.0) || !beta.is_finite() {
        return Ok(done(0, 1.0, false, x));
    }

    // Round-24 spectrum probe (S2): a random first-cycle start vector
    // instead of M^-1 b. The dumped Hessenberg is then the Arnoldi
    // relation of M^-1 A from a generic start, so Ritz values are not
    // hostage to b-reachability. The run is a PROBE, not a solve: the
    // least-squares solution minimises over K(M^-1 A, rand), not
    // K(M^-1 A, M^-1 b), so the returned residual is NOT a solve
    // residual. Only the first cycle is random-started; later cycles
    // (if any) start from the true residual as usual.
    if let Some(seed) = random_start_seed {
        z = random_start_vector(n, seed);
        beta = norm2(&z);
        if !(beta > 0.0) || !beta.is_finite() {
            return Ok(done(0, 1.0, false, x));
        }
        eprintln!(
            "random-start probe: seed={} — hessenberg dumped; residual is NOT a solve residual",
            seed
        );
    }

    let mut total: u32 = 0;
    let mut rel_res = 1.0f64;
    let mut hessenberg_dumped = false;
    loop {
        if total >= max_iter {
            return Ok(done(total, rel_res, false, x));
        }
        budget.check()?;
        let m_eff = (restart as u32).min(max_iter - total) as usize;

        // Arnoldi basis v[0..=m_eff]; H is (m_eff+1) x m_eff, rotated in
        // place (rows 0..=j of column j hold R after rotation j); g is
        // the rotated right-hand side (length m_eff+1).
        let mut v: Vec<Vec<Complex64>> = vec![vec![Complex64::new(0.0, 0.0); n]; m_eff + 1];
        for k in 0..n {
            v[0][k] = z[k] / beta;
        }
        let mut h = vec![vec![Complex64::new(0.0, 0.0); m_eff]; m_eff + 1];
        // Unrotated copy for the round-23 Ritz probe (h is rotated in
        // place by the Givens updates below).
        let mut h_raw = vec![vec![Complex64::new(0.0, 0.0); m_eff]; m_eff + 1];
        let mut g = vec![Complex64::new(0.0, 0.0); m_eff + 1];
        g[0] = Complex64::new(beta, 0.0);
        let mut cs = vec![Complex64::new(0.0, 0.0); m_eff];
        let mut sn = vec![Complex64::new(0.0, 0.0); m_eff];

        let mut steps = 0usize;
        let mut broke = false;
        for j in 0..m_eff {
            budget.check()?;
            // w = M^-1 A v[j].
            matrix.matvec_into(&v[j], &mut av);
            pre_data.apply(matrix, &pre, &av, &mut w, &mut scratch, budget)?;
            let w_norm = norm2(&w);
            // Two-pass modified Gram-Schmidt against v[0..=j].
            for _pass in 0..2 {
                for i in 0..=j {
                    let hij = dot_conj(&v[i], &w);
                    h[i][j] += hij;
                    let vi = &v[i];
                    crate::par::for_each_indexed_mut(&mut w, |k, wk| {
                        *wk -= hij * vi[k];
                    });
                }
            }
            let hj1 = norm2(&w);
            h[j + 1][j] = Complex64::new(hj1, 0.0);
            // Happy breakdown: the new direction is roundoff-level
            // relative to ||M^-1 A v[j]||, so the Krylov subspace is
            // (numerically) invariant. The 1e-12 relative threshold is
            // ~100x above two-pass MGS roundoff (~m*eps) and far below
            // any genuine direction.
            if hj1 < TINY || hj1 <= 1e-12 * w_norm {
                broke = true;
            } else {
                for k in 0..n {
                    v[j + 1][k] = w[k] / hj1;
                }
            }
            // Unrotated Hessenberg column for the Ritz probe (round 23):
            // the rotation loop below overwrites h in place.
            for i in 0..=j + 1 {
                h_raw[i][j] = h[i][j];
            }
            // Apply the stored rotations 0..j-1 to the new column.
            for i in 0..j {
                let (a, bb) = (h[i][j], h[i + 1][j]);
                let (c, s) = (cs[i], sn[i]);
                h[i][j] = c * a + s * bb;
                h[i + 1][j] = -s.conj() * a + c.conj() * bb;
            }
            // Rotation j zeroes h[j+1][j]; with a breakdown (gg = 0) it
            // is the diagonal unitary (c = conj(f)/|f|, s = 0).
            let f = h[j][j];
            let gg = h[j + 1][j];
            let rr = (f.norm_sqr() + gg.norm_sqr()).sqrt();
            let (c, s) = if rr < TINY {
                (Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0))
            } else {
                (f.conj() / rr, gg.conj() / rr)
            };
            cs[j] = c;
            sn[j] = s;
            h[j][j] = c * f + s * gg;
            h[j + 1][j] = Complex64::new(0.0, 0.0);
            let (gj, gj1) = (g[j], g[j + 1]);
            g[j] = c * gj + s * gj1;
            g[j + 1] = -s.conj() * gj + c.conj() * gj1;

            steps = j + 1;
            total += 1;
            if total % 1000 == 0 {
                // True residual of the GMRES iterate at this point
                // (partial least-squares solve over the columns so far).
                let y = back_substitute(&h, &g, steps);
                let mut x_tmp = x.clone();
                for i in 0..steps {
                    let yi = y[i];
                    let vi = &v[i];
                    crate::par::for_each_indexed_mut(&mut x_tmp, |k, xk| {
                        *xk += yi * vi[k];
                    });
                }
                let mut r_tmp = matrix.matvec(&x_tmp);
                for k in 0..n {
                    r_tmp[k] = b[k] - r_tmp[k];
                }
                eprintln!(
                    "[krylov] iter={} residual={:.6e}",
                    total,
                    norm2(&r_tmp) / b_norm
                );
            }
            if broke {
                break;
            }
        }

        // Ritz probe (round 23): dump the first cycle's unrotated
        // Hessenberg matrix. beta is still this cycle's start beta here
        // (it is reassigned for the next cycle at the end of the loop).
        if !hessenberg_dumped {
            if let Some(path) = dump_hessenberg {
                let mut f = std::io::BufWriter::new(
                    std::fs::File::create(path).expect("create hessenberg dump"),
                );
                f.write_all(&(steps as u64).to_le_bytes())
                    .expect("write hessenberg");
                f.write_all(&beta.to_le_bytes()).expect("write hessenberg");
                for i in 0..=steps {
                    for j in 0..steps {
                        let c = h_raw[i][j];
                        f.write_all(&c.re.to_le_bytes()).expect("write hessenberg");
                        f.write_all(&c.im.to_le_bytes()).expect("write hessenberg");
                    }
                }
                drop(f);
                eprintln!("dump hessenberg: {} m={} beta={:.6e}", path, steps, beta);
                hessenberg_dumped = true;
            }
        }

        // Cycle-end update: x += V·y, then the TRUE residual.
        let y = back_substitute(&h, &g, steps);
        for i in 0..steps {
            let yi = y[i];
            let vi = &v[i];
            crate::par::for_each_indexed_mut(&mut x, |k, xk| {
                *xk += yi * vi[k];
            });
        }
        r = matrix.matvec(&x);
        for k in 0..n {
            r[k] = b[k] - r[k];
        }
        rel_res = norm2(&r) / b_norm;
        if rel_res < tol && rel_res.is_finite() {
            return Ok(done(total, rel_res, true, x));
        }
        if broke {
            // Invariant subspace exhausted: the least-squares solution
            // is exact in the subspace, so no further GMRES iteration
            // can improve on this residual.
            return Ok(done(total, rel_res, false, x));
        }
        if total >= max_iter {
            return Ok(done(total, rel_res, false, x));
        }
        // Next cycle starts from the fresh preconditioned true residual.
        pre_data.apply(matrix, &pre, &r, &mut z, &mut scratch, budget)?;
        beta = norm2(&z);
        if !(beta > 0.0) || !beta.is_finite() {
            return Ok(done(total, rel_res, false, x));
        }
    }
}

#[cfg(test)]
mod tests {    use super::*;
    use crate::budget::Budget;

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    /// Small complex-symmetric, diagonally dominant system with a known
    /// solution x = [1+j, 2−j].
    fn small_system() -> (CsrMatrix, Vec<Complex64>, Vec<Complex64>) {
        let x_exact = vec![c(1.0, 1.0), c(2.0, -1.0)];
        let a = CsrMatrix::from_triplets(
            2,
            2,
            vec![
                (0, 0, c(4.0, 1.0)),
                (0, 1, c(1.0, -1.0)),
                (1, 0, c(1.0, -1.0)),
                (1, 1, c(5.0, 2.0)),
            ],
        );
        let b = a.matvec(&x_exact);
        (a, b, x_exact)
    }

    #[test]
    fn converges_to_known_solution() {
        let (a, b, x_exact) = small_system();
        for pre in [Preconditioner::Jacobi, Preconditioner::Sgs] {
            let res = bicgstab(&a, &b, 1e-10, 100, pre.clone(), &Budget::none()).unwrap();
            assert!(res.converged, "pre={pre:?}");
            for (got, want) in res.x.iter().zip(x_exact.iter()) {
                assert!(
                    (got - want).norm() < 1e-8,
                    "pre={pre:?} got={got} want={want}"
                );
            }
            assert!(res.residual_norm < 1e-10);
        }
    }

    #[test]
    fn reports_non_convergence_instead_of_erroring() {
        let (a, b, _) = small_system();
        // One iteration is not enough for 1e-14 on this system.
        let res = bicgstab(&a, &b, 1e-14, 1, Preconditioner::Jacobi, &Budget::none()).unwrap();
        assert!(!res.converged);
        assert_eq!(res.iterations, 1);
    }

    #[test]
    fn degenerate_rhs_returns_not_converged() {
        let (a, _, _) = small_system();
        let b = vec![c(0.0, 0.0), c(0.0, 0.0)];
        let res = bicgstab(&a, &b, 1e-8, 100, Preconditioner::Jacobi, &Budget::none()).unwrap();
        assert!(!res.converged);
        assert!(res.residual_norm.is_nan());
    }

    #[test]
    fn gmres_converges_to_known_solution() {
        // Same small system as the BiCGSTAB test; GMRES(10) is full
        // GMRES here (n = 2), so it must converge in <= 2 steps.
        let (a, b, x_exact) = small_system();
        for pre in [Preconditioner::Jacobi, Preconditioner::Sgs] {
            let res = gmres(&a, &b, 1e-10, 100, 10, pre.clone(), &Budget::none(), None, None).unwrap();
            assert!(res.converged, "pre={pre:?}");
            assert!(res.iterations <= 2, "iters={}", res.iterations);
            for (got, want) in res.x.iter().zip(x_exact.iter()) {
                assert!(
                    (got - want).norm() < 1e-8,
                    "pre={pre:?} got={got} want={want}"
                );
            }
            assert!(res.residual_norm < 1e-10);
        }
    }

    #[test]
    fn gmres_restarted_converges_and_matches_bicgstab() {
        // GMRES(1) restarts every step; it must still converge on the
        // small system, and its solution must match BiCGSTAB's.
        let (a, b, x_exact) = small_system();
        let g = gmres(&a, &b, 1e-10, 100, 1, Preconditioner::Jacobi, &Budget::none(), None, None).unwrap();
        assert!(g.converged, "gmres(1) iters={}", g.iterations);
        let s = bicgstab(&a, &b, 1e-10, 100, Preconditioner::Jacobi, &Budget::none()).unwrap();
        assert!(s.converged);
        for (gg, ss) in g.x.iter().zip(s.x.iter()) {
            assert!((gg - ss).norm() < 1e-8, "gmres={gg} bicgstab={ss}");
        }
        for (got, want) in g.x.iter().zip(x_exact.iter()) {
            assert!((got - want).norm() < 1e-8);
        }
    }

    #[test]
    fn gmres_hessenberg_dump_round_trips() {
        // Round-23 Ritz probe: the dump must not disturb the solve, and
        // the file must parse in the frozen format (u64 LE m, f64 LE
        // beta, (m+1)*m complex128 LE (re, im) pairs, row-major).
        let (a, b, _) = small_system();
        let path = std::env::temp_dir().join("r23-hess-test.bin");
        let res = gmres(
            &a,
            &b,
            1e-10,
            2,
            2,
            Preconditioner::Jacobi,
            &Budget::none(),
            Some(path.to_str().unwrap()),
            None,
        )
        .unwrap();
        assert!(res.converged, "full GMRES on 2x2 must converge");
        assert_eq!(res.iterations, 2);
        let raw = std::fs::read(&path).unwrap();
        assert_eq!(raw.len(), 8 + 8 + 16 * (2 + 1) * 2);
        let m = u64::from_le_bytes(raw[0..8].try_into().unwrap());
        assert_eq!(m, 2);
        let beta = f64::from_le_bytes(raw[8..16].try_into().unwrap());
        assert!(beta > 0.0 && beta.is_finite());
        // Last row: only the subdiagonal entry may be nonzero.
        // Entry (i, j) re-part is at byte 16 + 16 * (i * m + j).
        let h20 = f64::from_le_bytes(raw[16 + 16 * 4..16 + 16 * 4 + 8].try_into().unwrap());
        assert!(h20.abs() < 1e-12, "H[2,0] must be zero, got {h20}");
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn gmres_random_start_dump_is_deterministic_and_differs() {
        // Round-24 Ritz probe: same seed -> identical dump bytes;
        // different seed (or the drive start) -> a different dump.
        // The runs are probes, not solves: no convergence is asserted.
        let (a, b, _) = small_system();
        let dir = std::env::temp_dir();
        let p1 = dir.join("r24-hess-seed1.bin");
        let p1b = dir.join("r24-hess-seed1b.bin");
        let p2 = dir.join("r24-hess-seed2.bin");
        let p0 = dir.join("r24-hess-drive.bin");
        let run = |path: &std::path::Path, seed: Option<u64>| {
            gmres(
                &a,
                &b,
                1e-10,
                2,
                2,
                Preconditioner::Jacobi,
                &Budget::none(),
                Some(path.to_str().unwrap()),
                seed,
            )
            .unwrap()
        };
        run(&p1, Some(1));
        run(&p1b, Some(1));
        run(&p2, Some(2));
        run(&p0, None);
        let d1 = std::fs::read(&p1).unwrap();
        let d1b = std::fs::read(&p1b).unwrap();
        let d2 = std::fs::read(&p2).unwrap();
        let d0 = std::fs::read(&p0).unwrap();
        assert_eq!(d1, d1b, "same seed must give an identical dump");
        assert_ne!(d1, d2, "different seeds must give different dumps");
        assert_ne!(d1, d0, "random start must differ from the drive start");
        for p in [&p1, &p1b, &p2, &p0] {
            std::fs::remove_file(p).unwrap();
        }
    }

    #[test]
    fn gmres_reports_non_convergence_instead_of_erroring() {
        let (a, b, _) = small_system();
        let res = gmres(&a, &b, 1e-14, 1, 10, Preconditioner::Jacobi, &Budget::none(), None, None).unwrap();
        assert!(!res.converged);
        assert_eq!(res.iterations, 1);
    }

    #[test]
    fn gmres_degenerate_rhs_returns_not_converged() {
        let (a, _, _) = small_system();
        let b = vec![c(0.0, 0.0), c(0.0, 0.0)];
        let res = gmres(&a, &b, 1e-8, 100, 10, Preconditioner::Jacobi, &Budget::none(), None, None).unwrap();
        assert!(!res.converged);
        assert!(res.residual_norm.is_nan());
    }

    #[test]
    fn sgs_sweep_matches_hand_computation() {
        // 2x2 real system; one SGS sweep on r = [3, 3]:
        // forward:  y0 = 3/4; y1 = (3 − 1·y0)/5 = 0.45
        // backward: z1 = 5·0.45/5 = 0.45; z0 = (4·0.75 − 1·0.45)/4 = 0.6375
        let a = CsrMatrix::from_triplets(
            2,
            2,
            vec![
                (0, 0, c(4.0, 0.0)),
                (0, 1, c(1.0, 0.0)),
                (1, 0, c(1.0, 0.0)),
                (1, 1, c(5.0, 0.0)),
            ],
        );
        let pre = PreconditionerData::new(&a);
        let x = vec![c(3.0, 0.0), c(3.0, 0.0)];
        let mut out = vec![c(0.0, 0.0); 2];
        let mut scratch = PreconditionerScratch::new(2);
        pre.apply(
            &a,
            &Preconditioner::Sgs,
            &x,
            &mut out,
            &mut scratch,
            &Budget::none(),
        )
        .unwrap();
        assert!((out[0].re - 0.6375).abs() < 1e-12, "z0={}", out[0]);
        assert!((out[1].re - 0.45).abs() < 1e-12, "z1={}", out[1]);
    }
}
