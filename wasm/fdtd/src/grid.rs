//! Yee-grid field storage and indexing.
//!
//! Standard staggered layout on `nx × ny × nz` cells with a (possibly
//! graded) mesh on every axis:
//!
//! ```text
//! ex : (nx+1) × ny × nz      Ex(xb[i],        ye[j],     ze[k])
//! ey : nx × (ny+1) × nz      Ey(xe[i],        yb[j],     ze[k])
//! ez : nx × ny × (nz+1)      Ez(xe[i],        ye[j],     zb[k])
//! hx : nx × (ny+1) × (nz+1)  Hx(xe[i],        yb[j+1],   zb[k+1])
//! hy : (nx+1) × ny × (nz+1)  Hy(xb[i+1],      ye[j],     zb[k+1])
//! hz : (nx+1) × (ny+1) × nz  Hz(xb[i+1],      yb[j+1],   ze[k])
//! ```
//!
//! Each axis is a cell-boundary list (`xb`, `yb`, `zb`, length n+1);
//! the E-component along an axis and the two H-components perpendicular
//! to it sit on the boundaries, the other components at the cell
//! centres `xe[i] = (xb[i]+xb[i+1])/2` (likewise `ye`, `ze`). Cell
//! sizes are `dxc[i] = xb[i+1]-xb[i]` (length `nx`, likewise `dyc`,
//! `dzc`). The H update differences adjacent E centres, whose spacing
//! is the dual-cell size `(dxc[i-1]+dxc[i])/2`; its inverse is
//! `idxn[i]` (length `nx+1`, likewise `idyn`, `idzn`). The E update
//! differences adjacent H planes, whose spacing is the cell size
//! `dxc[i]`; its inverse is `idxc[i]` (length `nx`, likewise `idyc`,
//! `idzc`). (The H samples sit one plane above their index — `Hy(i)`
//! at `xb[i+1]` — which is why the E-update x-derivative at `Ey(i)`
//! uses `idxc[i]`, the cell `i` itself, while the H-update
//! x-derivative at `Hy(i)` uses `idxn[i+1]`. See the NTFF module docs
//! for the staggered positions. This is Convention A, the same as the
//! z-mesh.)
//!
//! Fields are `f32` (4.5 M cells × 6 components ≈ 108 MB at Δ = 0.5 mm for
//! the Snyder domain). Spectral quantities (DFT) accumulate in `f64`.

/// Yee grid: dimensions, spacings, and the six field arrays.
pub struct YeeGrid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// x origin: xb[0] = x0 (absolute; the Snyder mesh uses x0 = −58 mm).
    /// y origin: yb[0] = y0.
    pub x0: f32,
    pub y0: f32,
    /// x cell boundaries, length nx+1 (absolute: xb[0] = x0). Ex/Hy/Hz
    /// sample i is at xb[i] (Hy/Hz one plane above their index: xb[i+1]).
    pub xb: Vec<f32>,
    /// x cell sizes, length nx: dxc[i] = xb[i+1]-xb[i].
    pub dxc: Vec<f32>,
    /// 1/dxc[i], length nx (E-update x-derivatives).
    pub idxc: Vec<f32>,
    /// Inverse dual-cell size, length nx+1 (H-update x-derivatives):
    /// idxn[0] = 1/dxc[0], idxn[nx] = 1/dxc[nx-1], and
    /// idxn[i] = 1/((dxc[i-1]+dxc[i])/2) for 0 < i < nx.
    pub idxn: Vec<f32>,
    /// y cell boundaries, length ny+1.
    pub yb: Vec<f32>,
    /// y cell sizes, length ny: dyc[j] = yb[j+1]-yb[j].
    pub dyc: Vec<f32>,
    /// 1/dyc[j], length ny (E-update y-derivatives).
    pub idyc: Vec<f32>,
    /// Inverse dual-cell size, length ny+1 (H-update y-derivatives).
    pub idyn: Vec<f32>,
    /// z cell boundaries, length nz+1. Ez/Hx/Hy sample k is at zb[k].
    /// (Absolute z; a caller that wants an offset bakes it into zb.)
    pub zb: Vec<f32>,
    /// z cell sizes, length nz: dzc[k] = zb[k+1]-zb[k].
    pub dzc: Vec<f32>,
    /// 1/dzc[k], length nz (E-update z-derivatives).
    pub idzc: Vec<f32>,
    /// Inverse dual-cell size, length nz+1 (H-update z-derivatives):
    /// idzn[0] = 1/dzc[0], idzn[nz] = 1/dzc[nz-1], and
    /// idzn[k] = 1/((dzc[k-1]+dzc[k])/2) for 0 < k < nz.
    pub idzn: Vec<f32>,
    pub ex: Vec<f32>,
    pub ey: Vec<f32>,
    pub ez: Vec<f32>,
    pub hx: Vec<f32>,
    pub hy: Vec<f32>,
    pub hz: Vec<f32>,
}

/// Build the inverse cell-size and inverse dual-cell-size tables for
/// one axis from its cell sizes.
fn inv_tables(d: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = d.len();
    let mut idc = Vec::with_capacity(n);
    for &v in d {
        idc.push(1.0 / v);
    }
    let mut idn = Vec::with_capacity(n + 1);
    idn.push(1.0 / d[0]);
    for i in 1..n {
        idn.push(1.0 / ((d[i - 1] + d[i]) / 2.0));
    }
    idn.push(1.0 / d[n - 1]);
    (idc, idn)
}

impl YeeGrid {
    /// Allocate a zeroed grid with a UNIFORM mesh (dx, dy, dz
    /// everywhere), boundaries at xb[i] = i·dx (origin 0), yb[j] =
    /// j·dy, zb[k] = k·dz. Both the boundary lists (by
    /// multiplication) and the cell sizes are exact.
    pub fn new(nx: usize, ny: usize, nz: usize, dx: f32, dy: f32, dz: f32) -> Self {
        Self::new_with_origin(nx, ny, nz, dx, dy, dz, 0.0, 0.0)
    }

    /// Uniform mesh with an explicit x/y origin (xb[i] = x0 + i·dx,
    /// yb[j] = y0 + j·dy). The Snyder mesh uses x0 = y0 = −58 mm so
    /// the grid positions are absolute, matching the geometry.
    pub fn new_with_origin(
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f32,
        dy: f32,
        dz: f32,
        x0: f32,
        y0: f32,
    ) -> Self {
        let xb: Vec<f32> = (0..=nx).map(|i| x0 + i as f32 * dx).collect();
        let yb: Vec<f32> = (0..=ny).map(|j| y0 + j as f32 * dy).collect();
        let zb: Vec<f32> = (0..=nz).map(|k| k as f32 * dz).collect();
        let dxc = vec![dx; nx];
        let dyc = vec![dy; ny];
        let dzc = vec![dz; nz];
        Self::from_mesh(nx, ny, x0, y0, xb, dxc, yb, dyc, zb, dzc)
    }

    /// Allocate a zeroed grid with the given z cell boundaries `zb`
    /// (length nz+1, strictly increasing) and a UNIFORM x/y mesh
    /// (dx, dy) with origin (x0, y0). Cell sizes are derived as
    /// dzc[k] = zb[k+1]-zb[k].
    pub fn new_with_zb(
        nx: usize,
        ny: usize,
        zb: Vec<f32>,
        dx: f32,
        dy: f32,
        x0: f32,
        y0: f32,
    ) -> Self {
        assert!(zb.len() >= 2, "zb needs at least 2 entries");
        let nz = zb.len() - 1;
        let mut dzc = Vec::with_capacity(nz);
        for k in 0..nz {
            let d = zb[k + 1] - zb[k];
            assert!(d > 0.0, "zb must be strictly increasing (k={k})");
            dzc.push(d);
        }
        let xb: Vec<f32> = (0..=nx).map(|i| x0 + i as f32 * dx).collect();
        let yb: Vec<f32> = (0..=ny).map(|j| y0 + j as f32 * dy).collect();
        Self::from_mesh(nx, ny, x0, y0, xb, vec![dx; nx], yb, vec![dy; ny], zb, dzc)
    }

    /// Allocate a zeroed grid with the given z cell sizes `dzc`
    /// (length nz) starting at `z0` (zb[0] = z0, zb built by cumulative
    /// sum) and a UNIFORM x/y mesh with origin (x0, y0). This is the
    /// exact-dzc path: `dzc` is stored verbatim, so a uniform mesh keeps
    /// dzc[k] == dz bit-for-bit (deriving it by subtracting zb values
    /// would not — f32 rounding shifts it by ~1e-6 relative, which moves
    /// the production checksums). The zb positions are cumulative sums, so
    /// they carry ~1e-9 rounding.
    pub fn new_with_dzc(
        nx: usize,
        ny: usize,
        z0: f32,
        dzc: &[f32],
        dx: f32,
        dy: f32,
        x0: f32,
        y0: f32,
    ) -> Self {
        let nz = dzc.len();
        assert!(nz >= 1, "dzc needs at least 1 entry");
        let mut zb = Vec::with_capacity(nz + 1);
        zb.push(z0);
        for &d in dzc {
            assert!(d > 0.0, "dzc must be positive");
            let next = zb.last().unwrap() + d;
            zb.push(next);
        }
        let xb: Vec<f32> = (0..=nx).map(|i| x0 + i as f32 * dx).collect();
        let yb: Vec<f32> = (0..=ny).map(|j| y0 + j as f32 * dy).collect();
        Self::from_mesh(nx, ny, x0, y0, xb, vec![dx; nx], yb, vec![dy; ny], zb, dzc.to_vec())
    }

    /// Allocate a zeroed grid with the given z cell boundaries `zb`
    /// AND cell sizes `dzc`, both stored verbatim, and a UNIFORM x/y
    /// mesh with origin (x0, y0). Use this when both must be exact
    /// (e.g. a uniform mesh: zb by multiplication, dzc exactly dz).
    /// The two are consistent to f32 rounding; a gross mismatch is
    /// rejected.
    pub fn new_with_zb_dzc(
        nx: usize,
        ny: usize,
        zb: Vec<f32>,
        dzc: Vec<f32>,
        dx: f32,
        dy: f32,
        x0: f32,
        y0: f32,
    ) -> Self {
        assert!(zb.len() >= 2, "zb needs at least 2 entries");
        assert_eq!(dzc.len(), zb.len() - 1, "dzc must have nz entries");
        for k in 0..dzc.len() {
            assert!(dzc[k] > 0.0, "dzc must be positive (k={k})");
            assert!(zb[k + 1] > zb[k], "zb must be strictly increasing (k={k})");
            let implied = zb[k + 1] - zb[k];
            let rel = ((implied - dzc[k]) / dzc[k]).abs();
            assert!(
                rel < 1e-4,
                "zb/dzc mismatch at k={k}: zb implies {implied}, dzc says {}",
                dzc[k]
            );
        }
        let xb: Vec<f32> = (0..=nx).map(|i| x0 + i as f32 * dx).collect();
        let yb: Vec<f32> = (0..=ny).map(|j| y0 + j as f32 * dy).collect();
        Self::from_mesh(nx, ny, x0, y0, xb, vec![dx; nx], yb, vec![dy; ny], zb, dzc)
    }

    /// Allocate a zeroed grid with a fully graded mesh: all three
    /// axes given as boundary lists AND cell-size lists, both stored
    /// verbatim. Use this when every axis must be exact (the graded
    /// x/y + graded z Snyder mesh). Each axis's lists must be
    /// consistent to f32 rounding; a gross mismatch is rejected. The
    /// x/y origins are xb[0]/yb[0] (the boundary lists are absolute).
    pub fn new_graded_xyz(
        nx: usize,
        ny: usize,
        xb: Vec<f32>,
        dxc: Vec<f32>,
        yb: Vec<f32>,
        dyc: Vec<f32>,
        zb: Vec<f32>,
        dzc: Vec<f32>,
    ) -> Self {
        for (nm, b, d) in [("xb", &xb, &dxc), ("yb", &yb, &dyc), ("zb", &zb, &dzc)] {
            assert!(b.len() >= 2, "{nm} needs at least 2 entries");
            assert_eq!(d.len(), b.len() - 1, "{nm} cell list must have n entries");
            for k in 0..d.len() {
                assert!(d[k] > 0.0, "{nm} cell sizes must be positive (k={k})");
                assert!(b[k + 1] > b[k], "{nm} must be strictly increasing (k={k})");
                let implied = b[k + 1] - b[k];
                let rel = ((implied - d[k]) / d[k]).abs();
                assert!(
                    rel < 1e-4,
                    "{nm}/cell mismatch at k={k}: boundaries imply {implied}, list says {}",
                    d[k]
                );
            }
        }
        let (x0, y0) = (xb[0], yb[0]);
        Self::from_mesh(nx, ny, x0, y0, xb, dxc, yb, dyc, zb, dzc)
    }

    fn from_mesh(
        nx: usize,
        ny: usize,
        x0: f32,
        y0: f32,
        xb: Vec<f32>,
        dxc: Vec<f32>,
        yb: Vec<f32>,
        dyc: Vec<f32>,
        zb: Vec<f32>,
        dzc: Vec<f32>,
    ) -> Self {
        let nz = dzc.len();
        assert_eq!(xb.len(), nx + 1, "xb must have nx+1 entries");
        assert_eq!(dxc.len(), nx, "dxc must have nx entries");
        assert_eq!(yb.len(), ny + 1, "yb must have ny+1 entries");
        assert_eq!(dyc.len(), ny, "dyc must have ny entries");
        assert_eq!(zb.len(), nz + 1, "zb must have nz+1 entries");
        let (idxc, idxn) = inv_tables(&dxc);
        let (idyc, idyn) = inv_tables(&dyc);
        let (idzc, idzn) = inv_tables(&dzc);
        Self {
            nx,
            ny,
            nz,
            x0,
            y0,
            xb,
            dxc,
            idxc,
            idxn,
            yb,
            dyc,
            idyc,
            idyn,
            zb,
            dzc,
            idzc,
            idzn,
            ex: vec![0.0; (nx + 1) * ny * nz],
            ey: vec![0.0; nx * (ny + 1) * nz],
            ez: vec![0.0; nx * ny * (nz + 1)],
            hx: vec![0.0; nx * (ny + 1) * (nz + 1)],
            hy: vec![0.0; (nx + 1) * ny * (nz + 1)],
            hz: vec![0.0; (nx + 1) * (ny + 1) * nz],
        }
    }

    /// x cell boundary i (Ex/Hy/Hz plane).
    #[inline]
    pub fn xb_at(&self, i: usize) -> f32 {
        self.xb[i]
    }

    /// x cell centre i (Ey/Ez/Hx plane): xe[i] = (xb[i]+xb[i+1])/2.
    #[inline]
    pub fn xe(&self, i: usize) -> f32 {
        (self.xb[i] + self.xb[i + 1]) / 2.0
    }

    /// Dual-cell size around plane i: the spacing between the Ey/Ez
    /// centres straddling xb[i] (1/idxn[i]). For an Ex sample at plane
    /// i this is the x-extent of its material cell.
    #[inline]
    pub fn dxn(&self, i: usize) -> f32 {
        1.0 / self.idxn[i]
    }

    /// y cell boundary j (Ey/Hx/Hz plane).
    #[inline]
    pub fn yb_at(&self, j: usize) -> f32 {
        self.yb[j]
    }

    /// y cell centre j (Ex/Ez/Hy plane): ye[j] = (yb[j]+yb[j+1])/2.
    #[inline]
    pub fn ye(&self, j: usize) -> f32 {
        (self.yb[j] + self.yb[j + 1]) / 2.0
    }

    /// Dual-cell size around plane j (1/idyn[j]).
    #[inline]
    pub fn dyn_cell(&self, j: usize) -> f32 {
        1.0 / self.idyn[j]
    }

    /// z cell boundary k (Ez/Hx/Hy plane).
    #[inline]
    pub fn zb_at(&self, k: usize) -> f32 {
        self.zb[k]
    }

    /// Dual-cell size around plane k: the spacing between the Ex/Ey
    /// centres straddling zb[k] (1/idzn[k]). For an Ez sample at plane
    /// k this is the z-extent of its material cell.
    #[inline]
    pub fn dzn(&self, k: usize) -> f32 {
        1.0 / self.idzn[k]
    }

    /// z cell centre k (Ex/Ey/Hz plane): ze[k] = (zb[k]+zb[k+1])/2.
    #[inline]
    pub fn ze(&self, k: usize) -> f32 {
        (self.zb[k] + self.zb[k + 1]) / 2.0
    }

    /// Courant-limited timestep, using the FINEST cell on any axis:
    /// `dt = cfl / (c·√(1/min(dxc)² + 1/min(dyc)² + 1/min(dzc)²))`.
    pub fn courant_dt(&self, cfl: f32) -> f32 {
        let c = 299_792_458.0f32;
        let min_of = |d: &[f32]| d.iter().fold(f32::INFINITY, |a, &b| if b < a { b } else { a });
        let dx_min = min_of(&self.dxc);
        let dy_min = min_of(&self.dyc);
        let dz_min = min_of(&self.dzc);
        let inv = (1.0 / (dx_min * dx_min)
            + 1.0 / (dy_min * dy_min)
            + 1.0 / (dz_min * dz_min))
            .sqrt();
        cfl / (c * inv)
    }

    // -- index helpers (row-major: x fastest) --

    #[inline]
    pub fn ex_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * (self.nx + 1) + i
    }
    #[inline]
    pub fn ey_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * (self.ny + 1) + j) * self.nx + i
    }
    #[inline]
    pub fn ez_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * self.nx + i
    }
    #[inline]
    pub fn hx_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * (self.ny + 1) + j) * self.nx + i
    }
    #[inline]
    pub fn hy_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * (self.nx + 1) + i
    }
    #[inline]
    pub fn hz_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * (self.ny + 1) + j) * (self.nx + 1) + i
    }

    /// Physical position of an Ex sample: (xb[i], ye[j], ze[k]).
    pub fn ex_pos(&self, i: usize, j: usize, k: usize) -> (f32, f32, f32) {
        (self.xb[i], self.ye(j), self.ze(k))
    }
    /// Physical position of an Ey sample: (xe[i], yb[j], ze[k]).
    pub fn ey_pos(&self, i: usize, j: usize, k: usize) -> (f32, f32, f32) {
        (self.xe(i), self.yb[j], self.ze(k))
    }
    /// Physical position of an Ez sample: (xe[i], ye[j], zb[k]).
    pub fn ez_pos(&self, i: usize, j: usize, k: usize) -> (f32, f32, f32) {
        (self.xe(i), self.ye(j), self.zb[k])
    }
    /// Physical position of an Hx sample: (xe[i], yb[j+1], zb[k+1]).
    pub fn hx_pos(&self, i: usize, j: usize, k: usize) -> (f32, f32, f32) {
        (self.xe(i), self.yb[j + 1], self.zb[k + 1])
    }
    /// Physical position of a Hy sample: (xb[i+1], ye[j], zb[k+1]).
    pub fn hy_pos(&self, i: usize, j: usize, k: usize) -> (f32, f32, f32) {
        (self.xb[i + 1], self.ye(j), self.zb[k + 1])
    }
    /// Physical position of a Hz sample: (xb[i+1], yb[j+1], ze[k]).
    pub fn hz_pos(&self, i: usize, j: usize, k: usize) -> (f32, f32, f32) {
        (self.xb[i + 1], self.yb[j + 1], self.ze(k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_match_layout() {
        let g = YeeGrid::new(10, 12, 8, 0.5e-3, 0.5e-3, 0.5e-3);
        assert_eq!(g.ex.len(), 11 * 12 * 8);
        assert_eq!(g.hz.len(), 11 * 13 * 8);
        // Courant sanity: dt < dx/(c·√3) for cubic cells.
        let dt = g.courant_dt(0.99);
        assert!(dt < 0.5e-3 / (299_792_458.0 * 3.0f32.sqrt()));
        assert!(dt > 0.0);
    }

    #[test]
    fn uniform_mesh_recovers_scalar_dz() {
        // Uniform construction must keep dzc/idzc/idzn exactly 1/dz.
        let g = YeeGrid::new(4, 5, 6, 0.5e-3, 0.5e-3, 0.525e-3);
        assert_eq!(g.dzc.len(), 6);
        for &d in &g.dzc {
            assert_eq!(d, 0.525e-3, "dzc must be exactly dz");
        }
        for &v in &g.idzc {
            assert_eq!(v, 1.0 / 0.525e-3);
        }
        for &v in &g.idzn {
            assert_eq!(v, 1.0 / 0.525e-3);
        }
        // zb/ze positions.
        assert_eq!(g.zb_at(0), 0.0);
        assert_eq!(g.zb_at(6), 6.0 * 0.525e-3);
        assert!((g.ze(0) - 0.5 * 0.525e-3).abs() < 1e-12);
        assert!((g.ze(5) - 5.5 * 0.525e-3).abs() < 1e-12);
    }

    #[test]
    fn uniform_mesh_recovers_scalar_dx_dy() {
        // Uniform construction must keep dxc/dyc exactly dx/dy and
        // the dual tables exactly 1/dx, 1/dy.
        let g = YeeGrid::new(4, 5, 6, 0.5e-3, 0.5e-3, 0.525e-3);
        assert_eq!(g.dxc, vec![0.5e-3; 4]);
        assert_eq!(g.dyc, vec![0.5e-3; 5]);
        for &v in &g.idxc {
            assert_eq!(v, 1.0 / 0.5e-3);
        }
        for &v in &g.idxn {
            assert_eq!(v, 1.0 / 0.5e-3);
        }
        for &v in &g.idyc {
            assert_eq!(v, 1.0 / 0.5e-3);
        }
        for &v in &g.idyn {
            assert_eq!(v, 1.0 / 0.5e-3);
        }
        // xb/yb/xe/ye positions.
        assert_eq!(g.xb_at(0), 0.0);
        assert_eq!(g.xb_at(4), 4.0 * 0.5e-3);
        assert!((g.xe(0) - 0.5 * 0.5e-3).abs() < 1e-12);
        assert!((g.xe(3) - 3.5 * 0.5e-3).abs() < 1e-12);
        assert_eq!(g.yb_at(0), 0.0);
        assert!((g.ye(4) - 4.5 * 0.5e-3).abs() < 1e-12);
        // Positions agree with the direct uniform formulas (to f32
        // rounding: a centre is the average of two boundaries, which
        // can differ by 1 ulp from a direct multiplication).
        let (px, py, pz) = g.ex_pos(2, 3, 4);
        assert!((px - 2.0 * 0.5e-3).abs() < 1e-9);
        assert!((py - 3.5 * 0.5e-3).abs() < 1e-9);
        assert!((pz - 4.5 * 0.525e-3).abs() < 1e-9);
        let (qx, qy, qz) = g.ez_pos(2, 3, 4);
        assert!((qx - 2.5 * 0.5e-3).abs() < 1e-9);
        assert!((qy - 3.5 * 0.5e-3).abs() < 1e-9);
        assert!((qz - 4.0 * 0.525e-3).abs() < 1e-9);
    }

    #[test]
    fn graded_mesh_dual_spacing() {
        // zb = [0, 1, 3, 6]: dzc = [1, 2, 3]; idzn = [1, 1/1.5, 1/2.5, 1/3].
        let g = YeeGrid::new_with_zb(2, 2, vec![0.0, 1.0, 3.0, 6.0], 1.0, 1.0, 0.0, 0.0);
        assert_eq!(g.dzc, vec![1.0, 2.0, 3.0]);
        assert_eq!(g.idzc, vec![1.0, 0.5, 1.0 / 3.0]);
        assert_eq!(g.idzn.len(), 4);
        assert!((g.idzn[0] - 1.0).abs() < 1e-7);
        assert!((g.idzn[1] - 1.0 / 1.5).abs() < 1e-7);
        assert!((g.idzn[2] - 1.0 / 2.5).abs() < 1e-7);
        assert!((g.idzn[3] - 1.0 / 3.0).abs() < 1e-7);
        // Courant dt is set by the finest cell (dzc=1).
        let dt = g.courant_dt(1.0);
        let want = 1.0 / (299_792_458.0 * (1.0f32 + 1.0 + 1.0).sqrt());
        assert!((dt - want).abs() / want < 1e-6, "dt={dt} want={want}");
    }

    #[test]
    fn graded_xy_dual_spacing() {
        // xb = [0, 1, 3, 6]: dxc = [1, 2, 3]; idxn = [1, 1/1.5, 1/2.5, 1/3].
        // yb = [0, 2, 3]: dyc = [2, 1]; idyn = [1/2, 1/1.5, 1].
        let g = YeeGrid::new_graded_xyz(
            3,
            2,
            vec![0.0, 1.0, 3.0, 6.0],
            vec![1.0, 2.0, 3.0],
            vec![0.0, 2.0, 3.0],
            vec![2.0, 1.0],
            vec![0.0, 1.0],
            vec![1.0],
        );
        assert_eq!(g.dxc, vec![1.0, 2.0, 3.0]);
        assert_eq!(g.idxc, vec![1.0, 0.5, 1.0 / 3.0]);
        assert_eq!(g.idxn.len(), 4);
        assert!((g.idxn[0] - 1.0).abs() < 1e-7);
        assert!((g.idxn[1] - 1.0 / 1.5).abs() < 1e-7);
        assert!((g.idxn[2] - 1.0 / 2.5).abs() < 1e-7);
        assert!((g.idxn[3] - 1.0 / 3.0).abs() < 1e-7);
        assert_eq!(g.dyc, vec![2.0, 1.0]);
        assert_eq!(g.idyc, vec![0.5, 1.0]);
        assert!((g.idyn[0] - 0.5).abs() < 1e-7);
        assert!((g.idyn[1] - 1.0 / 1.5).abs() < 1e-7);
        assert!((g.idyn[2] - 1.0).abs() < 1e-7);
        // Positions: xe(1) = (1+3)/2 = 2, ye(0) = (0+2)/2 = 1.
        assert!((g.xe(1) - 2.0).abs() < 1e-7);
        assert!((g.ye(0) - 1.0).abs() < 1e-7);
        // Courant dt is set by the finest cell on any axis (dzc=1 here,
        // dxc min 1, dyc min 1).
        let dt = g.courant_dt(1.0);
        let want = 1.0 / (299_792_458.0 * (1.0f32 + 1.0 + 1.0).sqrt());
        assert!((dt - want).abs() / want < 1e-6, "dt={dt} want={want}");
    }

    #[test]
    fn new_with_dzc_keeps_exact_sizes() {
        let dzc = vec![0.525e-3, 0.13125e-3, 0.525e-3];
        let g = YeeGrid::new_with_dzc(2, 2, -1.0e-3, &dzc, 1.0, 1.0, 0.0, 0.0);
        assert_eq!(g.dzc, dzc);
        assert_eq!(g.zb_at(0), -1.0e-3);
        assert!((g.zb_at(3) - (-1.0e-3 + 0.525e-3 + 0.13125e-3 + 0.525e-3)).abs() < 1e-12);
    }
}
