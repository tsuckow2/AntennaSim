//! wgpu backend: a GPU mirror of [`crate::solver::Fdtd`].
//!
//! Every kernel is a direct transcription of the CPU step sequence from
//! `Fdtd::step`:
//!
//! ```text
//! update_h → CPML-H (faces xlo,xhi,ylo,yhi,zlo,zhi) → wire current
//! → update_e → CPML-E (same face order) → tangential damping
//! (only when R > 0) → wire deposit → PEC
//! → resistive source + V/I probe
//! ```
//!
//! One explicit bind group carries all buffers; dispatches run in order
//! inside a single compute pass, so face ordering and the leapfrog
//! sequence match the CPU code exactly. CPML faces keep the CPU's
//! xlo,xhi,ylo,yhi,zlo,zhi dispatch order (corner cells are corrected by
//! several faces sequentially — this is order-dependent).
//!
//! Initial state uploads from a CPU [`Fdtd`](crate::solver::Fdtd) (identical
//! initial conditions); the V/I time series downloads at the end and is
//! DFT'd on the CPU with the crate's own [`DftProbe`](crate::source::DftProbe).
//! Parity strategy: per-cell updates are independent, so the only
//! divergence sources vs the CPU are f32 rounding (GPU FMA contraction,
//! `exp`). Field-level agreement on a short run is the correctness gate.

use bytemuck::{Pod, Zeroable};

use crate::cpml::PmlFaceData;
use crate::solver::Fdtd;

// ---------------------------------------------------------------------------
// Uniforms
// ---------------------------------------------------------------------------

/// Static run parameters. 32 words, all f32/u32 words laid out so the WGSL
/// `GpuParams` struct matches field-for-field.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParams {
    nx: u32,
    ny: u32,
    nz: u32,
    /// Hard-source probe (1 = pure-overwrite excitation, Rs=0, no
    /// feedback; 0 = stock semi-implicit Norton deposit). Mirrors
    /// `Fdtd::hard_source` (solver.rs). Was `_pad0`.
    hard_src: u32,
    dx: f32,
    dy: f32,
    dz: f32,
    dt: f32,
    ch: f32, // dt / mu0 (H update + CPML-H)
    idx: f32,
    idy: f32,
    idz: f32,
    rs: f32,
    src_ez_idx: u32,
    has_wire: u32,
    /// Lumped-port span in Ez cells (1 = single gap cell; >1 = the
    /// openEMS-style distributed port, voltage = line integral over the
    /// span, same impressed current in each cell). Mirrors
    /// `Fdtd::port_span` (solver.rs); 0 is treated as 1 by the kernel.
    port_span: u32,
    // Tight Ampère loop indices (no-wire fallback): hx_bot, hx_top, hy_lft, hy_rgt.
    tl_hx_bot: u32,
    tl_hx_top: u32,
    tl_hy_lft: u32,
    tl_hy_rgt: u32,
    // Wire layout.
    wire_ez_base: u32,
    wire_ez_stride: u32, // ez index stride per k (= nx*ny)
    wire_nseg: u32,
    wire_nnodes: u32,
    wire_top_pec: u32,
    wire_dt_over_l: f32,
    wire_cap: f32,
    wire_deposit: f32, // legacy: was dt/(eps0*dx*dy); deposit now uses cb_z per cell (see wire_deposit WGSL)
    // Source waveform.
    src_v0: f32,
    src_t0: f32,
    src_tau: f32,
    wire_feed: u32, // 1 = Thévenin source attached at the wire base node
}

/// Per-face CPML descriptor, 2 × vec4u. Passed via a dynamic-offset uniform:
/// slot `f` (256-byte aligned) = face `f`.
/// word0 = (axis, lo, npml, n1), word1 = (n2, psi_base, coeff_base, 0).
/// psi_base/coeff_base are f32-word offsets into the psi / coeff buffers.
const FACE_SLOT_BYTES: u64 = 256;

// ---------------------------------------------------------------------------
// WGSL: H update (transcription of solver::update_h)
// ---------------------------------------------------------------------------

const SHADER_H: &str = r#"
struct Params {
    nx: u32, ny: u32, nz: u32, hard_src: u32,
    dx: f32, dy: f32, dz: f32, dt: f32,
    ch: f32, idx: f32, idy: f32, idz: f32,
    rs: f32, src_ez_idx: u32, has_wire: u32, port_span: u32,
    tl_hx_bot: u32, tl_hx_top: u32, tl_hy_lft: u32, tl_hy_rgt: u32,
    wire_ez_base: u32, wire_ez_stride: u32, wire_nseg: u32, wire_nnodes: u32,
    wire_top_pec: u32, wire_dt_over_l: f32, wire_cap: f32, wire_deposit: f32,
    src_v0: f32, src_t0: f32, src_tau: f32, _pad2: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(2) var<storage, read_write> ex: array<f32>;
@group(0) @binding(3) var<storage, read_write> ey: array<f32>;
@group(0) @binding(4) var<storage, read_write> ez: array<f32>;
@group(0) @binding(5) var<storage, read_write> hx: array<f32>;
@group(0) @binding(6) var<storage, read_write> hy: array<f32>;
@group(0) @binding(7) var<storage, read_write> hz: array<f32>;
// Graded z-mesh: inverse dual-cell size idzn[k] = 1/((dzc[k-1]+dzc[k])/2)
// (length nz+1). H-update z-derivatives use idzn[k+1] (Convention A);
// for a uniform mesh every entry is 1/dz, so the path is bit-identical.
@group(0) @binding(31) var<storage, read> idzn: array<f32>;
// Graded x/y-mesh: inverse cell sizes idxc[i] = 1/dxc[i] (length nx),
// idyc[j] = 1/dyc[j] (length ny); inverse dual-cell sizes idxn[i]
// (length nx+1), idyn[j] (length ny+1). H-update x/y-derivatives use
// idxn[i+1]/idyn[j+1] (Convention A, mirroring solver::update_h);
// uniform meshes have every entry equal to 1/dx / 1/dy.
@group(0) @binding(33) var<storage, read> idxc: array<f32>;
@group(0) @binding(34) var<storage, read> idxn: array<f32>;
@group(0) @binding(36) var<storage, read> idyc: array<f32>;
@group(0) @binding(37) var<storage, read> idyn: array<f32>;

fn ex_idx(i: u32, j: u32, k: u32) -> u32 { return (k * p.ny + j) * (p.nx + 1u) + i; }
fn ey_idx(i: u32, j: u32, k: u32) -> u32 { return (k * (p.ny + 1u) + j) * p.nx + i; }
fn ez_idx(i: u32, j: u32, k: u32) -> u32 { return (k * p.ny + j) * p.nx + i; }
fn hx_idx(i: u32, j: u32, k: u32) -> u32 { return (k * (p.ny + 1u) + j) * p.nx + i; }
fn hy_idx(i: u32, j: u32, k: u32) -> u32 { return (k * p.ny + j) * (p.nx + 1u) + i; }
fn hz_idx(i: u32, j: u32, k: u32) -> u32 { return (k * (p.ny + 1u) + j) * (p.nx + 1u) + i; }

// Hx: nx x (ny+1) x (nz+1).  Hx -= ch*((Ey(k+1)-Ey(k))/dz - (Ez(j+1)-Ez(j))/dy)
@compute @workgroup_size(8, 8, 4)
fn update_hx(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let j = gid.y; let k = gid.z;
    if (i >= p.nx || j > p.ny || k > p.nz) { return; }
    let ey_k = select(0.0, ey[ey_idx(i, j, k)], k < p.nz);
    let ey_kp = select(0.0, ey[ey_idx(i, j, k + 1u)], k + 1u < p.nz);
    let ez_j = select(0.0, ez[ez_idx(i, j, k)], j < p.ny);
    let ez_jp = select(0.0, ez[ez_idx(i, j + 1u, k)], j + 1u < p.ny);
    let h = hx_idx(i, j, k);
    hx[h] -= p.ch * ((ey_kp - ey_k) * idzn[min(k + 1u, p.nz)] - (ez_jp - ez_j) * idyn[min(j + 1u, p.ny)]);
}

// Hy: (nx+1) x ny x (nz+1).  Hy -= ch*((Ez(i+1)-Ez(i))/dx - (Ex(k+1)-Ex(k))/dz)
@compute @workgroup_size(8, 8, 4)
fn update_hy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let j = gid.y; let k = gid.z;
    if (i > p.nx || j >= p.ny || k > p.nz) { return; }
    let im = min(i, p.nx - 1u);
    let ez_i = select(0.0, ez[ez_idx(im, j, k)], i < p.nx);
    let ez_ip = select(0.0, ez[ez_idx(i + 1u, j, k)], i + 1u < p.nx);
    let ie = min(i, p.nx);
    let ex_k = select(0.0, ex[ex_idx(ie, j, k)], k < p.nz);
    let ex_kp = select(0.0, ex[ex_idx(ie, j, k + 1u)], k + 1u < p.nz);
    let h = hy_idx(i, j, k);
    hy[h] -= p.ch * ((ez_ip - ez_i) * idxn[min(i + 1u, p.nx)] - (ex_kp - ex_k) * idzn[min(k + 1u, p.nz)]);
}

// Hz: (nx+1) x (ny+1) x nz.  Hz -= ch*((Ex(j+1)-Ex(j))/dy - (Ey(i+1)-Ey(i))/dx)
@compute @workgroup_size(8, 8, 4)
fn update_hz(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let j = gid.y; let k = gid.z;
    if (i > p.nx || j > p.ny || k >= p.nz) { return; }
    let ie = min(i, p.nx);
    let jm = min(j, p.ny - 1u);
    let ex_j = ex[ex_idx(ie, jm, k)];
    let ex_jp = select(0.0, ex[ex_idx(ie, j + 1u, k)], j + 1u < p.ny);
    let ie2 = min(i, p.nx - 1u);
    let ey_i = ey[ey_idx(ie2, j, k)];
    let ey_ip = select(0.0, ey[ey_idx(i + 1u, j, k)], i + 1u < p.nx);
    let h = hz_idx(i, j, k);
    hz[h] -= p.ch * ((ex_jp - ex_j) * idyn[min(j + 1u, p.ny)] - (ey_ip - ey_i) * idxn[min(i + 1u, p.nx)]);
}
"#;

// ---------------------------------------------------------------------------
// WGSL: E update (transcription of solver::update_e)
// ---------------------------------------------------------------------------

const SHADER_E: &str = r#"
struct Params {
    nx: u32, ny: u32, nz: u32, hard_src: u32,
    dx: f32, dy: f32, dz: f32, dt: f32,
    ch: f32, idx: f32, idy: f32, idz: f32,
    rs: f32, src_ez_idx: u32, has_wire: u32, port_span: u32,
    tl_hx_bot: u32, tl_hx_top: u32, tl_hy_lft: u32, tl_hy_rgt: u32,
    wire_ez_base: u32, wire_ez_stride: u32, wire_nseg: u32, wire_nnodes: u32,
    wire_top_pec: u32, wire_dt_over_l: f32, wire_cap: f32, wire_deposit: f32,
    src_v0: f32, src_t0: f32, src_tau: f32, _pad2: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(2) var<storage, read_write> ex: array<f32>;
@group(0) @binding(3) var<storage, read_write> ey: array<f32>;
@group(0) @binding(4) var<storage, read_write> ez: array<f32>;
@group(0) @binding(5) var<storage, read_write> hx: array<f32>;
@group(0) @binding(6) var<storage, read_write> hy: array<f32>;
@group(0) @binding(7) var<storage, read_write> hz: array<f32>;
@group(0) @binding(8) var<storage, read> ca_x: array<f32>;
@group(0) @binding(9) var<storage, read> ca_y: array<f32>;
@group(0) @binding(10) var<storage, read> ca_z: array<f32>;
@group(0) @binding(11) var<storage, read> cb_x: array<f32>;
@group(0) @binding(12) var<storage, read> cb_y: array<f32>;
@group(0) @binding(13) var<storage, read> cb_z: array<f32>;
// Graded z-mesh: inverse cell size idzc[k] = 1/dzc[k] (length nz).
// E-update z-derivatives use idzc[k] (Convention A); uniform meshes
// have idzc[k] == 1/dz everywhere, so the path is bit-identical.
@group(0) @binding(30) var<storage, read> idzc: array<f32>;
// Graded x/y-mesh: E-update x/y-derivatives use idxc[i] / idyc[j]
// (Convention A, mirroring solver::update_e); uniform meshes have
// every entry equal to 1/dx / 1/dy.
@group(0) @binding(33) var<storage, read> idxc: array<f32>;
@group(0) @binding(36) var<storage, read> idyc: array<f32>;

fn ex_idx(i: u32, j: u32, k: u32) -> u32 { return (k * p.ny + j) * (p.nx + 1u) + i; }
fn ey_idx(i: u32, j: u32, k: u32) -> u32 { return (k * (p.ny + 1u) + j) * p.nx + i; }
fn ez_idx(i: u32, j: u32, k: u32) -> u32 { return (k * p.ny + j) * p.nx + i; }
fn hx_idx(i: u32, j: u32, k: u32) -> u32 { return (k * (p.ny + 1u) + j) * p.nx + i; }
fn hy_idx(i: u32, j: u32, k: u32) -> u32 { return (k * p.ny + j) * (p.nx + 1u) + i; }
fn hz_idx(i: u32, j: u32, k: u32) -> u32 { return (k * (p.ny + 1u) + j) * (p.nx + 1u) + i; }

// Ex = Ca*Ex + Cb*((Hy(k)-Hy(k-1))/dz - (Hz(j)-Hz(j-1))/dy)
@compute @workgroup_size(8, 8, 4)
fn update_ex(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let j = gid.y; let k = gid.z;
    if (i > p.nx || j >= p.ny || k >= p.nz) { return; }
    let h = hz_idx(i, j, k);
    let hz_j = hz[h];
    let hz_jm = select(0.0, hz[hz_idx(i, j - 1u, k)], j > 0u);
    let hy_k = hy[hy_idx(i, j, k)];
    let hy_km = select(0.0, hy[hy_idx(i, j, k - 1u)], k > 0u);
    let e = ex_idx(i, j, k);
    ex[e] = ca_x[e] * ex[e] + cb_x[e] * ((hy_k - hy_km) * idzc[k] - (hz_j - hz_jm) * idyc[j]);
}

// Ey = Ca*Ey + Cb*((Hz(i)-Hz(i-1))/dx - (Hx(k)-Hx(k-1))/dz)
@compute @workgroup_size(8, 8, 4)
fn update_ey(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let j = gid.y; let k = gid.z;
    if (i >= p.nx || j > p.ny || k >= p.nz) { return; }
    let hx_k = hx[hx_idx(i, j, k)];
    let hx_km = select(0.0, hx[hx_idx(i, j, k - 1u)], k > 0u);
    let hz_i = hz[hz_idx(i, j, k)];
    let hz_im = select(0.0, hz[hz_idx(i - 1u, j, k)], i > 0u);
    let e = ey_idx(i, j, k);
    ey[e] = ca_y[e] * ey[e] + cb_y[e] * ((hz_i - hz_im) * idxc[i] - (hx_k - hx_km) * idzc[k]);
}

// Ez = Ca*Ez + Cb*((Hx(j)-Hx(j-1))/dy - (Hy(i)-Hy(i-1))/dx)
@compute @workgroup_size(8, 8, 4)
fn update_ez(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let j = gid.y; let k = gid.z;
    if (i >= p.nx || j >= p.ny || k > p.nz) { return; }
    let hy_i = hy[hy_idx(i, j, k)];
    let hy_im = select(0.0, hy[hy_idx(i - 1u, j, k)], i > 0u);
    let hx_j = hx[hx_idx(i, j, k)];
    let hx_jm = select(0.0, hx[hx_idx(i, j - 1u, k)], j > 0u);
    let e = ez_idx(i, j, k);
    ez[e] = ca_z[e] * ez[e] + cb_z[e] * ((hx_j - hx_jm) * idyc[j] - (hy_i - hy_im) * idxc[i]);
}
"#;

// ---------------------------------------------------------------------------
// WGSL: CPML corrections (transcription of cpml.rs correct_e_* / correct_h_*)
// Coefficient buffer per face: [b_e | a_e | b_h | a_h | kinv], each npml long.
// Psi buffer per face: [psi_a | psi_b | psi_c | psi_d], each npml*n1*n2.
// ---------------------------------------------------------------------------

const SHADER_CPML: &str = r#"
struct Params {
    nx: u32, ny: u32, nz: u32, hard_src: u32,
    dx: f32, dy: f32, dz: f32, dt: f32,
    ch: f32, idx: f32, idy: f32, idz: f32,
    rs: f32, src_ez_idx: u32, has_wire: u32, port_span: u32,
    tl_hx_bot: u32, tl_hx_top: u32, tl_hy_lft: u32, tl_hy_rgt: u32,
    wire_ez_base: u32, wire_ez_stride: u32, wire_nseg: u32, wire_nnodes: u32,
    wire_top_pec: u32, wire_dt_over_l: f32, wire_cap: f32, wire_deposit: f32,
    src_v0: f32, src_t0: f32, src_tau: f32, _pad2: u32,
};
struct FaceU { d0: vec4u, d1: vec4u };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<uniform> face: FaceU;
@group(0) @binding(2) var<storage, read_write> ex: array<f32>;
@group(0) @binding(3) var<storage, read_write> ey: array<f32>;
@group(0) @binding(4) var<storage, read_write> ez: array<f32>;
@group(0) @binding(5) var<storage, read_write> hx: array<f32>;
@group(0) @binding(6) var<storage, read_write> hy: array<f32>;
@group(0) @binding(7) var<storage, read_write> hz: array<f32>;
@group(0) @binding(11) var<storage, read> cb_x: array<f32>;
@group(0) @binding(12) var<storage, read> cb_y: array<f32>;
@group(0) @binding(13) var<storage, read> cb_z: array<f32>;
@group(0) @binding(17) var<storage, read> coeff: array<f32>;
@group(0) @binding(18) var<storage, read_write> psi: array<f32>;
// Graded z-mesh (bindings 30/31, group 3 on the bench page; the CPML
// coefficients themselves already carry the local z-face delta from
// the host snapshot — only the derivative divisors change here).
@group(0) @binding(30) var<storage, read> idzc: array<f32>;
@group(0) @binding(31) var<storage, read> idzn: array<f32>;
// Graded x/y-mesh: E-face x/y-derivatives use idxc[ie]/idyc[je]
// (cell size at the E-component's own index, mirroring
// cpml::correct_e_x/y); H-face ones use idxn[ih+1]/idyn[jh+1]
// (dual-cell size, mirroring cpml::correct_h_x/y).
@group(0) @binding(33) var<storage, read> idxc: array<f32>;
@group(0) @binding(34) var<storage, read> idxn: array<f32>;
@group(0) @binding(36) var<storage, read> idyc: array<f32>;
@group(0) @binding(37) var<storage, read> idyn: array<f32>;

fn ex_idx(i: u32, j: u32, k: u32) -> u32 { return (k * p.ny + j) * (p.nx + 1u) + i; }
fn ey_idx(i: u32, j: u32, k: u32) -> u32 { return (k * (p.ny + 1u) + j) * p.nx + i; }
fn ez_idx(i: u32, j: u32, k: u32) -> u32 { return (k * p.ny + j) * p.nx + i; }
fn hx_idx(i: u32, j: u32, k: u32) -> u32 { return (k * (p.ny + 1u) + j) * p.nx + i; }
fn hy_idx(i: u32, j: u32, k: u32) -> u32 { return (k * p.ny + j) * (p.nx + 1u) + i; }
fn hz_idx(i: u32, j: u32, k: u32) -> u32 { return (k * (p.ny + 1u) + j) * (p.nx + 1u) + i; }

fn lo() -> u32 { return face.d0.y; }
fn npml() -> u32 { return face.d0.z; }
fn n1() -> u32 { return face.d0.w; }
fn n2() -> u32 { return face.d1.x; }
fn psi_base() -> u32 { return face.d1.y; }
fn coeff_base() -> u32 { return face.d1.z; }
fn be(pc: u32) -> f32 { return coeff[coeff_base() + pc]; }
fn ae(pc: u32) -> f32 { return coeff[coeff_base() + npml() + pc]; }
fn bh(pc: u32) -> f32 { return coeff[coeff_base() + 2u * npml() + pc]; }
fn ah(pc: u32) -> f32 { return coeff[coeff_base() + 3u * npml() + pc]; }
fn ki(pc: u32) -> f32 { return coeff[coeff_base() + 4u * npml() + pc]; }
fn psi_a(pi: u32) -> u32 { return psi_base() + pi; }
fn psi_b(pi: u32) -> u32 { return psi_base() + npml() * n1() * n2() + pi; }
fn psi_c(pi: u32) -> u32 { return psi_base() + 2u * npml() * n1() * n2() + pi; }
fn psi_d(pi: u32) -> u32 { return psi_base() + 3u * npml() * n1() * n2() + pi; }

// ---- E corrections ----

// x-normal: Ey via dHz/dx, Ez via dHy/dx.  dispatch (k, j, p).
@compute @workgroup_size(8, 8, 4)
fn cpml_e_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pc = gid.z; let j = gid.y; let k = gid.x;
    if (pc >= npml() || gid.y >= n1() || gid.x >= n2()) { return; }
    let ie = select(p.nx - 1u - pc, pc, lo() == 1u);
    let pi = (pc * n1() + j) * n2() + k;
    let b = be(pc); let a = ae(pc); let kv = ki(pc); let omk = 1.0 - kv;
    let hz_lo = select(0.0, hz[hz_idx(ie - 1u, j, k)], ie > 0u);
    let dhzdx = (hz[hz_idx(ie, j, k)] - hz_lo) * idxc[ie];
    let pa = psi_a(pi);
    let ps = b * psi[pa] + a * dhzdx;
    psi[pa] = ps;
    let ei = ey_idx(ie, j, k);
    ey[ei] += cb_y[ei] * (-omk * dhzdx + ps);
    let hy_lo = select(0.0, hy[hy_idx(ie - 1u, j, k)], ie > 0u);
    let dhydx = (hy[hy_idx(ie, j, k)] - hy_lo) * idxc[ie];
    let pb = psi_b(pi);
    let ps2 = b * psi[pb] + a * dhydx;
    psi[pb] = ps2;
    let ei2 = ez_idx(ie, j, k);
    ez[ei2] += cb_z[ei2] * (omk * dhydx - ps2);
}

// y-normal: Ex via dHz/dy, Ez via dHx/dy.  dispatch (k, i, p).
@compute @workgroup_size(8, 8, 4)
fn cpml_e_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pc = gid.z; let i = gid.y; let k = gid.x;
    if (pc >= npml() || gid.y >= n1() || gid.x >= n2()) { return; }
    let je = select(p.ny - 1u - pc, pc, lo() == 1u);
    let pi = (pc * n1() + i) * n2() + k;
    let b = be(pc); let a = ae(pc); let kv = ki(pc); let omk = 1.0 - kv;
    let hz_lo = select(0.0, hz[hz_idx(i, je - 1u, k)], je > 0u);
    let dhzdy = (hz[hz_idx(i, je, k)] - hz_lo) * idyc[je];
    let pa = psi_a(pi);
    let ps = b * psi[pa] + a * dhzdy;
    psi[pa] = ps;
    let ei = ex_idx(i, je, k);
    ex[ei] += cb_x[ei] * (omk * dhzdy - ps);
    let hx_lo = select(0.0, hx[hx_idx(i, je - 1u, k)], je > 0u);
    let dhxdy = (hx[hx_idx(i, je, k)] - hx_lo) * idyc[je];
    let pb = psi_b(pi);
    let ps2 = b * psi[pb] + a * dhxdy;
    psi[pb] = ps2;
    let ei2 = ez_idx(i, je, k);
    ez[ei2] += cb_z[ei2] * (-omk * dhxdy + ps2);
}

// z-normal: Ex via dHy/dz, Ey via dHx/dz.  dispatch (j, i, p).
@compute @workgroup_size(8, 8, 4)
fn cpml_e_z(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pc = gid.z; let i = gid.y; let j = gid.x;
    if (pc >= npml() || gid.y >= n1() || gid.x >= n2()) { return; }
    let ke = select(p.nz - 1u - pc, pc, lo() == 1u);
    let pi = (pc * n1() + i) * n2() + j;
    let b = be(pc); let a = ae(pc); let kv = ki(pc); let omk = 1.0 - kv;
    let hy_lo = select(0.0, hy[hy_idx(i, j, ke - 1u)], ke > 0u);
    let dhydz = (hy[hy_idx(i, j, ke)] - hy_lo) * idzc[ke];
    let pa = psi_a(pi);
    let ps = b * psi[pa] + a * dhydz;
    psi[pa] = ps;
    let ei = ex_idx(i, j, ke);
    ex[ei] += cb_x[ei] * (-omk * dhydz + ps);
    let hx_lo = select(0.0, hx[hx_idx(i, j, ke - 1u)], ke > 0u);
    let dhxdz = (hx[hx_idx(i, j, ke)] - hx_lo) * idzc[ke];
    let pb = psi_b(pi);
    let ps2 = b * psi[pb] + a * dhxdz;
    psi[pb] = ps2;
    let ei2 = ey_idx(i, j, ke);
    ey[ei2] += cb_y[ei2] * (omk * dhxdz - ps2);
}

// ---- H corrections ----

// x-normal: Hy via dEz/dx, Hz via dEy/dx.  dispatch (k, j, p).
@compute @workgroup_size(8, 8, 4)
fn cpml_h_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pc = gid.z; let j = gid.y; let k = gid.x;
    if (pc >= npml() || gid.y >= n1() || gid.x >= n2()) { return; }
    let ih = select(p.nx - pc, pc, lo() == 1u);
    let pi = (pc * n1() + j) * n2() + k;
    let b = bh(pc); let a = ah(pc); let kv = ki(pc); let omk = 1.0 - kv;
    let e_hi = select(0.0, ez[ez_idx(ih + 1u, j, k)], ih + 1u < p.nx);
    let e_lo = select(0.0, ez[ez_idx(ih, j, k)], ih < p.nx);
    let dezdx = (e_hi - e_lo) * idxn[min(ih + 1u, p.nx)];
    let pcc = psi_c(pi);
    let ps = b * psi[pcc] + a * dezdx;
    psi[pcc] = ps;
    let hi = hy_idx(ih, j, k);
    hy[hi] -= p.ch * (-omk * dezdx + ps);
    let e2_hi = select(0.0, ey[ey_idx(ih + 1u, j, k)], ih + 1u < p.nx);
    let e2_lo = ey[ey_idx(min(ih, p.nx - 1u), j, k)];
    let deydx = (e2_hi - e2_lo) * idxn[min(ih + 1u, p.nx)];
    let pd = psi_d(pi);
    let ps2 = b * psi[pd] + a * deydx;
    psi[pd] = ps2;
    let hi2 = hz_idx(ih, j, k);
    hz[hi2] -= p.ch * (omk * deydx - ps2);
}

// y-normal: Hx via dEz/dy, Hz via dEx/dy.  dispatch (k, i, p).
@compute @workgroup_size(8, 8, 4)
fn cpml_h_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pc = gid.z; let i = gid.y; let k = gid.x;
    if (pc >= npml() || gid.y >= n1() || gid.x >= n2()) { return; }
    let jh = select(p.ny - pc, pc, lo() == 1u);
    let pi = (pc * n1() + i) * n2() + k;
    let b = bh(pc); let a = ah(pc); let kv = ki(pc); let omk = 1.0 - kv;
    let e_hi = select(0.0, ez[ez_idx(i, jh + 1u, k)], jh + 1u < p.ny);
    let e_lo = select(0.0, ez[ez_idx(i, jh, k)], jh < p.ny);
    let dezdy = (e_hi - e_lo) * idyn[min(jh + 1u, p.ny)];
    let pcc = psi_c(pi);
    let ps = b * psi[pcc] + a * dezdy;
    psi[pcc] = ps;
    let hi = hx_idx(i, jh, k);
    hx[hi] -= p.ch * (omk * dezdy - ps);
    let e2_hi = select(0.0, ex[ex_idx(i, jh + 1u, k)], jh + 1u < p.ny);
    let e2_lo = ex[ex_idx(i, min(jh, p.ny - 1u), k)];
    let dexdy = (e2_hi - e2_lo) * idyn[min(jh + 1u, p.ny)];
    let pd = psi_d(pi);
    let ps2 = b * psi[pd] + a * dexdy;
    psi[pd] = ps2;
    let hi2 = hz_idx(i, jh, k);
    hz[hi2] -= p.ch * (-omk * dexdy + ps2);
}

// z-normal: Hx via dEy/dz, Hy via dEx/dz.  dispatch (j, i, p).
@compute @workgroup_size(8, 8, 4)
fn cpml_h_z(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pc = gid.z; let i = gid.y; let j = gid.x;
    if (pc >= npml() || gid.y >= n1() || gid.x >= n2()) { return; }
    let kh = select(p.nz - pc, pc, lo() == 1u);
    let pi = (pc * n1() + i) * n2() + j;
    let b = bh(pc); let a = ah(pc); let kv = ki(pc); let omk = 1.0 - kv;
    let e_hi = select(0.0, ey[ey_idx(i, j, kh + 1u)], kh + 1u < p.nz);
    let e_lo = select(0.0, ey[ey_idx(i, j, kh)], kh < p.nz);
    let deydz = (e_hi - e_lo) * idzn[min(kh + 1u, p.nz)];
    let pcc = psi_c(pi);
    let ps = b * psi[pcc] + a * deydz;
    psi[pcc] = ps;
    let hi = hx_idx(i, j, kh);
    hx[hi] -= p.ch * (-omk * deydz + ps);
    let e2_hi = select(0.0, ex[ex_idx(i, j, kh + 1u)], kh + 1u < p.nz);
    let e2_lo = select(0.0, ex[ex_idx(i, j, kh)], kh < p.nz);
    let dexdz = (e2_hi - e2_lo) * idzn[min(kh + 1u, p.nz)];
    let pd = psi_d(pi);
    let ps2 = b * psi[pd] + a * dexdz;
    psi[pd] = ps2;
    let hi2 = hy_idx(i, j, kh);
    hy[hi2] -= p.ch * (omk * dexdz - ps2);
}
"#;

// ---------------------------------------------------------------------------
// WGSL: tangential damping (transcription of cpml.rs damp_tangential,
// the CPML mode-2 fix). One flat factor per field sample, precomputed
// on the host (see damp_factor_buffer) and concatenated in field
// order (ex, ey, ez, hx, hy, hz), each segment in its component's own
// layout; the kernels recover the segment base from the grid dims.
// Runs once per step right after CPML-E, mirroring Fdtd::step. The
// pipelines exist only when R > 0, so R = 0 is bit-identical.
// ---------------------------------------------------------------------------

const SHADER_DAMP: &str = r#"
struct Params {
    nx: u32, ny: u32, nz: u32, hard_src: u32,
    dx: f32, dy: f32, dz: f32, dt: f32,
    ch: f32, idx: f32, idy: f32, idz: f32,
    rs: f32, src_ez_idx: u32, has_wire: u32, port_span: u32,
    tl_hx_bot: u32, tl_hx_top: u32, tl_hy_lft: u32, tl_hy_rgt: u32,
    wire_ez_base: u32, wire_ez_stride: u32, wire_nseg: u32, wire_nnodes: u32,
    wire_top_pec: u32, wire_dt_over_l: f32, wire_cap: f32, wire_deposit: f32,
    src_v0: f32, src_t0: f32, src_tau: f32, _pad2: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(2) var<storage, read_write> ex: array<f32>;
@group(0) @binding(3) var<storage, read_write> ey: array<f32>;
@group(0) @binding(4) var<storage, read_write> ez: array<f32>;
@group(0) @binding(5) var<storage, read_write> hx: array<f32>;
@group(0) @binding(6) var<storage, read_write> hy: array<f32>;
@group(0) @binding(7) var<storage, read_write> hz: array<f32>;
@group(0) @binding(28) var<storage, read> damp_fac: array<f32>;

fn ex_idx(i: u32, j: u32, k: u32) -> u32 { return (k * p.ny + j) * (p.nx + 1u) + i; }
fn ey_idx(i: u32, j: u32, k: u32) -> u32 { return (k * (p.ny + 1u) + j) * p.nx + i; }
fn ez_idx(i: u32, j: u32, k: u32) -> u32 { return (k * p.ny + j) * p.nx + i; }
fn hx_idx(i: u32, j: u32, k: u32) -> u32 { return (k * (p.ny + 1u) + j) * p.nx + i; }
fn hy_idx(i: u32, j: u32, k: u32) -> u32 { return (k * p.ny + j) * (p.nx + 1u) + i; }
fn hz_idx(i: u32, j: u32, k: u32) -> u32 { return (k * (p.ny + 1u) + j) * (p.nx + 1u) + i; }

fn n_ex() -> u32 { return (p.nx + 1u) * p.ny * p.nz; }
fn n_ey() -> u32 { return p.nx * (p.ny + 1u) * p.nz; }
fn n_ez() -> u32 { return p.nx * p.ny * (p.nz + 1u); }
fn n_hx() -> u32 { return p.nx * (p.ny + 1u) * (p.nz + 1u); }
fn n_hy() -> u32 { return (p.nx + 1u) * p.ny * (p.nz + 1u); }

@compute @workgroup_size(8, 8, 4)
fn damp_ex(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let j = gid.y; let k = gid.z;
    if (i > p.nx || j >= p.ny || k >= p.nz) { return; }
    let e = ex_idx(i, j, k);
    ex[e] *= damp_fac[e];
}

@compute @workgroup_size(8, 8, 4)
fn damp_ey(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let j = gid.y; let k = gid.z;
    if (i >= p.nx || j > p.ny || k >= p.nz) { return; }
    let e = ey_idx(i, j, k);
    ey[e] *= damp_fac[n_ex() + e];
}

@compute @workgroup_size(8, 8, 4)
fn damp_ez(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let j = gid.y; let k = gid.z;
    if (i >= p.nx || j >= p.ny || k > p.nz) { return; }
    let e = ez_idx(i, j, k);
    ez[e] *= damp_fac[n_ex() + n_ey() + e];
}

@compute @workgroup_size(8, 8, 4)
fn damp_hx(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let j = gid.y; let k = gid.z;
    if (i >= p.nx || j > p.ny || k > p.nz) { return; }
    let e = hx_idx(i, j, k);
    hx[e] *= damp_fac[n_ex() + n_ey() + n_ez() + e];
}

@compute @workgroup_size(8, 8, 4)
fn damp_hy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let j = gid.y; let k = gid.z;
    if (i > p.nx || j >= p.ny || k > p.nz) { return; }
    let e = hy_idx(i, j, k);
    hy[e] *= damp_fac[n_ex() + n_ey() + n_ez() + n_hx() + e];
}

@compute @workgroup_size(8, 8, 4)
fn damp_hz(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let j = gid.y; let k = gid.z;
    if (i > p.nx || j > p.ny || k >= p.nz) { return; }
    let e = hz_idx(i, j, k);
    hz[e] *= damp_fac[n_ex() + n_ey() + n_ez() + n_hx() + n_hy() + e];
}
"#;

// ---------------------------------------------------------------------------
// WGSL: wire update/deposit, PEC, resistive source + probe.
// Transcriptions of thin_wire.rs (update_current, deposit_current),
// solver::apply_pec, and source.rs (GaussianSource::value,
// ResistiveSource::apply, Feed::measure_i_tight).
// ---------------------------------------------------------------------------

const SHADER_MISC: &str = r#"
struct Params {
    nx: u32, ny: u32, nz: u32, hard_src: u32,
    dx: f32, dy: f32, dz: f32, dt: f32,
    ch: f32, idx: f32, idy: f32, idz: f32,
    rs: f32, src_ez_idx: u32, has_wire: u32, port_span: u32,
    tl_hx_bot: u32, tl_hx_top: u32, tl_hy_lft: u32, tl_hy_rgt: u32,
    wire_ez_base: u32, wire_ez_stride: u32, wire_nseg: u32, wire_nnodes: u32,
    wire_top_pec: u32, wire_dt_over_l: f32, wire_cap: f32, wire_deposit: f32,
    src_v0: f32, src_t0: f32, src_tau: f32, wire_feed: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(2) var<storage, read_write> ex: array<f32>;
@group(0) @binding(3) var<storage, read_write> ey: array<f32>;
@group(0) @binding(4) var<storage, read_write> ez: array<f32>;
@group(0) @binding(5) var<storage, read_write> hx: array<f32>;
@group(0) @binding(6) var<storage, read_write> hy: array<f32>;
@group(0) @binding(14) var<storage, read> pec_x: array<u32>;
@group(0) @binding(15) var<storage, read> pec_y: array<u32>;
@group(0) @binding(16) var<storage, read> pec_z: array<u32>;
@group(0) @binding(13) var<storage, read> cb_z: array<f32>;
// Graded z-mesh: per-cell z sizes dzc[k] (length nz). The port voltage
// and G use dzc[src_k+m] per span cell; the wire emf uses dzc[k] of
// its segment cell. Uniform meshes have dzc[k] == p.dz everywhere.
@group(0) @binding(29) var<storage, read> dzc: array<f32>;
// Graded x/y-mesh: per-cell x/y sizes dxc[i] (length nx), dyc[j]
// (length ny). The wire deposit and the lumped-port G/deposit use the
// local area dxc[i]*dyc[j] at the feed/wire column (mirroring
// ThinWire::deposit_current and ResistiveSource::apply_norton);
// uniform meshes have dxc[i] == p.dx, dyc[j] == p.dy everywhere.
@group(0) @binding(32) var<storage, read> dxc: array<f32>;
@group(0) @binding(35) var<storage, read> dyc: array<f32>;
// wire state: currents[0..nseg] ++ charges[0..nnodes]
@group(0) @binding(19) var<storage, read_write> wire: array<f32>;
// step state: [0]=step counter, [1]=t (f32 bits), [2]=record mode
// (0 = base 4-wide, 1 = port probe 16-wide, 2 = 2-D field map
// 220-wide), [3] pad
@group(0) @binding(20) var<storage, read_write> state: array<u32>;
// probe record: interleaved (v, i_src, i_loop, v_field) per step —
// i_loop is the Ampere-loop current around the impressed-source cell
// (the delivered Norton current i_src is the primary extraction;
// the loop is a second extraction recorded on the SAME run, so the
// two can be compared directly — experiment 3, bench v6.31). The
// loop anti-correlates with i_src (see solver.rs); the wire path
// has no Ampere loop, so its i_loop is 0. v_field is the gap-cell
// field voltage -Ez*dz at the wire's base cell, sampled after
// deposit+PEC; it discriminates wire-model node voltage from the
// physical terminal voltage in the recorded Zin.
@group(0) @binding(21) var<storage, read_write> record: array<f32>;
// Port-field probe indices (round 8, bench v6.42): 12 Hy flat indices —
// 6 x-positions on the centreline (j = src j) x 2 k-levels straddling
// the patch sheet (kPatch-1, kPatch+1). Read by source_step only when
// state[2] == 1; always bound (12 zeros when the probe is off), so the
// shared bind-group layout stays valid for probe and non-probe runs.
@group(0) @binding(38) var<storage, read> probe_idx: array<u32>;
// 2-D field-map indices (round 9, bench v6.44): flat Ez/Hy/Hx indices
// for the 9x5 sample grid plus the 9 centreline ground points. Read by
// source_step only when state[2] == 2; always bound (zeros when the map
// is off), so the shared bind-group layout stays valid for map and
// non-map runs. fmap_ez: 90 u32 — per point p (0..44, y-major),
// [Ez(kPatch-1), Ez(kMid)]; fmap_hy: 108 u32 — per point p,
// [Hy(kPatch-1), Hy(kPatch+1)], then per ground point g (0..8),
// [Hy(kGround-1), Hy(kGround+1)] at offset 90; fmap_hx: 18 u32 — per
// ground point g, [Hx(kGround-1), Hx(kGround+1)].
@group(0) @binding(39) var<storage, read> fmap_ez: array<u32>;
@group(0) @binding(40) var<storage, read> fmap_hy: array<u32>;
@group(0) @binding(41) var<storage, read> fmap_hx: array<u32>;

fn node_voltage(n: u32) -> f32 {
    if (p.wire_top_pec == 1u && n == p.wire_nnodes - 1u) { return 0.0; }
    return wire[p.wire_nseg + n] / p.wire_cap;
}

// Holland/Simpson current advance from E^n, then charge continuity.
// Does not touch the grid (deposit is a separate, later step). With a
// Thévenin source attached at the base node (wire_feed=1), node 0's
// charge update is the implicit source solve
// C*(V0^{n+1}-V0^n)/dt = (Vs - V0^{n+1})/Rs - I_0, with Vs evaluated
// at t+dt (state[1] still holds t; source_step advances it later) —
// mirroring ThinWire::update_current. (Rs=0 pins V0 = Vs.)
@compute @workgroup_size(1)
fn wire_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (p.has_wire == 0u) { return; }
    for (var s = 0u; s < p.wire_nseg; s++) {
        let ezi = p.wire_ez_base + s * p.wire_ez_stride;
        let emf = ez[ezi] * dzc[ezi / (p.nx * p.ny)];
        let v_tail = node_voltage(s);
        let v_head = node_voltage(s + 1u);
        wire[s] += p.wire_dt_over_l * (emf + v_tail - v_head);
    }
    for (var n = 0u; n < p.wire_nnodes; n++) {
        if (n == 0u && p.wire_feed == 1u) { continue; }
        let i_out = select(0.0, wire[n], n < p.wire_nseg);
        let i_in = select(0.0, wire[n - 1u], n > 0u);
        var dq = -p.dt * (i_out - i_in);
        if (p.wire_top_pec == 1u && n == p.wire_nnodes - 1u) { dq = 0.0; }
        wire[p.wire_nseg + n] += dq;
    }
    if (p.wire_top_pec == 1u) {
        wire[p.wire_nseg + p.wire_nnodes - 1u] = 0.0;
    }
    if (p.wire_feed == 1u) {
        let t_next = bitcast<f32>(state[1]) + p.dt;
        let x = (t_next - p.src_t0) / p.src_tau;
        let vs = -p.src_v0 * x * exp(-x * x);
        let c = p.wire_cap;
        if (p.rs <= 0.0) {
            wire[p.wire_nseg] = c * vs;
        } else {
            let v0n = wire[p.wire_nseg] / c;
            let v0new = (c * v0n / p.dt + vs / p.rs - wire[0]) / (c / p.dt + 1.0 / p.rs);
            wire[p.wire_nseg] = c * v0new;
        }
    }
}

// Deposit I^{n+1/2} into Ez after the E update, through each segment
// cell's own Ampere coefficient: Ez -= cb_z*I/(dx*dy). (The original
// form used a constant dt/(eps0*dx*dy); cb_z is the consistent
// per-cell coefficient — identical for air cells.)
@compute @workgroup_size(1)
fn wire_deposit(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (p.has_wire == 0u) { return; }
    for (var s = 0u; s < p.wire_nseg; s++) {
        let ezi = p.wire_ez_base + s * p.wire_ez_stride;
        // Wire cells share (i0, j0); the local area is the wire's own
        // stored dx*dy (geometry.rs passes g.dxc[i0], g.dyc[j0]).
        let wi = ezi % p.nx;
        let wj = (ezi / p.nx) % p.ny;
        ez[ezi] -= cb_z[ezi] / (dxc[wi] * dyc[wj]) * wire[s];
    }
}

@compute @workgroup_size(256)
fn pec_ex(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = gid.x;
    if (n >= arrayLength(&ex)) { return; }
    if (pec_x[n] != 0u) { ex[n] = 0.0; }
}

@compute @workgroup_size(256)
fn pec_ey(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = gid.x;
    if (n >= arrayLength(&ey)) { return; }
    if (pec_y[n] != 0u) { ey[n] = 0.0; }
}

@compute @workgroup_size(256)
fn pec_ez(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = gid.x;
    if (n >= arrayLength(&ez)) { return; }
    if (pec_z[n] != 0u) { ez[n] = 0.0; }
}

// Terminal recording + the lumped-port source. Mirrors Fdtd::step's
// tail: t += dt; Vs = gaussian(t). The wire path records the base
// node's terminal pair (V_0 after its update in wire_update,
// currents[0]) — the Thévenin source lives on the node and the gap
// cell's Ez is NEVER overwritten (overwriting it erased the bottom
// segment's deposit every step and pumped the wire's top mode; see
// ThinWire::update_current). The lumped-port path uses the Norton
// impressed-current form (see ResistiveSource::apply_norton) and
// records (V_term, i_src) — the delivered current — as the primary
// pair, PLUS the Ampere loop current around the impressed-source
// cell as a second channel (experiment 3: the loop anti-correlates
// with i_src; see solver.rs — the comparison is the point, so both
// are recorded on the same run). With hard_src=1 the lumped-port path
// instead overwrites Ez over the span with the uniform imposed field
// −Vs/L_span and records (V_term, i_loop) — pure overwrite, no feedback
// (see Fdtd::hard_source, solver.rs).
@compute @workgroup_size(1)
fn source_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let step = state[0];
    var t = bitcast<f32>(state[1]);
    t += p.dt;
    let x = (t - p.src_t0) / p.src_tau;
    let vs = -p.src_v0 * x * exp(-x * x);
    var i_wire: f32;
    var i_loop: f32 = 0.0;
    var v_term: f32;
    var v_field: f32;
    if (p.has_wire == 1u) {
        i_wire = wire[0];
        v_term = wire[p.wire_nseg] / p.wire_cap;
        v_field = -ez[p.wire_ez_base] * dzc[p.wire_ez_base / (p.nx * p.ny)];
    } else {
        let si = p.src_ez_idx;
        // Feed-column local area (mirrors Feed::measure_i_tight and
        // ResistiveSource::apply_norton): dxc[si]*dyc[sj].
        let sii = si % p.nx;
        let sjj = (si / p.nx) % p.ny;
        let area_xy = dxc[sii] * dyc[sjj];
        i_loop = (hx[p.tl_hx_bot] - hx[p.tl_hx_top]) * dxc[sii]
               + (hy[p.tl_hy_rgt] - hy[p.tl_hy_lft]) * dyc[sjj];
        let span = max(p.port_span, 1u);
        let stride = p.nx * p.ny; // ez index stride per k
        let sk = si / stride; // src k-plane (ez_idx = (k*ny+j)*nx+i)
        if (p.hard_src == 1u) {
            // Pure-overwrite hard source (mirrors Fdtd::step hard_source,
            // solver.rs): uniform imposed E over the span, Rs=0, NO
            // feedback — the loop current is only measured, never fed
            // back. V_term uses the same top-cell-excluded terminal
            // plane as the Norton path (span > 1 only); the recorded
            // current is the tight Ampère-loop current.
            var l_span = 0.0;
            for (var m = 0u; m < span; m++) {
                l_span += dzc[sk + m];
            }
            let e_hard = -vs / l_span;
            for (var m = 0u; m < span; m++) {
                ez[si + m * stride] = e_hard;
            }
            v_term = 0.0;
            if (span > 1u) {
                for (var m = 0u; m < span - 1u; m++) {
                    v_term -= e_hard * dzc[sk + m];
                }
            } else {
                v_term = -e_hard * dzc[sk];
            }
            i_wire = i_loop;
            v_field = v_term;
        } else {
        // Port voltage = line integral of Ez over the span; the deposit's
        // own impedance G = dz * sum(cb_z) / (dx*dy) (= dt / C_span).
        // Mirrors Fdtd::step (solver.rs): the semi-implicit Norton solve
        // i_src = (vs - v_port) / (rs + G) keeps the local loop gain
        // rs/(rs+G) < 1 at any CFL.
        var v_now = 0.0;
        var g_dep = 0.0;
        for (var m = 0u; m < span; m++) {
            let idx = si + m * stride;
            v_now -= ez[idx] * dzc[sk + m];
            g_dep += cb_z[idx] * dzc[sk + m] / area_xy;
        }
        let i_src = (vs - v_now) / (p.rs + g_dep);
        v_term = 0.0;
        for (var m = 0u; m < span; m++) {
            let idx = si + m * stride;
            let eps_src = p.dt / cb_z[idx];
            ez[idx] -= p.dt * i_src / (eps_src * area_xy);
            v_term -= ez[idx] * dzc[sk + m];
        }
        if (span > 1u) {
            // Distributed-port terminal plane (span > 1 only): the
            // recorded voltage EXCLUDES the topmost port cell's drop —
            // it carries the port's whole self-reactance, so the top
            // cell becomes part of the feed structure, not of the
            // source's terminals (see solver.rs).
            let idx_top = si + (span - 1u) * stride;
            v_term += ez[idx_top] * dzc[sk + span - 1u];
        }
        i_wire = i_src; // record the delivered current (see header)
        v_field = v_term;
        }
    }
    // Record stride: 4 base; 16 with the port probe (state[2]==1, 4
    // base channels + 12 Hy probe values); 220 with the 2-D field map
    // (state[2]==2, 4 base + 180 map channels — 45 points x
    // Ez_patch/Hy_lo/Hy_hi/Ez_mid — + 36 ground channels — 9 centreline
    // points x Hx_lo/Hx_hi/Hy_lo/Hy_hi). The stride is selected per step
    // from state[2], so the off path writes exactly as before.
    var stride = 4u;
    if (state[2] == 1u) { stride = 16u; } else if (state[2] == 2u) { stride = 220u; }
    record[stride * step] = v_term;
    record[stride * step + 1u] = i_wire;
    record[stride * step + 2u] = i_loop;
    record[stride * step + 3u] = v_field;
    if (state[2] == 1u) {
        // Port-field probe (round 8): 12 Hy samples per step, channels
        // 4..15 of the 16-wide record. Reads only — cannot feed back.
        for (var q = 0u; q < 12u; q++) {
            record[stride * step + 4u + q] = hy[probe_idx[q]];
        }
    } else if (state[2] == 2u) {
        // 2-D field map (round 9): 180 map channels per step, channels
        // 4..183 — per point p, [Ez(kPatch-1), Hy(kPatch-1),
        // Hy(kPatch+1), Ez(kMid)] — then 36 ground channels, 184..219 —
        // per centreline point g, [Hx(kGround-1), Hx(kGround+1),
        // Hy(kGround-1), Hy(kGround+1)]. Reads only — cannot feed back.
        for (var pp = 0u; pp < 45u; pp++) {
            record[stride * step + 4u + 4u * pp] = ez[fmap_ez[2u * pp]];
            record[stride * step + 5u + 4u * pp] = hy[fmap_hy[2u * pp]];
            record[stride * step + 6u + 4u * pp] = hy[fmap_hy[2u * pp + 1u]];
            record[stride * step + 7u + 4u * pp] = ez[fmap_ez[2u * pp + 1u]];
        }
        for (var gg = 0u; gg < 9u; gg++) {
            record[stride * step + 184u + 4u * gg] = hx[fmap_hx[2u * gg]];
            record[stride * step + 185u + 4u * gg] = hx[fmap_hx[2u * gg + 1u]];
            record[stride * step + 186u + 4u * gg] = hy[fmap_hy[90u + 2u * gg]];
            record[stride * step + 187u + 4u * gg] = hy[fmap_hy[90u + 2u * gg + 1u]];
        }
    }
    state[0] = step + 1u;
    state[1] = bitcast<u32>(t);
}
"#;

// ---------------------------------------------------------------------------
// WGSL: NTFF Huygens-box DFT accumulation (slice 6, transcription of
// ntff.rs Ntff::accumulate). Dispatched once per step AFTER
// source_step, so state[0] is the completed step count and the E
// time level is state[0]*dt; H is phased at t - dt/2, exactly as
// the CPU accumulator. The gather table (Ntff::gpu_table) is
// struct-of-arrays: 14 planes of `samples` u32 each, plane k
// holding word k of every sample's [e_a x4, e_b x4, h_a x2,
// h_b x2, axis_a, axis_b] record, so consecutive threads read
// consecutive addresses. E gathers average 4, H gathers average
// 2. Accumulators are likewise 8 planes (raw DFT sums
// [E_a, E_b, H_a, H_b] as re/im f32 pairs, plane-major); the
// import path deinterleaves them back to the Ntff::export_state
// layout. The native wgpu host below does not dispatch this (no
// NTFF in the native driver yet); the WebGPU UI driver does, via
// the extracted module. Fields and state are declared `read`:
// the kernel only reads them, and declaring them read_write made
// Dawn treat the dispatch as writing every field buffer, forcing
// a full barrier + cache flush around it every step (~9x slower
// per step in Tom's Chrome, 2026-12-27). The extractor carries
// per-module access modes so this module can differ from the
// field-update modules, which genuinely write the fields.
// ---------------------------------------------------------------------------

const SHADER_NTFF: &str = r#"
struct NtffParams {
    samples: u32,
    omega_dt: f32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(44) var<uniform> ntff_p: NtffParams;
@group(0) @binding(2) var<storage, read> ex: array<f32>;
@group(0) @binding(3) var<storage, read> ey: array<f32>;
@group(0) @binding(4) var<storage, read> ez: array<f32>;
@group(0) @binding(5) var<storage, read> hx: array<f32>;
@group(0) @binding(6) var<storage, read> hy: array<f32>;
@group(0) @binding(7) var<storage, read> hz: array<f32>;
@group(0) @binding(20) var<storage, read> state: array<u32>;
@group(0) @binding(42) var<storage, read> ntff_table: array<u32>;
@group(0) @binding(43) var<storage, read_write> ntff_acc: array<f32>;

fn ntff_e(axis: u32, idx: u32) -> f32 {
    if (axis == 0u) { return ex[idx]; }
    if (axis == 1u) { return ey[idx]; }
    return ez[idx];
}
fn ntff_h(axis: u32, idx: u32) -> f32 {
    if (axis == 0u) { return hx[idx]; }
    if (axis == 1u) { return hy[idx]; }
    return hz[idx];
}

@compute @workgroup_size(256)
fn ntff_accumulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let si = gid.x;
    if (si >= ntff_p.samples) { return; }
    // SoA table: word k of sample si lives at k*samples + si.
    let n = ntff_p.samples;
    let axis_a = ntff_table[12u * n + si];
    let axis_b = ntff_table[13u * n + si];
    let e_a = 0.25 * (ntff_e(axis_a, ntff_table[si])
        + ntff_e(axis_a, ntff_table[n + si])
        + ntff_e(axis_a, ntff_table[2u * n + si])
        + ntff_e(axis_a, ntff_table[3u * n + si]));
    let e_b = 0.25 * (ntff_e(axis_b, ntff_table[4u * n + si])
        + ntff_e(axis_b, ntff_table[5u * n + si])
        + ntff_e(axis_b, ntff_table[6u * n + si])
        + ntff_e(axis_b, ntff_table[7u * n + si]));
    let h_a = 0.5 * (ntff_h(axis_a, ntff_table[8u * n + si])
        + ntff_h(axis_a, ntff_table[9u * n + si]));
    let h_b = 0.5 * (ntff_h(axis_b, ntff_table[10u * n + si])
        + ntff_h(axis_b, ntff_table[11u * n + si]));
    // state[0] = completed steps; t_e = state[0]*dt (source_step
    // already ran), H lags by half a step.
    let step = f32(state[0]);
    let ph_e = ntff_p.omega_dt * step;
    let ph_h = ntff_p.omega_dt * (step - 0.5);
    let ce = cos(ph_e);
    let se = -sin(ph_e);
    let ch = cos(ph_h);
    let sh = -sin(ph_h);
    // SoA accumulators: component j of sample si at j*samples + si.
    ntff_acc[si] += e_a * ce;
    ntff_acc[n + si] += e_a * se;
    ntff_acc[2u * n + si] += e_b * ce;
    ntff_acc[3u * n + si] += e_b * se;
    ntff_acc[4u * n + si] += h_a * ch;
    ntff_acc[5u * n + si] += h_a * sh;
    ntff_acc[6u * n + si] += h_b * ch;
    ntff_acc[7u * n + si] += h_b * sh;
}
"#;

// ---------------------------------------------------------------------------
// Host implementation
// ---------------------------------------------------------------------------

struct FaceDispatch {
    axis: u8,
    /// Workgroup counts for the (n2, n1, npml) thread grid, (8,8,4) groups.
    disp: (u32, u32, u32),
}

/// Workgroup counts for a 3D thread grid with (8,8,4) workgroups.
fn wg3(x: u32, y: u32, z: u32) -> (u32, u32, u32) {
    (x.div_ceil(8), y.div_ceil(8), z.div_ceil(4))
}

pub struct GpuFdtd {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    bg: wgpu::BindGroup,
    pipe_hx: wgpu::ComputePipeline,
    pipe_hy: wgpu::ComputePipeline,
    pipe_hz: wgpu::ComputePipeline,
    pipe_ex: wgpu::ComputePipeline,
    pipe_ey: wgpu::ComputePipeline,
    pipe_ez: wgpu::ComputePipeline,
    pipe_ce: [wgpu::ComputePipeline; 3], // by axis
    pipe_ch: [wgpu::ComputePipeline; 3],
    pipe_wire_update: wgpu::ComputePipeline,
    pipe_wire_deposit: wgpu::ComputePipeline,
    pipe_pec: [wgpu::ComputePipeline; 3],
    pipe_source: wgpu::ComputePipeline,
    /// Tangential-damping pipelines (ex, ey, ez, hx, hy, hz);
    /// `Some` only when the CPML tangential ratio R > 0.
    pipe_damp: Option<[wgpu::ComputePipeline; 6]>,
    faces: Vec<FaceDispatch>,
    /// Workgroup counts per component kernel (8,8,4) groups.
    dims_e: [(u32, u32, u32); 3],
    dims_h: [(u32, u32, u32); 3],
    e_sizes: [u32; 3], // ex, ey, ez element counts
    h_sizes: [u32; 3], // hx, hy, hz element counts
    field_bufs: [wgpu::Buffer; 6],
    record_buf: wgpu::Buffer,
    wire_buf: wgpu::Buffer,
    wire_nseg: usize,
    wire_nnodes: usize,
    total_steps: usize,
    step: usize,
}

const EPS0: f32 = 8.854_187_812_8e-12;

fn wg(n: u32) -> u32 {
    n.div_ceil(256)
}

/// Tangential-damping spatial mask variants (env `CPML_DAMP_MODE`,
/// default `"full"`; mirrors the bench page's `dampMode` job config
/// key). The mask lives entirely in the host factor construction —
/// the damp WGSL kernels only multiply by the factor buffer.
///
/// - `Full`: the original behaviour — whole shell, σ as graded.
/// - `ZBand`: a shell cell is damped only if the component's own z
///   index k lies in the slab band `[k_ground−2, k_patch+2]` (the
///   guided mode's habitat; band passed in by the caller, derived
///   from the geometry). Applied uniformly by k, so the z-face shells
///   (their cells' k IS the PML cap depth, far outside the band) end
///   up undamped and only the slab-height rows of the lateral shells
///   are damped.
/// - `Deep`: σ weighted by interface-depth q = npml−1−p (p is the
///   cpml.rs depth index: p = 0 is the OUTERMOST layer): w = 0 for
///   q < npml/2, then a linear ramp `(q − npml/2 + 1)/(npml/2)`, so
///   w = 1 at the outer edge — only the deep half of each shell is
///   damped.
/// - `ZBandDeep`: both restrictions.
/// - `ZLow`: one-sided band — a shell cell is damped only if its own
///   k satisfies `k ≤ k_patch+2`, with NO lower bound. The `ZBand`
///   probe failed because the guided mode also lives in the
///   below-ground channel (the lateral shells at `k < k_ground`),
///   which the two-sided band left undamped; `ZLow` covers it.
///   Applied uniformly by k: z-face top-cap cells (large k) stay
///   undamped, bottom-cap cells (small k) are damped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DampMode {
    Full,
    ZBand,
    Deep,
    ZBandDeep,
    ZLow,
}

impl DampMode {
    fn from_env() -> DampMode {
        match std::env::var("CPML_DAMP_MODE").as_deref() {
            Ok("zband") => DampMode::ZBand,
            Ok("deep") => DampMode::Deep,
            Ok("zbanddeep") => DampMode::ZBandDeep,
            Ok("zlow") => DampMode::ZLow,
            _ => DampMode::Full,
        }
    }

    fn banded(self) -> bool {
        matches!(self, DampMode::ZBand | DampMode::ZBandDeep)
    }

    /// Modes whose mask consults the caller's slab band (`ZLow` uses
    /// only its upper edge).
    fn uses_band(self) -> bool {
        self.banded() || matches!(self, DampMode::ZLow)
    }

    /// Deep-mode σ weight at cpml.rs depth p of an npml-deep face
    /// (see the enum docs). 1.0 when the mode has no deep weighting.
    fn weight(self, p: usize, npml: usize) -> f32 {
        if !matches!(self, DampMode::Deep | DampMode::ZBandDeep) {
            return 1.0;
        }
        let half = npml / 2;
        let q = npml - 1 - p;
        if q < half {
            0.0
        } else {
            (q - half + 1) as f32 / half as f32
        }
    }
}

/// Per-component tangential-damping factors, concatenated in field
/// order (ex, ey, ez, hx, hy, hz), each segment in its component's
/// own layout. Host mirror of cpml.rs `damp_tangential` /
/// `damp_component`: a sample at depth p (measured from the
/// component's own outermost sample along a face normal, exactly as
/// the CPU measures it) is scaled by `exp(−R·σ_face(p)·dt/ε₀)` per
/// owning face; edge/corner overlaps multiply (conductivities add).
/// `mode`/`band` apply the DampMode mask in this construction only:
/// the deep weighting scales σ per depth (w = 1 ⇒ bit-identical to
/// the `Full` factors), and the band skips cells whose own k index
/// falls outside `band` (inclusive) when it is `Some` — except
/// `ZLow`, which consults only the band's upper edge.
/// The one rounding deviation from the CPU path: the CPU multiplies
/// the field by each face's factor in sequence, the GPU multiplies
/// once by the precomputed product — same class of f32 noise the
/// backend already accepts (FMA contraction, `exp`). Returns `None`
/// when R = 0 (no buffer, no pipelines, no dispatch: bit-identical).
fn damp_factor_buffer(
    faces: &[PmlFaceData],
    nx: usize,
    ny: usize,
    nz: usize,
    dt: f32,
    ratio: f32,
    mode: DampMode,
    band: Option<(usize, usize)>,
) -> Option<Vec<f32>> {
    if ratio == 0.0 {
        return None;
    }
    // cpml.rs's ε₀ literal (the crate's EPS0 above differs in the
    // last digits and is only used for the wire deposit constant).
    let eps0 = 8.854_187_817e-12f32;
    // Component array dims (ni, nj, nk), field order.
    let comp_dims = [
        (nx + 1, ny, nz),
        (nx, ny + 1, nz),
        (nx, ny, nz + 1),
        (nx, ny + 1, nz + 1),
        (nx + 1, ny, nz + 1),
        (nx + 1, ny + 1, nz),
    ];
    let mut out: Vec<f32> = Vec::new();
    for &(ni, nj, nk) in &comp_dims {
        let mut fac = vec![1.0f32; ni * nj * nk];
        for f in faces {
            let factors: Vec<f32> = f
                .sigma
                .iter()
                .enumerate()
                .map(|(p, s)| (-ratio * mode.weight(p, f.npml) * s * dt / eps0).exp())
                .collect();
            // (na, nb, nc): the shell axis first, then the two
            // transverse axes in (i, j, k) order — as damp_component.
            let (na, nb, nc) = match f.axis {
                0 => (ni, nj, nk),
                1 => (nj, ni, nk),
                _ => (nk, ni, nj),
            };
            for a in 0..na {
                let p = if f.lo {
                    if a < f.npml {
                        a
                    } else {
                        continue;
                    }
                } else if a + f.npml >= na {
                    na - 1 - a
                } else {
                    continue;
                };
                let fv = factors[p];
                if fv == 1.0 {
                    continue;
                }
                for c in 0..nc {
                    for b in 0..nb {
                        let (i, j, k) = match f.axis {
                            0 => (a, b, c),
                            1 => (b, a, c),
                            _ => (b, c, a),
                        };
                        // Z-mask: the cell's own k index (for a
                        // z-face that is the depth coordinate a itself,
                        // which lies in the PML caps, outside the band).
                        // ZLow is one-sided: no lower edge.
                        if mode.uses_band() {
                            if let Some((k0, k1)) = band {
                                if (mode != DampMode::ZLow && k < k0) || k > k1 {
                                    continue;
                                }
                            }
                        }
                        fac[(k * nj + j) * ni + i] *= fv;
                    }
                }
            }
        }
        out.extend_from_slice(&fac);
    }
    Some(out)
}

fn bentry<'a>(binding: u32, buf: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buf.as_entire_binding(),
    }
}

impl GpuFdtd {
    /// Create a GPU solver mirroring `sim`'s initial state.
    /// `total_steps` sizes the on-device V/I record buffer.
    /// Returns `None` if no GPU adapter is available.
    pub async fn try_new(sim: &Fdtd, total_steps: usize) -> Option<GpuFdtd> {
        // Phase 3a is CPU-only: the GPU kernels implement the
        // correction form, so running one under CPML_FORM=ade
        // would silently compute the wrong operator.
        assert!(
            !sim.cpml.ade_enabled(),
            "CPML_FORM=ade is not supported by the GPU backend (phase 3a is CPU-only)"
        );
        let g = &sim.grid;
        let (nx, ny, nz) = (g.nx, g.ny, g.nz);
        let dt = sim.dt;
        let mu0 = 4.0e-7 * std::f32::consts::PI;

        // ---- adapter / device ----
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await?;
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("fdtd-gpu"),
                    required_features: wgpu::Features::empty(),
                    // Adapter limits, not wgpu defaults: the single bind
                    // group carries ~20 storage buffers (wgpu's default
                    // limit is 8/stage). Native Vulkan (ANV) allows far
                    // more. A future browser build will need the layout
                    // split across bind groups to fit WebGPU's floor.
                    required_limits: adapter.limits(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .ok()?;
        // Surface driver/device errors loudly: a silently dropped
        // submission otherwise looks like plausible-but-zero physics.
        device.on_uncaptured_error(Box::new(|e| {
            eprintln!("WGPU UNCAPTURED ERROR: {e:?}");
        }));

        // ---- params ----
        let feed = &sim.feed;
        let (v0, t0, tau) = sim.source.params();
        let mut params = GpuParams {
            nx: nx as u32,
            ny: ny as u32,
            nz: nz as u32,
            hard_src: sim.hard_source as u32,
            // Vestigial scalars (no WGSL kernel reads p.dx/p.dy/p.idx/
            // p.idy any more — the graded arrays dxc/dyc/idxc/idyc carry
            // them); set to the first cell's size so a uniform mesh is
            // exactly the old values.
            dx: g.dxc[0],
            dy: g.dyc[0],
            // p.dz/p.idz are vestigial (no WGSL kernel reads them after
            // the graded-mesh change — derivatives use the dzc/idzc/idzn
            // buffers); dzc[0] keeps the uniform value identical to g.dz.
            dz: g.dzc[0],
            dt,
            ch: dt / mu0,
            idx: 1.0 / g.dxc[0],
            idy: 1.0 / g.dyc[0],
            idz: 1.0 / g.dzc[0],
            rs: sim.rsource.rs,
            src_ez_idx: g.ez_idx(feed.src_i, feed.src_j, feed.src_k) as u32,
            has_wire: 0,
            port_span: sim.port_span.max(1) as u32,
            // Tight-loop faces of the source Ez cell (update_e pairing):
            // Hx(sj−1)/Hx(sj), Hy(si−1)/Hy(si). Feeds are interior
            // (si, sj ≥ 1) in every fixture; the CPU loop guards edges.
            tl_hx_bot: g.hx_idx(feed.src_i, feed.src_j - 1, feed.src_k) as u32,
            tl_hx_top: g.hx_idx(feed.src_i, feed.src_j, feed.src_k) as u32,
            tl_hy_lft: g.hy_idx(feed.src_i - 1, feed.src_j, feed.src_k) as u32,
            tl_hy_rgt: g.hy_idx(feed.src_i, feed.src_j, feed.src_k) as u32,
            wire_ez_base: 0,
            wire_ez_stride: (nx * ny) as u32,
            wire_nseg: 0,
            wire_nnodes: 0,
            wire_top_pec: 0,
            wire_dt_over_l: 0.0,
            wire_cap: 1.0,
            wire_deposit: 0.0,
            src_v0: v0,
            src_t0: t0,
            src_tau: tau,
            wire_feed: 0,
        };
        let mut wire_init: Vec<f32> = vec![0.0; 4];
        let (mut wire_nseg, mut wire_nnodes) = (0usize, 0usize);
        if let Some(tw) = &sim.thin_wire {
            params.has_wire = 1;
            params.wire_feed = tw.feed_rs.is_some() as u32;
            params.wire_ez_base = g.ez_idx(tw.i0, tw.j0, tw.k_lo) as u32;
            params.wire_nseg = tw.n_segments as u32;
            params.wire_nnodes = tw.n_nodes as u32;
            params.wire_top_pec = tw.top_pec as u32;
            params.wire_dt_over_l = dt / tw.seg_inductance;
            params.wire_cap = tw.node_capacitance;
            params.wire_deposit = dt / (EPS0 * g.dxc[0] * g.dyc[0]);
            wire_init = tw
                .currents
                .iter()
                .chain(tw.charges.iter())
                .copied()
                .collect();
            wire_nseg = tw.n_segments;
            wire_nnodes = tw.n_nodes;
        }

        // ---- CPML packing ----
        let faces_data: Vec<PmlFaceData> = sim.cpml.snapshot();
        let mut coeff: Vec<f32> = Vec::new();
        let mut psi: Vec<f32> = Vec::new();
        let mut face_slots: Vec<u8> = vec![0u8; (FACE_SLOT_BYTES as usize) * faces_data.len()];
        let mut faces: Vec<FaceDispatch> = Vec::new();
        for (fi, f) in faces_data.iter().enumerate() {
            let coeff_base = coeff.len() as u32;
            coeff.extend_from_slice(&f.b_e);
            coeff.extend_from_slice(&f.a_e);
            coeff.extend_from_slice(&f.b_h);
            coeff.extend_from_slice(&f.a_h);
            coeff.extend_from_slice(&f.kinv);
            let psi_base = psi.len() as u32;
            psi.extend_from_slice(&f.psi_a);
            psi.extend_from_slice(&f.psi_b);
            psi.extend_from_slice(&f.psi_c);
            psi.extend_from_slice(&f.psi_d);
            let words: [u32; 8] = [
                f.axis as u32,
                f.lo as u32,
                f.npml as u32,
                f.n1 as u32,
                f.n2 as u32,
                psi_base,
                coeff_base,
                0,
            ];
            let slot = &mut face_slots[fi * FACE_SLOT_BYTES as usize..][..32];
            slot.copy_from_slice(bytemuck::cast_slice(&words));
            faces.push(FaceDispatch {
                axis: f.axis,
                disp: wg3(f.n2 as u32, f.n1 as u32, f.npml as u32),
            });
        }

        // ---- buffers ----
        use wgpu::util::DeviceExt;
        let rw = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let ro = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let field = |label: &str, data: &[f32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: rw,
            })
        };
        let matb = |label: &str, data: &[f32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: ro,
            })
        };
        let pec32 = |v: &[u8]| -> Vec<u32> { v.iter().map(|&x| x as u32).collect() };

        let field_bufs = [
            field("ex", &g.ex),
            field("ey", &g.ey),
            field("ez", &g.ez),
            field("hx", &g.hx),
            field("hy", &g.hy),
            field("hz", &g.hz),
        ];
        let ca_x = matb("ca_x", &sim.mat.ca_x);
        let ca_y = matb("ca_y", &sim.mat.ca_y);
        let ca_z = matb("ca_z", &sim.mat.ca_z);
        let cb_x = matb("cb_x", &sim.mat.cb_x);
        let cb_y = matb("cb_y", &sim.mat.cb_y);
        let cb_z = matb("cb_z", &sim.mat.cb_z);
        let pec_x = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pec_x"),
            contents: bytemuck::cast_slice(&pec32(&sim.mat.pec_x)),
            usage: ro,
        });
        let pec_y = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pec_y"),
            contents: bytemuck::cast_slice(&pec32(&sim.mat.pec_y)),
            usage: ro,
        });
        let pec_z = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pec_z"),
            contents: bytemuck::cast_slice(&pec32(&sim.mat.pec_z)),
            usage: ro,
        });
        // Graded z-mesh buffers (bindings 29/30/31). Small (nz+1 ≤ ~500
        // words); created unconditionally so every pipeline layout that
        // references them stays valid for uniform and graded meshes.
        let dzc_buf = matb("dzc", &g.dzc);
        let idzc_buf = matb("idzc", &g.idzc);
        let idzn_buf = matb("idzn", &g.idzn);
        // Graded x/y-mesh buffers (bindings 32/33/34 = dxc/idxc/idxn,
        // 35/36/37 = dyc/idyc/idyn). Small (nx+1 / ny+1 ≤ ~300 words);
        // created unconditionally for the same reason.
        let dxc_buf = matb("dxc", &g.dxc);
        let idxc_buf = matb("idxc", &g.idxc);
        let idxn_buf = matb("idxn", &g.idxn);
        let dyc_buf = matb("dyc", &g.dyc);
        let idyc_buf = matb("idyc", &g.idyc);
        let idyn_buf = matb("idyn", &g.idyn);
        // Port-field probe indices (binding 38, round 8): 12 u32 zeros
        // here — the native runner never enables the probe (state[2]
        // stays 0, record stays 4-wide), but the buffer must exist so
        // the shared bind-group layout stays valid now that SHADER_MISC
        // declares the binding. The bench page writes real indices.
        let probe_idx_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("probe_idx"),
            contents: bytemuck::cast_slice(&[0u32; 12]),
            usage: ro,
        });
        // 2-D field-map indices (bindings 39/40/41, round 9): 90/108/18
        // u32 zeros here — the native runner never enables the map
        // (state[2] stays 0, record stays 4-wide), but the buffers must
        // exist so the shared bind-group layout stays valid now that
        // SHADER_MISC declares the bindings. The bench page writes
        // real indices.
        let fmap_ez_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fmap_ez"),
            contents: bytemuck::cast_slice(&[0u32; 90]),
            usage: ro,
        });
        let fmap_hy_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fmap_hy"),
            contents: bytemuck::cast_slice(&[0u32; 108]),
            usage: ro,
        });
        let fmap_hx_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fmap_hx"),
            contents: bytemuck::cast_slice(&[0u32; 18]),
            usage: ro,
        });
        // Tangential damping factors (binding 28); a 1-word dummy
        // keeps the shared bind group valid when R = 0 (no damp
        // pipelines are created then, so it is never read).
        let damp_mode = DampMode::from_env();
        // Slab band for the banded modes, derived from the Ex PEC
        // sheets: in the Snyder geometry the ground sheet (k_ground)
        // and the patch (k_patch) are the only Ex PEC layers, so the
        // band is their k-extent widened by 2 cells on each side —
        // the slab layer the CPML guided mode lives in. (Mirrors the
        // bench builder's [kGround−2, kPatch+2] from its geometry
        // values.) None if no Ex PEC layer exists (banded modes then
        // degrade to their unbanded form).
        let damp_band = if damp_mode.uses_band() {
            let layer_len = (nx + 1) * ny;
            let mut klo: Option<usize> = None;
            let mut khi = 0usize;
            for k in 0..nz {
                if sim.mat.pec_x[k * layer_len..(k + 1) * layer_len]
                    .iter()
                    .any(|&v| v != 0)
                {
                    if klo.is_none() {
                        klo = Some(k);
                    }
                    khi = k;
                }
            }
            klo.map(|lo| (lo.saturating_sub(2), khi + 2))
        } else {
            None
        };
        let damp_factors = damp_factor_buffer(
            &faces_data,
            nx,
            ny,
            nz,
            dt,
            sim.cpml.tangential_ratio(),
            damp_mode,
            damp_band,
        );
        let damp_fac_buf = match &damp_factors {
            Some(v) => matb("damp_fac", v),
            None => device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("damp_fac_dummy"),
                contents: bytemuck::cast_slice(&[0.0f32]),
                usage: ro,
            }),
        };
        let coeff_buf = matb("cpml_coeff", &coeff);
        let psi_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cpml_psi"),
            contents: bytemuck::cast_slice(&psi),
            usage: rw,
        });
        let wire_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wire"),
            contents: bytemuck::cast_slice(&wire_init),
            usage: rw,
        });
        let state_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("state"),
            contents: bytemuck::cast_slice(&[0u32, 0u32, 0u32, 0u32]),
            usage: rw,
        });
        let record_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("record"),
            contents: bytemuck::cast_slice(&vec![0.0f32; 4 * total_steps.max(1)]),
            usage: rw,
        });
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let face_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("face_uniforms"),
            contents: &face_slots,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        // ---- bind group (one explicit layout shared by all pipelines) ----
        let uni = |dynamic: bool| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        };
        let stor = |read_only: bool| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let vis = wgpu::ShaderStages::COMPUTE;
        let entry = |binding: u32, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty,
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fdtd-bgl"),
            entries: &[
                entry(0, uni(false)),
                entry(1, uni(true)),
                entry(2, stor(false)),
                entry(3, stor(false)),
                entry(4, stor(false)),
                entry(5, stor(false)),
                entry(6, stor(false)),
                entry(7, stor(false)),
                entry(8, stor(true)),
                entry(9, stor(true)),
                entry(10, stor(true)),
                entry(11, stor(true)),
                entry(12, stor(true)),
                entry(13, stor(true)),
                entry(14, stor(true)),
                entry(15, stor(true)),
                entry(16, stor(true)),
                entry(17, stor(true)),
                entry(18, stor(false)),
                entry(19, stor(false)),
                entry(20, stor(false)),
                entry(21, stor(false)),
                entry(28, stor(true)),
                entry(29, stor(true)),
                entry(30, stor(true)),
                entry(31, stor(true)),
                entry(32, stor(true)),
                entry(33, stor(true)),
                entry(34, stor(true)),
                entry(35, stor(true)),
                entry(36, stor(true)),
                entry(37, stor(true)),
                entry(38, stor(true)),
                entry(39, stor(true)),
                entry(40, stor(true)),
                entry(41, stor(true)),
            ],
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fdtd-bg"),
            layout: &bgl,
            entries: &[
                bentry(0, &params_buf),
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &face_buf,
                        offset: 0,
                        // One FaceU slot (2 x vec4u); the dynamic offset
                        // selects among the 256-byte-strided face slots.
                        size: std::num::NonZeroU64::new(32),
                    }),
                },
                bentry(2, &field_bufs[0]),
                bentry(3, &field_bufs[1]),
                bentry(4, &field_bufs[2]),
                bentry(5, &field_bufs[3]),
                bentry(6, &field_bufs[4]),
                bentry(7, &field_bufs[5]),
                bentry(8, &ca_x),
                bentry(9, &ca_y),
                bentry(10, &ca_z),
                bentry(11, &cb_x),
                bentry(12, &cb_y),
                bentry(13, &cb_z),
                bentry(14, &pec_x),
                bentry(15, &pec_y),
                bentry(16, &pec_z),
                bentry(17, &coeff_buf),
                bentry(18, &psi_buf),
                bentry(19, &wire_buf),
                bentry(20, &state_buf),
                bentry(21, &record_buf),
                bentry(28, &damp_fac_buf),
                bentry(29, &dzc_buf),
                bentry(30, &idzc_buf),
                bentry(31, &idzn_buf),
                bentry(32, &dxc_buf),
                bentry(33, &idxc_buf),
                bentry(34, &idxn_buf),
                bentry(35, &dyc_buf),
                bentry(36, &idyc_buf),
                bentry(37, &idyn_buf),
                bentry(38, &probe_idx_buf),
                bentry(39, &fmap_ez_buf),
                bentry(40, &fmap_hy_buf),
                bentry(41, &fmap_hx_buf),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fdtd-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        // ---- pipelines ----
        let mk = |src: &str, entry_point: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry_point),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipe_hx = mk(SHADER_H, "update_hx");
        let pipe_hy = mk(SHADER_H, "update_hy");
        let pipe_hz = mk(SHADER_H, "update_hz");
        let pipe_ex = mk(SHADER_E, "update_ex");
        let pipe_ey = mk(SHADER_E, "update_ey");
        let pipe_ez = mk(SHADER_E, "update_ez");
        let pipe_ce = [
            mk(SHADER_CPML, "cpml_e_x"),
            mk(SHADER_CPML, "cpml_e_y"),
            mk(SHADER_CPML, "cpml_e_z"),
        ];
        let pipe_ch = [
            mk(SHADER_CPML, "cpml_h_x"),
            mk(SHADER_CPML, "cpml_h_y"),
            mk(SHADER_CPML, "cpml_h_z"),
        ];
        let pipe_wire_update = mk(SHADER_MISC, "wire_update");
        let pipe_wire_deposit = mk(SHADER_MISC, "wire_deposit");
        let pipe_pec = [
            mk(SHADER_MISC, "pec_ex"),
            mk(SHADER_MISC, "pec_ey"),
            mk(SHADER_MISC, "pec_ez"),
        ];
        let pipe_source = mk(SHADER_MISC, "source_step");
        let pipe_damp = damp_factors.as_ref().map(|_| {
            [
                mk(SHADER_DAMP, "damp_ex"),
                mk(SHADER_DAMP, "damp_ey"),
                mk(SHADER_DAMP, "damp_ez"),
                mk(SHADER_DAMP, "damp_hx"),
                mk(SHADER_DAMP, "damp_hy"),
                mk(SHADER_DAMP, "damp_hz"),
            ]
        });

        Some(GpuFdtd {
            device,
            queue,
            adapter_name,
            bg,
            pipe_hx,
            pipe_hy,
            pipe_hz,
            pipe_ex,
            pipe_ey,
            pipe_ez,
            pipe_ce,
            pipe_ch,
            pipe_wire_update,
            pipe_wire_deposit,
            pipe_pec,
            pipe_source,
            pipe_damp,
            faces,
            dims_e: [
                wg3(nx as u32 + 1, ny as u32, nz as u32),
                wg3(nx as u32, ny as u32 + 1, nz as u32),
                wg3(nx as u32, ny as u32, nz as u32 + 1),
            ],
            dims_h: [
                wg3(nx as u32, ny as u32 + 1, nz as u32 + 1),
                wg3(nx as u32 + 1, ny as u32, nz as u32 + 1),
                wg3(nx as u32 + 1, ny as u32 + 1, nz as u32),
            ],
            e_sizes: [
                g.ex.len() as u32,
                g.ey.len() as u32,
                g.ez.len() as u32,
            ],
            h_sizes: [
                g.hx.len() as u32,
                g.hy.len() as u32,
                g.hz.len() as u32,
            ],
            field_bufs,
            record_buf,
            wire_buf,
            wire_nseg,
            wire_nnodes,
            total_steps,
            step: 0,
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn steps_done(&self) -> usize {
        self.step
    }

    /// Run `n_steps` (must not exceed the `total_steps` given at creation).
    /// Submits in chunks of 64 steps; blocks until the GPU finishes.
    pub fn run(&mut self, n_steps: usize) {
        assert!(
            self.step + n_steps <= self.total_steps,
            "GpuFdtd: run beyond the record buffer capacity"
        );
        // Steps per submission; overridable for debugging (GPU_CHUNK).
        let chunk_max: usize = std::env::var("GPU_CHUNK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64)
            .max(1);
        let mut done = 0;
        while done < n_steps {
            let chunk = (n_steps - done).min(chunk_max);
            let mut enc = self.device.create_command_encoder(
                &wgpu::CommandEncoderDescriptor {
                    label: Some("fdtd-chunk"),
                },
            );
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                for _ in 0..chunk {
                    // H update
                    pass.set_pipeline(&self.pipe_hx);
                    pass.set_bind_group(0, &self.bg, &[0]);
                    pass.dispatch_workgroups(self.dims_h[0].0, self.dims_h[0].1, self.dims_h[0].2);
                    pass.set_pipeline(&self.pipe_hy);
                    pass.set_bind_group(0, &self.bg, &[0]);
                    pass.dispatch_workgroups(self.dims_h[1].0, self.dims_h[1].1, self.dims_h[1].2);
                    pass.set_pipeline(&self.pipe_hz);
                    pass.set_bind_group(0, &self.bg, &[0]);
                    pass.dispatch_workgroups(self.dims_h[2].0, self.dims_h[2].1, self.dims_h[2].2);
                    // CPML-H, CPU face order (xlo,xhi,ylo,yhi,zlo,zhi)
                    for (fi, f) in self.faces.iter().enumerate() {
                        pass.set_pipeline(&self.pipe_ch[f.axis as usize]);
                        pass.set_bind_group(0, &self.bg, &[(fi as u64 * FACE_SLOT_BYTES) as u32]);
                        pass.dispatch_workgroups(f.disp.0, f.disp.1, f.disp.2);
                    }
                    // wire current advance (E^n still current)
                    pass.set_pipeline(&self.pipe_wire_update);
                    pass.set_bind_group(0, &self.bg, &[0]);
                    pass.dispatch_workgroups(1, 1, 1);
                    // E update
                    pass.set_pipeline(&self.pipe_ex);
                    pass.set_bind_group(0, &self.bg, &[0]);
                    pass.dispatch_workgroups(self.dims_e[0].0, self.dims_e[0].1, self.dims_e[0].2);
                    pass.set_pipeline(&self.pipe_ey);
                    pass.set_bind_group(0, &self.bg, &[0]);
                    pass.dispatch_workgroups(self.dims_e[1].0, self.dims_e[1].1, self.dims_e[1].2);
                    pass.set_pipeline(&self.pipe_ez);
                    pass.set_bind_group(0, &self.bg, &[0]);
                    pass.dispatch_workgroups(self.dims_e[2].0, self.dims_e[2].1, self.dims_e[2].2);
                    // CPML-E, same face order
                    for (fi, f) in self.faces.iter().enumerate() {
                        pass.set_pipeline(&self.pipe_ce[f.axis as usize]);
                        pass.set_bind_group(0, &self.bg, &[(fi as u64 * FACE_SLOT_BYTES) as u32]);
                        pass.dispatch_workgroups(f.disp.0, f.disp.1, f.disp.2);
                    }
                    // Tangential damping (CPML mode-2 fix), CPU
                    // position: right after CPML-E, before the wire
                    // deposit. Absent entirely when R = 0.
                    if let Some(pd) = &self.pipe_damp {
                        for c in 0..3 {
                            pass.set_pipeline(&pd[c]);
                            pass.set_bind_group(0, &self.bg, &[0]);
                            pass.dispatch_workgroups(
                                self.dims_e[c].0,
                                self.dims_e[c].1,
                                self.dims_e[c].2,
                            );
                        }
                        for c in 0..3 {
                            pass.set_pipeline(&pd[3 + c]);
                            pass.set_bind_group(0, &self.bg, &[0]);
                            pass.dispatch_workgroups(
                                self.dims_h[c].0,
                                self.dims_h[c].1,
                                self.dims_h[c].2,
                            );
                        }
                    }
                    // wire deposit, PEC, source + probe
                    pass.set_pipeline(&self.pipe_wire_deposit);
                    pass.set_bind_group(0, &self.bg, &[0]);
                    pass.dispatch_workgroups(1, 1, 1);
                    for c in 0..3 {
                        pass.set_pipeline(&self.pipe_pec[c]);
                        pass.set_bind_group(0, &self.bg, &[0]);
                        pass.dispatch_workgroups(wg(self.e_sizes[c]), 1, 1);
                    }
                    pass.set_pipeline(&self.pipe_source);
                    pass.set_bind_group(0, &self.bg, &[0]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
            self.queue.submit(Some(enc.finish()));
            self.device.poll(wgpu::Maintain::Wait);
            self.step += chunk;
            done += chunk;
        }
    }

    async fn download_f32(&self, buf: &wgpu::Buffer, count: usize) -> Vec<f32> {
        let bytes = (count * 4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor { label: None },
        );
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let _ = rx.recv();
        let data = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        out
    }

    /// All six field arrays in order (ex, ey, ez, hx, hy, hz).
    pub async fn download_fields(&self) -> [Vec<f32>; 6] {
        let mut out: [Vec<f32>; 6] = Default::default();
        for c in 0..6 {
            let count = if c < 3 {
                self.e_sizes[c] as usize
            } else {
                self.h_sizes[c - 3] as usize
            };
            out[c] = self.download_f32(&self.field_bufs[c], count).await;
        }
        out
    }

    /// (V, I, I_loop, V_field) time series for the steps run so far.
    /// I_loop is the Ampere-loop current around the impressed-source
    /// cell (experiment 3); it is 0 on the wire path. The primary
    /// (V, I) pair is the delivered Norton current, unchanged.
    pub async fn download_probe(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let raw = self.download_f32(&self.record_buf, 4 * self.step.max(1)).await;
        let mut v = Vec::with_capacity(self.step);
        let mut i = Vec::with_capacity(self.step);
        let mut i_loop = Vec::with_capacity(self.step);
        let mut v_field = Vec::with_capacity(self.step);
        for s in 0..self.step {
            v.push(raw[4 * s]);
            i.push(raw[4 * s + 1]);
            i_loop.push(raw[4 * s + 2]);
            v_field.push(raw[4 * s + 3]);
        }
        (v, i, i_loop, v_field)
    }

    /// (currents, charges) of the thin wire, if present.
    pub async fn download_wire(&self) -> Option<(Vec<f32>, Vec<f32>)> {
        if self.wire_nseg == 0 {
            return None;
        }
        let raw = self
            .download_f32(&self.wire_buf, self.wire_nseg + self.wire_nnodes)
            .await;
        Some((
            raw[..self.wire_nseg].to_vec(),
            raw[self.wire_nseg..].to_vec(),
        ))
    }
}
