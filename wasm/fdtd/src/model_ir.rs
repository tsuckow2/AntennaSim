//! General geometry derivation: parametric-builder ModelIR → FDTD
//! session parts (slice 5 of the FDTD-in-UI scope).
//!
//! The ModelIR is the same JSON the FEM path consumes
//! (`frontend/src/dsl/model-ir.ts`): axis-aligned boxes, rectangular
//! sheets, lumped/coax ports, materials, an airbox boundary. This
//! module derives a graded Yee grid, voxelizes the entities into
//! material coefficients / PEC masks, and places the single driven
//! port. Anything the FDTD solver cannot represent is a loud error,
//! never a silent approximation:
//!
//! - `mu_r != 1` (the solver is mu0-only),
//! - non-axis-aligned sheet normals,
//! - more than one port (single-port Norton source),
//! - lumped ports that are not vertical (the feed is an Ez column;
//!   the dipole example's horizontal gap port is rejected),
//! - unknown materials, empty geometry, oversized grids.
//!
//! Mesh derivation (the scientific risk called out in the scope):
//! entity faces and port coordinates become required mesh planes;
//! between planes inside the model bounds cells are ~`d_fine`;
//! outside, cells grade geometrically (ratio ≤ 1.5, the same
//! `graded_run_exact` the patch meshes use) out to `d_coarse`, then
//! stay coarse through the CPML. Default `d_fine` resolves the
//! dielectric wavelength, the smallest conductor sheet, and the
//! thinnest dielectric layer; `d_fine` in z also resolves the port
//! gap. A user `cell_size_m` overrides the fine target on all axes.
//! The airbox padding is capped at λ_stop/6 — FEM airboxes are far
//! larger than an FDTD domain needs, and the CPML absorbs the rest.
//!
//! Voxelization is dual-cell overlap blending: each E sample's dual
//! cell is overlapped with every entity in authoring order (later
//! entities replace the overlapped fraction, so a probe box carved
//! into a substrate wins). Dielectrics blend eps/sigma by overlap
//! fraction; conductors (sigma ≥ 1e4 S/m) become PEC where they
//! cover at least half the dual cell. Sheets and conductor boxes
//! thinner than the local cell are expanded to one cell on the
//! negative-normal side of their top face, so a 35 µm copper box
//! still lands as a PEC sheet instead of vanishing between samples.
//!
//! Horizontal conductor sheets land on Ex/Ey cell centres: when the
//! fine z region is bounded by horizontal sheets (the patch stack:
//! ground at the bottom, patch at the top), d_z is snapped so the
//! sheet span is an integer number of cells and the fine segment is
//! shifted half a cell, putting both sheets on sample planes
//! instead of half a cell inside the substrate (embedded sheets
//! depressed parametric Snyder f0 by ~35 MHz, measured 2026-12-28).
//! Dielectric blending is harmonic in the two directions transverse
//! to each E component and arithmetic along its edge — the same
//! blend-mode-2 rule the production patch voxelization uses — so a
//! sample straddling a dielectric interface sees the series
//! combination, not the arithmetic mean.
//!
//! Ports: a vertical lumped port drives the Ez column between its
//! terminals (`port_span` cells, Norton source, Rs = port
//! impedance). A coax port drives a single gap cell in a
//! dielectric column just above the ground plane, with the pin
//! PEC above the gap up to `pin_top_z_m` — the production patch
//! feed topology (gap above the volumetric ground, post above the
//! gap). The coax section below the ground plane is not modeled:
//! an open stub below the source would sit in parallel with the
//! antenna. The terminal plane is at the ground plane, close to
//! the FEM wave port's reference plane just below it.

use serde::Deserialize;
use std::collections::HashMap;

use crate::geometry::{graded_run_exact, uniform_run_exact};
use crate::grid::YeeGrid;
use crate::material::Materials;
use crate::source::Feed;

const C0: f64 = 299_792_458.0;
const EPS0: f64 = 8.854_187_817e-12;
/// Conductivity at/above which a material is treated as PEC.
const PEC_SIGMA: f64 = 1.0e4;
/// Hard grid cap: beyond this the WASM/GPU buffers get unreasonable;
/// the error tells the user to raise `cell_size_m`.
const MAX_CELLS: u64 = 16_000_000;

// Coax defaults, mirroring model-ir.ts.
const DEFAULT_COAX_LENGTH_M: f64 = 0.006;
const DEFAULT_COAX_PIN_HALF_M: f64 = 0.00065;
const DEFAULT_COAX_DIEL_HALF_M: f64 = 0.0022;
const DEFAULT_COAX_FRAME_HALF_M: f64 = 0.0032;
const DEFAULT_COAX_CONDUCTOR: &str = "copper";
const DEFAULT_COAX_DIELECTRIC: &str = "ptfe";

#[derive(Clone, Debug, Deserialize)]
pub struct MaterialDef {
    pub name: String,
    pub epsilon_r: f64,
    pub mu_r: f64,
    #[serde(default)]
    pub conductivity_s_m: Option<f64>,
    #[serde(default)]
    pub loss_tangent: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct EntityDef {
    pub id: String,
    pub kind: String,
    pub center: [f64; 3],
    /// Box: [x, y, z]; sheetRect: [u, v] in-plane extents.
    pub size: Vec<f64>,
    #[serde(default)]
    pub normal: Option<[f64; 3]>,
    pub material: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PortDef {
    pub id: String,
    pub kind: String,
    pub impedance_ohms: f64,
    #[serde(default)]
    pub positive: Option<[f64; 3]>,
    #[serde(default)]
    pub negative: Option<[f64; 3]>,
    #[serde(default)]
    pub center: Option<[f64; 2]>,
    #[serde(default)]
    pub ground_z_m: Option<f64>,
    #[serde(default)]
    pub pin_top_z_m: Option<f64>,
    #[serde(default)]
    pub length_m: Option<f64>,
    #[serde(default)]
    pub pin_half_width_m: Option<f64>,
    #[serde(default)]
    pub dielectric_half_width_m: Option<f64>,
    #[serde(default)]
    pub frame_half_width_m: Option<f64>,
    #[serde(default)]
    pub conductor_material: Option<String>,
    #[serde(default)]
    pub dielectric_material: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BoundaryDef {
    pub kind: String,
    pub padding_m: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ModelIr {
    pub materials: Vec<MaterialDef>,
    pub entities: Vec<EntityDef>,
    pub ports: Vec<PortDef>,
    #[serde(default)]
    pub boundaries: Vec<BoundaryDef>,
}

/// Derived session parts, ready for `Fdtd::new`.
pub struct Derived {
    pub grid: YeeGrid,
    pub mat: Materials,
    pub feed: Feed,
    pub port_span: usize,
    pub rs: f64,
    pub dt: f32,
}

#[derive(Clone, Copy)]
struct MatProps {
    eps_r: f64,
    sigma: f64,
    conductor: bool,
}

#[derive(Clone, Copy)]
enum Shape {
    Box {
        min: [f64; 3],
        max: [f64; 3],
        mat: usize,
    },
    Sheet {
        axis: usize,
        plane: f64,
        rect_min: [f64; 3],
        rect_max: [f64; 3],
        mat: usize,
    },
}

impl Shape {
    fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        match *self {
            Shape::Box { min, max, .. } => (min, max),
            Shape::Sheet {
                axis,
                plane,
                rect_min,
                rect_max,
                ..
            } => {
                let (mut lo, mut hi) = (rect_min, rect_max);
                lo[axis] = plane;
                hi[axis] = plane;
                (lo, hi)
            }
        }
    }
    fn mat(&self) -> usize {
        match *self {
            Shape::Box { mat, .. } | Shape::Sheet { mat, .. } => mat,
        }
    }
}

/// Derive grid/materials/feed for `model`. `f_centre_hz` evaluates
/// loss-tangent conductivity; `f_stop_hz` sizes the mesh/padding.
pub fn derive(
    model: &ModelIr,
    port_id: Option<&str>,
    cell_size_m: Option<f64>,
    f_centre_hz: f64,
    f_stop_hz: f64,
    cfl: f64,
    max_cells: Option<u64>,
) -> Result<Derived, String> {
    // --- materials ---
    if model.materials.is_empty() {
        return Err("model_ir: no materials".into());
    }
    let mut mat_index: HashMap<&str, usize> = HashMap::new();
    let mut mats: Vec<MatProps> = Vec::new();
    for m in &model.materials {
        if mat_index.contains_key(m.name.as_str()) {
            return Err(format!("model_ir: duplicate material {:?}", m.name));
        }
        if !m.epsilon_r.is_finite() || m.epsilon_r < 1.0 {
            return Err(format!(
                "model_ir: material {:?} epsilon_r must be finite and >= 1",
                m.name
            ));
        }
        if !m.mu_r.is_finite() || (m.mu_r - 1.0).abs() > 1e-9 {
            return Err(format!(
                "model_ir: material {:?} has mu_r {} — FDTD solver is mu0-only",
                m.name, m.mu_r
            ));
        }
        let cond = m.conductivity_s_m.unwrap_or(0.0);
        let tand = m.loss_tangent.unwrap_or(0.0);
        if !cond.is_finite() || cond < 0.0 || !tand.is_finite() || tand < 0.0 {
            return Err(format!(
                "model_ir: material {:?} conductivity/loss_tangent must be finite and >= 0",
                m.name
            ));
        }
        let sigma = cond + 2.0 * std::f64::consts::PI * f_centre_hz * EPS0 * m.epsilon_r * tand;
        mat_index.insert(m.name.as_str(), mats.len());
        mats.push(MatProps {
            eps_r: m.epsilon_r,
            sigma,
            conductor: cond >= PEC_SIGMA,
        });
    }
    let lookup = |name: &str| -> Result<usize, String> {
        mat_index
            .get(name)
            .copied()
            .ok_or_else(|| format!("model_ir: unknown material {name:?}"))
    };

    // --- port selection (single-port solver) ---
    if model.ports.is_empty() {
        return Err("model_ir: no ports — FDTD needs exactly one driven port".into());
    }
    if model.ports.len() > 1 {
        let ids: Vec<&str> = model.ports.iter().map(|p| p.id.as_str()).collect();
        return Err(format!(
            "model_ir: {} ports ({}) — FDTD drives a single port; remove or merge the others",
            model.ports.len(),
            ids.join(", ")
        ));
    }
    let port = &model.ports[0];
    if let Some(id) = port_id {
        if id != port.id {
            return Err(format!(
                "model_ir: port_id {id:?} does not match the model's port {:?}",
                port.id
            ));
        }
    }
    if !port.impedance_ohms.is_finite() || port.impedance_ohms <= 0.0 {
        return Err("model_ir: port impedance_ohms must be finite and > 0".into());
    }

    // --- entities → shapes ---
    if model.entities.is_empty() {
        return Err("model_ir: no geometry entities".into());
    }
    let mut shapes: Vec<Shape> = Vec::new();
    for e in &model.entities {
        let mat = lookup(&e.material)?;
        if e.center.iter().any(|v| !v.is_finite()) {
            return Err(format!("model_ir: entity {:?} centre must be finite", e.id));
        }
        match e.kind.as_str() {
            "box" => {
                if e.size.len() != 3 || e.size.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                    return Err(format!(
                        "model_ir: box {:?} size must be three positive values",
                        e.id
                    ));
                }
                let mut min = [0.0; 3];
                let mut max = [0.0; 3];
                for a in 0..3 {
                    min[a] = e.center[a] - e.size[a] / 2.0;
                    max[a] = e.center[a] + e.size[a] / 2.0;
                }
                shapes.push(Shape::Box { min, max, mat });
            }
            "sheetRect" => {
                if e.size.len() != 2 || e.size.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                    return Err(format!(
                        "model_ir: sheetRect {:?} size must be two positive values",
                        e.id
                    ));
                }
                let n = e
                    .normal
                    .ok_or_else(|| format!("model_ir: sheetRect {:?} has no normal", e.id))?;
                let (axis, _sign) = axis_aligned(n).ok_or_else(|| {
                    format!(
                        "model_ir: sheetRect {:?} normal {n:?} is not axis-aligned — \
                         FDTD voxelization supports axis-aligned sheets only",
                        e.id
                    )
                })?;
                // In-plane axes in order, matching ModelIRPreview's
                // convention (size[0] along the first non-normal axis).
                let others: Vec<usize> = (0..3).filter(|&a| a != axis).collect();
                let (mut rect_min, mut rect_max) = (e.center, e.center);
                for (idx, &a) in others.iter().enumerate() {
                    rect_min[a] = e.center[a] - e.size[idx] / 2.0;
                    rect_max[a] = e.center[a] + e.size[idx] / 2.0;
                }
                shapes.push(Shape::Sheet {
                    axis,
                    plane: e.center[axis],
                    rect_min,
                    rect_max,
                    mat,
                });
            }
            other => {
                return Err(format!(
                    "model_ir: entity {:?} kind {other:?} is not supported by FDTD",
                    e.id
                ))
            }
        }
    }

    // --- port geometry ---
    enum PortKind {
        Lumped { x: f64, y: f64, z_lo: f64, z_hi: f64 },
        Coax {
            x: f64,
            y: f64,
            ground_z: f64,
            pin_top_z: f64,
            pin_half: f64,
            diel_mat: usize,
        },
    }
    let mut extra_bounds: Vec<([f64; 3], [f64; 3])> = Vec::new();
    let port_kind = match port.kind.as_str() {
        "lumpedPort" => {
            let pos = port
                .positive
                .ok_or("model_ir: lumpedPort missing positive terminal")?;
            let neg = port
                .negative
                .ok_or("model_ir: lumpedPort missing negative terminal")?;
            if pos.iter().chain(neg.iter()).any(|v| !v.is_finite()) {
                return Err("model_ir: lumpedPort terminals must be finite".into());
            }
            extra_bounds.push((pos, pos));
            extra_bounds.push((neg, neg));
            PortKind::Lumped {
                x: pos[0],
                y: pos[1],
                z_lo: neg[2],
                z_hi: pos[2],
            }
        }
        "coaxPort" => {
            let center = port.center.ok_or("model_ir: coaxPort missing center")?;
            let ground_z = port
                .ground_z_m
                .ok_or("model_ir: coaxPort missing ground_z_m")?;
            let pin_top_z = port
                .pin_top_z_m
                .ok_or("model_ir: coaxPort missing pin_top_z_m")?;
            if center.iter().any(|v| !v.is_finite())
                || !ground_z.is_finite()
                || !pin_top_z.is_finite()
                || pin_top_z <= ground_z
            {
                return Err(
                    "model_ir: coaxPort needs finite centre and pin_top_z_m > ground_z_m".into(),
                );
            }
            let length = port.length_m.unwrap_or(DEFAULT_COAX_LENGTH_M);
            let half_pin = port.pin_half_width_m.unwrap_or(DEFAULT_COAX_PIN_HALF_M);
            let half_diel = port
                .dielectric_half_width_m
                .unwrap_or(DEFAULT_COAX_DIEL_HALF_M);
            let half_frame = port
                .frame_half_width_m
                .unwrap_or(DEFAULT_COAX_FRAME_HALF_M);
            if !(0.0 < half_pin && half_pin < half_diel && half_diel < half_frame && length > 0.0)
            {
                return Err(
                    "model_ir: coaxPort requires 0 < pin < dielectric < frame half-widths \
                     and length_m > 0"
                        .into(),
                );
            }
            let cond_mat = lookup(
                port.conductor_material
                    .as_deref()
                    .unwrap_or(DEFAULT_COAX_CONDUCTOR),
            )?;
            let diel_mat = lookup(
                port.dielectric_material
                    .as_deref()
                    .unwrap_or(DEFAULT_COAX_DIELECTRIC),
            )?;
            let _ = length;
            let (cx, cy) = (center[0], center[1]);
            let box_at = |half: f64, z0: f64, z1: f64, mat: usize| Shape::Box {
                min: [cx - half, cy - half, z0],
                max: [cx + half, cy + half, z1],
                mat,
            };
            // Dielectric column through the substrate (carves the
            // feed hole). The pin itself is NOT voxelized as a
            // solid box: tangential PEC inside the pin footprint
            // at gap level encloses the source cell in a PEC tube
            // and the port sees only pin inductance (R~0, X=jwL,
            // no resonance — measured). Placement sets the pin as
            // an Ez PEC column above the gap, like the production
            // post. Frame half-width only bounds the column
            // footprint for mesh planes.
            let _ = cond_mat;
            shapes.push(box_at(half_diel, ground_z, pin_top_z, diel_mat));
            extra_bounds.push((
                [cx - half_frame, cy - half_frame, ground_z],
                [cx + half_frame, cy + half_frame, pin_top_z],
            ));
            extra_bounds.push((
                [cx - half_pin, cy - half_pin, ground_z],
                [cx + half_pin, cy + half_pin, pin_top_z],
            ));
            PortKind::Coax {
                x: cx,
                y: cy,
                ground_z,
                pin_top_z,
                pin_half: half_pin,
                diel_mat,
            }
        }
        other => {
            return Err(format!(
                "model_ir: port kind {other:?} is not supported by FDTD"
            ))
        }
    };

    // Lumped verticality needs the fine cell size first (tolerance);
    // check the gross cases now, refine after sizing.
    if let PortKind::Lumped { z_lo, z_hi, .. } = port_kind {
        let pos = port.positive.unwrap();
        let neg = port.negative.unwrap();
        if (pos[0] - neg[0]).abs() > (z_hi - z_lo).abs()
            || (pos[1] - neg[1]).abs() > (z_hi - z_lo).abs()
        {
            return Err(format!(
                "model_ir: lumpedPort terminals ({}, {}) → ({}, {}) are not vertical — \
                 FDTD feed is a vertical Ez column (horizontal gap ports are not supported)",
                neg[0], neg[1], pos[0], pos[1]
            ));
        }
        if z_hi <= z_lo {
            return Err(
                "model_ir: lumpedPort positive terminal must be above the negative \
                 (vertical Ez-column feed)"
                    .into(),
            );
        }
    }

    // --- bounds ---
    let mut bounds_lo = [f64::INFINITY; 3];
    let mut bounds_hi = [f64::NEG_INFINITY; 3];
    for shape in &shapes {
        let (lo, hi) = shape.bounds();
        for a in 0..3 {
            bounds_lo[a] = bounds_lo[a].min(lo[a]);
            bounds_hi[a] = bounds_hi[a].max(hi[a]);
        }
    }
    for (lo, hi) in &extra_bounds {
        for a in 0..3 {
            bounds_lo[a] = bounds_lo[a].min(lo[a]);
            bounds_hi[a] = bounds_hi[a].max(hi[a]);
        }
    }
    // Fine region: entity bounds (coax section below ground grades
    // out in z; its xy footprint is inside the entity bounds for any
    // sane patch, and the frame planes are still required planes).
    let mut fine_lo = [f64::INFINITY; 3];
    let mut fine_hi = [f64::NEG_INFINITY; 3];
    for e in &model.entities {
        let _ = e;
    }
    for shape in &shapes[..model.entities.len()] {
        let (lo, hi) = shape.bounds();
        for a in 0..3 {
            fine_lo[a] = fine_lo[a].min(lo[a]);
            fine_hi[a] = fine_hi[a].max(hi[a]);
        }
    }
    if let PortKind::Lumped { x, y, z_lo, z_hi } = port_kind {
        fine_lo[0] = fine_lo[0].min(x);
        fine_hi[0] = fine_hi[0].max(x);
        fine_lo[1] = fine_lo[1].min(y);
        fine_hi[1] = fine_hi[1].max(y);
        fine_lo[2] = fine_lo[2].min(z_lo);
        fine_hi[2] = fine_hi[2].max(z_hi);
    }

    // --- cell sizes ---
    let lambda_stop = C0 / f_stop_hz;
    let eps_max = mats
        .iter()
        .filter(|m| !m.conductor)
        .map(|m| m.eps_r)
        .fold(1.0f64, f64::max);
    let (d_xy, d_z) = match cell_size_m {
        Some(c) => {
            if !c.is_finite() || c <= 0.0 {
                return Err(format!("cell_size_m must be finite and > 0, got {c}"));
            }
            (c, c)
        }
        None => {
            let mut d_xy = lambda_stop / (25.0 * eps_max.sqrt());
            // Smallest conductor sheet dimension / 60 (patch edge
            // resolution), thinnest dielectric layer / 6. The
            // dielectric rule binds for patch-class models: at /4 the
            // Snyder patch derived 0.394 mm xy cells and resonated
            // 2295 MHz in the browser (-4.4% vs the preset's
            // 2400.1 MHz, measured 2026-12-20); /6 derives
            // 0.263 mm. Sheet /60 (was /50) keeps thick-substrate
            // patches (908 MHz: 88 mm sheet) from refining past the
            // cell cap while still tightening edge resolution.
            for shape in &shapes {
                let (lo, hi) = shape.bounds();
                let dims = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
                // Sheet-like: a sheetRect, or a box thin in z
                // relative to its footprint (patch/ground/case).
                // Posts and pins are not sheet-like.
                let sheet_like = matches!(shape, Shape::Sheet { .. })
                    || dims[2] <= dims[0].min(dims[1]) / 4.0;
                if !sheet_like {
                    continue;
                }
                if mats[shape.mat()].conductor {
                    let sheet_dim = dims[0].min(dims[1]);
                    // Only radiator-scale sheets set edge resolution;
                    // small hardware (screw heads, tabs) must not
                    // refine the whole grid (5.5 mm head -> 0.09 mm
                    // cells, 1.4B-cell grid on the 918.5 example).
                    if sheet_dim > lambda_stop / 20.0 {
                        d_xy = d_xy.min(sheet_dim / 60.0);
                    }
                } else if dims[2] > 0.0 {
                    // thick/6 xy is for a substrate CAVITY: dielectric
                    // with conductor on BOTH z faces (Snyder patch over
                    // ground), where xy resolution drives the cavity
                    // resonance. A one-sided slab (air-gapped carrier:
                    // patch on top, air below; ground board: copper on
                    // top, air below) is not the cavity -- the gap is --
                    // and thick/6 there refined the whole 177.8 mm
                    // board to 0.267 mm xy (~54M cells) for no cavity
                    // benefit. One-sided slabs get thick/2 (0.8 mm on
                    // the 918.5 example, ~9x fewer xy cells); sheet/60
                    // and lambda rules still apply on top.
                    //
                    // The conductor must cover a meaningful fraction
                    // (>=1%) of the dielectric face: any-overlap
                    // misclassified the airgap ground board, whose
                    // bottom face coincides with the M3 screw shaft's
                    // bottom (9 mm^2 of 31,613 mm^2 = 0.03%), as a
                    // cavity -- auto derivation gave d_xy = thick/6
                    // = 0.267 mm and 156.7M cells (over the desktop
                    // cap) instead of the intended 0.8 mm / 18.68M.
                    // Real cavity faces are far above the threshold
                    // (Snyder patch 1,060/10,323 = 10.3%, ground
                    // 100%), so Snyder derivation is unchanged.
                    let tol = dims[2] * 0.01 + 1e-9;
                    let conductor_on = |z_face: f64| {
                        shapes.iter().any(|other| {
                            if !mats[other.mat()].conductor {
                                return false;
                            }
                            let (olo, ohi) = other.bounds();
                            let ox = ohi[0].min(hi[0]) - olo[0].max(lo[0]);
                            let oy = ohi[1].min(hi[1]) - olo[1].max(lo[1]);
                            ox > 0.0
                                && oy > 0.0
                                && ox * oy >= 0.01 * dims[0] * dims[1]
                                && ((olo[2] - z_face).abs() <= tol
                                    || (ohi[2] - z_face).abs() <= tol)
                        })
                    };
                    let cavity = conductor_on(lo[2]) && conductor_on(hi[2]);
                    d_xy = d_xy.min(dims[2] / if cavity { 6.0 } else { 2.0 });
                }
            }
            // Substrate z resolution: thick/16. At thick/8 the
            // boundary layers at the sheets (eps ~1.63 half/half
            // cells) were 0.197 mm thick on Snyder and the Ez
            // planes sat 0.098 mm from the sheets; the production
            // preset uses 24 layers (0.066 mm). Matched-record
            // screening arms 2026-12-28: thick/8 dip 2267.5 MHz,
            // thick/16 dip 2332.1 MHz (+64.6) vs preset 2399.6 —
            // the dominant remaining parametric f0 error.
            let mut d_z = d_xy;
            for shape in &shapes {
                let (lo, hi) = shape.bounds();
                let thick = hi[2] - lo[2];
                if !mats[shape.mat()].conductor
                    && thick > 0.0
                    && thick <= (hi[0] - lo[0]).min(hi[1] - lo[1]) / 4.0
                {
                    d_z = d_z.min(thick / 16.0);
                }
            }
            if let PortKind::Lumped { z_lo, z_hi, .. } = port_kind {
                d_z = d_z.min((z_hi - z_lo) / 3.0);
            }
            (d_xy, d_z)
        }
    };
    if let PortKind::Lumped { .. } = port_kind {
        let pos = port.positive.unwrap();
        let neg = port.negative.unwrap();
        if (pos[0] - neg[0]).abs() > 0.25 * d_xy || (pos[1] - neg[1]).abs() > 0.25 * d_xy {
            return Err(format!(
                "model_ir: lumpedPort terminals ({}, {}) → ({}, {}) are not vertical — \
                 FDTD feed is a vertical Ez column (horizontal gap ports are not supported)",
                neg[0], neg[1], pos[0], pos[1]
            ));
        }
    }
    // Sheet-on-centres: horizontal sheets bounding the fine z
    // region (ground/patch stack). Snap d_z so the sheet span is an
    // integer number of cells (only when the snap is small — a
    // user cell_size_m far from a divisor keeps its size and the
    // old embedded-sheet behaviour).
    let sheet_planes_z: Vec<f64> = shapes
        .iter()
        .filter_map(|sh| match sh {
            Shape::Sheet { axis: 2, plane, .. } => Some(*plane),
            _ => None,
        })
        .collect();
    let mut d_z = d_z;
    let sheet_centre_z = if sheet_planes_z.len() >= 2 {
        let lo = sheet_planes_z.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let hi = sheet_planes_z
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let span = hi - lo;
        let bounds_match =
            (lo - fine_lo[2]).abs() <= 0.51 * d_z && (hi - fine_hi[2]).abs() <= 0.51 * d_z;
        if span > 0.0 && bounds_match {
            let n = (span / d_z).round().max(3.0);
            let snapped = span / n;
            if (snapped / d_z - 1.0).abs() <= 0.15 {
                d_z = snapped;
                true
            } else {
                false
            }
        } else {
            false
        }
    } else {
        false
    };
    let d_fine = [d_xy, d_xy, d_z];
    // Coarse z decoupled from the fine dz: 8*d_z keeps the coarse
    // size the thick/8 rule produced (thick/2 on Snyder, 0.79 mm)
    // instead of shrinking the graded/CPML region with dz — at
    // 4*d_z the thick/16 grid blew the cell cap (21.6M cells).
    let d_coarse = [
        (4.0 * d_xy).min(lambda_stop / 15.0).max(d_xy),
        (4.0 * d_xy).min(lambda_stop / 15.0).max(d_xy),
        (8.0 * d_z).min(lambda_stop / 15.0).max(d_z),
    ];

    // --- domain padding ---
    let boundary_pad = model
        .boundaries
        .first()
        .map(|b| b.padding_m)
        .filter(|p| p.is_finite() && *p > 0.0)
        .unwrap_or(lambda_stop / 6.0);
    let mut dom_lo = [0.0; 3];
    let mut dom_hi = [0.0; 3];
    for a in 0..3 {
        // Padding must contain the 12-cell CPML plus grading room:
        // if the PML reaches into the fine/model region it absorbs
        // the cavity itself and the resonance disappears.
        let pad = boundary_pad
            .min(lambda_stop / 6.0)
            .max(14.0 * d_coarse[a])
            .max(4.0 * d_fine[a]);
        dom_lo[a] = bounds_lo[a] - pad;
        dom_hi[a] = bounds_hi[a] + pad;
    }

    // --- axes ---
    let mut axes: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    for a in 0..3 {
        let mut planes: Vec<f64> = vec![fine_lo[a], fine_hi[a]];
        for shape in &shapes {
            let (lo, hi) = shape.bounds();
            planes.push(lo[a]);
            planes.push(hi[a]);
        }
        match port_kind {
            PortKind::Lumped { x, y, z_lo, z_hi } => {
                planes.push([x, y, z_lo][a]);
                planes.push([x, y, z_hi][a]);
            }
            PortKind::Coax {
                x,
                y,
                ground_z,
                pin_top_z,
                ..
            } => {
                planes.push([x, y, ground_z][a]);
                planes.push([x, y, pin_top_z][a]);
            }
        }
        if a == 2 && sheet_centre_z {
            // Shift the fine segment half a cell so the bounding
            // sheets sit on Ex/Ey centres. Keep only interior
            // planes that fall on the shifted cell boundaries
            // (plane - fine_lo = (n - 1/2) d_z); other planes are
            // handled by voxelization blending and must not split
            // the segment into off-phase cells.
            let kept: Vec<f64> = planes
                .iter()
                .copied()
                .filter(|p| {
                    let t = (p - fine_lo[a]) / d_fine[a] + 0.5;
                    (t - t.round()).abs() < 1e-6
                })
                .collect();
            axes.push(build_axis(
                dom_lo[a],
                dom_hi[a],
                fine_lo[a] - d_fine[a] / 2.0,
                fine_hi[a] + d_fine[a] / 2.0,
                &kept,
                d_fine[a],
                d_coarse[a],
            ));
        } else {
            axes.push(build_axis(
                dom_lo[a],
                dom_hi[a],
                fine_lo[a],
                fine_hi[a],
                &planes,
                d_fine[a],
                d_coarse[a],
            ));
        }
    }
    let (xb, dxc) = axes.remove(0);
    let (yb, dyc) = axes.remove(0);
    let (zb, dzc) = axes.remove(0);
    let (nx, ny, nz) = (dxc.len(), dyc.len(), dzc.len());
    let cells = nx as u64 * ny as u64 * nz as u64;
    let cap = max_cells.unwrap_or(MAX_CELLS);
    if cells > cap {
        return Err(format!(
            "model_ir: derived grid {nx}×{ny}×{nz} = {cells} cells exceeds the \
             {cap}-cell cap — increase cell_size_m (currently {:.3} mm fine)",
            d_xy * 1e3
        ));
    }
    let grid = YeeGrid::new_graded_xyz(nx, ny, xb, dxc, yb, dyc, zb, dzc);
    let dt = grid.courant_dt(cfl as f32);
    let mut mat = Materials::vacuum(nx, ny, nz, dt);
    voxelize(&grid, &shapes, &mats, &mut mat, dt, d_fine);

    // --- port placement ---
    let nearest_centre = |centres: &dyn Fn(usize) -> f32, n: usize, v: f64| -> usize {
        (0..n)
            .min_by(|&a, &b| {
                (centres(a) as f64 - v)
                    .abs()
                    .partial_cmp(&(centres(b) as f64 - v).abs())
                    .unwrap()
            })
            .unwrap()
    };
    let (src_i, src_j, src_k, port_span, loop_margin) = match port_kind {
        PortKind::Lumped { x, y, z_lo, z_hi } => {
            let i = nearest_centre(&|i| grid.xe(i), nx, x);
            let j = nearest_centre(&|j| grid.ye(j), ny, y);
            let k_lo = nearest_centre(&|k| grid.zb[k], nz + 1, z_lo);
            let k_hi = nearest_centre(&|k| grid.zb[k], nz + 1, z_hi);
            if k_hi <= k_lo {
                return Err(format!(
                    "model_ir: lumpedPort gap {:.3} mm is smaller than one z cell \
                     ({:.3} mm) — decrease cell_size_m",
                    (z_hi - z_lo) * 1e3,
                    d_z * 1e3
                ));
            }
            for k in k_lo..k_hi {
                let idx = grid.ez_idx(i, j, k);
                mat.pec_z[idx] = 0;
            }
            (i, j, k_lo, k_hi - k_lo, 2isize)
        }
        PortKind::Coax {
            x,
            y,
            ground_z,
            pin_top_z,
            pin_half,
            diel_mat,
        } => {
            let i = nearest_centre(&|i| grid.xe(i), nx, x);
            let j = nearest_centre(&|j| grid.ye(j), ny, y);
            // Gap cell: first Ez plane above the ground plane,
            // against the ground sheet's volumetric PEC below it
            // (production feed topology). Pin PEC above the gap.
            // Axis boundaries accumulate in f32, so a plane that
            // should sit exactly on the ground can land a few
            // nanometres above it; 0.1 um tolerance is still far
            // below any cell size.
            let src_k = (0..=nz)
                .find(|&k| (grid.zb[k] as f64) > ground_z + 1e-7)
                .ok_or("model_ir: coaxPort ground plane is above the domain")?;
            if src_k >= nz {
                return Err("model_ir: coaxPort gap cell outside the domain".into());
            }
            // Pin as Ez PEC plus-cross above the gap to the patch —
            // the production post. A single Ez column leaves the
            // port open (R~5, X~-2000, measured); a solid pin box
            // shorts it (tangential PEC tube). The cross radius
            // scales with the physical pin diameter, not the cell
            // size: radius 1 at the fine auto cell (0.263 mm) made
            // the post 0.79 mm across vs the 1.3 mm pin, and
            // refining xy shrank the feed (f0 fell 2295 -> 2259.9
            // MHz, measured 2026-12-27). Span (2r+1) cells tracks
            // 2*pin_half; at 0.5 mm cells r=1, the production post.
            let pin_radius = (((2.0 * pin_half / d_xy) - 1.0) / 2.0)
                .round()
                .clamp(1.0, 8.0) as isize;
            let mut post_cells = vec![(0isize, 0isize)];
            for d in 1..=pin_radius {
                post_cells.push((d, 0));
                post_cells.push((-d, 0));
                post_cells.push((0, d));
                post_cells.push((0, -d));
            }
            for (di, dj) in post_cells {
                let ii = (i as isize + di) as usize;
                let jj = (j as isize + dj) as usize;
                for k in 0..=nz {
                    let z = grid.zb[k] as f64;
                    if z > grid.zb[src_k] as f64 && z <= pin_top_z + 1e-7 {
                        let idx = grid.ez_idx(ii, jj, k);
                        mat.set_pec(2, idx);
                    }
                }
            }
            // Volumetric ground: Ez PEC on the two planes at/below
            // the ground sheet footprint, killing the sheet's
            // mirror image of the gap cell (production feed).
            for shape in &shapes {
                if let Shape::Sheet {
                    axis: 2,
                    plane,
                    rect_min,
                    rect_max,
                    ..
                } = shape
                {
                    if (plane - ground_z).abs() <= 1e-7 {
                        for k in [src_k - 1, src_k.saturating_sub(2)] {
                            for jj in 0..ny {
                                for ii in 0..nx {
                                    let (xe, ye) = (grid.xe(ii) as f64, grid.ye(jj) as f64);
                                    if xe >= rect_min[0]
                                        && xe <= rect_max[0]
                                        && ye >= rect_min[1]
                                        && ye <= rect_max[1]
                                    {
                                        let idx = grid.ez_idx(ii, jj, k);
                                        mat.set_pec(2, idx);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let idx = grid.ez_idx(i, j, src_k);
            mat.pec_z[idx] = 0;
            let dm = mats[diel_mat];
            mat.set_dielectric(2, idx, dm.eps_r as f32, dm.sigma as f32, dt);
            (i, j, src_k, 1, pin_radius + 1)
        }
    };
    if src_i < 1 || src_j < 1 || src_i + 1 >= nx || src_j + 1 >= ny {
        return Err("model_ir: port column is on the domain edge".into());
    }
    let feed = Feed {
        src_i,
        src_j,
        src_k,
        k_loop: src_k,
        hx_j_lo: src_j.saturating_sub(loop_margin as usize),
        hx_j_hi: (src_j + loop_margin as usize + 1).min(ny),
        hx_i0: src_i.saturating_sub(loop_margin as usize),
        hx_i1: (src_i + loop_margin as usize + 1).min(nx),
        hy_i_lo: src_i.saturating_sub(loop_margin as usize),
        hy_i_hi: (src_i + loop_margin as usize + 1).min(nx),
        hy_j0: src_j.saturating_sub(loop_margin as usize),
        hy_j1: (src_j + loop_margin as usize + 1).min(ny),
    };
    Ok(Derived {
        grid,
        mat,
        feed,
        port_span,
        rs: port.impedance_ohms,
        dt,
    })
}

fn axis_aligned(n: [f64; 3]) -> Option<(usize, f64)> {
    let mut found = None;
    for a in 0..3 {
        if n[a].abs() > 1e-9 {
            if found.is_some() || (n[a].abs() - 1.0).abs() > 1e-6 {
                return None;
            }
            found = Some((a, n[a].signum()));
        }
    }
    found
}

/// One graded axis: coarse/graded outside [fine_lo, fine_hi],
/// plane-split uniform-fine segments inside.
fn build_axis(
    dom_lo: f64,
    dom_hi: f64,
    fine_lo: f64,
    fine_hi: f64,
    planes: &[f64],
    d_fine: f64,
    d_coarse: f64,
) -> (Vec<f32>, Vec<f32>) {
    let mut kept: Vec<f64> = planes
        .iter()
        .copied()
        .filter(|p| *p > fine_lo + 1e-12 && *p < fine_hi - 1e-12)
        .collect();
    kept.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut segments: Vec<f64> = vec![fine_lo];
    for p in kept {
        if p - segments.last().unwrap() >= 0.3 * d_fine {
            segments.push(p);
        }
    }
    if fine_hi - segments.last().unwrap() < 0.3 * d_fine && segments.len() > 1 {
        segments.pop();
    }
    segments.push(fine_hi);

    let mut cells: Vec<f32> = Vec::new();
    // Left graded run: coarse at the domain end, fine at fine_lo.
    let left_len = (fine_lo - dom_lo) as f32;
    if left_len > 0.0 {
        let mut run = graded_run_exact(d_fine as f32, d_coarse as f32, left_len, 1.5);
        run.reverse();
        cells.extend(run);
    }
    for w in segments.windows(2) {
        let len = (w[1] - w[0]) as f32;
        if len > 0.0 {
            cells.extend(uniform_run_exact(len, d_fine as f32));
        }
    }
    let right_len = (dom_hi - fine_hi) as f32;
    if right_len > 0.0 {
        cells.extend(graded_run_exact(
            d_fine as f32,
            d_coarse as f32,
            right_len,
            1.5,
        ));
    }
    let mut b: Vec<f32> = Vec::with_capacity(cells.len() + 1);
    b.push(dom_lo as f32);
    for &d in &cells {
        b.push(b.last().unwrap() + d);
    }
    // Absorb f32 cumulative drift into the last cell so boundaries
    // and cell sizes agree exactly (YeeGrid checks this).
    let n = cells.len();
    let last = dom_hi as f32 - b[n - 1];
    if last > 0.0 {
        cells[n - 1] = last;
        b[n] = dom_hi as f32;
    }
    (b, cells)
}

/// Dual-cell overlap voxelization (see module docs).
fn voxelize(
    grid: &YeeGrid,
    shapes: &[Shape],
    mats: &[MatProps],
    mat: &mut Materials,
    dt: f32,
    d_fine: [f64; 3],
) {
    // Per-axis sample dual extents for each component:
    // comp 0 (Ex): x dual around xb[i], y cell, z cell; etc.
    let dual = |b: &[f32], d: &[f32], idx: usize, centred: bool| -> (f64, f64) {
        if centred {
            (b[idx] as f64, b[idx + 1] as f64)
        } else {
            // Plane sample: dual extent straddles the plane, half of
            // each neighbouring cell (edge planes: half the one cell).
            let lo = if idx > 0 {
                b[idx] as f64 - d[idx - 1] as f64 / 2.0
            } else {
                b[idx] as f64 - d[0] as f64 / 2.0
            };
            let hi = if idx < d.len() {
                b[idx] as f64 + d[idx] as f64 / 2.0
            } else {
                b[idx] as f64 + d[d.len() - 1] as f64 / 2.0
            };
            (lo, hi)
        }
    };
    let axes_b: [&[f32]; 3] = [&grid.xb, &grid.yb, &grid.zb];
    let axes_d: [&[f32]; 3] = [&grid.dxc, &grid.dyc, &grid.dzc];
    let ns = [grid.nx, grid.ny, grid.nz];

    for comp in 0..3 {
        // Sample counts per axis for this component.
        let counts = [
            ns[0] + usize::from(comp == 0),
            ns[1] + usize::from(comp == 1),
            ns[2] + usize::from(comp == 2),
        ];
        for k in 0..counts[2] {
            let z_ext = dual(axes_b[2], axes_d[2], k, comp != 2);
            for j in 0..counts[1] {
                let y_ext = dual(axes_b[1], axes_d[1], j, comp != 1);
                for i in 0..counts[0] {
                    let x_ext = dual(axes_b[0], axes_d[0], i, comp != 0);
                    let ext = [x_ext, y_ext, z_ext];
                    let (mut eps, mut sigma, mut pec) = (1.0f64, 0.0f64, false);
                    for shape in shapes {
                        // A sheet constrains only tangential E; the
                        // normal component is discontinuous across
                        // it and must not be PEC'd by the slab
                        // expansion (that shorts the cavity).
                        if let Shape::Sheet { axis, .. } = shape {
                            if *axis == comp {
                                continue;
                            }
                        }
                        let factors = overlap_axis_factors(
                            shape,
                            &ext,
                            mats[shape.mat()].conductor,
                            comp,
                            d_fine,
                        );
                        let f: f64 = factors.iter().product();
                        if f <= 0.0 {
                            continue;
                        }
                        let m = mats[shape.mat()];
                        if m.conductor {
                            if f >= 0.5 {
                                pec = true;
                            }
                        } else {
                            // Dielectric never clears PEC: the coax
                            // dielectric column overlaps the ground
                            // and patch sheet cells, and clearing
                            // them punches a hole that disconnects
                            // the pin from both (port open, measured).
                            // Blend harmonic transverse / arithmetic
                            // along-edge (production blend mode 2):
                            // the transverse fraction combines in
                            // series, the along-edge fraction in
                            // parallel. Arithmetic everywhere gave
                            // the patch-plane layer eps 2.7 (sheet
                            // on centre) or 4.4 (embedded) vs the
                            // production 1.63, loading f0 down.
                            let f_along = factors[comp];
                            let f_trans = f / f_along.max(1e-12);
                            let eps_h = 1.0 / (f_trans / m.eps_r + (1.0 - f_trans) / eps);
                            eps = eps * (1.0 - f_along) + eps_h * f_along;
                            sigma = sigma * (1.0 - f) + m.sigma * f;
                        }
                    }
                    let idx = match comp {
                        0 => grid.ex_idx(i, j, k),
                        1 => grid.ey_idx(i, j, k),
                        _ => grid.ez_idx(i, j, k),
                    };
                    if pec {
                        mat.set_pec(comp, idx);
                    } else if eps != 1.0 || sigma > 0.0 {
                        mat.set_dielectric(comp, idx, eps as f32, sigma as f32, dt);
                    }
                }
            }
        }
    }
}

/// Per-axis fractions of the dual cell covered by `shape` (their
/// product is the volume fraction). Sheets and thin
/// conductor boxes expand to one dual cell centred on the sheet
/// plane / box centre along the thin axis, so the tangential PEC
/// sample nearest the plane wins. Expanding only below the plane
/// instead puts the ground PEC half a (coarse) cell under the
/// substrate — an air gap in series with the cavity that shifts
/// the resonance up by ~50%. The normal component is never
/// expanded (see voxelize).
fn overlap_axis_factors(
    shape: &Shape,
    ext: &[(f64, f64); 3],
    conductor: bool,
    comp: usize,
    d_fine: [f64; 3],
) -> [f64; 3] {
    let (lo, hi) = shape.bounds();
    // Sheet / thin-box axis factor: 1 only for the tangential
    // sample whose centre is nearest the plane (within half a
    // fine cell). A centred-slab overlap ties at f=0.5 on both
    // neighbouring planes and PECs both, leaving an air gap in
    // series with the cavity.
    let nearest = |axis: usize, plane: f64| -> f64 {
        let centre = (ext[axis].0 + ext[axis].1) / 2.0;
        if (centre - plane).abs() <= 0.51 * d_fine[axis] {
            1.0
        } else {
            0.0
        }
    };
    let mut factors = [1.0f64; 3];
    for a in 0..3 {
        factors[a] = match *shape {
            Shape::Sheet { axis, plane, .. } if a == axis => nearest(axis, plane),
            Shape::Box { .. } if conductor && a != comp && hi[a] - lo[a] < d_fine[a] => {
                nearest(a, (lo[a] + hi[a]) / 2.0)
            }
            _ => {
                let overlap = (hi[a].min(ext[a].1) - lo[a].max(ext[a].0)).max(0.0);
                overlap / (ext[a].1 - ext[a].0)
            }
        }
        .min(1.0);
    }
    factors
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snyder_model() -> ModelIr {
        serde_json::from_value(serde_json::json!({
            "version": 1,
            "paramSchemaVersion": 1,
            "materials": [
                {"name": "copper", "epsilon_r": 1, "mu_r": 1, "conductivity_s_m": 5.8e7},
                {"name": "fr4", "epsilon_r": 4.4, "mu_r": 1, "loss_tangent": 0.02},
                {"name": "ptfe", "epsilon_r": 2.1, "mu_r": 1}
            ],
            "entities": [
                {"id": "substrate", "kind": "box", "center": [0, 0, 0.0007875],
                 "size": [0.1016, 0.1016, 0.001575], "material": "fr4"},
                {"id": "ground", "kind": "sheetRect", "center": [0, 0, 0],
                 "size": [0.1016, 0.1016], "normal": [0, 0, 1], "material": "copper"},
                {"id": "patch", "kind": "sheetRect", "center": [0, 0, 0.001575],
                 "size": [0.0282084, 0.0375789], "normal": [0, 0, 1], "material": "copper"}
            ],
            "ports": [
                {"id": "feed", "kind": "coaxPort", "center": [-0.0065384, 0],
                 "ground_z_m": 0, "pin_top_z_m": 0.001575, "impedance_ohms": 50}
            ],
            "boundaries": [{"kind": "radiation", "padding_m": 0.03}],
            "meshHints": []
        }))
        .expect("snyder model json")
    }

    #[test]
    fn derive_snyder_coax() {
        let d = derive(&snyder_model(), None, None, 2.4e9, 2.55e9, 0.2, None).expect("derive");
        let (nx, ny, nz) = (d.grid.nx, d.grid.ny, d.grid.nz);
        println!("snyder derived grid {nx}x{ny}x{nz} dt {:.4e}", d.dt);
        assert!(nx > 100 && ny > 100 && nz > 20);
        assert_eq!(d.port_span, 1);
        assert_eq!(d.rs, 50.0);
        // Gap cell just above the ground plane, pin PEC above it.
        assert!(d.grid.zb[d.feed.src_k] > 0.0);
        let pin_idx = d.grid.ez_idx(d.feed.src_i, d.feed.src_j, d.feed.src_k + 1);
        assert_eq!(d.mat.pec_z[pin_idx], 1, "pin column PEC above gap");
        let gap_idx = d.grid.ez_idx(d.feed.src_i, d.feed.src_j, d.feed.src_k);
        assert_eq!(d.mat.pec_z[gap_idx], 0, "gap cell not PEC");
        // Patch/ground PEC and substrate dielectric exist.
        let pec_x: usize = d.mat.pec_x.iter().map(|&v| v as usize).sum();
        assert!(pec_x > 10_000, "pec_x {pec_x}");
        let cb_min = d.mat.cb_z.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        assert!(cb_min < d.dt / 8.854_187_817e-12, "dielectric present");
        let mut m = snyder_model();
        m.materials[1].mu_r = 2.0;
        assert!(derive(&m, None, None, 2.4e9, 2.55e9, 0.2, None)
            .err()
            .unwrap()
            .contains("mu0-only"));
        // unknown material
        let mut m = snyder_model();
        m.entities[0].material = "nope".into();
        assert!(derive(&m, None, None, 2.4e9, 2.55e9, 0.2, None).is_err());
        // two ports
        let mut m = snyder_model();
        m.ports.push(m.ports[0].clone());
        m.ports[1].id = "feed2".into();
        assert!(derive(&m, None, None, 2.4e9, 2.55e9, 0.2, None)
            .err()
            .unwrap()
            .contains("single port"));
        // non-axis-aligned sheet
        let mut m = snyder_model();
        m.entities[2].normal = Some([0.7071, 0.0, 0.7071]);
        assert!(derive(&m, None, None, 2.4e9, 2.55e9, 0.2, None)
            .err()
            .unwrap()
            .contains("axis-aligned"));
        // port_id mismatch
        assert!(derive(&snyder_model(), Some("other"), None, 2.4e9, 2.55e9, 0.2, None).is_err());
    }

    #[test]
    fn derive_snyder_auto_is_finer_than_the_2295mhz_mesh() {
        // Auto derivation at the builder's Snyder band (1800-3000 MHz).
        // The pre-2026-12-26 rules (dielectric thick/4) derived
        // 4,328,064 cells at 0.394 mm xy and resonated 2295 MHz in
        // the browser; thick/6 + sheet/60 must derive materially
        // finer while staying well under the 16M-cell cap.
        let d = derive(&snyder_model(), None, None, 1.8e9, 3.0e9, 0.2, None).expect("derive");
        let cells = d.grid.nx as u64 * d.grid.ny as u64 * d.grid.nz as u64;
        println!(
            "snyder auto grid {}x{}x{} = {cells} cells dt {:.4e}",
            d.grid.nx, d.grid.ny, d.grid.nz, d.dt
        );
        assert!(cells > 6_000_000, "cells {cells} not finer than the old mesh");
        assert!(cells < MAX_CELLS, "cells {cells} over cap");
    }

    #[test]
    fn derive_one_sided_slab_skips_cavity_xy_rule() {
        // Same substrate with the ground sheet removed: conductor on
        // one face only, so thick/6 xy must not apply (thick/2) and
        // the derived grid shrinks several-fold. The cavity model
        // above keeps thick/6 (2027-01-01 mesh audit).
        let cavity = derive(&snyder_model(), None, None, 1.8e9, 3.0e9, 0.2, None).expect("derive");
        let mut m = snyder_model();
        m.entities.retain(|e| e.id != "ground");
        let one_sided = derive(&m, None, None, 1.8e9, 3.0e9, 0.2, None).expect("derive");
        let cells = |d: &Derived| d.grid.nx as u64 * d.grid.ny as u64 * d.grid.nz as u64;
        println!(
            "cavity {} cells, one-sided {} cells",
            cells(&cavity),
            cells(&one_sided)
        );
        assert!(
            cells(&one_sided) * 2 < cells(&cavity),
            "one-sided {} vs cavity {}",
            cells(&one_sided),
            cells(&cavity)
        );

        // Regression (2027-01-02): a small screw shaft whose bottom
        // face coincides with the slab's bottom face must not turn a
        // one-sided slab into a cavity. On the 918.5 airgap example
        // the M3 shaft (9 mm^2 on a 31,613 mm^2 board face, 0.03%)
        // did exactly that under the any-overlap rule: auto d_xy
        // collapsed to thick/6 = 0.267 mm, 156.7M cells over cap,
        // instead of 0.8 mm / 18.68M. conductor_on now requires
        // >=1% face coverage; the Snyder patch face (10.3%) and
        // ground (100%) stay cavities, as `cavity` above proves.
        let mut m = snyder_model();
        m.entities.retain(|e| e.id != "ground");
        // 3x3 mm shaft, bottom flush with substrate bottom (z=0),
        // footprint 9 mm^2 = 0.09% of the 101.6x101.6 mm face.
        // Kept inside the slab's z-range so only the cavity
        // classification (not fine-region extent) can move the grid.
        m.entities.push(
            serde_json::from_value(serde_json::json!({
                "id": "screw", "kind": "box",
                "center": [0.03, 0.03, 0.0007875],
                "size": [0.003, 0.003, 0.001575],
                "material": "copper"
            }))
            .expect("screw entity json"),
        );
        let screwed = derive(&m, None, None, 1.8e9, 3.0e9, 0.2, None).expect("derive");
        println!(
            "one-sided+screw {} cells (one-sided {}, cavity {})",
            cells(&screwed),
            cells(&one_sided),
            cells(&cavity)
        );
        assert!(
            cells(&screwed) * 2 < cells(&cavity),
            "screw shaft made a cavity: {} vs cavity {}",
            cells(&screwed),
            cells(&cavity)
        );
        assert!(
            cells(&screwed) < cells(&one_sided) * 3 / 2,
            "screw shaft refined the grid: {} vs one-sided {}",
            cells(&screwed),
            cells(&one_sided)
        );
    }

    #[test]
    fn derive_snyder_sheets_on_centres_pin_scaled_harmonic_eps() {
        // Builder band derivation (fine auto cell).
        let d = derive(&snyder_model(), None, None, 1.8e9, 3.0e9, 0.2, None).expect("derive");
        // Ground (z=0) and patch (z=1.575mm) on Ex/Ey centres.
        for target in [0.0f32, 0.001575] {
            let err = (0..d.grid.nz)
                .map(|k| (d.grid.ze(k) - target).abs())
                .fold(f32::INFINITY, f32::min);
            assert!(err < 1e-6, "no centre at {target}, closest err {err}");
        }
        // Pin post radius scaled to the 1.3 mm pin: at 0.263 mm
        // cells radius 2, so Ez PEC two cells along +x from the
        // source column above the gap; loop margin encloses it.
        let k = d.feed.src_k + 1;
        let arm = d.grid.ez_idx(d.feed.src_i + 2, d.feed.src_j, k);
        assert_eq!(d.mat.pec_z[arm], 1, "pin arm radius 2");
        assert_eq!(d.feed.hx_i0, d.feed.src_i - 3, "loop margin");
        // Harmonic transverse eps at the patch plane: Ex sample at
        // patch centre, k on the patch plane, straddles FR-4/air
        // half/half transversely -> eps ~1.63, not arithmetic 2.7.
        // cb = dt/(eps0*eps_r) up to the small loss factor.
        let eps_of = |cb: f32| d.dt / (8.854_187_817e-12 * cb);
        let k_patch = (0..d.grid.nz)
            .min_by(|&a, &b| {
                (d.grid.ze(a) - 0.001575)
                    .abs()
                    .partial_cmp(&(d.grid.ze(b) - 0.001575).abs())
                    .unwrap()
            })
            .unwrap();
        let i_mid = (0..d.grid.nx)
            .min_by(|&a, &b| {
                d.grid
                    .xe(a)
                    .abs()
                    .partial_cmp(&d.grid.xe(b).abs())
                    .unwrap()
            })
            .unwrap();
        let j_mid = (0..d.grid.ny)
            .min_by(|&a, &b| {
                d.grid
                    .ye(a)
                    .abs()
                    .partial_cmp(&d.grid.ye(b).abs())
                    .unwrap()
            })
            .unwrap();
        // Patch PEC covers the patch footprint at k_patch; probe
        // Ex just outside the patch edge in x, still over substrate.
        let i_edge = (0..d.grid.nx)
            .filter(|&i| d.grid.xe(i) > 0.02 && d.grid.xe(i) < 0.04)
            .next()
            .unwrap();
        let idx = d.grid.ex_idx(i_edge, j_mid, k_patch);
        let eps_patch_plane = eps_of(d.mat.cb_x[idx]);
        assert!(
            (1.4..1.9).contains(&eps_patch_plane),
            "patch-plane eps {eps_patch_plane}, want harmonic ~1.63"
        );
        // Interior substrate layer: full FR-4.
        let k_mid = k_patch - 4;
        let idx = d.grid.ex_idx(i_mid, j_mid, k_mid);
        let eps_interior = eps_of(d.mat.cb_x[idx]);
        assert!(
            (4.2..4.6).contains(&eps_interior),
            "interior eps {eps_interior}, want 4.4"
        );
    }

    fn lumped_model(pos: [f64; 3], neg: [f64; 3]) -> ModelIr {
        serde_json::from_value(serde_json::json!({
            "version": 1, "paramSchemaVersion": 1,
            "materials": [
                {"name": "copper", "epsilon_r": 1, "mu_r": 1, "conductivity_s_m": 5.8e7}
            ],
            "entities": [
                {"id": "armL", "kind": "box", "center": [-0.02, 0, 0],
                 "size": [0.038, 0.002, 0.002], "material": "copper"},
                {"id": "armR", "kind": "box", "center": [0.02, 0, 0],
                 "size": [0.038, 0.002, 0.002], "material": "copper"}
            ],
            "ports": [
                {"id": "feed", "kind": "lumpedPort", "positive": pos,
                 "negative": neg, "impedance_ohms": 73}
            ],
            "boundaries": [{"kind": "radiation", "padding_m": 0.03}],
            "meshHints": []
        }))
        .expect("lumped model json")
    }

    #[test]
    fn derive_lumped_vertical_and_reject_horizontal() {
        // Horizontal dipole gap port: rejected loudly.
        let m = lumped_model([-0.001, 0.0, 0.0], [0.001, 0.0, 0.0]);
        let err = derive(&m, None, None, 1.0e9, 1.1e9, 0.2, None).err().unwrap();
        assert!(err.contains("not vertical"), "{err}");
        // Vertical port between the arms' height: span >= 1, rs = 73.
        let m = lumped_model([0.0, 0.0, 0.001], [0.0, 0.0, -0.001]);
        let d = derive(&m, None, Some(0.001), 1.0e9, 1.1e9, 0.2, None).expect("derive");
        assert_eq!(d.rs, 73.0);
        assert!(d.port_span >= 1);
        // Oversized grid rejected with the cap message.
        let err = derive(&m, None, Some(1e-5), 1.0e9, 1.1e9, 0.2, None)
            .err()
            .unwrap();
        assert!(err.contains("cap"), "{err}");
        // A raised host cap admits a grid the default rejects.
        let err = derive(&m, None, Some(0.0002), 1.0e9, 1.1e9, 0.2, Some(1_000))
            .err()
            .unwrap();
        assert!(err.contains("1000-cell cap"), "{err}");
        assert!(derive(&m, None, Some(0.0002), 1.0e9, 1.1e9, 0.2, Some(64_000_000)).is_ok());
    }
}
