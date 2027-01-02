//! Parity check: Snyder geometry as parametric-builder ModelIR
//! (coax port, general derivation) vs the frozen Snyder preset,
//! at matched record length (same physical time: model-IR steps
//! scale by the dt ratio). Prints both summaries as JSON lines.
//!
//! Usage: `cargo run --release --example fdtd_model_ir_snyder -- [preset_steps]`
//! Default preset_steps = 30 000 (the UI panel default).

use fdtd::api::{Request, Session};

fn snyder_model_ir() -> fdtd::model_ir::ModelIr {
    let port = if std::env::var("LUMPED").is_ok() {
        serde_json::json!({"id": "feed", "kind": "lumpedPort",
            "positive": [-0.0065384, 0, 0.001575],
            "negative": [-0.0065384, 0, 0], "impedance_ohms": 50})
    } else {
        serde_json::json!({"id": "feed", "kind": "coaxPort", "center": [-0.0065384, 0],
             "ground_z_m": 0, "pin_top_z_m": 0.001575, "impedance_ohms": 50})
    };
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
        "ports": [port],
        "boundaries": [{"kind": "radiation", "padding_m": 0.03}],
        "meshHints": []
    }))
    .expect("snyder model json")
}

fn run(label: &str, req: &Request) -> fdtd::api::Response {
    let t0 = std::time::Instant::now();
    let mut session = Session::new(req).expect("session create");
    let build_s = t0.elapsed().as_secs_f64();
    let t_run = std::time::Instant::now();
    loop {
        let (done, total) = session.step_chunk(5_000);
        if done >= total {
            break;
        }
    }
    let resp = session.finish();
    eprintln!(
        "{label}: build {build_s:.2}s, run {:.1}s, {} cells, {} steps, dt {:.4e}, record {:.3} ns",
        t_run.elapsed().as_secs_f64(),
        resp.cells,
        resp.steps,
        resp.dt_s,
        resp.steps as f64 * resp.dt_s * 1e9
    );
    resp
}

fn main() {
    let preset_steps: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(30_000);
    let cell_size_m: Option<f64> = std::env::args().nth(2).and_then(|s| s.parse().ok());

    let preset_req = Request {
        preset: Some("snyder".into()),
        patch: None,
        model_ir: None,
        port_id: None,
        cell_size_m: None,
        f_start_mhz: 2250.0,
        f_stop_mhz: 2550.0,
        n_freq: 61,
        steps: preset_steps,
        cfl: None,
        far_field: None,
        max_cells: None,
    };
    // SKIP_PRESET=1: model-IR only, steps taken as model steps
    // directly (CPU stepping is ~5 steps/s at this mesh, so the
    // preset half is the expensive half; its anchor is on record).
    let skip_preset = std::env::var("SKIP_PRESET").is_ok();
    let preset = if skip_preset {
        None
    } else {
        Some(run("preset", &preset_req))
    };

    // Probe the derived dt with a 1-step session, then scale steps
    // for the same physical record length.
    let probe_req = Request {
        preset: None,
        patch: None,
        model_ir: Some(snyder_model_ir()),
        port_id: None,
        cell_size_m,
        f_start_mhz: 2250.0,
        f_stop_mhz: 2550.0,
        n_freq: 61,
        steps: 1,
        cfl: None,
        far_field: None,
        max_cells: None,
    };
    let probe = Session::new(&probe_req).expect("probe session");
    let model_steps = match &preset {
        Some(p) => ((preset_steps as f64 * p.dt_s) / probe.finish().dt_s).round() as usize,
        None => preset_steps,
    };
    drop(probe);

    let model_req = Request {
        steps: model_steps,
        ..probe_req
    };
    let model = run("model_ir", &model_req);

    let mut rows: Vec<(&str, &fdtd::api::Response)> = Vec::new();
    if let Some(p) = &preset {
        rows.push(("preset", p));
    }
    rows.push(("model_ir", &model));
    for (label, resp) in rows {
        println!(
            "{}",
            serde_json::json!({
                "label": label,
                "cells": resp.cells,
                "steps": resp.steps,
                "dt_s": resp.dt_s,
                "resonant_frequency_mhz": resp.resonant_frequency_mhz,
                "rin_ohms": resp.rin_ohms,
                "s11min_db": resp.s11min_db,
                "bandwidth_mhz": resp.bandwidth_mhz,
                "tail_ratio": resp.tail_ratio,
                "points": resp.points.iter().step_by(10).map(|p| {
                    serde_json::json!([p.frequency_mhz, p.impedance_real_ohms, p.impedance_imag_ohms, p.s11_db])
                }).collect::<Vec<_>>(),
            })
        );
    }
}
