//! Anchor validation for the FDTD-in-UI session API: Snyder preset
//! through `api::Session`, 1800–3000 MHz, 121 points, 170 000 steps
//! at the production default CFL 0.2 (dt = 4.102904e-14 s).
//!
//! Usage: `cargo run --release --example fdtd_api_snyder -- [steps]`
//! The optional step count overrides 170 000 (timing probes); the
//! summary JSON is printed at the end either way. Progress lines go
//! to stderr so stdout stays parseable JSON.
//! Env `FDTD_API_FAR_FIELD=1` requests the NTFF far-field pattern
//! at band centre (slice 6; widened domain margin, see api.rs);
//! `FDTD_API_FAR_FIELD_MHZ=<mhz>` picks the frequency instead.

use fdtd::api::{FarFieldRequest, Request, Session};

fn main() {
    let steps: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(170_000);
    let req = Request {
        preset: Some("snyder".into()),
        patch: None,
        model_ir: None,
        port_id: None,
        cell_size_m: None,
        f_start_mhz: 1800.0,
        f_stop_mhz: 3000.0,
        n_freq: 121,
        steps,
        cfl: None,
        far_field: match std::env::var("FDTD_API_FAR_FIELD_MHZ") {
            Ok(mhz) => Some(FarFieldRequest {
                frequency_mhz: Some(mhz.parse().expect("FDTD_API_FAR_FIELD_MHZ")),
            }),
            Err(_) if std::env::var_os("FDTD_API_FAR_FIELD").is_some() => {
                Some(FarFieldRequest { frequency_mhz: None })
            }
            Err(_) => None,
        },
    };

    let t0 = std::time::Instant::now();
    let mut session = Session::new(&req).expect("session create");
    eprintln!(
        "session built in {:.2}s; {} steps requested",
        t0.elapsed().as_secs_f64(),
        session.total_steps()
    );

    let chunk = 5_000usize;
    let t_run = std::time::Instant::now();
    loop {
        let (done, total) = session.step_chunk(chunk);
        let el = t_run.elapsed().as_secs_f64();
        eprintln!(
            "step {done}/{total}  ({el:.1}s, {:.1} steps/s)",
            done as f64 / el.max(1e-9)
        );
        if done >= total {
            break;
        }
    }
    let el = t_run.elapsed().as_secs_f64();
    eprintln!(
        "run wall: {el:.1}s ({:.1} steps/s); 170k-step estimate: {:.1}s",
        steps as f64 / el.max(1e-9),
        el * 170_000.0 / steps as f64
    );

    let resp = session.finish();
    println!(
        "{}",
        serde_json::to_string_pretty(&resp).expect("serialize response")
    );
}
