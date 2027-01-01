//! Raw `extern "C"` exports for the WebAssembly module, mirroring
//! the hcurl classic ABI (`wasm/hcurl/src/ffi.rs`): size-prefixed
//! alloc/free, a captured last-error buffer, and `u32` out-slots for
//! freshly allocated response buffers. The difference is the session
//! shape — the host steps the solver in chunks so the worker can
//! report progress and cancel between chunks:
//!
//! ```text
//! ptr    = fdtd_solver_alloc(size_bytes)
//! fdtd_solver_free(ptr)
//! handle = fdtd_session_create(req_ptr, req_len)   // JSON request;
//!          // null on failure, message via fdtd_solver_last_error_*
//! done   = fdtd_session_step(handle, n)            // u32::MAX on error
//! total  = fdtd_session_total(handle)              // u32::MAX on error
//! status = fdtd_session_result(handle, out_ptr, out_len_ptr)
//!          // 0 = JSON response (or {"error": ...}) written to a
//!          // fresh alloc the host frees with fdtd_solver_free
//! status = fdtd_session_gpu_describe(handle, out_ptr, out_len_ptr)
//!          // same out-slot convention; JSON WebGPU descriptor
//!          // (or {"error": ...}) for a fresh, unstepped session
//! status = fdtd_session_import_probe(handle, ptr, n_steps, stride)
//!          // 0 = GPU probe record (n_steps × stride f32, ch0 = V,
//!          // ch1 = I) imported; -1 on error (last-error buffer)
//! fdtd_session_free(handle)
//! ```
//!
//! Panics are caught at the boundary where the platform allows
//! (`catch_unwind`; on `wasm32-unknown-unknown` panic=abort, so the
//! panic hook captures the message into the last-error buffer before
//! the trap, exactly as in hcurl).

use std::ffi::c_void;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::api::{Request, Session};

// ---------------------------------------------------------------------------
// Last-error capture (panic hook + ordinary API errors).
//
// Single-threaded WASM: no locking needed beyond the atomic length.
// ---------------------------------------------------------------------------

const LAST_ERROR_CAP: usize = 1024;
static mut LAST_ERROR_BUF: [u8; LAST_ERROR_CAP] = [0; LAST_ERROR_CAP];
static LAST_ERROR_LEN: AtomicUsize = AtomicUsize::new(0);

fn set_last_error(message: &str) {
    let bytes = message.as_bytes();
    let n = bytes.len().min(LAST_ERROR_CAP);
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            std::ptr::addr_of_mut!(LAST_ERROR_BUF).cast::<u8>(),
            n,
        );
    }
    LAST_ERROR_LEN.store(n, Ordering::SeqCst);
}

fn last_error_string() -> String {
    let n = LAST_ERROR_LEN.load(Ordering::SeqCst).min(LAST_ERROR_CAP);
    let bytes =
        unsafe { std::slice::from_raw_parts(std::ptr::addr_of!(LAST_ERROR_BUF).cast::<u8>(), n) };
    String::from_utf8_lossy(bytes).into_owned()
}

fn install_panic_hook() {
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    if INSTALLED.swap(true, Ordering::SeqCst) {
        return;
    }
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let payload = info
            .payload()
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| info.payload().downcast_ref::<String>().map(|s| s.as_str()))
            .unwrap_or("<non-string panic payload>");
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "<unknown location>".to_string());
        set_last_error(&format!("{location}: {payload}"));
        previous(info);
    }));
}

/// Byte length of the last error/panic message (0 if none).
#[no_mangle]
pub extern "C" fn fdtd_solver_last_error_len() -> usize {
    LAST_ERROR_LEN.load(Ordering::SeqCst)
}

/// Copy up to `cap` bytes of the last error message into `dst`;
/// returns bytes copied. Host allocates `dst` (e.g. via
/// [`fdtd_solver_alloc`]).
///
/// # Safety
/// `dst` must point to `cap` writable bytes.
#[no_mangle]
pub extern "C" fn fdtd_solver_last_error_copy(dst: *mut u8, cap: usize) -> usize {
    if dst.is_null() {
        return 0;
    }
    let n = LAST_ERROR_LEN.load(Ordering::SeqCst).min(cap);
    unsafe {
        std::ptr::copy_nonoverlapping(std::ptr::addr_of!(LAST_ERROR_BUF).cast::<u8>(), dst, n);
    }
    n
}

/// Allocate `size` bytes in WASM linear memory; returns null on OOM.
#[no_mangle]
pub extern "C" fn fdtd_solver_alloc(size: usize) -> *mut u8 {
    let total = match size.checked_add(8) {
        Some(t) => t,
        None => return std::ptr::null_mut(),
    };
    let layout = match std::alloc::Layout::from_size_align(total, 8) {
        Ok(l) => l,
        Err(_) => return std::ptr::null_mut(),
    };
    let raw = unsafe { std::alloc::alloc(layout) };
    if raw.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        (raw as *mut u64).write(total as u64);
        raw.add(8)
    }
}

/// Free a pointer previously returned by [`fdtd_solver_alloc`].
///
/// # Safety
/// `ptr` must be a live pointer from `fdtd_solver_alloc` (or null).
#[no_mangle]
pub extern "C" fn fdtd_solver_free(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let raw = ptr.sub(8);
        let total = (raw as *const u64).read() as usize;
        if let Ok(layout) = std::alloc::Layout::from_size_align(total, 8) {
            std::alloc::dealloc(raw, layout);
        }
    }
}

fn session_from_json(req_bytes: &[u8]) -> Result<Session, String> {
    let req: Request =
        serde_json::from_slice(req_bytes).map_err(|e| format!("invalid request JSON: {e}"))?;
    Session::new(&req)
}

/// Create a session from a JSON request (see [`crate::api`]).
/// Returns an opaque handle, or null on failure with the message in
/// the last-error buffer. Free with [`fdtd_session_free`].
///
/// # Safety
/// `req_ptr` must point to `req_len` readable bytes.
#[no_mangle]
pub extern "C" fn fdtd_session_create(req_ptr: *const u8, req_len: usize) -> *mut c_void {
    install_panic_hook();
    set_last_error("");
    let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if req_ptr.is_null() {
            return Err("null request pointer".to_string());
        }
        let req_bytes = unsafe { std::slice::from_raw_parts(req_ptr, req_len) };
        session_from_json(req_bytes)
    }));
    match outcome {
        Ok(Ok(session)) => Box::into_raw(Box::new(session)) as *mut c_void,
        Ok(Err(e)) => {
            set_last_error(&e);
            std::ptr::null_mut()
        }
        Err(_) => {
            // Panic hook already captured the message (native
            // catch_unwind path; on wasm the trap pre-empts this).
            if LAST_ERROR_LEN.load(Ordering::SeqCst) == 0 {
                set_last_error("solver panicked during session create");
            }
            std::ptr::null_mut()
        }
    }
}

/// Borrow the session behind `handle` (null → `None`).
///
/// # Safety
/// `handle` must be a live handle from [`fdtd_session_create`] (or
/// null), and no other borrow of it may be active.
unsafe fn session_mut<'a>(handle: *mut c_void) -> Option<&'a mut Session> {
    if handle.is_null() {
        None
    } else {
        Some(unsafe { &mut *(handle as *mut Session) })
    }
}

/// Run up to `n` more steps; returns steps done so far, or
/// `u32::MAX` on error (message in the last-error buffer).
///
/// # Safety
/// `handle` must be a live handle from [`fdtd_session_create`].
#[no_mangle]
pub extern "C" fn fdtd_session_step(handle: *mut c_void, n: u32) -> u32 {
    install_panic_hook();
    let outcome =
        std::panic::catch_unwind(AssertUnwindSafe(|| match unsafe { session_mut(handle) } {
            Some(session) => Ok(session.step_chunk(n as usize).0),
            None => Err("null session handle".to_string()),
        }));
    match outcome {
        Ok(Ok(done)) => done.min(u32::MAX as usize - 1) as u32,
        Ok(Err(e)) => {
            set_last_error(&e);
            u32::MAX
        }
        Err(_) => {
            if LAST_ERROR_LEN.load(Ordering::SeqCst) == 0 {
                set_last_error("solver panicked during step");
            }
            u32::MAX
        }
    }
}

/// Total steps requested for this session, or `u32::MAX` on error.
///
/// # Safety
/// `handle` must be a live handle from [`fdtd_session_create`].
#[no_mangle]
pub extern "C" fn fdtd_session_total(handle: *mut c_void) -> u32 {
    match unsafe { session_mut(handle) } {
        Some(session) => session.total_steps().min(u32::MAX as usize - 1) as u32,
        None => {
            set_last_error("null session handle");
            u32::MAX
        }
    }
}

/// Serialize the session's current result as JSON: the response
/// object on success, or `{"error": "..."}` if summarizing failed.
/// The bytes land in a fresh [`fdtd_solver_alloc`] buffer whose
/// pointer/length are written to the `u32` out-slots (host copies
/// out, then frees with [`fdtd_solver_free`]).
///
/// Returns 0 when a buffer was written, -1 on null out-slots, -2 on
/// allocation failure. Callable before the run completes (partial
/// record) and more than once — this is the live-snapshot path: it
/// neither consumes nor perturbs the session, so the host may read
/// a provisional result at chunk boundaries and keep stepping, and
/// the final result stays bit-identical to an uninterrupted run's.
/// No separate snapshot export is needed.
///
/// # Safety
/// `handle` must be a live handle from [`fdtd_session_create`];
/// `out_ptr` / `out_len_ptr` must be writable `u32` slots.
#[no_mangle]
pub extern "C" fn fdtd_session_result(
    handle: *mut c_void,
    out_ptr: *mut u32,
    out_len_ptr: *mut u32,
) -> i32 {
    install_panic_hook();
    if out_ptr.is_null() || out_len_ptr.is_null() {
        set_last_error("null out-slot pointer");
        return -1;
    }
    let outcome =
        std::panic::catch_unwind(AssertUnwindSafe(|| match unsafe { session_mut(handle) } {
            Some(session) => serde_json::to_vec(&session.finish())
                .map_err(|e| format!("response serialization failed: {e}")),
            None => Err("null session handle".to_string()),
        }));
    let bytes = match outcome {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(e)) => {
            set_last_error(&e);
            error_json(&e)
        }
        Err(_) => {
            let e = if LAST_ERROR_LEN.load(Ordering::SeqCst) == 0 {
                "solver panicked during result".to_string()
            } else {
                last_error_string()
            };
            error_json(&e)
        }
    };
    write_out_bytes(&bytes, out_ptr, out_len_ptr)
}

/// Copy `bytes` into a fresh [`fdtd_solver_alloc`] buffer and write
/// its pointer/length to the `u32` out-slots (host copies out, then
/// frees with [`fdtd_solver_free`]). Returns 0, or -2 on allocation
/// failure. Callers validate the out-slots are non-null first.
///
/// # Safety
/// `out_ptr` / `out_len_ptr` must be writable `u32` slots.
fn write_out_bytes(bytes: &[u8], out_ptr: *mut u32, out_len_ptr: *mut u32) -> i32 {
    let ptr = fdtd_solver_alloc(bytes.len());
    if ptr.is_null() {
        return -2; // host-visible OOM marker; no response buffer
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        out_ptr.write(ptr as u32);
        out_len_ptr.write(bytes.len() as u32);
    }
    0
}

/// Serialize the session's WebGPU descriptor as JSON (see
/// [`Session::gpu_descriptor_json`]): the descriptor object for a
/// fresh, unstepped session, or `{"error": "..."}` when the session
/// cannot be driven on the GPU. Same out-slot and return
/// conventions as [`fdtd_session_result`]: 0 when a buffer was
/// written, -1 on null out-slots, -2 on allocation failure.
///
/// # Safety
/// `handle` must be a live handle from [`fdtd_session_create`];
/// `out_ptr` / `out_len_ptr` must be writable `u32` slots.
#[no_mangle]
pub extern "C" fn fdtd_session_gpu_describe(
    handle: *mut c_void,
    out_ptr: *mut u32,
    out_len_ptr: *mut u32,
) -> i32 {
    install_panic_hook();
    if out_ptr.is_null() || out_len_ptr.is_null() {
        set_last_error("null out-slot pointer");
        return -1;
    }
    let outcome =
        std::panic::catch_unwind(AssertUnwindSafe(|| match unsafe { session_mut(handle) } {
            Some(session) => session.gpu_descriptor_json().map(String::into_bytes),
            None => Err("null session handle".to_string()),
        }));
    let bytes = match outcome {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(e)) => {
            set_last_error(&e);
            error_json(&e)
        }
        Err(_) => {
            let e = if LAST_ERROR_LEN.load(Ordering::SeqCst) == 0 {
                "solver panicked during gpu describe".to_string()
            } else {
                last_error_string()
            };
            error_json(&e)
        }
    };
    write_out_bytes(&bytes, out_ptr, out_len_ptr)
}

/// Serialize the session's grid preview as JSON (see
/// [`Session::grid_preview_json`]): dims, cells, dt, and graded
/// axis boundaries for the mesh view. Same out-slot conventions
/// as [`fdtd_session_result`].
///
/// # Safety
/// `handle` must be a live handle from [`fdtd_session_create`];
/// `out_ptr` / `out_len_ptr` must be writable `u32` slots.
#[no_mangle]
pub extern "C" fn fdtd_session_grid_preview(
    handle: *mut c_void,
    out_ptr: *mut u32,
    out_len_ptr: *mut u32,
) -> i32 {
    install_panic_hook();
    if out_ptr.is_null() || out_len_ptr.is_null() {
        set_last_error("null out-slot pointer");
        return -1;
    }
    let outcome =
        std::panic::catch_unwind(AssertUnwindSafe(|| match unsafe { session_mut(handle) } {
            Some(session) => Ok(session.grid_preview_json().into_bytes()),
            None => Err("null session handle".to_string()),
        }));
    let bytes = match outcome {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(e)) => {
            set_last_error(&e);
            error_json(&e)
        }
        Err(_) => {
            let e = if LAST_ERROR_LEN.load(Ordering::SeqCst) == 0 {
                "solver panicked during grid preview".to_string()
            } else {
                last_error_string()
            };
            error_json(&e)
        }
    };
    write_out_bytes(&bytes, out_ptr, out_len_ptr)
}

/// Import a WebGPU probe record into the session (see
/// [`Session::import_probe`]): `n_steps` samples of `stride` f32
/// channels at `ptr`, channel 0 = terminal voltage, channel 1 =
/// terminal current. Returns 0 on success, -1 on error (message in
/// the last-error buffer). A later [`fdtd_session_result`] then
/// reports engine `"fdtd-webgpu"` with `steps = n_steps`.
///
/// # Safety
/// `handle` must be a live handle from [`fdtd_session_create`];
/// `ptr` must point to `n_steps * stride` readable f32 values.
#[no_mangle]
pub extern "C" fn fdtd_session_import_probe(
    handle: *mut c_void,
    ptr: *const f32,
    n_steps: u32,
    stride: u32,
) -> i32 {
    install_panic_hook();
    let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let session = match unsafe { session_mut(handle) } {
            Some(session) => session,
            None => return Err("null session handle".to_string()),
        };
        if ptr.is_null() {
            return Err("null probe record pointer".to_string());
        }
        if stride < 2 {
            return Err(format!(
                "import_probe: stride must be >= 2 (v, i channels), got {stride}"
            ));
        }
        if n_steps as usize > session.total_steps() {
            return Err(format!(
                "import_probe: {n_steps} samples exceeds the requested {} steps",
                session.total_steps()
            ));
        }
        let len = (n_steps as usize)
            .checked_mul(stride as usize)
            .ok_or_else(|| "import_probe: n_steps * stride overflows usize".to_string())?;
        let record = unsafe { std::slice::from_raw_parts(ptr, len) };
        session.import_probe(record, stride as usize)?;
        Ok(())
    }));
    match outcome {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_last_error(&e);
            -1
        }
        Err(_) => {
            if LAST_ERROR_LEN.load(Ordering::SeqCst) == 0 {
                set_last_error("solver panicked during import probe");
            }
            -1
        }
    }
}

/// Import WebGPU-accumulated NTFF phasor sums into the session
/// (see [`Session::import_ntff`]): `len` f32 values at `ptr`
/// (samples × 4 comps × re/im) accumulated over `n_steps` steps.
/// Returns 0 on success, -1 on error (message in the last-error
/// buffer).
///
/// # Safety
/// `handle` must be a live handle from [`fdtd_session_create`];
/// `ptr` must point to `len` readable f32 values.
#[no_mangle]
pub extern "C" fn fdtd_session_import_ntff(
    handle: *mut c_void,
    ptr: *const f32,
    len: u32,
    n_steps: u32,
) -> i32 {
    install_panic_hook();
    let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let session = match unsafe { session_mut(handle) } {
            Some(session) => session,
            None => return Err("null session handle".to_string()),
        };
        if ptr.is_null() {
            return Err("null NTFF accumulator pointer".to_string());
        }
        let data = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
        session.import_ntff(data, n_steps as usize)?;
        Ok(())
    }));
    match outcome {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_last_error(&e);
            -1
        }
        Err(_) => {
            if LAST_ERROR_LEN.load(Ordering::SeqCst) == 0 {
                set_last_error("solver panicked during NTFF import");
            }
            -1
        }
    }
}

fn error_json(message: &str) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({ "error": message }))
        .unwrap_or_else(|_| br#"{"error":"serialization failed"}"#.to_vec())
}

/// Destroy a session handle (null is a no-op).
///
/// # Safety
/// `handle` must be a live handle from [`fdtd_session_create`] (or
/// null) and must not be used afterwards.
#[no_mangle]
pub extern "C" fn fdtd_session_free(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(handle as *mut Session));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn last_error() -> String {
        let len = fdtd_solver_last_error_len();
        let mut buf = vec![0u8; len];
        let n = fdtd_solver_last_error_copy(buf.as_mut_ptr(), len);
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }

    #[test]
    fn ffi_create_step_total_free_and_errors() {
        // Bad JSON → null handle + last_error.
        let bad = b"{not json";
        let handle = fdtd_session_create(bad.as_ptr(), bad.len());
        assert!(handle.is_null());
        assert!(
            last_error().contains("invalid request JSON"),
            "{}",
            last_error()
        );

        // Unknown preset → null handle + last_error.
        let req =
            br#"{"preset":"nope","f_start_mhz":1800,"f_stop_mhz":3000,"n_freq":13,"steps":10}"#;
        let handle = fdtd_session_create(req.as_ptr(), req.len());
        assert!(handle.is_null());
        assert!(last_error().contains("unknown preset"), "{}", last_error());

        // Null handle step/total report u32::MAX.
        assert_eq!(fdtd_session_step(std::ptr::null_mut(), 1), u32::MAX);
        assert_eq!(fdtd_session_total(std::ptr::null_mut()), u32::MAX);
        fdtd_session_free(std::ptr::null_mut());

        // Happy path: create / total / step / result / free. (The
        // result out-slots are u32 per the wasm ABI, so on a 64-bit
        // host we check status + length only and leak the buffer;
        // the JSON content itself is covered via api::Session.)
        let req =
            br#"{"preset":"snyder","f_start_mhz":1800,"f_stop_mhz":3000,"n_freq":13,"steps":10}"#;
        let handle = fdtd_session_create(req.as_ptr(), req.len());
        assert!(!handle.is_null(), "create failed: {}", last_error());
        assert_eq!(fdtd_session_total(handle), 10);
        assert_eq!(fdtd_session_step(handle, 4), 4);
        assert_eq!(fdtd_session_step(handle, 100), 10);

        let (mut out_ptr, mut out_len) = (0u32, 0u32);
        let status = fdtd_session_result(handle, &mut out_ptr, &mut out_len);
        assert_eq!(status, 0);
        assert!(out_len > 0);
        #[cfg(target_pointer_width = "32")]
        {
            let bytes =
                unsafe { std::slice::from_raw_parts(out_ptr as *const u8, out_len as usize) };
            let json: serde_json::Value = serde_json::from_slice(bytes).expect("json");
            assert_eq!(json["engine"], "fdtd-wasm");
            fdtd_solver_free(out_ptr as *mut u8);
        }
        // Null out-slots are an error, not a crash.
        assert_eq!(
            fdtd_session_result(handle, std::ptr::null_mut(), &mut out_len),
            -1
        );
        fdtd_session_free(handle);

        // WebGPU ABI: describe a fresh session, import a stride-4
        // probe record, then read the result back. (Same u32
        // out-slot caveat as above: content checks are 32-bit
        // only; the JSON shapes are covered via api::Session.)
        let handle = fdtd_session_create(req.as_ptr(), req.len());
        assert!(!handle.is_null(), "create failed: {}", last_error());
        let (mut out_ptr, mut out_len) = (0u32, 0u32);
        assert_eq!(
            fdtd_session_gpu_describe(handle, &mut out_ptr, &mut out_len),
            0
        );
        assert!(out_len > 0);
        #[cfg(target_pointer_width = "32")]
        {
            let bytes =
                unsafe { std::slice::from_raw_parts(out_ptr as *const u8, out_len as usize) };
            let json: serde_json::Value = serde_json::from_slice(bytes).expect("json");
            assert_eq!(json["version"], 1);
            assert_eq!(json["nx"], 255);
            assert_eq!(json["buffers"].as_array().expect("buffers").len(), 78);
            fdtd_solver_free(out_ptr as *mut u8);
        }
        assert_eq!(
            fdtd_session_gpu_describe(handle, std::ptr::null_mut(), &mut out_len),
            -1
        );

        // Import validation: null record, stride < 2, too many
        // samples, null handle — all -1 with a last-error message.
        let record: Vec<f32> = (0..5)
            .flat_map(|m| [0.01 * m as f32, 0.001 * m as f32, 0.0, 0.0])
            .collect();
        assert_eq!(
            fdtd_session_import_probe(handle, std::ptr::null(), 5, 4),
            -1
        );
        assert!(
            last_error().contains("null probe record"),
            "{}",
            last_error()
        );
        assert_eq!(fdtd_session_import_probe(handle, record.as_ptr(), 5, 1), -1);
        assert!(last_error().contains("stride"), "{}", last_error());
        assert_eq!(
            fdtd_session_import_probe(handle, record.as_ptr(), 11, 4),
            -1
        );
        assert!(last_error().contains("exceeds"), "{}", last_error());
        assert_eq!(
            fdtd_session_import_probe(std::ptr::null_mut(), record.as_ptr(), 5, 4),
            -1
        );

        // Happy-path import: 5 of the 10 requested steps.
        assert_eq!(fdtd_session_import_probe(handle, record.as_ptr(), 5, 4), 0);
        let (mut out_ptr, mut out_len) = (0u32, 0u32);
        assert_eq!(fdtd_session_result(handle, &mut out_ptr, &mut out_len), 0);
        assert!(out_len > 0);
        #[cfg(target_pointer_width = "32")]
        {
            let bytes =
                unsafe { std::slice::from_raw_parts(out_ptr as *const u8, out_len as usize) };
            let json: serde_json::Value = serde_json::from_slice(bytes).expect("json");
            assert_eq!(json["engine"], "fdtd-webgpu");
            assert_eq!(json["steps"], 5);
            fdtd_solver_free(out_ptr as *mut u8);
        }
        // Describing after the import (steps_done = 5) yields the
        // {"error": ...} form, still status 0 like result.
        assert_eq!(
            fdtd_session_gpu_describe(handle, &mut out_ptr, &mut out_len),
            0
        );
        assert!(out_len > 0);
        assert!(last_error().contains("already stepped"), "{}", last_error());
        #[cfg(target_pointer_width = "32")]
        {
            let bytes =
                unsafe { std::slice::from_raw_parts(out_ptr as *const u8, out_len as usize) };
            let json: serde_json::Value = serde_json::from_slice(bytes).expect("json");
            assert!(json["error"].as_str().unwrap().contains("already stepped"));
            fdtd_solver_free(out_ptr as *mut u8);
        }
        fdtd_session_free(handle);
    }

    #[test]
    fn ffi_alloc_free_roundtrip() {
        let ptr = fdtd_solver_alloc(64);
        assert!(!ptr.is_null());
        unsafe {
            std::ptr::write_bytes(ptr, 0xAB, 64);
            assert_eq!(*ptr, 0xAB);
            assert_eq!(*ptr.add(63), 0xAB);
        }
        fdtd_solver_free(ptr);
        fdtd_solver_free(std::ptr::null_mut());
    }
}
