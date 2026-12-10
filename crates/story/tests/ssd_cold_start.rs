//! STORY — the user starts a Qwen from the SSD (`--cold`: the witness evicts the model file from the
//! page cache first) and reads what that cost — first-token time and bytes pulled off the SSD —
//! beside the same run warm.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

/// The run's trace, or why `--cold` refused to start it (see `cold_refused`).
fn traced(extra: &[&str], tag: &str) -> Result<serde_json::Value, String> {
    let out_file = std::env::temp_dir().join(format!("lemur-ssd-{}-{tag}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-0.6b", "--max-tokens", "24", "--trace"])
            .args(["--prompt", "What is the capital of France? Answer in one short sentence."])
            .args(extra)
            .arg("--trace-out")
            .arg(&out_file),
    )
    .wait();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if let Some(why) = cold_refused(out.status.success(), &stderr) {
        let _ = std::fs::remove_file(&out_file);
        return Err(why);
    }
    assert!(out.status.success(), "lemur {extra:?} exited {:?}\n{stdout}\n{stderr}", out.status);
    assert!(stdout.contains("Paris"), "{tag}: the answer did not name Paris:\n{stdout}");
    assert!(stderr.contains("page cache before"), "{tag}: no before-reading in the report:\n{stderr}");
    let v = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);
    Ok(v)
}

/// Why `--cold` refused, when it did: lemur will not call a start cold while another process maps the
/// model file. That is the machine being busy, not the story failing. Repeated from
/// `integration/tests/moe.rs` on purpose — two test binaries, no shared crate between them.
fn cold_refused(succeeded: bool, stderr: &str) -> Option<String> {
    const REFUSAL: &str = "cold start FAILED: ";
    if succeeded {
        return None;
    }
    stderr.lines().find_map(|l| l.split_once(REFUSAL).map(|(_, why)| why.trim().to_owned()))
}

#[test]
fn a_cold_start_refused_by_a_busy_page_cache_is_a_skip_and_nothing_else_is() {
    let refused = "lemur-trace: cold start FAILED: 27.4% of the model file is still in the page cache after eviction — another process maps it. Stop it, or run without --cold\n";
    let why = cold_refused(false, refused).expect("the refusal is a skip");
    assert!(why.starts_with("27.4% of the model file is still in the page cache"), "{why}");
    assert_eq!(cold_refused(true, refused), None, "a run that succeeded is not skipped");
    assert_eq!(cold_refused(false, "Error: no such model\n"), None, "another failure is not skipped");
}

fn n(v: &serde_json::Value, k: &str) -> f64 {
    v.pointer(k).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("{k} missing in {v}"))
}

#[test]
fn a_person_starts_qwen3_from_the_ssd_and_reads_what_it_cost() {
    // Stories that drop the model from the page cache share this file with every other run of
    // it, here and in other checkouts' gates: each takes the machine-wide lock on it.
    let _file = story::model_lock(MODEL_FILE);

    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    let size = std::fs::metadata(&path).unwrap().len() as f64;

    let cold = match traced(&["--cold", "--vram", "0"], "cold") {
        Ok(v) => v,
        Err(why) => return println!("SKIPPED — --cold refused: {why}"),
    };
    let warm = traced(&["--vram", "0"], "warm").unwrap_or_else(|why| panic!("a warm run cannot refuse a cold start: {why}"));

    // Cold: the file started (almost) out of RAM, and the run pulled it off the SSD.
    let before = n(&cold, "/weights/page_cache_before_bytes");
    assert!(before < 0.05 * size, "cold start began with {before} of {size} bytes cached: {cold}");
    let read = n(&cold, "/process/block_read_bytes");
    assert!(read >= 0.9 * size, "cold run read {read} of {size} bytes from the SSD: {cold}");

    // Warm, straight after: the file was in RAM, and next to nothing came off the SSD.
    assert!(n(&warm, "/weights/page_cache_before_bytes") >= 0.95 * size, "{warm}");
    assert!(n(&warm, "/process/block_read_bytes") < 0.05 * size, "{warm}");

    // The bytes above are what makes this a cold start, on any disk. The first-token times are
    // reported beside them, never compared: on a fast NVMe the 610 MiB costs less than the jitter
    // of start-up, so cold is not reliably slower there.
    let (fc, fw) = (n(&cold, "/timing/first_token_s"), n(&warm, "/timing/first_token_s"));
    println!("first token — cold {fc:.2} s ({:.0} MiB off the SSD) · warm {fw:.2} s", read / 1048576.0);
    assert!(fc > 0.0 && fw > 0.0, "a first-token time is missing: cold {fc} warm {fw}");
}
