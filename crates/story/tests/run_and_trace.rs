//! STORY — the user runs a small Qwen on this machine, watches the answer stream, and then reads
//! a report of how fast it went and where the weights lived, taken by lemur-trace from the kernel.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

#[test]
fn a_person_runs_qwen3_and_reads_where_it_lived() {
    // Stories that drop the model from the page cache share this file with every other run of
    // it, here and in other checkouts' gates: each takes the machine-wide lock on it.
    let _file = story::model_lock(MODEL_FILE);

    let model_path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => {
            println!("{skip}");
            return;
        }
    };
    let trace_out = std::env::temp_dir().join(format!("lemur-story-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&trace_out);

    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-0.6b", "--max-tokens", "24", "--trace", "--vram", "0"])
            .args(["--prompt", "What is the capital of France? Answer in one short sentence."])
            .arg("--trace-out")
            .arg(&trace_out),
    )
    .wait();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "lemur exited {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}", out.status);

    // The answer streamed to stdout, and it is the right one.
    assert!(stdout.contains("Paris"), "the answer did not name Paris:\n{stdout}");

    // The human report went to stderr, so stdout is the answer and nothing else.
    assert!(stderr.contains("lemur-trace"), "no trace report on stderr:\n{stderr}");
    assert!(!stdout.contains("lemur-trace"), "the report leaked into the answer:\n{stdout}");

    // The machine-readable report is an EFFECT: a file the witness wrote.
    let report: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&trace_out).unwrap_or_else(|e| panic!("no trace file {}: {e}", trace_out.display())),
    )
    .expect("trace file is JSON");
    let _ = std::fs::remove_file(&trace_out);
    let n = |k: &str| report.pointer(k).and_then(|v| v.as_f64()).unwrap_or_else(|| panic!("{k} missing in {report}"));

    assert!(n("/tokens/generated") >= 2.0, "{report}");
    assert!(n("/process/rss_file_bytes") > 0.0, "the last /proc reading was not of a live process: {report}");
    assert!(n("/tokens/decode_tokens_per_s") > 0.0, "{report}");
    assert!(n("/timing/first_token_s") > 0.0, "{report}");

    // Where the weights sat. The file size is read here, independently of the witness.
    let size = std::fs::metadata(&model_path).unwrap().len() as f64;
    assert_eq!(n("/weights/file_bytes"), size, "{report}");
    let resident = n("/weights/resident_in_process_bytes");
    assert!(resident > 0.0 && resident <= size, "resident {resident} of {size}: {report}");
    let cached = n("/weights/page_cache_bytes");
    assert_eq!(cached + n("/weights/ssd_only_bytes"), size, "{report}");
    assert!(n("/process/peak_rss_bytes") >= resident, "{report}");
    // the process figures are from the reading where the weights were mapped
    assert!(n("/process/rss_file_bytes") >= resident, "{report}");
}

#[test]
fn a_person_times_one_token_and_still_reads_where_the_weights_lived() {
    // A run that stops at its first token tears down as the token arrives, so the witness must
    // have read the weights' residency before then, not only once decoding has begun.
    let _file = story::model_lock(MODEL_FILE);
    let model_path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => {
            println!("{skip}");
            return;
        }
    };
    let trace_out = std::env::temp_dir().join(format!("lemur-story-one-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&trace_out);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-0.6b", "--vram", "0", "--raw", "--max-tokens", "1", "--trace"])
            .args(["--prompt", "The history of the printing press begins"])
            .arg("--trace-out")
            .arg(&trace_out),
    )
    .wait();
    assert!(out.status.success(), "lemur exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    let report: serde_json::Value = serde_json::from_slice(&std::fs::read(&trace_out).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&trace_out);
    let n = |k: &str| report.pointer(k).and_then(|v| v.as_f64()).unwrap_or_else(|| panic!("{k} missing in {report}"));
    assert_eq!(n("/tokens/generated"), 1.0, "{report}");
    let size = std::fs::metadata(&model_path).unwrap().len() as f64;
    assert_eq!(n("/weights/file_bytes"), size, "{report}");
    let resident = n("/weights/resident_in_process_bytes");
    assert!(resident > 0.0 && resident <= size, "resident {resident} of {size}: {report}");
}

#[test]
fn a_person_reads_the_first_token_time_without_the_trace() {
    // The clock a running server's user waits on — from the model ready to the first token — with
    // no witness process sampling the run.
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        println!("{skip}");
        return;
    }
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-0.6b", "--vram", "0", "--raw", "--ignore-eos", "--max-tokens", "8"])
            .args(["--prompt", "The history of the printing press begins"]),
    )
    .wait();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "lemur exited {:?}\n{stderr}", out.status);
    let line = stderr.lines().find(|l| l.starts_with("lemur: timing")).unwrap_or_else(|| panic!("no timing line:\n{stderr}"));
    let secs = |after: &str| -> f64 {
        let rest = line.split(after).nth(1).unwrap_or_else(|| panic!("no '{after}' in: {line}"));
        rest.trim_start().split(' ').next().unwrap().parse().unwrap_or_else(|e| panic!("{e}: {line}"))
    };
    let first = secs("ready → first token");
    assert!(first > 0.0 && first < 60.0, "{line}");
    assert!(secs("decode") > 0.0, "8 tokens decode at a rate: {line}");
}

/// The trace of a run with `RAYON_NUM_THREADS=threads`, wholly on the CPU.
fn traced_with_threads(threads: usize) -> serde_json::Value {
    let trace_out = std::env::temp_dir().join(format!("lemur-story-threads-{}-{threads}.json", std::process::id()));
    let _ = std::fs::remove_file(&trace_out);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .env("RAYON_NUM_THREADS", threads.to_string())
            .args(["run", "--model", "qwen3-0.6b", "--vram", "0", "--raw", "--ignore-eos", "--max-tokens", "96", "--trace"])
            .args(["--prompt", "The history of the printing press begins"])
            .arg("--trace-out")
            .arg(&trace_out),
    )
    .wait();
    assert!(out.status.success(), "lemur exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    let report = serde_json::from_slice(&std::fs::read(&trace_out).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&trace_out);
    report
}

#[test]
fn a_person_sets_the_thread_count_and_the_trace_reports_the_threads_that_worked() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    for threads in [4, 8] {
        let report = traced_with_threads(threads);
        let n = |k: &str| report.pointer(k).and_then(|v| v.as_f64()).unwrap_or_else(|| panic!("{k} missing in {report}"));
        // Counted by the witness from the kernel's per-thread CPU time, not told by lemur.
        assert_eq!(n("/cpu/busy_threads"), threads as f64, "RAYON_NUM_THREADS={threads}: {report}");
        let cores = n("/cpu/cores");
        assert!(cores > 0.5 * threads as f64 && cores <= threads as f64 + 0.5, "RAYON_NUM_THREADS={threads}: {cores} cores");
    }
}
