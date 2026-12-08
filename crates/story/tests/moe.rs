//! STORY — the user runs a 30B mixture-of-experts Qwen on this desktop, cold from the SSD, reads the
//! answer, and reads which of its experts the answer needed: the kernel's page cache, read with
//! mincore(2) against the file's own tensor table, says which expert weights came off the disk.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-30B-A3B-Q8_0.gguf";

#[test]
fn a_person_runs_a_moe_qwen_and_reads_which_experts_it_needed() {
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let out_file = std::env::temp_dir().join(format!("lemur-moe-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-30b-a3b", "--max-tokens", "16", "--trace", "--cold"])
            .args(["--prompt", "What is the capital of France? Answer in one short sentence."])
            .arg("--trace-out")
            .arg(&out_file),
    )
    .wait();
    let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "lemur exited {:?}\n{stderr}", out.status);
    assert!(stdout.contains("Paris"), "no Paris in the answer: {stdout:?}");
    assert!(stderr.contains("experts"), "no experts line in the report:\n{stderr}");
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);

    let e = v.get("experts").unwrap_or_else(|| panic!("no experts in the report: {v}"));
    let per_layer: Vec<u64> = e["touched_per_layer"].as_array().expect("touched_per_layer").iter().map(|x| x.as_u64().unwrap()).collect();
    let total = e["experts_per_layer"].as_u64().expect("experts_per_layer");
    let used = e["used_per_token"].as_u64().expect("used_per_token");
    assert_eq!(per_layer.len(), 48, "Qwen3-30B-A3B has 48 layers: {e}");
    // Every layer routed every token to `used` experts, so it read at least that many — and no more
    // than it has. A witness that saw nothing, or everything, fails here.
    for (l, &t) in per_layer.iter().enumerate() {
        assert!(t >= used && t <= total, "layer {l}: {t} experts read, {used} used per token, {total} exist: {e}");
    }
    let touched: u64 = per_layer.iter().sum();
    assert!(touched < 48 * total, "every expert of every layer was read for a 16-token answer: {e}");

    // A second reading: the process's own block reads cover the expert bytes the page cache holds.
    let (touched_b, read_b) = (e["touched_bytes"].as_f64().unwrap(), v.pointer("/process/block_read_bytes").and_then(|x| x.as_f64()).unwrap());
    assert!(read_b >= 0.9 * touched_b, "the page cache holds {touched_b} expert bytes, the process read {read_b}: {v}");

    println!(
        "MoE — experts read per layer {:.1} of {total} (min {}, max {}) · {:.2} of {:.1} GiB of expert weights · {:.1} tok/s",
        touched as f64 / 48.0,
        per_layer.iter().min().unwrap(),
        per_layer.iter().max().unwrap(),
        touched_b / f64::from(1 << 30),
        e["expert_bytes"].as_f64().unwrap() / f64::from(1 << 30),
        v.pointer("/tokens/decode_tokens_per_s").and_then(|x| x.as_f64()).unwrap_or(0.0)
    );
}
