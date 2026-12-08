//! STORY — the user leaves the last N layers of a Qwen on the SSD (`--ssd N`: dropped from RAM after
//! every use), and reads what each token then costs in SSD bytes and in tokens/s, beside all-in-RAM.

use std::path::Path;
use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

fn traced(extra: &[&str], tag: &str) -> serde_json::Value {
    let out_file = std::env::temp_dir().join(format!("lemur-ssdl-{}-{tag}.json", std::process::id()));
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
    assert!(out.status.success(), "lemur {extra:?} exited {:?}\n{stdout}\n{stderr}", out.status);
    assert!(stdout.contains("Paris"), "{tag}: the answer did not name Paris:\n{stdout}");
    assert!(stderr.contains("per token"), "{tag}: no per-token SSD line in the report:\n{stderr}");
    let v = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);
    v
}

fn n(v: &serde_json::Value, k: &str) -> f64 {
    v.pointer(k).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("{k} missing in {v}"))
}

/// Bytes of the weight matrices in layers `from..`, read from the file's own tensor table.
fn layer_bytes_from(path: &Path, from: usize) -> u64 {
    let buf = std::fs::read(path).unwrap();
    let g = lemur::gguf::parse(&buf).unwrap();
    g.tensors
        .iter()
        .filter(|t| t.dims.len() == 2)
        .filter_map(|t| {
            let i: usize = t.name.strip_prefix("blk.")?.split('.').next()?.parse().ok()?;
            (i >= from).then_some(t.bytes as u64)
        })
        .sum()
}

#[test]
fn a_person_leaves_qwen3_layers_on_the_ssd_and_reads_the_price_per_token() {
    // Stories that drop the model from the page cache share this file with every other run of
    // it, here and in other checkouts' gates: each takes the machine-wide lock on it.
    let _file = story::model_lock(MODEL_FILE);

    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    let ram = traced(&["--vram", "0"], "ram");
    let ssd = traced(&["--ssd", "14"], "ssd");

    let want = layer_bytes_from(&path, 28 - 14) as f64;
    let per_tok = n(&ssd, "/process/ssd_read_per_token_bytes");
    assert!(
        per_tok >= 0.8 * want && per_tok <= 1.3 * want,
        "14 layers on the SSD: read {per_tok} bytes per token, the layers hold {want}: {ssd}"
    );
    let ram_per_tok = n(&ram, "/process/ssd_read_per_token_bytes");
    assert!(ram_per_tok < 0.01 * want, "the all-in-RAM run read {ram_per_tok} per token: {ram}");

    let (tr, ts) = (n(&ram, "/tokens/decode_tokens_per_s"), n(&ssd, "/tokens/decode_tokens_per_s"));
    println!(
        "decode — all in RAM {tr:.1} tok/s · 14 layers on the SSD {ts:.1} tok/s, {:.0} MiB off the SSD per token",
        per_tok / 1048576.0
    );
    assert!(ts < tr, "leaving layers on the SSD cost nothing: {ts} vs {tr}");
}
