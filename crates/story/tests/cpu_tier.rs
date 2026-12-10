//! STORY — the user runs Qwen3 on the CPU and it decodes at the pace of the RAM the weights live in,
//! with the same text the GPU produces from the same weights.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

fn run(extra: &[&str], tag: &str) -> (serde_json::Value, String) {
    let out_file = std::env::temp_dir().join(format!("lemur-cpu-{}-{tag}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-0.6b", "--raw", "--ignore-eos", "--max-tokens", "96", "--trace"])
            .args(["--prompt", "The history of the printing press begins"])
            .args(extra)
            .arg("--trace-out")
            .arg(&out_file),
    )
    .wait();
    assert!(out.status.success(), "lemur {extra:?} exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);
    (v, String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn a_person_runs_qwen3_on_the_cpu_at_ram_speed() {
    // Stories that drop the model from the page cache share this file with every other run of
    // it, here and in other checkouts' gates: each takes the machine-wide lock on it.
    let _file = story::model_lock(MODEL_FILE);

    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let timed = story::quiet("the CPU's decode rate");
    let (cpu, cpu_text) = run(&["--vram", "0"], "cpu");
    let rate = cpu.pointer("/tokens/decode_tokens_per_s").and_then(|x| x.as_f64()).expect("decode rate");
    println!("CPU decode {rate:.1} tok/s");

    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if gpu_present {
        // The GPU path computes from the same weights by its own code: an oracle the CPU change cannot move.
        let (_, gpu_text) = run(&["--vram", "28"], "gpu");
        assert_eq!(cpu_text, gpu_text, "the CPU wrote different text from the GPU");
    } else {
        println!("SKIPPED — the GPU comparison: no NVIDIA GPU answers nvidia-smi on this machine");
    }

    // Calibrated on the development machine (16-thread desktop CPU, dual-channel DDR): a scalar Q8_0
    // dot product decoded 18.3 tok/s here, llama.cpp 63.5. At RAM speed lemur must clear 40.
    assert!(!timed || rate >= 40.0, "the CPU decoded at {rate:.1} tok/s; at RAM speed it clears 40");
}
