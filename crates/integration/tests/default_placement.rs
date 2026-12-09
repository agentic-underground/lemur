//! INTEGRATION — a person runs the 30B mixture-of-experts Qwen with no flags and no placement file,
//! on a machine with a GPU, and it decodes on the card: lemur sizes the VRAM layers and the experts
//! it gives the card from the card's free memory, instead of leaving the whole model on the CPU.

use std::process::Command;
use story::{lemur_bin, model, model_lock, Run};

const MODEL_FILE: &str = "Qwen3-30B-A3B-Q8_0.gguf";

/// The run's stderr line `lemur: experts in decode — chosen N, in VRAM N, ...`, as (chosen, in VRAM).
fn decode_line(stderr: &str) -> Option<(u64, u64)> {
    let line = stderr.lines().find(|l| l.starts_with("lemur: experts in decode — "))?;
    let after = |key: &str| -> Option<u64> {
        let rest = &line[line.find(key)? + key.len()..];
        rest.trim_start().split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
    };
    Some((after("chosen")?, after("in VRAM")?))
}

#[test]
fn a_person_runs_the_30b_with_no_flags_and_it_decodes_on_the_card() {
    let _file = model_lock(MODEL_FILE);
    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    if !Command::new("nvidia-smi").arg("-L").output().is_ok_and(|o| o.status.success()) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let placement = path.with_extension("placement.json");
    if placement.exists() {
        return println!("SKIPPED — {} exists, so a run without flags is not the plain case", placement.display());
    }
    let trace = std::env::temp_dir().join(format!("lemur-default-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&trace);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-30b-a3b", "--raw", "--ignore-eos", "--max-tokens", "64", "--experts-file", "none", "--trace"])
            .args(["--prompt", "The three primary colours are"])
            .arg("--trace-out")
            .arg(&trace),
    )
    .wait();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "a plain run exited {:?}\n{stderr}", out.status);
    // The person is told what was chosen, and from what.
    let fit = stderr.lines().find(|l| l.starts_with("lemur: fitted ")).unwrap_or_else(|| panic!("no line says what was fitted to the card\n{stderr}"));
    println!("{fit}");
    assert!(fit.contains(" layers + ") && fit.contains(" GiB experts to ") && fit.contains(" MiB free"), "{fit}");
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&trace).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&trace);

    // The witness's account: NVML saw the run hold memory on a card, and more than attention and
    // the router alone (~1.3 GiB): experts went to the card too.
    let devices = v["vram"]["devices"].as_array().map_or(0, Vec::len);
    let peak_mib = v.pointer("/vram/peak_process_bytes").and_then(|x| x.as_f64()).unwrap_or(0.0) / 1048576.0;
    let rate = v.pointer("/tokens/decode_tokens_per_s").and_then(|x| x.as_f64()).unwrap_or(0.0);
    println!("plain run — {rate:.1} tok/s, NVML saw {peak_mib:.0} MiB on {devices} card(s)");
    assert!(devices >= 1, "a plain run with a GPU present held nothing on any card: it ran on the CPU\n{stderr}");
    assert!(peak_mib > 4096.0, "a plain run held {peak_mib:.0} MiB of VRAM: the experts did not go to the card\n{stderr}");
    // lemur's own account agrees: most of decode's expert choices ran on the card.
    let (chosen, in_vram) = decode_line(&stderr).unwrap_or_else(|| panic!("no decode expert line: the run gave the experts no VRAM\n{stderr}"));
    assert!(2 * in_vram >= chosen, "only {in_vram} of {chosen} decode expert choices ran in VRAM\n{stderr}");
}
