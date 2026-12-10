//! STORY — the user places only some of a Qwen's layers in VRAM and puts the output head there too,
//! with `--vram-head`: the head is a quarter of Qwen3-0.6B's weights, and run on the CPU it is a
//! fixed cost on every token of a partial placement.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

fn traced(extra: &[&str], tag: &str) -> (serde_json::Value, String) {
    let out_file = std::env::temp_dir().join(format!("lemur-head-{}-{tag}.json", std::process::id()));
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
    let v = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);
    (v, String::from_utf8_lossy(&out.stdout).into_owned())
}

fn rate(v: &serde_json::Value) -> f64 {
    v.pointer("/tokens/decode_tokens_per_s").and_then(|x| x.as_f64()).expect("decode rate")
}

fn vram_mib(v: &serde_json::Value) -> f64 {
    v.pointer("/vram/peak_process_bytes").and_then(|x| x.as_f64()).expect("NVML reading") / f64::from(1 << 20)
}

#[test]
fn a_person_puts_the_output_head_in_vram_beside_some_of_the_layers() {
    // Stories that drop the model from the page cache share this file with every other run of
    // it, here and in other checkouts' gates: each takes the machine-wide lock on it.
    let _file = story::model_lock(MODEL_FILE);

    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let timed = story::quiet("the head in VRAM's rate");
    let (_, cpu_text) = traced(&["--vram", "0"], "cpu");
    // Three ALTERNATED pairs, compared by median: the card is shared, and one run slowed by
    // another process read the head at 1.00x once while its neighbours read 1.12-1.20x.
    let (mut parts, mut heads) = (Vec::new(), Vec::new());
    for i in 0..3 {
        let (part, part_text) = traced(&["--vram", "14"], &format!("part{i}"));
        let (head, head_text) = traced(&["--vram", "14", "--vram-head"], &format!("head{i}"));
        assert_eq!(part_text, cpu_text, "14 layers in VRAM wrote different text from the CPU");
        assert_eq!(head_text, cpu_text, "14 layers and the head in VRAM wrote different text from the CPU");
        parts.push(part);
        heads.push(head);
    }
    let (only, only_text) = traced(&["--vram", "0", "--vram-head"], "only");
    assert_eq!(only_text, cpu_text, "the head alone in VRAM wrote different text from the CPU");
    let (part, head) = (&parts[0], &heads[0]);

    // The head is the 151936 x 1024 token embedding at Q8_0: 158 MiB more on the card.
    let grew = vram_mib(head) - vram_mib(part);
    assert!((120.0..300.0).contains(&grew), "NVML saw {grew} MiB more with the head");

    let median = |runs: &[serde_json::Value]| {
        let mut r: Vec<f64> = runs.iter().map(rate).collect();
        r.sort_by(f64::total_cmp);
        r[r.len() / 2]
    };
    let (rp, rh, ro) = (median(&parts), median(&heads), rate(&only));
    println!("decode tok/s, median of 3 alternated — 14 layers in VRAM {rp:.1} · and the head {rh:.1} · the head alone {ro:.1} · VRAM +{grew:.0} MiB");
    // Measured, three runs: 14 layers 68.1-80.6 tok/s, with the head 89.4-91.9 — 1.14x to 1.31x.
    assert!(!timed || rh >= 1.08 * rp, "the head in VRAM decoded at {rh} tok/s, without it {rp}");
}
