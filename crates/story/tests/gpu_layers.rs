//! STORY — the user puts a Qwen's layers in VRAM with `--vram N`, and reads, beside the CPU run, how
//! fast it went and how much VRAM the DRIVER says lemur held — never the runtime's own count.

use std::path::Path;
use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

fn traced(extra: &[&str]) -> (serde_json::Value, String) {
    let out_file = std::env::temp_dir().join(format!("lemur-gpu-{}-{}.json", std::process::id(), extra.join("_")));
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
    assert!(stdout.contains("Paris"), "{extra:?}: the answer did not name Paris:\n{stdout}");
    let v = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);
    (v, stdout.into_owned())
}

fn n(v: &serde_json::Value, k: &str) -> f64 {
    v.pointer(k).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("{k} missing in {v}"))
}

/// Bytes of the tensors a plan of `layers` GPU layers places in VRAM, read from the file's own table.
fn placed_bytes(path: &Path, layers: usize, n_layer: usize) -> u64 {
    let buf = std::fs::read(path).unwrap();
    let g = lemur::gguf::parse(&buf).unwrap();
    g.tensors
        .iter()
        .filter(|t| t.dims.len() == 2)
        .filter(|t| match t.name.strip_prefix("blk.") {
            Some(rest) => rest.split('.').next().unwrap().parse::<usize>().unwrap() < layers,
            None => layers >= n_layer && (t.name == "output.weight" || t.name == "token_embd.weight"),
        })
        .map(|t| t.bytes as u64)
        .sum()
}

#[test]
fn a_person_puts_qwen3_layers_in_vram_and_the_driver_agrees() {
    // Stories that drop the model from the page cache share this file with every other run of
    // it, here and in other checkouts' gates: each takes the machine-wide lock on it.
    let _file = story::model_lock(MODEL_FILE);

    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }

    let (cpu, cpu_text) = traced(&["--vram", "0"]);
    assert_eq!(n(&cpu, "/vram/peak_process_bytes"), 0.0, "the CPU run held VRAM: {cpu}");

    let (half, half_text) = traced(&["--vram", "14"]);
    let (all, all_text) = traced(&["--vram", "28"]);

    // The CPU path is the reference: a placement moves where the arithmetic runs, not the answer.
    assert_eq!(half_text, cpu_text, "14 layers in VRAM answered differently from the CPU");
    assert_eq!(all_text, cpu_text, "all layers in VRAM answered differently from the CPU");
    let (h, a) = (n(&half, "/vram/peak_process_bytes"), n(&all, "/vram/peak_process_bytes"));
    let (want_h, want_a) = (placed_bytes(&path, 14, 28) as f64, placed_bytes(&path, 28, 28) as f64);

    // The driver's count covers at least the weights placed, and the CUDA context is not a model:
    // allow it 512 MiB above the weights before calling the placement wrong.
    let slack = 512.0 * 1024.0 * 1024.0;
    assert!(h >= want_h && h <= want_h + slack, "14 layers: NVML {h}, placed weights {want_h}: {half}");
    assert!(a >= want_a && a <= want_a + slack, "28 layers: NVML {a}, placed weights {want_a}: {all}");
    assert!(a > h, "all layers held no more VRAM than half: {a} vs {h}");

    // What the move bought, measured from the stream.
    let (rc, ra) = (n(&cpu, "/tokens/decode_tokens_per_s"), n(&all, "/tokens/decode_tokens_per_s"));
    println!("decode tok/s — CPU {rc:.1} · 14 layers in VRAM {:.1} · all in VRAM {ra:.1}", n(&half, "/tokens/decode_tokens_per_s"));
    // A VRAM layer runs whole on the device, so the copy tax is gone: the copy-taxed path decoded
    // 55 tok/s, about 1x the CPU's 54-58. On-device against the CPU: 204.0 against 85.2 (2.39x) on
    // the desktop, 173.1 against 82.2 (2.11x) on the server. 1.5x refuses a copy tax on both, with
    // room for the CPU to get faster.
    assert!(ra >= 1.5 * rc, "all layers in VRAM decoded under 1.5x the CPU, as a copy tax would: {ra} vs {rc}");
}

fn paragraph(vram: &str) -> String {
    let out = Run::spawn(Command::new(lemur_bin()).args([
        "run", "--model", "qwen3-0.6b", "--max-tokens", "96", "--vram", vram,
        "--prompt", "The history of the printing press begins",
    ]))
    .wait();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "lemur --vram {vram} exited {:?}\n{stdout}", out.status);
    stdout
}

#[test]
fn a_paragraph_decoded_on_the_gpu_reads_word_for_word_as_on_the_cpu() {
    // A one-sentence answer has wide margins; a paragraph is long enough for any difference in the
    // arithmetic to change a word, which is what makes the CPU an exact reference for the GPU.
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let (cpu, gpu) = (paragraph("0"), paragraph("28"));
    let at = cpu.chars().zip(gpu.chars()).take_while(|(a, b)| a == b).count();
    assert!(cpu.len() > 300, "the CPU paragraph is too short to be a reference:\n{cpu}");
    assert_eq!(gpu, cpu, "the GPU paragraph left the CPU's at char {at}");
}
