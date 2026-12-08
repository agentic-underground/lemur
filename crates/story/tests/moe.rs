//! STORY — the user runs a 30B mixture-of-experts Qwen on this desktop, cold from the SSD, reads the
//! answer, and reads which of its experts the answer needed: the kernel's page cache, read with
//! mincore(2) against the file's own tensor table, says which expert weights came off the disk.

use std::process::Command;
use story::{lemur_bin, model, model_lock, Run};

const MODEL_FILE: &str = "Qwen3-30B-A3B-Q8_0.gguf";

/// The cold story reads the page cache over this file, so no other run may read it meanwhile —
/// from this binary or from a gate in another checkout: every story here holds the machine-wide
/// lock on it for its whole run.
fn exclusive() -> std::fs::File {
    model_lock(MODEL_FILE)
}

/// Where a run with `--vram-experts` keeps the experts' use counts: beside the model.
fn experts_file() -> Option<std::path::PathBuf> {
    model(MODEL_FILE).ok().map(|p| p.with_extension("experts.json"))
}

/// The use counts are removed before and after a story, so no story reads another's.
struct Fresh(Option<std::path::PathBuf>);
impl Fresh {
    fn new() -> Fresh {
        let f = experts_file();
        if let Some(p) = &f {
            let _ = std::fs::remove_file(p);
        }
        Fresh(f)
    }
}
impl Drop for Fresh {
    fn drop(&mut self) {
        if let Some(p) = &self.0 {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn warm(extra: &[&str], tokens: usize, tag: &str) -> (serde_json::Value, String) {
    let out_file = std::env::temp_dir().join(format!("lemur-moe-{}-{tag}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-30b-a3b", "--raw", "--ignore-eos", "--trace"])
            .args(["--max-tokens", &tokens.to_string()])
            .args(["--prompt", "The three primary colours are"])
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
fn a_person_splits_a_moe_qwen_between_vram_and_ram() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let (cpu, cpu_text) = warm(&["--vram", "0"], 32, "cpu");
    let (split, split_text) = warm(&["--vram", "48"], 32, "split");
    assert_eq!(split_text, cpu_text, "the split answered differently from the CPU");

    // Every layer's attention (Q, K, V, O ≈ 20 MB at Q8_0) and router (1 MB, F32), times 48, plus the
    // 331 MB head: ~1281 MiB of weights, and a CUDA context on top. The experts (28.7 GiB) stay in RAM.
    let vram = split.pointer("/vram/peak_process_bytes").and_then(|x| x.as_f64()).expect("NVML reading") / f64::from(1 << 20);
    assert!((1281.0..2048.0).contains(&vram), "NVML saw {vram} MiB for the split: {split}");

    let n = |v: &serde_json::Value| v.pointer("/tokens/decode_tokens_per_s").and_then(|x| x.as_f64()).unwrap();
    let (rc, rs) = (n(&cpu), n(&split));
    println!("MoE split — CPU {rc:.1} tok/s · attention, router and head in VRAM {rs:.1} tok/s · {vram:.0} MiB VRAM");
    // With the AVX2 CPU path, warm: CPU 10.1-10.2 tok/s, split 13.0-13.3 — 1.29-1.30x.
    assert!(rs >= 1.15 * rc, "the split decoded at {rs} tok/s, the CPU at {rc}");
}

#[test]
fn a_person_gives_the_card_to_the_experts_a_run_uses() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let _counts = Fresh::new();
    // Three ALTERNATED pairs, compared by median: the CPU runs the experts the card does not hold, so
    // a gate's other work slows one run and not its neighbour. One pair read 1.13x at load 9.
    // Each cache run starts empty and records nothing (--experts-file none), so no run is warmed by
    // the counts of the one before it.
    let (mut splits, mut caches) = (Vec::new(), Vec::new());
    for i in 0..3 {
        let (split, split_text) = warm(&["--vram", "48"], 128, &format!("split{i}"));
        let (cache, cache_text) = warm(&["--vram", "48", "--vram-experts", "8", "--experts-file", "none"], 128, &format!("cache{i}"));
        assert_eq!(cache_text, split_text, "with experts in VRAM the text changed");
        splits.push(split);
        caches.push(cache);
    }

    // The split holds ~1418 MiB; up to 8 GiB of experts join it as they are first used. A cache that
    // never filled reads like the split, and one past its budget reads over 1418 + 8192 + slack.
    let mib = |v: &serde_json::Value| v.pointer("/vram/peak_process_bytes").and_then(|x| x.as_f64()).expect("NVML") / f64::from(1 << 20);
    let (vs, vc) = (mib(&splits[0]), mib(&caches[0]));
    assert!(vc >= vs + 2048.0 && vc <= vs + 8192.0 + 512.0, "NVML: split {vs} MiB, with the expert cache {vc} MiB");

    let median = |runs: &[serde_json::Value]| {
        let mut r: Vec<f64> = runs.iter().map(|v| v.pointer("/tokens/decode_tokens_per_s").and_then(|x| x.as_f64()).unwrap()).collect();
        r.sort_by(f64::total_cmp);
        r[r.len() / 2]
    };
    let (rs, rc) = (median(&splits), median(&caches));
    println!("MoE expert cache, median of 3 alternated — split {rs:.1} tok/s, {vs:.0} MiB · with 8 GiB of experts in VRAM {rc:.1} tok/s, {vc:.0} MiB");
    assert!(rc >= 1.2 * rs, "the expert cache decoded at {rc} tok/s, the split at {rs}");
}

#[test]
fn a_person_runs_a_moe_twice_and_the_card_already_holds_the_hot_experts() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let counts = Fresh::new();
    let path = counts.0.clone().expect("model path");
    let args = ["--vram", "48", "--vram-experts", "8"];
    let (first, first_text) = warm(&args, 128, "use1");

    // The run left every expert's use count beside the model: 8 experts in each of 48 layers for
    // every token through the model — the prompt's and all but the last generated one.
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).expect("the use counts beside the model")).expect("json");
    let uses = v["uses"].as_array().expect("uses per layer");
    assert_eq!(uses.len(), 48, "{v}");
    let total: u64 = uses.iter().flat_map(|l| l.as_array().expect("a layer").iter()).map(|n| n.as_u64().expect("a count")).sum();
    assert!(total >= 48 * 8 * 127, "{total} expert uses recorded");

    let (second, second_text) = warm(&args, 128, "use2");
    assert_eq!(second_text, first_text, "the second run wrote different text");
    let n = |v: &serde_json::Value| v.pointer("/tokens/decode_tokens_per_s").and_then(|x| x.as_f64()).unwrap();
    let (r1, r2) = (n(&first), n(&second));
    println!("MoE placement by use — first run {r1:.1} tok/s · second, hot experts loaded from {total} recorded uses, {r2:.1} tok/s");
    assert!(r2 >= 1.1 * r1, "the second run decoded at {r2} tok/s, the first at {r1}");
}

#[test]
fn a_person_keeps_the_expert_counts_where_they_choose_or_nowhere() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let beside = Fresh::new();
    let beside = beside.0.clone().expect("model path");
    let mine = std::env::temp_dir().join(format!("lemur-experts-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&mine);
    let mine_s = mine.to_str().expect("a UTF-8 temp path").to_owned();

    let (_, chosen_text) = warm(&["--vram", "48", "--vram-experts", "2", "--experts-file", &mine_s], 16, "mine");
    assert!(mine.is_file(), "no counts at {}", mine.display());
    assert!(!beside.exists(), "counts were written beside the model as well: {}", beside.display());
    let _ = std::fs::remove_file(&mine);

    let (_, none_text) = warm(&["--vram", "48", "--vram-experts", "2", "--experts-file", "none"], 16, "none");
    assert!(!mine.exists() && !beside.exists(), "--experts-file none wrote counts");
    assert_eq!(none_text, chosen_text, "the counts file changed the text");
}

#[test]
fn a_person_runs_a_moe_qwen_and_reads_which_experts_it_needed() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let out_file = std::env::temp_dir().join(format!("lemur-moe-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-30b-a3b", "--max-tokens", "16", "--trace", "--cold", "--vram", "0"])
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
