//! STORY — the user runs a long generation, on the CPU and with every layer in VRAM, and reads what
//! each token of context costs in memory — measured by the kernel (RSS) and the driver (NVML) —
//! beside the arithmetic: 2 · layers · kv_heads · head_dim · 4 bytes.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

fn traced(extra: &[&str], tokens: usize, tag: &str) -> serde_json::Value {
    let out_file = std::env::temp_dir().join(format!("lemur-kv-{}-{tag}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-0.6b", "--raw", "--ignore-eos", "--trace"])
            .args(["--prompt", "Once upon a time, in a forest at the edge of the world,"])
            .args(["--max-tokens", &tokens.to_string()])
            .args(extra)
            .arg("--trace-out")
            .arg(&out_file),
    )
    .wait();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "lemur {extra:?} exited {:?}\n{stderr}", out.status);
    assert!(stderr.contains("per token of context"), "{tag}: no cache line in the report:\n{stderr}");
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);
    assert_eq!(v.pointer("/tokens/generated").and_then(|x| x.as_u64()), Some(tokens as u64), "{tag}: {v}");
    v
}

fn n(v: &serde_json::Value, k: &str) -> f64 {
    v.pointer(k).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("{k} missing in {v}"))
}

/// 2 · layers · kv_heads · head_dim · 4 — from the file's own metadata.
fn kv_bytes_per_token(path: &std::path::Path) -> f64 {
    let buf = std::fs::read(path).unwrap();
    let g = lemur::gguf::parse(&buf).unwrap();
    let u = |k: &str| g.get(k).and_then(|v| v.as_u64()).unwrap_or_else(|| panic!("no {k}")) as f64;
    2.0 * u("qwen3.block_count") * u("qwen3.attention.head_count_kv") * u("qwen3.attention.key_length") * 4.0
}

/// The model's layers, from the file's own metadata.
fn layers(path: &std::path::Path) -> f64 {
    let buf = std::fs::read(path).unwrap();
    let g = lemur::gguf::parse(&buf).unwrap();
    g.get("qwen3.block_count").and_then(|v| v.as_u64()).expect("no qwen3.block_count") as f64
}

/// STORY — the user runs a long CPU generation with the default f16 cache, and with `--kv-f32`, the
/// reference, which `--help` says the default's output may differ from; the kernel sees each token
/// of context cost the default half what it costs f32: the two runs' anonymous memory grows per
/// token in the ratio of the caches. A ratio, because both runs' slopes are read the same way and
/// read low the same way (0.93 and 0.83 of their arithmetic on both machines), and the end-of-run
/// totals are not reliable: on the server the f32 run's ended 25 MB under what its own growth implies.
#[test]
fn a_person_halves_what_each_token_of_context_costs_with_an_f16_cache() {
    let help = Command::new(lemur_bin()).args(["run", "--help"]).output().expect("lemur run --help");
    let help = String::from_utf8_lossy(&help.stdout);
    let flag = help.split("\n\n").find(|p| p.contains("--kv-f32")).unwrap_or_else(|| panic!("no --kv-f32 in run --help:\n{help}"));
    assert!(flag.contains("may differ"), "--kv-f32's help does not say the default's output may differ from it:\n{flag}");

    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let tokens = 500;
    let f32 = traced(&["--vram", "0", "--kv-f32"], tokens, "cpu-f32");
    let f16 = traced(&["--vram", "0"], tokens, "cpu-f16");
    let ratio = n(&f16, "/process/anon_growth_per_token_bytes") / n(&f32, "/process/anon_growth_per_token_bytes");
    println!("default f16 cache: anonymous memory grew {ratio:.3} of the --kv-f32 run's per token");
    // ~0.45 on both machines. A cache written whole at the start reads ~0; a default that changes
    // nothing reads ~1.
    assert!((0.35..=0.65).contains(&ratio), "the default cache grew {ratio:.3} of --kv-f32's per token, an f16 cache is half:\nf32 {f32}\nf16 {f16}");
}

#[test]
fn a_person_reads_what_each_token_of_context_costs_and_where() {
    // Stories that drop the model from the page cache share this file with every other run of
    // it, here and in other checkouts' gates: each takes the machine-wide lock on it.
    let _file = story::model_lock(MODEL_FILE);

    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    let per_tok = kv_bytes_per_token(&path);

    // CPU: the cache is in RAM, so anonymous memory grows by it, a page per layer per token. Where
    // transparent huge pages are `always`, a buffer the kernel backs with 2 MiB pages is faulted
    // 512 tokens at a time, the first block before the window opens: on a 32-thread server 12 of
    // the 56 K/V buffers did, and the window read 0.751 of the arithmetic with 52 MiB in huge
    // pages, against 0.957 with 28 MiB. So memory in huge pages is credited to the window, and
    // only to its lower bound: without huge pages the credit is zero and the check is unchanged.
    let tokens = 500;
    // The arithmetic is the f32 reference's, so these runs ask for it; the default is f16, below.
    let cpu = traced(&["--vram", "0", "--kv-f32"], tokens, "cpu");
    let ram = n(&cpu, "/process/anon_growth_per_token_bytes");
    let huge = cpu.pointer("/process/anon_huge_bytes").and_then(|x| x.as_f64()).unwrap_or(0.0);
    let credit = huge / tokens as f64;
    println!("CPU cache — RSS grew {:.3} of the arithmetic per token · {:.0} MiB of anonymous memory in huge pages", ram / per_tok, huge / f64::from(1 << 20));
    assert!(ram + credit >= 0.85 * per_tok, "CPU: RSS grew {ram} per token (+{credit:.0} in huge pages), the cache is {per_tok}: {cpu}");
    assert!(ram <= 1.15 * per_tok, "CPU: RSS grew {ram} per token, the cache is {per_tok}: {cpu}");

    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — the VRAM half: no NVIDIA GPU answers nvidia-smi on this machine");
    }
    // All in VRAM: the cache is in VRAM, reserved once for every position the run can reach, so
    // NVML sees no growth while it decodes, and RAM none either. What a run reserves is the
    // arithmetic for its positions: a 1100-token run peaks above a 64-token one by the arithmetic
    // for the 1036 positions between, give or take the driver's 2 MiB granule on each of the
    // layers' K and V buffers. A cache grown as the context grew read ~0.54 of the arithmetic
    // per token here, and peaked at 1.39-1.46x it.
    let timed = story::quiet("a long context's decode rate");
    let gpu = traced(&["--vram", "28", "--kv-f32"], 1100, "gpu");
    let vram = n(&gpu, "/vram/growth_per_token_bytes");
    assert!(vram.abs() < 0.1 * per_tok, "VRAM grew {vram} per token while decoding; the cache is reserved up front ({per_tok} per token): {gpu}");
    let ram_gpu = n(&gpu, "/process/anon_growth_per_token_bytes");
    assert!(ram_gpu < 0.2 * per_tok, "with every layer in VRAM, RAM still grew {ram_gpu} per token: {gpu}");
    let short = traced(&["--vram", "28", "--kv-f32"], 64, "gpu-short");
    let peak = |v: &serde_json::Value| n(v, "/vram/peak_process_bytes");
    let granules = 2.0 * layers(&path) * f64::from(2 << 20);
    let (reserved, want) = (peak(&gpu) - peak(&short), 1036.0 * per_tok);
    println!("VRAM reserved for 1036 more positions — {:.1} MiB, the arithmetic {:.1} MiB", reserved / f64::from(1 << 20), want / f64::from(1 << 20));
    assert!((reserved - want).abs() <= granules, "1036 more positions reserved {reserved} bytes, the arithmetic is {want}: {gpu}");
    // The default f16 cache on the card: the same run reserves half of it.
    let f16 = traced(&["--vram", "28"], 1100, "gpu-f16");
    let halved = peak(&gpu) - peak(&f16);
    let half = (n(&gpu, "/tokens/prompt") + 1100.0) * per_tok / 2.0;
    println!("default f16 cache on the card — {:.1} MiB less VRAM than --kv-f32, half the cache is {:.1} MiB", halved / f64::from(1 << 20), half / f64::from(1 << 20));
    assert!((halved - half).abs() <= granules, "the default cache saved {halved} bytes of VRAM against --kv-f32, half the cache is {half}: {f16}");

    // A long context decodes at the pace of a short one: attention over the cache keeps up.
    let (r_long, r_short) = (n(&gpu, "/tokens/decode_tokens_per_s"), n(&short, "/tokens/decode_tokens_per_s"));
    println!("decode all in VRAM — 64 tokens {r_short:.1} tok/s · 1100 tokens {r_long:.1} tok/s");
    assert!(!timed || r_long >= 0.75 * r_short, "1100 tokens of context decoded at {r_long} tok/s, a short answer at {r_short}");

    println!(
        "KV cache per token — arithmetic {:.1} KiB · CPU run, RAM {:.1} KiB · VRAM run, VRAM {:.1} KiB, RAM {:.1} KiB",
        per_tok / 1024.0,
        ram / 1024.0,
        vram / 1024.0,
        ram_gpu / 1024.0
    );
}
