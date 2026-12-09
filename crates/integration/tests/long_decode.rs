//! INTEGRATION — a person gives the 30B on one card a long document, asks about one fact in it, and
//! reads a long answer, with lemur's defaults: the answer finds the fact, and each token after a
//! 5.7k-token document comes at least 10% faster than with the f32 reference cache (`--kv-f32`).

use std::process::Command;
use story::{lemur_bin, model, model_lock, Run};

const MODEL_FILE: &str = "Qwen3-30B-A3B-Q8_0.gguf";

/// About 22 tokens a sentence, the same every run, with the fact in the middle and the question at
/// the end, so the raw continuation is the fact.
fn document(sentences: usize, fact: u64) -> String {
    let mut s = String::new();
    for i in 1..=sentences {
        if i == sentences / 2 {
            s.push_str(&format!("The number the lemur must remember is {fact}. "));
        }
        s.push_str(&format!("On day {i} the lemur read page {i} of the manual and wrote down what it learned. "));
    }
    s.push_str("\n\nQuestion: what is the number the lemur must remember?\nAnswer: the number the lemur must remember is");
    s
}

/// The document, from a file, at the profile's placement: the trace and the text.
fn read(doc: &str, tokens: usize, extra: &[&str], tag: &str) -> (serde_json::Value, String) {
    let (v, text, _) = read_err(doc, tokens, "20480", extra, tag);
    (v, text)
}

/// `read` with a context of `ctx` and `extra` flags, and what the run said on stderr.
fn read_err(doc: &str, tokens: usize, ctx: &str, extra: &[&str], tag: &str) -> (serde_json::Value, String, String) {
    let dir = std::env::temp_dir();
    let file = dir.join(format!("lemur-long-decode-{}-{tag}.txt", std::process::id()));
    std::fs::write(&file, doc).expect("write the document");
    let file_s = file.to_str().expect("a UTF-8 temp path").to_owned();
    let out_file = dir.join(format!("lemur-long-decode-{}-{tag}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-30b-a3b", "--raw", "--ignore-eos", "--trace"])
            .args(["--vram", "48", "--vram-experts", "8", "--experts-file", "none", "--ctx", ctx])
            .args(["--prompt-file", &file_s, "--max-tokens", &tokens.to_string()])
            .args(extra)
            .arg("--trace-out")
            .arg(&out_file),
    )
    .wait();
    let _ = std::fs::remove_file(&file);
    assert!(out.status.success(), "lemur exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);
    (v, String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// Free MiB the 32k story's pinned placement needs: 8 GiB of experts, the f16 cache for 32768
/// positions (3072 MiB), 1353 MiB of layers, head and scratch (a 3060's NVML peak when it ran out:
/// 10 602 − 6 177 of experts − 3 072 of cache), and the 512 MiB the fit leaves the driver.
const PINNED_32K_MIB: f64 = 8192.0 + 3072.0 + 1353.0 + 512.0;

/// The free MiB of the card a run's layers go on: CUDA's device 0 in PCI order, so the first card
/// `CUDA_VISIBLE_DEVICES` names, by nvidia-smi's index. None without a reading. Repeats lemur-cli's
/// `tune::card_free_mib`, which a test cannot link: a drift here only changes when this story skips.
fn card_free_mib() -> Option<f64> {
    let device: u64 = match std::env::var("CUDA_VISIBLE_DEVICES") {
        Err(_) => 0,
        Ok(v) => v.split(',').next()?.trim().parse().ok()?,
    };
    let o = Command::new("nvidia-smi").args(["--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]).output().ok()?;
    String::from_utf8_lossy(&o.stdout).lines().find_map(|l| {
        let (i, free) = l.split_once(',')?;
        (i.trim().parse::<u64>().ok()? == device).then(|| free.trim().parse().ok()).flatten()
    })
}

/// The VRAM the expert cache holds at the end, from `lemur: experts — …, holding N (M MiB)`.
fn experts_held_bytes(stderr: &str) -> f64 {
    let line = stderr.lines().find(|l| l.starts_with("lemur: experts — ")).unwrap_or_else(|| panic!("no expert-cache line:\n{stderr}"));
    let mib: f64 = line.rsplit('(').next().and_then(|r| r.split(' ').next()).and_then(|n| n.parse().ok()).unwrap_or_else(|| panic!("no held MiB in {line:?}"));
    mib * f64::from(1 << 20)
}

/// INTEGRATION — a person fits the 30B to a 3090 for a 32k-token run: the KV cache is reserved once,
/// for every position the run can reach, so the run's VRAM peak is what a short run's is plus the
/// f16 cache's arithmetic for the positions between (2 · 48 layers · 4 KV heads · 128 · 2 bytes
/// each), and 256 MiB — the prompt's chunk buffers among it — whatever experts each run holds. A
/// cache grown as the context grew peaked at 1.39-1.46x its arithmetic.
#[test]
fn a_person_fits_the_30b_for_32k_tokens_and_its_cache_costs_its_arithmetic() {
    let _file = model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    // The placement is pinned, so a card with less free memory than it needs is away, not wrong.
    let need = PINNED_32K_MIB;
    match card_free_mib() {
        Some(free) if free < need => {
            return println!("SKIPPED — the card has {free:.0} MiB free; 48 layers + 8 GiB of experts at 32768 positions need {need:.0} MiB");
        }
        None => return println!("SKIPPED — nvidia-smi names no free memory for the card CUDA_VISIBLE_DEVICES selects"),
        Some(_) => {}
    }
    let n = |v: &serde_json::Value, k: &str| v.pointer(k).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("{k} missing in {v}"));
    let (short, _, short_err) = read_err(&document(20, 1074164), 4, "32768", &[], "fit-short");
    // ~25 tokens a sentence past day 999 (730 sentences read as 18 035 tokens), so 1240 stay under
    // the 32768-position context with 64 to decode.
    let (long, long_text, long_err) = read_err(&document(1240, 8853369), 64, "32768", &[], "fit-32k");
    let positions = |v: &serde_json::Value, gen: f64| n(v, "/tokens/prompt") + gen;
    let (ps, pl) = (positions(&short, 4.0), positions(&long, 64.0));
    assert!(pl >= 29000.0, "the long run reaches {pl} positions; the story is about 32k");
    assert!(long_text.contains("8853369"), "at {pl} positions the answer lost the fact: {:?}", &long_text[..long_text.len().min(200)]);
    let per_pos = 2.0 * 48.0 * 4.0 * 128.0 * 2.0;
    let mib = f64::from(1 << 20);
    let rest = |v: &serde_json::Value, err: &str| n(v, "/vram/peak_process_bytes") - experts_held_bytes(err);
    let (grew, kv) = (rest(&long, &long_err) - rest(&short, &short_err), (pl - ps) * per_pos);
    println!("30B fit for 32k — {pl} positions: VRAM past the experts grew {:.0} MiB over a {ps}-position run; the f16 cache for the positions between is {:.0} MiB", grew / mib, kv / mib);
    assert!(grew <= kv + 256.0 * mib, "{pl} positions took {:.0} MiB more than {ps}, the f16 cache for them is {:.0} MiB (+256 allowed)", grew / mib, kv / mib);
    // An f32 cache, or one grown as the context grew, overshoots the bound above; the bound below
    // says the cache for the run's positions was reserved, and is not hiding outside NVML's view.
    assert!(grew >= kv - 256.0 * mib, "{pl} positions took only {:.0} MiB more than {ps}; their f16 cache is {:.0} MiB", grew / mib, kv / mib);
}

#[test]
#[ignore = "PENDING: split-K decode attention — the f16 cache alone decoded 1.04x --kv-f32 here"]
fn a_person_asks_the_30b_about_a_long_document_and_the_answer_comes_quickly() {
    let _file = model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let n = |v: &serde_json::Value, k: &str| v.pointer(k).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("{k} missing in {v}"));

    // 16k: the fact is found at the length the f16 cache matters most.
    let (long, long_text) = read(&document(730, 6155709), 16, &[], "16k");
    let long_tokens = n(&long, "/tokens/prompt");
    assert!(long_tokens >= 15000.0, "the long document is {long_tokens} tokens; the story is about 16k");
    assert!(long_text.contains("6155709"), "at {long_tokens} tokens the answer lost the fact: {long_text:?}");

    // 5.7k, three documents with three facts, each read with the default cache and with the f32
    // reference, alternated so the machine's drift lands on both: every answer finds its fact, and
    // the default's median decode rate is set against the reference's on the same documents. The
    // bar is a ratio because the rate is the document's: these decode at ~28 tok/s on f32 where
    // the profile's prompt of lemur's docs decoded at 40.1, at the same placement.
    let (mut fast, mut slow) = (Vec::new(), Vec::new());
    let mut tokens = 0.0;
    for (i, fact) in [1074164u64, 8853369, 7792148].into_iter().enumerate() {
        for (arm, extra) in [("f32", &["--kv-f32"][..]), ("default", &[][..])] {
            let (v, text) = read(&document(235, fact), 256, extra, &format!("6k{i}-{arm}"));
            tokens = n(&v, "/tokens/prompt");
            assert!(text.contains(&fact.to_string()), "{arm}: at {tokens} tokens the answer lost the fact {fact}: {:?}", &text[..text.len().min(200)]);
            let into = if arm == "f32" { &mut slow } else { &mut fast };
            into.push(n(&v, "/tokens/decode_tokens_per_s"));
        }
    }
    assert!((5000.0..6500.0).contains(&tokens), "the short document is {tokens} tokens; the bar is set at 5.7k");
    let median = |r: &mut Vec<f64>| {
        r.sort_by(f64::total_cmp);
        r[1]
    };
    let (rf, rs) = (median(&mut fast), median(&mut slow));
    println!("30B long document — {long_tokens} tokens: fact found · {tokens} tokens: decode default {fast:?}, --kv-f32 {slow:?} tok/s, medians {rf:.1} / {rs:.1} = {:.3}x", rf / rs);
    // On a binary whose card cache is f32 either way, both arms are the same run and the ratio is
    // ~1.0. lemur 3687fe4's f16 cache alone read 29.2 against 28.1 (1.04x, two holds).
    assert!(rf >= 1.10 * rs, "after {tokens} tokens the default decoded at {rf:.1} tok/s, --kv-f32 at {rs:.1}: {:.3}x, the bar is 1.10x", rf / rs);
}
