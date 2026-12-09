//! INTEGRATION — a person gives the 30B on one card a long document, asks about one fact in it, and
//! reads a long answer: the answer finds the fact, and, on a card that holds ~8 GiB of experts,
//! each token after a 5.7k-token document comes at least 10% faster than from the build before
//! (`LEMUR_BASE_BIN`).
//!
//! The runs pin `--vram 48 --vram-experts 8`: on the 3090 that stands in for the budget a 12 GB card
//! (a 3060) fits for itself. It is NOT the 3090's default — fitted to the 3090, the 30B holds 19 GiB
//! of experts and only 6.6% of decode's expert uses on these documents run on the CPU, against 53%
//! here (long-ops residency_probe_174332.log).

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

/// The 0.6B's continuation of the document, wholly on the card, by `bin`: a run that repeats itself
/// to the byte, where the 30B's experts split between card and CPU by timing and do not.
fn small_text(bin: &std::path::Path, doc: &str, tokens: usize, tag: &str) -> String {
    let file = std::env::temp_dir().join(format!("lemur-long-decode-{}-{tag}.txt", std::process::id()));
    std::fs::write(&file, doc).expect("write the document");
    let out = Run::spawn(
        Command::new(bin)
            .args(["run", "--model", "qwen3-0.6b", "--vram", "28", "--raw", "--ignore-eos", "--ctx", "20480"])
            .args(["--max-tokens", &tokens.to_string()])
            .arg("--prompt-file")
            .arg(&file),
    )
    .wait();
    let _ = std::fs::remove_file(&file);
    assert!(out.status.success(), "the 0.6B exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// `read` with a context of `ctx` and `extra` flags, and what the run said on stderr.
fn read_err(doc: &str, tokens: usize, ctx: &str, extra: &[&str], tag: &str) -> (serde_json::Value, String, String) {
    run_doc(&lemur_bin(), doc, tokens, ctx, extra, tag)
}

/// The document read by `bin`, at the profile's placement unless `extra` names `--vram-experts`.
fn run_doc(bin: &std::path::Path, doc: &str, tokens: usize, ctx: &str, extra: &[&str], tag: &str) -> (serde_json::Value, String, String) {
    let dir = std::env::temp_dir();
    let file = dir.join(format!("lemur-long-decode-{}-{tag}.txt", std::process::id()));
    std::fs::write(&file, doc).expect("write the document");
    let file_s = file.to_str().expect("a UTF-8 temp path").to_owned();
    let out_file = dir.join(format!("lemur-long-decode-{}-{tag}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(bin)
            .args(["run", "--model", "qwen3-30b-a3b", "--raw", "--ignore-eos", "--trace"])
            .args(["--vram", "48", "--experts-file", "none", "--ctx", ctx])
            .args(if extra.contains(&"--vram-experts") { &[][..] } else { &["--vram-experts", "8"][..] })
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

/// `lemur: experts in decode — chosen N, in VRAM M, …`: decode's expert uses served from the card.
fn decode_in_vram(stderr: &str) -> u64 {
    let line = stderr.lines().find(|l| l.starts_with("lemur: experts in decode — ")).unwrap_or_else(|| panic!("no decode expert line:\n{stderr}"));
    line.split(", ")
        .find_map(|f| f.strip_prefix("in VRAM "))
        .and_then(|n| n.trim().parse().ok())
        .unwrap_or_else(|| panic!("no VRAM count in {line:?}"))
}

/// END TO END, on a card that holds ~8 GiB of experts (the pinned budget above): after a 5.7k-token
/// document, each token comes at least 10% faster than from `LEMUR_BASE_BIN`, the build of the main
/// this change sits on, because the experts the card holds follow what decode chooses rather than
/// what the prompt chose (at this budget ~53% of decode's expert uses ran on the CPU).
///
/// What must not move: every fact is found, at 16k and on each document, by both builds; this build
/// answers the same document identically twice, holding the same experts (the residency stays
/// deterministic); and the answers no residency touches — the 0.6B wholly on the card, the 30B with
/// every expert on the CPU — are the base's word for word. The 30B at the pinned placement is
/// held to itself, not to the base: an expert moved between card and CPU runs on other arithmetic,
/// so its text may change with the residency (fixed prices moved it from 2f07d8d9 to f8c7a7ea).
///
/// Anything else between that main and this build counts too, so the base is this change's parent.
///
/// PENDING, closed for the 3060 as measured. Long prompts weighed as 32 tokens' worth with a margin
/// of 5 passed here on the 3090 (1.245x at the pin) and were reverted after the real 3060, with a
/// different PCIe link, CPU or budget, lost at its fitted default of 8 GiB: decode 0.858x (story)
/// and 0.931x (code), 3 alternated pairs each; its copies rose 473 to 1 219. Traced at that default,
/// a decode copy there costs 2.36-2.40 ms against 0.100-0.107 ms a CPU expert use, at gen 1 x16
/// under load (every busy sample), so a swap must win back 23-25 uses. A copy-cost gate at that
/// price, replayed over the traces, predicts 0.986x to 1.002x: nothing clears noise. On that card
/// decode CPU experts are ~21 of 44 ms a token (long-ops choice-trace-3060, gate-3060).
#[test]
#[ignore = "PENDING: on the 3060 a copy costs 23-25 CPU expert uses (2.4 ms vs 0.1 ms at gen 1 x16 under load); no copy-cost gate clears noise"]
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
    let base = std::env::var_os("LEMUR_BASE_BIN").map(std::path::PathBuf::from).unwrap_or_else(|| {
        panic!("set LEMUR_BASE_BIN to the lemur built from the main this change sits on: the bar is a ratio to it")
    });
    assert!(model("Qwen3-0.6B-Q8_0.gguf").is_ok(), "the word-for-word check needs Qwen3-0.6B-Q8_0.gguf in LEMUR_MODELS");

    // 16k: the fact is found.
    let (long, long_text) = read(&document(730, 6155709), 16, &[], "16k");
    let long_tokens = n(&long, "/tokens/prompt");
    assert!(long_tokens >= 15000.0, "the long document is {long_tokens} tokens; the story is about 16k");
    assert!(long_text.contains("6155709"), "at {long_tokens} tokens the answer lost the fact: {long_text:?}");

    // What no residency touches is the base's, to the byte: the 0.6B wholly on the card, and the
    // 30B with every expert on the CPU (four runs of each of two builds matched, long-ops
    // attn-repeat-37bc2e1 30c).
    for (i, fact) in [1074164u64, 8853369].into_iter().enumerate() {
        let doc = document(235, fact);
        let (tb, tn) = (small_text(&base, &doc, 256, &format!("small{i}-base")), small_text(&lemur_bin(), &doc, 256, &format!("small{i}-new")));
        let k = tb.chars().zip(tn.chars()).take_while(|(a, b)| a == b).count();
        assert!(tn == tb, "the 0.6B's answer is not the base's word for word, from char {k}:\n  base: {:?}\n  this: {:?}", tb.chars().skip(k.saturating_sub(40)).take(120).collect::<String>(), tn.chars().skip(k.saturating_sub(40)).take(120).collect::<String>());
    }
    let doc = document(235, 7792148);
    let cpu = ["--vram-experts", "0"];
    let (_, tb, _) = run_doc(&base, &doc, 256, "8192", &cpu, "cpu-experts-base");
    let (_, tn, _) = run_doc(&lemur_bin(), &doc, 256, "8192", &cpu, "cpu-experts-new");
    let k = tb.chars().zip(tn.chars()).take_while(|(a, b)| a == b).count();
    assert!(tn == tb, "the 30B (experts on the CPU) is not the base's word for word, from char {k}:\n  base: {:?}\n  this: {:?}", tb.chars().skip(k.saturating_sub(40)).take(120).collect::<String>(), tn.chars().skip(k.saturating_sub(40)).take(120).collect::<String>());

    // 5.7k, three documents with three facts, each read by the base build and by this one,
    // alternated so the machine's drift lands on both: every answer finds its fact, and the median
    // of the three pairs' rate ratios is the bar. The first document is read by this build twice:
    // the same text, the same experts on the card.
    let mut ratios = Vec::new();
    let mut tokens = 0.0;
    for (i, fact) in [1074164u64, 8853369, 7792148].into_iter().enumerate() {
        let doc = document(235, fact);
        let (vb, tb, eb) = run_doc(&base, &doc, 256, "20480", &[], &format!("6k{i}-base"));
        let (vn, tn, en) = run_doc(&lemur_bin(), &doc, 256, "20480", &[], &format!("6k{i}-new"));
        tokens = n(&vn, "/tokens/prompt");
        assert!(tn.contains(&fact.to_string()), "at {tokens} tokens the answer lost the fact {fact}: {:?}", &tn[..tn.len().min(200)]);
        assert!(tb.contains(&fact.to_string()), "at {tokens} tokens the base lost the fact {fact}: {:?}", &tb[..tb.len().min(200)]);
        let (rb, rn) = (n(&vb, "/tokens/decode_tokens_per_s"), n(&vn, "/tokens/decode_tokens_per_s"));
        let (hb, hn) = (decode_in_vram(&eb), decode_in_vram(&en));
        println!("document {i}: base {rb:.2} tok/s ({hb} decode expert uses on the card), this {rn:.2} tok/s ({hn}) = {:.3}x", rn / rb);
        ratios.push(rn / rb);
        if i == 0 {
            let (_, again, ea) = run_doc(&lemur_bin(), &doc, 256, "20480", &[], "6k0-again");
            let k = tn.chars().zip(again.chars()).take_while(|(a, b)| a == b).count();
            assert!(again == tn, "this build answered the same document two ways, from char {k}");
            assert_eq!(decode_in_vram(&ea), hn, "this build held different experts reading the same document twice");
        }
    }
    assert!((5000.0..6500.0).contains(&tokens), "the short document is {tokens} tokens; the bar is set at 5.7k");
    ratios.sort_by(f64::total_cmp);
    let ratio = ratios[1];
    println!("30B long document — {long_tokens} tokens: fact found · {tokens} tokens: decode against the base {ratios:?}, median {ratio:.3}x");
    assert!(ratio >= 1.10, "after {tokens} tokens this build decoded {ratio:.3}x the base's rate (median of three pairs); the bar is 1.10x");
}
