//! INTEGRATION — a person sends the 0.6B a page of text with the model on the card, and it is read
//! quickly, with the answer the card writes when it reads the prompt a token at a time. The pending
//! stories are the rungs above: llama.cpp's prompt rates on the same card, at 264 and 528 tokens.

use std::process::Command;
use story::{lemur_bin, model, model_lock, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

/// A prompt of about 22 tokens a sentence, the same every run.
fn prompt_of(sentences: usize) -> String {
    (1..=sentences).map(|i| format!("On day {i} the lemur read page {i} of the manual and wrote down what it learned. ")).collect()
}

fn traced(sentences: usize, extra: &[&str], tag: &str) -> (serde_json::Value, String) {
    let out_file = std::env::temp_dir().join(format!("lemur-dense-prompt-{}-{tag}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-0.6b", "--raw", "--ignore-eos", "--vram", "28", "--trace"])
            .args(["--max-tokens", "64", "--prompt", &prompt_of(sentences)])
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

/// Reads a prompt of `sentences` three times on the card and once a token at a time; every answer
/// must be the token-at-a-time one. Returns the prompt's length and the median of the three rates.
fn page_read(sentences: usize, tokens: std::ops::RangeInclusive<u64>) -> (u64, f64, Vec<f64>) {
    let (_, one_at_a_time) = traced(sentences, &["--prompt-chunk", "1"], "one");
    let mut rates = Vec::new();
    let mut prompt = 0;
    for run in 0..3 {
        let (v, text) = traced(sentences, &[], &format!("page{run}"));
        prompt = v.pointer("/tokens/prompt").and_then(|x| x.as_u64()).expect("prompt tokens");
        rates.push(v.pointer("/tokens/prompt_tokens_per_s").and_then(|x| x.as_f64()).expect("prompt rate"));
        assert_eq!(text, one_at_a_time, "the answer after a page read at once differs from the token-at-a-time read's");
    }
    assert!(tokens.contains(&prompt), "the page is {prompt} tokens, not in {tokens:?}");
    let mut sorted = rates.clone();
    sorted.sort_by(f64::total_cmp);
    println!("0.6B on the card, a {prompt}-token page read at {:.0} tok/s (median of {rates:.0?})", sorted[1]);
    (prompt, sorted[1], rates)
}

fn on_a_card() -> Option<std::fs::File> {
    let file = model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        println!("{skip}");
        return None;
    }
    if !Command::new("nvidia-smi").arg("-L").output().is_ok_and(|o| o.status.success()) {
        println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
        return None;
    }
    Some(file)
}

#[test]
fn a_person_sends_the_small_model_a_page_and_it_is_read_at_8k_tokens_a_second() {
    let Some(_file) = on_a_card() else { return };
    let timed = story::quiet("a page's rate on the card");
    let (prompt, rate, rates) = page_read(23, 500..=530);
    // Quiet on the test card, the tiled GEMM read 10,073 / 10,398 / 8,080 tok/s here and the old path
    // 4,395, so 8,000 sits under every reading and stays red on the old path.
    assert!(!timed || rate >= 8_000.0, "a {prompt}-token page was read at a median {rate:.0} tok/s on the card ({rates:.0?})");
}

#[test]
fn a_person_sends_the_small_model_a_short_prompt_and_it_is_read_faster_than_llama_cpp() {
    let Some(_file) = on_a_card() else { return };
    let timed = story::quiet("the short prompt race against llama.cpp");
    let (prompt, rate, rates) = page_read(12, 255..=280);
    assert!(!timed || rate >= 20_125.0, "a {prompt}-token prompt was read at a median {rate:.0} tok/s on the card ({rates:.0?})");
}

#[test]
fn a_person_sends_the_small_model_a_page_and_it_is_read_faster_than_llama_cpp() {
    let Some(_file) = on_a_card() else { return };
    let timed = story::quiet("the page race against llama.cpp");
    let (prompt, rate, rates) = page_read(24, 520..=545);
    assert!(!timed || rate >= 25_369.0, "a {prompt}-token page was read at a median {rate:.0} tok/s on the card ({rates:.0?})");
}
