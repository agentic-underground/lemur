//! STORY — a person gives a run a long prompt, on the CPU or with the model in VRAM, and the answer
//! starts sooner: the prompt is read in chunks, each layer's weights once per chunk instead of once
//! per token, and the answer is byte for byte the one a token-by-token read gives.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

/// A prompt of about 22 tokens a sentence, the same every run.
fn prompt_of(sentences: usize) -> String {
    (1..=sentences).map(|i| format!("On day {i} the lemur read page {i} of the manual and wrote down what it learned. ")).collect()
}

/// A prompt of several hundred tokens.
fn long_prompt() -> String {
    prompt_of(40)
}

fn traced(vram: &str, extra: &[&str], tokens: usize, tag: &str) -> (Vec<u8>, serde_json::Value) {
    traced_prompt(vram, &long_prompt(), extra, tokens, tag)
}

fn traced_prompt(vram: &str, prompt: &str, extra: &[&str], tokens: usize, tag: &str) -> (Vec<u8>, serde_json::Value) {
    let out_file = std::env::temp_dir().join(format!("lemur-prefill-{}-{tag}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-0.6b", "--raw", "--ignore-eos", "--vram", vram, "--trace"])
            .args(["--prompt", prompt])
            .args(["--max-tokens", &tokens.to_string()])
            .args(extra)
            .arg("--trace-out")
            .arg(&out_file),
    )
    .wait();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "lemur {extra:?} exited {:?}\n{stderr}", out.status);
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);
    assert_eq!(v.pointer("/tokens/generated").and_then(|x| x.as_u64()), Some(tokens as u64), "{tag}: {v}");
    (out.stdout, v)
}

fn n(v: &serde_json::Value, k: &str) -> f64 {
    v.pointer(k).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("{k} missing in {v}"))
}

#[test]
fn a_person_with_a_long_prompt_gets_the_same_answer_sooner_on_the_cpu() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    sooner("0", "the cpu");
}

/// The same story with every layer and the head in VRAM.
#[test]
fn a_person_with_a_long_prompt_gets_the_same_answer_sooner_on_the_gpu() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return println!("SKIPPED — no NVIDIA GPU answered nvidia-smi");
    }
    sooner("28", "the gpu");
}

/// STORY — a person pastes a document eight times longer into a GPU run and the prompt is still read
/// at least half as fast: each chunk reads the cached keys and values once, not once per row.
#[test]
fn a_prompt_eight_times_longer_is_read_at_least_half_as_fast_on_the_gpu() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return println!("SKIPPED — no NVIDIA GPU answered nvidia-smi");
    }
    let timed = story::quiet("a long prompt's rate");
    let (_, short) = traced_prompt("28", &prompt_of(25), &[], 1, "short");
    let (_, long) = traced_prompt("28", &prompt_of(200), &[], 1, "long");
    let (ns, nl) = (n(&short, "/tokens/prompt"), n(&long, "/tokens/prompt"));
    assert!(nl >= 7.0 * ns, "the long prompt is {nl} tokens, the short {ns}");
    let (rs, rl) = (n(&short, "/tokens/prompt_tokens_per_s"), n(&long, "/tokens/prompt_tokens_per_s"));
    println!("on the gpu: a {ns}-token prompt read at {rs:.1} tok/s, a {nl}-token one at {rl:.1} ({:.2} of the rate)", rl / rs);
    assert!(!timed || rl >= 0.5 * rs, "the {nl}-token prompt read at {rl:.1} tok/s, under half the {ns}-token one's {rs:.1}");
}

/// The long prompt read token by token and in the default chunks, at `--vram vram`: the same answer,
/// the prompt read at least twice as fast.
fn sooner(vram: &str, on: &str) {
    let tokens = 256;
    let timed = story::quiet(&format!("the chunked prompt's rate on {on}"));
    let (one, by_token) = traced(vram, &["--prompt-chunk", "1"], tokens, &format!("by-token-{vram}"));
    let (chunked, by_chunk) = traced(vram, &[], tokens, &format!("chunked-{vram}"));
    let prompt = n(&by_chunk, "/tokens/prompt");
    assert!(prompt >= 400.0, "the prompt is {prompt} tokens; this story needs several chunks of it");
    let (slow, fast) = (n(&by_token, "/tokens/prompt_tokens_per_s"), n(&by_chunk, "/tokens/prompt_tokens_per_s"));
    println!("on {on}, a {prompt}-token prompt: read token by token at {slow:.1} tok/s, in chunks at {fast:.1} tok/s ({:.2}x)", fast / slow);
    let first = one.iter().zip(&chunked).position(|(a, b)| a != b);
    assert!(
        one == chunked,
        "the chunked prompt's answer differs from the token-by-token one at byte {first:?} of {} and {}",
        one.len(),
        chunked.len()
    );
    // Reading the weights once per chunk instead of once per token: at least twice the rate.
    assert!(!timed || fast >= 2.0 * slow, "the prompt read in chunks at {fast:.1} tok/s, token by token at {slow:.1}");
}
