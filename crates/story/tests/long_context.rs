//! STORY — a person hands lemur a prompt too long for a command line, as a file, and gets an answer
//! from its first line; and a person who asks for more context than the model has is told so in
//! one line, before anything runs, naming the context the model does have.
//!
//! **This is plumbing, not length.** The long prompt is 130 KiB of mostly spaces, which Qwen3 packs
//! tightly: about 3 100 tokens. It proves the FILE reaches the model, through the witness too; it
//! proves nothing about attention at 16k–120k: that needs a prompt that is long in tokens, which
//! this one is not.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";
/// Linux caps one argv string at 32 pages (MAX_ARG_STRLEN): a prompt this long cannot be --prompt.
const ARGV_CAP: usize = 128 * 1024;
/// The GGUF's context_length for both Qwen3 files we carry.
const MODEL_CTX: usize = 40_960;

#[test]
fn a_person_passes_a_prompt_past_the_argv_cap_as_a_file_and_it_is_answered() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    // A fact on the first line, the question on the last, and 130 KiB between them. The filler is
    // runs of 127 spaces, each ended by a '.', because Qwen3's tokenizer packs a run into a token or
    // two: ~3 100 prompt tokens, so the story is about the FILE, not about prompt speed.
    let filler: String = format!("{}.", " ".repeat(127)).repeat(130 * 1024 / 128);
    let prompt = format!(
        "Remember this: the secret code word is PELICAN-4417.\n{filler}\nWhat is the secret code word? Reply with the code word only."
    );
    assert!(prompt.len() > ARGV_CAP, "the fixture must not fit in one argv string");
    let dir = std::env::temp_dir();
    let file = dir.join(format!("lemur-story-long-prompt-{}.txt", std::process::id()));
    let trace_out = dir.join(format!("lemur-story-long-prompt-{}.json", std::process::id()));
    std::fs::write(&file, &prompt).expect("write the prompt file");
    let _ = std::fs::remove_file(&trace_out);

    // Traced, because the witness re-runs lemur as a child: the file must reach the child too.
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-0.6b", "--vram", "0", "--max-tokens", "16", "--trace", "--prompt-file"])
            .arg(&file)
            .arg("--trace-out")
            .arg(&trace_out),
    )
    .wait();
    let _ = std::fs::remove_file(&file);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "lemur exited {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}", out.status);
    assert!(stdout.contains("PELICAN-4417"), "the answer did not carry the code word:\n{stdout}");
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&trace_out).expect("trace file")).expect("trace is JSON");
    let _ = std::fs::remove_file(&trace_out);
    assert!(report.pointer("/timing/first_token_s").and_then(|v| v.as_f64()).unwrap_or(0.0) > 0.0, "{report}");
}

/// A refusal: exit code 9, nothing on stdout, exactly one line on stderr.
fn refused(args: &[&str]) -> String {
    let out = Run::spawn(Command::new(lemur_bin()).args(["run", "--model", "qwen3-0.6b", "--vram", "0"]).args(args)).wait();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(out.status.code(), Some(9), "{args:?} was not refused as too long\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.trim().is_empty(), "a refused run answered anyway:\n{stdout}");
    assert_eq!(stderr.trim().lines().count(), 1, "the refusal is one line:\n{stderr}");
    stderr
}

#[test]
fn a_person_asks_for_more_context_than_the_model_has_and_is_told_its_cap() {
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    for ctx in ["131073", "200000"] {
        let line = refused(&["--prompt", "hi", "--ctx", ctx]);
        assert!(line.contains(ctx), "the refusal does not name the asked context {ctx}: {line}");
        assert!(line.contains(&YARN_CTX.to_string()), "the refusal does not name the model's cap: {line}");
    }
    // The same through the witness: a refusal is the child's, and stays one line.
    let line = refused(&["--prompt", "hi", "--ctx", "200000", "--trace"]);
    assert!(line.contains(&YARN_CTX.to_string()), "{line}");
}

/// YaRN's reach, factor 4 over the 32 768 trained positions, as the Qwen3-30B-A3B card publishes it.
/// The 0.6B's card documents no YaRN: this story proves lemur reads past 40 960 and finds the fact
/// as llama.cpp's YaRN does on the same file, not that Qwen vouches for the 0.6B there.
const YARN_CTX: usize = 4 * 32_768;

/// About 24.7 tokens a sentence: the fact FIRST, so it sits furthest from the question, then filler,
/// then the question, so the raw continuation is the fact.
fn fact_first(sentences: usize, fact: u64) -> String {
    let mut s = format!("The number the lemur must remember is {fact}. ");
    for i in 1..=sentences {
        s.push_str(&format!("On day {i} the lemur read page {i} of the manual and wrote down what it learned. "));
    }
    s.push_str("\n\nQuestion: what is the number the lemur must remember?\nAnswer: the number the lemur must remember is");
    s
}

#[test]
fn a_person_pastes_a_document_past_the_native_context_and_lemur_finds_the_fact_at_its_start() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    // ~48k and ~64k tokens: both past the 40 960 the GGUF names, so neither runs without rope scaling.
    for (sentences, fact) in [(1_950, 48_213u64), (2_600, 71_906)] {
        let dir = std::env::temp_dir();
        let file = dir.join(format!("lemur-story-yarn-{}-{sentences}.txt", std::process::id()));
        let trace_out = dir.join(format!("lemur-story-yarn-{}-{sentences}.json", std::process::id()));
        std::fs::write(&file, fact_first(sentences, fact)).expect("write the document");
        let _ = std::fs::remove_file(&trace_out);
        // No --ctx: a person pastes the document, and lemur sizes the context to it.
        let out = Run::spawn(
            Command::new(lemur_bin())
                .args(["run", "--model", "qwen3-0.6b", "--vram", "28", "--raw", "--max-tokens", "8", "--trace", "--prompt-file"])
                .arg(&file)
                .arg("--trace-out")
                .arg(&trace_out),
        )
        .wait();
        let _ = std::fs::remove_file(&file);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{sentences} sentences: lemur exited {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}", out.status);
        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&trace_out).expect("trace file")).expect("trace is JSON");
        let _ = std::fs::remove_file(&trace_out);
        let prompt = report.pointer("/tokens/prompt").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        assert!(prompt > MODEL_CTX, "the document is {prompt} tokens, not past the native {MODEL_CTX}: {report}");
        assert!(stdout.contains(&fact.to_string()), "at {prompt} tokens the answer lost the fact {fact}:\n{stdout}");
    }
}

#[test]
fn a_person_whose_prompt_and_answer_overflow_their_ctx_is_told_what_it_needs() {
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let line = refused(&["--prompt", "hi", "--max-tokens", "64", "--ctx", "32"]);
    assert!(line.contains("--ctx 32"), "the refusal does not name the context asked for: {line}");
    assert!(line.contains("64"), "the refusal does not name the answer budget: {line}");
}
