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
    for ctx in ["65536", "120000"] {
        let line = refused(&["--prompt", "hi", "--ctx", ctx]);
        assert!(line.contains(ctx), "the refusal does not name the asked context {ctx}: {line}");
        assert!(line.contains(&MODEL_CTX.to_string()), "the refusal does not name the model's cap: {line}");
    }
    // The same through the witness: a refusal is the child's, and stays one line.
    let line = refused(&["--prompt", "hi", "--ctx", "65536", "--trace"]);
    assert!(line.contains(&MODEL_CTX.to_string()), "{line}");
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
