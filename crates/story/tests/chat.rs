//! STORY — a person asks one loaded model several things with `lemur chat`: prompts on stdin, one per
//! line, and one JSON line on stdout per prompt, `{"prompt": …, "answer": …}`, in order, each written
//! as soon as its prompt is answered. The model loads once for all of them. Each answer is the one
//! `lemur run` gives that prompt on its own, so nothing one prompt leaves behind reaches the next.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";
const PROMPTS: [&str; 3] = [
    "The history of the printing press begins",
    "A recipe for bread needs",
    "The tallest mountain on Earth is",
];
const COMMON: [&str; 8] = ["--model", "qwen3-0.6b", "--raw", "--ignore-eos", "--max-tokens", "24", "--vram", "0"];
/// A load and 24 tokens of the 0.6B on the CPU take seconds; this is the wait for one answer.
const ANSWER_WAIT: Duration = Duration::from_secs(120);

fn ok(out: std::process::Output, what: &str) -> String {
    assert!(out.status.success(), "{what} exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).expect("utf-8 on stdout")
}

/// The witness: a separate process, the model loaded afresh, the prompt alone.
fn alone(p: &str) -> String {
    let out = ok(Run::spawn(Command::new(lemur_bin()).arg("run").args(COMMON).args(["--prompt", p])).wait(), "lemur run");
    let out = out.strip_suffix('\n').unwrap_or(&out).to_owned();
    assert!(!out.is_empty(), "run answered {p:?} with nothing");
    out
}

fn parsed(line: &str) -> serde_json::Value {
    serde_json::from_str(line).unwrap_or_else(|e| panic!("not a JSON line ({e}): {line}"))
}

fn same_as_run(p: &str, line: &serde_json::Value) {
    assert_eq!(line["prompt"].as_str(), Some(p), "answers come in the prompts' order: {line}");
    assert_eq!(line["answer"].as_str(), Some(alone(p).as_str()), "chat's answer to {p:?} differs from run's: {line}");
}

#[test]
fn a_person_asks_one_loaded_model_three_things_and_each_answer_is_the_one_run_gives_alone() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let f = std::env::temp_dir().join(format!("lemur-chat-{}.txt", std::process::id()));
    std::fs::write(&f, PROMPTS.join("\n") + "\n").expect("write the prompts");
    let stdin = Stdio::from(std::fs::File::open(&f).expect("open the prompts"));
    let out = Run::fed(Command::new(lemur_bin()).arg("chat").args(COMMON), stdin).wait();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    let chat = ok(out, "lemur chat");
    let _ = std::fs::remove_file(&f);

    let lines: Vec<serde_json::Value> = chat.lines().map(parsed).collect();
    assert_eq!(lines.len(), PROMPTS.len(), "one line per prompt:\n{chat}");
    for (p, line) in PROMPTS.iter().zip(&lines) {
        same_as_run(p, line);
    }
    // Each prompt's own timing on stderr, in order: 24 tokens decode as 23 after the first.
    let timed: Vec<&str> = err.lines().filter(|l| l.starts_with("lemur: chat prompt ")).collect();
    assert_eq!(timed.len(), PROMPTS.len(), "one timing line per prompt:\n{err}");
    for (i, l) in timed.iter().enumerate() {
        assert!(l.starts_with(&format!("lemur: chat prompt {} — ", i + 1)), "in order: {l}");
        assert!(l.contains(" s · decode ") && l.ends_with("tok/s over 23 tokens"), "first token and decode: {l}");
    }
}

#[test]
fn a_prompt_too_long_for_the_context_gets_an_error_line_and_the_next_is_still_answered() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let long = "The history of the printing press begins in China and Korea with movable type, long before it reaches Mainz, where Gutenberg cast metal letters and printed a Bible in the middle of the fifteenth century";
    let f = std::env::temp_dir().join(format!("lemur-chat-long-{}.txt", std::process::id()));
    std::fs::write(&f, format!("{long}\n{}\n", PROMPTS[2])).expect("write the prompts");
    let stdin = Stdio::from(std::fs::File::open(&f).expect("open the prompts"));
    let chat = ok(Run::fed(Command::new(lemur_bin()).arg("chat").args(COMMON).args(["--ctx", "40"]), stdin).wait(), "lemur chat --ctx 40");
    let _ = std::fs::remove_file(&f);

    let lines: Vec<serde_json::Value> = chat.lines().map(parsed).collect();
    assert_eq!(lines.len(), 2, "one line per prompt:\n{chat}");
    let err = lines[0]["error"].as_str().unwrap_or_else(|| panic!("no error for a prompt past --ctx 40: {}", lines[0]));
    assert!(lines[0].get("answer").is_none() && err.contains("--ctx 40"), "the error names the context that fits: {err}");
    same_as_run(PROMPTS[2], &lines[1]);
}

#[test]
fn a_person_typing_sees_each_answer_before_typing_the_next_prompt() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let mut chat = Run::fed(Command::new(lemur_bin()).arg("chat").args(COMMON), Stdio::piped());
    let mut stdin = chat.take_stdin();
    let (tx, rx) = mpsc::channel();
    let stdout = chat.take_stdout();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });

    // stdin stays open: the person has not typed the second prompt yet.
    writeln!(stdin, "{}", PROMPTS[0]).expect("type the first prompt");
    stdin.flush().expect("flush the first prompt");
    let first = rx
        .recv_timeout(ANSWER_WAIT)
        .unwrap_or_else(|_| panic!("no answer to the first prompt within {ANSWER_WAIT:?} while stdin stayed open"));
    writeln!(stdin, "{}", PROMPTS[1]).expect("type the second prompt");
    drop(stdin);
    let second = rx.recv_timeout(ANSWER_WAIT).unwrap_or_else(|_| panic!("no answer to the second prompt within {ANSWER_WAIT:?}"));
    let out = chat.wait();
    assert!(out.status.success(), "lemur chat exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    same_as_run(PROMPTS[0], &parsed(&first));
    same_as_run(PROMPTS[1], &parsed(&second));
}
