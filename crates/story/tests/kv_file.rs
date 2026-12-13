//! STORY (WB02) — a person reads a document once with `--kv-save FILE`, and asks again, or asks a
//! second question about it, with `--kv-load FILE`: the run starts from the saved cache instead of
//! reading the document again, says how many positions it took from the file, and answers exactly
//! as a run that read the whole prompt itself.
//!
//! The witness that the load is exact is a run that never saw the file: its text must equal the
//! loaded run's, so a load that put one wrong value in the cache, or took a position the prompt
//! does not share, shows. The witness that the prompt was not read again is the count of prompt
//! tokens handed to the layers: none for the same question, only the new ones for the second.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

/// A document of a few hundred tokens, with facts in it to ask about.
fn document() -> String {
    let mut d = String::from("Notes from the harbour log.\n");
    for i in 0..24 {
        d.push_str(&format!("Day {i}: the ship Albatross{i} arrived carrying {} barrels of oil and {} crates of tea; the harbour master, Mrs Penhale, logged the tide at {} metres.\n", 40 + 3 * i, 7 + i, 2 + i % 5));
    }
    d
}

fn lemur(args: &[&str], tag: &str) -> (String, String) {
    let out = Run::spawn(Command::new(lemur_bin()).args(args)).wait();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{tag}: lemur {args:?} exited {:?}\n{stderr}", out.status);
    (String::from_utf8_lossy(&out.stdout).into_owned(), stderr)
}

/// The line the run writes about the saved positions it loaded.
fn load_line(stderr: &str) -> &str {
    stderr.lines().find(|l| l.contains("--kv-load") && l.contains("prompt positions")).unwrap_or_else(|| panic!("no --kv-load line:\n{stderr}"))
}

/// The prompt tokens the run handed to its layers, from its --kv-load line.
fn tokens_read(stderr: &str) -> usize {
    let l = stderr.lines().find(|l| l.contains("prompt tokens read: ")).unwrap_or_else(|| panic!("no prompt-tokens-read line:\n{stderr}"));
    l.rsplit(' ').next().unwrap().parse().unwrap_or_else(|_| panic!("not a count: {l}"))
}

/// (n, of) from "N of M prompt positions".
fn positions(line: &str) -> (usize, usize) {
    let w: Vec<&str> = line.split_whitespace().collect();
    let at = w.iter().position(|x| *x == "of").unwrap_or_else(|| panic!("no count in: {line}"));
    (w[at - 1].parse().unwrap(), w[at + 1].parse().unwrap())
}

/// A refused load: exit 10, and one stderr line naming --kv-load and `why`.
fn refused(args: &[&str], why: &str, tag: &str) {
    let out = Run::spawn(Command::new(lemur_bin()).args(args)).wait();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(10), "{tag}: a load that cannot give the answer did not exit 10:\n{stderr}");
    assert!(String::from_utf8_lossy(&out.stdout).trim().is_empty(), "{tag}: the refused run answered anyway");
    assert!(stderr.lines().any(|l| l.contains("--kv-load") && l.contains(why)), "{tag}: the refusal does not say {why:?}:\n{stderr}");
}

fn ask(vram: &str) {
    let dir = std::env::temp_dir();
    let file = dir.join(format!("lemur-kvfile-{}-{vram}.kv", std::process::id()));
    let cache = file.to_str().unwrap();
    let (q1, q2) = (format!("{}\nQuestion: how many barrels did Albatross7 carry?\nAnswer:", document()), format!("{}\nQuestion: who logged the tide?\nAnswer:", document()));
    let base = ["run", "--model", "qwen3-0.6b", "--raw", "--ignore-eos", "--max-tokens", "24", "--vram", vram];
    let run = |prompt: &str, extra: &[&str], tag: &str| {
        let mut args = base.to_vec();
        args.extend(["--prompt", prompt]);
        args.extend(extra);
        lemur(&args, tag)
    };

    let (saved, err) = run(&q1, &["--kv-save", cache], "save");
    assert!(err.contains("--kv-save"), "the saving run did not say it saved:\n{err}");
    assert!(std::fs::metadata(&file).is_ok_and(|m| m.len() > 0), "no cache file at {cache}");

    // The same question again: every position from the file, the same answer.
    let (again, err) = run(&q1, &["--kv-load", cache], "load-same");
    let (n, of) = positions(load_line(&err));
    assert_eq!(n, of, "the same prompt did not take the whole saved cache ({vram})");
    assert_eq!(tokens_read(&err), 0, "the same prompt was read again after its cache loaded ({vram})");
    assert_eq!(again, saved, "the loaded run's answer differs from the saving run's ({vram})");

    // A second question about the same document: the shared positions from the file, the rest read,
    // and the answer of a run that read it all.
    let (loaded, err) = run(&q2, &["--kv-load", cache], "load-second");
    let line = load_line(&err).to_string();
    let (n, of) = positions(&line);
    let read = tokens_read(&err);
    let (cold, _) = run(&q2, &[], "cold-second");
    let _ = std::fs::remove_file(&file);
    println!("{vram}: {line}; prompt tokens read: {read}");
    assert!(n > of / 2 && n < of, "the second question did not take the document from the cache: {line}");
    assert_eq!(read, of - n, "the second question read {read} prompt tokens, not only the {} after the document ({vram})", of - n);
    assert_eq!(loaded, cold, "the second question's answer from the saved cache differs from reading the whole prompt ({vram})");
}

#[test]
fn a_person_asks_a_second_question_about_a_document_without_reading_it_again() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    ask("0");
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — the card half: no NVIDIA GPU answers nvidia-smi on this machine");
    }
    ask("28");
}

#[test]
fn a_cache_that_cannot_give_the_same_answer_is_refused_in_one_line_with_exit_10() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let file = std::env::temp_dir().join(format!("lemur-kvfile-{}-refuse.kv", std::process::id()));
    let cache = file.to_str().unwrap();
    let base = ["run", "--model", "qwen3-0.6b", "--raw", "--max-tokens", "4", "--vram", "0", "--prompt", "The river runs"];
    lemur(&[&base[..], &["--kv-save", cache]].concat(), "save");
    let with = |extra: &[&'static str]| -> Vec<&str> { [&base[..], &["--kv-load", cache], extra].concat() };
    refused(&with(&["--kv-f32"]), "cache element bytes 2 (this run's is 4)", "cache type");
    refused(&with(&["--ctx", "512"]), "--ctx unset (this run's is 512)", "context");
    refused(&with(&["--prompt-chunk", "64"]), "--prompt-chunk unset (this run's is 64)", "prompt chunk");
    // One bit of one value flipped: the checksum refuses it.
    let mut bytes = std::fs::read(&file).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x10;
    std::fs::write(&file, &bytes).unwrap();
    refused(&with(&[]), "damaged", "damaged");
    std::fs::write(&file, b"not a cache").unwrap();
    refused(&with(&[]), "not a saved cache", "foreign");
    let _ = std::fs::remove_file(&file);
}
