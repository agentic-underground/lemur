//! STORY — someone runs the 30B as the README shows, every layer on their card, and names no expert
//! budget. lemur sizes the budget from the card's free VRAM, so the card holds more experts than
//! `--vram-experts 8` gives and decode runs fewer of its expert choices on the CPU. The text is the
//! text `--vram-experts 8` writes, byte for byte: placement is a speed gear inside STRICT.
//!
//! The witnesses are lemur's own experts lines: what the card held, and the decode choices the CPU
//! ran. The decode rate is printed, never asserted: a shared box moves it, and TUNE's hold proves it.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-30B-A3B-Q8_0.gguf";
const SENTENCE: &str = "On day {i} the lemur read page {i} of the manual and wrote down what it learned. ";

/// The number after `key` on the first stderr line that starts with `line`.
fn field(err: &str, line: &str, key: &str) -> Option<f64> {
    let l = err.lines().find(|l| l.starts_with(line))?;
    let at = l.find(key)? + key.len();
    l[at..].split(|c: char| !(c.is_ascii_digit() || c == '.')).find(|s| !s.is_empty())?.parse().ok()
}

/// MiB of experts the card held at the end of the run: the experts line's "holding N (M MiB)".
fn held_mib(err: &str) -> Option<f64> {
    let l = err.lines().find(|l| l.starts_with("lemur: experts — "))?;
    let at = l.find("holding ")?;
    let open = l[at..].find('(')? + at + 1;
    l[open..].split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

#[test]
fn a_person_names_no_expert_budget_and_the_card_holds_the_experts_decode_chooses() {
    let _file = story::model_lock(MODEL_FILE);
    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let prompt: String = (1..=10).map(|i| SENTENCE.replace("{i}", &i.to_string())).collect();
    let m = path.to_str().unwrap();
    let run = |extra: &[&str]| {
        let mut cmd = Command::new(lemur_bin());
        // --vram 48 is a layer count, not GiB: all 48 of the 30B's layers on the card, as the README's
        // 30B example places them. --experts-file none: neither run reads the counts the other saved.
        cmd.args(["run", "--model", m, "--raw", "--ignore-eos", "--max-tokens", "128", "--experts-file", "none", "--vram", "48", "--prompt", &prompt]).args(extra);
        let out = Run::spawn(&mut cmd).wait();
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "lemur run {extra:?} exited {:?}\n{err}", out.status);
        (out.stdout, err)
    };
    let (eight, eight_err) = run(&["--vram-experts", "8"]);
    let (default, err) = run(&[]);
    assert!(!eight.is_empty(), "the run wrote no text");
    assert!(default == eight, "the default budget's text differs from --vram-experts 8's:\n  8:       {:?}\n  default: {:?}\n{err}", String::from_utf8_lossy(&eight), String::from_utf8_lossy(&default));
    let rate = |e: &str| field(e, "lemur: timing", "decode ").map_or("—".into(), |r| format!("{r:.1} tok/s"));
    println!("decode: --vram-experts 8 {}, default {}", rate(&eight_err), rate(&err));
    let held8 = held_mib(&eight_err).unwrap_or_else(|| panic!("no experts line at --vram-experts 8:\n{eight_err}"));
    let held = held_mib(&err).unwrap_or(0.0);
    println!("held: --vram-experts 8 {held8} MiB, default {held} MiB");
    assert!(held > 8192.0, "with no --vram-experts the card held {held} MiB of experts, not more than 8 GiB\n{err}");
    let cpu8 = field(&eight_err, "lemur: experts in decode", "on the CPU ").unwrap_or_else(|| panic!("no decode experts line at --vram-experts 8:\n{eight_err}"));
    let cpud = field(&err, "lemur: experts in decode", "on the CPU ").unwrap_or_else(|| panic!("no decode experts line with no budget, so the card held no experts:\n{err}"));
    println!("decode choices on the CPU: --vram-experts 8 {cpu8}, default {cpud}");
    assert!(cpud < cpu8, "with no --vram-experts the CPU ran {cpud} of decode's expert choices, against {cpu8} at --vram-experts 8\n{err}");
}
