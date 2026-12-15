//! STORY — someone runs the 30B with every layer on their card, names no expert budget and lets it
//! answer to the end of the context it asked for. lemur fits the budget beside that whole context,
//! but lends the experts the KV the answer has not written yet; as the answer grows into it, the
//! coldest experts give their share back, a segment at a time. At the last position every segment
//! of the KV is mapped, the card has not run out of memory, the experts fit the budget it fitted, and
//! the text is the one a budget named by hand writes.
//!
//! The witnesses are lemur's own lines: the budget it fitted, and the experts line's holding and how
//! often the KV grew.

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

fn skip() -> Option<String> {
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return Some("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine".into());
    }
    None
}

/// `lemur run` on `prompt` with every layer on the card and no counts file, to the end of `tokens`:
/// (stdout, stderr).
fn run(m: &str, prompt: &str, tokens: &str, extra: &[&str]) -> (Vec<u8>, String) {
    let mut cmd = Command::new(lemur_bin());
    // --vram 48 is a layer count, not GiB: all 48 of the 30B's layers on the card.
    cmd.args(["run", "--model", m, "--raw", "--ignore-eos", "--no-speculate", "--max-tokens", tokens, "--experts-file", "none", "--vram", "48", "--prompt", prompt]).args(extra);
    let out = Run::spawn(&mut cmd).wait();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "lemur run {extra:?} exited {:?}\n{err}", out.status);
    (out.stdout, err)
}

#[test]
fn an_answer_that_fills_its_whole_context_maps_every_segment_and_gives_the_experts_room_back() {
    let _file = story::model_lock(MODEL_FILE);
    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(why) => return println!("{why}"),
    };
    if let Some(why) = skip() {
        return println!("{why}");
    }
    // About 1,800 tokens of prompt, under the 2,048 positions a segment of the KV holds, and 400 of
    // answer: decode passes the segment's end, so the answer maps the last segment before it ends.
    let prompt: String = (1..=79).map(|i| SENTENCE.replace("{i}", &i.to_string())).collect();
    let m = path.to_str().unwrap();
    let (text, err) = run(m, &prompt, "400", &[]);
    let asked = field(&err, "lemur: --vram-experts ", "--vram-experts ").unwrap_or_else(|| panic!("no fitted-budget line:\n{err}"));
    let experts = err.lines().find(|l| l.starts_with("lemur: experts — ")).unwrap_or_else(|| panic!("no experts line:\n{err}"));
    let reach = field(&err, "lemur: --vram-experts ", " and ").unwrap_or(0.0);
    println!("fitted {asked} GiB beside {reach} positions; {experts}");
    let grew = field(&err, "lemur: experts — ", "the KV grew ").unwrap_or_else(|| panic!("the experts line does not say the KV grew:\n{experts}"));
    assert!(grew >= 2.0, "the KV grew {grew} times: the prompt's segment and decode's next, at least\n{experts}");
    // "holding N (M MiB)": the second number.
    let at = experts.find("holding ").unwrap_or_else(|| panic!("no holding in the experts line:\n{experts}")) + "holding ".len();
    let mib: f64 = experts[at..].split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).nth(1).and_then(|s| s.parse().ok()).unwrap_or_else(|| panic!("no MiB held in the experts line:\n{experts}"));
    assert!(mib <= asked * 1024.0, "at the last position every segment is mapped, yet the experts hold {mib} MiB of a {asked} GiB budget\n{experts}");
    let (named, _) = run(m, &prompt, "400", &["--vram-experts", "8"]);
    assert!(text == named, "the text differs from --vram-experts 8's:\n  8:       {:?}\n  default: {:?}", String::from_utf8_lossy(&named), String::from_utf8_lossy(&text));
}
