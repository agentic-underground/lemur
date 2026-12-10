//! STORY — someone runs the 30B with no flags, as the default fits it to their card: the run drafts
//! by prompt lookup and verifies, and the text it writes is the text the same run writes with
//! --no-speculate, byte for byte. Drafting is a speed gear inside STRICT, never a different answer.
//!
//! The prompt is the sense rail's "days 1-3" (three of the lemur's diary sentences), which repeats
//! enough for lookup to draft from, read raw for 128 tokens with EOS ignored.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-30B-A3B-Q8_0.gguf";
const SENTENCE: &str = "On day {i} the lemur read page {i} of the manual and wrote down what it learned. ";

#[test]
fn a_person_runs_the_30b_by_default_and_drafting_writes_the_text_one_token_at_a_time_writes() {
    let _file = story::model_lock(MODEL_FILE);
    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let prompt: String = (1..=3).map(|i| SENTENCE.replace("{i}", &i.to_string())).collect();
    let m = path.to_str().unwrap();
    let run = |extra: &[&str]| {
        let mut cmd = Command::new(lemur_bin());
        // --experts-file none: neither run reads the use counts the other saved, so both start with the
        // same experts on the card.
        cmd.args(["run", "--model", m, "--raw", "--ignore-eos", "--max-tokens", "128", "--experts-file", "none", "--prompt", &prompt]).args(extra);
        let out = Run::spawn(&mut cmd).wait();
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "lemur run {extra:?} exited {:?}\n{err}", out.status);
        (out.stdout, err)
    };
    let (alone, _) = run(&["--no-speculate"]);
    let (drafted, err) = run(&[]);
    assert!(!alone.is_empty(), "the run wrote no text");
    if let Some(at) = alone.iter().zip(&drafted).position(|(a, b)| a != b).or((alone.len() != drafted.len()).then(|| alone.len().min(drafted.len()))) {
        let show = |t: &[u8]| String::from_utf8_lossy(&t[at.saturating_sub(40)..(at + 40).min(t.len())]).into_owned();
        panic!("drafted text differs from --no-speculate's at byte {at} of {}:\n  alone:   {:?}\n  drafted: {:?}\n{err}", alone.len(), show(&alone), show(&drafted));
    }
    println!("drafted and one-token-at-a-time texts are the same {} bytes", alone.len());
}
