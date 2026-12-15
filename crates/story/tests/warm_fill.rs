//! STORY — someone runs the 30B with every layer on their card and names no expert budget. lemur
//! sizes the budget from the card's free VRAM, and after the first token a copier on its own thread
//! fills the card to that budget: first the experts decode just ran on the CPU, then the ones the
//! prompt chose most, so decode runs fewer of its choices on the CPU. It says where it stopped and
//! why: a card that filled before the budget, or a run whose experts all fit under it, is reported
//! as such. The text is `--vram-experts 8`'s, byte for byte, and a short prompt answers the same
//! three times: where an expert runs depends on the tokens, never on how fast a copy went. The fill
//! is the default; LEMUR_WARM_PER_TOKEN=0 turns it off.
//!
//! The witnesses are lemur's own lines: the budget it fitted and what the card held at the end.
//! The decode rate is printed, never asserted: a shared box moves it, and TUNE's hold proves it.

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

/// What the card held at the end of the run, from the experts line's "holding N (M MiB)": (N, M).
fn holding(err: &str) -> Option<(f64, f64)> {
    let l = err.lines().find(|l| l.starts_with("lemur: experts — "))?;
    let at = l.find("holding ")? + "holding ".len();
    let mut nums = l[at..].split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty());
    Some((nums.next()?.parse().ok()?, nums.next()?.parse().ok()?))
}

fn skip() -> Option<String> {
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return Some("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine".into());
    }
    None
}

/// The warm fill's copies per decode token in these runs.
const PER_TOKEN: Option<&str> = Some("16");

/// `lemur run` on `prompt` with every layer on the card and no counts file, the warm fill at
/// `per_token` copies a token or, None, left to the default: (stdout, stderr).
fn run(m: &str, prompt: &str, tokens: &str, extra: &[&str], per_token: Option<&str>) -> (Vec<u8>, String) {
    let mut cmd = Command::new(lemur_bin());
    match per_token {
        Some(n) => cmd.env("LEMUR_WARM_PER_TOKEN", n),
        None => cmd.env_remove("LEMUR_WARM_PER_TOKEN"),
    };
    // --vram 48 is a layer count, not GiB: all 48 of the 30B's layers on the card.
    cmd.args(["run", "--model", m, "--raw", "--ignore-eos", "--max-tokens", tokens, "--experts-file", "none", "--vram", "48", "--prompt", prompt]).args(extra);
    let out = Run::spawn(&mut cmd).wait();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "lemur run {extra:?} exited {:?}\n{err}", out.status);
    (out.stdout, err)
}

#[test]
fn after_a_thousand_token_prompt_the_card_holds_the_whole_budget_it_fitted() {
    let _file = story::model_lock(MODEL_FILE);
    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(why) => return println!("{why}"),
    };
    if let Some(why) = skip() {
        return println!("{why}");
    }
    // About a thousand tokens: fifty sentences of twenty.
    let prompt: String = (1..=50).map(|i| SENTENCE.replace("{i}", &i.to_string())).collect();
    let m = path.to_str().unwrap();
    let (eight, _) = run(m, &prompt, "256", &["--vram-experts", "8"], PER_TOKEN);
    let (text, err) = run(m, &prompt, "256", &[], PER_TOKEN);
    assert!(!eight.is_empty(), "the run wrote no text");
    assert!(text == eight, "the default's text differs from --vram-experts 8's:\n  8:       {:?}\n  default: {:?}\n{err}", String::from_utf8_lossy(&eight), String::from_utf8_lossy(&text));
    let asked = field(&err, "lemur: --vram-experts ", "--vram-experts ").unwrap_or_else(|| panic!("no fitted-budget line:\n{err}"));
    let (n, mib) = holding(&err).unwrap_or_else(|| panic!("no experts line:\n{err}"));
    let one = mib / n;
    println!("fitted {asked} GiB; held {n} experts, {mib} MiB ({one:.2} MiB each); decode {}", field(&err, "lemur: timing", "decode ").map_or("—".into(), |r| format!("{r:.1} tok/s")));
    // The fill says why it stopped: at the budget, the card holds it to within one expert; a card that
    // filled first, or a prompt that chose fewer experts than the budget holds, is reported as such,
    // and then the card holds less than the budget.
    let warm = err.lines().find(|l| l.starts_with("lemur: warm fill — ")).unwrap_or_else(|| panic!("no warm fill line saying why the fill stopped:\n{err}"));
    println!("{warm}");
    if warm.ends_with(": the budget is full") {
        assert!(mib >= asked * 1024.0 - one, "the fill stopped at the budget, but the card held {mib} MiB of experts, short of the {asked} GiB it fitted by more than one expert ({one:.2} MiB)\n{err}");
    } else {
        assert!(
            warm.ends_with(": the card is full") || warm.ends_with(": every expert chosen is held"),
            "the fill stopped short of the {asked} GiB budget at {mib} MiB, and not because the card was full or every expert chosen was held: {warm}\n{err}"
        );
        assert!(mib < asked * 1024.0, "the fill says it stopped short of the budget, yet the card held {mib} MiB of the {asked} GiB: {warm}");
    }
}

#[test]
fn a_short_prompt_answers_the_same_three_times_while_the_card_fills() {
    let _file = story::model_lock(MODEL_FILE);
    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(why) => return println!("{why}"),
    };
    if let Some(why) = skip() {
        return println!("{why}");
    }
    let prompt: String = (1..=10).map(|i| SENTENCE.replace("{i}", &i.to_string())).collect();
    let m = path.to_str().unwrap();
    let texts: Vec<Vec<u8>> = (0..3).map(|_| run(m, &prompt, "128", &[], PER_TOKEN).0).collect();
    assert!(!texts[0].is_empty(), "the run wrote no text");
    for (i, t) in texts.iter().enumerate().skip(1) {
        assert!(*t == texts[0], "run {} wrote other text than run 1:\n  1: {:?}\n  {}: {:?}", i + 1, String::from_utf8_lossy(&texts[0]), i + 1, String::from_utf8_lossy(t));
    }
}

#[test]
fn unasked_the_card_fills_and_zero_turns_the_fill_off() {
    let _file = story::model_lock(MODEL_FILE);
    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(why) => return println!("{why}"),
    };
    if let Some(why) = skip() {
        return println!("{why}");
    }
    let prompt: String = (1..=10).map(|i| SENTENCE.replace("{i}", &i.to_string())).collect();
    let m = path.to_str().unwrap();
    let (text, err) = run(m, &prompt, "32", &[], None);
    assert!(!text.is_empty(), "the run wrote no text");
    assert!(err.lines().any(|l| l.starts_with("lemur: warm fill — ")), "a run with the default made no warm fill:\n{err}");
    let (off, err) = run(m, &prompt, "32", &[], Some("0"));
    assert!(off == text, "turning the fill off changed the text");
    assert!(!err.lines().any(|l| l.starts_with("lemur: warm fill — ")), "LEMUR_WARM_PER_TOKEN=0 still made a warm fill:\n{err}");
}
