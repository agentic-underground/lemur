//! STORY — someone with the 0.6B and a placement file beside it that puts its layers on the card
//! hides the card (`CUDA_VISIBLE_DEVICES=`) to time the CPU, and runs it with no placement flags.
//! The run answers and exits 0, every layer on the CPU as `--vram 0` would place them, and says so
//! in one line. Asking for the card by flag (`--vram 28`) with none visible is refused in one line
//! that says how to run on the CPU instead.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";
const NO_CARD: &str = "lemur: no card is visible (CUDA_VISIBLE_DEVICES hides them all, or there is no driver): every layer runs on the CPU, as --vram 0 places them";

#[test]
fn with_no_card_visible_a_placement_file_for_the_card_runs_on_the_cpu_and_says_so() {
    let _file = story::model_lock(MODEL_FILE);
    let real = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    // The model linked into a folder of its own, so its placement file sits beside it there and
    // not beside the shared copy.
    let dir = std::env::temp_dir().join(format!("lemur-no-card-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let link = dir.join(MODEL_FILE);
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let all_vram = serde_json::json!({ "winner": 0, "candidates": [{ "layers": vec!["vram"; 28], "threads": 0 }] });
    std::fs::write(link.with_extension("placement.json"), all_vram.to_string()).unwrap();
    let m = link.to_str().unwrap();
    let run = |extra: &[&str]| {
        let mut c = Command::new(lemur_bin());
        c.args(["run", "--model", m, "--raw", "--max-tokens", "4", "--prompt", "The lemur"]).args(extra).env("CUDA_VISIBLE_DEVICES", "");
        Run::spawn(&mut c).wait()
    };

    let out = run(&[]);
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "with no card visible the run exits 0, not {:?}:\n{err}", out.status);
    assert!(!text.trim().is_empty(), "and answers:\n{err}");
    assert_eq!(err.lines().filter(|l| *l == NO_CARD).count(), 1, "and says once that every layer is on the CPU:\n{err}");

    let asked = run(&["--vram", "28"]);
    let refused = String::from_utf8_lossy(&asked.stderr).into_owned();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(asked.status.code(), Some(7), "--vram 28 with no card visible is refused:\n{refused}");
    assert!(
        refused.lines().any(|l| l == "lemur: --vram 28 puts layers on a card, and none is visible (CUDA_VISIBLE_DEVICES hides them all, or there is no driver): --vram 0 runs on the CPU"),
        "in one line that says how to run on the CPU:\n{refused}"
    );
}
