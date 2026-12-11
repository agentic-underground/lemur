//! STORY — someone with the 30B on one card asks for `--warp-speed=10`: the experts stay as level
//! 9's, because their rotated 4-bit rows are not yet checked for looping answers, and the run says
//! so, reports `warp_level=10` and writes text. With `--warp-q4h-experts` the run says how many
//! expert matrices, every expert's gate and up, read the prompt and decode as the `.warp`
//! sidecar's rotated 4-bit rows, reports `warp_level=10`, and writes text. A sidecar without the
//! experts' rotated section says which section is missing and that `warp-pack` writes it.
//!
//! The 30B's sidecar is the one beside the model (about 27 GB with every section), so this story
//! reads it and never writes one of its own.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-30B-A3B-Q8_0.gguf";

#[test]
fn a_person_runs_the_30b_at_level_10_and_every_experts_gate_and_up_are_rotated_4_bit_rows() {
    let _file = story::model_lock(MODEL_FILE);
    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    if !path.with_extension("warp").exists() {
        return println!("SKIPPED — no .warp sidecar beside {}: `lemur warp-pack --model {}` writes it", path.display(), path.display());
    }
    let m = path.to_str().unwrap();
    let ask = ["run", "--model", m, "--raw", "--max-tokens", "16", "--prompt", "The lemur", "--warp-speed=10"];

    // Asked for plainly, level 10 holds the experts' rotated rows and says so.
    let out = Run::spawn(Command::new(lemur_bin()).args(ask)).wait();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "lemur run --warp-speed=10 exited {:?}\n{err}", out.status);
    if err.contains("lemur: warp_level=0") {
        return println!("SKIPPED — warp did not take on this card (it needs mma over s8):\n{err}");
    }
    assert!(err.contains("the experts stay as level 9's") && err.contains("off unless --warp-q4h-experts"), "plain level 10 says the experts' rotated rows are held:\n{err}");
    assert!(!err.contains("expert matrices, every expert's gate and up"), "no rotated experts unless asked:\n{err}");
    let levels: Vec<&str> = err.lines().filter_map(|l| l.strip_prefix("lemur: warp_level=")).collect();
    assert_eq!(levels, vec!["10"], "plain level 10 reports level 10:\n{err}");
    assert!(!String::from_utf8_lossy(&out.stdout).trim().is_empty(), "plain level 10 wrote text:\n{err}");

    let out = Run::spawn(Command::new(lemur_bin()).args(ask).arg("--warp-q4h-experts")).wait();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "lemur run --warp-speed=10 --warp-q4h-experts exited {:?}\n{err}", out.status);
    if err.contains("no expert.q4h in a .warp sidecar") {
        return println!("SKIPPED — the sidecar beside the model has no expert.q4h: `lemur warp-pack --model {m}` writes it");
    }
    let line = err.lines().find(|l| l.contains("every expert's gate and up, read the prompt and decode as rotated 4-bit rows")).unwrap_or_else(|| panic!("no line saying the experts' rotated rows took:\n{err}"));
    println!("{line}");
    let n: usize = line.split(": ").nth(2).and_then(|t| t.split(' ').next()).and_then(|t| t.parse().ok()).unwrap_or_else(|| panic!("{line}"));
    // The 30B: 48 MoE layers of 128 experts, each with a gate and an up.
    assert_eq!(n, 48 * 128 * 2, "every expert's gate and up take their rows: {line}");
    let levels: Vec<&str> = err.lines().filter_map(|l| l.strip_prefix("lemur: warp_level=")).collect();
    assert_eq!(levels, vec!["10"], "the run reports level 10:\n{err}");
    assert!(!String::from_utf8_lossy(&out.stdout).trim().is_empty(), "the run wrote text:\n{err}");
}
