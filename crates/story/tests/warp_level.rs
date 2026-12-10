//! STORY — a script reading lemur's stderr learns which warp level a run actually ran at, from one
//! field, `lemur: warp_level=N`, whatever the sentences around it say: 0 for the exact default and for
//! a --warp-speed that did nothing on this placement. `run` and `score` both print it.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

/// The N of every `warp_level=N` field on the stderr of `lemur <args>`.
fn levels(args: &[&str]) -> Vec<u8> {
    let out = Run::spawn(Command::new(lemur_bin()).args(args)).wait();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "lemur {args:?} exited {:?}\n{err}", out.status);
    err.split("warp_level=").skip(1).map(|t| t.split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().expect("a number")).collect()
}

#[test]
fn a_script_reads_the_warp_level_a_run_engaged_from_one_field() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let run = |extra: &[&str]| {
        let mut a = vec!["run", "--model", "qwen3-0.6b", "--raw", "--max-tokens", "4", "--prompt", "The lemur"];
        a.extend_from_slice(extra);
        levels(&a)
    };
    assert_eq!(run(&["--vram", "0"]), vec![0], "the exact default on the CPU");
    assert_eq!(run(&["--vram", "0", "--warp-speed=1"]), vec![0], "--warp-speed on the CPU does nothing, and says 0");
    let text = std::env::temp_dir().join(format!("lemur-warp-level-{}.txt", std::process::id()));
    std::fs::write(&text, " was asleep").unwrap();
    let scored = levels(&["score", "--model", "qwen3-0.6b", "--raw", "--prompt", "The lemur", "--text-file", text.to_str().unwrap(), "--vram", "0"]);
    let _ = std::fs::remove_file(&text);
    assert_eq!(scored, vec![0], "score prints the field too");
    let gpu = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu {
        return println!("SKIPPED the card half — no NVIDIA GPU answers nvidia-smi");
    }
    assert_eq!(run(&["--vram", "28"]), vec![0], "the exact default on the card");
    assert_eq!(run(&["--vram", "28", "--warp-speed=1"]), vec![1], "level 1, wholly on an int8 card");
}
