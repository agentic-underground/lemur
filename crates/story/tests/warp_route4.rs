//! STORY — someone with the 0.6B on a card writes its `.warp` sidecar with `lemur warp-pack`, then
//! asks for `--warp-speed=route4` (level 8): the run says how many projections the prompt and decode
//! multiply as the sidecar's rotated 4-bit rows, reports `warp_level=8`, and writes text. Without a
//! sidecar the same request says the projections stay int8 and which section is missing.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

/// `lemur <args>`'s stdout and stderr, which must exit 0.
fn run(args: &[&str]) -> (String, String) {
    // Level 8 is held for users; this story measures it, so it lets the held level run.
    let out = Run::spawn(Command::new(lemur_bin()).args(args).env("LEMUR_WARP_HELD", "1")).wait();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "lemur {args:?} exited {:?}\n{err}", out.status);
    (String::from_utf8_lossy(&out.stdout).into_owned(), err)
}

#[test]
fn a_person_packs_the_0_6b_and_its_card_reads_prompt_and_decode_as_4_bit_rows_at_level_8() {
    let _file = story::model_lock(MODEL_FILE);
    let real = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    // The model linked into a folder of its own, so its sidecar is written there and not beside the
    // shared copy.
    let dir = std::env::temp_dir().join(format!("lemur-warp-route4-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let link = dir.join(MODEL_FILE);
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let m = link.to_str().unwrap();
    let ask = ["run", "--model", m, "--raw", "--max-tokens", "16", "--prompt", "The lemur", "--warp-speed=route4"];

    let (_, bare) = run(&ask);
    assert!(bare.contains("the projections stay int8 (no proj.q4h in a .warp sidecar"), "without a sidecar the run names the missing section:\n{bare}");
    // Without the rows the card runs the level below whose gear runs, and the field a script reads
    // says so: for the dense 0.6B that is level 6 (level 7's gear on the card is REAP's masks, which
    // a dense model has none of).
    if !bare.contains("lemur: warp_level=0") {
        let levels: Vec<&str> = bare.lines().filter_map(|l| l.strip_prefix("lemur: warp_level=")).collect();
        assert_eq!(levels, vec!["6"], "level 8 asked for without its rows reports the level that ran:\n{bare}");
    }

    let (_, packed) = run(&["warp-pack", "--model", m]);
    assert!(packed.contains("proj.q4h"), "warp-pack names the 4-bit rows' section it wrote:\n{packed}");

    let (text, err) = run(&ask);
    let _ = std::fs::remove_dir_all(&dir);
    if err.contains("lemur: warp_level=0") {
        return println!("SKIPPED — warp did not take on this card (it needs mma over s8):\n{err}");
    }
    let line = err.lines().find(|l| l.contains("projections read the prompt and decode as rotated 4-bit rows")).unwrap_or_else(|| panic!("no line saying the 4-bit rows took:\n{err}"));
    println!("{line}");
    let n: usize = line.split(": ").nth(2).and_then(|t| t.split(' ').next()).and_then(|t| t.parse().ok()).unwrap_or_else(|| panic!("{line}"));
    // The 0.6B: 28 dense layers, each with q, k, v, o, gate and up.
    assert_eq!(n, 28 * 6, "every layer's six projections take their rows: {line}");
    let levels: Vec<&str> = err.lines().filter_map(|l| l.strip_prefix("lemur: warp_level=")).collect();
    assert_eq!(levels, vec!["8"], "{err}");
    assert!(!text.trim().is_empty(), "the run wrote no text:\n{err}");
}
