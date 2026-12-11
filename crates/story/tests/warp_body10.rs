//! STORY — someone with the 0.6B on a card writes its `.warp` sidecar with `lemur warp-pack`, then
//! asks for `--warp-speed=10`: the run says the 4-bit rows are off unless `--warp-q4h`, and still
//! reports `warp_level=10`. With `--warp-q4h` it says how many of the dense model's matrices decode reads as
//! the sidecar's rotated 4-bit rows (level 10's 4-bit body: every layer's q, k, v, o, gate, up and
//! down), reports `warp_level=10`, and writes text. Without a sidecar the same request says the
//! matrices stay int8 and which section is missing.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

/// `lemur <args>`'s exit, stdout and stderr.
fn run(args: &[&str]) -> (bool, String, String) {
    // Level 10 is held for users; this story measures it, so it lets the held level run.
    let out = Run::spawn(Command::new(lemur_bin()).args(args).env("LEMUR_WARP_HELD", "1")).wait();
    (out.status.success(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

#[test]
fn a_person_packs_the_0_6b_and_at_level_10_its_card_decodes_over_the_whole_4_bit_body() {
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
    let dir = std::env::temp_dir().join(format!("lemur-warp-body10-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let link = dir.join(MODEL_FILE);
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let m = link.to_str().unwrap();
    let ask = ["run", "--model", m, "--raw", "--max-tokens", "16", "--prompt", "The lemur", "--warp-speed=10", "--warp-q4h"];

    let (ok, _, bare) = run(&ask);
    if bare.contains("warp level 10 is not built yet") {
        let _ = std::fs::remove_dir_all(&dir);
        return println!("PENDING — warp level 10 is not built yet:\n{bare}");
    }
    assert!(ok, "lemur run --warp-speed=10 exited non-zero\n{bare}");
    assert!(bare.contains("no proj.q4h in a .warp sidecar"), "without a sidecar the run names the missing section:\n{bare}");

    let (ok, _, packed) = run(&["warp-pack", "--model", m]);
    assert!(ok && packed.contains("lemur: warp-pack: proj.q4h: "), "warp-pack makes the 4-bit rows' section:\n{packed}");

    // Asked for plainly, level 10 leaves the 4-bit rows off, because they make some answers loop:
    // the run says so, still runs level 10's own softmax, reports level 10, and writes text.
    let plain = &ask[..ask.len() - 1];
    let (ok, text, off) = run(plain);
    assert!(ok, "lemur run --warp-speed=10 exited non-zero\n{off}");
    assert!(off.contains("--warp-speed=10: the projections stay level 7's int8") && off.contains("off unless --warp-q4h"), "plain level 10 says its 4-bit rows are off:\n{off}");
    let levels: Vec<&str> = off.lines().filter_map(|l| l.strip_prefix("lemur: warp_level=")).collect();
    assert_eq!(levels, vec!["10"], "plain level 10 reports level 10:\n{off}");
    // Held, the rows keep level 10's name, and the run says whose arithmetic ran: on the 0.6B, with no
    // clips and no int8 attention asked for, level 1's (INT8_PROMPT_WINS engages int8 attention at
    // level 3 only, not at 10).
    assert!(off.lines().any(|l| l == "lemur: warp level 10 runs level 1's arithmetic: proj.q4h held"), "plain level 10 says which level ran:\n{off}");
    assert!(!text.trim().is_empty(), "plain level 10 wrote no text:\n{off}");

    let (ok, text, err) = run(&ask);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(ok, "lemur run --warp-speed=10 exited non-zero\n{err}");
    if err.contains("lemur: warp_level=0") {
        return println!("SKIPPED — warp did not take on this card (it needs mma over s8):\n{err}");
    }
    let line = err.lines().find(|l| l.contains("matrices of the dense body, down included, decode as rotated 4-bit rows")).unwrap_or_else(|| panic!("no line saying level 10's 4-bit body took:\n{err}"));
    println!("{line}");
    let n: usize = line.split(": ").nth(2).and_then(|t| t.split(' ').next()).and_then(|t| t.parse().ok()).unwrap_or_else(|| panic!("{line}"));
    // The 0.6B: 28 dense layers, each with q, k, v, o, gate, up and down.
    assert_eq!(n, 28 * 7, "every layer's seven matrices take their rows: {line}");
    let levels: Vec<&str> = err.lines().filter_map(|l| l.strip_prefix("lemur: warp_level=")).collect();
    assert_eq!(levels, vec!["10"], "the run reports level 10:\n{err}");
    assert!(!text.trim().is_empty(), "the run wrote no text:\n{err}");
}
