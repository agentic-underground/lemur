//! STORY — someone with the 0.6B on a CPU writes its `.warp` sidecar with `lemur warp-pack --calib
//! FILE`, then asks for `--warp-speed=prune` (level 7): TEAL stays off, because its thresholds make
//! some answers loop, and the run says so and reports the level its CPU ran. With `--warp-teal` the
//! run says TEAL is on at 25%, reports `warp_level=7`, writes text, and ends by saying what share of
//! decode's matrix inputs it zeroed, about a quarter. Without the calibrated sidecar, `--warp-teal`
//! says which section is missing. At level 9 the same
//! sidecar's 40% thresholds take over: the TEAL line says 40%, the run reports `warp_level=9`, and
//! decode zeroes more of its inputs than at level 7.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

/// `lemur <args>`'s stderr, which must exit 0.
fn stderr_of(args: &[&str]) -> String {
    let out = Run::spawn(Command::new(lemur_bin()).args(args)).wait();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "lemur {args:?} exited {:?}\n{err}", out.status);
    err
}

#[test]
fn a_person_calibrates_the_0_6b_and_its_cpu_decode_runs_teal_at_level_7() {
    let _file = story::model_lock(MODEL_FILE);
    let real = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    let vnni = std::fs::read_to_string("/proc/cpuinfo").map(|c| c.lines().any(|l| l.starts_with("flags") && l.split_whitespace().any(|f| f == "avx_vnni"))).unwrap_or(false);
    if !vnni {
        return println!("SKIPPED — TEAL rides on the CPU packing, which needs AVX-VNNI");
    }
    // The model linked into a folder of its own, so its sidecar is written there and not beside the
    // shared copy.
    let dir = std::env::temp_dir().join(format!("lemur-warp-prune-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let link = dir.join(MODEL_FILE);
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let m = link.to_str().unwrap();
    let plain = ["run", "--model", m, "--raw", "--max-tokens", "16", "--prompt", "The lemur", "--vram", "0", "--warp-speed=prune"];
    let ask: Vec<&str> = plain.iter().copied().chain(["--warp-teal"]).collect();

    let bare = stderr_of(&ask);
    assert!(bare.contains("no act.teal section in the model's .warp sidecar: `lemur warp-pack --calib FILE` writes it"), "without a sidecar the run names the missing section:\n{bare}");
    assert!(!bare.contains("lemur: TEAL"), "no TEAL without thresholds:\n{bare}");

    // Calibration text: the repository's own docs, which no rail scores.
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut docs: Vec<_> = std::fs::read_dir(root.join("docs")).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "md")).collect();
    docs.sort();
    let text: String = docs.iter().map(|p| std::fs::read_to_string(p).unwrap()).collect::<String>().chars().take(12_000).collect();
    let calib = dir.join("calib.txt");
    std::fs::write(&calib, text).unwrap();
    let packed = stderr_of(&["warp-pack", "--model", m, "--calib", calib.to_str().unwrap()]);
    assert!(packed.contains("act.teal"), "warp-pack names the TEAL section it wrote:\n{packed}");

    // Asked for plainly, level 7 leaves TEAL off, because its thresholds make some answers loop: the
    // run says so, zeroes nothing, keeps level 7's name for the held thresholds, and says beside it
    // that the CPU ran level 6's arithmetic (its integer exponentials).
    let off = stderr_of(&plain);
    assert!(off.contains("TEAL is off: its thresholds (act.teal) make some answers loop; --warp-teal turns them on"), "level 7 says TEAL is off:\n{off}");
    assert!(!off.contains("lemur: TEAL"), "no TEAL unless asked:\n{off}");
    let levels: Vec<&str> = off.lines().filter_map(|l| l.strip_prefix("lemur: warp_level=")).collect();
    assert_eq!(levels, vec!["7"], "the CPU at level 7 with TEAL held reports level 7:\n{off}");
    assert!(off.lines().any(|l| l == "lemur: warp level 7 runs level 6's arithmetic: act.teal held"), "and says which level ran:\n{off}");


    // Each level names the share of thresholds it takes, says its level, and counts what decode zeroed.
    let zeroed = |level: &str, share: u8| -> f64 {
        let warp = format!("--warp-speed={level}");
        let args: Vec<&str> = ask.iter().map(|a| if a.starts_with("--warp-speed=") { warp.as_str() } else { *a }).collect();
        let err = stderr_of(&args);
        assert!(err.contains(&format!("TEAL — CPU decode zeroes each matrix input under its {share}% threshold")), "level {level} says TEAL is on at {share}%:\n{err}");
        let levels: Vec<&str> = err.lines().filter_map(|l| l.strip_prefix("lemur: warp_level=")).collect();
        let want = if level == "prune" { "7" } else { level };
        assert_eq!(levels, vec![want], "{err}");
        let line = err.lines().find(|l| l.starts_with("lemur: TEAL — decode zeroed ")).unwrap_or_else(|| panic!("no TEAL count at the end:\n{err}"));
        println!("level {level}: {line}");
        line.rsplit('(').next().and_then(|p| p.strip_suffix("%)")).and_then(|p| p.parse().ok()).unwrap_or_else(|| panic!("{line}"))
    };
    let pct7 = zeroed("prune", 25);
    let pct9 = zeroed("9", 40);
    let _ = std::fs::remove_dir_all(&dir);
    assert!((15.0..40.0).contains(&pct7), "decode zeroed {pct7}% of its inputs; TEAL 25% should zero about a quarter");
    assert!(pct9 > pct7, "level 9's 40% thresholds zero more than level 7's 25%: {pct9}% against {pct7}%");
}
