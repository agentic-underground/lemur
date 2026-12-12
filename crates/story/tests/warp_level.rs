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
    // Level 1 on the CPU is the prompt's warp softmax, wherever every layer runs on the CPU.
    assert_eq!(run(&["--vram", "0", "--warp-speed=1"]), vec![1], "--warp-speed=1 on the CPU is its warp softmax");
    // Level 2 on the CPU adds G10's rows, made where the CPU packs a dense model: one with AVX-VNNI.
    // Without it the softmax alone runs, level 1.
    let vnni = std::fs::read_to_string("/proc/cpuinfo").map(|c| c.lines().any(|l| l.starts_with("flags") && l.split_whitespace().any(|f| f == "avx_vnni"))).unwrap_or(false);
    assert_eq!(run(&["--vram", "0", "--warp-speed=2"]), vec![if vnni { 2 } else { 1 }], "--warp-speed=2 on the CPU is G10's rows where the CPU has AVX-VNNI (it has: {vnni}), else the softmax");
    // Level 3 on the CPU adds int8 attention scores (G15), on AVX-VNNI as well.
    assert_eq!(run(&["--vram", "0", "--warp-speed=3"]), vec![if vnni { 3 } else { 1 }], "--warp-speed=3 on the CPU is int8 attention scores where the CPU has AVX-VNNI (it has: {vnni}), else the softmax");
    // Those scores are held unless --warp-int8-attn asks: level 3 keeps its name, and the run says
    // beside it that the CPU ran level 2's arithmetic.
    if vnni {
        let out = Run::spawn(Command::new(lemur_bin()).args(["run", "--model", "qwen3-0.6b", "--raw", "--max-tokens", "4", "--prompt", "The lemur", "--vram", "0", "--warp-speed=3"])).wait();
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(err.lines().any(|l| l == "lemur: warp level 3 runs level 2's arithmetic: the CPU's int8 attention scores held"), "level 3 says which level ran:\n{err}");
    }
    // Level 6's integer exponentials and level 10's first-order ones run in every CPU prompt.
    assert_eq!(run(&["--vram", "0", "--warp-speed=6"]), vec![6], "--warp-speed=6 on the CPU is its integer exponentials");
    assert_eq!(run(&["--vram", "0", "--warp-speed=10"]), vec![10], "--warp-speed=10 on the CPU is its first-order exponentials");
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
    // Level 2's rows are the CPU's: a card asked for 2 runs level 1's arithmetic and says 1.
    assert_eq!(run(&["--vram", "28", "--warp-speed=2"]), vec![1], "level 2, wholly on a card, runs level 1");
}

/// STORY — someone with the 30B on one card asks for --warp-speed=2, and the experts the CPU runs
/// beside the card take level 2's rows (`quant::matmul_expert`, G04) where the CPU has AVX-VNNI: the
/// run says 2, not 1, because its text is not level 1's. Level 3 adds nothing a card run of the 30B
/// takes (its int8 attention is the 0.6B's on these cards, and the CPU runs no attention here), so it
/// runs, and says, level 2's. With an expert budget of 0 every expert runs on the CPU.
#[test]
fn a_30b_on_a_card_says_level_2_where_the_cpu_runs_its_experts_in_level_2s_rows() {
    const MOE_FILE: &str = "Qwen3-30B-A3B-Q8_0.gguf";
    let _file = story::model_lock(MOE_FILE);
    let path = match model(MOE_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    if !Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi");
    }
    let m = path.to_str().unwrap();
    let run = |level: &str| levels(&["run", "--model", m, "--raw", "--max-tokens", "2", "--prompt", "The lemur", "--vram", "48", "--vram-experts", "0", "--experts-file", "none", level]);
    if run("--warp-speed=1") == vec![0] {
        return println!("SKIPPED — warp did not take on this card (it needs mma over s8)");
    }
    assert_eq!(run("--warp-speed=1"), vec![1], "level 1");
    let vnni = std::fs::read_to_string("/proc/cpuinfo").map(|c| c.lines().any(|l| l.starts_with("flags") && l.split_whitespace().any(|f| f == "avx_vnni"))).unwrap_or(false);
    let two = if vnni { 2 } else { 1 };
    assert_eq!(run("--warp-speed=2"), vec![two], "level 2 with the experts on the CPU, which has AVX-VNNI: {vnni}");
    assert_eq!(run("--warp-speed=3"), vec![two], "level 3 runs level 2's on the 30B");
    // And the line saying warp is on names no int8 attention, which no 30B prompt runs.
    let out = Run::spawn(Command::new(lemur_bin()).args(["run", "--model", m, "--raw", "--max-tokens", "2", "--prompt", "The lemur", "--vram", "48", "--vram-experts", "0", "--experts-file", "none", "--warp-speed=3"])).wait();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    let on = err.lines().find(|l| l.starts_with("lemur: --warp-speed is on, level 3")).unwrap_or_else(|| panic!("no line saying warp is on:\n{err}"));
    assert!(!on.contains("int8 attention") && !on.contains("attends in int8"), "the 30B's level 3 names int8 attention it does not run:\n{on}");
}
