//! STORY — a script reading lemur's stderr learns which warp level a run actually ran at, from one
//! field, `lemur: warp_level=N`, whatever the sentences around it say: 0 for the exact default and for
//! a --warp-speed that did nothing on this placement. `run` and `score` both print it.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

/// The N of every `warp_level=N` field on the stderr of `lemur <args>`.
fn levels(args: &[&str]) -> Vec<u8> {
    run_levels(args).1
}

/// The stdout of `lemur <args>`, which must succeed, and the N of every `warp_level=N` on its stderr.
fn run_levels(args: &[&str]) -> (Vec<u8>, Vec<u8>) {
    let out = Run::spawn(Command::new(lemur_bin()).args(args)).wait();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "lemur {args:?} exited {:?}\n{err}", out.status);
    let levels = err.split("warp_level=").skip(1).map(|t| t.split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().expect("a number")).collect();
    (out.stdout, levels)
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

/// STORY — someone with the 30B on one card asks for --warp-speed=2 or 3, and the experts the CPU
/// runs beside the card read the prompt in level 1's int8 blocks (`quant::matmul_expert`): level 2's
/// rows re-rounded each whole expert on every call, which held level 2's first token at 7.92 s for
/// 240 prompt tokens against 2.23 s with these experts in the card's order (runs/gearbox/DECISIONS.md).
/// So the run scores a text to level 1's bits, every position's log-probability the same, and says 1.
/// Level 3 adds nothing a card run of the 30B takes (its int8 attention is the 0.6B's on these
/// cards, and the CPU runs no attention here), so it is level 1's too. The experts the CPU runs are
/// a prompt's (`cpu_runs`: those few of its rows chose, with an expert budget of 0 so the card holds
/// none of them): score reads only its prompt as a prompt and
/// feeds the text as decode does, so the case is a passage of some 250 tokens as the prompt and a
/// short text after it. Before this change level 2 scored that text to other bits than level 1's
/// (in the probe that chose the case, none of its 17 positions alike). The exact default's
/// log-probabilities differ from level 1's, so the case tells the arithmetic apart.
/// The 30B story's prompt: long enough that some of its experts are chosen by few rows and run on the CPU.
const PASSAGE: &str = "The lemur was asleep in the fig tree, and the rain had not yet reached it. Below, the river had climbed the bank in the night and taken the lower path with it, so the keeper came the long way round, past the old pump house and the line of tamarinds that the storm of the previous year had left leaning toward the water. She carried a bucket of cut fruit, a notebook that had swollen in the damp, and a torch she did not need, because the sky was already grey and getting lighter. At the foot of the tree she stopped and counted: three adults on the middle branches, one juvenile wedged into the fork, and the old female, who had not moved since the keeper's first visit at dawn the day before. She wrote the time, the temperature, and the height of the water against the marker post, then set the bucket on the flat stone where the animals had learned to expect it. Nothing happened for a long minute. Then the juvenile unwound its tail, looked down at her with the flat, unhurried interest of an animal that has never been hungry for long, and began the slow climb down toward the fruit, stopping every few feet to listen to the rain moving through the canopy upriver.";

#[test]
fn a_30b_on_a_card_at_level_2_scores_a_text_to_level_1s_bits_and_says_1() {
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
    let tmp = |what: &str| std::env::temp_dir().join(format!("lemur-warp-level-30b-{what}-{}.txt", std::process::id()));
    let (prompt, text) = (tmp("prompt"), tmp("text"));
    std::fs::write(&prompt, PASSAGE).unwrap();
    std::fs::write(&text, " The rain reached the fig tree an hour later, and the lemurs went higher.").unwrap();
    let (p, t) = (prompt.to_str().unwrap(), text.to_str().unwrap());
    let clean = || {
        let _ = std::fs::remove_file(&prompt);
        let _ = std::fs::remove_file(&text);
    };
    // Every position's log-probability, as score prints it, and the level the run says.
    let score = |level: &[&str]| {
        let mut a = vec!["score", "--model", m, "--raw", "--prompt-file", p, "--text-file", t, "--vram", "48", "--vram-experts", "0", "--experts-file", "none"];
        a.extend_from_slice(level);
        let (out, said) = run_levels(&a);
        let v: serde_json::Value = serde_json::from_slice(&out).expect("score prints JSON");
        let lps: Vec<String> = v["positions"].as_array().expect("positions").iter().map(|p| p["logprob"].to_string()).collect();
        assert!(!lps.is_empty(), "score scored no positions: {v}");
        (lps, said)
    };
    let one = score(&["--warp-speed=1"]);
    if one.1 == vec![0] {
        clean();
        return println!("SKIPPED — warp did not take on this card (it needs mma over s8)");
    }
    let (exact, two, three) = (score(&[]), score(&["--warp-speed=2"]), score(&["--warp-speed=3"]));
    clean();
    assert_eq!(one.1, vec![1], "level 1");
    assert_ne!(exact.0, one.0, "the case tells level 1's int8 blocks from the exact default's arithmetic");
    assert_eq!(two.0, one.0, "level 2 scores to level 1's bits: its CPU experts take level 1's int8 blocks");
    assert_eq!(two.1, vec![1], "level 2 on the 30B runs level 1, and says so");
    assert_eq!(three.0, one.0, "level 3 scores to level 1's bits on the 30B");
    assert_eq!(three.1, vec![1], "level 3 on the 30B runs level 1, and says so");
    // And the line saying warp is on names no int8 attention, which no 30B prompt runs; levels 2 and 3
    // keep their names there, and a line beside it says level 1's arithmetic ran (no gear of either
    // runs on the 30B: not a held gear, so it names none held).
    for level in [2, 3] {
        let warp = format!("--warp-speed={level}");
        let out = Run::spawn(Command::new(lemur_bin()).args(["run", "--model", m, "--raw", "--max-tokens", "2", "--prompt", "The lemur", "--vram", "48", "--vram-experts", "0", "--experts-file", "none", warp.as_str()])).wait();
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        let on = err.lines().find(|l| l.starts_with(&format!("lemur: --warp-speed is on, level {level}"))).unwrap_or_else(|| panic!("no line saying warp is on:\n{err}"));
        assert!(!on.contains("int8 attention") && !on.contains("attends in int8"), "the 30B's level {level} names int8 attention it does not run:\n{on}");
        let ran = format!("lemur: warp level {level} runs level 1's arithmetic: no gear above level 1 runs here");
        assert!(err.lines().any(|l| l == ran), "the 30B's level {level} says level 1's arithmetic ran:\n{err}");
    }
}

/// A 30B prompt at level 3 as long as the planar length is read by level 3's long-document gears (the
/// planar int8 cache, WB04), so the run says level 3, never that no gear above level 1 runs.
/// --warp-planar-from brings that length down to this short passage.
#[test]
fn a_30b_long_prompt_at_level_3_says_3_when_its_long_document_gears_run() {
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
    let args = ["run", "--model", m, "--raw", "--max-tokens", "2", "--prompt", PASSAGE, "--vram", "48", "--vram-experts", "0", "--experts-file", "none", "--warp-speed=3", "--warp-planar-from", "16"];
    let out = Run::spawn(Command::new(lemur_bin()).args(args)).wait();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "lemur exited {:?}\n{err}", out.status);
    if err.contains("lemur: warp_level=0") {
        return println!("SKIPPED — warp did not take on this card (it needs mma over s8)");
    }
    assert!(err.lines().any(|l| l.starts_with("lemur: --warp-speed: planar int8 cache ran:")), "the passage is past the planar length, so the planar cache runs:\n{err}");
    assert!(!err.lines().any(|l| l.contains("runs level 1's arithmetic")), "level 3's gear ran, so the run does not say level 1's arithmetic ran:\n{err}");
    let levels: Vec<&str> = err.lines().filter_map(|l| l.strip_prefix("lemur: warp_level=")).collect();
    assert_eq!(levels, ["3"], "the level in force is 3:\n{err}");
}
