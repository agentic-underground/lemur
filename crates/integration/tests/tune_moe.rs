//! INTEGRATION — the user runs `lemur tune` on the 30B MoE Qwen under a VRAM budget, reads the expert
//! budgets it measured, and then runs the model with no placement flags at the winner's budget.
//! Every number is the WITNESS's: decode rate from the stream, VRAM from NVML.
//!
//! `n`, `runs`, `assert_right_sized` and `busy_refusal` are also in crates/story/tests/tune.rs, which
//! checks the same winner rule on the small Qwen: each test binary carries its own.

use std::process::Command;
use story::{lemur_bin, model, model_lock, Run};

const MOE_FILE: &str = "Qwen3-30B-A3B-Q8_0.gguf";
/// Attention, router and head hold ~1570 MiB; this budget leaves room for 0, 2 and 4 GiB of experts.
const MOE_BUDGET_MIB: f64 = 6000.0;

fn n(v: &serde_json::Value, k: &str) -> f64 {
    v.pointer(k).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("{k} missing in {v}"))
}

/// The load average, when tune refused to crown a winner because the machine was busy (exit 8 and
/// its own words); None for any other outcome. On a shared server the refusal is the right answer.
fn busy_refusal(out: &std::process::Output) -> Option<String> {
    let stderr = String::from_utf8_lossy(&out.stderr);
    let load = || std::fs::read_to_string("/proc/loadavg").unwrap_or_default().split_whitespace().take(3).collect::<Vec<_>>().join(" ");
    (out.status.code() == Some(8) && stderr.contains("lemur tune: the machine was busy")).then(load)
}

fn runs(c: &serde_json::Value) -> Vec<f64> {
    c["decode_tok_s"]["runs"].as_array().expect("runs").iter().map(|x| x.as_f64().unwrap()).collect()
}

/// The winner is right-sized: among the placements that fit and answer right, its best run reaches
/// the slowest run of the fastest, and nothing holding less VRAM also does.
fn assert_right_sized(v: &serde_json::Value) {
    let cands = v["candidates"].as_array().expect("candidates");
    let w = &cands[v["winner"].as_u64().expect("winner") as usize];
    let f = &cands[v["fastest"].as_u64().unwrap_or_else(|| panic!("no fastest in {v}")) as usize];
    let qualified = |c: &&serde_json::Value| c["verdict"] == "ok" || c["verdict"] == "winner";
    for c in cands.iter().filter(qualified) {
        assert!(n(f, "/decode_tok_s/median") >= n(c, "/decode_tok_s/median"), "{c} is faster than the fastest {f}");
    }
    let floor = runs(f).into_iter().fold(f64::INFINITY, f64::min);
    let best = |c: &serde_json::Value| runs(c).into_iter().fold(f64::NEG_INFINITY, f64::max);
    assert!(best(w) >= floor, "the winner {w} never reaches the fastest {f}");
    for c in cands.iter().filter(qualified).filter(|c| n(c, "/peak_vram_mib") < n(w, "/peak_vram_mib")) {
        assert!(best(c) < floor, "{c} reaches the fastest {f} in less VRAM than the winner {w}");
    }
}

#[test]
fn a_person_tunes_a_moe_qwen_and_runs_it_at_the_expert_budget_where_it_is_fastest() {
    if let Err(skip) = model(MOE_FILE) {
        return println!("{skip}");
    }
    if !Command::new("nvidia-smi").arg("-L").output().is_ok_and(|o| o.status.success()) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    // The person's own use counts, beside the model: tune measures with counts of its own and leaves
    // these alone. Removed under the lock, so no story using them is mid-run.
    let theirs = model(MOE_FILE).unwrap().with_extension("experts.json");
    {
        let _lock = model_lock(MOE_FILE);
        let _ = std::fs::remove_file(&theirs);
    }
    let dir = Scratch(std::env::temp_dir().join(format!("lemur-tune-moe-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let placement = dir.0.join("placement.json");

    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["tune", "--model", "qwen3-30b-a3b", "--max-tokens", "16", "--reps", "1"])
            .args(["--vram-budget", &MOE_BUDGET_MIB.to_string()])
            .arg("--out")
            .arg(&placement),
    )
    .wait();
    if let Some(load) = busy_refusal(&out) {
        return println!("SKIPPED — the machine was busy (load {load}); tune refused to crown a winner, as it should");
    }
    // Tune held the model to itself; the checks and the run below take it in turn.
    let _lock = model_lock(MOE_FILE);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "lemur tune exited {:?}\n{stdout}\n{stderr}", out.status);
    assert!(!theirs.exists(), "tune wrote the person's expert counts beside the model");

    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&placement).expect("placement file")).unwrap();
    let cands = v["candidates"].as_array().expect("candidates");
    // Every GPU candidate holds the whole split and some budget of experts; each budget is a candidate.
    let budgets: Vec<f64> = cands.iter().filter_map(|c| c.pointer("/experts/vram_gib").and_then(|x| x.as_f64())).collect();
    assert!(budgets.contains(&0.0) && budgets.iter().filter(|b| **b > 0.0).count() >= 2, "expert budgets measured: {budgets:?}\n{v}");
    // The file says what the largest budget was fitted to, so a smaller grid on a busier card reads
    // as the card's, not tune's: the split, other processes' VRAM, the card, the context and the top.
    let fit = &v["expert_fit"];
    for k in ["split_mib", "others_mib", "card_mib", "context", "top_gib"] {
        assert!(fit[k].is_number(), "the placement file does not record {k} of the expert fit: {fit}");
    }
    let top = budgets.iter().copied().fold(0.0, f64::max);
    assert_eq!(fit["top_gib"].as_f64(), Some(top), "the recorded top is not the largest budget measured: {fit}");
    for c in cands.iter().filter(|c| c.pointer("/experts/vram_gib").and_then(|x| x.as_f64()).is_some_and(|b| b > 0.0)) {
        // A first run fills the cache as tokens choose experts; the runs after it carry its counts.
        assert!(n(c, "/experts/first_run_tok_s") > 0.0, "no first run kept: {c}");
    }

    let w = &cands[v["winner"].as_u64().expect("winner") as usize];
    assert_eq!(w["answer_matches_reference"], true, "{w}");
    assert!(n(w, "/peak_vram_mib") <= MOE_BUDGET_MIB, "the winner is over budget: {w}");
    assert_right_sized(&v);
    assert!(stdout.contains(w["flags"].as_str().unwrap()), "the table does not show the winner:\n{stdout}");

    // Run it with no placement flags: the experts come back into VRAM at the winner's budget, whatever
    // it is. Whether experts in VRAM win depends on the card and its link: a 3060 picks none, a 3090
    // some, both correctly.
    let trace = dir.0.join("run.json");
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-30b-a3b", "--max-tokens", "64", "--ignore-eos", "--trace", "--experts-file", "none"])
            .args(["--prompt", "Explain how a CPU cache works."])
            .arg("--placement")
            .arg(&placement)
            .arg("--trace-out")
            .arg(&trace),
    )
    .wait();
    assert!(out.status.success(), "lemur run --placement exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    let r: serde_json::Value = serde_json::from_slice(&std::fs::read(&trace).expect("trace")).unwrap();
    let held = n(&r, "/vram/peak_process_bytes") / (1024.0 * 1024.0);
    println!("tune winner {} · run with no flags held {held:.0} MiB", w["flags"]);
    // Budgets are whole GiB apart, so half a GiB either way is the winner's and no other's.
    let theirs_mib = n(w, "/peak_vram_mib");
    assert!((held - theirs_mib).abs() < 512.0, "a run from the placement file held {held:.0} MiB; the winner held {theirs_mib:.0}:\n{stderr}");
    assert!(held <= MOE_BUDGET_MIB, "a run from the placement file held {held} MiB");
}

/// The test's temp directory, removed when it ends, red or green.
struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
