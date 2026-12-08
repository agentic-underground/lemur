//! STORY — the user runs `lemur tune` on a Qwen with a VRAM budget, reads a ranked table of the
//! placements it measured, and then runs the model with no placement flags at the winner's placement.
//! Every number is the WITNESS's: decode rate from the stream, VRAM from NVML.

use std::process::Command;
use story::{lemur_bin, model, model_lock, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";
const LAYERS: usize = 28;
/// All 28 layers held 930 MiB by NVML on a 3090; this budget forces a partial placement.
const BUDGET_MIB: f64 = 700.0;

fn n(v: &serde_json::Value, k: &str) -> f64 {
    v.pointer(k).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("{k} missing in {v}"))
}

#[test]
fn a_person_tunes_qwen3_under_a_vram_budget_and_runs_the_winner_without_flags() {
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpus = match Command::new("nvidia-smi").arg("-L").output() {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).lines().filter(|l| l.starts_with("GPU ")).count(),
        _ => return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine"),
    };
    // The last card, in the driver's (PCI) order: on a two-card machine a file that always said
    // "GPU 0" would be caught here.
    let card = (gpus - 1).to_string();
    let _lock = model_lock(MODEL_FILE);
    let dir = Scratch(std::env::temp_dir().join(format!("lemur-tune-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let placement = dir.0.join("placement.json");

    let out = Run::spawn(
        Command::new(lemur_bin())
            .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
            .env("CUDA_VISIBLE_DEVICES", &card)
            .args(["tune", "--model", "qwen3-0.6b", "--max-tokens", "32", "--reps", "1"])
            .args(["--vram-budget", &BUDGET_MIB.to_string()])
            .arg("--out")
            .arg(&placement),
    )
    .wait();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "lemur tune exited {:?}\n{stdout}\n{stderr}", out.status);

    let text = std::fs::read_to_string(&placement).expect("tune wrote no placement file");
    // The file is publishable: no host, no home, no media path.
    for leak in [".local", "/home/", "/media/", "/tmp/"] {
        assert!(!text.contains(leak), "the placement file names {leak:?}:\n{text}");
    }
    let v: serde_json::Value = serde_json::from_str(&text).expect("placement json");
    assert_eq!(v["model"], MODEL_FILE, "{v}");
    // The sha names the code that measured: this checkout's HEAD, marked -dirty when the tracked
    // tree differs from it.
    let git = |args: &[&str]| {
        let o = Command::new("git").args(args).current_dir(env!("CARGO_MANIFEST_DIR")).output().expect("git");
        String::from_utf8_lossy(&o.stdout).trim().to_string()
    };
    let dirty = !git(&["status", "--porcelain", "--untracked-files=no"]).is_empty();
    let want = format!("{}{}", git(&["rev-parse", "--short", "HEAD"]), if dirty { "-dirty" } else { "" });
    assert_eq!(v["lemur_sha"], want.as_str(), "the placement file names other code than this checkout's");
    let cands = v["candidates"].as_array().expect("candidates");
    assert!(cands.len() >= 3, "tune measured fewer than 3 placements: {v}");
    for c in cands {
        let layers = c["layers"].as_array().expect("layers");
        assert_eq!(layers.len(), LAYERS, "a candidate does not place every layer: {c}");
        assert!(c["decode_tok_s"]["runs"].as_array().is_some_and(|r| !r.is_empty()), "no reps kept: {c}");
    }

    // All layers in VRAM cannot fit 700 MiB, and the table says so rather than hiding it.
    let all = cands.iter().find(|c| c["layers"].as_array().unwrap().iter().all(|l| l == "vram")).expect("an all-VRAM candidate");
    assert_eq!(all["verdict"], "over_budget", "{all}");

    let w = &cands[v["winner"].as_u64().expect("winner") as usize];
    assert_eq!(w["verdict"], "winner", "{w}");
    assert_eq!(w["answer_matches_reference"], true, "{w}");
    assert!(n(w, "/peak_vram_mib") <= BUDGET_MIB, "the winner is over budget: {w}");
    assert!(n(w, "/peak_vram_mib") > 0.0, "the winner placed nothing in VRAM though some fits: {w}");
    // Fastest of those that fit and answer right.
    for c in cands.iter().filter(|c| c["verdict"] == "ok") {
        assert!(n(w, "/decode_tok_s/median") >= n(c, "/decode_tok_s/median"), "{c} beat the winner {w}");
    }
    assert!(stdout.contains(w["flags"].as_str().unwrap()), "the table does not show the winner:\n{stdout}");

    // Which cards a placement used is the witness's account: the CPU reference used none, and the
    // winner used exactly the card it was given.
    assert_eq!(cands[0]["gpus_used"], serde_json::json!([]), "the CPU reference used a GPU: {}", cands[0]);
    assert_eq!(w["gpus_used"], serde_json::json!([gpus - 1]), "the winner ran on card {card}: {w}");

    // Run it with no placement flags: the witness sees the winner's VRAM.
    let trace = dir.0.join("run.json");
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-0.6b", "--max-tokens", "16", "--trace"])
            .args(["--prompt", "What is the capital of France? Answer in one short sentence."])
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
    assert!(held > 0.0 && held <= BUDGET_MIB, "a run from the placement file held {held} MiB: {r}");
}

/// The story's temp directory, removed when the story ends, red or green.
struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
