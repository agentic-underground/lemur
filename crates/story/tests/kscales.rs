//! STORY — a person getting a model ready for warp's long prompts dumps one read of the calibration
//! text (`LEMUR_DUMP_ATTN`) and runs `lemur fit-kscales`: the model's K scales are written beside it,
//! keyed to its weights, and checked against a second document's keys, one clip-rate line a layer.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

fn dump(dir: &std::path::Path, text: &str) {
    let out = Run::spawn(Command::new(lemur_bin()).env("LEMUR_DUMP_ATTN", dir).args(["run", "--model", "qwen3-0.6b", "--raw", "--vram", "28", "--max-tokens", "1", "--prompt", text])).wait();
    assert!(out.status.success(), "the dumping run exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
}

#[test]
fn a_person_fits_a_model_s_k_scales_from_a_dump_and_checks_them_on_another_document() {
    let _file = story::model_lock(MODEL_FILE);
    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    if !Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false) {
        return println!("SKIPPED — no card: the dump is written by a prompt read in VRAM");
    }
    let tmp = std::env::temp_dir().join(format!("lemur-kscales-story-{}", std::process::id()));
    let (calib, other) = (tmp.join("calib"), tmp.join("other"));
    let text = |what: &str| (1..=110).map(|i| format!("On day {i} the lemur {what} page {i} of the manual and wrote down what it learned. ")).collect::<String>();
    dump(&calib, &text("read"));
    dump(&other, &text("copied"));
    let out_file = tmp.join("m.kscales");
    let out = Run::spawn(Command::new(lemur_bin()).args([
        "fit-kscales",
        "--model",
        path.to_str().unwrap(),
        "--dump",
        calib.to_str().unwrap(),
        "--against",
        other.to_str().unwrap(),
        "--out",
        out_file.to_str().unwrap(),
    ]))
    .wait();
    let err = String::from_utf8_lossy(&out.stderr).to_string();
    let file = std::fs::read(&out_file);
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(out.status.success(), "lemur fit-kscales exited {:?}\n{err}", out.status);
    assert!(file.is_ok_and(|b| b.starts_with(b"LEMURKS1")), "no sidecar at --out\n{err}");
    // One line a layer for the second document, and a summary naming the worst layer.
    assert_eq!(err.lines().filter(|l| l.starts_with("lemur: k scales layer ")).count(), 28, "{err}");
    let worst = err.lines().find(|l| l.contains("worst clip rate")).unwrap_or_else(|| panic!("no summary:\n{err}"));
    println!("{worst}");
}
