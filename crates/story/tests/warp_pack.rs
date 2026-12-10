//! STORY — someone preparing a model for `--warp-speed` runs `lemur warp-pack` once, ahead of their
//! runs: it writes the model's `.warp` sidecar with every section a gear derives from the weights,
//! names each section it skips and why, and verifies what it wrote.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

#[test]
fn warp_pack_writes_a_dense_models_rotated_4_bit_body_and_names_every_section_it_skips() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let out = std::env::temp_dir().join(format!("lemur-story-warp-pack-{}.warp", std::process::id()));
    let _ = std::fs::remove_file(&out);
    let run = Run::spawn(Command::new(lemur_bin()).args(["warp-pack", "--model", "qwen3-0.6b", "--verify", "--out"]).arg(&out)).wait();
    let err = String::from_utf8_lossy(&run.stderr).into_owned();
    let written = out.exists();
    let _ = std::fs::remove_file(&out);
    assert!(run.status.success(), "lemur warp-pack exited {:?}\n{err}", run.status);
    assert!(err.contains("proj.q4h: "), "it writes the rotated 4-bit projections and FFN:\n{err}");
    assert!(err.contains("verified: every section matches its hash"), "the sidecar it wrote verifies:\n{err}");
    assert!(written, "the sidecar is at --out:\n{err}");
    assert!(err.contains("experts.q4_0 skipped: a dense model has no experts"), "it names why the 4-bit experts are skipped:\n{err}");
    assert!(err.contains("moe.lda skipped: a dense model has no experts"), "it names why the experts' LDA is skipped:\n{err}");
    assert!(err.contains("moe.keep skipped: a dense model has no experts"), "it names why the expert keep-list is skipped:\n{err}");
    assert!(err.contains("act.teal skipped: no calibration text (--calib FILE)"), "it names why the sparsity thresholds are skipped:\n{err}");
    assert!(err.contains("layer.drop skipped: no calibration text (--calib FILE)"), "it names why the layer to drop is skipped:\n{err}");
    assert!(err.contains("act.clip skipped: no calibration text (--calib FILE)"), "it names why the activation clips are skipped:\n{err}");
}

#[test]
fn warp_pack_refuses_a_calibration_text_it_cannot_read() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let run = Run::spawn(Command::new(lemur_bin()).args(["warp-pack", "--model", "qwen3-0.6b", "--calib", "/nonexistent/calib.txt"])).wait();
    let err = String::from_utf8_lossy(&run.stderr).into_owned();
    assert_eq!(run.status.code(), Some(5), "exit 5, the run failed:\n{err}");
    assert!(err.contains("--calib /nonexistent/calib.txt"), "it names the file it could not read:\n{err}");
}

#[test]
fn warp_pack_refuses_a_model_it_cannot_find() {
    let run = Run::spawn(Command::new(lemur_bin()).args(["warp-pack", "--model", "/nonexistent/model.gguf"])).wait();
    assert_eq!(run.status.code(), Some(3), "exit 3, no model:\n{}", String::from_utf8_lossy(&run.stderr));
}
