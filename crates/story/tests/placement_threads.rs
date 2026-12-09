//! STORY — `lemur tune` saved a thread count in the placement file; the user runs the model plainly,
//! with no --trace, split between the card and the CPU, and the CPU layers run on that many workers.
//!
//! A split run's CPU work runs on rayon's pool (a CPU-only run's runs on lemur's spinning team). The
//! witness is the kernel's list of the run's threads: rayon's workers carry the process's own name,
//! the main thread one more, and the team and the drivers' threads other names.

use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

/// The most threads named `lemur` seen at once in a plain run at a placement file whose winner keeps
/// half the layers in VRAM and half in RAM, at `threads` threads.
fn workers_at(threads: usize) -> usize {
    let dir = std::env::temp_dir().join(format!("lemur-threads-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join(format!("t{threads}.placement.json"));
    let layers: Vec<&str> = std::iter::repeat_n("vram", 14).chain(std::iter::repeat_n("ram", 14)).collect();
    let doc = serde_json::json!({ "winner": 0, "candidates": [{ "layers": layers, "threads": threads }] });
    std::fs::write(&file, doc.to_string()).expect("placement file");
    let child = Run::spawn(
        Command::new(lemur_bin())
            .env_remove("RAYON_NUM_THREADS")
            .args(["run", "--model", "qwen3-0.6b", "--raw", "--ignore-eos", "--max-tokens", "48"])
            .arg("--placement")
            .arg(&file)
            .args(["--prompt", "The history of the printing press begins"]),
    );
    let (pid, stop, most) = (child.id(), Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
    let watcher = {
        let (stop, most) = (stop.clone(), most.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                let named = std::fs::read_dir(format!("/proc/{pid}/task"))
                    .into_iter()
                    .flatten()
                    .flatten()
                    .filter(|t| std::fs::read_to_string(t.path().join("comm")).is_ok_and(|c| c.trim() == "lemur"))
                    .count();
                most.fetch_max(named, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(10));
            }
        })
    };
    let out = child.wait();
    stop.store(true, Ordering::SeqCst);
    watcher.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "a run at {threads} threads exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    most.load(Ordering::SeqCst)
}

#[test]
fn a_plain_run_uses_the_thread_count_tune_saved_in_the_placement_file() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    if !Command::new("nvidia-smi").arg("-L").output().is_ok_and(|o| o.status.success()) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine, so no run is split");
    }
    let (two, five) = (workers_at(2), workers_at(5));
    println!("threads named lemur: placement at 2 threads {two}, at 5 threads {five}");
    assert_eq!(five - two.min(five), 3, "a placement file's 2 and 5 threads gave {two} and {five} workers: the run ignored the saved count");
}
