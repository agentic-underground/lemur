//! STORY — the user runs a Qwen wholly on the CPU and its parallel work runs on lemur's spinning
//! team; the user splits it with the GPU and no team starts, so the threads that wait while the
//! GPU computes are the thread pool's, which sleep.
//!
//! Its own test binary: the CPU time is the kernel's count for this process's reaped children
//! (getrusage RUSAGE_CHILDREN), so no other test here may start a child.

use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

fn children_cpu_s() -> f64 {
    // SAFETY: getrusage writes one rusage into the zeroed struct it is given.
    let r = unsafe {
        let mut r: libc::rusage = std::mem::zeroed();
        assert_eq!(libc::getrusage(libc::RUSAGE_CHILDREN, &mut r), 0);
        r
    };
    let t = |v: libc::timeval| v.tv_sec as f64 + v.tv_usec as f64 / 1e6;
    t(r.ru_utime) + t(r.ru_stime)
}

/// Run lemur with `vram` layers in VRAM; also report whether a team thread was ever seen in it.
fn run(vram: &str, tokens: &str) -> (Output, bool) {
    let child = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-0.6b", "--vram", vram, "--raw", "--ignore-eos", "--max-tokens", tokens])
            .args(["--prompt", "The history of the printing press begins"]),
    );
    let (pid, stop, seen) = (child.id(), Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let watcher = {
        let (stop, seen) = (stop.clone(), seen.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                for t in std::fs::read_dir(format!("/proc/{pid}/task")).into_iter().flatten().flatten() {
                    if std::fs::read_to_string(t.path().join("comm")).is_ok_and(|c| c.starts_with("lemur-team")) {
                        seen.store(true, Ordering::SeqCst);
                    }
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        })
    };
    let out = child.wait();
    stop.store(true, Ordering::SeqCst);
    watcher.join().unwrap();
    assert!(out.status.success(), "lemur --vram {vram} exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    (out, seen.load(Ordering::SeqCst))
}

#[test]
fn the_team_runs_a_cpu_only_qwen_and_a_split_one_keeps_the_sleeping_pool() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }

    let (_, cpu_team) = run("0", "64");
    assert!(cpu_team, "a run wholly on the CPU started no lemur-team thread");

    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return println!("SKIPPED (the split half) — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    // One layer on the CPU, 27 on the GPU: each token, the CPU threads run one layer, then wait
    // while the GPU runs the rest.
    let (cpu0, t0) = (children_cpu_s(), Instant::now());
    let (_, split_team) = run("27", "512");
    let (cpu, wall) = (children_cpu_s() - cpu0, t0.elapsed().as_secs_f64());
    assert!(!split_team, "a run with layers on the GPU started a lemur-team thread");

    // Measured on the desktop's 12 threads: the pool held 6.1 cores; a team that never sleeps, 10.6.
    let threads = lemur::threads::threads() as f64;
    let cores = cpu / wall;
    assert!(
        cores < 0.7 * threads,
        "the split run held {cores:.2} cores ({cpu:.1} s of CPU in {wall:.1} s) of the {threads} the CPU path runs on: \
         the waiting threads did not sleep"
    );
    println!("split run: {cores:.2} cores of {threads}, {cpu:.1} s of CPU in {wall:.1} s");
}
