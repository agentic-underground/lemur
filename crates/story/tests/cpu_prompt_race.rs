//! STORY — a person pastes a short prompt into a CPU run on the GPU server and lemur reads it faster
//! than llama.cpp reads the same prompt on the same CPU, from the same Q8_0 weights, with the answer
//! byte for byte the one a token-by-token read gives.
//!
//! The rival's rates are the published board's, measured on one machine: they are a calibration of
//! that CPU, not of CPUs in general. On any other CPU the race has no calibrated opponent, so it says
//! SKIPPED and why; the text check still runs everywhere.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

/// The machine the board was measured on, and llama.cpp's CPU prompt rate there (board at lemur
/// 7250d25, 2026-12-10: medians of 3, no GPU in the container, llama.cpp at 32 threads, its fastest
/// median in a 3-round sweep of 8/16/24/32): 718.6 tok/s at 264 tokens and 789.8 at 528.
/// lemur runs at its DEFAULT thread count here, as a person running it with no flags gets: the race
/// is against llama.cpp at its best, not lemur at a hand-picked count.
/// The board machine's CPU, by the model number its /proc/cpuinfo name ends with.
const BOARD_CPU: &str = "13900F";
const BOARD_THREADS: usize = 32;
const LLAMA_AT_264: f64 = 718.6;
const LLAMA_AT_528: f64 = 789.8;

/// About 22 tokens a sentence, the same every run: 12 sentences are ~259 tokens, 24 are ~535.
fn prompt_of(sentences: usize) -> String {
    (1..=sentences).map(|i| format!("On day {i} the lemur read page {i} of the manual and wrote down what it learned. ")).collect()
}

fn traced(prompt: &str, extra: &[&str], tokens: usize, tag: &str) -> (Vec<u8>, serde_json::Value) {
    let out_file = std::env::temp_dir().join(format!("lemur-cpu-race-{}-{tag}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            // A CUDA-linked build may hand a CPU run's work to a visible card; this is a CPU race.
            .env("CUDA_VISIBLE_DEVICES", "")
            // lemur's own default thread count: a caller's RAYON_NUM_THREADS would pick it instead.
            .env_remove("RAYON_NUM_THREADS")
            .args(["run", "--model", "qwen3-0.6b", "--raw", "--ignore-eos", "--vram", "0", "--trace"])
            .args(["--prompt", prompt])
            .args(["--max-tokens", &tokens.to_string()])
            .args(extra)
            .arg("--trace-out")
            .arg(&out_file),
    )
    .wait();
    assert!(out.status.success(), "lemur {extra:?} exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);
    assert_eq!(v.pointer("/tokens/generated").and_then(|x| x.as_u64()), Some(tokens as u64), "{tag}: {v}");
    (out.stdout, v)
}

fn n(v: &serde_json::Value, k: &str) -> f64 {
    v.pointer(k).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("{k} missing in {v}"))
}

/// This machine's CPU model name, from /proc/cpuinfo.
fn cpu_name() -> Option<String> {
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("model name"))?;
    Some(line.split_once(':')?.1.trim().to_string())
}

fn loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg").map(|s| s.split_whitespace().next().unwrap_or("?").to_string()).unwrap_or_else(|_| "?".into())
}

/// The mean clock of the cores, in MHz, as /proc/cpuinfo has it now.
fn mhz() -> f64 {
    let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let clocks: Vec<f64> = info.lines().filter(|l| l.starts_with("cpu MHz")).filter_map(|l| l.split_once(':')?.1.trim().parse().ok()).collect();
    clocks.iter().sum::<f64>() / clocks.len().max(1) as f64
}

/// The loadavg under which a CPU prompt rate is worth taking. It is checked once and never waited
/// for: the race runs under the server lock, and a waiter holding the lock stalls every other lane.
/// Waiting for a quiet box is the caller's job, outside the lock.
const QUIET_LOAD: f64 = 2.0;

/// Ok if the 1-minute loadavg is under QUIET_LOAD now; Err(loadavg) if not.
fn quiet() -> Result<(), f64> {
    let now = loadavg().parse::<f64>().unwrap_or(f64::INFINITY);
    if now < QUIET_LOAD { Ok(()) } else { Err(now) }
}

/// The answer to a prompt of about `near` tokens, read in the default chunks, is the one a
/// token-by-token read gives, byte for byte. Returns the chunked run's trace.
fn same_answer(sentences: usize, near: usize) -> serde_json::Value {
    let prompt = prompt_of(sentences);
    let answer = 32;
    let (one, _) = traced(&prompt, &["--prompt-chunk", "1"], answer, &format!("by-token-{near}"));
    let (chunked, first) = traced(&prompt, &[], answer, &format!("chunked-{near}"));
    let tokens = n(&first, "/tokens/prompt");
    assert!((tokens - near as f64).abs() <= 0.05 * near as f64, "the prompt is {tokens} tokens, not about {near}");
    let at = one.iter().zip(&chunked).position(|(a, b)| a != b);
    assert!(one == chunked, "the chunked answer differs from the token-by-token one at byte {at:?} of {} and {}", one.len(), chunked.len());
    println!("on the cpu, a {tokens}-token prompt: the chunked answer is the token-by-token one, {} bytes", one.len());
    first
}

/// The answer check, then the chunked prompt rate's median of three against llama.cpp's on the
/// board's machine.
fn race(sentences: usize, near: usize, llama: f64) {
    // A rate taken under someone else's load says nothing about lemur: time on a quiet box or not at all.
    if let Err(load) = quiet() {
        return println!("SKIPPED — the race: the 1-minute loadavg is {load:.1}, not under {QUIET_LOAD}; no rate is taken on a busy box");
    }
    println!("quiet: loadavg {} < {QUIET_LOAD}; timing", loadavg());
    let prompt = prompt_of(sentences);
    let (load, clock) = (loadavg(), mhz());
    let first = same_answer(sentences, near);
    let tokens = n(&first, "/tokens/prompt");
    let mut rates = vec![n(&first, "/tokens/prompt_tokens_per_s")];
    println!("run 1: {:.1} tok/s · loadavg {load} · {clock:.0} MHz (both taken before the answer check)", rates[0]);
    for r in 1..3 {
        let (load, clock) = (loadavg(), mhz());
        rates.push(n(&traced(&prompt, &[], 1, &format!("rate-{near}-{r}")).1, "/tokens/prompt_tokens_per_s"));
        println!("run {}: {:.1} tok/s · loadavg {load} · {clock:.0} MHz (before the run)", r + 1, rates[r]);
    }
    rates.sort_by(|a, b| a.total_cmp(b));
    let rate = rates[1];
    let (name, threads) = (cpu_name().unwrap_or_default(), std::thread::available_parallelism().map_or(0, |n| n.get()));
    println!("on the cpu, a {tokens}-token prompt: read at {rate:.1} tok/s (median of {rates:?}) · llama.cpp {llama} on the board · loadavg {}", loadavg());
    if !name.ends_with(BOARD_CPU) || threads != BOARD_THREADS {
        return println!("SKIPPED — the race: llama.cpp's CPU prompt rate is calibrated on a {BOARD_CPU} with {BOARD_THREADS} threads, this is a {name} with {threads}");
    }
    assert!(rate > llama, "lemur read a {tokens}-token prompt on the cpu at {rate:.1} tok/s; llama.cpp reads it at {llama} on this machine");
}

/// The half of the story that holds today, and gates: a short CPU prompt read in chunks gives the
/// token-by-token answer, at both of the board's sizes.
#[test]
fn a_person_with_a_short_prompt_on_the_cpu_gets_the_token_by_token_answer() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    same_answer(12, 264);
    same_answer(24, 528);
}

// ON DEMAND, not a landing gate. At lemur 5c49cfd's default 14 threads the server's sweep harness
// (n=5, medians [min–max]) read 1,074.9 [1,028.2–1,223.8] tok/s against 718.6, and 878.0
// [826.4–943.1] against 789.8: the second's worst run is only 5% clear, taken under load. A gate
// that a neighbouring lane's load can turn red is worse than none, so these stay `ignore`d and run
// at the integration level: on the board's machine, quiet and under the server lock, with
// `cargo test -p story --test cpu_prompt_race -- --ignored`.
#[test]
#[ignore = "ON DEMAND, under the server lock: llama.cpp reads 718.6 tok/s at 264 tokens (board at 7250d25); lemur 5c49cfd at its default 14 threads read a median 1,074.9 in the sweep harness, not yet in this test"]
fn a_person_with_a_264_token_prompt_on_the_cpu_has_it_read_faster_than_llama_cpp() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    race(12, 264, LLAMA_AT_264);
}

#[test]
#[ignore = "ON DEMAND, under the server lock: llama.cpp reads 789.8 tok/s at 528 tokens (board at 7250d25); lemur 5c49cfd at its default 14 threads read a median 878.0 in the sweep harness, worst run 826.4 under load (5% clear), not yet in this test"]
fn a_person_with_a_528_token_prompt_on_the_cpu_has_it_read_faster_than_llama_cpp() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    race(24, 528, LLAMA_AT_528);
}
