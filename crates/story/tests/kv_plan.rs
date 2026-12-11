//! STORY — a person asks a card for an answer whose KV cache the card cannot hold, and is told so in
//! one line before the weights load, with the `--max-tokens` that does fit at that placement and
//! cache type, and what the cheaper default cache holds when `--kv-f32` is set. Every run that fits
//! still runs: the length the refusal names, and the default cache at the length refused under f32.
//!
//! The edge has two halves. (1) No crash, ever: every length lemur names, and every length it
//! accepts, answers. Here: the length named answers and one more is refused, so the length named is
//! the longest accepted. (2) No false refusal more than 2% below the real edge. Measured against
//! main at this point (long-ops kv_edge.py, two halves, GPU-1): refused from 104 796, main answers at
//! 104 796 and runs out of memory at 106 891, so the refusal is under 2% early. That half needs main's
//! binary beside this one, so it is the edge probe's check, not this story's.
//!
//! Before this story lemur loaded the model, reserved ~16 GB of the 25.4 GiB f32 cache for 119 002
//! positions on a 24 GB card, and died after 1.2 s with `GPU: alloc KV cache:
//! DriverError(CUDA_ERROR_OUT_OF_MEMORY, ...)`, naming nothing that fits (long-ops kvplan-011b9ad).
//! The cache is reserved for prompt + `--max-tokens` positions, not for `--ctx`: a short answer
//! under a long `--ctx` reserves almost nothing, so the trigger is a run that NEEDS the positions.

use std::io::Read;
use std::process::Command;
use std::time::{Duration, Instant};
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";
/// 119 000 answer tokens after a 2-token prompt: 119 002 f32 positions at 224 KiB are 25.4 GiB,
/// past a 24 GiB card; the default f16 cache for them is 12.7 GiB, which fits beside the weights.
const ASKED: &str = "119000";
const BASE: [&str; 11] = ["run", "--model", "qwen3-0.6b", "--raw", "--vram", "28", "--ctx", "120000", "--prompt", "The lemur", "--ignore-eos"];

/// MiB the card holds in all, by NVML: the story needs one that cannot hold the f32 cache.
fn card_total_mib() -> Option<f64> {
    let out = Command::new("nvidia-smi").args(["--query-gpu=index,memory.total", "--format=csv,noheader,nounits"]).output().ok()?;
    let want = std::env::var("CUDA_VISIBLE_DEVICES").ok().and_then(|v| v.split(',').next().map(|s| s.trim().to_string())).unwrap_or_else(|| "0".into());
    String::from_utf8_lossy(&out.stdout).lines().find_map(|l| {
        let mut f = l.split(',').map(str::trim);
        (f.next()? == want).then(|| f.next()?.parse().ok())?
    })
}

/// Whether NVML lists `pid` as holding memory on any card right now.
fn on_a_card(pid: u32) -> bool {
    let out = Command::new("nvidia-smi").args(["--query-compute-apps=pid", "--format=csv,noheader"]).output();
    out.map(|o| String::from_utf8_lossy(&o.stdout).lines().any(|l| l.trim() == pid.to_string())).unwrap_or(false)
}

/// A run started, sampled by NVML until it exits or prints its first output, then killed with its
/// group: (exit code if it exited, its first stdout bytes, stderr, seconds, whether it was ever on a
/// card).
fn sampled(extra: &[&str]) -> (Option<i32>, String, String, f64, bool) {
    let t = Instant::now();
    let mut run = Run::spawn(Command::new(lemur_bin()).args(BASE).args(extra));
    let pid = run.id();
    let mut out = run.take_stdout();
    let (tx, rx) = std::sync::mpsc::channel();
    // An answer is text, not a byte: a run that dies on the card still ends its stdout with a newline.
    std::thread::spawn(move || {
        let (mut got, mut b) = (Vec::new(), [0u8; 64]);
        loop {
            let n = out.read(&mut b).unwrap_or(0);
            got.extend_from_slice(&b[..n]);
            if n == 0 || got.iter().any(|c| !c.is_ascii_whitespace()) {
                break;
            }
        }
        let _ = tx.send(if got.iter().any(|c| !c.is_ascii_whitespace()) { got } else { Vec::new() });
    });
    let mut seen = false;
    let first = loop {
        seen |= on_a_card(pid);
        if let Ok(b) = rx.recv_timeout(Duration::from_millis(20)) {
            break b;
        }
        assert!(t.elapsed() < Duration::from_secs(45), "{extra:?}: no output and no exit in 45 s");
    };
    let secs = t.elapsed().as_secs_f64();
    if !first.is_empty() {
        // Answering: that is all a fitting run must show. The group is killed on drop.
        drop(run);
        return (None, String::from_utf8_lossy(&first).into_owned(), String::new(), secs, seen);
    }
    while !run.exited() {
        seen |= on_a_card(pid);
        std::thread::sleep(Duration::from_millis(20));
    }
    let o = run.wait();
    (o.status.code(), String::new(), String::from_utf8_lossy(&o.stderr).into_owned(), secs, seen)
}

#[test]
fn a_person_asks_a_card_for_an_answer_its_kv_cache_cannot_hold_and_is_told_what_fits_before_the_load() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let Some(total) = card_total_mib() else {
        return println!("SKIPPED — no NVIDIA card answers nvidia-smi on this machine");
    };
    if total >= 25.4 * 1024.0 {
        return println!("SKIPPED — this card holds {total:.0} MiB, enough for the f32 cache the story must be refused");
    }

    // The control first: the default f16 cache for the same 119 002 positions fits, and runs. It is
    // also the sampler's control: a run that uses the card must be seen on it.
    let (code, first, err, secs, seen) = sampled(&["--max-tokens", ASKED]);
    assert!(code.is_none() && !first.is_empty(), "the default cache at {ASKED} tokens fits a {total:.0} MiB card and was not answered (exit {code:?}, {secs:.1} s):\n{err}");
    assert!(seen, "the sampler never saw a run that answers on the card: it cannot tell a refusal from a load");
    println!("default f16 cache, --max-tokens {ASKED}: answering after {secs:.1} s");

    // The subject: the f32 cache cannot fit. Refused in one line, before the weights load: quickly,
    // and never on the card.
    let (code, first, err, secs, seen) = sampled(&["--kv-f32", "--max-tokens", ASKED]);
    assert_eq!(code, Some(9), "--kv-f32 --max-tokens {ASKED} on a {total:.0} MiB card was not refused as too long ({secs:.1} s):\n{first}{err}");
    assert!(first.is_empty(), "a refused run answered anyway: {first}");
    assert_eq!(err.trim().lines().count(), 1, "the refusal is one line:\n{err}");
    assert!(!seen, "the refused run took memory on the card: it was refused after the load, not before:\n{err}");
    assert!(secs < 0.6, "the refusal took {secs:.2} s; the load it replaces failed at 1.2 s:\n{err}");
    println!("--kv-f32 --max-tokens {ASKED}: refused in {secs:.2} s — {}", err.trim());
    let line = err.trim();
    assert!(line.contains(ASKED), "the refusal does not name the answer asked for: {line}");
    let named = |after: &str| -> usize {
        let i = line.find(after).unwrap_or_else(|| panic!("the refusal does not say `{after}`: {line}")) + after.len();
        line[i..].chars().take_while(char::is_ascii_digit).collect::<String>().parse().unwrap_or_else(|_| panic!("no number after `{after}`: {line}"))
    };
    let fits = named("it fits --max-tokens ");
    let cheaper = named("drop --kv-f32: the default cache fits --max-tokens ");
    assert!(fits > 0 && fits < 119_000, "the f32 length named, {fits}, is not under the one refused: {line}");
    assert!(cheaper >= 119_000, "the default cache holds {ASKED} here (it ran, above), but the refusal names {cheaper}: {line}");

    // The length named is the edge itself: one more is refused, by the same test.
    let (code, _, err, _, seen) = sampled(&["--kv-f32", "--max-tokens", &(fits + 1).to_string()]);
    assert!(code == Some(9) && !seen, "--kv-f32 --max-tokens {}, one past the length named, was not refused before the load (exit {code:?}):\n{err}", fits + 1);
    // What the refusal names fits: the f32 cache at that length answers.
    let (code, first, err, secs, _) = sampled(&["--kv-f32", "--max-tokens", &fits.to_string()]);
    assert!(code.is_none() && !first.is_empty(), "--kv-f32 --max-tokens {fits}, the length the refusal named, did not answer (exit {code:?}, {secs:.1} s):\n{err}");
    println!("--kv-f32 --max-tokens {fits}, as named: answering after {secs:.1} s");
}
