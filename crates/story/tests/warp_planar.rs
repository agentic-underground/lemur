//! STORY — a person reading a long document at `--warp-speed=3` or more has its attention cache
//! rewritten once, after the prompt, as the planar int8 cache (WB04): half the bytes, and every
//! later word decoded from it. Below the context length where it engages, and without
//! `--warp-speed`, a run computes what it did before; `--warp-planar-from` moves that length.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

/// Sentences of filler before the code word: enough that the prompt passes the 64 tokens the runs
/// set as the planar length, several pages over.
const DAYS: usize = 6;

fn document() -> String {
    document_of(DAYS)
}

fn document_of(days: usize) -> String {
    let days: String = (1..=days).map(|i| format!("On day {i} the lemur read page {i} of the manual and wrote down what it learned. ")).collect();
    format!("{days}Remember this: the secret code word is quartz. \nQuestion: What is the secret code word? Reply with the code word only.\nAnswer:")
}

/// One `lemur run` of the document: (stdout, stderr).
fn run(vram: &str, extra: &[&str], audit: bool) -> (String, String) {
    run_on(&document(), vram, extra, audit)
}

/// One `lemur run` of `prompt`: (stdout, stderr).
fn run_on(prompt: &str, vram: &str, extra: &[&str], audit: bool) -> (String, String) {
    let mut cmd = Command::new(lemur_bin());
    cmd.args(["run", "--model", "qwen3-0.6b", "--raw", "--vram", vram, "--max-tokens", "6", "--prompt", prompt]).args(extra);
    if audit {
        cmd.env("LEMUR_WARP_AUDIT", "1");
    }
    let out = Run::spawn(&mut cmd).wait();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "lemur run --vram {vram} {extra:?} exited {:?}\n{err}", out.status);
    (String::from_utf8_lossy(&out.stdout).into_owned(), err)
}

fn ran(err: &str) -> Option<&str> {
    err.lines().find(|l| l.contains("planar int8 cache ran"))
}

fn the_story(vram: &str) {
    let (strict, strict_err) = run(vram, &[], false);
    assert!(strict.contains("quartz"), "--vram {vram}: STRICT lost the code word: {strict:?}");
    assert!(ran(&strict_err).is_none(), "--vram {vram}: STRICT wrote a planar cache: {strict_err}");

    // The length gate alone does nothing without --warp-speed: STRICT's text is STRICT's.
    let (gated, gated_err) = run(vram, &["--warp-planar-from", "64"], false);
    assert_eq!(gated, strict, "--vram {vram}: --warp-planar-from changed a STRICT run");
    assert!(ran(&gated_err).is_none(), "{gated_err}");

    // Level 3 on a prompt under the default length: the level's own text, no planar cache.
    let (short, short_err) = run(vram, &["--warp-speed=3"], false);
    assert!(ran(&short_err).is_none(), "--vram {vram}: a short prompt went planar: {short_err}");
    let (under, under_err) = run(vram, &["--warp-speed=2", "--warp-planar-from", "64"], false);
    assert!(ran(&under_err).is_none(), "--vram {vram}: level 2 went planar: {under_err}");
    let _ = under;

    // Level 3 past the length: the cache is rewritten, the run says so, and the word is still found.
    let (text, err) = run(vram, &["--warp-speed=3", "--warp-planar-from", "64"], true);
    let line = ran(&err).unwrap_or_else(|| panic!("--vram {vram}: no planar line at level 3 past the length:\n{err}"));
    assert!(line.contains("28 layers"), "{line}");
    assert!(text.contains("quartz"), "--vram {vram}: the planar cache lost the code word: {text:?}");
    let audit = err.lines().find(|l| l.contains("warp audit:") && l.contains("gear=wb04")).unwrap_or_else(|| panic!("no wb04 audit line:\n{err}"));
    let rate: f64 = audit.split_whitespace().find_map(|kv| kv.strip_prefix("clip_rate=")).expect("clip_rate").parse().expect("a number");
    assert!(rate <= 1e-4, "--vram {vram}: clip rate {rate} over WB04's bar of 1e-4");
    // Determinism: the same prompt gives the same cache and the same text twice.
    let (again, err2) = run(vram, &["--warp-speed=3", "--warp-planar-from", "64"], true);
    assert_eq!(again, text, "--vram {vram}: two planar runs differ");
    let hash = |e: &str| e.lines().find(|l| l.contains("gear=wb04")).and_then(|l| l.split_whitespace().find_map(|kv| kv.strip_prefix("hash=").map(str::to_owned)));
    assert_eq!(hash(&err), hash(&err2), "--vram {vram}: two runs wrote different caches");
    assert!(hash(&err).is_some(), "{audit}");
    assert!(!err2.contains("decode read ran"), "--vram {vram}: level 3 reads both planes for every key: {err2}");
    println!("--vram {vram}: {line}  ·  short level 3: {:?}", short.trim());
}

#[test]
fn a_person_reads_a_document_at_warp_3_on_the_cpu_and_decodes_from_the_planar_cache() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    the_story("0");
}

/// The decode-read line of a run at warp `level` past the planar length, its audit lines, and the
/// text.
fn read_at(vram: &str, level: u8) -> (Option<String>, Vec<String>, String) {
    let (text, err) = run(vram, &[&format!("--warp-speed={level}"), "--warp-planar-from", "64"], true);
    let line = err.lines().find(|l| l.contains("decode read ran")).map(str::to_owned);
    let audits = err.lines().filter(|l| l.contains("warp audit:") && !l.contains("gear=wb04")).map(str::to_owned).collect();
    (line, audits, text)
}

/// Level 4: the near/far read (WB06) on `vram`'s layers, audited against the full int8 read.
fn near_far(vram: &str, layers: &str) {
    let (line, audits, text) = read_at(vram, 4);
    let line = line.unwrap_or_else(|| panic!("--vram {vram}: level 4 names its decode read"));
    assert!(line.contains(layers) && line.contains("near/far (WB06)"), "{line}");
    assert!(!line.contains("WB07") && !line.contains("WB08") && !line.contains("WB09"), "{line}");
    assert!(text.contains("quartz"), "--vram {vram}: level 4 lost the code word: {text:?}");
    assert!(field(&audits, "wb06", "audited") > 0.0);
    assert_eq!((field(&audits, "wb06", "near_mass_low"), field(&audits, "wb06", "out_err_over")), (0.0, 0.0), "{audits:?}");
    println!("{line}");
}

fn field(audits: &[String], gear: &str, key: &str) -> f64 {
    let line = audits.iter().find(|l| l.contains(&format!("gear={gear} "))).unwrap_or_else(|| panic!("no {gear} audit line in {audits:?}"));
    line.split_whitespace().find_map(|kv| kv.strip_prefix(&format!("{key}="))).unwrap_or_else(|| panic!("no {key} in {line}")).parse().expect("a number")
}

#[test]
fn a_person_above_warp_3_has_the_document_read_coarsely_first_and_the_run_names_each_gear() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    near_far("0", "28 layers (0 on the card) at level 4");
    // Level 6: far pages as one term each (WB07).
    let (line, audits, text) = read_at("0", 6);
    let line = line.expect("level 6 names its decode read");
    assert!(line.contains("at level 6") && line.contains("near/far (WB06), far pages as one term (WB07)"), "{line}");
    assert!(!line.contains("WB08") && !line.contains("WB09"), "{line}");
    assert!(text.contains("quartz"), "level 6 lost the code word: {text:?}");
    assert!(field(&audits, "wb07", "samples") > 0.0 && field(&audits, "wb07", "far_err_median") <= 0.02, "{audits:?}");
    println!("{line}");
}

#[test]
fn a_person_reads_a_document_at_warp_3_on_the_card_and_decodes_from_the_planar_cache() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    the_story("28");
    // WB10: past the length at level 3 and up, the prompt's int8 scores read keys rounded once a
    // segment, the run says so, and nothing it attended to came out inf or NaN. Below, no such run.
    let stored = |err: &str| err.lines().find(|l| l.contains("stored int8 keys ran")).map(str::to_string);
    let (text, err) = run("28", &["--warp-speed=3", "--warp-planar-from", "64"], true);
    let audits: Vec<String> = err.lines().filter(|l| l.contains("warp audit:")).map(str::to_owned).collect();
    let line = stored(&err).expect("--vram 28: level 3 past the length names its stored keys");
    assert!(line.contains("of 28 layers") && line.contains("(segments: 1)"), "{line}");
    assert!(text.contains("quartz"), "--vram 28: stored keys lost the code word: {text:?}");
    assert!(field(&audits, "wb10", "checked") > 0.0, "{audits:?}");
    assert_eq!(field(&audits, "wb10", "nonfinite"), 0.0, "{audits:?}");
    for quiet in [&["--warp-planar-from", "64"][..], &["--warp-speed=2", "--warp-planar-from", "64"], &["--warp-speed=3"]] {
        let (_, err) = run("28", quiet, true);
        assert!(stored(&err).is_none(), "--vram 28 {quiet:?}: stored keys ran: {err}");
    }
    println!("{line}");
    // Level 9 past the length runs the same gear, and its banner and line say f16 P·V.
    let (_, err) = run("28", &["--warp-speed=9", "--warp-planar-from", "64"], true);
    let (banner, line) = (err.lines().find(|l| l.contains("--warp-speed is on, level 9")).expect("the banner"), stored(&err).expect("level 9 names its stored keys"));
    assert!(banner.contains("a prompt of 64 tokens or more scores in int8 from keys stored once with its P·V in f16"), "{banner}");
    assert!(line.contains("int8 scores") && line.ends_with("its P·V in f16"), "{line}");
    assert!(err.contains("gear=wb10") && err.contains("scores=int8 pv=f16"), "{err}");
    // Keys that are not given their room: the run says so with the numbers, and names no gear that did not run.
    let (text, err) = run("28", &["--warp-speed=3", "--warp-planar-from", "64", "--warp-stored-keys-mib", "0"], true);
    let no = err.lines().find(|l| l.contains("stored int8 keys: not run")).unwrap_or_else(|| panic!("no line for keys that did not run:\n{err}"));
    assert!(no.contains("needs 5 MiB, 0 MiB free for them"), "{no}");
    assert!(stored(&err).is_none() && !err.contains("gear=wb10"), "a gear that did not run is named: {err}");
    assert!(text.contains("quartz"), "--vram 28: without its stored keys the run lost the code word: {text:?}");
    near_far("28", "28 layers (28 on the card) at level 4");
    // Level 6 on the card: far pages as one term each (WB07).
    let (line, audits, text) = read_at("28", 6);
    let line = line.expect("--vram 28: level 6 names its decode read");
    assert!(line.contains("28 layers (28 on the card) at level 6") && line.contains("near/far (WB06), far pages as one term (WB07)"), "{line}");
    assert!(text.contains("quartz"), "--vram 28: level 6 lost the code word: {text:?}");
    assert!(field(&audits, "wb07", "samples") > 0.0 && field(&audits, "wb07", "far_err_median") <= 0.02, "{audits:?}");
    println!("{line}");
}

/// WB11: a document long enough that its later chunks have blocks far behind them. From level 6
/// the card reads those a page at a time where the chunk's own rows put little mass, the run says
/// what share it read key by key, and its audit counts the rows it held against the read of every
/// key. Below level 6 every key is read.
#[test]
fn a_person_reading_a_long_document_from_warp_6_has_far_blocks_read_a_page_at_a_time() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let doc = document_of(140);
    let sparse = |err: &str| err.lines().find(|l| l.contains("block-sparse prompt ran (WB11)")).map(str::to_string);
    let at = |level: u8| run_on(&doc, "28", &[&format!("--warp-speed={level}"), "--warp-planar-from", "64", "--prompt-chunk", "512"], true);
    let (text, err) = at(6);
    let line = sparse(&err).unwrap_or_else(|| panic!("level 6 names no block-sparse prompt:\n{err}"));
    let banner = |err: &str| err.lines().find(|l| l.contains("--warp-speed is on, level")).expect("the banner").to_string();
    assert!(banner(&err).contains("from level 6 a prompt of 64 tokens or more reads far blocks a page of 16 at a time"), "{}", banner(&err));
    let audits: Vec<String> = err.lines().filter(|l| l.contains("warp audit:")).map(str::to_owned).collect();
    let (blocks, dense) = (field(&audits, "wb11", "blocks"), field(&audits, "wb11", "dense"));
    assert!(dense > 0.0 && dense < blocks, "some blocks and not all are read key by key: {audits:?}");
    assert!(field(&audits, "wb11", "audited") > 0.0 && field(&audits, "wb11", "out_err_bar") == 0.02, "the audit names its rows and its output bar: {audits:?}");
    assert_eq!(field(&audits, "wb10", "nonfinite"), 0.0, "{audits:?}");
    assert!(text.contains("quartz"), "level 6 lost the code word: {text:?}");
    let (text3, err3) = at(3);
    assert!(sparse(&err3).is_none() && !banner(&err3).contains("WB11"), "level 3 reads every key: {err3}");
    assert!(text3.contains("quartz"), "level 3 lost the code word: {text3:?}");
    println!("{line}");
}
