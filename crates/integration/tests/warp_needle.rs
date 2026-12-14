//! INTEGRATION — a person gives the 30B on one card a 121k-token document with one number in it,
//! asks for the number at warp speed, and gets it back: at level 3, and at levels 4 and 5, whose
//! cheaper experts must not cost the answer.
//!
//! The document is the bench's 121,808-token one (`publish/public/docs/bench.md`, "The same document
//! at 121,808 tokens"): the number in its first sentence, then a page a day, then "Answer: the number
//! the lemur must remember is". It is a file outside the repository named by `LEMUR_NEEDLE_121K`;
//! without it, or without a card, the story is SKIPPED. Every run takes the same placement, 21 GiB of
//! experts asked for, so what the runs differ in is arithmetic, not which experts the card holds.
//! STRICT reads it first: a document STRICT cannot answer says nothing about a warp level.

use std::process::Command;
use story::{lemur_bin, model, model_lock, Run};

const MODEL_FILE: &str = "Qwen3-30B-A3B-Q8_0.gguf";

/// The number the document states: the digits after its first "must remember is".
fn needle(doc: &str) -> String {
    let at = doc.find("must remember is ").expect("the document states a number") + "must remember is ".len();
    doc[at..].chars().take_while(|c| c.is_ascii_digit()).collect()
}

#[test]
fn the_30b_finds_the_121k_needle_at_warp_3_4_and_5() {
    let Some(file) = std::env::var_os("LEMUR_NEEDLE_121K") else {
        return println!("SKIPPED — LEMUR_NEEDLE_121K names no 121k needle document");
    };
    let _lock = model_lock(MODEL_FILE);
    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    if !Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi");
    }
    let doc = std::fs::read_to_string(&file).expect("read the 121k needle document");
    let want = needle(&doc);
    assert!(!want.is_empty(), "the document states a number");
    let answer = |warp: Option<u8>| {
        let mut cmd = Command::new(lemur_bin());
        cmd.args(["run", "--model", path.to_str().unwrap(), "--raw", "--max-tokens", "16", "--experts-file", "none", "--vram", "48", "--vram-experts", "21"]);
        if let Some(level) = warp {
            cmd.arg(format!("--warp-speed={level}"));
        }
        let out = Run::spawn(cmd.arg("--prompt-file").arg(&file)).wait();
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{warp:?} exited {:?}\n{err}", out.status);
        let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        println!("{}: {text}", warp.map_or("STRICT".into(), |level| format!("warp {level}")));
        text
    };
    let strict = answer(None);
    assert!(strict.contains(&want), "STRICT does not name {want}, so the document tests no warp level: {strict}");
    let missed: Vec<String> = [3, 4, 5].into_iter().map(|level| (level, answer(Some(level)))).filter(|(_, text)| !text.contains(&want)).map(|(level, text)| format!("warp {level}: {text}")).collect();
    assert!(missed.is_empty(), "STRICT names {want}; these do not:\n{}", missed.join("\n"));
}
