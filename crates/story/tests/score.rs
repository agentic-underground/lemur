//! STORY — a person asks how likely a model finds a text, position by position, with `lemur score`:
//! the run's prompt is the context, `--text-file` the text, fed one token at a time the way an answer
//! is decoded. Each position says which token came, its log-probability, and the token greedy decoding
//! would have picked there. It is what the sense rail's teacher-forced agreement and perplexity read.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";
const PROMPT: &str = "The history of the printing press begins";

fn lemur(args: &[&str]) -> std::process::Output {
    let out = Run::spawn(Command::new(lemur_bin()).args(args)).wait();
    assert!(out.status.success(), "lemur {args:?} exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    out
}

/// `lemur score` of `text` after PROMPT, at `vram`: the parsed JSON line.
fn score(text: &str, vram: &str, tag: &str) -> serde_json::Value {
    let f = std::env::temp_dir().join(format!("lemur-score-{}-{tag}.txt", std::process::id()));
    std::fs::write(&f, text).expect("write the text");
    let out = lemur(&["score", "--model", "qwen3-0.6b", "--raw", "--prompt", PROMPT, "--text-file", f.to_str().unwrap(), "--vram", vram]);
    let _ = std::fs::remove_file(&f);
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("score wrote no JSON ({e}):\n{}", String::from_utf8_lossy(&out.stdout)))
}

fn positions(v: &serde_json::Value) -> &Vec<serde_json::Value> {
    v.pointer("/positions").and_then(|p| p.as_array()).expect("a positions array")
}

fn ppl(v: &serde_json::Value) -> f64 {
    v.pointer("/ppl").and_then(|x| x.as_f64()).expect("ppl")
}

#[test]
fn a_person_asks_for_each_positions_likeliest_tokens_and_its_entropy() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let text = "of the movable type, which Gutenberg";
    let f = std::env::temp_dir().join(format!("lemur-score-{}-topk.txt", std::process::id()));
    std::fs::write(&f, text).expect("write the text");
    let base = ["score", "--model", "qwen3-0.6b", "--raw", "--prompt", PROMPT, "--text-file", f.to_str().unwrap(), "--vram", "0"];
    let plain: serde_json::Value = serde_json::from_slice(&lemur(&base).stdout).expect("plain score JSON");
    let mut with = base.to_vec();
    with.extend(["--top-k", "5"]);
    let topk: serde_json::Value = serde_json::from_slice(&lemur(&with).stdout).expect("--top-k score JSON");
    let _ = std::fs::remove_file(&f);

    assert!(positions(&plain).iter().all(|p| p.get("top").is_none() && p.get("entropy").is_none()), "without --top-k the JSON is as before");
    let ps = positions(&topk);
    assert_eq!(ps.len(), positions(&plain).len());
    for (i, (p, q)) in ps.iter().zip(positions(&plain)).enumerate() {
        assert_eq!(p["logprob"], q["logprob"], "position {i}: --top-k changed the scored logprob");
        let top = p["top"].as_array().unwrap_or_else(|| panic!("position {i}: no top: {p}"));
        assert_eq!(top.len(), 5, "position {i}: {top:?}");
        let lps: Vec<f64> = top.iter().map(|t| t["logprob"].as_f64().unwrap()).collect();
        assert!(lps.windows(2).all(|w| w[0] >= w[1]) && lps[0] <= 0.0, "position {i}: not sorted: {lps:?}");
        // The witness: the model's own greedy pick, from the decode path, heads the list.
        assert_eq!(top[0]["token"], p["argmax"], "position {i}: top {} but greedy picks {}", top[0]["token"], p["argmax"]);
        let h = p["entropy"].as_f64().unwrap_or_else(|| panic!("position {i}: no entropy"));
        assert!(h.is_finite() && h >= 0.0, "position {i}: entropy {h}");
        if p["token"] == p["argmax"] {
            assert!((lps[0] - p["logprob"].as_f64().unwrap()).abs() < 1e-9, "position {i}: the top logprob is the token's own");
        }
    }
}

#[test]
fn a_person_scores_the_model_s_own_answer_and_greedy_agrees_with_it_at_every_position() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    for vram in if gpu { vec!["0", "28"] } else { vec!["0"] } {
        let answer = String::from_utf8(lemur(&["run", "--model", "qwen3-0.6b", "--raw", "--ignore-eos", "--max-tokens", "48", "--prompt", PROMPT, "--vram", vram]).stdout).unwrap();
        let answer = answer.strip_suffix('\n').unwrap_or(&answer);
        let own = score(answer, vram, &format!("own{vram}"));
        let ps = positions(&own);
        assert!(ps.len() >= 40, "--vram {vram}: {} positions scored of a 48-token answer", ps.len());
        for (i, p) in ps.iter().enumerate() {
            let (tok, top, lp) = (p["token"].as_u64().unwrap(), p["argmax"].as_u64().unwrap(), p["logprob"].as_f64().unwrap());
            assert_eq!(tok, top, "--vram {vram}: at position {i} greedy picks {top}, the answer has {tok}");
            assert!(lp <= 0.0 && lp.is_finite(), "--vram {vram}: log-probability {lp} at {i}");
            // The rail's near-tie ruling reads STRICT's lead of its first choice over its second here.
            let m = p["margin"].as_f64().unwrap_or_else(|| panic!("--vram {vram}: no margin at {i}: {p}"));
            assert!(m >= 0.0 && m.is_finite(), "--vram {vram}: margin {m} at {i}");
        }
        // The witness: the same words shuffled are far less likely, so the numbers are about the text.
        let mut words: Vec<&str> = answer.split(' ').collect();
        words.reverse();
        let shuffled = score(&words.join(" "), vram, &format!("rev{vram}"));
        println!("--vram {vram}: {} positions, perplexity {:.2}; reversed {:.2}", ps.len(), ppl(&own), ppl(&shuffled));
        assert!(ppl(&own) >= 1.0 && ppl(&shuffled) > 4.0 * ppl(&own), "--vram {vram}: own {} reversed {}", ppl(&own), ppl(&shuffled));
    }
}
