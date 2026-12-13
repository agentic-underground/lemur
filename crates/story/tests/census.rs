//! STORY — a person deciding which long-document gears to build dumps one read of a document
//! (`LEMUR_DUMP_ATTN`) and asks `lemur census` what its attention looks like: per layer, how much of
//! the document holds the weight, how well each page ranker finds it, what a page mean costs, and
//! which of the design's kill lines fire (docs/part-b/design-warp.md, WB03).

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

#[test]
fn a_person_dumps_a_document_s_attention_and_reads_its_census() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    if !Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false) {
        return println!("SKIPPED — no card: the dump is written by a prompt read in VRAM");
    }
    let dir = std::env::temp_dir().join(format!("lemur-census-story-{}", std::process::id()));
    let doc: String = (1..=120).map(|i| format!("On day {i} the lemur read page {i} of the manual and wrote down what it learned. ")).collect();
    let out = Run::spawn(Command::new(lemur_bin()).env("LEMUR_DUMP_ATTN", &dir).args(["run", "--model", "qwen3-0.6b", "--raw", "--vram", "28", "--max-tokens", "1", "--prompt", &doc])).wait();
    assert!(out.status.success(), "the dumping run exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));

    let out = Run::spawn(Command::new(lemur_bin()).args(["census", "--dump", dir.to_str().unwrap(), "--layer-step", "9"])).wait();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "lemur census exited {:?}\n{err}", out.status);
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("census wrote no JSON ({e}):\n{}", String::from_utf8_lossy(&out.stdout)));
    let _ = std::fs::remove_dir_all(&dir);

    let positions = v["positions"].as_u64().expect("positions");
    assert!(positions > 2000, "the document read as {positions} tokens");
    assert_eq!(v["head_dim"], 128);
    let layers = v["per_layer"].as_array().expect("per_layer");
    assert_eq!(layers.iter().map(|l| l["layer"].as_u64().unwrap()).collect::<Vec<_>>(), vec![0, 9, 18, 27], "--layer-step 9 of 28 layers");
    for l in layers {
        assert!(l["samples"].as_u64().unwrap() > 0, "layer {} took no rows", l["layer"]);
        let near = l["a_near_share"]["1e-2"]["p50"].as_f64().expect("near share");
        assert!(near > 0.0 && near <= 1.0, "layer {}: near share {near}", l["layer"]);
        // The witness: a real model's rows are not flat, so some mass sits in the window and sinks.
        let far = l["g_beyond_per_kv_head"].as_array().expect("beyond");
        assert!(far.iter().all(|b| (0.0..1.0).contains(&b.as_f64().unwrap())), "layer {}: {far:?}", l["layer"]);
        assert!(l["c_recall"]["page mean"]["at_25"].as_f64().is_some(), "layer {}: {}", l["layer"], l["c_recall"]);
    }
    let kills = v["kill_lines"].as_array().expect("kill_lines");
    assert!(kills.iter().any(|k| k["item"] == "WB06-WB09") && kills.iter().all(|k| k["fired"].is_boolean()), "{kills:?}");
    // The lines are also said to the person, one each, on stderr.
    assert!(err.contains("WB06-WB09") && err.contains("WB11"), "{err}");
    println!("census of {positions} tokens: {}", err.lines().filter(|l| l.contains("WB")).collect::<Vec<_>>().join(" | "));
}
