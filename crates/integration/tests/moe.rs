//! INTEGRATION — the user runs a 30B mixture-of-experts Qwen, cold from the SSD, reads the
//! answer, and reads which of its experts the answer needed: the kernel's page cache, read with
//! mincore(2) against the file's own tensor table, says which expert weights came off the disk.

use std::process::Command;
use story::{lemur_bin, model, model_lock, Run};

const MODEL_FILE: &str = "Qwen3-30B-A3B-Q8_0.gguf";

/// The cold story reads the page cache over this file, so no other run may read it meanwhile —
/// from this binary or from a gate in another checkout: every story here holds the machine-wide
/// lock on it for its whole run.
fn exclusive() -> std::fs::File {
    model_lock(MODEL_FILE)
}

/// Where a run with `--vram-experts` keeps the experts' use counts: beside the model.
fn experts_file() -> Option<std::path::PathBuf> {
    model(MODEL_FILE).ok().map(|p| p.with_extension("experts.json"))
}

/// The use counts are removed before and after a story, so no story reads another's.
struct Fresh(Option<std::path::PathBuf>);
impl Fresh {
    fn new() -> Fresh {
        let f = experts_file();
        if let Some(p) = &f {
            let _ = std::fs::remove_file(p);
        }
        Fresh(f)
    }
}
impl Drop for Fresh {
    fn drop(&mut self) {
        if let Some(p) = &self.0 {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn warm(extra: &[&str], tokens: usize, tag: &str) -> (serde_json::Value, String) {
    let (v, text, _) = warm_err(extra, tokens, tag);
    (v, text)
}

/// `warm`, and what the run said on stderr.
fn warm_err(extra: &[&str], tokens: usize, tag: &str) -> (serde_json::Value, String, String) {
    let out_file = std::env::temp_dir().join(format!("lemur-moe-{}-{tag}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-30b-a3b", "--raw", "--ignore-eos", "--trace"])
            .args(["--max-tokens", &tokens.to_string()])
            .args(["--prompt", "The three primary colours are"])
            .args(extra)
            .arg("--trace-out")
            .arg(&out_file),
    )
    .wait();
    assert!(out.status.success(), "lemur {extra:?} exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);
    (v, String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// What the expert cache did, from the run's stderr line `lemur: experts — chosen N, in VRAM N,
/// copied in N, copied for one chunk N, on the CPU N; uploaded N (N MiB), evicted N, holding N (N MiB)`.
struct CacheLine {
    chosen: u64,
    in_vram: u64,
    copied_in: u64,
    uploaded_mib: u64,
    for_a_chunk: u64,
    on_cpu: u64,
    held_mib: u64,
}

fn cache_line(stderr: &str) -> CacheLine {
    let line = stderr.lines().find(|l| l.starts_with("lemur: experts — ")).unwrap_or_else(|| panic!("no expert-cache line on stderr:\n{stderr}"));
    let after = |key: &str| -> u64 {
        let rest = &line[line.find(key).unwrap_or_else(|| panic!("no {key:?} in {line:?}")) + key.len()..];
        rest.trim_start_matches([' ', '(']).split(|c: char| !c.is_ascii_digit()).next().and_then(|n| n.parse().ok()).unwrap_or_else(|| panic!("no number after {key:?} in {line:?}"))
    };
    CacheLine {
        chosen: after("chosen"),
        in_vram: after("in VRAM"),
        copied_in: after("copied in"),
        // The first parenthesis on the line is the uploaded total's MiB.
        uploaded_mib: after("("),
        for_a_chunk: after("copied for one chunk"),
        on_cpu: after("on the CPU"),
        held_mib: line.rsplit('(').next().and_then(|r| r.split(' ').next()).and_then(|n| n.parse().ok()).unwrap_or_else(|| panic!("no held MiB in {line:?}")),
    }
}

#[test]
fn what_the_expert_cache_says_it_holds_is_what_the_card_holds() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let peak_mib = |v: &serde_json::Value| v.pointer("/vram/peak_process_bytes").and_then(|x| x.as_f64()).expect("NVML's peak for lemur") / 1048576.0;
    let (split, _, _) = warm_err(&["--vram", "48", "--experts-file", "none"], 4, "split");
    // Four tokens and the prompt's choose about 8 GiB of experts, so a 16 GiB cache stops short of
    // its budget and what lemur says it holds differs from the budget: NVML has to agree with lemur,
    // not with the flag.
    let (part, _, part_err) = warm_err(&["--vram", "48", "--vram-experts", "16", "--experts-file", "none"], 4, "part");
    let c = cache_line(&part_err);
    assert!(c.held_mib + 1024 < 16384, "four tokens filled the cache to {} MiB, so the check cannot tell the holding from the budget", c.held_mib);
    let grew = peak_mib(&part) - peak_mib(&split);
    // NVML samples, so copies after its last reading go unseen: it read 20 MiB (four experts) under
    // lemur's 8180 on a 16 GiB budget. 1% of the holding admits that and refuses the budget.
    println!("expert cache — lemur holds {} MiB; NVML saw lemur's VRAM grow {grew:.1} MiB", c.held_mib);
    assert!((grew - c.held_mib as f64).abs() <= 0.01 * c.held_mib as f64, "lemur says it holds {} MiB of experts and NVML saw {grew:.1} MiB more than the split", c.held_mib);
}

#[test]
fn a_person_splits_a_moe_qwen_between_vram_and_ram() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let timed = story::quiet("the MoE split's rate");
    let (cpu, cpu_text) = warm(&["--vram", "0"], 32, "cpu");
    let (split, split_text) = warm(&["--vram", "48"], 32, "split");
    assert_eq!(split_text, cpu_text, "the split answered differently from the CPU");

    // Every layer's attention (Q, K, V, O ≈ 20 MB at Q8_0) and router (1 MB, F32), times 48, plus the
    // 331 MB head: ~1281 MiB of weights, and a CUDA context on top. The experts (28.7 GiB) stay in RAM.
    let vram = split.pointer("/vram/peak_process_bytes").and_then(|x| x.as_f64()).expect("NVML reading") / f64::from(1 << 20);
    assert!((1281.0..2048.0).contains(&vram), "NVML saw {vram} MiB for the split: {split}");

    let n = |v: &serde_json::Value| v.pointer("/tokens/decode_tokens_per_s").and_then(|x| x.as_f64()).unwrap();
    let (rc, rs) = (n(&cpu), n(&split));
    println!("MoE split — CPU {rc:.1} tok/s · attention, router and head in VRAM {rs:.1} tok/s · {vram:.0} MiB VRAM");
    // With the AVX2 CPU path, warm: CPU 10.1-10.2 tok/s, split 13.0-13.3 — 1.29-1.30x.
    assert!(!timed || rs >= 1.15 * rc, "the split decoded at {rs} tok/s, the CPU at {rc}");
}

#[test]
fn a_person_gives_the_card_to_the_experts_a_run_uses() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let timed = story::quiet("the expert cache's rate with counts");
    let _counts = Fresh::new();
    // What a person does: run once, and keep running with the counts left beside the model. One run
    // seeds the counts; each run with counts then reads its own copy of them, so no run is warmed by
    // the one before it. Three ALTERNATED triples, compared by median: the CPU runs the
    // experts the card does not hold, so a gate's other work slows one run and not its neighbour.
    // A cold fill (no counts) copies experts in during the decode, so on a slow PCIe link it reads at
    // or below the split: it is reported here and gated by its own story.
    let dir = std::env::temp_dir();
    let seed = dir.join(format!("lemur-moe-seed-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&seed);
    let seed_s = seed.to_str().expect("a UTF-8 temp path").to_owned();
    warm(&["--vram", "48", "--vram-experts", "8", "--experts-file", &seed_s], 128, "seed");
    let (mut splits, mut caches, mut colds, mut cold_lines) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..3 {
        let mine = dir.join(format!("lemur-moe-pre{i}-{}.json", std::process::id()));
        std::fs::copy(&seed, &mine).expect("a copy of the seeded counts");
        let mine_s = mine.to_str().expect("a UTF-8 temp path").to_owned();
        let (split, split_text) = warm(&["--vram", "48"], 128, &format!("split{i}"));
        let (cache, cache_text, _) = warm_err(&["--vram", "48", "--vram-experts", "8", "--experts-file", &mine_s], 128, &format!("cache{i}"));
        let (cold, cold_text, cold_err) = warm_err(&["--vram", "48", "--vram-experts", "8", "--experts-file", "none"], 128, &format!("cold{i}"));
        let _ = std::fs::remove_file(&mine);
        assert_eq!(cache_text, split_text, "with experts in VRAM and earlier counts the text changed");
        assert_eq!(cold_text, split_text, "with experts filling VRAM the text changed");
        splits.push(split);
        caches.push(cache);
        colds.push(cold);
        cold_lines.push(cache_line(&cold_err));
    }
    let _ = std::fs::remove_file(&seed);

    // The split holds ~1418 MiB; up to 8 GiB of experts join it as they are first used. A cache that
    // never filled reads like the split, and one past its budget reads over 1418 + 8192 + slack.
    let mib = |v: &serde_json::Value| v.pointer("/vram/peak_process_bytes").and_then(|x| x.as_f64()).expect("NVML") / f64::from(1 << 20);
    let (vs, vc) = (mib(&splits[0]), mib(&caches[0]));
    assert!(vc >= vs + 2048.0 && vc <= vs + 8192.0 + 512.0, "NVML: split {vs} MiB, with the expert cache {vc} MiB");

    let median = |runs: &[serde_json::Value]| {
        let mut r: Vec<f64> = runs.iter().map(|v| v.pointer("/tokens/decode_tokens_per_s").and_then(|x| x.as_f64()).unwrap()).collect();
        r.sort_by(f64::total_cmp);
        r[r.len() / 2]
    };
    let (rs, rc, rcold) = (median(&splits), median(&caches), median(&colds));
    let copied: Vec<u64> = cold_lines.iter().map(|c| c.uploaded_mib).collect();
    println!("MoE expert cache, median of 3 alternated — split {rs:.1} tok/s, {vs:.0} MiB · with 8 GiB of experts and earlier counts {rc:.1} tok/s, {vc:.0} MiB · with no counts {rcold:.1} tok/s, copying in {copied:?} MiB");
    assert!(!timed || rc >= 1.2 * rs, "with earlier counts the expert cache decoded at {rc} tok/s, the split at {rs}");
}

#[test]
#[ignore = "PENDING: copy-in during the decode backs off on a slow PCIe link, or moves to a copy stream"]
fn a_cold_expert_cache_pays_off_on_a_slow_link() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let timed = story::quiet("a cold expert cache's rate");
    // A first run with an expert budget and no counts copies experts in as tokens choose them. On a
    // PCIe gen-1 link (2 GB/s) the copying cancels the cache: cold over split read 0.83 to 1.05, where
    // gen-4 cards read 1.79. The cache should pay off on its first run as it does on its second.
    let (mut splits, mut colds) = (Vec::new(), Vec::new());
    for i in 0..3 {
        splits.push(warm(&["--vram", "48"], 128, &format!("csplit{i}")).0);
        colds.push(warm(&["--vram", "48", "--vram-experts", "8", "--experts-file", "none"], 128, &format!("ccold{i}")).0);
    }
    let median = |runs: &[serde_json::Value]| {
        let mut r: Vec<f64> = runs.iter().map(|v| v.pointer("/tokens/decode_tokens_per_s").and_then(|x| x.as_f64()).unwrap()).collect();
        r.sort_by(f64::total_cmp);
        r[r.len() / 2]
    };
    let (rs, rc) = (median(&splits), median(&colds));
    println!("MoE cold expert cache, median of 3 alternated — split {rs:.1} tok/s · filling 8 GiB cold {rc:.1} tok/s");
    assert!(!timed || rc >= 1.2 * rs, "a cold expert cache decoded at {rc} tok/s, the split at {rs}");
}

#[test]
fn a_person_runs_a_moe_twice_and_the_counts_keep_both_runs() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let counts = Fresh::new();
    let path = counts.0.clone().expect("model path");
    let args = ["--vram", "48", "--vram-experts", "8"];
    let (first, first_text, first_err) = warm_err(&args, 128, "use1");

    // The run left every expert's use count beside the model: 8 experts in each of 48 layers for
    // every token through the model — the prompt's and all but the last generated one.
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).expect("the use counts beside the model")).expect("json");
    let uses = v["uses"].as_array().expect("uses per layer");
    assert_eq!(uses.len(), 48, "{v}");
    let total: u64 = uses.iter().flat_map(|l| l.as_array().expect("a layer").iter()).map(|n| n.as_u64().expect("a count")).sum();
    assert!(total >= 48 * 8 * 127, "{total} expert uses recorded");

    // The run says what its expert cache did with every choice: each was already in VRAM, copied in
    // then, copied for one prompt chunk, or computed on the CPU.
    let c1 = cache_line(&first_err);
    assert_eq!(c1.chosen, total, "the cache counted {} choices and the use counts hold {total}", c1.chosen);
    assert_eq!(
        c1.in_vram + c1.copied_in + c1.for_a_chunk + c1.on_cpu,
        c1.chosen,
        "every choice is one of in VRAM, copied in, copied for one chunk or on the CPU"
    );
    assert!(c1.copied_in > 0 && c1.uploaded_mib >= c1.copied_in * 4, "{} experts copied in, {} MiB uploaded", c1.copied_in, c1.uploaded_mib);

    // The second run makes the same choices, and the file keeps both runs': nothing it carried is lost.
    let (second, second_text, _) = warm_err(&args, 128, "use2");
    assert_eq!(second_text, first_text, "the second run wrote different text");
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).expect("the use counts beside the model")).expect("json");
    let both: u64 = v["uses"].as_array().expect("uses per layer").iter().flat_map(|l| l.as_array().expect("a layer").iter()).map(|n| n.as_u64().expect("a count")).sum();
    assert_eq!(both, 2 * total, "after two runs of {total} choices each the counts hold {both}");
    let n = |v: &serde_json::Value| v.pointer("/tokens/decode_tokens_per_s").and_then(|x| x.as_f64()).unwrap();
    println!("MoE expert cache by use — first run {:.1} tok/s · second {:.1} tok/s · {both} recorded uses", n(&first), n(&second));
}

#[test]
fn a_person_keeps_the_expert_counts_where_they_choose_or_nowhere() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let beside = Fresh::new();
    let beside = beside.0.clone().expect("model path");
    let mine = std::env::temp_dir().join(format!("lemur-experts-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&mine);
    let mine_s = mine.to_str().expect("a UTF-8 temp path").to_owned();

    let (_, chosen_text) = warm(&["--vram", "48", "--vram-experts", "2", "--experts-file", &mine_s], 16, "mine");
    assert!(mine.is_file(), "no counts at {}", mine.display());
    assert!(!beside.exists(), "counts were written beside the model as well: {}", beside.display());
    let _ = std::fs::remove_file(&mine);

    let (_, none_text) = warm(&["--vram", "48", "--vram-experts", "2", "--experts-file", "none"], 16, "none");
    assert!(!mine.exists() && !beside.exists(), "--experts-file none wrote counts");
    assert_eq!(none_text, chosen_text, "the counts file changed the text");
}

/// Why a `--cold` run was refused, taken from lemur-trace's own refusal line, when that is the reason
/// it failed; None for a run that succeeded or failed for anything else.
fn cold_refused(succeeded: bool, stderr: &str) -> Option<String> {
    const REFUSAL: &str = "cold start FAILED: ";
    if succeeded {
        return None;
    }
    stderr.lines().find_map(|l| l.split_once(REFUSAL).map(|(_, why)| why.trim().to_owned()))
}

#[test]
fn a_cold_start_refused_by_a_busy_page_cache_is_a_skip_and_nothing_else_is() {
    let refused = "lemur-trace: cold start FAILED: 99.0% of the model file is still in the page cache after eviction — another process maps it. Stop it, or run without --cold\n";
    let why = cold_refused(false, refused).expect("the refusal is a skip");
    assert!(why.starts_with("99.0% of the model file is still in the page cache"), "{why}");
    assert_eq!(cold_refused(true, refused), None, "a run that succeeded is not skipped");
    assert_eq!(cold_refused(false, "Error: CUDA_ERROR_OUT_OF_MEMORY\n"), None, "another failure is not skipped");
}

#[test]
fn a_person_runs_a_moe_qwen_and_reads_which_experts_it_needed() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let out_file = std::env::temp_dir().join(format!("lemur-moe-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-30b-a3b", "--max-tokens", "16", "--trace", "--cold", "--vram", "0"])
            .args(["--prompt", "What is the capital of France? Answer in one short sentence."])
            .arg("--trace-out")
            .arg(&out_file),
    )
    .wait();
    let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    // Another process holding the model mapped keeps it in the page cache, so --cold refuses: the
    // machine cannot give a cold start now, which says nothing about lemur. Any other failure fails.
    if let Some(why) = cold_refused(out.status.success(), &stderr) {
        let _ = std::fs::remove_file(&out_file);
        return println!("SKIPPED — --cold refused: {why}");
    }
    assert!(out.status.success(), "lemur exited {:?}\n{stderr}", out.status);
    assert!(stdout.contains("Paris"), "no Paris in the answer: {stdout:?}");
    assert!(stderr.contains("experts"), "no experts line in the report:\n{stderr}");
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);

    let e = v.get("experts").unwrap_or_else(|| panic!("no experts in the report: {v}"));
    let per_layer: Vec<u64> = e["touched_per_layer"].as_array().expect("touched_per_layer").iter().map(|x| x.as_u64().unwrap()).collect();
    let total = e["experts_per_layer"].as_u64().expect("experts_per_layer");
    let used = e["used_per_token"].as_u64().expect("used_per_token");
    assert_eq!(per_layer.len(), 48, "Qwen3-30B-A3B has 48 layers: {e}");
    // Every layer routed every token to `used` experts, so it read at least that many — and no more
    // than it has. A witness that saw nothing, or everything, fails here.
    for (l, &t) in per_layer.iter().enumerate() {
        assert!(t >= used && t <= total, "layer {l}: {t} experts read, {used} used per token, {total} exist: {e}");
    }
    let touched: u64 = per_layer.iter().sum();
    assert!(touched < 48 * total, "every expert of every layer was read for a 16-token answer: {e}");

    // A second reading: the process's own block reads cover the expert bytes the page cache holds.
    let (touched_b, read_b) = (e["touched_bytes"].as_f64().unwrap(), v.pointer("/process/block_read_bytes").and_then(|x| x.as_f64()).unwrap());
    assert!(read_b >= 0.9 * touched_b, "the page cache holds {touched_b} expert bytes, the process read {read_b}: {v}");

    println!(
        "MoE — experts read per layer {:.1} of {total} (min {}, max {}) · {:.2} of {:.1} GiB of expert weights · {:.1} tok/s",
        touched as f64 / 48.0,
        per_layer.iter().min().unwrap(),
        per_layer.iter().max().unwrap(),
        touched_b / f64::from(1 << 30),
        e["expert_bytes"].as_f64().unwrap() / f64::from(1 << 30),
        v.pointer("/tokens/decode_tokens_per_s").and_then(|x| x.as_f64()).unwrap_or(0.0)
    );
}

/// A prompt of about 22 tokens a sentence, the same every run.
fn prompt_of(sentences: usize) -> String {
    (1..=sentences).map(|i| format!("On day {i} the lemur read page {i} of the manual and wrote down what it learned. ")).collect()
}

/// `prompt`, from a file, at the split with 8 GiB of experts and no counts read or kept: the trace
/// and the text.
fn prompt_run(prompt: &str, extra: &[&str], tokens: usize, tag: &str) -> (serde_json::Value, String) {
    let dir = std::env::temp_dir();
    let file = dir.join(format!("lemur-moe-prompt-{}-{tag}.txt", std::process::id()));
    std::fs::write(&file, prompt).expect("write the prompt file");
    let file_s = file.to_str().expect("a UTF-8 temp path").to_owned();
    let out_file = dir.join(format!("lemur-moe-{}-{tag}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-30b-a3b", "--raw", "--ignore-eos", "--trace"])
            .args(["--vram", "48", "--vram-experts", "8", "--experts-file", "none", "--prompt-file", &file_s])
            .args(["--max-tokens", &tokens.to_string()])
            .args(extra)
            .arg("--trace-out")
            .arg(&out_file),
    )
    .wait();
    let _ = std::fs::remove_file(&file);
    assert!(out.status.success(), "lemur {extra:?} exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);
    (v, String::from_utf8_lossy(&out.stdout).into_owned())
}

/// INTEGRATION — a person gives the 30B on one card a 16k-token document and the answer starts
/// within a minute: the prompt is read in chunks, each chosen expert once per chunk for every row
/// that chose it, and a shorter prompt's answer is the one a token-by-token read gives.
#[test]
fn a_person_gives_the_30b_a_long_document_and_it_is_read_in_chunks() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let n = |v: &serde_json::Value, k: &str| v.pointer(k).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("{k} missing in {v}"));
    let timed = story::quiet("a 16k prompt's rate");
    let (one, one_text) = prompt_run(&prompt_of(40), &["--prompt-chunk", "1"], 32, "by-token");
    let (chunked, chunked_text) = prompt_run(&prompt_of(40), &[], 32, "chunked");
    assert_eq!(chunked_text, one_text, "the chunked prompt's answer differs from the token-by-token one");
    let (long, _) = prompt_run(&prompt_of(730), &[], 4, "long");
    let tokens = n(&long, "/tokens/prompt");
    assert!(tokens >= 15000.0, "the long prompt is {tokens} tokens; the story is about 16k");
    let (slow, fast, rate) = (n(&one, "/tokens/prompt_tokens_per_s"), n(&chunked, "/tokens/prompt_tokens_per_s"), n(&long, "/tokens/prompt_tokens_per_s"));
    let first = n(&long, "/timing/first_token_s");
    println!("MoE prompt — {} tokens token by token {slow:.1} tok/s, in chunks {fast:.1} · {tokens} tokens in chunks {rate:.1} tok/s, first token at {first:.1} s", n(&one, "/tokens/prompt"));
    // llama.cpp reads a 16k prompt at ~650 tok/s on this card; a minute to the first token is 270.
    assert!(!timed || rate >= 270.0, "a {tokens}-token prompt read at {rate:.1} tok/s, its first token at {first:.1} s");
}

/// INTEGRATION — a person runs the 30B with the experts it uses on the card (20 GiB, about what a
/// plain run fits on a 24 GiB card) and a long answer decodes at 70 tok/s or more: each layer's
/// chosen experts that the card holds run in one launch. The answer is the one the CPU gives.
#[test]
fn a_person_runs_the_30b_with_its_experts_on_the_card_and_a_long_answer_decodes_at_70() {
    let _file = exclusive();
    let _fresh = Fresh::new();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    if !Command::new("nvidia-smi").arg("-L").output().is_ok_and(|o| o.status.success()) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let timed = story::quiet("the 30B's decode rate with experts on the card");
    let (_, cpu_text) = warm(&["--vram", "0"], 1024, "fused-cpu");
    let (card, card_text, card_err) = warm_err(&["--vram", "48", "--vram-experts", "20", "--experts-file", "none"], 1024, "fused-card");
    let rate = card.pointer("/tokens/decode_tokens_per_s").and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("no decode rate in {card}"));
    let c = cache_line(&card_err);
    println!("30B, 20 GiB of experts, 1024 tokens — {rate:.1} tok/s · chosen {} in VRAM {} on the CPU {}", c.chosen, c.in_vram, c.on_cpu);
    assert_eq!(card_text, cpu_text, "the answer with the experts on the card differs from the CPU's");
    // On an empty card the same placement reads 73.6-78.2 tok/s run to run, clocks pinned and the
    // card under 50 C, so the spread is not the card's state. 70 sits under the slowest run; one
    // launch per expert, the way this decoded before, reads ~60.
    assert!(!timed || rate >= 70.0, "decoded at {rate:.1} tok/s with 20 GiB of experts on the card");
}

/// INTEGRATION — a person pins more experts than the card has room for, and the answer still
/// comes: when the card runs out of room for an expert copy, that expert and the rest run on the
/// CPU, and one line says where the room ran out of what was asked. A run never dies half-way for
/// want of expert room. A run whose copies all fit has not tested this, and fails.
#[test]
fn a_person_pins_more_experts_than_the_card_holds_and_the_answer_still_comes() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    if !Command::new("nvidia-smi").arg("-L").output().is_ok_and(|o| o.status.success()) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    // 30 GiB is past what a 24 GiB card has free beside the layers. At 20 GiB the budget, not the
    // card, ran out first, and nothing here was tested. The prompt must also CHOOSE more experts
    // than that room: a sentence repeated 300 times routes narrowly and, now that an expert a few
    // rows choose runs on the CPU instead of being copied, copied only ~13.6 GiB. Varied text does:
    // this repository's docs and gpu.rs (18 024 tokens on the 3090) ran out at 20 353 MiB of 25 211
    // copied. The text moves as the tree does; the line asserted below says when it stops reaching.
    let asked_mib = 30 * 1024;
    let (run, text, err) = prompt_run_err(&varied_text(28_000), &["--vram-experts", "30"], 32, "overfull");
    let v = run.unwrap_or_else(|status| panic!("a run pinned to 30 GiB of experts died with {status}:\n{err}"));
    let generated = v.pointer("/tokens/generated").and_then(|x| x.as_f64()).unwrap_or(0.0);
    assert_eq!(generated, 32.0, "the answer stopped at {generated} of 32 tokens:\n{err}");
    assert!(!text.is_empty(), "no answer text");
    let ran_out: Vec<&str> = err.lines().filter(|l| l.starts_with("lemur: the card ran out of room at ")).collect();
    let held = cache_line(&err).held_mib;
    assert!(!ran_out.is_empty(), "the card held every expert the run copied ({held} MiB of {asked_mib} asked), so the out-of-room path never ran:\n{err}");
    println!("{}", ran_out[0]);
    assert_eq!(ran_out.len(), 1, "the line is said once per run, not per failed copy:\n{err}");
    assert!(ran_out[0].contains(&format!("of the {asked_mib} MiB of experts asked for; the rest run on the CPU")), "{}", ran_out[0]);
    assert!(held < asked_mib, "the cache says it holds {held} MiB, all of the {asked_mib} asked, yet ran out");
}

/// INTEGRATION — a person runs the 30B with experts copied as it goes, and its experts are pinned
/// split in RAM only when they ask with --pin-experts: the arena pins ~29 GiB of RAM that cannot be
/// swapped, and is built before ready, so a plain run never builds it. The answer is the same either way.
#[test]
fn a_person_pins_the_30b_experts_in_ram_only_when_they_ask() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    if !Command::new("nvidia-smi").arg("-L").output().is_ok_and(|o| o.status.success()) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let tried = |err: &str| err.lines().any(|l| l.starts_with("lemur: experts pinned in RAM") || l.starts_with("lemur: experts are repacked as they are copied"));
    let (plain, plain_text, plain_err) = prompt_run_err(&prompt_of(10), &["--vram-experts", "8"], 8, "unpinned");
    plain.unwrap_or_else(|status| panic!("a plain run died with {status}:\n{plain_err}"));
    assert!(!tried(&plain_err), "a run without --pin-experts set out to pin its experts:\n{plain_err}");
    let (asked, asked_text, asked_err) = prompt_run_err(&prompt_of(10), &["--vram-experts", "8", "--pin-experts"], 8, "pinned");
    asked.unwrap_or_else(|status| panic!("a --pin-experts run died with {status}:\n{asked_err}"));
    assert!(tried(&asked_err), "--pin-experts neither pinned the experts nor said why not:\n{asked_err}");
    assert_eq!(asked_text, plain_text, "pinning the experts changed the answer");
}

/// Prose and code that route widely: the first `bytes` of this repository's docs (every `.md` under
/// docs, in path order), then the first `bytes` of crates/lemur/src/gpu.rs.
fn varied_text(bytes: usize) -> String {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    fn mds(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).expect("read docs").map(|e| e.expect("a docs entry").path()) {
            if e.is_dir() {
                mds(&e, out);
            } else if e.extension().is_some_and(|x| x == "md") {
                out.push(e);
            }
        }
    }
    let mut files = Vec::new();
    mds(&root.join("docs"), &mut files);
    files.sort();
    let mut docs: Vec<u8> = files.iter().flat_map(|f| std::fs::read(f).expect("read a doc")).collect();
    docs.truncate(bytes);
    let mut code = std::fs::read(root.join("crates/lemur/src/gpu.rs")).expect("read gpu.rs");
    code.truncate(bytes);
    docs.extend(code);
    String::from_utf8_lossy(&docs).into_owned()
}

/// `prompt_run` at `--vram 48` and the given expert flags, returning a failed run rather than
/// panicking on it: Ok(trace) or Err(exit status), and the text and stderr either way.
fn prompt_run_err(prompt: &str, extra: &[&str], tokens: usize, tag: &str) -> (Result<serde_json::Value, String>, String, String) {
    let dir = std::env::temp_dir();
    let file = dir.join(format!("lemur-moe-prompt-{}-{tag}.txt", std::process::id()));
    std::fs::write(&file, prompt).expect("write the prompt file");
    let file_s = file.to_str().expect("a UTF-8 temp path").to_owned();
    let out_file = dir.join(format!("lemur-moe-{}-{tag}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-30b-a3b", "--raw", "--ignore-eos", "--trace"])
            .args(["--vram", "48", "--experts-file", "none", "--prompt-file", &file_s])
            .args(["--max-tokens", &tokens.to_string()])
            .args(extra)
            .arg("--trace-out")
            .arg(&out_file),
    )
    .wait();
    let _ = std::fs::remove_file(&file);
    let (text, err) = (String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned());
    if !out.status.success() {
        return (Err(format!("{:?}", out.status)), text, err);
    }
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);
    (Ok(v), text, err)
}

/// INTEGRATION — a person runs the 30B with no placement flags, a second time, and sends it a
/// ~240-token prompt: it is read faster than llama.cpp reads it on the same card. "A second time" is
/// a counts file one earlier run of other text left; the first run's cold rate is printed beside.
#[test]
#[ignore = "PENDING: llama.cpp reads ~240 tokens of the 30B at 153.5 tok/s on a 3090; lemur's default reads 213 tokens at 80.6 warm, 49.8 cold"]
fn a_person_sends_the_30b_a_short_prompt_and_it_is_read_faster_than_llama_cpp() {
    let _file = exclusive();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    if !Command::new("nvidia-smi").arg("-L").output().is_ok_and(|o| o.status.success()) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let counts = std::env::temp_dir().join(format!("lemur-moe-race-{}.experts.json", std::process::id()));
    let counts_s = counts.to_str().expect("a UTF-8 temp path").to_owned();
    let _ = std::fs::remove_file(&counts);
    let timed = story::quiet("the 30B's short prompt race");
    let (cold, _) = plain_prompt_read(&prompt_of(11), "none", 1, "race-cold");
    let other: String = (200..360).map(|i| format!("On day {i} the lemur read page {i} of the manual and wrote down what it learned. ")).collect();
    plain_prompt_read(&other, &counts_s, 32, "race-first");
    let mut rates = Vec::new();
    let mut prompt = 0;
    for run in 0..3 {
        let (v, _) = plain_prompt_read(&prompt_of(11), &counts_s, 1, &format!("race-warm{run}"));
        prompt = v.pointer("/tokens/prompt").and_then(|x| x.as_u64()).expect("prompt tokens");
        rates.push(v.pointer("/tokens/prompt_tokens_per_s").and_then(|x| x.as_f64()).expect("prompt rate"));
    }
    let _ = std::fs::remove_file(&counts);
    let cold_rate = cold.pointer("/tokens/prompt_tokens_per_s").and_then(|x| x.as_f64()).expect("prompt rate");
    let mut sorted = rates.clone();
    sorted.sort_by(f64::total_cmp);
    println!("30B, no placement flags, a {prompt}-token prompt: {:.1} tok/s warm (median of {rates:.1?}), {cold_rate:.1} cold", sorted[1]);
    assert!((225..=250).contains(&prompt), "the prompt is {prompt} tokens, not ~240");
    assert!(!timed || sorted[1] >= 153.5, "a {prompt}-token prompt was read at a median {:.1} tok/s warm ({rates:.1?}); cold {cold_rate:.1}", sorted[1]);
}

/// A run of `prompt` at the placement a plain run fits, keeping the experts' counts in `counts` (or
/// `none`), decoding `tokens`: the trace and the text.
fn plain_prompt_read(prompt: &str, counts: &str, tokens: usize, tag: &str) -> (serde_json::Value, String) {
    let dir = std::env::temp_dir();
    let file = dir.join(format!("lemur-moe-prompt-{}-{tag}.txt", std::process::id()));
    std::fs::write(&file, prompt).expect("write the prompt file");
    let out_file = dir.join(format!("lemur-moe-{}-{tag}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_file);
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-30b-a3b", "--raw", "--ignore-eos", "--trace", "--experts-file", counts])
            .arg("--prompt-file")
            .arg(&file)
            .args(["--max-tokens", &tokens.to_string(), "--trace-out"])
            .arg(&out_file),
    )
    .wait();
    let _ = std::fs::remove_file(&file);
    assert!(out.status.success(), "lemur {tag} exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_file).expect("trace file")).expect("json");
    let _ = std::fs::remove_file(&out_file);
    (v, String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Warp level 5 (`int4`, G05): a person asks for it by name and the 30B's experts run in 4 bits,
/// streamed onto the card from the `.warp` sidecar beside the model and kept there: the run says so
/// on its start line, runs no expert on the CPU, and the answer still reads as an answer. Its loss
/// against level 4 is the rail's to measure, not this story's.
#[test]
fn a_person_asks_for_warp_int4_and_the_experts_run_in_4_bits_from_the_sidecar() {
    let _file = exclusive();
    let path = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    let gpu_present = Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false);
    if !gpu_present {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    // A run builds a missing sidecar; a story does not write 16 GB beside someone's model.
    if !path.with_extension("warp").exists() {
        return println!("SKIPPED — no .warp sidecar beside {}: `lemur warp-pack qwen3-30b-a3b` makes one", path.display());
    }
    let _fresh = Fresh::new();
    let (_, text, err) = warm_err(&["--vram", "48", "--warp-speed=int4"], 24, "int4");
    assert!(err.contains("lemur: warp_level=5"), "level 5 is the level in force:\n{err}");
    let said = err.lines().find(|l| l.contains("4-bit experts")).unwrap_or_else(|| panic!("no line names the 4-bit experts:\n{err}"));
    assert!(said.contains(".warp"), "the start line names the sidecar the experts come from: {said}");
    let c = cache_line(&err);
    assert_eq!(c.on_cpu, 0, "every expert runs on the card in 4 bits, none on the CPU:\n{err}");
    assert!(c.copied_in > 0, "the experts a prompt chooses are streamed in:\n{err}");
    let lower = text.to_lowercase();
    let named = ["red", "blue", "yellow", "green"].iter().filter(|c| lower.contains(*c)).count();
    assert!(named >= 2, "the answer names primary colours: {text:?}");
    println!("int4 — {} chosen, {} copied in, {} MiB uploaded, 0 on the CPU: {text:?}", c.chosen, c.copied_in, c.uploaded_mib);
}
