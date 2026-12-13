//! STORY — the user runs `lemur tune` on a Qwen with a VRAM budget, reads a ranked table of the
//! placements it measured, and then runs the model with no placement flags at the winner's placement.
//! Every number is the WITNESS's: decode rate from the stream, VRAM from NVML.

use std::process::Command;
use story::{lemur_bin, model, model_lock, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";
const LAYERS: usize = 28;
/// All 28 layers held 930 MiB by NVML on a 3090; this budget forces a partial placement.
const BUDGET_MIB: f64 = 700.0;

fn n(v: &serde_json::Value, k: &str) -> f64 {
    v.pointer(k).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("{k} missing in {v}"))
}

/// One tune story at a time: the busy story loads the CPU on purpose, and every other story here
/// measures CPU rows that load would read as slow.
static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// How often the wait story says what it is waiting on.
const LOCK_REPORT: std::time::Duration = std::time::Duration::from_secs(30);

/// The machine-wide lock on a model file, as `model_lock` takes it, saying every LOCK_REPORT who
/// holds it while it waits. It does not give up: `just ab` holds the lock for up to an hour on
/// purpose, so no limit tells a stuck holder from a busy one, but a gate killed mid-wait names it.
fn model_lock_saying(file: &str) -> std::fs::File {
    use std::os::fd::AsRawFd;
    let path = std::env::temp_dir().join(format!("lemur-story-{file}.lock"));
    let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&path).expect("open the model lock file");
    let start = std::time::Instant::now();
    let mut said = std::time::Duration::ZERO;
    // SAFETY: flock on a descriptor we own; the lock is released when it is closed.
    while unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        if start.elapsed() >= said + LOCK_REPORT {
            said = start.elapsed();
            println!("waiting {:.0?} for {} — held outside this story by {}", said, path.display(), holders(&path));
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    f
}

/// Who /proc/locks says holds a lock on `path`, by pid and command line.
fn holders(path: &std::path::Path) -> String {
    use std::os::unix::fs::MetadataExt;
    let ino = std::fs::metadata(path).map_or(0, |m| m.ino());
    let names: Vec<String> = std::fs::read_to_string("/proc/locks")
        .unwrap_or_default()
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        // A holder's line: "N: FLOCK ADVISORY WRITE <pid> <maj>:<min>:<inode> 0 EOF"; a waiter's has "->".
        .filter(|f| f.get(1) != Some(&"->") && f.get(5).and_then(|d| d.rsplit(':').next()).and_then(|i| i.parse().ok()) == Some(ino))
        .map(|f| {
            let cmd = std::fs::read(format!("/proc/{}/cmdline", f[4])).map_or("(exited)".to_string(), |b| String::from_utf8_lossy(&b).replace('\0', " "));
            format!("pid {} {}", f[4], cmd.trim())
        })
        .collect();
    if names.is_empty() { "nobody /proc/locks can name".into() } else { names.join("; ") }
}

/// The load average, when tune refused to crown a winner because the machine was busy (exit 8 and
/// its own words); None for any other outcome. A story that expects a winner skips on this: on a
/// server shared with other runs the refusal is the right answer, not a failure of the story.
fn busy_refusal(out: &std::process::Output) -> Option<String> {
    let stderr = String::from_utf8_lossy(&out.stderr);
    (out.status.code() == Some(8) && stderr.contains("lemur tune: the machine was busy")).then(load_now)
}

/// The load average now, its three readings.
fn load_now() -> String {
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    load.split_whitespace().take(3).collect::<Vec<_>>().join(" ")
}

/// The flags of `cands` when there are some and tune marked every one of them disturbed: then no
/// assertion about which of them wins can be read, because tune rightly let none of them win.
fn all_disturbed<'a>(cands: impl IntoIterator<Item = &'a serde_json::Value>) -> Option<Vec<String>> {
    let cands: Vec<&serde_json::Value> = cands.into_iter().collect();
    (!cands.is_empty() && cands.iter().all(|c| c["verdict"] == "disturbed")).then(|| cands.iter().map(|c| c["flags"].as_str().unwrap_or("?").to_string()).collect())
}

fn runs(c: &serde_json::Value) -> Vec<f64> {
    c["decode_tok_s"]["runs"].as_array().expect("runs").iter().map(|x| x.as_f64().unwrap()).collect()
}

/// The winner is right-sized: among the placements that fit and answer right, its best run reaches
/// the slowest run of the fastest, and nothing holding less VRAM also does.
fn assert_right_sized(v: &serde_json::Value) {
    let cands = v["candidates"].as_array().expect("candidates");
    let w = &cands[v["winner"].as_u64().expect("winner") as usize];
    let f = &cands[v["fastest"].as_u64().unwrap_or_else(|| panic!("no fastest in {v}")) as usize];
    let qualified = |c: &&serde_json::Value| c["verdict"] == "ok" || c["verdict"] == "winner";
    for c in cands.iter().filter(qualified) {
        assert!(n(f, "/decode_tok_s/median") >= n(c, "/decode_tok_s/median"), "{c} is faster than the fastest {f}");
    }
    let floor = runs(f).into_iter().fold(f64::INFINITY, f64::min);
    let best = |c: &serde_json::Value| runs(c).into_iter().fold(f64::NEG_INFINITY, f64::max);
    assert!(best(w) >= floor, "the winner {w} never reaches the fastest {f}");
    for c in cands.iter().filter(qualified).filter(|c| n(c, "/peak_vram_mib") < n(w, "/peak_vram_mib")) {
        assert!(best(c) < floor, "{c} reaches the fastest {f} in less VRAM than the winner {w}");
    }
}

#[test]
fn a_person_tunes_qwen3_under_a_vram_budget_and_runs_the_winner_without_flags() {
    let _alone = alone();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let gpus = match Command::new("nvidia-smi").arg("-L").output() {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).lines().filter(|l| l.starts_with("GPU ")).count(),
        _ => return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine"),
    };
    // The last card, in the driver's (PCI) order: a file that named a fixed card index rather
    // than the one the run was given would be caught here.
    let card = (gpus - 1).to_string();
    let dir = Scratch(std::env::temp_dir().join(format!("lemur-tune-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let placement = dir.0.join("placement.json");

    let out = Run::spawn(
        Command::new(lemur_bin())
            .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
            .env("CUDA_VISIBLE_DEVICES", &card)
            .args(["tune", "--model", "qwen3-0.6b", "--max-tokens", "20", "--reps", "2"])
            .args(["--vram-budget", &BUDGET_MIB.to_string()])
            .arg("--out")
            .arg(&placement),
    )
    .wait();
    if let Some(load) = busy_refusal(&out) {
        return println!("SKIPPED — the machine was busy (load {load}); tune refused to crown a winner, as it should");
    }
    // Tune held the model to itself; the run below takes it in turn.
    let _lock = model_lock(MODEL_FILE);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "lemur tune exited {:?}\n{stdout}\n{stderr}", out.status);

    let text = std::fs::read_to_string(&placement).expect("tune wrote no placement file");
    // The file is publishable: no host, no home, no media path.
    for leak in [".local", "/home/", "/media/", "/tmp/"] {
        assert!(!text.contains(leak), "the placement file names {leak:?}:\n{text}");
    }
    let v: serde_json::Value = serde_json::from_str(&text).expect("placement json");
    assert_eq!(v["model"], MODEL_FILE, "{v}");
    // The sha names the code that measured: this checkout's HEAD, marked -dirty when the tracked
    // tree differs from it.
    let git = |args: &[&str]| {
        let o = Command::new("git").args(args).current_dir(env!("CARGO_MANIFEST_DIR")).output().expect("git");
        String::from_utf8_lossy(&o.stdout).trim().to_string()
    };
    let dirty = !git(&["status", "--porcelain", "--untracked-files=no"]).is_empty();
    let want = format!("{}{}", git(&["rev-parse", "--short", "HEAD"]), if dirty { "-dirty" } else { "" });
    assert_eq!(v["lemur_sha"], want.as_str(), "the placement file names other code than this checkout's");
    let cands = v["candidates"].as_array().expect("candidates");
    assert!(cands.len() >= 3, "tune measured fewer than 3 placements: {v}");
    for c in cands {
        let layers = c["layers"].as_array().expect("layers");
        assert_eq!(layers.len(), LAYERS, "a candidate does not place every layer: {c}");
        assert_eq!(runs(c).len(), 2, "two scored rounds: {c}");
        // Every candidate ran once first, cold, and that run is kept but not scored.
        assert!(n(c, "/warmup_tok_s") > 0.0, "no warm-up kept: {c}");
    }
    // Each scored round starts one candidate later, so nobody holds one slot in every round, and the
    // CPU row, first in the warm-up, is never first when it counts.
    let positions = |c: &serde_json::Value| -> Vec<u64> {
        c["decode_tok_s"]["positions"].as_array().unwrap_or_else(|| panic!("no positions: {c}")).iter().map(|x| x.as_u64().unwrap()).collect()
    };
    for c in cands {
        let p = positions(c);
        assert_eq!(p.len(), 2, "a position per scored run: {c}");
        assert_ne!(p[0], p[1], "measured in the same slot every round: {c}");
    }
    assert!(!positions(&cands[0]).contains(&0), "the CPU row was measured first in a scored round: {}", cands[0]);

    // The CPU placement is measured at the runtime's default pool and two threads either side of it,
    // and each row carries the pool size its runs' traces report, so a thread count is the witness's,
    // not tune's: three rows, three counts, the default's between its twins.
    let all_ram = |c: &&serde_json::Value| c["layers"].as_array().unwrap().iter().all(|l| l == "ram");
    let rows: Vec<(Option<u64>, u64)> = cands
        .iter()
        .filter(all_ram)
        .map(|c| (c["threads"].as_u64(), c["cpu_threads"].as_u64().unwrap_or_else(|| panic!("no cpu_threads: {c}"))))
        .collect();
    assert_eq!(rows.len(), 3, "the CPU placement and its two pool twins: {rows:?}");
    let default = rows.iter().find(|r| r.0.is_none()).unwrap_or_else(|| panic!("no row at the default pool: {rows:?}")).1;
    let mut twins: Vec<u64> = rows.iter().filter_map(|r| r.0.map(|_| r.1)).collect();
    twins.sort_unstable();
    assert!(twins.len() == 2 && twins[0] < default && default < twins[1], "the witness did not see two fewer and two more threads than the default: {rows:?}");

    // All layers in VRAM cannot fit 700 MiB, and the table says so rather than hiding it.
    let all = cands.iter().find(|c| c["layers"].as_array().unwrap().iter().all(|l| l == "vram")).expect("an all-VRAM candidate");
    assert_eq!(all["verdict"], "over_budget", "{all}");

    // Every placement with layers in VRAM that fits the budget came out disturbed, so tune rightly
    // crowned the CPU: the VRAM winner this story asserts cannot be read on this run.
    let uses_vram = |c: &&serde_json::Value| c["layers"].as_array().unwrap().iter().any(|l| l == "vram") && c["verdict"] != "over_budget";
    if let Some(flags) = all_disturbed(cands.iter().filter(uses_vram)) {
        return println!("SKIPPED — the machine was busy (load {}); every GPU placement was disturbed: {flags:?}", load_now());
    }
    let w = &cands[v["winner"].as_u64().expect("winner") as usize];
    assert_eq!(w["verdict"], "winner", "{w}");
    assert_eq!(w["answer_matches_reference"], true, "{w}");
    assert!(n(w, "/peak_vram_mib") <= BUDGET_MIB, "the winner is over budget: {w}");
    assert!(n(w, "/peak_vram_mib") > 0.0, "the winner placed nothing in VRAM though some fits: {w}");
    assert_right_sized(&v);
    assert!(stdout.contains(w["flags"].as_str().unwrap()), "the table does not show the winner:\n{stdout}");

    // Which cards a placement used is the witness's account: the CPU reference used none, and the
    // winner used exactly the card it was given.
    assert_eq!(cands[0]["gpus_used"], serde_json::json!([]), "the CPU reference used a GPU: {}", cands[0]);
    assert_eq!(w["gpus_used"], serde_json::json!([gpus - 1]), "the winner ran on card {card}: {w}");

    // The card's state while each placement ran, read by sampling the driver beside the runs: the
    // SM clock the card held against the most it can, and every throttle reason it reported. A
    // placement on the CPU touched no card and says so.
    assert!(cands[0]["card"].is_null(), "the CPU reference reports a card state: {}", cands[0]);
    for c in cands.iter().filter(|c| c["gpus_used"].as_array().is_some_and(|g| !g.is_empty())) {
        let max = n(c, "/card/sm_clock_max_mhz");
        assert!(max > 0.0, "no SM clock ceiling: {c}");
        assert!(n(c, "/card/samples") >= 1.0, "no sample of the card during the runs: {c}");
        assert!(c["card"]["throttle_reasons"].is_array(), "no throttle reasons: {c}");
        // An idle card drops its clock and says why; only samples of a busy card give the range.
        assert!(!c["card"]["throttle_reasons"].as_array().unwrap().contains(&serde_json::json!("gpu_idle")), "idle counted as throttling: {c}");
        if n(c, "/card/busy_samples") > 0.0 {
            let (lo, hi) = (n(c, "/card/sm_clock_mhz/min"), n(c, "/card/sm_clock_mhz/max"));
            assert!(lo > 0.0 && lo <= hi && hi <= max, "an SM clock outside the card's range: {c}");
        }
    }

    // Run it with no placement flags: the witness sees the winner's VRAM. The prompt is tune's own.
    let trace = dir.0.join("run.json");
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-0.6b", "--max-tokens", "16", "--trace"])
            .args(["--prompt", "Explain how a CPU cache works."])
            .arg("--placement")
            .arg(&placement)
            .arg("--trace-out")
            .arg(&trace),
    )
    .wait();
    assert!(out.status.success(), "lemur run --placement exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    let r: serde_json::Value = serde_json::from_slice(&std::fs::read(&trace).expect("trace")).unwrap();
    let held = n(&r, "/vram/peak_process_bytes") / (1024.0 * 1024.0);
    println!("tune winner {} · run with no flags held {held:.0} MiB", w["flags"]);
    assert!(held > 0.0 && held <= BUDGET_MIB, "a run from the placement file held {held} MiB: {r}");
    // The trace records how many prompt tokens the run fed the model, so a row learned from it can be
    // audited: for tune's prompt it is the count tune recorded as its workload.
    assert_eq!(r["tokens"]["prompt"], v["workload"]["prompt_tokens"], "the trace's prompt tokens are not tune's count of the same prompt: {}", r["tokens"]);
    assert!(n(&r, "/tokens/prompt") > 0.0, "{}", r["tokens"]);

    // A traced run from the file adds what its witness measured to the row it ran, so the file keeps
    // learning in use: the winner's row holds the run's rate, the trace's own number, while the file
    // stays publishable and still names a winner. Runs adding up, and the winner judged again on them,
    // is arithmetic: the unit test in tune.rs.
    let winner = v["winner"].as_u64().unwrap() as usize;
    let seen = vec![n(&r, "/tokens/decode_tokens_per_s")];
    let text = std::fs::read_to_string(&placement).expect("placement file");
    for leak in [".local", "/home/", "/media/", "/tmp/"] {
        assert!(!text.contains(leak), "the learning placement file names {leak:?}:\n{text}");
    }
    let v2: serde_json::Value = serde_json::from_str(&text).expect("placement json");
    let used: Vec<f64> = v2["candidates"][winner]["use_tok_s"]["runs"]
        .as_array()
        .unwrap_or_else(|| panic!("the row that ran records no runs from use: {}", v2["candidates"][winner]))
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    assert_eq!(used, seen, "the runs from use are not the traces' own rates: {}", v2["candidates"][winner]);
    assert!(seen.iter().all(|&s| s > 0.0), "a traced run decoded nothing: {seen:?}");
    let w2 = v2["winner"].as_u64().expect("the file lost its winner") as usize;
    assert_eq!(v2["candidates"][w2]["verdict"], "winner", "{v2}");
}

/// A person who already knows the contenders names them: tune measures those two and the CPU
/// reference every answer is checked against, crowns one of the two, and says the rest went
/// unmeasured. A name tune does not know is refused in one line that lists the names it does.
#[test]
fn a_person_names_two_placements_and_tune_measures_only_those_and_crowns_one() {
    let _alone = alone();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    if !Command::new("nvidia-smi").arg("-L").output().is_ok_and(|o| o.status.success()) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let dir = Scratch(std::env::temp_dir().join(format!("lemur-tune-only-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let placement = dir.0.join("placement.json");
    let named = ["--vram 14 --ssd 0", "--vram 28 --ssd 0"];

    let wrong = Run::spawn(
        Command::new(lemur_bin())
            .args(["tune", "--model", "qwen3-0.6b", "--only", "--vram 99 --ssd 0"])
            .arg("--out")
            .arg(&placement),
    )
    .wait();
    let said = String::from_utf8_lossy(&wrong.stderr);
    assert!(!wrong.status.success(), "tune accepted a placement it does not have:\n{said}");
    let line = said.lines().find(|l| l.contains("--vram 99 --ssd 0")).unwrap_or_else(|| panic!("the refusal does not name the unknown placement:\n{said}"));
    for known in ["--vram 0 --ssd 0", "--vram 7 --ssd 0", "--vram 14 --ssd 0", "--vram 21 --ssd 0", "--vram 28 --ssd 0", "--vram 0 --ssd 7"] {
        assert!(line.contains(known), "the refusal's line does not list {known:?}: {line}");
    }
    assert!(!placement.exists(), "a refused tune wrote a placement file");

    let mut cmd = Command::new(lemur_bin());
    cmd.args(["tune", "--model", "qwen3-0.6b", "--max-tokens", "16", "--reps", "1"]);
    for p in named {
        cmd.args(["--only", p]);
    }
    let out = Run::spawn(cmd.arg("--out").arg(&placement)).wait();
    if let Some(load) = busy_refusal(&out) {
        return println!("SKIPPED — the machine was busy (load {load}); tune refused to crown a winner, as it should");
    }
    // Only now: tune takes this same lock itself, and would wait forever on one held across it.
    let _lock = model_lock(MODEL_FILE);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "lemur tune --only exited {:?}\n{stdout}\n{stderr}", out.status);

    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&placement).expect("tune wrote no placement file")).unwrap();
    let cands = v["candidates"].as_array().expect("candidates");
    let labels: Vec<&str> = cands.iter().map(|c| c["flags"].as_str().unwrap()).collect();
    assert_eq!(labels, ["--vram 0 --ssd 0", named[0], named[1]], "tune measured other placements than the CPU reference and the two named: {v}");
    assert!(cands.iter().all(|c| c["threads"].is_null()), "a thread twin was measured though none was named: {v}");
    assert_eq!(cands[0]["verdict"], "reference", "the CPU reference, unnamed, is a contender: {}", cands[0]);
    if let Some(flags) = all_disturbed(&cands[1..]) {
        return println!("SKIPPED — the machine was busy (load {}); both named placements were disturbed: {flags:?}", load_now());
    }
    let w = v["winner"].as_u64().expect("no winner among the two named") as usize;
    assert!(w == 1 || w == 2, "the winner is not one of the named: {v}");
    assert_right_sized(&v);
    // The table is not read as a full ranking: it says how many placements went unmeasured.
    assert!(
        stdout.lines().any(|l| l.contains("not measured")),
        "the table does not say the other placements were not measured:\n{stdout}"
    );

    // Run it with no placement flags: the run holds the winner's VRAM, nearer it than the loser's.
    let trace = dir.0.join("run.json");
    let ran = Run::spawn(
        Command::new(lemur_bin())
            .args(["run", "--model", "qwen3-0.6b", "--max-tokens", "16", "--trace"])
            .args(["--prompt", "Explain how a CPU cache works."])
            .arg("--placement")
            .arg(&placement)
            .arg("--trace-out")
            .arg(&trace),
    )
    .wait();
    assert!(ran.status.success(), "lemur run --placement exited {:?}\n{}", ran.status, String::from_utf8_lossy(&ran.stderr));
    let r: serde_json::Value = serde_json::from_slice(&std::fs::read(&trace).expect("trace")).unwrap();
    let held = n(&r, "/vram/peak_process_bytes") / (1024.0 * 1024.0);
    let loser = 3 - w;
    let (mine, theirs) = (n(&cands[w], "/peak_vram_mib"), n(&cands[loser], "/peak_vram_mib"));
    println!("tune --only winner {} · run with no flags held {held:.0} MiB", cands[w]["flags"]);
    assert!((held - mine).abs() < (held - theirs).abs(), "a run from the file held {held:.0} MiB: the winner held {mine:.0}, the other {theirs:.0}");
}

/// Another run holds the model (a story, `just ab`, a tune in another lane): tune waits for it, says
/// so, and measures only once it is alone with the file, so neither run's numbers are the other's.
/// Waiting is the story: whether it then crowns a winner or finds the machine busy is the busy
/// story's question, and both are right answers here.
#[test]
fn a_person_tunes_while_another_run_holds_the_model_and_tune_waits_its_turn() {
    let _alone = alone();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    const HOLD: std::time::Duration = std::time::Duration::from_secs(15);
    let held = model_lock_saying(MODEL_FILE);
    let holder = std::thread::spawn(move || {
        std::thread::sleep(HOLD);
        let released = std::time::SystemTime::now();
        drop(held);
        released
    });
    let dir = Scratch(std::env::temp_dir().join(format!("lemur-tune-wait-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let placement = dir.0.join("placement.json");
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["tune", "--model", "qwen3-0.6b", "--max-tokens", "4", "--reps", "1"])
            // Waiting is the story, not the ranking: two placements any machine can run.
            .args(["--only", "--vram 0 --ssd 0", "--only", "--vram 0 --ssd 7"])
            .arg("--out")
            .arg(&placement),
    )
    .wait();
    let released = holder.join().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.lines().any(|l| l.starts_with("lemur tune: waiting — another run holds")),
        "tune did not say it was waiting for the run that held {MODEL_FILE}:\n{stderr}"
    );
    // Measured only once the holder let go: the table it wrote is younger than the release.
    let written = std::fs::metadata(&placement).and_then(|m| m.modified()).unwrap_or_else(|e| panic!("tune wrote no placement file ({e}):\n{stderr}"));
    assert!(written > released, "tune wrote its table at {written:?}, before the holder released at {released:?}:\n{stderr}");
    // Then either answer is right: a winner, or the machine was too busy to crown one.
    let busy = out.status.code() == Some(8) && stderr.contains("lemur tune: the machine was busy");
    assert!(out.status.success() || busy, "lemur tune exited {:?}, neither a winner nor the busy verdict:\n{stderr}", out.status);
}

/// Something else keeps four cores busy for the whole tune — a build, another lane's benchmark. Tune
/// says which placements ran beside it and by how much, and crowns none of them: a placement file
/// measured on a busy machine would pass the machine's load off as the placement's speed.
#[test]
fn a_person_tunes_on_a_busy_machine_and_tune_says_so_instead_of_crowning_a_winner() {
    let _alone = alone();
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    const SPINNERS: usize = 4;
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let spinners: Vec<_> = (0..SPINNERS)
        .map(|_| {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut x = 0u64;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
                }
            })
        })
        .collect();
    let dir = Scratch(std::env::temp_dir().join(format!("lemur-tune-busy-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let placement = dir.0.join("placement.json");
    let out = Run::spawn(
        Command::new(lemur_bin())
            .args(["tune", "--model", "qwen3-0.6b", "--max-tokens", "16", "--reps", "1"])
            // Each named placement is a contender, so each must be seen as disturbed; the CPU
            // reference is named so that it is one of them.
            .args(["--only", "--vram 0 --ssd 0", "--only", "--vram 0 --ssd 7"])
            .arg("--out")
            .arg(&placement),
    )
    .wait();
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    spinners.into_iter().for_each(|s| s.join().unwrap());
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);

    // The person is told, in words, and the exit code says no placement was chosen.
    assert!(!out.status.success(), "tune crowned a winner on a busy machine:\n{stdout}\n{stderr}");
    assert!(stderr.contains("busy"), "tune did not say the machine was busy:\n{stderr}");
    // The numbers are kept, each with what else was running beside it.
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&placement).expect("tune wrote no placement file")).unwrap();
    assert!(v["winner"].is_null(), "a winner on a busy machine: {v}");
    for c in v["candidates"].as_array().expect("candidates") {
        // The spinners are 4 cores, but a short run that itself wants every core takes some of
        // theirs: here they read 2.8 and up, beside 64-token runs 4.1-5.0. At rest: 0.5-1.0.
        assert!(n(c, "/host/foreign_cpu_cores") >= 2.0, "the spinners went unseen: {c}");
        assert_eq!(c["verdict"], "disturbed", "{c}");
    }
    assert!(stdout.contains("disturbed"), "the table does not mark the disturbed rows:\n{stdout}");
}

/// The story's temp directory, removed when the story ends, red or green.
struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
