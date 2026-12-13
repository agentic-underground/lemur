//! STORY — someone asks the 0.6B for a warp level and reads the line saying warp is on: it names
//! int8 attention exactly where the run attends in int8, and it names a held gear only where the
//! model's `.warp` sidecar holds that gear's section. A line that names a gear the run never ran is
//! the defect the WARP pages had to correct by hand.

use std::process::Command;
use story::{lemur_bin, model, Run};

const MODEL_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";

/// The stderr of `lemur <args>`, which must exit 0.
fn stderr_of(args: &[&str]) -> String {
    let out = Run::spawn(Command::new(lemur_bin()).args(args).env("LEMUR_WARP_HELD", "1")).wait();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "lemur {args:?} exited {:?}\n{err}", out.status);
    err
}

/// The run's line saying warp took at `level`.
fn banner(err: &str, level: u8) -> &str {
    let head = format!("lemur: --warp-speed is on, level {level}:");
    err.lines().find(|l| l.starts_with(&head)).unwrap_or_else(|| panic!("no line saying warp is on:\n{err}"))
}

#[test]
fn a_person_reads_the_warp_banner_on_the_cpu_and_it_names_int8_attention_only_where_the_run_takes_it() {
    let _file = story::model_lock(MODEL_FILE);
    if let Err(skip) = model(MODEL_FILE) {
        return println!("{skip}");
    }
    let ask = |extra: &[&str]| {
        let mut a = vec!["run", "--model", "qwen3-0.6b", "--raw", "--max-tokens", "4", "--prompt", "The lemur", "--vram", "0"];
        a.extend_from_slice(extra);
        stderr_of(&a)
    };
    let mut took = 0;
    for (case, extra) in [("level 1", &["--warp-speed=1"][..]), ("level 3", &["--warp-speed=3"]), ("level 3 with --warp-int8-attn", &["--warp-speed=3", "--warp-int8-attn"])] {
        let err = ask(extra);
        let level: u8 = if case == "level 1" { 1 } else { 3 };
        // What the run did: level 3's one gear on the CPU is its int8 attention scores, so it attends
        // in int8 where it reports level 3 and does not say it ran level 2's arithmetic in their place.
        let ran = err.lines().any(|l| l == "lemur: warp_level=3") && !err.lines().any(|l| l.starts_with("lemur: warp level 3 runs level 2's arithmetic"));
        let names = banner(&err, level).contains("int8 attention");
        assert_eq!(names, ran, "{case}: the banner {} int8 attention and the run {} attend in int8:\n{err}", if names { "names" } else { "does not name" }, if ran { "does" } else { "does not" });
        took += usize::from(ran);
    }
    println!("int8 attention ran in {took} of the 3 cases");
}

#[test]
fn a_person_reads_the_level_8_banner_on_a_sidecar_without_its_4_bit_projections_and_no_held_line_names_them() {
    let _file = story::model_lock(MODEL_FILE);
    let real = match model(MODEL_FILE) {
        Ok(p) => p,
        Err(skip) => return println!("{skip}"),
    };
    // Level 8's projections run only on a card, so only a card run can name them.
    if Command::new("nvidia-smi").arg("-L").output().map(|o| !o.status.success()).unwrap_or(true) {
        return println!("SKIPPED — no NVIDIA GPU answers nvidia-smi on this machine");
    }
    let dir = std::env::temp_dir().join(format!("lemur-warp-banner-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let link = dir.join(MODEL_FILE);
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let m = link.to_str().unwrap();
    let ask = ["run", "--model", m, "--raw", "--max-tokens", "4", "--prompt", "The lemur", "--warp-speed=route4"];
    let held = "off unless --warp-q4h";

    // A sidecar without proj.q4h: no line may call the 4-bit projections held. On a dense model
    // proj.q4h is the only section a pack without calibration text derives, so leaving it out alone
    // writes no sidecar at all; a short calibration text has the pack write its calibrated sections,
    // and the sidecar exists without proj.q4h.
    let calib = dir.join("calib.txt");
    let text = "The lemur keeps a notebook of every page it reads. On the first day it read about rivers, \
        how they carve valleys and carry silt to the sea. On the second day it read about bridges, how \
        an arch turns weight into a push along its curve. On the third day it read about bread, how \
        yeast turns sugar into gas and the dough rises. ";
    std::fs::write(&calib, text.repeat(6)).unwrap();
    let sidecars = [dir.join(format!("{MODEL_FILE}.warp")), link.with_extension("warp")];
    let t = std::time::Instant::now();
    let packed = stderr_of(&["warp-pack", "--model", m, "--leave-out", "proj.q4h", "--calib", calib.to_str().unwrap()]);
    println!("warp-pack --leave-out proj.q4h --calib took {:.1} s", t.elapsed().as_secs_f64());
    assert!(sidecars.iter().any(|p| p.exists()), "warp-pack --leave-out proj.q4h --calib wrote no sidecar, so the run below would not test one without proj.q4h:\n{packed}");
    let wrote: Vec<&str> = ["act.teal", "layer.drop", "act.clip"].into_iter().filter(|s| packed.contains(s) && !packed.lines().any(|l| l.contains(s) && l.contains("skipped"))).collect();
    assert!(!wrote.is_empty(), "the sidecar holds no section but the one left out:\n{packed}");
    let without = stderr_of(&ask);
    // The guard passes what it should: the same model packed with the section says it is held.
    let _ = std::fs::remove_file(dir.join(format!("{MODEL_FILE}.warp")));
    let _ = std::fs::remove_file(link.with_extension("warp"));
    let repacked = stderr_of(&["warp-pack", "--model", m]);
    let with = stderr_of(&ask);
    let _ = std::fs::remove_dir_all(&dir);
    // Only a run whose warp took on a card can name the projections: a card nvidia-smi sees but the run
    // does not (CUDA_VISIBLE_DEVICES empty) runs on the CPU. Builds before the banner named the card
    // wrote "on a card", later ones "on the card".
    let on_card = without.lines().any(|l| l.starts_with("lemur: --warp-speed is on, level 8: cheaper arithmetic (on a card") || l.starts_with("lemur: --warp-speed is on, level 8: cheaper arithmetic (on the card"));
    if !on_card {
        return println!("SKIPPED — warp did not take on a card in this run:\n{without}");
    }
    println!("warp-pack --leave-out proj.q4h said:\n{packed}");
    assert!(!without.contains(held), "on a sidecar without proj.q4h a line says it is held:\n{without}");
    assert!(without.lines().any(|l| l.contains("the projections stay level 7's int8") && l.contains("no proj.q4h")), "the run says the section is absent:\n{without}");
    assert!(repacked.contains("proj.q4h"), "warp-pack names the section it wrote:\n{repacked}");
    assert!(with.contains(held), "on a sidecar with proj.q4h the run says it is held:\n{with}");
}
