//! `lemur tune` — run one fixed prompt under each candidate placement, score each by what lemur-trace
//! WITNESSED (decode rate from the stream, VRAM from NVML), disqualify the over-budget and the
//! wrong-answered, and save the ranked list with its winner as `<model>.placement.json`.
//!
//! The file is publishable by construction: it names the model file, never a path or a host.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Where one layer's weights live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Vram,
    Ram,
    Ssd,
}

impl Tier {
    pub fn name(self) -> &'static str {
        match self {
            Tier::Vram => "vram",
            Tier::Ram => "ram",
            Tier::Ssd => "ssd",
        }
    }
}

/// A placement the CLI can express: the first `vram` layers on the card, the last `ssd` on the SSD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub vram: usize,
    pub ssd: usize,
}

impl Placement {
    pub fn flags(self) -> String {
        format!("--vram {} --ssd {}", self.vram, self.ssd)
    }

    /// One tier per layer, in order. The diagram is drawn from this, so it cannot disagree with what ran.
    pub fn layers(self, n_layer: usize) -> Vec<Tier> {
        (0..n_layer)
            .map(|i| {
                if i < self.vram {
                    Tier::Vram
                } else if i >= n_layer - self.ssd {
                    Tier::Ssd
                } else {
                    Tier::Ram
                }
            })
            .collect()
    }

    /// The inverse of `layers`, for reading a placement file back.
    pub fn from_layers(layers: &[&str]) -> Result<Placement, String> {
        let vram = layers.iter().take_while(|l| **l == "vram").count();
        let ssd = layers.iter().rev().take_while(|l| **l == "ssd").count();
        let p = Placement { vram, ssd };
        let back: Vec<&str> = p.layers(layers.len()).iter().map(|t| t.name()).collect();
        if back != layers {
            return Err(format!("layers {layers:?} is not a VRAM prefix, RAM middle and SSD suffix"));
        }
        Ok(p)
    }
}

/// The candidates, CPU reference first: VRAM at 0, ¼, ½, ¾ and all of the layers, then the SSD
/// holding the last quarter beside a CPU-only and a half-VRAM placement.
pub fn candidates(n_layer: usize) -> Vec<Placement> {
    let mut out: Vec<Placement> = Vec::new();
    let q = n_layer / 4;
    for v in [0, q, 2 * q, 3 * q, n_layer] {
        out.push(Placement { vram: v, ssd: 0 });
    }
    if q > 0 {
        out.push(Placement { vram: 0, ssd: q });
        out.push(Placement { vram: 2 * q, ssd: q });
    }
    let mut seen = Vec::new();
    out.retain(|p| p.vram + p.ssd <= n_layer && !seen.contains(p) && {
        seen.push(*p);
        true
    });
    out
}

pub fn median(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        (v[m - 1] + v[m]) / 2.0
    }
}

/// What a candidate's runs measured.
#[derive(Clone, Debug)]
pub struct Measured {
    pub placement: Placement,
    pub ran: bool,
    pub rates: Vec<f64>,
    pub first_token_s: f64,
    pub peak_vram_mib: f64,
    pub ssd_mib_per_token: f64,
    pub answer_matches_reference: bool,
    /// The GPUs, by NVML index, the witness saw the runs hold memory on.
    pub gpus_used: Vec<u64>,
}

/// The verdict on each candidate, and the winner: the fastest median decode among those that ran,
/// answered as the CPU reference did, and stayed within the VRAM budget.
pub fn verdicts(ms: &[Measured], budget_mib: f64) -> (Vec<&'static str>, Option<usize>) {
    let mut v: Vec<&'static str> = ms
        .iter()
        .map(|m| {
            if !m.ran {
                "failed"
            } else if !m.answer_matches_reference {
                "wrong_answer"
            } else if m.peak_vram_mib > budget_mib {
                "over_budget"
            } else {
                "ok"
            }
        })
        .collect();
    let winner = (0..ms.len()).filter(|&i| v[i] == "ok").max_by(|&a, &b| median(&ms[a].rates).total_cmp(&median(&ms[b].rates)));
    if let Some(w) = winner {
        v[w] = "winner";
    }
    (v, winner)
}

pub struct Args<'a> {
    pub exe: &'a Path,
    pub model: &'a Path,
    pub prompt: &'a str,
    pub max_tokens: usize,
    pub reps: usize,
    pub budget_mib: f64,
}

/// One traced run of the real CLI: its text, and the witness's report.
fn traced_run(a: &Args, p: Placement, out: &Path) -> Result<(String, Value), String> {
    let _ = std::fs::remove_file(out);
    let o = Command::new(a.exe)
        .args(["run", "--trace", "--ignore-eos", "--prompt", a.prompt])
        .arg("--model")
        .arg(a.model)
        .args(["--max-tokens", &a.max_tokens.to_string()])
        .args(["--vram", &p.vram.to_string(), "--ssd", &p.ssd.to_string()])
        .arg("--trace-out")
        .arg(out)
        .output()
        .map_err(|e| format!("cannot start {}: {e}", a.exe.display()))?;
    if !o.status.success() {
        let err = String::from_utf8_lossy(&o.stderr);
        let first = err.lines().find(|l| l.starts_with("lemur")).unwrap_or("").to_string();
        return Err(format!("exited {:?} {first}", o.status.code()));
    }
    let report: Value = serde_json::from_slice(&std::fs::read(out).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    Ok((String::from_utf8_lossy(&o.stdout).into_owned(), report))
}

fn num(v: &Value, k: &str) -> f64 {
    v.pointer(k).and_then(Value::as_f64).unwrap_or(0.0)
}

const MIB: f64 = 1024.0 * 1024.0;

/// Measure every candidate. The first is the CPU reference every other answer must match.
pub fn measure(a: &Args, n_layer: usize, log: &mut dyn FnMut(&str)) -> Vec<Measured> {
    let tmp = std::env::temp_dir().join(format!("lemur-tune-{}.json", std::process::id()));
    let mut reference: Option<String> = None;
    let mut out = Vec::new();
    for p in candidates(n_layer) {
        let mut m = Measured {
            placement: p,
            ran: true,
            rates: vec![],
            first_token_s: 0.0,
            peak_vram_mib: 0.0,
            ssd_mib_per_token: 0.0,
            answer_matches_reference: true,
            gpus_used: vec![],
        };
        let mut firsts = vec![];
        for _ in 0..a.reps.max(1) {
            match traced_run(a, p, &tmp) {
                Ok((text, r)) => {
                    let reference = reference.get_or_insert_with(|| text.clone());
                    m.answer_matches_reference &= text == *reference;
                    m.rates.push(num(&r, "/tokens/decode_tokens_per_s"));
                    firsts.push(num(&r, "/timing/first_token_s"));
                    m.peak_vram_mib = m.peak_vram_mib.max(num(&r, "/vram/peak_process_bytes") / MIB);
                    m.ssd_mib_per_token = m.ssd_mib_per_token.max(num(&r, "/process/ssd_read_per_token_bytes") / MIB);
                    for i in r.pointer("/vram/devices").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_u64) {
                        if !m.gpus_used.contains(&i) {
                            m.gpus_used.push(i);
                            m.gpus_used.sort_unstable();
                        }
                    }
                }
                Err(e) => {
                    log(&format!("  {:<18} {e}", p.flags()));
                    m.ran = false;
                    break;
                }
            }
        }
        m.first_token_s = median(&firsts);
        if m.ran {
            log(&format!("  {:<18} {:>8.1} tok/s  {:>7.0} MiB VRAM", p.flags(), median(&m.rates), m.peak_vram_mib));
        }
        out.push(m);
    }
    let _ = std::fs::remove_file(&tmp);
    out
}

/// The machine, as far as a placement depends on it. No hostname.
fn machine() -> Value {
    let gpus: Vec<Value> = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .filter_map(|l| l.rsplit_once(','))
                .map(|(n, m)| json!({"name": n.trim().trim_start_matches("NVIDIA ").trim_start_matches("GeForce "), "vram_mib": m.trim().parse::<u64>().unwrap_or(0)}))
                .collect()
        })
        .unwrap_or_default();
    let ram_mib = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("MemTotal:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()))
        .map_or(0, |kib| kib / 1024);
    let threads = std::thread::available_parallelism().map_or(0, |n| n.get());
    json!({"gpus": gpus, "cpu_threads": threads, "ram_mib": ram_mib})
}

pub fn document(a: &Args, prompt_tokens: usize, n_layer: usize, ms: &[Measured]) -> (Value, Option<usize>) {
    let (verdicts, winner) = verdicts(ms, a.budget_mib);
    let cands: Vec<Value> = ms
        .iter()
        .zip(&verdicts)
        .map(|(m, v)| {
            let layers: Vec<&str> = m.placement.layers(n_layer).iter().map(|t| t.name()).collect();
            json!({
                "flags": m.placement.flags(),
                "layers": layers,
                "head": if m.placement.vram == n_layer { "vram" } else { "ram" },
                "experts": null,
                "decode_tok_s": {"median": median(&m.rates), "runs": m.rates},
                "first_token_s": m.first_token_s,
                "peak_vram_mib": m.peak_vram_mib,
                "vram_source": "nvml",
                "gpus_used": m.gpus_used,
                "ssd_mib_per_token": m.ssd_mib_per_token,
                "answer_matches_reference": m.answer_matches_reference,
                "verdict": v,
            })
        })
        .collect();
    let name = a.model.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let doc = json!({
        "model": name,
        "lemur_sha": env!("LEMUR_SHA"),
        "machine": machine(),
        "workload": {"prompt_tokens": prompt_tokens, "decode_tokens": a.max_tokens, "reps": a.reps.max(1)},
        "vram_budget_mib": if a.budget_mib.is_finite() { json!(a.budget_mib) } else { Value::Null },
        "candidates": cands,
        "winner": winner,
    });
    (doc, winner)
}

/// The ranked table a person reads: winner first, then by verdict and speed.
pub fn table(doc: &Value) -> String {
    let cands = doc["candidates"].as_array().cloned().unwrap_or_default();
    let mut order: Vec<usize> = (0..cands.len()).collect();
    let rank = |v: &Value| match v["verdict"].as_str() {
        Some("winner") => 0,
        Some("ok") => 1,
        Some("over_budget") => 2,
        Some("wrong_answer") => 3,
        _ => 4,
    };
    order.sort_by(|&a, &b| {
        rank(&cands[a]).cmp(&rank(&cands[b])).then(num(&cands[b], "/decode_tok_s/median").total_cmp(&num(&cands[a], "/decode_tok_s/median")))
    });
    let mut s = format!(
        "── lemur tune ── {} ──\n {:<18} {:>11} {:>10} {:>11}  {:<7} {}\n",
        doc["model"].as_str().unwrap_or(""),
        "placement",
        "decode",
        "VRAM",
        "SSD/token",
        "answer",
        "verdict"
    );
    for i in order {
        let c = &cands[i];
        s += &format!(
            " {:<18} {:>5.1} tok/s {:>6.0} MiB {:>7.1} MiB  {:<7} {}\n",
            c["flags"].as_str().unwrap_or(""),
            num(c, "/decode_tok_s/median"),
            num(c, "/peak_vram_mib"),
            num(c, "/ssd_mib_per_token"),
            if c["answer_matches_reference"] == true { "same" } else { "DIFFERS" },
            c["verdict"].as_str().unwrap_or("")
        );
    }
    s
}

/// The placement file beside a model: `<stem>.placement.json`.
pub fn default_path(model: &Path) -> PathBuf {
    model.with_extension("placement.json")
}

/// The winner's placement, read back from a placement file.
pub fn read_winner(path: &Path) -> Result<Placement, String> {
    let doc: Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let w = doc["winner"].as_u64().ok_or_else(|| format!("{}: no placement won", path.display()))? as usize;
    let layers: Vec<&str> = doc["candidates"][w]["layers"]
        .as_array()
        .ok_or_else(|| format!("{}: the winner has no layers", path.display()))?
        .iter()
        .map(|l| l.as_str().unwrap_or(""))
        .collect();
    Placement::from_layers(&layers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidates_start_at_the_cpu_reference_and_cover_every_quarter() {
        let c = candidates(28);
        assert_eq!(c[0], Placement { vram: 0, ssd: 0 });
        let vrams: Vec<usize> = c.iter().filter(|p| p.ssd == 0).map(|p| p.vram).collect();
        assert_eq!(vrams, [0, 7, 14, 21, 28]);
        assert!(c.contains(&Placement { vram: 0, ssd: 7 }) && c.contains(&Placement { vram: 14, ssd: 7 }));
        assert!(c.iter().all(|p| p.vram + p.ssd <= 28));
        // A model too small to quarter has no duplicates.
        assert_eq!(candidates(2), [Placement { vram: 0, ssd: 0 }, Placement { vram: 2, ssd: 0 }]);
    }

    #[test]
    fn layers_round_trip_through_the_file_form() {
        for p in candidates(48) {
            let names: Vec<&str> = p.layers(48).iter().map(|t| t.name()).collect();
            assert_eq!(names.len(), 48);
            assert_eq!(Placement::from_layers(&names).unwrap(), p);
        }
        assert!(Placement::from_layers(&["ram", "vram"]).is_err(), "VRAM must be a prefix");
    }

    fn m(vram: usize, rate: f64, mib: f64, same: bool) -> Measured {
        Measured {
            placement: Placement { vram, ssd: 0 },
            ran: true,
            rates: vec![rate],
            first_token_s: 0.0,
            peak_vram_mib: mib,
            ssd_mib_per_token: 0.0,
            answer_matches_reference: same,
            gpus_used: vec![],
        }
    }

    #[test]
    fn the_winner_is_the_fastest_that_fits_and_answers_right() {
        let ms = [m(0, 44.0, 0.0, true), m(14, 90.0, 600.0, true), m(21, 300.0, 650.0, false), m(28, 256.0, 930.0, true)];
        let (v, w) = verdicts(&ms, 700.0);
        assert_eq!(v, ["ok", "winner", "wrong_answer", "over_budget"]);
        assert_eq!(w, Some(1));
        let (_, w) = verdicts(&ms, f64::INFINITY);
        assert_eq!(w, Some(3));
        let mut failed = m(7, 999.0, 0.0, true);
        failed.ran = false;
        assert_eq!(verdicts(&[failed], 700.0), (vec!["failed"], None));
    }

    #[test]
    fn median_of_even_and_odd() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
        assert_eq!(median(&[]), 0.0);
    }
}
