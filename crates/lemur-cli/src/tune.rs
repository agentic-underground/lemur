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

/// A placement the CLI can express: the first `vram` layers on the card, the last `ssd` on the SSD,
/// and, for a MoE model, up to `experts_gib` GiB of its experts cached on the card by use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub vram: usize,
    pub ssd: usize,
    pub experts_gib: u32,
    /// The CPU pool its runs are given, through `RAYON_NUM_THREADS`; 0 leaves the runtime's own.
    pub threads: usize,
}

impl Placement {
    pub fn flags(self) -> String {
        let mut f = format!("--vram {} --ssd {}", self.vram, self.ssd);
        if self.experts_gib > 0 {
            f += &format!(" --vram-experts {}", self.experts_gib);
        }
        f
    }

    /// The flags, and the pool size when it is not the runtime's own: what a person reads in a row.
    pub fn label(self) -> String {
        match self.threads {
            0 => self.flags(),
            t => format!("{} · {t} threads", self.flags()),
        }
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
        let p = Placement { vram, ssd, experts_gib: 0, threads: 0 };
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
    let at = |vram, ssd| Placement { vram, ssd, experts_gib: 0, threads: 0 };
    for v in [0, q, 2 * q, 3 * q, n_layer] {
        out.push(at(v, 0));
    }
    if q > 0 {
        out.push(at(0, q));
        out.push(at(2 * q, q));
    }
    let mut seen = Vec::new();
    out.retain(|p| p.vram + p.ssd <= n_layer && !seen.contains(p) && {
        seen.push(*p);
        true
    });
    out
}

/// The expert budgets a MoE model is measured at, in GiB: none, 2 and 4, then every 4 GiB.
pub const EXPERT_STEPS: [u32; 9] = [0, 2, 4, 8, 12, 16, 20, 24, 28];

/// The context, in positions, whose KV cache must fit beside the largest expert budget tune
/// measures, so the placement it picks does not run out of VRAM when a chat grows past tune's prompt.
pub const FIT_CONTEXT: usize = 4096;
/// VRAM kept free beside that for allocations a short run never makes.
pub const FIT_MARGIN_MIB: f64 = 256.0;

/// VRAM one position of context takes in the KV cache: K and V for every layer, `bytes` an element
/// (2 for the default f16, 4 for --kv-f32).
pub fn kv_mib_per_position(n_layer: usize, n_kv: usize, head_dim: usize, bytes: usize) -> f64 {
    (2 * n_layer * n_kv * head_dim * bytes) as f64 / MIB
}

/// Positions of KV cache the split's measured VRAM is credited with. The probe's run reserves only
/// its prompt and 16 tokens, so this overstates what it holds by under 512 positions (48 MiB for
/// the 30B in f16), which FIT_MARGIN_MIB covers.
const PROBE_POSITIONS: usize = 512;

/// The largest whole-GiB expert budget a card holds: `limit_mib` (the card, or the VRAM budget)
/// less the split's own `base_mib` and the KV cache grown to [`FIT_CONTEXT`] positions at
/// `kv_mib_per_position`.
pub fn top_expert_gib(limit_mib: f64, base_mib: f64, kv_mib_per_position: f64) -> u32 {
    let room = limit_mib - base_mib - (FIT_CONTEXT - PROBE_POSITIONS) as f64 * kv_mib_per_position - FIT_MARGIN_MIB;
    (room / 1024.0).floor().max(0.0) as u32
}

/// What a model asks of a card, in MiB: each layer's weights as a VRAM layer holds them (attention,
/// and a dense layer's FFN or a MoE layer's router), the head's, every expert's together (0 for a
/// dense model), one position of KV cache across all layers, the buffers the card reads the
/// prompt's chunks in, and the decode attention's partials for the whole context.
pub struct Demand {
    pub layer_mib: Vec<f64>,
    pub head_mib: f64,
    pub experts_mib: f64,
    pub kv_mib_per_position: f64,
    pub prompt_mib: f64,
    pub decode_mib: f64,
}

/// VRAM a card spends before any weight lands: the context, the kernels and the run's scratch.
/// Measured on a 3090 as what the card held at a prompt's start beyond the weights on it.
pub const CARD_OVERHEAD_MIB: f64 = 1688.0;

/// The placement a run with no flags and no placement file uses on a card with `free_mib` free:
/// as many layers in VRAM as fit with their KV cache for `positions` (reserved once, at its
/// arithmetic), then the head, then whole GiB of experts in what is left, never more than the
/// experts' own size. Nothing fits: the CPU.
pub fn fit_to_card(free_mib: f64, d: &Demand, positions: usize) -> Placement {
    let n_layer = d.layer_mib.len().max(1);
    let kv_layer = d.kv_mib_per_position * positions as f64 / n_layer as f64;
    let mut room = free_mib - CARD_OVERHEAD_MIB - FIT_MARGIN_MIB - d.prompt_mib - d.decode_mib;
    let mut vram = 0;
    for l in &d.layer_mib {
        if l + kv_layer > room {
            break;
        }
        room -= l + kv_layer;
        vram += 1;
    }
    let mut experts_gib = 0;
    if vram == d.layer_mib.len() {
        // The last layer brings the head with it.
        if d.head_mib > room {
            vram -= 1;
        } else if d.experts_mib > 0.0 {
            room -= d.head_mib;
            experts_gib = ((room / 1024.0).floor().max(0.0) as u32).min((d.experts_mib / 1024.0).ceil() as u32);
        }
    }
    Placement { vram, ssd: 0, experts_gib, threads: 0 }
}

/// The fewest GiB of experts a MoE run keeps on the card beside an f16 cache before warp's planar int8
/// cache (WB04) is worth its cost: below it, the experts would all run on the CPU.
pub const PLANAR_MIN_EXPERTS_GIB: u32 = 1;

/// The prompt length from which a warp run (level 3 and up) rewrites its cache as planar int8, on a
/// card with `free_mib` free, for a model asking `d` with an f16 cache (no planar room in it) and
/// `positions` of context. Where every layer, the head and [`PLANAR_MIN_EXPERTS_GIB`] of experts fit
/// beside the f16 cache ([`fit_to_card`]), never (`usize::MAX`): on the 3090 at 121,808 tokens the
/// planar cache took L4 from 34.9 to 16.7 tok/s and L6 from 30.4 to 19.8. Where they do not, from the
/// first token (0).
pub fn planar_from(free_mib: f64, d: &Demand, positions: usize) -> usize {
    let p = fit_to_card(free_mib, d, positions);
    let all = p.vram == d.layer_mib.len();
    let experts = d.experts_mib <= 0.0 || p.experts_gib >= PLANAR_MIN_EXPERTS_GIB;
    if all && experts { usize::MAX } else { 0 }
}

/// The expert budget, in whole GiB, a placement of `vram` layers leaves room for on a card with
/// `free_mib` free, beside those layers, the head and the KV cache for `positions`
/// ([`card_need_mib`]) and the fit's margin, never more than the experts' own size. 0 for a dense
/// model, or where not every layer is on the card, as [`fit_to_card`] places them.
pub fn expert_room_gib(free_mib: f64, d: &Demand, vram: usize, positions: usize) -> u32 {
    if d.experts_mib <= 0.0 || vram < d.layer_mib.len() {
        return 0;
    }
    let room = free_mib - card_need_mib(d, vram, 0.0, positions) - FIT_MARGIN_MIB;
    ((room / 1024.0).floor().max(0.0) as u32).min((d.experts_mib / 1024.0).ceil() as u32)
}

/// What a placement of `vram` layers asks of its card for `positions` of context, in MiB: the card's
/// overhead, the prompt and decode buffers, those layers with their share of the KV cache (the cache
/// is reserved, at once, only for the layers on the card), the head when every layer is there, and
/// `experts_mib` of experts. [`fit_to_card`]'s sum, for a placement already chosen, with no margin.
pub fn card_need_mib(d: &Demand, vram: usize, experts_mib: f64, positions: usize) -> f64 {
    let n = d.layer_mib.len();
    let v = vram.min(n);
    let kv_layer = d.kv_mib_per_position * positions as f64 / n.max(1) as f64;
    let head = if v == n { d.head_mib } else { 0.0 };
    CARD_OVERHEAD_MIB + d.prompt_mib + d.decode_mib + d.layer_mib[..v].iter().map(|l| l + kv_layer).sum::<f64>() + head + experts_mib
}

/// The most VRAM other processes held on card `device` around a run of ours that peaked at
/// `ours_mib`: the card read with none of ours on it (`idle_mib`, before and after), and the card's
/// samples during the run less ours, so a display's or another program's share is not offered to
/// experts.
pub fn others_peak_mib(idle_mib: &[f64], samples: &[CardSample], device: u64, ours_mib: f64) -> f64 {
    let during = samples.iter().filter(|s| s.index == device).map(|s| s.used_mib - ours_mib);
    idle_mib.iter().copied().chain(during).fold(0.0, f64::max)
}

/// The card a run's VRAM layers go on — CUDA's device 0, in PCI order, so the first card
/// `CUDA_VISIBLE_DEVICES` names — by nvidia-smi's index, and its free MiB now; None without a driver.
pub fn card_free_mib() -> Option<(u64, f64)> {
    let first = std::env::var("CUDA_VISIBLE_DEVICES").ok().map(|v| v.split(',').next().unwrap_or("").trim().parse::<u64>());
    let device = match first {
        None => 0,
        Some(Ok(d)) => d,
        // An empty list hides every card; a UUID is a card this reading cannot name.
        Some(Err(_)) => return None,
    };
    card_memory().into_iter().find(|c| c.0 == device).map(|(i, used, total)| (i, total - used))
}

/// Each card's index, memory in use and total memory, in MiB; none without a driver.
fn card_memory() -> Vec<(u64, f64, f64)> {
    let Ok(o) = Command::new("nvidia-smi").args(["--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"]).output() else {
        return vec![];
    };
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let [i, u, t] = f[..] else { return None };
            Some((i.parse().ok()?, u.parse().ok()?, t.parse().ok()?))
        })
        .collect()
}

/// What the expert budgets are fitted to: the VRAM the split itself holds, the most other processes
/// held on its card around it ([`others_peak_mib`]), and that card's total.
#[derive(Clone, Copy, Debug)]
pub struct SplitFit {
    pub base_mib: f64,
    pub others_mib: f64,
    pub card_mib: f64,
}

/// The split's fit on the card it ran on, every layer's attention, router and head there and no
/// experts, read off a short traced run of it and the card's memory before and after.
pub fn split_fit(a: &Args, n_layer: usize) -> Result<SplitFit, String> {
    let pid = std::process::id();
    let out = std::env::temp_dir().join(format!("lemur-tune-{pid}-split.json"));
    let counts = std::env::temp_dir().join(format!("lemur-tune-{pid}-split.experts.json"));
    let before = card_memory();
    let ran = traced_run(a, Placement { vram: n_layer, ssd: 0, experts_gib: 0, threads: 0 }, &out, &counts);
    let after = card_memory();
    let _ = std::fs::remove_file(&out);
    let _ = std::fs::remove_file(&counts);
    let (_, r, _, samples) = ran?;
    let base_mib = num(&r, "/vram/peak_process_bytes") / MIB;
    if base_mib <= 0.0 {
        return Err("the split held no VRAM".into());
    }
    let device = r.pointer("/vram/devices/0").and_then(Value::as_u64).ok_or("the split ran on no card")?;
    let on = |m: &[(u64, f64, f64)]| m.iter().find(|c| c.0 == device).copied();
    let idle: Vec<f64> = [on(&before), on(&after)].into_iter().flatten().map(|c| c.1).collect();
    let card_mib = on(&before).or(on(&after)).map(|c| c.2).ok_or("no reading of the split's card")?;
    Ok(SplitFit { base_mib, others_mib: others_peak_mib(&idle, &samples, device, base_mib), card_mib })
}

/// The candidates for a MoE model, CPU reference first: every layer's attention, router and head
/// on the card, each with one budget of experts cached by use — every step up to `top_gib` (the
/// largest budget the card holds, [`top_expert_gib`]) and `top_gib` itself, each below the experts'
/// own size.
pub fn moe_candidates(n_layer: usize, top_gib: u32, experts_gib: f64) -> Vec<Placement> {
    let mut out = vec![Placement { vram: 0, ssd: 0, experts_gib: 0, threads: 0 }];
    let fits = |e: u32| e <= top_gib && f64::from(e) < experts_gib;
    for e in EXPERT_STEPS.into_iter().chain([top_gib]) {
        if (e == 0 || fits(e)) && !out.iter().any(|p| p.vram == n_layer && p.experts_gib == e) {
            out.push(Placement { vram: n_layer, ssd: 0, experts_gib: e, threads: 0 });
        }
    }
    out
}

/// The candidates again two threads either side of the runtime's default `pool`, clamped to 1 and to
/// `max` (the CPUs this process may use), for each placement whose decode is mostly CPU work: every
/// layer in RAM, or a MoE split with no experts on the card. The runtime owns the default; these
/// twins check it on this machine, and a count reaches the file only when one of them wins.
pub fn with_pool_neighbours(cands: Vec<Placement>, moe: bool, pool: usize, max: usize) -> Vec<Placement> {
    let max = max.max(1);
    let mut twins: Vec<usize> = [pool.saturating_sub(2).max(1), (pool + 2).min(max)].into_iter().filter(|&t| t != pool).collect();
    twins.dedup();
    let mut out = Vec::with_capacity(cands.len() * 3);
    for p in cands {
        out.push(p);
        if p.threads == 0 && (p.vram == 0 || (moe && p.experts_gib == 0)) {
            out.extend(twins.iter().map(|&t| Placement { threads: t, ..p }));
        }
    }
    out
}

/// The placements a person named with `--only`, each by its [`Placement::label`] as tune prints it,
/// in the order tune measures them, with the CPU reference first whether named or not: every
/// answer is checked against it. Returns them and whether the reference was itself named. A name
/// no candidate has is refused in one line listing the names there are.
pub fn only(cands: Vec<Placement>, names: &[String]) -> Result<(Vec<Placement>, bool), String> {
    let labels: Vec<String> = cands.iter().map(|p| p.label()).collect();
    if let Some(bad) = names.iter().find(|n| !labels.contains(n)) {
        let known: Vec<String> = labels.iter().map(|l| format!("{l:?}")).collect();
        return Err(format!("--only {bad:?} is no placement tune measures for this model; name one of {}", known.join(", ")));
    }
    let reference_named = labels.first().is_some_and(|l| names.contains(l));
    let picked = cands.into_iter().zip(&labels).enumerate().filter(|(i, (_, l))| *i == 0 || names.contains(l)).map(|(_, (p, _))| p).collect();
    Ok((picked, reference_named))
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
    /// The decode rate of the warm-up run, kept and never scored: the first time this placement ran,
    /// with the model just loaded and, with experts cached by use, no counts saved yet.
    pub first_run_tok_s: Option<f64>,
    /// Where in its round each scored run was measured, beside `rates`.
    pub positions: Vec<usize>,
    /// The most CPU, in cores, that other processes used while any of this candidate's runs was
    /// running: the machine's busy time from `/proc/stat` less the run's own.
    pub foreign_cpu_cores: f64,
    /// The cards this placement used, as the driver reported them through its runs.
    pub card: CardState,
    /// The run's threads that did work, as the witness counted them from the kernel
    /// (`/cpu/busy_threads`); None when the trace does not say.
    pub cpu_threads: Option<u64>,
    /// May it win? False only for the CPU reference of a tune that named other placements with
    /// `--only`: measured, because every answer is checked against it, but not a contender.
    pub named: bool,
}

/// Other processes using more than this many cores beside a run make its rate the machine's load as
/// much as the placement's speed: on a 3090 the 30B split read 7.2 tok/s at load 19, 10.4-10.6 quiet.
/// On the 32-core GPU server at rest (its VMs and services) others read 0.53-1.04 cores per run;
/// beside 2 spinning loops 2.51-2.71, beside 4 4.11-5.00. The bar sits between the quiet and the busy.
pub const DISTURBED_CORES: f64 = 1.75;

/// The verdict on each candidate, and the winner. A candidate qualifies when it ran, answered as
/// the CPU reference did, stayed within the VRAM budget and the SSD budget per token, and ran with no more than
/// [`DISTURBED_CORES`] of other processes' CPU beside it. Among those, a candidate whose best
/// run reaches the slowest run of the fastest (by median) is the same speed within run-to-run
/// noise; the winner is the one of these that holds the least VRAM, the faster median on a tie.
pub fn verdicts(ms: &[Measured], budget_mib: f64, ssd_budget_mib: f64) -> (Vec<&'static str>, Option<usize>) {
    let mut v: Vec<&'static str> = ms
        .iter()
        .map(|m| {
            if !m.ran {
                "failed"
            } else if !m.named {
                "reference"
            } else if !m.answer_matches_reference {
                "wrong_answer"
            } else if m.peak_vram_mib > budget_mib {
                "over_budget"
            } else if m.ssd_mib_per_token > ssd_budget_mib {
                "over_ssd_budget"
            } else if m.foreign_cpu_cores > DISTURBED_CORES {
                "disturbed"
            } else {
                "ok"
            }
        })
        .collect();
    let winner = fastest(ms, &v).and_then(|f| {
        let floor = ms[f].rates.iter().copied().fold(f64::INFINITY, f64::min);
        (0..ms.len())
            .filter(|&i| v[i] == "ok" && ms[i].rates.iter().copied().fold(f64::NEG_INFINITY, f64::max) >= floor)
            .min_by(|&a, &b| {
                ms[a].peak_vram_mib
                    .total_cmp(&ms[b].peak_vram_mib)
                    .then(median(&ms[b].rates).total_cmp(&median(&ms[a].rates)))
            })
    });
    if let Some(w) = winner {
        v[w] = "winner";
    }
    (v, winner)
}

/// The candidate with the fastest median decode among those that qualified (`ok` or `winner`).
pub fn fastest(ms: &[Measured], verdicts: &[&str]) -> Option<usize> {
    (0..ms.len())
        .filter(|&i| matches!(verdicts[i], "ok" | "winner"))
        .max_by(|&a, &b| median(&ms[a].rates).total_cmp(&median(&ms[b].rates)))
}

pub struct Args<'a> {
    pub exe: &'a Path,
    pub model: &'a Path,
    pub prompt: &'a str,
    pub max_tokens: usize,
    pub reps: usize,
    pub budget_mib: f64,
    /// The most a placement may read from the SSD per decoded token, in MiB.
    pub ssd_budget_mib: f64,
    /// The candidates to measure, CPU reference first.
    pub candidates: Vec<Placement>,
    /// Is the model a mixture of experts? Its placement file then records an expert budget.
    pub moe: bool,
    /// Is the first candidate only the CPU reference, measured but not a contender ([`only`])?
    pub reference_only: bool,
    /// Placements tune would have measured that `--only` left out; the table says so.
    pub not_measured: usize,
}

/// The machine's busy CPU time so far, in seconds: the `/proc/stat` cpu columns user, nice, system,
/// irq, softirq and steal (guest time is already inside user and nice).
fn machine_busy_s() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/stat").ok()?;
    let cols: Vec<u64> = stat.lines().next()?.split_whitespace().skip(1).filter_map(|x| x.parse().ok()).collect();
    let busy: u64 = [0, 1, 2, 5, 6, 7].iter().filter_map(|&i| cols.get(i)).sum();
    let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    (hz > 0).then(|| busy as f64 / hz as f64)
}

/// CPU time, in seconds, that this process's finished children (and theirs) have used so far.
fn children_cpu_s() -> f64 {
    let mut r: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_CHILDREN, &mut r) };
    let s = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    s(r.ru_utime) + s(r.ru_stime)
}

/// Cores of CPU that other processes used across a run of `wall_s` seconds: the machine's busy
/// time over the run, less the run's own.
pub fn foreign_cores(machine_busy_s: f64, own_cpu_s: f64, wall_s: f64) -> f64 {
    if wall_s <= 0.0 {
        return 0.0;
    }
    ((machine_busy_s - own_cpu_s) / wall_s).max(0.0)
}

/// One reading of one card from the driver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CardSample {
    /// NVML index, the numbering the witness's `/vram/devices` uses.
    pub index: u64,
    pub sm_mhz: f64,
    pub max_mhz: f64,
    /// NVML's clock event (throttle) reason bits.
    pub reasons: u64,
    /// The card's memory in use, by every process on it.
    pub used_mib: f64,
}

/// NVML's throttle reason bits, by the names nvidia-smi gives them.
const REASONS: [(u64, &str); 9] = [
    (0x1, "gpu_idle"),
    (0x2, "applications_clocks_setting"),
    (0x4, "sw_power_cap"),
    (0x8, "hw_slowdown"),
    (0x20, "sync_boost"),
    (0x40, "sw_thermal_slowdown"),
    (0x80, "hw_thermal_slowdown"),
    (0x100, "hw_power_brake_slowdown"),
    (0x200, "display_clock_setting"),
];
const GPU_IDLE: u64 = 0x1;

pub fn reason_names(bits: u64) -> Vec<&'static str> {
    REASONS.iter().filter(|(b, _)| bits & b != 0).map(|(_, n)| *n).collect()
}

/// Lines of `nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,clocks_throttle_reasons.active,
/// memory.used --format=csv,noheader,nounits`; a line without the memory reads none in use. A line
/// that does not parse is skipped.
pub fn parse_card_samples(text: &str) -> Vec<CardSample> {
    text.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let (index, sm, max, reasons, used) = match f[..] {
                [i, s, m, r] => (i, s, m, r, "0"),
                [i, s, m, r, u] => (i, s, m, r, u),
                _ => return None,
            };
            Some(CardSample {
                index: index.parse().ok()?,
                sm_mhz: sm.parse().ok()?,
                max_mhz: max.parse().ok()?,
                reasons: u64::from_str_radix(reasons.trim_start_matches("0x"), 16).ok()?,
                used_mib: used.parse().ok()?,
            })
        })
        .collect()
}

/// What the cards a placement used did while its runs ran.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CardState {
    pub samples: usize,
    /// SM clocks of the samples whose card was not idle.
    pub busy_sm_mhz: Vec<f64>,
    pub max_mhz: f64,
    /// The reasons any busy sample reported.
    pub reasons: u64,
}

impl CardState {
    pub fn add(&mut self, s: CardSample) {
        self.samples += 1;
        self.max_mhz = self.max_mhz.max(s.max_mhz);
        if s.reasons & GPU_IDLE == 0 {
            self.busy_sm_mhz.push(s.sm_mhz);
            self.reasons |= s.reasons;
        }
    }

    pub fn json(&self) -> Value {
        let clocks = &self.busy_sm_mhz;
        let range = if clocks.is_empty() {
            Value::Null
        } else {
            json!({
                "min": clocks.iter().copied().fold(f64::INFINITY, f64::min),
                "median": median(clocks),
                "max": clocks.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            })
        };
        json!({
            "samples": self.samples,
            "busy_samples": clocks.len(),
            "sm_clock_max_mhz": self.max_mhz,
            "sm_clock_mhz": range,
            "throttle_reasons": reason_names(self.reasons),
        })
    }
}

/// Samples every card's clock and throttle reasons through a run, until stopped.
struct CardSampler(Option<std::process::Child>);

impl CardSampler {
    fn start() -> CardSampler {
        CardSampler(
            Command::new("nvidia-smi")
                .args(["--query-gpu=index,clocks.sm,clocks.max.sm,clocks_throttle_reasons.active,memory.used"])
                .args(["--format=csv,noheader,nounits", "-lms", "100"])
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null())
                .spawn()
                .ok(),
        )
    }

    fn stop(self) -> Vec<CardSample> {
        let Some(mut c) = self.0 else { return vec![] };
        let _ = c.kill();
        c.wait_with_output().map(|o| parse_card_samples(&String::from_utf8_lossy(&o.stdout))).unwrap_or_default()
    }
}

/// One traced run of the real CLI: its text, the witness's report, the cores of CPU other
/// processes used while it ran, and the driver's samples of every card through it. `counts` is
/// tune's own expert-use file, never the person's.
fn traced_run(a: &Args, p: Placement, out: &Path, counts: &Path) -> Result<(String, Value, f64, Vec<CardSample>), String> {
    let _ = std::fs::remove_file(out);
    let (busy0, own0, start) = (machine_busy_s(), children_cpu_s(), std::time::Instant::now());
    let sampler = CardSampler::start();
    let o = Command::new(a.exe)
        .args(["run", "--trace", "--ignore-eos", "--prompt", a.prompt])
        .arg("--model")
        .arg(a.model)
        .args(["--max-tokens", &a.max_tokens.to_string()])
        .args(["--vram", &p.vram.to_string(), "--ssd", &p.ssd.to_string()])
        .args(["--vram-experts", &p.experts_gib.to_string()])
        .envs((p.threads > 0).then(|| ("RAYON_NUM_THREADS", p.threads.to_string())))
        .arg("--experts-file")
        .arg(counts)
        .arg("--trace-out")
        .arg(out)
        .output()
        .map_err(|e| format!("cannot start {}: {e}", a.exe.display()))?;
    let wall_s = start.elapsed().as_secs_f64();
    // Reaped before the CPU is read, so the sampler counts as tune's own CPU, not another's.
    let cards = sampler.stop();
    let foreign = match (busy0, machine_busy_s()) {
        (Some(b0), Some(b1)) => foreign_cores(b1 - b0, children_cpu_s() - own0, wall_s),
        _ => 0.0,
    };
    if !o.status.success() {
        let err = String::from_utf8_lossy(&o.stderr);
        let first = err.lines().find(|l| l.starts_with("lemur")).unwrap_or("").to_string();
        return Err(format!("exited {:?} {first}", o.status.code()));
    }
    let report: Value = serde_json::from_slice(&std::fs::read(out).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    Ok((String::from_utf8_lossy(&o.stdout).into_owned(), report, foreign, cards))
}

fn num(v: &Value, k: &str) -> f64 {
    v.pointer(k).and_then(Value::as_f64).unwrap_or(0.0)
}

const MIB: f64 = 1024.0 * 1024.0;

/// Where candidate `i` of `n` runs in round `round`: round 0 is the warm-up, in the given order;
/// each scored round starts one candidate later, so no candidate holds one slot in every round.
pub fn slot(i: usize, round: usize, n: usize) -> usize {
    (i + n - round % n) % n
}

/// Measure every candidate, in rounds. The warm-up round runs each once in the given order — the
/// first is the CPU reference every other answer must match, and a candidate caching experts starts
/// it with no counts and leaves counts its scored runs carry. Its rates are kept as
/// first-run rates and never scored. Each scored round then rotates the order by one.
pub fn measure(a: &Args, log: &mut dyn FnMut(&str)) -> Vec<Measured> {
    let pid = std::process::id();
    let tmp = std::env::temp_dir().join(format!("lemur-tune-{pid}.json"));
    let counts = |i: usize| std::env::temp_dir().join(format!("lemur-tune-{pid}-{i}.experts.json"));
    let n = a.candidates.len();
    let mut reference: Option<String> = None;
    let mut ms: Vec<Measured> = a
        .candidates
        .iter()
        .enumerate()
        .map(|(i, &p)| Measured {
            named: !(a.reference_only && i == 0),
            placement: p,
            ran: true,
            rates: vec![],
            first_token_s: 0.0,
            peak_vram_mib: 0.0,
            ssd_mib_per_token: 0.0,
            answer_matches_reference: true,
            gpus_used: vec![],
            first_run_tok_s: None,
            positions: vec![],
            foreign_cpu_cores: 0.0,
            card: CardState::default(),
            cpu_threads: None,
        })
        .collect();
    let mut firsts = vec![vec![]; n];
    for i in 0..n {
        let _ = std::fs::remove_file(counts(i));
    }
    let rounds = a.reps.max(1);
    for round in 0..=rounds {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| slot(i, round, n));
        for (pos, i) in order.into_iter().enumerate() {
            let m = &mut ms[i];
            if !m.ran {
                continue;
            }
            match traced_run(a, m.placement, &tmp, &counts(i)) {
                Ok((text, r, foreign, cards)) => {
                    m.foreign_cpu_cores = m.foreign_cpu_cores.max(foreign);
                    let reference = reference.get_or_insert_with(|| text.clone());
                    m.answer_matches_reference &= text == *reference;
                    let rate = num(&r, "/tokens/decode_tokens_per_s");
                    if round == 0 {
                        m.first_run_tok_s = Some(rate);
                    } else {
                        m.rates.push(rate);
                        m.positions.push(pos);
                    }
                    firsts[i].push(num(&r, "/timing/first_token_s"));
                    m.peak_vram_mib = m.peak_vram_mib.max(num(&r, "/vram/peak_process_bytes") / MIB);
                    m.cpu_threads = r.pointer("/cpu/busy_threads").and_then(Value::as_u64).or(m.cpu_threads);
                    m.ssd_mib_per_token = m.ssd_mib_per_token.max(num(&r, "/process/ssd_read_per_token_bytes") / MIB);
                    let devices: Vec<u64> = r.pointer("/vram/devices").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_u64).collect();
                    for &g in &devices {
                        if !m.gpus_used.contains(&g) {
                            m.gpus_used.push(g);
                            m.gpus_used.sort_unstable();
                        }
                    }
                    for s in cards.into_iter().filter(|s| devices.contains(&s.index)) {
                        m.card.add(s);
                    }
                }
                Err(e) => {
                    log(&format!("  {:<36} {e}", m.placement.label()));
                    m.ran = false;
                }
            }
        }
        log(&if round == 0 { "  warm-up round done".to_string() } else { format!("  round {round} of {rounds} done") });
    }
    for (m, f) in ms.iter_mut().zip(&firsts) {
        m.first_token_s = median(f);
        if m.ran {
            let first = m.first_run_tok_s.map_or(String::new(), |r| format!("  (warm-up {r:.1})"));
            let busy = if m.foreign_cpu_cores > DISTURBED_CORES { format!("  (busy: others used {:.1} cores)", m.foreign_cpu_cores) } else { String::new() };
            log(&format!("  {:<36} {:>8.1} tok/s  {:>7.0} MiB VRAM{first}{busy}", m.placement.label(), median(&m.rates), m.peak_vram_mib));
        }
    }
    let _ = std::fs::remove_file(&tmp);
    for i in 0..n {
        let _ = std::fs::remove_file(counts(i));
    }
    ms
}

/// The machine, as far as a placement depends on it. No hostname.
pub fn machine() -> Value {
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
    let (verdicts, winner) = verdicts(ms, a.budget_mib, a.ssd_budget_mib);
    let cands: Vec<Value> = ms
        .iter()
        .zip(&verdicts)
        .map(|(m, v)| {
            let layers: Vec<&str> = m.placement.layers(n_layer).iter().map(|t| t.name()).collect();
            json!({
                "flags": m.placement.flags(),
                "threads": if m.placement.threads > 0 { json!(m.placement.threads) } else { Value::Null },
                "cpu_threads": m.cpu_threads,
                "layers": layers,
                "head": if m.placement.vram == n_layer { "vram" } else { "ram" },
                "experts": if a.moe { json!({"vram_gib": m.placement.experts_gib, "first_run_tok_s": m.first_run_tok_s}) } else { Value::Null },
                "decode_tok_s": {"median": median(&m.rates), "runs": m.rates, "positions": m.positions},
                "warmup_tok_s": m.first_run_tok_s,
                "first_token_s": m.first_token_s,
                "peak_vram_mib": m.peak_vram_mib,
                "vram_source": "nvml",
                "gpus_used": m.gpus_used,
                "ssd_mib_per_token": m.ssd_mib_per_token,
                "answer_matches_reference": m.answer_matches_reference,
                "host": {"foreign_cpu_cores": m.foreign_cpu_cores},
                "card": if m.gpus_used.is_empty() { Value::Null } else { m.card.json() },
                "verdict": v,
            })
        })
        .collect();
    let name = a.model.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let mut doc = json!({
        "model": name,
        "lemur_sha": env!("LEMUR_SHA"),
        "machine": machine(),
        "workload": {"prompt_tokens": prompt_tokens, "decode_tokens": a.max_tokens, "reps": a.reps.max(1)},
        "vram_budget_mib": if a.budget_mib.is_finite() { json!(a.budget_mib) } else { Value::Null },
        "ssd_budget_mib_per_token": if a.ssd_budget_mib.is_finite() { json!(a.ssd_budget_mib) } else { Value::Null },
        "candidates": cands,
        "winner": winner,
        "fastest": fastest(ms, &verdicts),
    });
    if a.not_measured > 0 {
        doc["not_measured"] = json!(a.not_measured);
    }
    (doc, winner)
}

/// The ranked table a person reads: winner first, then by verdict and speed.
pub fn table(doc: &Value) -> String {
    let cands = doc["candidates"].as_array().cloned().unwrap_or_default();
    let mut order: Vec<usize> = (0..cands.len()).collect();
    let rank = |v: &Value| match v["verdict"].as_str() {
        Some("winner") => 0,
        Some("ok") => 1,
        Some("disturbed") => 2,
        Some("over_budget") | Some("over_ssd_budget") => 3,
        Some("wrong_answer") => 4,
        _ => 5,
    };
    order.sort_by(|&a, &b| {
        rank(&cands[a]).cmp(&rank(&cands[b])).then(num(&cands[b], "/decode_tok_s/median").total_cmp(&num(&cands[a], "/decode_tok_s/median")))
    });
    let mut s = format!(
        "── lemur tune ── {} ──\n {:<36}{:>11} {:>10} {:>11}  {:<7} {}\n",
        doc["model"].as_str().unwrap_or(""),
        "placement",
        "decode",
        "VRAM",
        "SSD/token",
        "answer",
        "verdict"
    );
    let fastest = doc["fastest"].as_u64().map(|f| f as usize);
    for i in order {
        let c = &cands[i];
        let mark = if fastest == Some(i) && c["verdict"] != "winner" { " · fastest, same speed as the winner within its runs" } else { "" };
        s += &format!(
            " {:<36} {:>5.1} tok/s {:>6.0} MiB {:>7.1} MiB  {:<7} {}{mark}\n",
            match c["threads"].as_u64() {
                Some(t) => format!("{} · {t} threads", c["flags"].as_str().unwrap_or("")),
                None => c["flags"].as_str().unwrap_or("").to_string(),
            },
            num(c, "/decode_tok_s/median"),
            num(c, "/peak_vram_mib"),
            num(c, "/ssd_mib_per_token"),
            if c["answer_matches_reference"] == true { "same" } else { "DIFFERS" },
            c["verdict"].as_str().unwrap_or("")
        );
    }
    if let Some(left) = doc["not_measured"].as_u64() {
        s += &format!(" {left} other placements were not measured (--only): this ranks the named ones, not every placement\n");
    }
    s
}

/// Have the model file to ourselves for as long as the returned file lives: an exclusive flock(2) on
/// `<temp dir>/lemur-story-<file name>.lock`, the lock the stories and `just ab` take, so a tune never
/// measures beside another run of the same model. Says so on stderr when it has to wait.
pub fn model_lock(model: &Path) -> Result<std::fs::File, String> {
    use std::os::fd::AsRawFd;
    let name = model.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let path = std::env::temp_dir().join(format!("lemur-story-{name}.lock"));
    let f = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    // SAFETY: flock on a descriptor we own; the lock goes when it is closed.
    if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        eprintln!("lemur tune: waiting — another run holds {name} ({})", path.display());
        // SAFETY: as above.
        if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } != 0 {
            return Err(format!("flock {}: {}", path.display(), std::io::Error::last_os_error()));
        }
    }
    Ok(f)
}

/// The placement file beside a model: `<stem>.placement.json`.
pub fn default_path(model: &Path) -> PathBuf {
    model.with_extension("placement.json")
}

fn read_doc(path: &Path) -> Result<Value, String> {
    serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| format!("{}: {e}", path.display()))
}

/// The placement one row of a placement file describes.
fn row_placement(c: &Value) -> Result<Placement, String> {
    let layers: Vec<&str> = c["layers"].as_array().ok_or("a candidate has no layers")?.iter().map(|l| l.as_str().unwrap_or("")).collect();
    let experts_gib = c.pointer("/experts/vram_gib").and_then(Value::as_u64).unwrap_or(0) as u32;
    let threads = c["threads"].as_u64().unwrap_or(0) as usize;
    Ok(Placement { experts_gib, threads, ..Placement::from_layers(&layers)? })
}

/// The winner's placement, read back from a placement file.
pub fn read_winner(path: &Path) -> Result<Placement, String> {
    let doc = read_doc(path)?;
    let w = doc["winner"].as_u64().ok_or_else(|| format!("{}: no placement won", path.display()))? as usize;
    row_placement(&doc["candidates"][w]).map_err(|e| format!("{}: {e}", path.display()))
}

/// The context a decode rate was measured across, on average: the prompt and half the decode.
pub fn mean_context(prompt_tokens: usize, decoded: usize) -> f64 {
    prompt_tokens as f64 + decoded as f64 / 2.0
}

/// Is a run's mean context close enough to tune's that its rate measures the placement and not
/// the context? Within a factor of two either way. On the server's 3090 at 78d67a8 the 0.6B
/// decoded 680 tok/s fully on the card behind tune's prompt and 371 behind about 2000 tokens;
/// on the CPU, 72 and 25.
pub fn comparable_context(run: f64, tune: f64) -> bool {
    run <= 2.0 * tune && tune <= 2.0 * run
}

/// What a traced run from a placement file teaches it: the run's decode rate, from its witness,
/// joins the row of the placement it ran as `use_tok_s`, and every verdict, the winner and the
/// fastest are judged again on tune's runs and use's runs together, by the rule tune judged them.
/// A file measured by other code learns nothing: its rows and this run did not run the same code.
/// Nor does a run at a context unlike tune's ([`comparable_context`]): its rate is the context's,
/// and the context is the trace's own record of the prompt, so a run that recorded none teaches nothing.
/// Returns whether the file changed. Written whole to a sibling file and renamed over the original.
pub fn learn(path: &Path, ran: Placement, report: &Value) -> Result<bool, String> {
    let mut doc = read_doc(path)?;
    if doc["lemur_sha"] != env!("LEMUR_SHA") {
        return Ok(false);
    }
    // Decode slows as context grows, so a run counts only at a context like tune's.
    let Some(prompt_tokens) = report.pointer("/tokens/prompt").and_then(Value::as_u64).map(|n| n as usize) else { return Ok(false) };
    let generated = report.pointer("/tokens/generated").and_then(Value::as_u64).unwrap_or(0) as usize;
    let tune_context = |k: &str| doc.pointer(&format!("/workload/{k}")).and_then(Value::as_u64).map(|n| n as usize);
    let (Some(p), Some(d)) = (tune_context("prompt_tokens"), tune_context("decode_tokens")) else { return Ok(false) };
    if !comparable_context(mean_context(prompt_tokens, generated), mean_context(p, d)) {
        return Ok(false);
    }
    let rate = report.pointer("/tokens/decode_tokens_per_s").and_then(Value::as_f64).filter(|r| *r > 0.0);
    let (Some(rate), Some(cands)) = (rate, doc["candidates"].as_array_mut()) else { return Ok(false) };
    let Some(row) = cands.iter_mut().find(|c| row_placement(c).is_ok_and(|p| p == ran)) else { return Ok(false) };
    let mut used: Vec<Value> = row.pointer("/use_tok_s/runs").and_then(Value::as_array).cloned().unwrap_or_default();
    used.push(json!(rate));
    row["use_tok_s"] = json!({"runs": used});
    let ms: Vec<Measured> = cands
        .iter()
        .map(|c| {
            let floats = |k: &str| -> Vec<f64> { c.pointer(k).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect() };
            Measured {
                placement: row_placement(c).unwrap_or(Placement { vram: 0, ssd: 0, experts_gib: 0, threads: 0 }),
                ran: c["verdict"] != "failed",
                rates: [floats("/decode_tok_s/runs"), floats("/use_tok_s/runs")].concat(),
                first_token_s: 0.0,
                peak_vram_mib: num(c, "/peak_vram_mib"),
                ssd_mib_per_token: num(c, "/ssd_mib_per_token"),
                answer_matches_reference: c["answer_matches_reference"] == true,
                gpus_used: vec![],
                first_run_tok_s: None,
                positions: vec![],
                foreign_cpu_cores: num(c, "/host/foreign_cpu_cores"),
                card: CardState::default(),
                cpu_threads: None,
                named: c["verdict"] != "reference",
            }
        })
        .collect();
    let budget = doc["vram_budget_mib"].as_f64().unwrap_or(f64::INFINITY);
    let ssd_budget = doc["ssd_budget_mib_per_token"].as_f64().unwrap_or(f64::INFINITY);
    let (verdicts, winner) = verdicts(&ms, budget, ssd_budget);
    for (c, v) in doc["candidates"].as_array_mut().into_iter().flatten().zip(&verdicts) {
        c["verdict"] = json!(v);
    }
    doc["winner"] = json!(winner);
    doc["fastest"] = json!(fastest(&ms, &verdicts));
    let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())? + "\n";
    let tmp = path.with_extension(format!("learn-{}.tmp", std::process::id()));
    std::fs::write(&tmp, text).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plain_run_fills_the_card_it_finds_layers_first_then_experts() {
        let at = |vram, experts_gib| Placement { vram, ssd: 0, experts_gib, threads: 0 };
        // The card sizes below were set against 512 MiB of overhead; o carries them to the one counted.
        let o = CARD_OVERHEAD_MIB - 512.0;
        // The 30B's shape: 48 small layers, a head, 29400 MiB of experts, an f16 position 96 KiB.
        let f16 = kv_mib_per_position(48, 4, 128, 2);
        assert_eq!(f16, 0.09375);
        // Its prompt read 1024 positions at a time: 82.5 MiB of chunk buffers.
        let moe = Demand { layer_mib: vec![25.0; 48], head_mib: 600.0, experts_mib: 29400.0, kv_mib_per_position: f16, prompt_mib: 82.5, decode_mib: 0.0 };
        // A 3090 with another program's 1548 MiB on it: 48 × 25 + 600 and the prompt's buffers
        // leave 19 GiB.
        assert_eq!(fit_to_card(23000.0 + o, &moe, 100), at(48, 19));
        // A long context's KV cache is paid for out of the experts, once, at its arithmetic (the card
        // reserves it once: 2944 MiB held for 2895 of arithmetic at 32768): 3072 MiB → 16 GiB.
        assert_eq!(fit_to_card(23000.0 + o, &moe, 32768), at(48, 16));
        // --kv-f32 doubles it: 6144 MiB → 13 GiB.
        let f32 = Demand { kv_mib_per_position: kv_mib_per_position(48, 4, 128, 4), ..moe };
        assert_eq!(fit_to_card(23000.0 + o, &f32, 32768), at(48, 13));
        let moe = Demand { kv_mib_per_position: f16, ..f32 };
        // A card bigger than the model takes every expert and no more.
        assert_eq!(fit_to_card(48000.0 + o, &moe, 100), at(48, 29));
        // A dense model too big for the card puts as many layers as fit there, and its head stays.
        // A short prompt's buffers are a few MiB: 2000 less 512 + 256 + 4 leaves twelve layers.
        let dense = Demand { layer_mib: vec![100.0; 28], head_mib: 300.0, experts_mib: 0.0, kv_mib_per_position: 0.0, prompt_mib: 4.0, decode_mib: 0.0 };
        assert_eq!(fit_to_card(2000.0 + o, &dense, 100), at(12, 0));
        // The decode attention's partials are held beside the cache: 30 MiB of them leave eleven.
        assert_eq!(fit_to_card(2000.0 + o, &Demand { decode_mib: 30.0, layer_mib: dense.layer_mib.clone(), ..dense }, 100), at(11, 0));
        // Every layer fits but not the head, which goes with the last layer: one layer fewer.
        assert_eq!(fit_to_card(CARD_OVERHEAD_MIB + FIT_MARGIN_MIB + 4.0 + 2800.0 + 100.0, &dense, 100), at(27, 0));
        // A long prompt's attention partials grow with its context, and take layers with them.
        let long = Demand { prompt_mib: 600.0, layer_mib: dense.layer_mib.clone(), ..dense };
        assert_eq!(fit_to_card(2000.0 + o, &long, 100), at(6, 0));
        // No room for one layer: the CPU.
        assert_eq!(fit_to_card(500.0 + o, &dense, 100), at(0, 0));
    }

    /// The 30B on a 3090 (24,575 MiB free) at lemur's long row, 121,808 tokens in a 122,880 context:
    /// every layer, the head and 10 GiB of experts fit beside the f16 cache, so no planar cache. On a
    /// 3060 (11,740 MiB free) the f16 cache alone (11.25 GiB) does not fit, so the planar cache stays,
    /// from the first token. A short context on either card keeps the f16 cache.
    #[test]
    fn a_warp_run_takes_the_planar_cache_only_where_the_f16_cache_and_an_expert_gib_do_not_fit() {
        let d = Demand { layer_mib: vec![52.0; 48], head_mib: 300.0, experts_mib: 29.0 * 1024.0, kv_mib_per_position: kv_mib_per_position(48, 4, 128, 2), prompt_mib: 40.0, decode_mib: 10.0 };
        assert!(fit_to_card(24_575.0, &d, 122_880).experts_gib >= PLANAR_MIN_EXPERTS_GIB, "the 3090 holds the f16 cache and experts");
        assert_eq!(planar_from(24_575.0, &d, 122_880), usize::MAX, "the 3090 at 121,808: the f16 cache fits, no planar cache");
        assert_eq!(planar_from(24_575.0, &d, 65_754), usize::MAX, "the 3090 at 65k");
        assert_eq!(planar_from(11_740.0, &d, 122_880), 0, "the 3060 at 121,808: the f16 cache does not fit, planar from the first token");
        assert_eq!(planar_from(11_740.0, &d, 1_264), usize::MAX, "the 3060 at 1,008 tokens keeps the f16 cache");
        // Every layer and the head fit beside the f16 cache with no GiB of experts left: planar.
        let tight = card_need_mib(&d, 48, 0.0, 65_754) + FIT_MARGIN_MIB + 512.0;
        assert_eq!(fit_to_card(tight, &d, 65_754).experts_gib, 0);
        assert_eq!(planar_from(tight, &d, 65_754), 0, "all layers but no expert GiB: planar");
        // A dense model fits its layers or it does not: no experts to keep.
        let dense = Demand { experts_mib: 0.0, layer_mib: vec![52.0; 48], ..d };
        assert_eq!(planar_from(24_575.0, &dense, 122_880), usize::MAX, "a dense model whose f16 cache fits");
        assert_eq!(planar_from(6_000.0, &dense, 122_880), 0, "a dense model whose f16 cache does not fit");
    }

    #[test]
    fn a_placement_with_every_layer_on_the_card_gives_its_experts_the_room_left_after_the_kv_cache() {
        // The 30B's shape: 48 layers whose card part is ~2.5 GiB, ~29 GiB of experts, an f16 cache.
        let d = Demand { layer_mib: vec![52.0; 48], head_mib: 300.0, experts_mib: 29.0 * 1024.0, kv_mib_per_position: kv_mib_per_position(48, 4, 128, 2), prompt_mib: 40.0, decode_mib: 10.0 };
        let free = 23_800.0;
        for positions in [1_300usize, 65_600, 122_880] {
            let g = expert_room_gib(free, &d, 48, positions);
            let need = |gib: u32| card_need_mib(&d, 48, f64::from(gib) * 1024.0, positions) + FIT_MARGIN_MIB;
            assert!(g > 0 && need(g) <= free, "{g} GiB at {positions} needs {} of {free}", need(g));
            assert!(need(g + 1) > free, "{} GiB also fit at {positions}", g + 1);
        }
        // The room shrinks as the context grows, and is never more than the experts themselves.
        assert!(expert_room_gib(free, &d, 48, 122_880) < expert_room_gib(free, &d, 48, 1_300));
        assert_eq!(expert_room_gib(80_000.0, &d, 48, 1_300), 29);
        // Not every layer on the card, a dense model, or no room: none.
        assert_eq!(expert_room_gib(free, &d, 40, 1_300), 0);
        assert_eq!(expert_room_gib(free, &Demand { experts_mib: 0.0, layer_mib: d.layer_mib.clone(), ..d }, 48, 1_300), 0);
        assert_eq!(expert_room_gib(3_000.0, &d, 48, 1_300), 0);
    }

    #[test]
    fn the_fit_counts_the_overhead_a_3090_measured_before_the_30b_read_a_65k_prompt() {
        // Measured on a 3090 with 24,575 MiB free: at a 65,498-token prompt's start the card held the
        // 30B's 48 layers (967 MiB) and its head (315), its cache not yet grown, and read 21,605 free.
        let overhead = 24_575.0 - 21_605.0 - 967.0 - 315.0;
        assert!(CARD_OVERHEAD_MIB >= overhead, "the fit counts {CARD_OVERHEAD_MIB} MiB of a measured {overhead}");
        // The fit's own terms for that run: at 15 GiB of experts the prompt ran out of memory, at 14 it
        // read its answer.
        let d = Demand { layer_mib: vec![967.0 / 48.0; 48], head_mib: 315.0, experts_mib: 29.0 * 1024.0, kv_mib_per_position: kv_mib_per_position(48, 4, 128, 2), prompt_mib: 193.0, decode_mib: 16.0 };
        assert_eq!(fit_to_card(24_575.0, &d, 65_515).experts_gib, 14);
    }

    #[test]
    fn what_a_chosen_placement_asks_of_its_card_is_the_sum_the_fit_fills_it_by() {
        // The 0.6B's shape with an f32 cache: the layers the fit puts on a card fit by card_need_mib
        // with the fit's margin, and one layer more does not, at a short and at a long context.
        let d = Demand { layer_mib: vec![21.0; 28], head_mib: 300.0, experts_mib: 0.0, kv_mib_per_position: kv_mib_per_position(28, 8, 128, 4), prompt_mib: 4.0, decode_mib: 6.0 };
        for (free, positions) in [(2000.0, 100), (12000.0, 60_000), (24000.0, 119_002)] {
            let v = fit_to_card(free, &d, positions).vram;
            assert!(card_need_mib(&d, v, 0.0, positions) + FIT_MARGIN_MIB <= free, "{v} layers at {positions}: {free}");
            if v < 28 {
                assert!(card_need_mib(&d, v + 1, 0.0, positions) + FIT_MARGIN_MIB > free, "{} layers fit at {positions}, the fit put {v}", v + 1);
            }
        }
        // Every layer on the card brings the head; the KV cache is the layers' only.
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} against {b}");
        near(card_need_mib(&d, 28, 0.0, 1000), CARD_OVERHEAD_MIB + 4.0 + 6.0 + 28.0 * 21.0 + 300.0 + 1000.0 * d.kv_mib_per_position);
        near(card_need_mib(&d, 14, 2048.0, 1000), CARD_OVERHEAD_MIB + 4.0 + 6.0 + 14.0 * 21.0 + 500.0 * d.kv_mib_per_position + 2048.0);
    }

    #[test]
    fn candidates_start_at_the_cpu_reference_and_cover_every_quarter() {
        let c = candidates(28);
        let at = |vram, ssd| Placement { vram, ssd, experts_gib: 0, threads: 0 };
        assert_eq!(c[0], at(0, 0));
        let vrams: Vec<usize> = c.iter().filter(|p| p.ssd == 0).map(|p| p.vram).collect();
        assert_eq!(vrams, [0, 7, 14, 21, 28]);
        assert!(c.contains(&at(0, 7)) && c.contains(&at(14, 7)));
        assert!(c.iter().all(|p| p.vram + p.ssd <= 28));
        // A model too small to quarter has no duplicates.
        assert_eq!(candidates(2), [at(0, 0), at(2, 0)]);
    }

    #[test]
    fn a_moe_is_measured_at_each_expert_budget_that_fits() {
        let gibs = |c: Vec<Placement>| c.iter().map(|p| (p.vram, p.experts_gib)).collect::<Vec<_>>();
        // Room for 3 GiB: 0 and 2 GiB of experts and the top, 3, beside the CPU reference.
        assert_eq!(gibs(moe_candidates(48, 3, 28.7)), [(0, 0), (48, 0), (48, 2), (48, 3)]);
        // A 3090 holds 21; a top that is a step is measured once; 5 GiB of experts stop below 5.
        assert_eq!(moe_candidates(48, 21, 28.7).last().unwrap().experts_gib, 21);
        assert_eq!(gibs(moe_candidates(48, 8, 28.7)), [(0, 0), (48, 0), (48, 2), (48, 4), (48, 8)]);
        assert_eq!(moe_candidates(48, 21, 5.0).last().unwrap().experts_gib, 4);
        assert_eq!(gibs(moe_candidates(48, 0, 28.7)), [(0, 0), (48, 0)], "no room for experts: the split alone");
        assert_eq!(Placement { vram: 48, ssd: 0, experts_gib: 8, threads: 0 }.flags(), "--vram 48 --ssd 0 --vram-experts 8");
    }

    #[test]
    fn a_moe_is_measured_up_to_the_largest_expert_budget_its_card_holds_at_a_long_context() {
        // The 30B's split held 1602 MiB on a 3090 with its first 512 positions of KV cache; a position
        // of f32 K and V across 48 layers of 4 heads of 128 is 0.1875 MiB.
        let kv = 0.1875;
        assert_eq!(top_expert_gib(24576.0, 1602.0, kv), 21, "a 24 GiB card");
        assert_eq!(top_expert_gib(12288.0, 1602.0, kv), 9, "a 12 GiB card");
        assert_eq!(top_expert_gib(6000.0, 1602.0, kv), 3, "a 6000 MiB VRAM budget");
        assert_eq!(top_expert_gib(1800.0, 1602.0, kv), 0, "no room for experts");
        // The top budget leaves room for FIT_CONTEXT positions, and one GiB more would not.
        let used = |gib: u32| 1602.0 + f64::from(gib) * 1024.0 + (FIT_CONTEXT - 512) as f64 * kv + FIT_MARGIN_MIB;
        assert!(used(21) <= 24576.0 && used(22) > 24576.0);
        assert_eq!(kv_mib_per_position(48, 4, 128, 4), kv);
    }

    #[test]
    fn the_vram_other_processes_hold_is_not_offered_to_experts() {
        let s = |index: u64, used: f64| CardSample { index, sm_mhz: 0.0, max_mhz: 0.0, reasons: 0, used_mib: used };
        // A display held 900 MiB before the probe and 850 after; during it the card read up to 2600
        // with the split's 1602, so the display held up to 998 then. Only the card the run uses counts.
        let others = others_peak_mib(&[900.0, 850.0], &[s(0, 1000.0), s(0, 2600.0), s(1, 9000.0)], 0, 1602.0);
        assert_eq!(others, 998.0);
        // A 12 GiB card holds 9 GiB of experts bare, and 8 beside that display.
        assert_eq!(top_expert_gib(12288.0, 1602.0, 0.1875), 9);
        assert_eq!(top_expert_gib(12288.0 - others, 1602.0, 0.1875), 8);
        // A card nothing else uses is offered whole.
        assert_eq!(others_peak_mib(&[0.0, 0.0], &[s(0, 1602.0)], 0, 1602.0), 0.0);
        // The card's memory in use is read off each sample.
        let p = parse_card_samples("0, 1695, 2100, 0x0000000000000000, 2600\n");
        assert_eq!(p[0].used_mib, 2600.0);
    }

    #[test]
    fn a_placement_mostly_on_the_cpu_is_also_measured_two_threads_either_side_of_the_default() {
        let dense = with_pool_neighbours(candidates(28), false, 12, 32);
        let twins: Vec<(usize, usize, usize)> = dense.iter().filter(|p| p.threads > 0).map(|p| (p.vram, p.ssd, p.threads)).collect();
        assert_eq!(twins, vec![(0, 0, 10), (0, 0, 14), (0, 7, 10), (0, 7, 14)], "the CPU reference and the SSD-only placement");
        assert_eq!(&dense[1..3], &[Placement { threads: 10, ..dense[0] }, Placement { threads: 14, ..dense[0] }], "each follows its default twin");
        let moe = with_pool_neighbours(moe_candidates(48, 21, 28.7), true, 12, 32);
        let twins: Vec<(usize, u32)> = moe.iter().filter(|p| p.threads > 0).map(|p| (p.vram, p.experts_gib)).collect();
        assert_eq!(twins, vec![(0, 0), (0, 0), (48, 0), (48, 0)], "the CPU reference and the split with no experts on the card");
        // Clamped to one thread and to the CPUs the process may use; a neighbour equal to the default is no twin.
        let small: Vec<usize> = with_pool_neighbours(candidates(28), false, 2, 3).iter().filter(|p| p.threads > 0).map(|p| p.threads).collect();
        assert_eq!(small, vec![1, 3, 1, 3]);
        assert_eq!(with_pool_neighbours(candidates(28), false, 1, 1), candidates(28), "one thread has no neighbours");
    }

    #[test]
    fn a_run_in_use_joins_its_row_and_the_winner_is_judged_again() {
        let dir = std::env::temp_dir().join(format!("lemur-learn-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("placement.json");
        let row = |layers: Vec<&str>, runs: [f64; 2], mib: f64| {
            json!({"layers": layers, "threads": null, "decode_tok_s": {"runs": runs}, "peak_vram_mib": mib,
                   "answer_matches_reference": true, "host": {"foreign_cpu_cores": 0.0}, "verdict": "ok"})
        };
        // Tune measured the CPU a little slower than one layer on the card, so the card won.
        let doc = |sha: &str| {
            json!({"lemur_sha": sha, "vram_budget_mib": null, "winner": 1, "fastest": 1,
                   "workload": {"prompt_tokens": 20, "decode_tokens": 128, "reps": 2},
                   "candidates": [row(vec!["ram", "ram"], [10.0, 10.0], 0.0), row(vec!["vram", "ram"], [10.5, 10.5], 400.0)]})
        };
        let cpu = Placement { vram: 0, ssd: 0, experts_gib: 0, threads: 0 };
        let trace = |rate: f64, prompt: usize| json!({"tokens": {"generated": 128, "decode_tokens_per_s": rate, "prompt": prompt}});
        std::fs::write(&path, doc(env!("LEMUR_SHA")).to_string()).unwrap();

        // In use the CPU decoded at 12: it reaches the card's slowest run and holds no VRAM, so it wins.
        assert_eq!(learn(&path, cpu, &trace(12.0, 20)), Ok(true));
        assert_eq!(learn(&path, cpu, &trace(11.0, 24)), Ok(true));
        let v: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(v["candidates"][0]["use_tok_s"]["runs"], json!([12.0, 11.0]), "each run joins the row it ran");
        assert_eq!(v["candidates"][0]["decode_tok_s"]["runs"], json!([10.0, 10.0]), "tune's own runs are kept as tune measured them");
        assert_eq!((v["winner"].clone(), v["candidates"][0]["verdict"].clone(), v["candidates"][1]["verdict"].clone()), (json!(0), json!("winner"), json!("ok")));

        // A placement the file has no row for, and a run that decoded nothing, teach it nothing.
        assert_eq!(learn(&path, Placement { vram: 2, ..cpu }, &trace(50.0, 20)), Ok(false));
        assert_eq!(learn(&path, cpu, &json!({"tokens": {"prompt": 20}})), Ok(false));
        // Nor does a trace with no prompt count: its context is unknown.
        assert_eq!(learn(&path, cpu, &json!({"tokens": {"generated": 128, "decode_tokens_per_s": 12.0}})), Ok(false));
        // A file another build measured is not this build's to judge: it is left byte for byte.
        let other = doc("0000000").to_string();
        std::fs::write(&path, &other).unwrap();
        assert_eq!(learn(&path, cpu, &trace(12.0, 20)), Ok(false));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), other);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_run_at_a_context_tune_did_not_measure_teaches_the_file_nothing() {
        let dir = std::env::temp_dir().join(format!("lemur-learn-ctx-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("placement.json");
        let row = |layers: Vec<&str>, runs: [f64; 2], mib: f64| {
            json!({"layers": layers, "threads": null, "decode_tok_s": {"runs": runs}, "peak_vram_mib": mib,
                   "answer_matches_reference": true, "host": {"foreign_cpu_cores": 0.0}, "verdict": "ok"})
        };
        // Tune measured 20 prompt tokens and 128 decoded; one layer on the card won by a little.
        let doc = json!({"lemur_sha": env!("LEMUR_SHA"), "vram_budget_mib": null, "winner": 1, "fastest": 1,
                         "workload": {"prompt_tokens": 20, "decode_tokens": 128, "reps": 2},
                         "candidates": [row(vec!["ram", "ram"], [10.0, 10.0], 0.0), row(vec!["vram", "ram"], [10.5, 10.5], 400.0)]})
        .to_string();
        std::fs::write(&path, &doc).unwrap();
        let card = Placement { vram: 1, ssd: 0, experts_gib: 0, threads: 0 };
        // The card decoding at 5 tok/s behind 2000 tokens of prompt is the context's cost, not the
        // placement's: counted, its floor would fall to 5 and hand the CPU the win.
        let long = json!({"tokens": {"generated": 128, "decode_tokens_per_s": 5.0, "prompt": 2000}});
        assert_eq!(learn(&path, card, &long), Ok(false), "a long-context run joined tune's short ones");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), doc, "the file changed for a run at another context");
        std::fs::remove_dir_all(&dir).unwrap();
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
            placement: Placement { vram, ssd: 0, experts_gib: 0, threads: 0 },
            ran: true,
            rates: vec![rate],
            first_token_s: 0.0,
            peak_vram_mib: mib,
            ssd_mib_per_token: 0.0,
            answer_matches_reference: same,
            gpus_used: vec![],
            first_run_tok_s: None,
            positions: vec![],
            foreign_cpu_cores: 0.0,
            card: CardState::default(),
            cpu_threads: None,
            named: true,
        }
    }

    #[test]
    fn only_keeps_the_named_placements_behind_the_cpu_reference() {
        let all = with_pool_neighbours(candidates(28), false, 10, 16);
        let names = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let (picked, reference_named) = only(all.clone(), &names(&["--vram 28 --ssd 0", "--vram 14 --ssd 0"])).unwrap();
        assert_eq!(picked.iter().map(|p| p.label()).collect::<Vec<_>>(), ["--vram 0 --ssd 0", "--vram 14 --ssd 0", "--vram 28 --ssd 0"]);
        assert!(!reference_named);
        let (picked, reference_named) = only(all.clone(), &names(&["--vram 0 --ssd 0 · 8 threads", "--vram 0 --ssd 0"])).unwrap();
        assert_eq!(picked.len(), 2, "a twin only when named: {picked:?}");
        assert!(reference_named);
        let e = only(all, &names(&["--vram 99 --ssd 0"])).unwrap_err();
        assert!(!e.contains('\n') && e.contains("\"--vram 99 --ssd 0\"") && e.contains("\"--vram 0 --ssd 7\"") && e.contains("\"--vram 0 --ssd 0 · 12 threads\""), "{e}");
    }

    #[test]
    fn an_unnamed_reference_is_measured_but_cannot_win() {
        let mut cpu = m(0, 50.0, 0.0, true);
        cpu.named = false;
        let (v, w) = verdicts(&[cpu, m(14, 10.0, 400.0, true), m(28, 12.0, 900.0, true)], f64::INFINITY, f64::INFINITY);
        assert_eq!(v, ["reference", "ok", "winner"]);
        assert_eq!(w, Some(2));
    }

    #[test]
    fn the_card_state_counts_only_a_busy_card() {
        // nvidia-smi's own lines, as a 3060 printed them at rest and a 3090 under a power cap.
        let s = parse_card_samples("0, 270, 2130, 0x0000000000000001\n1, 1695, 2100, 0x0000000000000004\nNo devices were found\n");
        assert_eq!(s.len(), 2, "the line that is not a sample is skipped");
        assert_eq!(s[1], CardSample { index: 1, sm_mhz: 1695.0, max_mhz: 2100.0, reasons: 0x4, used_mib: 0.0 });
        assert_eq!(reason_names(0x4 | 0x80), ["sw_power_cap", "hw_thermal_slowdown"]);
        let mut c = CardState::default();
        for x in s {
            c.add(x);
        }
        let j = c.json();
        assert_eq!(j["samples"], 2);
        assert_eq!(j["busy_samples"], 1);
        assert_eq!(j["sm_clock_mhz"]["min"], 1695.0, "an idle card's clock is not a throttled one");
        assert_eq!(j["throttle_reasons"], json!(["sw_power_cap"]));
        assert!(CardState::default().json()["sm_clock_mhz"].is_null());
    }

    #[test]
    fn each_scored_round_starts_one_candidate_later() {
        let n = 7;
        let order = |round| {
            let mut o: Vec<usize> = (0..n).collect();
            o.sort_by_key(|&i| slot(i, round, n));
            o
        };
        assert_eq!(order(0), [0, 1, 2, 3, 4, 5, 6], "the warm-up keeps the given order: the CPU reference first");
        assert_eq!(order(1), [1, 2, 3, 4, 5, 6, 0]);
        assert_eq!(order(2), [2, 3, 4, 5, 6, 0, 1]);
        // Over n scored rounds every candidate takes every slot once.
        for i in 0..n {
            let mut seen: Vec<usize> = (1..=n).map(|r| slot(i, r, n)).collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..n).collect::<Vec<_>>(), "candidate {i}");
        }
    }

    #[test]
    fn a_run_beside_other_work_is_disturbed_and_cannot_win() {
        // 47 s of machine busy time over a 10 s run whose own CPU was 22 s: others used 2.5 cores.
        assert!((foreign_cores(47.0, 22.0, 10.0) - 2.5).abs() < 1e-9);
        // Busy time below the run's own (counter granularity) is no other work, not negative work.
        assert_eq!(foreign_cores(9.9, 10.0, 10.0), 0.0);
        // A machine's own services at rest (1.04 measured) do not disturb a run; two busy loops do.
        let quiet = Measured { foreign_cpu_cores: 1.04, ..m(0, 44.0, 0.0, true) };
        let busy = Measured { foreign_cpu_cores: 2.5, ..m(28, 300.0, 600.0, true) };
        let (v, w) = verdicts(&[quiet, busy], f64::INFINITY, f64::INFINITY);
        assert_eq!(v, ["winner", "disturbed"]);
        assert_eq!(w, Some(0));
    }

    #[test]
    fn the_winner_is_the_fastest_that_fits_and_answers_right() {
        let ms = [m(0, 44.0, 0.0, true), m(14, 90.0, 600.0, true), m(21, 300.0, 650.0, false), m(28, 256.0, 930.0, true)];
        let (v, w) = verdicts(&ms, 700.0, f64::INFINITY);
        assert_eq!(v, ["ok", "winner", "wrong_answer", "over_budget"]);
        assert_eq!(w, Some(1));
        let (_, w) = verdicts(&ms, f64::INFINITY, f64::INFINITY);
        assert_eq!(w, Some(3));
        let mut failed = m(7, 999.0, 0.0, true);
        failed.ran = false;
        assert_eq!(verdicts(&[failed], 700.0, f64::INFINITY), (vec!["failed"], None));
    }

    #[test]
    fn a_placement_reading_more_of_the_ssd_per_token_than_the_budget_cannot_win() {
        let reads = |p: Measured, mib: f64| Measured { ssd_mib_per_token: mib, ..p };
        // The fastest reads 40 MiB of every token from the SSD; under a 10 MiB budget the next wins.
        let ms = [m(0, 44.0, 0.0, true), reads(m(14, 90.0, 600.0, true), 4.0), reads(m(21, 120.0, 650.0, true), 40.0)];
        let (v, w) = verdicts(&ms, f64::INFINITY, 10.0);
        assert_eq!(v, ["ok", "winner", "over_ssd_budget"]);
        assert_eq!(w, Some(1));
        // A read exactly at the budget is within it, and with no budget the fastest wins again.
        assert_eq!(verdicts(&ms, f64::INFINITY, 40.0).1, Some(2));
        assert_eq!(verdicts(&ms, f64::INFINITY, f64::INFINITY).1, Some(2));
    }

    /// Runs of the 30B on a 3090 with 8, 12 and 16 GiB of experts, as tune measured them.
    #[test]
    fn the_winner_is_the_smallest_whose_runs_reach_the_fastest() {
        let at = |gib: u32, runs: &[f64], mib: f64| Measured {
            placement: Placement { vram: 48, ssd: 0, experts_gib: gib, threads: 0 },
            rates: runs.to_vec(),
            ..m(48, 0.0, mib, true)
        };
        let ms = [
            at(8, &[31.52, 33.09, 32.60], 9762.0),
            at(12, &[37.94, 37.76, 38.42], 13858.0),
            at(16, &[38.27, 39.21, 38.57], 17954.0),
        ];
        // 16 GiB has the fastest median, but 12 GiB's best run reaches 16's slowest: they are one
        // speed, and 12 holds 4096 MiB less. 8 GiB is slower in every run.
        let (v, w) = verdicts(&ms, f64::INFINITY, f64::INFINITY);
        assert_eq!(w, Some(1));
        assert_eq!(v, ["ok", "winner", "ok"]);
        assert_eq!(fastest(&ms, &v), Some(2));
        // With one run each, nothing reaches the fastest but itself.
        let single = [at(12, &[38.42], 13858.0), at(16, &[38.57], 17954.0)];
        assert_eq!(verdicts(&single, f64::INFINITY, f64::INFINITY).1, Some(1));
    }

    #[test]
    fn median_of_even_and_odd() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
        assert_eq!(median(&[]), 0.0);
    }
}
