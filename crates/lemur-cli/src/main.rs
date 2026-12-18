//! `lemur` — run a model, and with `--trace`, have lemur-trace witness the run.

use clap::{Parser, Subcommand};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

mod tune;

/// Exit codes are the contract — docs/SHAPES/CLI.md.
const EXIT_NO_MODEL: u8 = 3;
const EXIT_BAD_MODEL: u8 = 4;
const EXIT_RUN_FAILED: u8 = 5;
const EXIT_TRACE_FAILED: u8 = 6;
const EXIT_NO_VRAM: u8 = 7;
const EXIT_BAD_PLACEMENT: u8 = 8;
/// The prompt and the answer it may grow do not fit the context asked for, or the model's.
const EXIT_TOO_LONG: u8 = 9;
/// --kv-load names a file that cannot give this run its answer: not a saved cache, damaged, or
/// saved under another build, model, level, placement or setting.
const EXIT_CACHE_REFUSED: u8 = 10;

#[derive(Parser)]
#[command(name = "lemur", version, about = "An LLM runtime that places every tensor on purpose")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

/// How far --warp-speed trades the default's exact text for speed: a level from 1 to 10.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WarpSpeed(u8);

#[cfg(test)]
impl WarpSpeed {
    /// The prompt's matrices in int8, one scale per weight row and per token.
    const INT8: WarpSpeed = WarpSpeed(1);
}

/// The levels built so far, the library's; the rest of 1 to 10 are refused until they are.
use lemur::{warp_is_built, ExpertsQ4h, StaticScales, WarpHeld, WarpProj, HELD_GEARS, WARP_BUILT, WARP_HELD};

/// The run's timing line: ready to first token in seconds to the microsecond, since a small
/// model's first token comes a few milliseconds after READY, and the decode rate.
fn timing_line(first: std::time::Duration, decode: &str) -> String {
    format!("lemur: timing — ready → first token {:.6} s, decode {decode}", first.as_secs_f64())
}

/// Where warp took, and the gears its prompt runs there, for [`warp_on_line`]: on a card, from how
/// many prompt tokens the prompt attends in int8 (`lemur::Model::warp_int8_attn_from`); with every
/// layer on the CPU, whether the prompt takes G10's int8 rows and int8 attention scores.
#[derive(Debug, Clone, Copy)]
enum WarpAt {
    /// `stored_from`: from how many tokens the prompt reads stored int8 keys (`lemur::Model::warp_stored_keys_from`).
    /// `sparse_from`: from how many tokens it reads far blocks a page at a time (`lemur::Model::warp_sparse_prompt_from`).
    Card { int8_attn_from: Option<usize>, stored_from: Option<usize>, sparse_from: Option<usize> },
    Cpu { rows: bool, int8_scores: bool },
}

/// The run's line saying warp took at `level`, naming only the gears that run where it took.
fn warp_on_line(level: u8, at: WarpAt) -> String {
    let gears = match at {
        WarpAt::Card { int8_attn_from, stored_from, sparse_from } => {
            let attn = match int8_attn_from {
                None => String::new(),
                Some(0) => ", and every prompt attends in int8 over an f16 cache".into(),
                Some(n) => format!(", and a prompt of {n} tokens or more attends in int8 over an f16 cache"),
            };
            // usize::MAX is the planar length of a card whose f16 cache fits: no prompt is that long.
            let stored = match stored_from {
                None => String::new(),
                Some(usize::MAX) => ", and int8 scoring from stored keys (WB10) is off, the f16 cache fitting this card".into(),
                Some(0) => ", and every prompt scores in int8 from keys stored once with its P·V in f16 at every level (WB10)".into(),
                Some(n) => format!(", and a prompt of {n} tokens or more scores in int8 from keys stored once with its P·V in f16 at every level (WB10)"),
            };
            let sparse = match sparse_from {
                None => String::new(),
                Some(usize::MAX) => ", and reading far blocks a page at a time (WB11) is off, the f16 cache fitting this card".into(),
                Some(0) => ", and from level 6 every prompt reads far blocks a page of 16 at a time where a sample of its rows puts little mass (WB11)".into(),
                Some(n) => format!(", and from level 6 a prompt of {n} tokens or more reads far blocks a page of 16 at a time where a sample of its rows puts little mass (WB11)"),
            };
            format!("on the card, the prompt multiplies int8 per row and per token{attn}{stored}{sparse}, and prompt and decode take the card's fast exp, reciprocal root and divide in the norms, swiglu and attention")
        }
        WarpAt::Cpu { rows, int8_scores } => {
            let rows = if rows { ", int8 rows" } else { "" };
            let scores = if int8_scores { ", and int8 attention scores" } else { "" };
            format!("on the CPU, the prompt takes a cheaper softmax{rows}{scores}")
        }
    };
    format!("lemur: --warp-speed is on, level {level}: cheaper arithmetic ({gears}), and the text can differ from the default's")
}

/// The run's line, from warp level 3, on the prompt length its long-document gears engage at.
fn planar_from_line(from: usize) -> String {
    match from {
        usize::MAX => "lemur: --warp-speed: the f16 cache fits this card beside every layer and the experts, so decode reads it and no planar int8 cache is written (--warp-planar-from N asks for one)".into(),
        0 => "lemur: --warp-speed: the f16 cache and an expert GiB do not fit this card together, so the prompt's cache is rewritten as planar int8 once it is read (--warp-planar-from)".into(),
        _ => format!("lemur: --warp-speed: a prompt of {from} tokens or more decodes from a planar int8 cache, written once after the prompt (--warp-planar-from)"),
    }
}

/// The run's lines once a prompt's cache went planar: what it holds in place of what, and, when
/// `audit` (LEMUR_WARP_AUDIT), the figures the sense rail reads.
fn planar_ran_lines(m: &lemur::planar::Made, audit: bool) -> Vec<String> {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let mut out = vec![format!(
        "lemur: --warp-speed: planar int8 cache ran: {} positions of {} layers in {:.3} GiB in place of {:.3} GiB, clip rate {:.1e}",
        m.positions, m.layers, gib(m.bytes), gib(m.replaced), m.clip_rate()
    )];
    use lemur::planar::Resident;
    let mib = |b: u64| b >> 20;
    let resident = m.resident.map(|r| match r {
        Resident::All { margin } => ("all", mib(margin), format!("ran: every 4-bit expert is admitted beside both planes of the cache, {} MiB over", mib(margin))),
        Resident::HighPlane { margin } => (
            "high_plane",
            mib(margin),
            format!("ran: the cache's low planes were freed to admit every 4-bit expert, {} MiB over; decode reads the high planes alone, which is level 8's loss", mib(margin)),
        ),
        Resident::Short { experts } => (
            "short",
            mib(experts),
            format!("did not fit: {} MiB more of 4-bit experts are admitted beside both planes of the cache, and the rest stay on the CPU", mib(experts)),
        ),
    });
    if let Some((_, _, said)) = &resident {
        out.push(format!("lemur: --warp-speed: resident long-document mode {said}"));
    }
    if audit {
        out.push(format!("lemur: warp audit: gear=wb04 clip_rate={:e} values={} hash={:016x}", m.clip_rate(), m.values, m.hash));
        if let Some((mode, mib, _)) = &resident {
            out.push(format!("lemur: warp audit: gear=wb05 mode={mode} mib={mib}"));
        }
    }
    out
}

/// Says what the long-document gears did to the prompt just read, if any ran.
fn planar_report(model: &lemur::Model) {
    let audit = std::env::var_os("LEMUR_WARP_AUDIT").is_some();
    if let Some(no) = model.stored_keys_refused() {
        eprintln!("{}", no.line());
    }
    if let Some(k) = model.stored_keys_ran() {
        eprintln!("{}", k.line());
        if let Some(line) = k.sparse_line() {
            eprintln!("{line}");
        }
        if audit {
            eprintln!("{}", k.audit_line());
            if let Some(line) = k.sparse_audit_line() {
                eprintln!("{line}");
            }
        }
    }
    if let Some(m) = model.planar_ran() {
        for line in planar_ran_lines(&m, audit) {
            eprintln!("{line}");
        }
    }
    if let Some(r) = model.planar_read_ran() {
        eprintln!("{}", r.line());
        if audit {
            r.audit_lines().iter().for_each(|l| eprintln!("{l}"));
        }
    }
}

/// The run's line on level 8's projections when --warp-q4h does not ask for the sidecar's 4-bit rows:
/// held where the sidecar holds proj.q4h (`present`), else absent.
fn proj_off_line(level: u8, present: bool) -> String {
    if present {
        format!("lemur: --warp-speed={level}: the projections stay level 7's int8: the sidecar's 4-bit projections (proj.q4h), which make some answers loop, are off unless --warp-q4h; the experts' 4-bit rows and top-k routing are as the level has them")
    } else {
        format!("lemur: --warp-speed={level}: the projections stay level 7's int8 (no proj.q4h in the .warp sidecar)")
    }
}

/// The run's line on level 10's experts when --warp-q4h-experts does not ask for the sidecar's
/// rotated rows: held where the sidecar holds expert.q4h (`present`), else absent.
fn experts_off_line(level: u8, present: bool) -> String {
    if present {
        format!("lemur: --warp-speed={level}: the experts stay as level 9's: their rotated 4-bit rows (expert.q4h), not yet checked for looping answers, are off unless --warp-q4h-experts")
    } else {
        format!("lemur: --warp-speed={level}: the experts stay as level 9's (no expert.q4h in the .warp sidecar)")
    }
}

/// Whether a held gear is asked for: its flag, or its environment twin (`HELD_GEARS`) at 1.
fn gear_on(flag: bool, section: &str, env: &impl Fn(&str) -> Option<String>) -> bool {
    let twin = HELD_GEARS.iter().find(|g| g.section == section).map(|g| g.env);
    flag || twin.and_then(env).is_some_and(|v| v == "1")
}

/// How level 8 and up take the rotated projections: the flags, or their environment twins as `env`
/// reads them.
fn warp_proj(a: &RunArgs, env: impl Fn(&str) -> Option<String>) -> WarpProj {
    if a.warp_a16 || env("LEMUR_WARP_A16").is_some_and(|v| v == "1") {
        WarpProj::A16
    } else if gear_on(a.warp_q4h, lemur::q4h::SECTION, &env) {
        WarpProj::W4A4
    } else {
        WarpProj::Off
    }
}

/// Whether level 7 and up take TEAL's thresholds: --warp-teal, or its environment twin.
fn warp_teal(a: &RunArgs, env: impl Fn(&str) -> Option<String>) -> bool {
    gear_on(a.warp_teal, lemur::teal::SECTION, &env)
}

/// Whether level 4 and up round the prompt at the sidecar's static act.clip scales: --warp-clip, or
/// its environment twin.
fn warp_clip(a: &RunArgs, env: impl Fn(&str) -> Option<String>) -> bool {
    gear_on(a.warp_clip, lemur::clip::SECTION, &env)
}

/// Whether level 10 takes a MoE model's rotated 4-bit experts: --warp-q4h-experts, or its twin.
fn warp_q4h_experts(a: &RunArgs, env: impl Fn(&str) -> Option<String>) -> bool {
    gear_on(a.warp_q4h_experts, lemur::q4h::EXPERT_SECTION, &env)
}

/// Whether every warp prompt attends in int8: --warp-int8-attn, or LEMUR_WARP_INT8_ATTN=1.
fn warp_int8_attn(a: &RunArgs, env: impl Fn(&str) -> Option<String>) -> bool {
    a.warp_int8_attn || env("LEMUR_WARP_INT8_ATTN").is_some_and(|v| v == "1")
}

/// Whether a run drafts tokens and verifies them in one pass: with --speculate or --draft-model, and
/// never with --no-speculate. Off by default because on the 30B it decodes at half the speed of one
/// token at a time. A verify of k rows leaves the bits k one-row steps leave, so a drafted run's text
/// is the default's (`a_speculated_strict_decode_leaves_the_bits_of_one_token_at_a_time`).
fn speculates(a: &RunArgs) -> bool {
    (a.speculate || a.draft_model.is_some()) && !a.no_speculate
}

/// Each warp level's name, level 1 first (docs/WARP_GEARBOX.md §5): `--warp-speed=int4` is level 5.
/// What each warp level from 3 adds, level 3 first: `warp_help` says the built ones.
const WARP_ADDS: [&str; 8] = [
    "adds int8 attention scores",
    "runs each MoE token through 3/4 of its experts (6 of 8)",
    "runs the card's experts in 4 bits from the model's .warp sidecar, which it builds once if missing",
    "takes the softmax's exponentials in integers (base 2), on the card and the CPU alike",
    "prunes: a MoE model routes among the experts its sidecar's keep-lists keep, and with --warp-teal decode skips the inputs under the sidecar's thresholds",
    "routes each MoE token through 4 of its experts; with --warp-q4h it also reads the prompt and decodes q, k, v, o, gate and up as rotated 4-bit rows from the sidecar, which make some answers loop",
    "weighs the attention's values in int8 by its probabilities in u8",
    "is every gear at once, the held gears still off unless asked",
];

/// --warp-speed's help: the switch, its names, and what each level built so far adds.
fn warp_help() -> String {
    let adds: Vec<String> = (3..=WARP_BUILT).map(|l| format!("level {l} {}", WARP_ADDS[l as usize - 3])).collect();
    let held: Vec<String> = WARP_HELD.iter().filter(|h| warp_is_built(h.level)).map(|h| format!("{} ({})", h.level, h.tag)).collect();
    let held = if held.is_empty() { String::new() } else { format!("; held: {}", held.join(", ")) };
    let gears: Vec<String> = HELD_GEARS.iter().map(|g| format!("{} ({}: {})", g.section, g.flag, g.why)).collect();
    format!(
        "Read the prompt faster on the card, AND CHANGE THE TEXT: a model wholly in VRAM, on a card with int8 tensor \
         cores, multiplies the prompt's matrices in int8 with one scale per weight row and one per token, instead of the \
         exact default's scale per 32 values. The answer can differ from the default's and from the CPU's. Off by \
         default. Elsewhere it says so and does nothing. About 0.45 GB more VRAM on Qwen3-0.6B. LEVEL is 1 to 10, after \
         = or a space, or its name: {}. Bare is level 1. Built so far: 1 to {WARP_BUILT}{held}. Each level adds to the one \
         below: {}. Held gears, off at every level unless asked: {}. --warp and --fast-prompt are the same switch.",
        WARP_NAMES.join(" "),
        adds.join("; "),
        gears.join("; ")
    )
}

const WARP_NAMES: [&str; 10] =["int8", "int8-cpu", "int8-attn", "route6", "int4", "intexp", "prune", "route4", "int8-pv", "max"];

/// `LEMUR_WARP_HELD=1` lets a held level run: for measuring a fix, and not in the help.
const WARP_HELD_ENV: &str = "LEMUR_WARP_HELD";

fn warp_level(s: &str) -> Result<WarpSpeed, String> {
    warp_level_in(s, std::env::var_os(WARP_HELD_ENV).is_some_and(|v| v == "1"), &WARP_HELD)
}

/// The one line a held level that runs anyway prints first.
fn held_line(w: WarpSpeed) -> Option<String> {
    held_line_in(w, &WARP_HELD)
}

/// `held_line` against the held levels `held`.
fn held_line_in(w: WarpSpeed, held: &[WarpHeld]) -> Option<String> {
    held.iter().find(|h| h.level == w.0).map(|h| format!("lemur: warp level {} is held, because {}; it runs because {WARP_HELD_ENV}=1", h.level, h.why))
}

/// A warp level from its number or name, against the held levels `held`: a held one is refused
/// unless `held_ok`.
fn warp_level_in(s: &str, held_ok: bool, held: &[WarpHeld]) -> Result<WarpSpeed, String> {
    let named = WARP_NAMES.iter().position(|n| *n == s).map(|i| i as i64 + 1);
    match named.map_or_else(|| s.parse::<i64>(), Ok) {
        Ok(n @ 1..=10) if warp_is_built(n as u8) => match held.iter().find(|h| h.level == n as u8) {
            Some(h) if !held_ok => Err(format!("--warp-speed={n} is held: {}. The highest level available is {}.", h.why, h.instead)),
            _ => Ok(WarpSpeed(n as u8)),
        },
        Ok(n @ 1..=10) => Err(format!("warp level {n} is not built yet; the highest built is {WARP_BUILT}")),
        _ => Err(format!("{s} is not a warp level: a level is 1 to 10, or its name: {}", WARP_NAMES.join(", "))),
    }
}

/// The command line, with `--warp-speed N` (or its aliases) read as `--warp-speed=N` when N is a bare
/// number, so the level may follow after a space and a space never takes anything else.
fn parse_cli(argv: impl Iterator<Item = String>) -> Result<Cli, clap::Error> {
    let mut out: Vec<String> = Vec::new();
    let mut argv = argv.peekable();
    while let Some(a) = argv.next() {
        let warp = matches!(a.as_str(), "--warp-speed" | "--warp" | "--fast-prompt");
        match argv.peek() {
            Some(n) if warp && !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()) => {
                let n = argv.next().expect("peeked");
                out.push(format!("{a}={n}"));
            }
            _ => out.push(a),
        }
    }
    Cli::try_parse_from(out)
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate an answer from a model.
    Run(RunArgs),
    /// Measure placements of a model on this machine and save the fastest that fits.
    Tune(TuneArgs),
    /// How likely a model finds a text after a prompt, token by token: one JSON object on stdout,
    /// each position's token, log-probability and greedy pick, and the text's perplexity.
    Score(ScoreArgs),
    /// Write the model's `.warp` sidecar ahead of time: the data `--warp-speed`'s gears derive from
    /// the weights once (4-bit experts and the like), beside the model as <model>.warp.
    WarpPack(WarpPackArgs),
    /// Answer several prompts with one loaded model: each stdin line is a prompt, answered as it
    /// arrives with one JSON line on stdout, {"prompt": …, "answer": …}, or {"prompt": …, "error": …}
    /// when it does not fit the context. Takes `run`'s flags but --prompt, and sizes the context from
    /// them; each answer is the one `lemur run` gives its prompt alone.
    Chat(ChatArgs),
    /// The attention census of a document (WB03): read a LEMUR_DUMP_ATTN dump on the CPU and write,
    /// as one JSON object on stdout, per layer how much of the document holds the weight, how well
    /// each page ranker finds it and what a page mean costs; and on stderr each kill line of
    /// docs/part-b/design-warp.md, fired or not, one a line.
    Census(CensusArgs),
    /// Fit the model's K scales from a dump of the calibration text (`LEMUR_DUMP_ATTN`) and write
    /// them beside the model as <model>.kscales, for warp's long prompts to round keys as they go.
    FitKscales(FitKscalesArgs),
}

#[derive(clap::Args)]
struct CensusArgs {
    /// The directory a run wrote with LEMUR_DUMP_ATTN set.
    #[arg(long)]
    dump: PathBuf,
    /// Read every Nth layer (1: all of them).
    #[arg(long, default_value_t = 1)]
    layer_step: usize,
    /// The last rows of each query tile read as queries; the last tile's are the document's end.
    #[arg(long)]
    rows: Option<usize>,
}

/// `lemur census`: the census of a dump, each layer said on stderr as it ends.
fn census_cmd(a: &CensusArgs) -> ExitCode {
    let opts = match lemur::census::Dump::open(&a.dump) {
        Ok(d) => {
            let mut o = lemur::census::Opts::for_dump(&d);
            o.layer_step = a.layer_step.max(1);
            if let Some(r) = a.rows {
                o.rows = r.max(1);
            }
            o
        }
        Err(e) => {
            eprintln!("lemur: census {}: {e}", a.dump.display());
            return ExitCode::from(EXIT_RUN_FAILED);
        }
    };
    let t = std::time::Instant::now();
    let v = match lemur::census::census(&a.dump, Some(opts), |l| eprintln!("lemur: census: layer {} read, {:.0} s", l.layer, t.elapsed().as_secs_f64())) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("lemur: census {}: {e}", a.dump.display());
            return ExitCode::from(EXIT_RUN_FAILED);
        }
    };
    for k in v["kill_lines"].as_array().into_iter().flatten() {
        let fired = if k["fired"].as_bool() == Some(true) { "FIRED" } else { "holds" };
        eprintln!("lemur: census: {} {fired} — {} {}", k["item"].as_str().unwrap_or("?"), k["line"].as_str().unwrap_or("?"), k["value"]);
    }
    println!("{v}");
    ExitCode::SUCCESS
}

#[derive(clap::Args)]
struct FitKscalesArgs {
    /// A .gguf path, or a name looked up in $LEMUR_MODELS (e.g. qwen3-0.6b).
    #[arg(long)]
    model: String,
    /// The dump of the calibration text, as LEMUR_DUMP_ATTN wrote it.
    #[arg(long)]
    dump: PathBuf,
    /// A dump of another document: each layer's clip rate under the fitted scales is reported.
    #[arg(long)]
    against: Option<PathBuf>,
    /// Fit to Hadamard-rotated keys (the rotation sub-gear).
    #[arg(long)]
    rotate: bool,
    /// Where to write the sidecar. Default: <model>.kscales beside the model.
    #[arg(long)]
    out: Option<PathBuf>,
}

fn fit_kscales_cmd(a: &FitKscalesArgs) -> ExitCode {
    let path = match resolve(&a.model) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("lemur: {e}");
            return ExitCode::from(EXIT_NO_MODEL);
        }
    };
    let model = match lemur::Model::open(&path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("lemur: {e}");
            return ExitCode::from(EXIT_BAD_MODEL);
        }
    };
    let fp = model.fingerprint();
    let name = format!("{}:{:016x}", fp.bytes, fp.hash);
    let fitted = lemur::census::Dump::open(&a.dump).and_then(|d| lemur::kscales::fit_dump(&d, &name, a.rotate).map(|s| (d.positions, s)));
    let (positions, (side, worst)) = match fitted {
        Ok(f) => f,
        Err(e) => {
            eprintln!("lemur: {e}");
            return ExitCode::from(EXIT_RUN_FAILED);
        }
    };
    let out = a.out.clone().unwrap_or_else(|| path.with_extension("kscales"));
    if let Err(e) = side.write(&out) {
        eprintln!("lemur: {e}");
        return ExitCode::from(EXIT_RUN_FAILED);
    }
    eprintln!("lemur: k scales of {} layers fitted on {positions} positions, written to {}", side.layers.len(), out.display());
    if let Some(w) = worst.iter().max_by(|a, b| a.spread.total_cmp(&b.spread)) {
        eprintln!("lemur: k scales most drifting channel: layer {} kv head {} channel {}, its peak moving {:.2}x along the calibration text", w.layer, w.head, w.channel, w.spread);
    }
    if let Some(other) = &a.against {
        let rates = match lemur::census::Dump::open(other).and_then(|d| side.clip_rates(&d).map(|r| (d.positions, r))) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("lemur: --against: {e}");
                return ExitCode::from(EXIT_RUN_FAILED);
            }
        };
        let (n, rates) = rates;
        for (li, r) in rates.iter().enumerate() {
            eprintln!("lemur: k scales layer {li}: clip rate {r:.2e} on {n} positions");
        }
        let (worst, r) = rates.iter().enumerate().fold((0, 0.0f64), |w, (li, &r)| if r > w.1 { (li, r) } else { w });
        let bar = if r <= 1e-4 { "within" } else { "OVER" };
        eprintln!("lemur: k scales worst clip rate {r:.2e} at layer {worst}, {bar} WB04's 1e-4");
    }
    ExitCode::SUCCESS
}

#[derive(clap::Args)]
struct ChatArgs {
    /// `lemur run`'s flags, but --prompt and --prompt-file.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true, value_name = "RUN FLAGS")]
    run: Vec<String>,
}

#[derive(clap::Args)]
struct WarpPackArgs {
    /// A .gguf path, or a name looked up in $LEMUR_MODELS (e.g. qwen3-0.6b).
    #[arg(long)]
    model: String,
    /// Where to write the sidecar. Default: <model>.warp beside the model, where runs look for it.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Read the sidecar back after writing it and check every section against its hash.
    #[arg(long)]
    verify: bool,
    /// A text file whose tokens fit the sections calibrated on the model's own activations (the
    /// experts' LDA correction). Without it those sections are skipped. Keep it apart from the texts
    /// any rail scores.
    #[arg(long, value_name = "FILE")]
    calib: Option<PathBuf>,
    /// Projections to keep at int8 in the rotated 4-bit section (proj.q4h), by name, comma-separated:
    /// q, k, v, o, gate, up, down. A run at level 8 and up reads those as the model's own int8 rows.
    #[arg(long, value_name = "MATRICES", value_delimiter = ',')]
    int8: Vec<String>,
    /// Leave this section out of the sidecar (repeatable), e.g. proj.q4h: a sidecar lacking one
    /// gear's data, to tell which gear a change in the text comes from.
    #[arg(long, value_name = "SECTION")]
    leave_out: Vec<String>,
}

#[derive(clap::Args)]
struct ScoreArgs {
    #[command(flatten)]
    run: RunArgs,
    /// The text to score: it follows the prompt (in the chat template unless --raw) the way an
    /// answer does, fed one token at a time as decoding feeds its own. Stands in for --max-tokens.
    #[arg(long, value_name = "PATH")]
    text_file: PathBuf,
    /// Add to each position its N likeliest tokens, most likely first, as {"token", "text",
    /// "logprob"}, and the entropy of its whole distribution in nats. Without it the JSON is as before.
    #[arg(long, value_name = "N")]
    top_k: Option<usize>,
}

#[derive(clap::Args)]
struct TuneArgs {
    /// A .gguf path, or a name looked up in $LEMUR_MODELS (e.g. qwen3-0.6b).
    #[arg(long)]
    model: String,
    /// The most VRAM, in MiB by NVML's account, a placement may hold. Default: no limit.
    #[arg(long, value_name = "MIB")]
    vram_budget: Option<f64>,
    /// The most a placement may read from the SSD for each token it decodes, in MiB, as tune
    /// measures it: a placement past it is "over_ssd_budget" and cannot win. For a laptop on
    /// battery, or an SSD whose wear matters. Default: no limit.
    #[arg(long, value_name = "MIB")]
    ssd_budget: Option<f64>,
    /// Tokens decoded per measurement (end-of-turn is ignored, so exactly this many).
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,
    /// Scored measurements per placement, after one unscored warm-up each; the median decode rate
    /// ranks them. Each round measures the placements in an order rotated by one.
    #[arg(long, default_value_t = 3)]
    reps: usize,
    /// The prompt every placement answers.
    #[arg(long, default_value = "Explain how a CPU cache works.")]
    prompt: String,
    /// Where to write the placement file. Default: <model>.placement.json beside the model.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Measure only this placement, named as tune's table prints it (e.g. "--vram 14 --ssd 0");
    /// give it once per placement. The CPU reference is always measured, to check every answer
    /// against, and wins only if named. Default: every placement.
    #[arg(long, value_name = "PLACEMENT", allow_hyphen_values = true)]
    only: Vec<String>,
}

#[derive(clap::Args, Clone)]
struct RunArgs {
    /// A .gguf path, or a name looked up in $LEMUR_MODELS (e.g. qwen3-0.6b).
    #[arg(long)]
    model: String,
    /// The user's message; wrapped in the model's chat template unless --raw.
    #[arg(long, required_unless_present = "prompt_file", conflicts_with = "prompt_file")]
    prompt: Option<String>,
    /// Read the user's message from this file instead: for a prompt too long for a command line,
    /// where Linux caps one argument at 128 KiB.
    #[arg(long, value_name = "PATH")]
    prompt_file: Option<PathBuf>,
    #[arg(long, default_value_t = 256)]
    max_tokens: usize,
    /// The most tokens this run may hold: the prompt plus --max-tokens. Checked before the model
    /// runs; past it, or past 131 072, the run is refused in one line with exit code 9. Default:
    /// what the prompt and answer need. A run past the GGUF's context_length (40 960 for Qwen3)
    /// uses YaRN rope scaling, factor 4 over 32 768, as Qwen publishes for Qwen3-30B-A3B; the
    /// Qwen3-0.6B card documents none, so a 0.6B run that long matches llama.cpp's YaRN but is
    /// not vouched for by Qwen. A run that fits the native context is unchanged.
    #[arg(long, value_name = "TOKENS")]
    ctx: Option<usize>,
    /// Put the first N layers' weights in VRAM (all of them also moves the output head). 0 = CPU only.
    /// With neither --vram nor --ssd, the placement comes from the placement file, if there is one.
    #[arg(long, value_name = "N")]
    vram: Option<usize>,
    /// With a MoE model in VRAM, copy experts to VRAM as tokens first choose them, up to this many GiB.
    /// Default: the placement file's budget, when the placement comes from one; with --vram putting
    /// every layer on the card, the whole GiB the card has left beside them and the KV cache; else 0.
    #[arg(long, value_name = "GIB")]
    vram_experts: Option<f64>,
    /// Put the output norm and head in VRAM as well, whatever --vram is (every layer implies it).
    #[arg(long)]
    vram_head: bool,
    /// With --vram-experts, where the experts' use counts are read before the run and saved after it:
    /// a file, or `none` to keep none. Default: <model>.experts.json beside the model.
    #[arg(long, value_name = "PATH|none")]
    experts_file: Option<String>,
    /// With --vram-experts, pin every expert in RAM at load, split for the card, so a prompt's copies
    /// are DMA alone: a sooner first token from ready, for ~29 GiB of RAM on the 30B that cannot be
    /// swapped and seconds of load. For a process that reads many prompts; off by default.
    #[arg(long)]
    pin_experts: bool,
    /// Leave the last N layers' weights on the SSD: released from RAM after every token. 0 = none.
    #[arg(long, value_name = "N")]
    ssd: Option<usize>,
    /// Run at the winner of this placement file (written by `lemur tune`).
    /// Default: <model>.placement.json beside the model, when it exists.
    #[arg(long, conflicts_with_all = ["vram", "ssd"])]
    placement: Option<PathBuf>,
    /// Feed the prompt as-is, without the chat template.
    #[arg(long)]
    raw: bool,
    /// Keep generating through end-of-turn tokens: exactly --max-tokens come out. For measuring long runs.
    #[arg(long)]
    ignore_eos: bool,
    /// Store the attention cache in f32, the reference, instead of the default f16, on the CPU and
    /// on the card: twice the memory per token of context, and slower long answers. The default's
    /// output may differ from f32's (on one story prompt it first differed at the 133rd token);
    /// it is held to the same text on a fixed prompt, and to finding every needle.
    #[arg(long)]
    kv_f32: bool,
    /// After reading the prompt, write its attention cache, its tokens and the token it picked next
    /// to this file (2 bytes a value with the default cache: 11 GiB for 121,700 tokens on the 30B),
    /// so a later run can start from it with --kv-load.
    #[arg(long, value_name = "PATH")]
    kv_save: Option<PathBuf>,
    /// Start from a cache --kv-save wrote: the positions the prompt shares with the saved one are
    /// taken from the file and only the rest is read, with the answer a run reading all of it gives.
    /// Refused in one line if the file was saved under another model, build, warp level, cache type
    /// or placement.
    #[arg(long, value_name = "PATH")]
    kv_load: Option<PathBuf>,
    /// Draft and verify: with the whole model on the card, each step drafts the tokens that followed
    /// the answer's last few where they occurred before and verifies them in one pass, keeping what
    /// that pass picks, which is what one token at a time picks: the text is the same either way, and
    /// only the speed differs. Off by default: on the 30B it is the slower of the two.
    #[arg(long)]
    speculate: bool,
    /// Decode one token at a time, which is the default: no drafts, even with --speculate or
    /// --draft-model.
    #[arg(long)]
    no_speculate: bool,
    /// Draft with a smaller model of the same family, held wholly in VRAM, instead of by lookup: it
    /// proposes what it would say and this model keeps what its verify pass would say too. For
    /// example --draft-model qwen3-0.6b beside a Qwen3-30B.
    #[arg(long, value_name = "MODEL")]
    draft_model: Option<String>,
    /// `warp_help`: written from WARP_BUILT, so the levels it describes are the levels that run.
    #[arg(long = "warp-speed", value_name = "LEVEL", aliases = ["warp", "fast-prompt"], num_args = 0..=1, require_equals = true, default_missing_value = "int8", value_parser = warp_level, help = warp_help())]
    warp_speed: Option<WarpSpeed>,
    /// From --warp-speed=8: the rotated 4-bit projections read the prompt one f32 token at a time,
    /// as decode does (W4A16), instead of against 4-bit tokens; down and the experts stay int8.
    /// Slower prompts. LEMUR_WARP_A16=1 is the same.
    #[arg(long = "warp-a16")]
    warp_a16: bool,
    /// From --warp-speed=8: take the sidecar's rotated 4-bit projections (proj.q4h), which make some
    /// answers loop and are off by default; off, they stay level 7's int8. LEMUR_WARP_Q4H=1 is the same.
    #[arg(long = "warp-q4h")]
    warp_q4h: bool,
    /// From --warp-speed=7: CPU decode on a dense model takes the sidecar's TEAL thresholds
    /// (act.teal), which make some answers loop and are off by default. LEMUR_WARP_TEAL=1 is the same.
    #[arg(long = "warp-teal")]
    warp_teal: bool,
    /// From --warp-speed=10: a MoE model's experts take the sidecar's rotated 4-bit gate and up rows
    /// (expert.q4h), not yet checked for looping answers and off by default. LEMUR_WARP_Q4H_EXPERTS=1
    /// is the same.
    #[arg(long = "warp-q4h-experts")]
    warp_q4h_experts: bool,
    /// From --warp-speed=4: the prompt's norms round its tokens at the sidecar's static scales
    /// (act.clip), which make some answers loop and are off by default; off, each prompt token keeps
    /// its own int8 scale. LEMUR_WARP_CLIP=1 is the same.
    #[arg(long = "warp-clip")]
    warp_clip: bool,
    /// From --warp-speed=3: every prompt attends in int8, not only on the cards and lengths where
    /// int8 was measured to beat f16 (elsewhere a warp prompt attends in f16, as level 1 does). For
    /// timing the two on a card not yet measured. LEMUR_WARP_INT8_ATTN=1 is the same.
    #[arg(long = "warp-int8-attn")]
    warp_int8_attn: bool,
    /// From --warp-speed=3: the prompt length, in tokens, from which the attention cache is
    /// rewritten once after the prompt as planar int8 (half the bytes) and decode reads that.
    /// Default: only where the f16 cache does not fit the card beside every layer and a GiB of
    /// experts, and then from the first token. A shorter prompt, and any run without --warp-speed,
    /// is unchanged.
    #[arg(long = "warp-planar-from", value_name = "TOKENS")]
    warp_planar_from: Option<usize>,
    /// From --warp-speed=3 on a card: the most card memory, in MiB, a long prompt's stored int8
    /// keys may take while it is read. Default: whatever the card has free. A prompt whose keys
    /// need more is read without them, and the run says so.
    #[arg(long = "warp-stored-keys-mib", value_name = "MIB")]
    warp_stored_keys_mib: Option<u64>,
    /// The attention cache in f16 — the default now; accepted so older command lines still run.
    #[arg(long, hide = true)]
    kv_f16: bool,
    /// How many prompt tokens a run reads at once, each layer's weights read once per chunk: on the
    /// CPU, or with every layer and the head in VRAM; 1 reads them one at a time. A chunk asked for
    /// is the chunk read, on the card below its floor too. Unset, the CPU reads 64 at once and a
    /// model in VRAM at least 1024. Under 32 rows the numbers are the bits of one token at a time.
    /// Chunks of 32 rows or more sum in a different order, so the text can differ from
    /// one-token-at-a-time at a near-tie.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    prompt_chunk: Option<u32>,
    /// Witness the run with lemur-trace and print its report on stderr.
    #[arg(long)]
    trace: bool,
    /// With --trace, also write the report as JSON to this file.
    #[arg(long, requires = "trace")]
    trace_out: Option<PathBuf>,
    /// With --trace, have the witness drop the model file from the page cache first: a start from the SSD.
    #[arg(long, requires = "trace")]
    cold: bool,
    /// Frame the stream for lemur-trace (set by --trace on the child it witnesses).
    #[arg(long, hide = true)]
    frames: bool,
}

fn main() -> ExitCode {
    // CUDA numbers cards fastest first, nvidia-smi by PCI bus: one order, so a card's free memory
    // is read off the card the run opens.
    if std::env::var_os("CUDA_DEVICE_ORDER").is_none() {
        std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    }
    let cli = parse_cli(std::env::args()).unwrap_or_else(|e| e.exit());
    let warp = match &cli.cmd {
        Cmd::Run(a) => a.warp_speed,
        Cmd::Score(a) => a.run.warp_speed,
        _ => None,
    };
    if let Some(line) = warp.and_then(held_line) {
        eprintln!("{line}");
    }
    match cli.cmd {
        Cmd::Run(mut args) => {
            let (place, from, opened) = match prepare(&mut args, |_| None) {
                Ok(p) => p,
                Err(code) => return code,
            };
            if args.trace {
                // A flag that changes what runs makes it another placement than the file's row.
                let learns = from.filter(|_| args.vram_experts.is_none() && !args.vram_head && !args.kv_f32 && args.warp_speed.is_none());
                traced(&args, place, learns.as_deref(), opened.as_ref())
            } else {
                drop(opened);
                run(&args, place)
            }
        }
        Cmd::Score(mut args) => {
            if args.run.trace {
                eprintln!("lemur: score does not take --trace: it measures the text, not the run");
                return ExitCode::from(EXIT_BAD_PLACEMENT);
            }
            let text = match std::fs::read_to_string(&args.text_file) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("lemur: --text-file {}: {e}", args.text_file.display());
                    return ExitCode::from(EXIT_RUN_FAILED);
                }
            };
            let (place, _, opened) = match prepare(&mut args.run, |m| Some(m.tok.encode(&text).len())) {
                Ok(p) => p,
                Err(code) => return code,
            };
            drop(opened);
            score(&args.run, place, &text, args.top_k)
        }
        Cmd::Tune(args) => tune_cmd(&args),
        Cmd::WarpPack(args) => warp_pack_cmd(&args),
        Cmd::Chat(args) => chat_cmd(&args),
        Cmd::Census(args) => census_cmd(&args),
        Cmd::FitKscales(args) => fit_kscales_cmd(&args),
    }
}

/// The stderr line chat writes as prompt `i` (from 1) is answered: its `n` tokens, from reading it
/// to the first token, the decode rate, and what the experts did for it alone (`moved`).
fn chat_line(i: usize, n: usize, first: std::time::Duration, decode: &str, moved: Option<&lemur::gpu::ExpertStats>) -> String {
    let mut line = format!("lemur: chat prompt {i} — {n} tokens · first token {:.6} s · decode {decode}", first.as_secs_f64());
    if let Some(m) = moved {
        line += &format!(
            " · experts copied in {}, for one chunk {}, on the CPU {}, uploaded {} ({} MiB), evicted {}",
            m.copied_in,
            m.for_a_chunk,
            m.on_cpu,
            m.uploaded,
            m.uploaded_bytes >> 20,
            m.evicted
        );
    }
    line
}

/// The decode rate after the first of `n` tokens, the first at `first` and the last at `last`.
fn decode_text(first: std::time::Instant, last: Option<std::time::Instant>, n: usize) -> String {
    match last {
        Some(l) if n > 1 && l > first => format!("{:.1} tok/s over {} tokens", (n - 1) as f64 / (l - first).as_secs_f64(), n - 1),
        _ => "— (one token)".into(),
    }
}

/// Err with the one line a chat prompt of `n` tokens gets when it and `max_tokens` do not fit the
/// loaded context: `ctx`, or without it the model's `native` one, which chat never stretches.
fn chat_fit(n: usize, max_tokens: usize, ctx: Option<usize>, native: usize) -> Result<(), String> {
    let need = n + max_tokens;
    let (limit, what) = match ctx {
        Some(c) => (c, format!("--ctx {c}")),
        None => (native, format!("this model's native context of {native} tokens (--ctx reaches further)")),
    };
    if need <= limit {
        return Ok(());
    }
    Err(format!(
        "the prompt ({n} tokens) and --max-tokens {max_tokens} need {need} tokens, past {what}; prompts of up to {} tokens fit",
        limit.saturating_sub(max_tokens)
    ))
}

/// `lemur chat`: each stdin line a prompt, answered by the one placed model as it arrives, a JSON
/// line each, flushed.
fn chat_cmd(c: &ChatArgs) -> ExitCode {
    use std::io::BufRead;
    // run's flags, with an empty prompt: the context and placement are sized from the flags, as a
    // run's are, and never by reading ahead on stdin.
    let argv = ["lemur".to_owned(), "run".to_owned()].into_iter().chain(c.run.iter().cloned()).chain(["--prompt".to_owned(), String::new()]);
    let mut args = match parse_cli(argv) {
        Ok(Cli { cmd: Cmd::Run(a) }) => a,
        Ok(_) => unreachable!("parsed as run"),
        Err(e) => e.exit(),
    };
    if args.trace || args.frames {
        eprintln!("lemur: chat does not take --trace or --frames: each answer is a JSON line");
        return ExitCode::from(EXIT_BAD_PLACEMENT);
    }
    if let Some(line) = args.warp_speed.and_then(held_line) {
        eprintln!("{line}");
    }
    let (place, _, opened) = match prepare(&mut args, |_| None) {
        Ok(p) => p,
        Err(code) => return code,
    };
    drop(opened);
    let model = match placed(&args, place) {
        Ok(m) => m,
        Err(code) => return code,
    };
    let native = model.net.cfg.ctx_max;
    let mut out = std::io::stdout().lock();
    let mut asked = 0;
    for line in std::io::stdin().lock().lines() {
        // The prompt's clock starts as its line is read: what a person typing waits for.
        let received = std::time::Instant::now();
        let p = match line {
            Ok(l) => l.trim_end_matches('\r').to_owned(),
            Err(e) => {
                eprintln!("lemur: chat: reading a prompt on stdin: {e}");
                expert_report(&model);
                return ExitCode::from(EXIT_RUN_FAILED);
            }
        };
        if p.trim().is_empty() {
            continue;
        }
        // Numbered as the JSON lines are, a prompt that got an error line included.
        asked += 1;
        args.prompt = Some(p.clone());
        let ids = prompt_ids(&model, &args);
        if let Err(e) = chat_fit(ids.len(), args.max_tokens, args.ctx, native) {
            let _ = writeln!(out, "{}", serde_json::json!({ "prompt": p, "error": e }));
            let _ = out.flush();
            continue;
        }
        let before = model.expert_stats();
        let mut answer = String::new();
        let (mut first, mut last, mut n) = (None, None, 0usize);
        let r = model.generate(&ids, args.max_tokens, args.ignore_eos, |t| {
            let now = std::time::Instant::now();
            first.get_or_insert(now);
            last = Some(now);
            n += 1;
            answer.push_str(t);
        });
        if let Err(e) = r {
            eprintln!("lemur: {e}");
            expert_report(&model);
            return ExitCode::from(EXIT_RUN_FAILED);
        }
        let _ = writeln!(out, "{}", serde_json::json!({ "prompt": p, "answer": answer }));
        let _ = out.flush();
        planar_report(&model);
        if let Some(f) = first {
            let moved = model.expert_stats().zip(before).map(|(now, then)| now.since(&then));
            // stderr is unbuffered: the line is out before the next prompt is read.
            eprintln!("{}", chat_line(asked, ids.len(), f - received, &decode_text(f, last, n), moved.as_ref()));
        }
    }
    expert_report(&model);
    ExitCode::SUCCESS
}

/// `lemur warp-pack`: one line a section made or skipped, then where the sidecar went.
fn warp_pack_cmd(a: &WarpPackArgs) -> ExitCode {
    let path = match resolve(&a.model) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("lemur: {e}");
            return ExitCode::from(EXIT_NO_MODEL);
        }
    };
    let model = match lemur::Model::open(&path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("lemur: {e}");
            return ExitCode::from(EXIT_BAD_MODEL);
        }
    };
    let calib = match &a.calib {
        Some(f) => match std::fs::read_to_string(f) {
            Ok(text) => Some(model.tok.encode(&text)),
            Err(e) => {
                eprintln!("lemur: --calib {}: {e}", f.display());
                return ExitCode::from(EXIT_RUN_FAILED);
            }
        },
        None => None,
    };
    let producers = match lemur::warp_pack::leaving_out(lemur::warp_pack::PRODUCERS, &a.leave_out) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("lemur: {e}");
            return ExitCode::from(EXIT_RUN_FAILED);
        }
    };
    let out = a.out.clone().unwrap_or_else(|| lemur::warp_pack::path_for(&path));
    let inputs = lemur::warp_pack::Inputs { calib: calib.as_deref(), int8: &a.int8 };
    let report = match lemur::warp_pack::pack_with(&model, &out, &producers, &inputs) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("lemur: {e}");
            return ExitCode::from(EXIT_RUN_FAILED);
        }
    };
    for name in &a.leave_out {
        eprintln!("lemur: warp-pack: {name} left out (--leave-out)");
    }
    for (name, why) in &report.skipped {
        eprintln!("lemur: warp-pack: {name} skipped: {why}");
    }
    for (name, bytes) in &report.made {
        eprintln!("lemur: warp-pack: {name}: {:.1} MiB", *bytes as f64 / (1 << 20) as f64);
    }
    let Some(written) = report.written else {
        eprintln!("lemur: warp-pack: nothing to pack for {}: no gear derives data from this model, so no sidecar is written", path.display());
        return ExitCode::SUCCESS;
    };
    if a.verify {
        if let Err(e) = lemur::warp_pack::Sidecar::open(&written, model.fingerprint()).and_then(|s| s.verify()) {
            eprintln!("lemur: warp-pack: {e}");
            return ExitCode::from(EXIT_RUN_FAILED);
        }
        eprintln!("lemur: warp-pack: verified: every section matches its hash");
    }
    eprintln!("lemur: warp-pack: wrote {}", written.display());
    ExitCode::SUCCESS
}

const CPU_ONLY: tune::Placement = tune::Placement { vram: 0, ssd: 0, experts_gib: 0, threads: 0 };

/// What a run says when its placement wanted a card and none is visible.
const NO_CARD: &str = "lemur: no card is visible (CUDA_VISIBLE_DEVICES hides them all, or there is no driver): every layer runs on the CPU, as --vram 0 places them";

/// What `run` and `score` decide before the model is placed: the prompt file read, the placement
/// chosen, the context checked. `answer` is how many tokens follow the prompt, read from the opened
/// model, in place of --max-tokens; None keeps the flag's. Err is the exit code, its line printed.
fn prepare(args: &mut RunArgs, answer: impl FnOnce(&lemur::Model) -> Option<usize>) -> Result<(tune::Placement, Option<PathBuf>, Option<lemur::Model>), ExitCode> {
    if let Some(f) = &args.prompt_file {
        match std::fs::read_to_string(f) {
            Ok(t) => args.prompt = Some(t),
            Err(e) => {
                eprintln!("lemur: --prompt-file {}: {e}", f.display());
                return Err(ExitCode::from(EXIT_RUN_FAILED));
            }
        }
    }
    let chosen = match chosen_placement(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("lemur: {e}");
            return Err(ExitCode::from(EXIT_BAD_PLACEMENT));
        }
    };
    // A placement measured at its own pool size runs at it, unless the person set one. Set
    // before the model first opens, which is when the pool is sized; nothing else runs yet.
    if let Some((p, _)) = &chosen {
        if p.threads > 0 && std::env::var_os("RAYON_NUM_THREADS").is_none() {
            std::env::set_var("RAYON_NUM_THREADS", p.threads.to_string());
        }
    }
    // Opened once for everything the run decides before it starts: the context check, the
    // fit and the witness each read it, and each open costs ~0.1 s on a 30B.
    // At the run's prompt chunk, so the fit sizes the prompt buffers the run will read in.
    let opened = resolve(&args.model).ok().and_then(|p| lemur::Model::open(&p).ok()).map(|mut m| {
        if let Some(n) = args.prompt_chunk {
            m.set_prompt_chunk(n as usize);
        }
        m
    });
    if let Some(n) = opened.as_ref().and_then(answer) {
        args.max_tokens = n;
    }
    // Before anything runs, and before the witness: a refusal is one line on either path.
    if let Err(e) = fits_context(args, opened.as_ref()) {
        eprintln!("lemur: {e}");
        return Err(ExitCode::from(EXIT_TOO_LONG));
    }
    // Neither flags nor a placement file: what fits the card now, else CPU only.
    let (place, from) = chosen.unwrap_or_else(|| (opened.as_ref().and_then(|m| fitted(args, m)).unwrap_or(CPU_ONLY), None));
    let place = match without_a_card(place, args.vram.is_some(), lemur::gpu::Gpu::card_visible) {
        Ok((p, note)) => {
            if let Some(n) = note {
                eprintln!("{n}");
            }
            p
        }
        Err(e) => {
            eprintln!("{e}");
            return Err(ExitCode::from(EXIT_NO_VRAM));
        }
    };
    // The placement is settled and nothing is on the card yet: a KV cache it cannot hold is refused
    // here in one line, not by the driver after the weights load.
    if let Some(m) = opened.as_ref() {
        if let Err(e) = fits_card(args, m, place) {
            eprintln!("lemur: {e}");
            return Err(ExitCode::from(EXIT_TOO_LONG));
        }
    }
    let place = match opened.as_ref().filter(|_| args.vram.is_some() && args.vram_experts.is_none()) {
        Some(m) => room_for_experts(args, m, place),
        None => place,
    };
    Ok((place, from, opened))
}

/// `place` with its expert budget fitted to the card's free VRAM ([`tune::expert_room_gib`]), and one
/// line saying how much: for `--vram N` with no `--vram-experts`. Unchanged with no card or no room.
/// More experts than the room the run leaves would be safe (the cache stops copying when the card
/// runs out), but the budget the line names is the one the card holds.
fn room_for_experts(a: &RunArgs, m: &lemur::Model, place: tune::Placement) -> tune::Placement {
    let Some((device, free_mib)) = tune::card_free_mib() else { return place };
    let prompt = prompt_ids(m, a).len();
    let positions = reachable(m, a);
    let gib = tune::expert_room_gib(free_mib, &demand(m, prompt, positions, a.kv_f32, warp_of(a, m)), place.vram, positions);
    if gib == 0 {
        return place;
    }
    eprintln!(
        "lemur: --vram-experts {gib}: the GiB of experts that fit beside {} layers and {positions} positions of KV cache in the {free_mib:.0} MiB free on card {device}; --vram-experts N asks for another budget",
        place.vram
    );
    tune::Placement { experts_gib: gib, ..place }
}

/// The placement a run takes when it would put layers or experts on a card and `visible` says none
/// is there. A placement file's falls back to every layer on the CPU, as `--vram 0` places them,
/// keeping its thread count, with one line saying so. `--vram N` (`flagged`) asked for the card by
/// name, so it is refused in one line that says how to run on the CPU. A placement that needs no
/// card is returned as it is, without asking.
fn without_a_card(place: tune::Placement, flagged: bool, visible: impl FnOnce() -> bool) -> Result<(tune::Placement, Option<&'static str>), String> {
    if (place.vram == 0 && place.experts_gib == 0) || visible() {
        return Ok((place, None));
    }
    if flagged && place.vram > 0 {
        return Err(format!(
            "lemur: --vram {} puts layers on a card, and none is visible (CUDA_VISIBLE_DEVICES hides them all, or there is no driver): --vram 0 runs on the CPU",
            place.vram
        ));
    }
    Ok((tune::Placement { threads: place.threads, ssd: place.ssd, ..CPU_ONLY }, Some(NO_CARD)))
}

/// The placement a person chose, and the placement file it came from: the run's flags; else the
/// placement file named, or the one beside the model. None when neither says, and the run fits the
/// card. Needs no open model, so a file's thread count is known before the pool is sized.
fn chosen_placement(a: &RunArgs) -> Result<Option<(tune::Placement, Option<PathBuf>)>, String> {
    if a.vram.is_some() || a.ssd.is_some() {
        return Ok(Some((tune::Placement { vram: a.vram.unwrap_or(0), ssd: a.ssd.unwrap_or(0), ..CPU_ONLY }, None)));
    }
    let file = match &a.placement {
        Some(p) => Some(p.clone()),
        None => resolve(&a.model).map(|m| tune::default_path(&m)).ok().filter(|p| p.is_file()),
    };
    file.map(|p| Ok((tune::read_winner(&p)?, Some(p)))).transpose()
}

/// The positions a run can reach: `--ctx`, or its prompt and `--max-tokens`. What the fit sizes
/// the KV for, what YaRN reaches, and what the expert budget borrows against.
fn reachable(m: &lemur::Model, a: &RunArgs) -> usize {
    a.ctx.unwrap_or_else(|| prompt_ids(m, a).len() + a.max_tokens)
}

/// What fits the run's card now ([`tune::fit_to_card`]): its layers, head and experts beside the KV
/// cache of the context it can reach, `--ctx` or its prompt and `--max-tokens`; None without a card
/// or a model to measure.
fn fitted(a: &RunArgs, m: &lemur::Model) -> Option<tune::Placement> {
    let (device, free_mib) = tune::card_free_mib()?;
    let prompt = prompt_ids(m, a).len();
    let positions = reachable(m, a);
    let c = &m.net.cfg;
    let p = tune::fit_to_card(free_mib, &demand(m, prompt, positions, a.kv_f32, warp_of(a, m)), positions);
    eprintln!(
        "lemur: fitted {} of {} layers + {} GiB experts to {free_mib:.0} MiB free on card {device}, for {positions} positions of context — no placement file; `lemur tune` measures the fastest",
        p.vram, c.n_layer, p.experts_gib
    );
    Some(p)
}

/// What `m` asks of a card for a prompt of `prompt` tokens and `positions` of context, its KV cache
/// f32 when `kv_f32`, at warp `level` with its planar cache from `planar_from` tokens ([`warp_of`]):
/// read by the fit ([`fitted`]) and the KV check ([`fits_card`]) alike.
fn demand(m: &lemur::Model, prompt: usize, positions: usize, kv_f32: bool, (level, planar_from): (u8, usize)) -> tune::Demand {
    let mib = |b: usize| b as f64 / f64::from(1u32 << 20);
    let (layers, head) = m.net.vram_bytes();
    let experts: u64 = m.expert_ranges().map_or(0, |(_, l)| l.iter().flatten().flatten().map(|(a, b)| b - a).sum());
    let c = &m.net.cfg;
    tune::Demand {
        layer_mib: layers.into_iter().map(mib).collect(),
        head_mib: mib(head),
        experts_mib: experts as f64 / f64::from(1u32 << 20),
        kv_mib_per_position: tune::kv_mib_per_position(c.n_layer, c.n_kv, c.head_dim, if kv_f32 { 4 } else { 2 }),
        prompt_mib: mib(m.prompt_buffer_bytes(prompt, positions)) + stored_mib(c, level, kv_f32, prompt, planar_from),
        decode_mib: mib(4 * lemur::gpu::decode_part_floats(c, positions)),
    }
}

/// MiB of WB10's stored keys a warp `level` prompt of `prompt` tokens allocates on the card before its
/// experts are copied: from `planar_from` tokens on, over an f16 cache; 0 otherwise.
fn stored_mib(c: &lemur::qwen3::Config, level: u8, kv_f32: bool, prompt: usize, planar_from: usize) -> f64 {
    if prompt < planar_from {
        return 0.0;
    }
    lemur::gpu::stored_keys_bytes(c, level, !kv_f32, prompt) as f64 / f64::from(1u32 << 20)
}

/// The warp level the run asks for (0 = off) and the prompt length its planar cache and stored keys
/// engage at ([`planar_from`]): what the card's fit reserves for them.
fn warp_of(a: &RunArgs, m: &lemur::Model) -> (u8, usize) {
    (a.warp_speed.map_or(0, |w| w.0), planar_from(a, m))
}

/// The prompt length from which the run's cache goes planar int8 (WB04): `--warp-planar-from`, else
/// what the card's free memory says ([`tune::planar_from`]): never where the f16 cache fits beside
/// every layer and an expert GiB, from the first token where it does not. Never with no card.
fn planar_from(a: &RunArgs, m: &lemur::Model) -> usize {
    if let Some(n) = a.warp_planar_from {
        return n;
    }
    let Some((_, free_mib)) = tune::card_free_mib() else { return usize::MAX };
    let level = a.warp_speed.map_or(0, |w| w.0);
    let positions = reachable(m, a);
    tune::planar_from(free_mib, &demand(m, prompt_ids(m, a).len(), positions, a.kv_f32, (level, usize::MAX)), positions)
}

/// Free MiB a refusal's advice leaves unused beyond the check's own margin: 5% of the card's free
/// memory, and at least 256 MiB. A person told "it fits --max-tokens N" runs N next, and a card's
/// free memory moves in between (a desktop's compositor or browser, a test binary exiting, a
/// neighbour's server): advice at the edge itself was refused again on a 12 GiB desktop card 5
/// tokens short ("fits 44532", then "fits 44527"), and on a 24 GiB 3090 3 070 tokens short, its free
/// memory down 0.65 GiB of 23.5 between the two runs ("fits 103872", then "fits 100802").
fn advice_reserve_mib(free_mib: f64) -> f64 {
    (free_mib / 20.0).max(256.0)
}
/// The advised length is a multiple of this many tokens: advice, not a measurement of the edge.
const ADVICE_STEP: usize = 256;

/// The --max-tokens a refusal names: the longest answer, up to `hi`, that the run's own check
/// `fits(tokens, free_mib)` accepts with advice_reserve_mib less free memory than the card has now,
/// rounded down to a whole ADVICE_STEP; `hi` itself, unrounded, when it fits with the reserve; 0 for
/// none.
fn advised_tokens(fits: impl Fn(usize, f64) -> bool, free_mib: f64, hi: usize) -> usize {
    let ok = |t: usize| t > 0 && fits(t, free_mib - advice_reserve_mib(free_mib));
    if ok(hi) {
        return hi;
    }
    let (mut lo, mut hi) = (0usize, hi);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if ok(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo >= ADVICE_STEP { lo / ADVICE_STEP * ADVICE_STEP } else { lo }
}

/// Err with the refusal when `place` puts layers on a card that cannot hold them with the KV cache
/// the prompt and --max-tokens reserve: checked against the card's free MiB now, so another process
/// on it counts, before the weights load. The refusal names the --max-tokens that fits at this
/// placement and cache type, and under --kv-f32 what the default cache fits: the largest length the
/// same test accepts, so the sentence and the refusal are one computation.
///
/// The expert budget is not counted: the expert cache fills it as the prompt runs and frees experts
/// when the card runs out of room (gpu.rs ROOM_LEFT_FREE), while the KV cache is reserved whole at
/// the start. Measured on the 30B at --vram 48 --vram-experts 21 on a 24 GB card: main answers at
/// every --max-tokens to 120 000, where counting the 21 GiB refused from 10 758. On the 0.6B, which
/// has no experts, main runs out of memory at --kv-f32 --max-tokens 105 965 and answers at 104 795,
/// the edge this test finds with the fit's margin; the refusal names a length advice_reserve_mib and up
/// to one ADVICE_STEP below that edge, so following it still fits after the card's free memory moves.
/// No card, or no layer on one: Ok, as the CPU's RAM is not checked here.
fn fits_card(a: &RunArgs, m: &lemur::Model, place: tune::Placement) -> Result<(), String> {
    if place.vram == 0 {
        return Ok(());
    }
    let Some((device, free_mib)) = tune::card_free_mib() else {
        return Ok(());
    };
    let prompt = prompt_ids(m, a).len();
    let need = |tokens: usize, kv_f32: bool| {
        let positions = prompt + tokens;
        // Without the stored keys: a prompt that finds no room for them reads without them, so they
        // never make a run that fits refuse.
        tune::card_need_mib(&demand(m, prompt, positions, kv_f32, (0, usize::MAX)), place.vram, 0.0, positions)
    };
    // The one test: the refusal below and every length it names. With the fit's margin: on the 0.6B
    // --kv-f32 the sum without it named 105 965, which main's alloc KV cache could not hold.
    // The advice asks it of less free memory than the card has (advised_tokens).
    let fits = |tokens: usize, kv_f32: bool, free: f64| need(tokens, kv_f32) + tune::FIT_MARGIN_MIB <= free;
    if fits(a.max_tokens, a.kv_f32, free_mib) {
        return Ok(());
    }
    // What the check compared, margin included, so the sentence's need is over its free.
    let asked = need(a.max_tokens, a.kv_f32) + tune::FIT_MARGIN_MIB;
    let longest = |kv_f32: bool, hi: usize| advised_tokens(|t, free| fits(t, kv_f32, free), free_mib, hi);
    let cache = if a.kv_f32 { "--kv-f32 and " } else { "" };
    let what = format!(
        "{cache}--max-tokens {} need {:.1} GiB on card {device} for {} positions of KV cache beside this placement's {} layers and a {:.2} GiB margin, and it has {:.1} GiB free",
        a.max_tokens,
        asked / 1024.0,
        prompt + a.max_tokens,
        place.vram,
        tune::FIT_MARGIN_MIB / 1024.0,
        free_mib / 1024.0
    );
    let fits = longest(a.kv_f32, a.max_tokens.saturating_sub(1));
    let mut line = if fits > 0 {
        format!("{what}: it fits --max-tokens {fits}")
    } else {
        format!("{what}: no answer fits beside this placement's layers; fewer layers on the card (--vram N) leave the cache room")
    };
    if a.kv_f32 {
        match longest(false, a.max_tokens) {
            0 => line.push_str(", and the default cache fits no answer either"),
            n => line.push_str(&format!(", or drop --kv-f32: the default cache fits --max-tokens {n}")),
        }
    }
    Err(line)
}

/// The expert budget a run uses, in GiB: the flag's, else its placement's.
fn experts_gib(a: &RunArgs, place: tune::Placement) -> f64 {
    a.vram_experts.unwrap_or(f64::from(place.experts_gib))
}

/// The expert budget a saved cache names. In STRICT the CPU runs an expert to the card's bits, so
/// where experts sit cannot change the answer: the budget is named as asked ("auto" when fitted),
/// and a fit that drifts with free VRAM still finds its cache. Under warp the card's experts may be
/// 4-bit and the CPU's Q8_0, so the budget the run used is named.
fn experts_named(warp: bool, typed: Option<f64>, fitted: f64) -> String {
    match (warp, typed) {
        (true, _) => typed.unwrap_or(fitted).to_string(),
        (false, Some(t)) => t.to_string(),
        (false, None) => "auto".to_string(),
    }
}

fn tune_cmd(a: &TuneArgs) -> ExitCode {
    let path = match resolve(&a.model) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("lemur: {e}");
            return ExitCode::from(EXIT_NO_MODEL);
        }
    };
    let _alone = match tune::model_lock(&path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("lemur: {e}");
            return ExitCode::from(EXIT_RUN_FAILED);
        }
    };
    // A MoE model's experts, in GiB, from the file's tensor table; None for a dense model.
    let (n_layer, prompt_tokens, experts, kv_mib) = match lemur::Model::open(&path) {
        Ok(m) => {
            let experts = m.expert_ranges().map(|(_, layers)| {
                let bytes: u64 = layers.iter().flatten().flatten().map(|(a, b)| b - a).sum();
                bytes as f64 / f64::from(1u32 << 30)
            });
            let c = &m.net.cfg;
            // tune's runs keep the default f16 attention cache.
            let kv_mib = tune::kv_mib_per_position(c.n_layer, c.n_kv, c.head_dim, 2);
            (c.n_layer, m.tok.encode(&lemur::chat_prompt(&a.prompt)).len(), experts, kv_mib)
        }
        Err(e) => {
            eprintln!("lemur: {e}");
            return ExitCode::from(EXIT_BAD_MODEL);
        }
    };
    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(e) => {
            eprintln!("lemur: cannot find my own binary to run the candidates: {e}");
            return ExitCode::from(EXIT_RUN_FAILED);
        }
    };
    let budget_mib = a.vram_budget.unwrap_or(f64::INFINITY);
    let ssd_budget_mib = a.ssd_budget.unwrap_or(f64::INFINITY);
    // For a MoE: what the largest expert budget was fitted to, recorded in the placement file.
    let mut expert_fit = None;
    let candidates = match experts {
        None => tune::candidates(n_layer),
        Some(gib) => {
            // Experts up to the largest budget that fits beside the split, measured, other processes'
            // VRAM and a long context's KV cache, within the VRAM budget.
            let probe = tune::Args { exe: &exe, model: &path, prompt: &a.prompt, max_tokens: 16, reps: 1, budget_mib, ssd_budget_mib, candidates: vec![], moe: true, reference_only: false, not_measured: 0 };
            let top = match tune::split_fit(&probe, n_layer) {
                Ok(f) => {
                    let top = tune::top_expert_gib(budget_mib.min(f.card_mib - f.others_mib), f.base_mib, kv_mib);
                    eprintln!(
                        "lemur tune: the split holds {:.0} MiB and other processes up to {:.0} MiB of the card's {:.0}; up to {top} GiB of experts fit beside {} positions of context",
                        f.base_mib,
                        f.others_mib,
                        f.card_mib,
                        tune::FIT_CONTEXT
                    );
                    expert_fit = Some(serde_json::json!({
                        "split_mib": f.base_mib.round(),
                        "others_mib": f.others_mib.round(),
                        "card_mib": f.card_mib,
                        "context": tune::FIT_CONTEXT,
                        "top_gib": top,
                    }));
                    top
                }
                Err(e) => {
                    eprintln!("lemur tune: the split did not run ({e}): no expert budgets");
                    0
                }
            };
            tune::moe_candidates(n_layer, top, gib)
        }
    };
    let candidates = tune::with_pool_neighbours(candidates, experts.is_some(), lemur::threads::default_threads(), std::thread::available_parallelism().map_or(1, |n| n.get()));
    let every = candidates.len();
    let (candidates, reference_only) = if a.only.is_empty() {
        (candidates, false)
    } else {
        match tune::only(candidates, &a.only) {
            Ok((picked, reference_named)) => (picked, !reference_named),
            Err(e) => {
                eprintln!("lemur tune: {e}");
                return ExitCode::from(EXIT_BAD_PLACEMENT);
            }
        }
    };
    let not_measured = every - candidates.len();
    let args = tune::Args {
        reference_only,
        not_measured,
        exe: &exe,
        model: &path,
        prompt: &a.prompt,
        max_tokens: a.max_tokens,
        reps: a.reps,
        budget_mib,
        ssd_budget_mib,
        candidates,
        moe: experts.is_some(),
    };
    eprintln!("lemur tune: {} placements × (1 warm-up + {} rounds) of {} tokens", args.candidates.len(), a.reps.max(1), a.max_tokens);
    let ms = tune::measure(&args, &mut |l| eprintln!("{l}"));
    let (mut doc, winner) = tune::document(&args, prompt_tokens, n_layer, &ms);
    if let Some(fit) = expert_fit {
        doc["expert_fit"] = fit;
    }
    print!("{}", tune::table(&doc));
    let out = a.out.clone().unwrap_or_else(|| tune::default_path(&path));
    let text = serde_json::to_string_pretty(&doc).expect("a placement document always serialises");
    if let Err(e) = std::fs::write(&out, text + "\n") {
        eprintln!("lemur: {}: {e}", out.display());
        return ExitCode::from(EXIT_RUN_FAILED);
    }
    let cands = doc["candidates"].as_array().map_or(&[][..], Vec::as_slice);
    let busy: Vec<f64> = cands.iter().filter(|c| c["verdict"] == "disturbed").filter_map(|c| c.pointer("/host/foreign_cpu_cores").and_then(|x| x.as_f64())).collect();
    if !busy.is_empty() {
        eprintln!(
            "lemur tune: the machine was busy — {} of {} placements ran while other processes used up to {:.1} CPU cores, so their speed is partly the machine's load and none of them can win. Tune again when the machine is quiet.",
            busy.len(),
            cands.len(),
            busy.iter().copied().fold(0.0, f64::max)
        );
    }
    match winner {
        Some(_) => {
            println!(" saved → {}", out.display());
            ExitCode::SUCCESS
        }
        None => {
            eprintln!("lemur: no placement fit the budget, answered as the CPU did and ran on a quiet machine; the table is saved in {}", out.display());
            ExitCode::from(EXIT_BAD_PLACEMENT)
        }
    }
}

fn resolve(model: &str) -> Result<PathBuf, String> {
    let p = PathBuf::from(model);
    if p.is_file() {
        return Ok(p);
    }
    let Some(dir) = std::env::var_os("LEMUR_MODELS") else {
        return Err(format!("no file {model:?}, and LEMUR_MODELS is not set to look it up by name"));
    };
    let dir = PathBuf::from(dir);
    let mut ggufs: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map_err(|e| format!("LEMUR_MODELS={}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
        .collect();
    ggufs.sort();
    let want = model.to_lowercase();
    let hit = ggufs.iter().find(|p| {
        let stem = p.file_stem().unwrap_or_default().to_string_lossy().to_lowercase();
        stem == want || stem.starts_with(&format!("{want}-")) || stem.starts_with(&format!("{want}."))
    });
    match hit {
        Some(p) => Ok(p.clone()),
        None => {
            let have: Vec<String> =
                ggufs.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
            Err(format!(
                "no model matching {model:?} in {} — it holds: {}",
                dir.display(),
                if have.is_empty() { "nothing".into() } else { have.join(", ") }
            ))
        }
    }
}

/// The prompt text: --prompt, or the --prompt-file main has read into it.
fn prompt(a: &RunArgs) -> &str {
    a.prompt.as_deref().unwrap_or_default()
}

/// The tokens the run's input is: the prompt, in the chat template unless --raw.
fn prompt_ids(m: &lemur::Model, a: &RunArgs) -> Vec<u32> {
    if a.raw {
        m.tok.encode(prompt(a))
    } else {
        m.tok.encode(&lemur::chat_prompt(prompt(a)))
    }
}

/// Err with the refusal when the prompt and --max-tokens do not fit --ctx, or --ctx (or, without
/// it, the prompt and answer) is past the model's reach: its GGUF context_length, or past that with
/// YaRN rope scaling. A model that cannot be opened is not refused here: the run reports it with its
/// own exit code.
fn fits_context(a: &RunArgs, m: Option<&lemur::Model>) -> Result<(), String> {
    let Some(m) = m else {
        return Ok(());
    };
    let (native, cap) = (m.net.cfg.ctx_max, m.net.cfg.reach_max());
    let n = prompt_ids(m, a).len();
    let need = n + a.max_tokens;
    match a.ctx {
        Some(c) if c > cap => Err(format!(
            "--ctx {c} is past this model's context of {cap} tokens ({native} native, its GGUF context_length, and YaRN rope scaling beyond it)"
        )),
        Some(c) if need > c => {
            Err(format!("the prompt ({n} tokens) and --max-tokens {} need {need} tokens, past --ctx {c}", a.max_tokens))
        }
        None if need > cap => Err(format!(
            "the prompt ({n} tokens) and --max-tokens {} need {need} tokens, past this model's context of {cap} tokens",
            a.max_tokens
        )),
        _ => Ok(()),
    }
}

/// What a saved cache's numbers depend on in this run beyond what the library sees (WB02), by name:
/// the build, every flag and setting that shapes the arithmetic or the placement as the run resolves
/// it, and the gears' switches and the card in the environment.
fn kv_named(a: &RunArgs, place: tune::Placement) -> Vec<(String, String)> {
    let set = |b: bool| if b { "set" } else { "unset" }.to_string();
    let or_unset = |v: Option<String>| v.unwrap_or_else(|| "unset".to_string());
    let warped = a.warp_speed.as_ref().is_some_and(|w| w.0 > 0) || std::env::vars().any(|(k, _)| k.starts_with("LEMUR_WARP"));
    let mut id: Vec<(String, String)> = [
        ("build", env!("LEMUR_SHA").to_string()),
        ("--warp-speed", or_unset(a.warp_speed.map(|w| w.0.to_string()))),
        ("--vram", place.vram.to_string()),
        ("--ssd", place.ssd.to_string()),
        ("--vram-experts", experts_named(warped, a.vram_experts, f64::from(place.experts_gib))),
        ("--vram-head", set(a.vram_head)),
        ("--ctx", or_unset(a.ctx.map(|c| c.to_string()))),
        ("--raw", set(a.raw)),
        ("--prompt-chunk", or_unset(a.prompt_chunk.map(|n| n.to_string()))),
        ("--warp-a16", set(a.warp_a16)),
        ("--warp-q4h", set(a.warp_q4h)),
        ("--warp-teal", set(a.warp_teal)),
        ("--warp-q4h-experts", set(a.warp_q4h_experts)),
        ("--warp-clip", set(a.warp_clip)),
        ("--warp-int8-attn", set(a.warp_int8_attn)),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let mut env: Vec<(String, String)> = std::env::vars().filter(|(k, _)| k.starts_with("LEMUR_WARP") || k == "LEMUR_GPU" || k == "CUDA_VISIBLE_DEVICES").collect();
    env.sort();
    id.extend(env.into_iter().map(|(k, v)| (format!("${k}"), v)));
    id
}

fn run(a: &RunArgs, place: tune::Placement) -> ExitCode {
    let model = match placed(a, place) {
        Ok(m) => m,
        Err(code) => return code,
    };
    let ids = prompt_ids(&model, a);
    if let Err(e) = model.kv_load_check() {
        eprintln!("lemur: {e}");
        return ExitCode::from(EXIT_CACHE_REFUSED);
    }
    let mut out = std::io::stdout().lock();
    if a.frames {
        let _ = out.write_all(&[lemur_trace::READY]);
        let _ = out.flush();
    }
    let frames = a.frames;
    // lemur's own clock, from where READY is written: what a running server's user waits for the
    // first token, with nothing sampling the run.
    let ready = std::time::Instant::now();
    let (mut first, mut last, mut n) = (None, None, 0usize);
    let r = model.generate(&ids, a.max_tokens, a.ignore_eos, |t| {
        let now = std::time::Instant::now();
        first.get_or_insert(now);
        last = Some(now);
        n += 1;
        let _ = out.write_all(t.as_bytes());
        if frames {
            let _ = out.write_all(&[lemur_trace::TOKEN]);
        }
        let _ = out.flush();
    });
    let _ = writeln!(out);
    for line in model.kv_file_notes() {
        eprintln!("{line}");
    }
    if let Some(f) = first {
        eprintln!("{}", timing_line(f - ready, &decode_text(f, last, n)));
    }
    planar_report(&model);
    expert_report(&model);
    match r {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("lemur: {e}");
            // A saved cache found damaged while it loads is a refusal of the file, not a failed run.
            ExitCode::from(if e.starts_with("--kv-load ") { EXIT_CACHE_REFUSED } else { EXIT_RUN_FAILED })
        }
    }
}

/// `lemur score`: the text after the prompt, each position scored, as one JSON object.
fn score(a: &RunArgs, place: tune::Placement, text: &str, top_k: Option<usize>) -> ExitCode {
    let model = match placed(a, place) {
        Ok(m) => m,
        Err(code) => return code,
    };
    let (ids, text_ids) = (prompt_ids(&model, a), model.tok.encode(text));
    let scored = match model.score(&ids, &text_ids, top_k.unwrap_or(0)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("lemur: {e}");
            return ExitCode::from(EXIT_RUN_FAILED);
        }
    };
    planar_report(&model);
    let nll: f64 = -scored.iter().map(|p| p.logprob).sum::<f64>();
    let n = scored.len();
    let positions: Vec<serde_json::Value> = scored
        .iter()
        .map(|p| {
            let mut pos = serde_json::json!({
                "token": p.token,
                "text": String::from_utf8_lossy(&model.tok.token_bytes(p.token)),
                "logprob": p.logprob,
                "argmax": p.argmax,
                "margin": p.margin,
            });
            if top_k.is_some() {
                let top: Vec<serde_json::Value> = p
                    .top
                    .iter()
                    .map(|&(t, lp)| serde_json::json!({ "token": t, "text": String::from_utf8_lossy(&model.tok.token_bytes(t)), "logprob": lp }))
                    .collect();
                pos["top"] = serde_json::json!(top);
                pos["entropy"] = serde_json::json!(p.entropy);
            }
            pos
        })
        .collect();
    let v = serde_json::json!({
        "prompt_tokens": ids.len(),
        "tokens": n,
        "agree": scored.iter().filter(|p| p.token == p.argmax).count(),
        "nll": nll,
        "ppl": if n == 0 { serde_json::Value::Null } else { serde_json::json!((nll / n as f64).exp()) },
        "positions": positions,
    });
    println!("{v}");
    ExitCode::SUCCESS
}

/// The model opened and placed as the flags and `place` say, its experts cached and its CPU
/// matrices packed: ready to read a prompt. Err is the exit code, its line printed.
fn placed(a: &RunArgs, place: tune::Placement) -> Result<lemur::Model, ExitCode> {
    let path = match resolve(&a.model) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("lemur: {e}");
            return Err(ExitCode::from(EXIT_NO_MODEL));
        }
    };
    let mut model = match lemur::Model::open(&path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("lemur: {e}");
            return Err(ExitCode::from(EXIT_BAD_MODEL));
        }
    };
    if let Err(e) = model.place_on_ssd(place.ssd) {
        eprintln!("lemur: {e}");
        return Err(ExitCode::from(EXIT_BAD_PLACEMENT));
    }
    // Past the native context, YaRN: on before placement, so the card computes the same rope.
    model.reach(reachable(&model, a));
    // From level 4 a MoE token runs fewer experts (G09): before placement, which sizes the card's
    // buffers by the count.
    if let Some(WarpSpeed(level)) = a.warp_speed {
        match model.warp_route(level) {
            Ok(Some((k, 0))) => eprintln!("lemur: --warp-speed={level}: each token runs {k} of its experts a MoE layer, uncorrected (no LDA in a .warp sidecar: warp-pack --calib FILE fits one)"),
            Ok(Some((k, n))) => eprintln!("lemur: --warp-speed={level}: each token runs {k} of its experts a MoE layer, {n} layers corrected by the sidecar's LDA"),
            Ok(None) => {}
            Err(e) => {
                eprintln!("lemur: {e}");
                return Err(ExitCode::from(EXIT_NO_VRAM));
            }
        }
    }
    // From level 7 (G24) a MoE model routes among its REAP keep-lists' experts, before placement, and
    // a dense model's CPU decode takes TEAL's thresholds; both from the sidecar's calibrated sections.
    if let Some(WarpSpeed(level)) = a.warp_speed {
        model.set_warp_teal(warp_teal(a, |k| std::env::var(k).ok()));
        match model.warp_prune(level) {
            Ok(p) => {
                if p.teal_off {
                    eprintln!("lemur: --warp-speed={level}: TEAL is off: its thresholds (act.teal) make some answers loop; --warp-teal turns them on");
                }
                if p.layers > 0 {
                    eprintln!("lemur: --warp-speed={level}: pruned — {} MoE layers route among the {} of {} experts their keep-lists keep (REAP)", p.layers, p.kept, p.experts);
                }
                if let Some(pct) = p.teal {
                    eprintln!("lemur: --warp-speed={level}: TEAL — CPU decode zeroes each matrix input under its {pct}% threshold and reads the columns left");
                }
                for s in &p.missing {
                    eprintln!("lemur: --warp-speed={level}: no {s} section in the model's .warp sidecar: `lemur warp-pack --calib FILE` writes it");
                }
            }
            Err(e) => {
                eprintln!("lemur: {e}");
                return Err(ExitCode::from(EXIT_NO_VRAM));
            }
        }
    }
    // Warp's kernels compiled once, at placement, where warp is asked for.
    model.plan_warp(a.warp_speed.is_some());
    if let Err(e) = model.place_in_vram(place.vram, a.vram_head) {
        eprintln!("lemur: {e}");
        return Err(ExitCode::from(EXIT_NO_VRAM));
    }
    if a.kv_f32 {
        model.set_kv(lemur::qwen3::KvType::F32);
    }
    model.set_kv_file(a.kv_save.clone(), a.kv_load.clone(), kv_named(a, place));
    model.set_speculate(speculates(a));
    if a.draft_model.is_some() && !speculates(a) {
        eprintln!("lemur: --draft-model does not draft with --no-speculate: decoding one token at a time");
    }
    if let Some(name) = a.draft_model.as_ref().filter(|_| speculates(a)) {
        let draft = resolve(name).and_then(|p| lemur::Model::open(&p)).and_then(|d| model.set_draft(d));
        if let Err(e) = draft {
            eprintln!("lemur: --draft-model {name}: {e}");
            return Err(ExitCode::from(EXIT_NO_VRAM));
        }
    }
    if let Some(WarpSpeed(level)) = a.warp_speed {
        match model.warp(level) {
            Ok(true) => {
                // Asked before the line is written, so it names the int8 attention the prompt runs.
                if warp_int8_attn(a, |k| std::env::var(k).ok()) {
                    model.set_warp_int8_attn(true);
                }
                // Set before the line is written, so it names the length the stored keys engage at.
                let from = planar_from(a, &model);
                model.set_warp_planar_from(from);
                model.set_warp_stored_keys_cap(a.warp_stored_keys_mib);
                let at = if model.warp_on_card() {
                    WarpAt::Card { int8_attn_from: model.warp_int8_attn_from(), stored_from: model.warp_stored_keys_from(), sparse_from: model.warp_sparse_prompt_from() }
                } else {
                    let (rows, int8_scores) = model.warp_cpu_int8();
                    WarpAt::Cpu { rows, int8_scores }
                };
                eprintln!("{}", warp_on_line(level, at));
                if let Some(from) = model.warp_planar_from() {
                    eprintln!("{}", planar_from_line(from));
                }
            }
            Ok(false) => eprintln!("lemur: --warp-speed does nothing here: it needs a model wholly in VRAM on a card with int8 tensor cores"),
            Err(e) => {
                eprintln!("lemur: {e}");
                return Err(ExitCode::from(EXIT_NO_VRAM));
            }
        }
        model.set_warp_clip(warp_clip(a, |k| std::env::var(k).ok()));
        match model.warp_clip(level) {
            Ok(None) => {}
            Ok(Some(StaticScales::Held)) => eprintln!("lemur: --warp-speed={level}: each prompt token keeps its own int8 scale: the sidecar's static scales (act.clip) make some answers loop; --warp-clip turns them on"),
            Ok(Some(StaticScales::Took(0))) => eprintln!("lemur: --warp-speed={level}: each prompt token keeps its own int8 scale (no act.clip in a .warp sidecar: warp-pack --calib FILE writes one)"),
            Ok(Some(StaticScales::Took(n))) => eprintln!("lemur: --warp-speed={level}: {n} norms round the prompt's tokens at the sidecar's static act.clip scales, in the same pass"),
            Err(e) => {
                eprintln!("lemur: {e}");
                return Err(ExitCode::from(EXIT_NO_VRAM));
            }
        }
        // From level 10 the 4-bit body (G23) takes warp_rotated's place: the same projections and each
        // dense layer's down, for decode. Never both: each would upload the same rows to the card.
        let proj = warp_proj(a, |k| std::env::var(k).ok());
        model.set_warp_proj(proj);
        let rotated = if level >= 10 { model.warp_q4_body(level) } else { model.warp_rotated(level) };
        match (&rotated, proj) {
            (Err(e), _) => {
                eprintln!("lemur: {e}");
                return Err(ExitCode::from(EXIT_NO_VRAM));
            }
            (Ok(None), WarpProj::Off) => {}
            (Ok(None), _) => eprintln!("lemur: --warp-q4h and --warp-a16 do nothing here: they need --warp-speed=8 or more, on a card"),
            (Ok(Some(_)), WarpProj::Off) => eprintln!("{}", proj_off_line(level, model.warp_holds(lemur::q4h::SECTION))),
            (Ok(Some(0)), _) => eprintln!("lemur: --warp-speed={level}: the projections stay int8 (no proj.q4h in a .warp sidecar: warp-pack writes one)"),
            (Ok(Some(n)), WarpProj::A16) => eprintln!("lemur: --warp-speed={level}: --warp-a16: {n} matrices read decode and the prompt as rotated 4-bit rows, the prompt one f32 token at a time (W4A16); each down and the experts stay int8"),
            (Ok(Some(n)), _) if level >= 10 => eprintln!("lemur: --warp-speed={level}: {n} matrices of the dense body, down included, decode as rotated 4-bit rows; the prompt reads each down as int8"),
            (Ok(Some(n)), _) => eprintln!("lemur: --warp-speed={level}: {n} projections read the prompt and decode as rotated 4-bit rows (the prompt on int4 tensor cores); each down stays int8"),
        }
        if matches!(rotated, Ok(Some(1..))) {
            match model.warp_int8() {
                Ok(kept) if !kept.is_empty() => eprintln!("lemur: --warp-speed={level}: {} stay int8 in every layer (kept out of proj.q4h by warp-pack --int8)", kept.join(", ")),
                Ok(_) => {}
                Err(e) => {
                    eprintln!("lemur: {e}");
                    return Err(ExitCode::from(EXIT_NO_VRAM));
                }
            }
        }
    } else if a.warp_q4h || a.warp_a16 {
        eprintln!("lemur: --warp-q4h and --warp-a16 do nothing here: they need --warp-speed=8 or more, on a card");
    }
    if let Some(n) = a.prompt_chunk {
        model.set_prompt_chunk(n as usize);
    }
    match a.experts_file.as_deref() {
        Some("none") => model.set_experts_file(None),
        Some(p) => model.set_experts_file(Some(PathBuf::from(p))),
        None => {}
    }
    model.set_pin_experts(a.pin_experts);
    if let Err(e) = model.cache_experts_in_vram((experts_gib(a, place) * f64::from(1u32 << 30)) as u64) {
        eprintln!("lemur: {e}");
        return Err(ExitCode::from(EXIT_BAD_PLACEMENT));
    }
    if let Some(hint) = model.pin_hint(reachable(&model, a).max(prompt_ids(&model, a).len())) {
        eprintln!("{hint}");
    }
    // A budget lemur fitted beside the reachable context, not one named or a placement file's,
    // borrows the KV of that context the run has not written yet: the positions the fit read.
    let fitted = a.vram_experts.is_none() && matches!(chosen_placement(a), Ok(None) | Ok(Some((_, None))));
    model.lend_kv_room(fitted.then(|| reachable(&model, a)));
    // From level 5 the card's experts run in 4 bits from the .warp sidecar (G05), built here once if
    // it is missing; a sidecar that cannot serve them leaves the experts as they were, and says why.
    if let Some(WarpSpeed(level)) = a.warp_speed {
        let building = |p: &std::path::Path| eprintln!("lemur: --warp-speed={level}: no .warp sidecar beside the model: building {} once, which reads every expert (minutes on a 30B; `lemur warp-pack` builds it ahead of time)", p.display());
        match model.warp_experts(level, building) {
            Ok(Some((side, bytes))) => eprintln!("lemur: --warp-speed={level}: the 4-bit experts ({:.1} GiB) stream from {} onto the card as they are chosen, and stay", bytes as f64 / f64::from(1u32 << 30), side.display()),
            Ok(None) => {}
            Err(e) => eprintln!("lemur: --warp-speed={level}: no 4-bit experts: {e}"),
        }
        // From level 10 each expert's gate and up are the sidecar's rotated 4-bit rows (G23).
        model.set_warp_q4h_experts(warp_q4h_experts(a, |k| std::env::var(k).ok()));
        if model.warp_cpu_int8_held() {
            eprintln!("lemur: --warp-speed={level}: the CPU prompt's int8 attention scores are held, as they are slower there than f32 (--warp-int8-attn turns them on)");
        }
        match model.warp_rotated_experts(level) {
            Ok(None) => {}
            Ok(Some(ExpertsQ4h::Held)) => eprintln!("{}", experts_off_line(level, model.warp_holds(lemur::q4h::EXPERT_SECTION))),
            Ok(Some(ExpertsQ4h::Took(0))) => eprintln!("lemur: --warp-speed={level}: the experts' gate and up stay as they were (no expert.q4h in a .warp sidecar: warp-pack writes one)"),
            Ok(Some(ExpertsQ4h::Took(n))) => eprintln!("lemur: --warp-speed={level}: {n} expert matrices, every expert's gate and up, read the prompt and decode as rotated 4-bit rows; each down stays as it was"),
            Err(e) => {
                eprintln!("lemur: {e}");
                return Err(ExitCode::from(EXIT_NO_VRAM));
            }
        }
    }
    // A prompt as long as the planar length is read by level 3's long-document gears: the level in
    // force counts them.
    if model.warp_planar_from().is_some() {
        let n = prompt_ids(&model, a).len();
        model.set_prompt_len(n);
    }
    // The level in force, as one field a script reads whatever the sentences above it say.
    eprintln!("lemur: warp_level={}", model.warp_level());
    if let Some((ran, held)) = model.warp_ran() {
        eprintln!("lemur: warp level {} runs level {ran}'s arithmetic: {} held", model.warp_level(), held.join(", "));
    }
    // A MoE card asked for a level whose gears are absent here: the level asked for keeps its name in
    // the line saying warp is on, so this says which level ran (none held: the gears are not here).
    if let Some((asked, ran)) = a.warp_speed.as_ref().and_then(|w| Some((w.0, model.warp_absent(w.0)?))) {
        eprintln!("lemur: warp level {asked} runs level {ran}'s arithmetic: no gear above level {ran} runs here");
    }
    // Packed while loading, before READY: a prompt read on the CPU is timed without the packing.
    model.pack_for_cpu();
    Ok(model)
}

/// The run's line on its experts: what was chosen and where each choice ran, and what the card holds.
/// With the 4-bit gear it names the mix: the card's experts in 4 bits within the budget asked, the
/// CPU's in Q8_0.
fn experts_line(s: &lemur::gpu::ExpertStats) -> String {
    let (cpu, held) = if s.q4 {
        (" as Q8_0", format!("{} as 4-bit ({} of {} MiB asked)", s.held, s.held_bytes >> 20, s.asked_bytes >> 20))
    } else {
        ("", format!("{} ({} MiB)", s.held, s.held_bytes >> 20))
    };
    let kv = if s.kv_maps > 0 { format!("; the KV grew {} times, {} evicted to make its room", s.kv_maps, s.kv_evicted) } else { String::new() };
    let kv = if s.prompt_rooms > 0 {
        format!("{kv}; a prompt made room {} times, its budget cut {} MiB, {} evicted", s.prompt_rooms, s.prompt_room_cut >> 20, s.prompt_room_evicted)
    } else {
        kv
    };
    format!(
        "lemur: experts — chosen {}, in VRAM {}, copied in {}, copied for one chunk {}, on the CPU {}{cpu}; uploaded {} ({} MiB), evicted {}, holding {held}{kv}",
        s.chosen,
        s.in_vram,
        s.copied_in,
        s.for_a_chunk,
        s.on_cpu,
        s.uploaded,
        s.uploaded_bytes >> 20,
        s.evicted,
    )
}

/// What the experts did over the run, on stderr, and their use counts saved for the next; and what
/// TEAL zeroed in decode (G24).
fn expert_report(model: &lemur::Model) {
    if let Some((z, n)) = model.teal_stats().filter(|s| s.1 > 0) {
        eprintln!("lemur: TEAL — decode zeroed {z} of {n} matrix inputs ({:.1}%)", 100.0 * z as f64 / n as f64);
    }
    if let Some(s) = model.expert_stats() {
        eprintln!("{}", experts_line(&s));
        if s.arena_bytes > 0 {
            eprintln!("lemur: experts — {} of {} matrices copied from the pinned arena ({} MiB)", s.from_arena, s.mats_copied, s.arena_bytes >> 20);
        }
        if s.warm > 0 || s.warm_end.is_some() {
            let why = match s.warm_end {
                Some((_, lemur::gpu::WARM_BUDGET_FULL)) => "the budget is full",
                Some((_, lemur::gpu::WARM_CARD_FULL)) => "the card is full",
                Some(_) => "every expert chosen is held",
                None => "still copying when the run ended",
            };
            let at = s.warm_end.map_or(s.held_bytes, |e| e.0);
            eprintln!(
                "lemur: warm fill — {} experts ({} MiB) copied after the first token, {} landed late; stopped at {} MiB: {why}",
                s.warm,
                s.warm_bytes >> 20,
                s.warm_stalls,
                at >> 20
            );
        }
        if let Some(at) = s.ran_out_at {
            eprintln!("lemur: the card ran out of room at {} MiB of the {} MiB of experts asked for; the rest run on the CPU", at >> 20, s.asked_bytes >> 20);
        }
        let mean_ms = |ns: u64, n: u64| if n == 0 { 0.0 } else { ns as f64 / n as f64 / 1e6 };
        eprintln!(
            "lemur: expert costs — a copy {:.3} ms ({} timed), a CPU run {:.3} ms ({} timed); a swap needs {} more choices",
            mean_ms(s.copy_ns, s.timed_copies),
            s.timed_copies,
            mean_ms(s.cpu_ns, s.cpu_runs),
            s.cpu_runs,
            s.margin
        );
    }
    if let Some(s) = model.decode_expert_stats() {
        eprintln!(
            "lemur: experts in decode — chosen {}, in VRAM {}, copied in {}, on the CPU {}; uploaded {} ({} MiB), evicted {}; host waits {}, host uploads {}",
            s.chosen,
            s.in_vram,
            s.copied_in,
            s.on_cpu,
            s.uploaded,
            s.uploaded_bytes >> 20,
            s.evicted,
            s.host_waits,
            s.host_uploads
        );
        if s.clock_tokens > 0 {
            let ms = |ns: u64| ns as f64 / 1e6 / s.clock_tokens as f64;
            eprintln!(
                "lemur: decode clock — {} tokens, a token: wall {:.2} ms; card spans {:.2} ms, of them attention {:.2} and experts from the card's routing {:.2}; experts the host launched on the card {:.2} ms; host waits for the card {:.2} ms, launching {:.2} ms, CPU experts' tail {:.2} ms, copies {:.2} ms",
                s.clock_tokens,
                ms(s.clock_wall_ns),
                ms(s.clock_span_ns),
                ms(s.clock_attn_ns),
                ms(s.clock_card_span_ns),
                ms(s.clock_card_host_ns),
                ms(s.clock_wait_ns),
                ms(s.clock_launch_ns),
                ms(s.clock_cpu_ns),
                ms(s.clock_copy_ns)
            );
        }
    }
    if let Err(e) = model.save_expert_uses() {
        eprintln!("lemur: the experts' use counts were not saved: {e}");
    }
}

/// Re-run this binary, framed, under the witness.
fn traced(a: &RunArgs, place: tune::Placement, learns: Option<&std::path::Path>, opened: Option<&lemur::Model>) -> ExitCode {
    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(e) => {
            eprintln!("lemur: cannot find my own binary to trace: {e}");
            return ExitCode::from(EXIT_TRACE_FAILED);
        }
    };
    // Resolved once, here, so the witness and the child name the same file.
    let model = match resolve(&a.model) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("lemur: {e}");
            return ExitCode::from(EXIT_NO_MODEL);
        }
    };
    let mut cmd = Command::new(exe);
    cmd.args(["run", "--frames"]);
    // A prompt from a file goes to the child as the file: it may be past the argv cap.
    match &a.prompt_file {
        Some(f) => cmd.arg("--prompt-file").arg(f),
        None => cmd.args(["--prompt", prompt(a)]),
    };
    cmd
        .arg("--model")
        .arg(&model)
        .args(["--max-tokens", &a.max_tokens.to_string()])
        .args(["--vram", &place.vram.to_string()])
        .args(["--vram-experts", &experts_gib(a, place).to_string()])
        .args(["--ssd", &place.ssd.to_string()]);
    if a.raw {
        cmd.arg("--raw");
    }
    if a.ignore_eos {
        cmd.arg("--ignore-eos");
    }
    if let Some(f) = &a.experts_file {
        cmd.args(["--experts-file", f]);
    }
    if a.pin_experts {
        cmd.arg("--pin-experts");
    }
    if a.vram_head {
        cmd.arg("--vram-head");
    }
    if a.kv_f32 {
        cmd.arg("--kv-f32");
    }
    if let Some(p) = &a.kv_save {
        cmd.arg("--kv-save").arg(p);
    }
    if let Some(p) = &a.kv_load {
        cmd.arg("--kv-load").arg(p);
    }
    if a.speculate {
        cmd.arg("--speculate");
    }
    if a.no_speculate {
        cmd.arg("--no-speculate");
    }
    if let Some(name) = &a.draft_model {
        cmd.args(["--draft-model", name]);
    }
    if let Some(WarpSpeed(level)) = a.warp_speed {
        cmd.arg(format!("--warp-speed={level}"));
    }
    if let Some(n) = a.prompt_chunk {
        cmd.args(["--prompt-chunk", &n.to_string()]);
    }
    if let Some(c) = a.ctx {
        cmd.args(["--ctx", &c.to_string()]);
    }
    // The expert map comes from the file's tensor table — a fact about the file, not about the run.
    // The prompt's length in tokens, as the child will see it: what the placement file compares
    // with the prompt tune measured before it learns from this run.
    let prompt_tokens = opened.map(|m| prompt_ids(m, a).len());
    let experts = opened.and_then(|m| m.expert_ranges()).map(|(used_per_token, layers)| {
        lemur_trace::ExpertMap { used_per_token, layers }
    });
    let opts = lemur_trace::Options { model_file: Some(model), cold: a.cold, experts, prompt_tokens };
    let report = match lemur_trace::witness(&mut cmd, &mut std::io::stdout(), &opts) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("lemur-trace: {e}");
            return ExitCode::from(EXIT_TRACE_FAILED);
        }
    };
    eprint!("{}", lemur_trace::render(&report));
    let json = serde_json_string(&report);
    if let Some(p) = &a.trace_out {
        if let Err(e) = std::fs::write(p, &json) {
            eprintln!("lemur-trace: {}: {e}", p.display());
            return ExitCode::from(EXIT_TRACE_FAILED);
        }
    }
    // A run that finished teaches the placement file it ran from what its witness measured.
    if let (Some(file), Some(0)) = (learns, report.exit_code) {
        let learned = serde_json::from_str(&json).map_err(|e| e.to_string()).and_then(|r| tune::learn(file, place, &r));
        match learned {
            Ok(true) => eprintln!("lemur: added this run to {}", file.display()),
            Ok(false) => {}
            Err(e) => eprintln!("lemur: the placement file did not learn this run: {e}"),
        }
    }
    ExitCode::from(report.exit_code.unwrap_or(EXIT_RUN_FAILED as i32) as u8)
}

fn serde_json_string(r: &lemur_trace::Report) -> String {
    lemur_trace::to_json(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lemur::warp_held;

    /// The 30B's shape: 48 layers, 32 query heads over 4 KV heads of 128.
    fn qwen3_30b() -> lemur::qwen3::Config {
        lemur::qwen3::Config { n_layer: 48, d_model: 2048, d_ff: 6144, n_head: 32, n_kv: 4, head_dim: 128, rope_theta: 1e6, eps: 1e-6, vocab: 151_936, ctx_max: 40_960, yarn: None }
    }

    /// Measured on a 24 GiB card: at 121,820 positions the store took 2,947 MiB before the experts
    /// were copied, and a fit that left it out offered 10 GiB of experts into the ~7 left, so warp 5
    /// ran out of memory reading the prompt. The fit reserves it at every level that stores keys, and
    /// nowhere else: STRICT and levels 1-2 store none, nor a prompt short of the planar length, nor an
    /// f32 cache.
    #[test]
    fn the_fit_reserves_the_stored_keys_a_long_warp_prompt_allocates_before_its_experts() {
        let c = qwen3_30b();
        const FROM: usize = 32_768;
        let mib = |level, kv_f32, prompt| stored_mib(&c, level, kv_f32, prompt, FROM);
        for level in [3, 4, 5] {
            assert_eq!(mib(level, false, 121_820).floor(), 2947.0, "level {level}");
        }
        assert!(mib(6, false, 121_820) > mib(5, false, 121_820), "level 6 adds WB11's pages");
        for level in [0, 1, 2] {
            assert_eq!(mib(level, false, 121_820), 0.0, "level {level} stores no keys");
        }
        assert_eq!(mib(5, false, FROM - 1), 0.0, "short of the planar length");
        assert!(mib(5, false, FROM) > 0.0, "from the planar length");
        assert_eq!(mib(5, true, 121_820), 0.0, "an f32 cache stores none");
    }

    /// A person told "it fits --max-tokens N" runs N next, and the card's free memory has moved by
    /// then. For every card size and cache cost, the length advised passes the same check that
    /// produced it with advice_reserve_mib less free memory, is a whole ADVICE_STEP, and gives up no
    /// more than the reserve and one step below the edge.
    #[test]
    fn the_length_a_refusal_advises_still_fits_after_the_free_memory_drops_by_the_reserve() {
        // The 0.6B: 28 layers, KV f16 112 KiB and f32 224 KiB a position; the 30B: 96 KiB f16.
        for per_kib in [96.0, 112.0, 224.0] {
            let per = per_kib / 1024.0;
            let fits = |t: usize, free: f64| 900.0 + t as f64 * per + tune::FIT_MARGIN_MIB <= free;
            let mut free = 2048.0;
            while free < 49_152.0 {
                let t = advised_tokens(fits, free, 1 << 20);
                let reserve = advice_reserve_mib(free);
                assert!(t > 0, "{free} MiB free, {per_kib} KiB a position: nothing advised");
                assert!(fits(t, free - reserve), "{free} MiB free, {per_kib} KiB a position: {t} advised, refused once the free memory drops by {reserve} MiB");
                assert_eq!(t % ADVICE_STEP, 0, "{free} MiB free: {t} advised is not a whole {ADVICE_STEP}-token step");
                let edge = ((free - 900.0 - tune::FIT_MARGIN_MIB) / per) as usize;
                let reserve_tokens = (reserve / per).ceil() as usize;
                assert!(t + ADVICE_STEP + reserve_tokens >= edge, "{free} MiB free: {t} advised, the edge is {edge}");
                free += 337.0;
            }
        }
        // The two drifts seen: 5 tokens of f32 cache on a 12 GiB desktop card with 10.9 GiB free, and
        // 0.65 GiB on a 3090 with 23.5 GiB free.
        assert!(advice_reserve_mib(10.9 * 1024.0) >= 5.0 * 224.0 / 1024.0);
        assert!(advice_reserve_mib(23.5 * 1024.0) >= 0.65 * 1024.0);
        // A length that fits with the reserve to spare is advised as it is, not rounded down.
        let fits = |t: usize, free: f64| t as f64 * 0.1 + tune::FIT_MARGIN_MIB <= free;
        assert_eq!(advised_tokens(fits, 24_000.0, 60_508), 60_508);
    }

    #[test]
    fn the_planar_lines_say_which_way_the_resident_ledger_went() {
        use lemur::planar::{Made, Resident};
        let made = |resident| Made { layers: 48, positions: 121_700, bytes: 6 << 30, replaced: 11 << 30, values: 1, resident, ..Default::default() };
        assert_eq!(planar_ran_lines(&made(None), true).len(), 2, "no ledger read, no resident line");
        let all = planar_ran_lines(&made(Some(Resident::All { margin: 640 << 20 })), true);
        assert_eq!(all[1], "lemur: --warp-speed: resident long-document mode ran: every 4-bit expert is admitted beside both planes of the cache, 640 MiB over");
        assert_eq!(all[3], "lemur: warp audit: gear=wb05 mode=all mib=640");
        let hi = planar_ran_lines(&made(Some(Resident::HighPlane { margin: 3000 << 20 })), false);
        assert_eq!(hi[1], "lemur: --warp-speed: resident long-document mode ran: the cache's low planes were freed to admit every 4-bit expert, 3000 MiB over; decode reads the high planes alone, which is level 8's loss");
        let short = planar_ran_lines(&made(Some(Resident::Short { experts: 2048 << 20 })), true);
        assert_eq!(short[1], "lemur: --warp-speed: resident long-document mode did not fit: 2048 MiB more of 4-bit experts are admitted beside both planes of the cache, and the rest stay on the CPU");
        assert_eq!(short[3], "lemur: warp audit: gear=wb05 mode=short mib=2048");
    }

    #[test]
    fn a_saved_cache_names_the_expert_budget_only_where_it_changes_the_answer() {
        // The 30B on a 3090 fitted 18 GiB of experts on the save and 19 on the next run, free VRAM
        // having moved. In STRICT the CPU runs an expert to the card's bits, so where experts sit
        // cannot change the answer: the same flags must name the same cache. Under --warp-speed the
        // card's experts may be 4-bit and the CPU's Q8_0, so the budget run decides the answer.
        assert_eq!(experts_named(false, None, 18.0), experts_named(false, None, 19.0), "STRICT refuses its own cache when the fit drifts");
        assert_ne!(experts_named(false, Some(18.0), 18.0), experts_named(false, None, 18.0), "a budget asked for is not the one fitted");
        assert_ne!(experts_named(true, None, 18.0), experts_named(true, None, 19.0), "under warp a different expert budget is a different answer");
    }

    #[test]
    fn the_warp_banner_names_int8_attention_only_where_the_prompt_attends_in_int8() {
        // The 30B on a 3090: INT8_PROMPT_WINS names no row for its shape, so no prompt attends in int8.
        let moe = warp_on_line(3, WarpAt::Card { int8_attn_from: None, stored_from: None, sparse_from: None });
        assert!(moe.starts_with("lemur: --warp-speed is on, level 3: "), "scripts read the level here: {moe}");
        assert!(!moe.contains("attention scores") && !moe.contains("attends in int8"), "the 30B's banner names no int8 attention: {moe}");
        assert!(!moe.contains("on the CPU"), "a card run names no CPU gear: {moe}");
        let small = warp_on_line(3, WarpAt::Card { int8_attn_from: Some(4096), stored_from: None, sparse_from: None });
        assert!(small.contains("a prompt of 4096 tokens or more attends in int8 over an f16 cache"), "{small}");
        let asked = warp_on_line(3, WarpAt::Card { int8_attn_from: Some(0), stored_from: None, sparse_from: None });
        assert!(!asked.contains("stored"), "no stored keys, none named: {asked}");
        // Levels 9 and 10 past the planar length: int8 scores from stored keys with f16 P·V is what runs.
        let long = warp_on_line(9, WarpAt::Card { int8_attn_from: Some(3072), stored_from: Some(32768), sparse_from: Some(32768) });
        assert!(long.contains("(WB10), and from level 6 a prompt of 32768 tokens or more reads far blocks a page of 16 at a time where a sample of its rows puts little mass (WB11), and prompt and decode"), "{long}");
        let three = warp_on_line(3, WarpAt::Card { int8_attn_from: None, stored_from: Some(32768), sparse_from: None });
        assert!(three.contains("(WB10)") && !three.contains("WB11") && !three.contains("far blocks"), "below level 6 no far block is named: {three}");
        assert!(long.contains("a prompt of 32768 tokens or more scores in int8 from keys stored once with its P·V in f16 at every level (WB10)"), "{long}");
        assert!(asked.contains("every prompt attends in int8 over an f16 cache"), "{asked}");
        let cpu = warp_on_line(3, WarpAt::Cpu { rows: false, int8_scores: false });
        assert!(!cpu.contains("int8") && !cpu.contains("card"), "a CPU run with neither int8 gear names none: {cpu}");
        let cpu8 = warp_on_line(3, WarpAt::Cpu { rows: true, int8_scores: true });
        assert!(cpu8.contains("int8 rows") && cpu8.contains("int8 attention scores"), "{cpu8}");
    }

    #[test]
    fn the_warp_banner_says_a_long_prompt_gear_is_off_where_no_prompt_length_engages_it() {
        // At level 3 and up, a card whose f16 cache fits takes no planar length: usize::MAX stands for
        // "no prompt is long enough", and the banner said "a prompt of 18446744073709551615 tokens".
        let off = warp_on_line(9, WarpAt::Card { int8_attn_from: None, stored_from: Some(usize::MAX), sparse_from: Some(usize::MAX) });
        assert!(!off.contains(&usize::MAX.to_string()), "the sentinel is not a length: {off}");
        assert!(off.contains("int8 scoring from stored keys (WB10) is off"), "{off}");
        assert!(off.contains("reading far blocks a page at a time (WB11) is off"), "{off}");
        let every = warp_on_line(9, WarpAt::Card { int8_attn_from: None, stored_from: Some(0), sparse_from: Some(0) });
        assert!(!every.contains("a prompt of 0 tokens"), "{every}");
        assert!(every.contains("every prompt scores in int8 from keys stored once") && every.contains("from level 6 every prompt reads far blocks"), "{every}");
    }

    #[test]
    fn a_held_gear_is_named_only_where_the_sidecar_holds_its_section() {
        let held = proj_off_line(8, true);
        assert!(held.contains("off unless --warp-q4h"), "{held}");
        let absent = proj_off_line(8, false);
        assert!(!absent.contains("off unless"), "a sidecar with no proj.q4h holds nothing: {absent}");
        assert!(absent.contains("no proj.q4h in the .warp sidecar"), "{absent}");
        let held = experts_off_line(10, true);
        assert!(held.contains("off unless --warp-q4h-experts"), "{held}");
        let absent = experts_off_line(10, false);
        assert!(!absent.contains("off unless"), "a sidecar with no expert.q4h holds nothing: {absent}");
        assert!(absent.contains("no expert.q4h in the .warp sidecar"), "{absent}");
    }

    #[test]
    fn the_experts_line_says_which_ran_as_4_bit_on_the_card_and_which_as_q8_on_the_cpu() {
        const MIB: u64 = 1 << 20;
        let s = lemur::gpu::ExpertStats { chosen: 100, in_vram: 70, on_cpu: 30, held: 400, held_bytes: 6000 * MIB, asked_bytes: 6144 * MIB, q4: true, ..Default::default() };
        let line = experts_line(&s);
        for want in ["holding 400 as 4-bit (6000 of 6144 MiB asked)", "on the CPU 30 as Q8_0"] {
            assert!(line.contains(want), "the 4-bit mix is not legible, no {want:?} in {line:?}");
        }
        let q8 = experts_line(&lemur::gpu::ExpertStats { q4: false, ..s });
        assert!(!q8.contains("4-bit") && !q8.contains("Q8_0"), "a run without the 4-bit gear names a mix: {q8:?}");
    }

    fn run_args(args: &[&str]) -> RunArgs {
        let mut argv = vec!["lemur", "run", "--model", "m", "--prompt", "p"];
        argv.extend_from_slice(args);
        match parse_cli(argv.into_iter().map(String::from)).expect("parses").cmd {
            Cmd::Run(a) => a,
            _ => panic!("not run"),
        }
    }

    #[test]
    fn run_help_names_every_built_warp_level_up_to_the_highest() {
        let help = match parse_cli(["lemur", "run", "--help"].into_iter().map(String::from)) {
            Err(e) if e.kind() == clap::error::ErrorKind::DisplayHelp => e.to_string(),
            other => panic!("lemur run --help did not print help: {:?}", other.err()),
        };
        let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
        let built = format!("Built so far: 1 to {WARP_BUILT}");
        assert!(help.contains(&built), "--warp-speed's help does not say {built:?}:\n{help}");
        for level in 3..=WARP_BUILT {
            assert!(help.contains(&format!("level {level} ")), "--warp-speed's help does not describe level {level}:\n{help}");
        }
    }

    #[test]
    fn a_run_decodes_one_token_at_a_time_unless_asked_to_draft_because_drafting_is_the_slower() {
        assert!(!speculates(&run_args(&[])), "the default (strict) does not draft");
        assert!(!speculates(&run_args(&["--warp-speed"])), "nor does warp speed");
        assert!(!speculates(&run_args(&["--warp-speed=3"])), "at any level");
        assert!(speculates(&run_args(&["--speculate"])), "--speculate drafts");
        assert!(speculates(&run_args(&["--warp-speed", "--speculate"])), "under warp speed too");
        assert!(speculates(&run_args(&["--draft-model", "qwen3-0.6b"])), "a draft model drafts");
        assert!(!speculates(&run_args(&["--no-speculate"])), "--no-speculate is still accepted");
        assert!(!speculates(&run_args(&["--speculate", "--no-speculate"])), "and wins over --speculate");
        assert!(!speculates(&run_args(&["--draft-model", "qwen3-0.6b", "--no-speculate"])), "and over a draft model");
    }

    fn warp_of(args: &[&str]) -> Result<Option<WarpSpeed>, String> {
        let mut argv = vec!["lemur", "run", "--model", "m", "--prompt", "p"];
        argv.extend_from_slice(args);
        match parse_cli(argv.into_iter().map(String::from)).map_err(|e| e.to_string())?.cmd {
            Cmd::Run(a) => Ok(a.warp_speed),
            _ => Err("not run".into()),
        }
    }

    #[test]
    fn warp_speed_warp_and_fast_prompt_are_one_switch_whose_bare_form_is_today_s_int8() {
        assert_eq!(warp_of(&[]), Ok(None), "off by default");
        for spelling in ["--warp-speed", "--warp", "--fast-prompt"] {
            assert_eq!(warp_of(&[spelling]), Ok(Some(WarpSpeed::INT8)), "{spelling} alone");
        }
        assert_eq!(warp_of(&["--warp-speed=int8"]), Ok(Some(WarpSpeed::INT8)), "a level named");
        assert!(warp_of(&["--warp-speed=int5"]).is_err(), "a level that does not exist is refused");
        assert_eq!(warp_of(&["--warp-speed", "--raw"]).map(|w| w.is_some()), Ok(true), "a bare switch does not eat the next flag");
    }

    /// Level 6 (`intexp`, G15 W-L6a: the integer exp2 on the card and the CPU) is built: asked for by
    /// number or name it is level 6, not refused.
    #[test]
    fn warp_speed_six_is_the_integer_exp2_and_is_built() {
        for args in [&["--warp-speed=6"][..], &["--warp-speed", "6"], &["--warp-speed=intexp"]] {
            assert_eq!(warp_of(args), Ok(Some(WarpSpeed(6))), "{args:?}");
        }
    }

    #[test]
    fn level_8s_4_bit_projections_are_off_unless_warp_q4h_or_warp_a16_asks_by_flag_or_environment() {
        let none = |_: &str| None;
        let of = |args: &[&str], env: &dyn Fn(&str) -> Option<String>| warp_proj(&run_args(args), env);
        assert_eq!(of(&[], &none), WarpProj::Off, "the looping gear is off by default");
        assert_eq!(of(&["--warp-q4h"], &none), WarpProj::W4A4, "--warp-q4h takes the rows as level 8 built them");
        assert_eq!(of(&["--warp-a16"], &none), WarpProj::A16, "--warp-a16 takes them with the prompt in f32");
        assert_eq!(of(&["--warp-q4h", "--warp-a16"], &none), WarpProj::A16, "and wins over --warp-q4h");
        let q4h = |k: &str| (k == "LEMUR_WARP_Q4H").then(|| "1".to_string());
        let a16 = |k: &str| (k == "LEMUR_WARP_A16").then(|| "1".to_string());
        assert_eq!(of(&[], &q4h), WarpProj::W4A4, "a rail's child inherits LEMUR_WARP_Q4H=1");
        assert_eq!(of(&[], &a16), WarpProj::A16, "and LEMUR_WARP_A16=1");
        assert_eq!(of(&[], &|_: &str| Some("0".to_string())), WarpProj::Off, "only 1 turns a twin on");
    }

    /// A held level, as WARP_HELD would hold one that is built.
    const HELD_8: [WarpHeld; 1] = [WarpHeld { level: 8, why: "it has not yet been checked", tag: "unchecked", instead: 7 }];

    #[test]
    fn a_held_warp_level_is_refused_with_why_and_the_highest_level_to_pick_instead() {
        let e = warp_level_in("8", false, &HELD_8).expect_err("level 8 is held");
        assert_eq!(e, "--warp-speed=8 is held: it has not yet been checked. The highest level available is 7.");
        assert_eq!(warp_level_in("route4", false, &HELD_8), Err(e), "by name too");
        assert_eq!(warp_level_in("7", false, &HELD_8), Ok(WarpSpeed(7)), "the level below is not held");
    }

    #[test]
    fn a_held_warp_level_runs_when_lemur_warp_held_is_1() {
        assert_eq!(warp_level_in("8", true, &HELD_8), Ok(WarpSpeed(8)));
        let unbuilt = (WARP_BUILT + 1).to_string();
        assert!(warp_level_in(&unbuilt, true, &HELD_8).is_err(), "a level not built stays refused");
        let line = held_line_in(WarpSpeed(8), &HELD_8).expect("level 8 says it is held");
        assert!(line.contains("warp level 8 is held") && line.contains("checked") && line.contains("LEMUR_WARP_HELD=1"), "{line}");
        assert_eq!(held_line_in(WarpSpeed(7), &HELD_8), None, "a level not held says nothing");
    }

    #[test]
    fn with_no_card_visible_a_file_placement_runs_on_the_cpu_and_a_vram_flag_is_refused() {
        let file = tune::Placement { vram: 28, ssd: 0, experts_gib: 0, threads: 6 };
        let (p, note) = without_a_card(file, false, || false).unwrap();
        assert_eq!((p.vram, p.ssd, p.experts_gib, p.threads), (0, 0, 0, 6), "every layer on the CPU, the file's threads kept");
        assert_eq!(note, Some(NO_CARD));
        let refused = without_a_card(file, true, || false).unwrap_err();
        assert_eq!(refused, "lemur: --vram 28 puts layers on a card, and none is visible (CUDA_VISIBLE_DEVICES hides them all, or there is no driver): --vram 0 runs on the CPU");
        let experts = tune::Placement { vram: 0, ssd: 0, experts_gib: 4, threads: 0 };
        assert_eq!(without_a_card(experts, false, || false).unwrap().0.experts_gib, 0, "experts on the card fall back too");
        let (kept, quiet) = without_a_card(file, false, || true).unwrap();
        assert_eq!((kept.vram, quiet), (28, None), "with a card the placement stands, silently");
        let cpu = tune::Placement { vram: 0, ssd: 2, experts_gib: 0, threads: 0 };
        let (same, none) = without_a_card(cpu, true, || panic!("a placement needing no card never asks")).unwrap();
        assert_eq!((same.ssd, none), (2, None));
    }

    #[test]
    fn the_timing_line_gives_ready_to_first_token_to_the_microsecond() {
        let line = timing_line(std::time::Duration::from_micros(5_347), "— (one token)");
        assert_eq!(line, "lemur: timing — ready → first token 0.005347 s, decode — (one token)");
    }

    #[test]
    fn a_chat_prompt_s_line_gives_its_tokens_first_token_decode_and_the_experts_it_moved() {
        let first = std::time::Duration::from_micros(410_250);
        let moved = lemur::gpu::ExpertStats { copied_in: 812, copied_bytes: 2_101 << 20, uploaded: 1_210, uploaded_bytes: 5_789 << 20, for_a_chunk: 3, on_cpu: 40, evicted: 0, ..Default::default() };
        assert_eq!(
            chat_line(2, 240, first, "75.2 tok/s over 23 tokens", Some(&moved)),
            "lemur: chat prompt 2 — 240 tokens · first token 0.410250 s · decode 75.2 tok/s over 23 tokens · experts copied in 812, for one chunk 3, on the CPU 40, uploaded 1210 (5789 MiB), evicted 0"
        );
        assert_eq!(
            chat_line(1, 7, first, "— (one token)", None),
            "lemur: chat prompt 1 — 7 tokens · first token 0.410250 s · decode — (one token)",
            "no expert budget: no experts part"
        );
    }

    #[test]
    fn int8_prompt_attention_everywhere_is_off_unless_warp_int8_attn_asks_by_flag_or_environment() {
        let none = |_: &str| None;
        assert!(!warp_int8_attn(&run_args(&[]), none), "off: int8 only where it was measured to win");
        assert!(!warp_int8_attn(&run_args(&["--warp-speed=3"]), none), "a level alone does not ask");
        assert!(warp_int8_attn(&run_args(&["--warp-int8-attn"]), none));
        assert!(warp_int8_attn(&run_args(&[]), |k: &str| (k == "LEMUR_WARP_INT8_ATTN").then(|| "1".to_string())));
        assert!(!warp_int8_attn(&run_args(&[]), |_: &str| Some("0".to_string())), "only 1 turns the twin on");
    }

    #[test]
    fn level_10s_rotated_experts_are_off_unless_warp_q4h_experts_asks_by_flag_or_environment() {
        let none = |_: &str| None;
        assert!(!warp_q4h_experts(&run_args(&[]), none), "held by default: not yet checked for looping");
        assert!(!warp_q4h_experts(&run_args(&["--warp-q4h"]), none), "--warp-q4h is the projections' gear, not the experts'");
        assert!(warp_q4h_experts(&run_args(&["--warp-q4h-experts"]), none));
        assert!(warp_q4h_experts(&run_args(&[]), |k: &str| (k == "LEMUR_WARP_Q4H_EXPERTS").then(|| "1".to_string())));
        assert!(!warp_q4h_experts(&run_args(&[]), |_: &str| Some("0".to_string())), "only 1 turns the twin on");
    }

    #[test]
    fn level_7s_teal_thresholds_are_off_unless_warp_teal_asks_by_flag_or_environment() {
        let none = |_: &str| None;
        assert!(!warp_teal(&run_args(&[]), none), "TEAL is off by default: it makes some answers loop");
        assert!(warp_teal(&run_args(&["--warp-teal"]), none));
        assert!(warp_teal(&run_args(&[]), |k: &str| (k == "LEMUR_WARP_TEAL").then(|| "1".to_string())), "a rail's child inherits LEMUR_WARP_TEAL=1");
        assert!(!warp_teal(&run_args(&[]), |_: &str| Some("0".to_string())), "only 1 turns the twin on");
    }

    #[test]
    fn level_4s_act_clip_scales_are_off_unless_warp_clip_asks_by_flag_or_environment() {
        let none = |_: &str| None;
        assert!(!warp_clip(&run_args(&[]), none), "act.clip is off by default: it makes some answers loop");
        assert!(warp_clip(&run_args(&["--warp-clip"]), none));
        assert!(warp_clip(&run_args(&[]), |k: &str| (k == "LEMUR_WARP_CLIP").then(|| "1".to_string())), "a rail's child inherits LEMUR_WARP_CLIP=1");
        assert!(!warp_clip(&run_args(&[]), |_: &str| Some("0".to_string())), "only 1 turns the twin on");
    }

    #[test]
    fn run_help_lists_the_held_gears_with_their_flags_and_never_the_way_past_a_held_level() {
        let help = match parse_cli(["lemur", "run", "--help"].into_iter().map(String::from)) {
            Err(e) => e.to_string().split_whitespace().collect::<Vec<_>>().join(" "),
            Ok(_) => panic!("lemur run --help did not print help"),
        };
        assert!(help.contains("Held gears, off at every level unless asked: proj.q4h (--warp-q4h: its 4-bit projections make some answers loop); act.teal (--warp-teal: its thresholds make some answers loop); expert.q4h (--warp-q4h-experts: its rotated 4-bit experts are not yet checked for looping answers); act.clip (--warp-clip: its static prompt scales make some answers loop)."), "{help}");
        assert!(help.contains(&format!("Built so far: 1 to {WARP_BUILT}")), "{help}");
        assert!(!help.contains("held: 8"), "level 8 is not held: its looping gear is");
        assert!(!help.contains("LEMUR_WARP_HELD"), "the way past a held level is ours, not the help's");
    }

    #[test]
    fn warp_speed_takes_a_level_from_1_to_10_after_an_equals_or_as_the_next_bare_number() {
        assert_eq!(WarpSpeed::INT8, WarpSpeed(1), "today's int8 is level 1");
        for args in [&["--warp-speed=1"][..], &["--warp-speed", "1"], &["--warp", "1"], &["--fast-prompt=1"]] {
            assert_eq!(warp_of(args), Ok(Some(WarpSpeed(1))), "{args:?}");
        }
        for level in (1..=10).filter(|&l| warp_is_built(l)) {
            match warp_held(level) {
                None => assert_eq!(warp_of(&["--warp-speed", &level.to_string()]), Ok(Some(WarpSpeed(level))), "level {level} is built"),
                Some(_) => assert!(warp_of(&["--warp-speed", &level.to_string()]).expect_err("held").contains("is held")),
            }
        }
        for level in (1..=10).filter(|&l| !warp_is_built(l)) {
            let e = warp_of(&["--warp-speed", &level.to_string()]).expect_err("a level not built yet");
            assert!(e.contains(&format!("warp level {level} is not built yet")), "{level}: {e}");
            assert!(warp_of(&[&format!("--warp-speed={level}")]).is_err(), "={level} is refused too");
        }
        // Every level has a name (docs/WARP_GEARBOX.md §5); a named level not built is refused by name.
        let names = ["int8", "int8-cpu", "int8-attn", "route6", "int4", "intexp", "prune", "route4", "int8-pv", "max"];
        for (n, name) in (1..=10u8).zip(names) {
            match warp_of(&[&format!("--warp-speed={name}")]) {
                Ok(got) if warp_is_built(n) && warp_held(n).is_none() => assert_eq!(got, Some(WarpSpeed(n)), "{name} is level {n}"),
                Err(e) if warp_held(n).is_some() && warp_is_built(n) => assert!(e.contains(&format!("--warp-speed={n} is held")), "{name}: {e}"),
                Err(e) if !warp_is_built(n) => assert!(e.contains(&format!("warp level {n} is not built yet")), "{name}: {e}"),
                other => panic!("{name} (level {n}, built to {WARP_BUILT}): {other:?}"),
            }
        }
        assert_eq!(warp_of(&["--warp-speed=int4"]), Ok(Some(WarpSpeed(5))), "int4 is level 5, the 4-bit experts");
        // Level 7 (prune: REAP and TEAL) is built, on top of level 6.
        assert_eq!(warp_of(&["--warp-speed=prune"]), Ok(Some(WarpSpeed(7))), "prune is level 7");
        assert_eq!(warp_of(&["--warp-speed", "7"]), Ok(Some(WarpSpeed(7))));
        assert_eq!(warp_of(&["--warp-speed=intexp"]), Ok(Some(WarpSpeed(6))), "intexp, below it, is built");
        // Level 8 (route4: top-k 4 with LDA, and the projections as rotated 4-bit rows) is built, and held.
        assert_eq!(warp_of(&["--warp-speed=route4"]), Ok(Some(WarpSpeed(8))), "route4 is level 8, and not held");
        assert_eq!(warp_of(&["--warp-speed", "8"]), Ok(Some(WarpSpeed(8))));
        // Level 9 (int8-pv: u8 P x i8 V, TEAL's 40% on the 0.6B's CPU decode, gate rerouting) is built,
        // and not held: with the held gears off it passed the sense rail on the 0.6B's card (0 of 69
        // degenerate, PPL +0.8% judged, EXACT 40 of 40).
        assert_eq!(warp_of(&["--warp-speed=int8-pv"]), Ok(Some(WarpSpeed(9))), "int8-pv is level 9, and not held");
        assert_eq!(warp_of(&["--warp-speed", "9"]), Ok(Some(WarpSpeed(9))));
        assert_eq!(held_line(WarpSpeed(9)), None, "level 9 runs without a held line");
        for bad in ["0", "11", "-1"] {
            let e = warp_of(&[&format!("--warp-speed={bad}")]).expect_err(bad);
            assert!(e.contains("1 to 10"), "{bad}: {e}");
        }
        // A space-separated value is taken only when it is a bare number: never a flag, never a word.
        assert_eq!(warp_of(&["--warp-speed", "--kv-f32"]).map(|w| w.is_some()), Ok(true), "the next flag is not a level");
        assert!(warp_of(&["--warp-speed", "int8"]).is_err(), "a word after a space is not a level, and run takes no positional");
    }
}
