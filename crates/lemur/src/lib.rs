//! lemur — an LLM runtime that decides where every tensor of a model lives.
//!
//! Three tiers: VRAM (`place_in_vram`), RAM (the default — the mapped file, resident once read) and
//! the SSD (`place_on_ssd` — released after every use, so every token reads it again).

pub mod gguf;
pub mod gpu;
pub mod attn8;
pub mod census;
pub mod clip;
pub mod head_sketch;
pub mod kernel_cache;
pub mod kv_file;
pub mod kv_pack;
pub mod kv_region;
pub mod layer_drop;
pub mod lda;
pub mod planar;
pub mod planar_prefill;
pub mod planar_read;
pub mod prefault;
pub mod reap;
pub mod teal;
pub mod q4;
pub mod q4h;
pub mod q4_body;
pub mod q4_stream;
pub mod quant;
pub mod qwen3;
pub mod slice8;
pub mod dhalf;
pub mod threads;
pub mod tokenizer;
pub mod warp_pack;

use memmap2::Mmap;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};

pub struct Model {
    pub path: PathBuf,
    file: std::fs::File,
    /// Maps the experts' pages ahead of a run that copies them to the card. Declared before `map`
    /// so it is stopped and joined before the mapping goes.
    prefault: Option<prefault::Prefault>,
    map: Mmap,
    pub gguf: gguf::Gguf,
    pub net: qwen3::Qwen3,
    pub tok: tokenizer::Tokenizer,
    gpu: Option<gpu::Gpu>,
    vram_layers: usize,
    ssd_layers: usize,
    /// VRAM bytes given to a MoE's experts; 0 is none.
    expert_budget: u64,
    /// Bytes of the experts in the card's layers, set with `expert_budget` by `cache_experts_in_vram`.
    expert_total: u64,
    /// Where the experts' use counts are read and written; None keeps none.
    experts_file: Option<PathBuf>,
    /// Lay every expert out split in pinned RAM at load ([`gpu::Gpu::pin_experts`]); off unless asked.
    pin_experts: bool,
    /// Byte ranges of the file released after every token, page-aligned inward.
    ssd_ranges: Vec<(usize, usize)>,
    /// What the CPU layers' KV cache stores.
    kv: qwen3::KvType,
    /// How many prompt tokens a run was told to read at once (`set_prompt_chunk`); None is the default.
    prompt_chunk: Option<usize>,
    /// The dense matrices packed for the CPU's 8-bit prompt, once a run reads its prompt there.
    packs: std::sync::OnceLock<Option<qwen3::CpuPacks>>,
    /// Greedy generation drafts by prompt lookup and verifies on the card (`set_speculate`); off.
    speculate: bool,
    /// The level the experts a token runs under warp report (`warp_route`, `routing_level`), where
    /// fewer than a layer's own.
    routed: Option<u8>,
    /// The held gears (`HELD_GEARS`) whose sections the sidecar holds, at their levels: off unless
    /// asked for, so the run reports their level and says which level's arithmetic ran.
    held: Vec<(u8, &'static str)>,
    /// Whether the card's experts took the sidecar's rotated 4-bit rows (`warp_rotated_experts`).
    experts_q4h_took: bool,
    /// Whether TEAL is held: the sidecar holds act.teal and --warp-teal did not ask (`warp_prune`).
    teal_held: bool,
    /// How level 8 and up take the sidecar's rotated 4-bit projections (`set_warp_proj`).
    proj: WarpProj,
    /// Whether level 7 and up take the sidecar's TEAL thresholds (`set_warp_teal`): off.
    teal_on: bool,
    /// Whether `warp` will be asked for after placement (`plan_warp`), so the card compiles warp's
    /// kernels once, at placement.
    warp_planned: bool,
    /// Whether level 10 takes a MoE model's rotated 4-bit experts (`set_warp_q4h_experts`): off.
    experts_q4h_on: bool,
    /// Whether level 4 and up round the prompt at the sidecar's static act.clip scales (`set_warp_clip`): off.
    clip_on: bool,
    /// The card's experts run in 4 bits from the sidecar (`warp_experts`): warp level 5.
    q4: bool,
    /// MoE layers pruned by the sidecar's keep-lists (`warp_prune`, REAP): warp level 7.
    pruned: usize,
    /// The sidecar's TEAL thresholds (`warp_prune`), which `pack_for_cpu` makes decode use: level 7.
    teal: Option<teal::Teal>,
    /// A smaller model drafting for this one (`set_draft`), in place of prompt lookup.
    draft: Option<Box<Model>>,
    /// The prompt length from which warp level 3 and up rewrite the cache as planar int8
    /// (`set_warp_planar_from`).
    planar_from: usize,
    /// The length of the prompt this run will read (`set_prompt_len`), where the caller knows it.
    prompt_len: Option<usize>,
    /// The planar quantiser's sub-gears (`set_warp_planar_gears`): both off.
    planar_gears: planar::Gears,
    /// What the last prompt's cache became when it went planar (`planar_ran`).
    planar_made: std::sync::Mutex<Option<planar::Made>>,
    /// What the last prompt's int8 scores read from keys rounded once a segment (`stored_keys_ran`).
    stored_keys: std::sync::Mutex<Option<planar_prefill::StoredKeys>>,
    /// Where the last prompt did not get WB10's keys' room (`stored_keys_refused`).
    stored_refused: std::sync::Mutex<Option<planar_prefill::StoredRefused>>,
    /// What the last run's decode reads over the planar cache did (`planar_read_ran`).
    planar_read: std::sync::Mutex<Option<planar_read::Ran>>,
    /// Where a prompt's cache is saved to and loaded from (`set_kv_file`, WB02).
    kv_file: KvFile,
}

/// A run's saved-cache files (`kv_file`): saved after the prompt, loaded before it, under `build`.
/// `note` is what the last prompt did with them, for the run's report.
#[derive(Default)]
struct KvFile {
    save: Option<PathBuf>,
    load: Option<PathBuf>,
    named: Vec<(String, String)>,
    note: std::sync::Mutex<Vec<String>>,
    /// Prompt tokens handed to the layers since the model opened, counted at each prompt path.
    read: std::sync::atomic::AtomicUsize,
}

/// The prompt length from which warp level 3 and up decode from the planar int8 cache (WB04).
/// UNDECIDED: the design gates it on the length WB01 measures it to pay from; until that run, the
/// native training context, past which every long-document row sits.
pub const PLANAR_FROM: usize = 32_768;

/// Positions the card reads a prompt at once: what the run was told, or else the larger of the
/// default and the card's `floor`.
fn card_chunk(told: Option<usize>, floor: usize) -> usize {
    told.unwrap_or_else(|| (DEFAULT_PROMPT_CHUNK as usize).max(floor))
}

/// Whether a warp card reads a MoE prompt of `prompt` tokens in one chunk (prompt.whole, level 1),
/// given `budget` bytes of VRAM for experts out of the `experts` bytes the card's layers hold.
/// A card holding every expert, or none, keeps the default chunks. Otherwise the cap is
/// WHOLE_PROMPT_TOKENS over the share of the experts the budget holds, at most WHOLE_PROMPT_MAX:
/// the less a card holds, the more one chunk saves, since an expert fewer than GEMM_MIN rows of a
/// chunk chose runs on the CPU or is copied again for the next chunk, and one chunk gives it more rows.
pub fn whole_prompt(prompt: usize, budget: u64, experts: u64) -> bool {
    if budget == 0 || budget >= experts {
        return false;
    }
    let cap = (WHOLE_PROMPT_TOKENS as u128 * experts as u128 / budget as u128).min(WHOLE_PROMPT_MAX as u128);
    prompt as u128 <= cap
}

/// prompt.whole's cap at a budget that holds every expert (`whole_prompt`): fitted to the 30B at WARP
/// level 1, where one chunk was faster at 9,665 tokens and slower at 13,930 on a 3090 holding 73% of
/// its experts.
pub const WHOLE_PROMPT_TOKENS: usize = 7_100;

/// The longest prompt prompt.whole reads in one chunk: past the longest the 30B was measured at
/// (20,895 tokens), the default chunks.
pub const WHOLE_PROMPT_MAX: usize = 21_000;

/// What `Model::warp_prune` did: G24 at --warp level 7.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Pruned {
    /// MoE layers that route among their kept experts alone, and how many of how many experts
    /// the first of them keeps.
    pub layers: usize,
    pub kept: usize,
    pub experts: usize,
    /// The share in percent of TEAL's thresholds decode on the CPU takes at this level (a dense model
    /// whose sidecar has that set, and TEAL asked for: 25 from level 7, 40 from level 9), from
    /// `teal::Teal::percent_for`.
    pub teal: Option<u8>,
    /// A dense model at level 7 and up left TEAL off (`set_warp_teal`), for the run to say.
    pub teal_off: bool,
    /// What a sidecar lacked, for the run to say: the sections `warp-pack --calib` writes.
    pub missing: Vec<&'static str>,
}

/// The calibrated `.warp` sections warp's pruning gear (G24, `Model::warp_prune`) reads at `level`
/// on a MoE model (`moe`) or a dense one: none below level 7; from 7 a MoE model's REAP keep-lists
/// or, where `teal` asks (a held gear: `HELD_GEARS`), a dense model's TEAL thresholds. No level drops the sidecar's `layer.drop` layer: on the 0.6B
/// it cost level 10 +29 PPL points and 8 exact answers, so it rides no level until it is proven.
fn prune_sections(level: u8, moe: bool, teal: bool) -> Vec<&'static str> {
    match (level >= 7, moe, teal) {
        (false, ..) => Vec::new(),
        (true, true, _) => vec![reap::SECTION],
        (true, false, true) => vec![teal::SECTION],
        (true, false, false) => Vec::new(),
    }
}

/// How many prompt tokens a run reads at once unless told otherwise.
pub const DEFAULT_PROMPT_CHUNK: u32 = 64;

/// The fewest prompt tokens a MoE model in VRAM reads at once: each chunk copies the experts the
/// cache does not hold to the card once, so a chunk must be long enough to pay for the copies.
/// Past two chunks of it, `gpu_prompt_chunk` rounds it up to whole waves of attention blocks on the card.
pub const MOE_PROMPT_CHUNK: usize = 1024;

/// The fewest prompt tokens a dense model in VRAM reads at once: each chunk reads every weight once,
/// and two chunks of 268 read at the rate of one 268-token prompt, so a 535-token page is one chunk.
/// The buffers are sized to the prompt, so a short one pays nothing for the long limit.
pub const DENSE_PROMPT_CHUNK: usize = 1024;

/// The highest warp level built (`Model::warp`); levels run 1 to 10 and the rest are refused.
pub const WARP_BUILT: u8 = 10;

/// A warp level switched off for users: why, in one sentence, a word for the help, and the
/// highest level a person can pick instead. `LEMUR_WARP_HELD=1` runs it anyway, for measuring a fix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarpHeld {
    pub level: u8,
    pub why: &'static str,
    pub tag: &'static str,
    pub instead: u8,
}

/// The held warp levels: refused until checked. A gear that loops is held in `HELD_GEARS` instead.
pub const WARP_HELD: [WarpHeld; 0] = [];

/// A warp gear that makes some answers loop: off at every level unless `flag` (or its environment
/// twin, `env`) asks for it. `section` is the `.warp` sidecar section it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeldGear {
    pub section: &'static str,
    pub why: &'static str,
    pub flag: &'static str,
    pub env: &'static str,
}

/// The held gears: level 8's rotated 4-bit projections, level 7's TEAL thresholds, level 10's
/// rotated 4-bit experts on a MoE model, and level 4's static prompt scales.
pub const HELD_GEARS: [HeldGear; 4] = [
    HeldGear { section: q4h::SECTION, why: "its 4-bit projections make some answers loop", flag: "--warp-q4h", env: "LEMUR_WARP_Q4H" },
    HeldGear { section: teal::SECTION, why: "its thresholds make some answers loop", flag: "--warp-teal", env: "LEMUR_WARP_TEAL" },
    HeldGear { section: q4h::EXPERT_SECTION, why: "its rotated 4-bit experts are not yet checked for looping answers", flag: "--warp-q4h-experts", env: "LEMUR_WARP_Q4H_EXPERTS" },
    HeldGear { section: clip::SECTION, why: "its static prompt scales make some answers loop", flag: "--warp-clip", env: "LEMUR_WARP_CLIP" },
];

/// What level 4 did with the sidecar's static prompt scales (`Model::warp_clip`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticScales {
    /// Held: not asked for (`set_warp_clip`), so each prompt token keeps its own int8 scale.
    Held,
    /// Taken: how many norms took a scale (0 with no act.clip section).
    Took(usize),
}

/// What level 10 did with a MoE model's rotated 4-bit experts (`Model::warp_rotated_experts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertsQ4h {
    /// Held: not asked for (`set_warp_q4h_experts`), so the experts stay as level 9's.
    Held,
    /// Taken: how many matrices the sidecar's expert.q4h gave (0 with no such section).
    Took(usize),
}

/// Whether level 10 takes a MoE model's rotated 4-bit experts (expert.q4h, `HELD_GEARS`): None where
/// the gear does not apply (below level 10, a dense model, no card), else whether it is taken.
fn experts_q4h_gear(level: u8, moe: bool, on_card: bool, asked: bool) -> Option<bool> {
    (level >= 10 && moe && on_card).then_some(asked)
}

/// Whether warp level `level` is held, and why.
pub fn warp_held(level: u8) -> Option<&'static WarpHeld> {
    WARP_HELD.iter().find(|h| h.level == level)
}

/// How warp level 8 and up take the `.warp` sidecar's rotated 4-bit projections (`proj.q4h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WarpProj {
    /// Not taken, the default, because they make some answers loop: the projections stay level 7's
    /// int8; the experts' 4-bit rows and top-k routing are unchanged.
    #[default]
    Off,
    /// The prompt against 4-bit tokens on int4 tensor cores, decode one f32 token at a time.
    W4A4,
    /// The prompt too one f32 token at a time (W4A16): down and the experts keep their int8 GEMM.
    A16,
}

/// Whether warp level `level` is built: 1 to `WARP_BUILT`.
pub fn warp_is_built(level: u8) -> bool {
    (1..=WARP_BUILT).contains(&level)
}

/// The level G09's fewer experts a token report, where a MoE layer trained with `own` runs `k`:
/// level 8's k (the 30B's 4 of 8) where it is fewer than level 4's, else level 4's gear, else none.
fn routing_level(k: usize, own: usize) -> u8 {
    let eight = qwen3::Qwen3::warp_k(8, own);
    match k {
        k if k >= own => 0,
        k if k <= eight && eight < qwen3::Qwen3::warp_k(4, own) => 8,
        _ => 4,
    }
}

/// The CPU's own gears, where every layer runs on it (`Model::warp_level`'s cpu_only): what the walk in
/// `cpu_level` asks of each level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct CpuGears {
    /// AVX-VNNI (`quant::Packed8::available`): level 3's int8 attention scores can run.
    vnni: bool,
    /// They do run: AVX-VNNI and --warp-int8-attn (`qwen3::cpu_int8_attn`); otherwise held.
    int8: bool,
    /// Level 9's int8 P x V in the prompt's attention: AVX-VNNI and heads a multiple of 8.
    pv8: bool,
    /// G10's rows, where the packing makes them (`qwen3::Qwen3::cpu_rows_engage`): level 2.
    rows: bool,
    /// The sidecar's TEAL thresholds for level 7 (25%) and level 9 (40%), where decode engages them.
    teal7: bool,
    teal9: bool,
}

/// The highest level at or below `asked` whose gear the CPU runs: 10's first-order exponentials
/// (`qwen3::softmax_s`) and 6's integer exponentials (`softmax_q`) run in every CPU prompt; 9 runs
/// int8 P x V or TEAL's 40%; 7 TEAL's 25%; 3 the int8 scores; 2 G10's rows; 1 the warp softmax.
fn cpu_level(asked: u8, g: CpuGears) -> u8 {
    let runs = |level: u8| match level {
        10 | 6 | 1 => true,
        9 => g.pv8 || g.teal9,
        7 => g.teal7,
        3 => g.int8,
        2 => g.rows,
        _ => false,
    };
    (1..=asked).rev().find(|&l| runs(l)).unwrap_or(0)
}

/// The level whose matmul the experts the CPU runs beside a card take, the CPU's level being `cpu`
/// (`quant::matmul_expert`): level 1's int8 blocks from 1, none at 0. No level above 1 changes an
/// expert's matmul: level 2's rows re-rounded the whole expert on every call (runs/gearbox/DECISIONS.md).
fn expert_cpu_level(cpu: u8) -> u8 {
    cpu.min(1)
}

/// The CPU's held gears at `asked` (`HELD_GEARS`' sense: present, off unless a flag asks).
/// `teal_held`: the sidecar holds act.teal and --warp-teal did not ask for it.
fn cpu_held(asked: u8, g: CpuGears, teal_held: bool) -> Vec<(u8, &'static str)> {
    let mut held = Vec::new();
    if asked >= 3 && g.vnni && !g.int8 {
        held.push((3, CPU_INT8_HELD));
    }
    for level in [7, 9] {
        if teal_held && asked >= level {
            held.push((level, teal::SECTION));
        }
    }
    held
}

/// What a run names as held where the CPU prompt's int8 attention scores are.
const CPU_INT8_HELD: &str = "the CPU's int8 attention scores";

/// The level a run reports, and the level whose arithmetic it ran where the two differ: the level
/// that `ran` (its highest gear that runs), or higher, a gear `held` at its level (present in the
/// sidecar, off unless asked for: `HELD_GEARS`), whichever is higher (LEAD ruling: a held gear keeps
/// its level's name, and the run says what ran beside it).
fn reported_level(ran: u8, held: &[(u8, &'static str)]) -> (u8, Option<u8>) {
    match held.iter().map(|&(l, _)| l).max() {
        Some(h) if h > ran => (h, Some(ran)),
        _ => (ran, None),
    }
}

/// The error for a level that is not built.
fn not_built(level: u8) -> String {
    format!("warp level {level} is not built: the levels built are 1 to {WARP_BUILT}")
}

impl Drop for Model {
    /// The card's warm copier reads the mapping, which goes before `gpu` does: it stops first.
    fn drop(&mut self) {
        if let Some(g) = &self.gpu {
            g.warm_stop();
        }
    }
}

impl Model {
    /// Map the file and read its tables. The weights are not read: they page in as they are used.
    pub fn open(path: &Path) -> Result<Model, String> {
        threads::init();
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        // SAFETY: the file is opened read-only and the map is never written through.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| format!("{}: mmap: {e}", path.display()))?;
        let gguf = gguf::parse(&map).map_err(|e| format!("{}: {e}", path.display()))?;
        let net = qwen3::Qwen3::from_gguf(&gguf)?;
        let tok = tokenizer::Tokenizer::from_gguf(&gguf)?;
        Ok(Model {
            path: path.to_path_buf(),
            file,
            prefault: None,
            map,
            gguf,
            net,
            tok,
            gpu: None,
            vram_layers: 0,
            ssd_layers: 0,
            expert_budget: 0,
            expert_total: 0,
            experts_file: Some(path.with_extension("experts.json")),
            pin_experts: false,
            ssd_ranges: Vec::new(),
            kv: qwen3::KvType::default(),
            prompt_chunk: None,
            packs: std::sync::OnceLock::new(),
            speculate: false,
            routed: None,
            held: Vec::new(),
            experts_q4h_took: false,
            teal_held: false,
            proj: WarpProj::default(),
            teal_on: false,
            warp_planned: false,
            experts_q4h_on: false,
            clip_on: false,
            q4: false,
            pruned: 0,
            teal: None,
            draft: None,
            planar_from: PLANAR_FROM,
            prompt_len: None,
            planar_gears: planar::Gears::default(),
            planar_made: std::sync::Mutex::new(None),
            stored_keys: std::sync::Mutex::new(None),
            stored_refused: std::sync::Mutex::new(None),
            planar_read: std::sync::Mutex::new(None),
            kv_file: KvFile::default(),
        })
    }

    /// Draft greedy generation with `draft`, a smaller model with the same vocabulary, wholly in VRAM,
    /// in place of prompt lookup: it proposes the tokens it would pick and this model keeps those it
    /// would pick too. The text is the same; whether it is faster depends on how often they agree.
    pub fn set_draft(&mut self, mut draft: Model) -> Result<(), String> {
        if draft.net.cfg.vocab != self.net.cfg.vocab {
            return Err(format!("the draft model has {} tokens and this one {}: a draft must share the vocabulary", draft.net.cfg.vocab, self.net.cfg.vocab));
        }
        let layers = draft.net.cfg.n_layer;
        draft.place_in_vram(layers, true)?;
        self.draft = Some(Box::new(draft));
        Ok(())
    }

    /// With every layer on the CPU, pack a dense model's Q8_0 matrices eight rows at a time
    /// (`qwen3::Qwen3::pack_for_cpu`), once: call it after placing the model and before timing, or
    /// the first prompt pays for it. The prompt and decode then read the packing and never the
    /// matrices' rows in the file, so this process's pages of those rows are dropped: the map stays,
    /// and a later read would fault them back from the page cache. The packing is the same size as
    /// the rows it replaces. Returns the bytes packed: 0 where nothing is (layers elsewhere, a model
    /// with experts, a CPU without AVX-VNNI).
    pub fn pack_for_cpu(&self) -> usize {
        if self.gpu.is_some() || !self.ssd_ranges.is_empty() {
            return 0;
        }
        let packs = self.packs.get_or_init(|| {
            let page = page_size();
            // Each matrix's pages go as soon as it is packed, so the peak holds one matrix twice, not all.
            // From level 7 decode takes TEAL's thresholds (`warp_prune` read them): 25%, and 40% from level 9.
            let teal = self.teal.clone().filter(|_| qwen3::cpu_warp_level() >= 7);
            self.net.pack_for_cpu_releasing(&self.map, teal, &mut |off, len| {
                // inward, so a neighbouring tensor's pages are left alone
                let (start, end) = (off.div_ceil(page) * page, (off + len) / page * page);
                if end > start {
                    // SAFETY: the range lies inside our read-only shared file mapping. MADV_DONTNEED
                    // on it drops our page-table entries only; a read would fault them back in.
                    unsafe { libc::madvise(self.map.as_ptr().add(start) as *mut libc::c_void, end - start, libc::MADV_DONTNEED) };
                }
            })
        });
        packs.as_ref().map_or(0, qwen3::CpuPacks::bytes)
    }

    /// Run the first `n` layers whole on the GPU, their weights and KV cache in VRAM (and the
    /// output head too, when `n` covers every layer). Returns the weight bytes copied. `n = 0`
    /// places nothing and touches no GPU.
    ///
    /// `head` puts the output norm and head in VRAM as well, whatever `n` is: the last CPU layer's
    /// hidden state crosses to the card and only the logits come back.
    pub fn place_in_vram(&mut self, n: usize, head: bool) -> Result<u64, String> {
        let layers = self.net.cfg.n_layer;
        if n + self.ssd_layers > layers {
            return Err(format!("--vram {n} with --ssd {}: this model has {layers} layers", self.ssd_layers));
        }
        if n == 0 && !head {
            self.gpu = None;
            self.vram_layers = 0;
            return Ok(0);
        }
        let g = gpu::Gpu::place_with(&self.map, &self.net, n, head, self.warp_planned)?;
        let b = g.placed_bytes;
        self.gpu = Some(g);
        self.vram_layers = n;
        Ok(b)
    }

    /// Give a MoE model's experts up to `bytes` of VRAM, filled as tokens choose experts. The counts
    /// earlier runs left in `experts_file` are carried and saved with this run's, and choose nothing:
    /// copying them in first, or letting them decide what stays, made a run slower on a 3090 and a
    /// 3060 alike. Needs the MoE layers placed with `place_in_vram`; `0` is no expert cache.
    pub fn cache_experts_in_vram(&mut self, bytes: u64) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        if self.net.moe_layers().is_empty() {
            return Err("--vram-experts: this model has no experts".into());
        }
        let g = self.gpu.as_ref().ok_or("--vram-experts needs the MoE layers in VRAM: give --vram")?;
        let prior = match &self.experts_file {
            None => None,
            Some(f) => match std::fs::read(f) {
                Ok(b) => Some(read_uses(&b).map_err(|e| format!("{}: {e}", f.display()))?),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => return Err(format!("{}: {e}", f.display())),
            },
        };
        let ranges: Vec<(usize, usize)> = (self.net.layers.iter().take(self.vram_layers))
            .filter_map(|l| if let qwen3::Ffn::Moe(m) = &l.ffn { Some([m.gate, m.up, m.down]) } else { None })
            .flatten()
            .map(|t| (t.offset, t.bytes()))
            .collect();
        // Experts the budget cannot all hold are copied during the run: when asked (set_pin_experts),
        // lay them all out split, in pinned RAM, now, so each copy is DMA alone. That reads every
        // page; where it is not built, map the pages first on a helper, in layer order, the order a
        // prompt reads them in. Only the card's layers: an --ssd layer's pages are released after
        // every use and must not be mapped back.
        let all: u64 = ranges.iter().map(|r| r.1 as u64).sum();
        let pinned = if self.pin_experts && bytes < all { g.pin_experts(&self.map, &self.net)? } else { 0 };
        if pinned == 0 {
            // SAFETY: the helper is a field declared before `map`, so it is joined before the map is unmapped.
            self.prefault = Some(unsafe { prefault::Prefault::start(&self.map, ranges) });
        }
        g.cache_experts(bytes, prior)?;
        // With the 4-bit gear already set, its experts are the total and cap the budget.
        let q4_total = if self.q4 { self.expert_total } else { 0 };
        self.expert_budget = gpu::expert_limit(bytes, q4_total);
        self.expert_total = if self.q4 { q4_total } else { all };
        Ok(())
    }

    /// Where the experts' use counts are kept between runs: `<model>.experts.json` beside the model
    /// unless `set_experts_file` chose another file, or none.
    pub fn experts_file(&self) -> Option<&Path> {
        self.experts_file.as_deref()
    }

    /// Keep the experts' use counts in `file`, or nowhere with None. Before `cache_experts_in_vram`.
    pub fn set_experts_file(&mut self, file: Option<PathBuf>) {
        self.experts_file = file;
    }

    /// What identifies this model's weights to a `.warp` sidecar ([`warp_pack::Fingerprint`]).
    pub fn fingerprint(&self) -> warp_pack::Fingerprint {
        warp_pack::Fingerprint::of(&self.map, &self.gguf)
    }

    /// This model's `.warp` sidecar beside it, mapped: None where there is none; an error naming the
    /// reason where there is one this model cannot use (packed from other weights, another format
    /// version, cut short). A gear that needs a section the sidecar lacks says so and is skipped.
    pub fn warp_sidecar(&self) -> Result<Option<warp_pack::Sidecar>, String> {
        let p = warp_pack::path_for(&self.path);
        if !p.exists() {
            return Ok(None);
        }
        warp_pack::Sidecar::open(&p, self.fingerprint()).map(Some)
    }

    /// Level 10's 4-bit decode body from this model's `.warp` sidecar ([`q4_body::Q4Body`]): every
    /// layer's rotated 4-bit matrices from its `proj.q4h` section, checked against this model and
    /// mapped for as long as the result lives. Ok(None) with no sidecar or no such section; an error
    /// naming the first matrix the section lacks or holds at another shape.
    pub fn q4_body(&self) -> Result<Option<q4_body::Q4Body>, String> {
        let Some(side) = self.warp_sidecar()? else { return Ok(None) };
        q4_body::Q4Body::new(side, &self.net)
    }

    /// Write this model's `.warp` sidecar to `out` (default: beside the model): every section a
    /// [`warp_pack::PRODUCERS`] entry makes for this model, each skipped one with its reason. Nothing
    /// is written where no producer applies, and the report says so.
    pub fn warp_pack(&self, out: Option<&Path>, inputs: &warp_pack::Inputs) -> Result<warp_pack::Report, String> {
        let out = out.map_or_else(|| warp_pack::path_for(&self.path), Path::to_path_buf);
        warp_pack::pack(self, &out, inputs)
    }

    /// Pin every expert split in RAM at load, so a prompt's copies are DMA alone: a first token
    /// sooner from ready, for ~29 GiB of RAM on the 30B that cannot be swapped and seconds of load
    /// before ready. For a process that loads once and reads many prompts. Before `cache_experts_in_vram`.
    pub fn set_pin_experts(&mut self, on: bool) {
        self.pin_experts = on;
    }

    /// The line telling a run of `context` positions what --pin-experts would lock and buy, on this
    /// host's RAM now; None where it would not help or cannot be afforded. After `cache_experts_in_vram`.
    pub fn pin_hint(&self, context: usize) -> Option<String> {
        gpu::pin_hint_here(self.pin_experts, context, self.expert_budget, self.expert_total)
    }

    /// O-41: the expert budget was fitted beside the KV of `fitted` positions (`--ctx`, or the prompt
    /// and `--max-tokens`), so the card's f16 KV is mapped as it is written, and while decode runs
    /// what of those positions' KV it has not mapped is lent to the experts, given back coldest
    /// first as it maps. None lends nothing; nothing without a card.
    pub fn lend_kv_room(&self, fitted: Option<usize>) {
        if let Some(g) = &self.gpu {
            g.lend_kv_room(fitted);
        }
    }

    /// TEAL's count so far (G24, warp level 7): decode's matrix input entries zeroed, and seen. None
    /// where the packing holds no TEAL.
    pub fn teal_stats(&self) -> Option<(u64, u64)> {
        self.packs.get().and_then(Option::as_ref).and_then(qwen3::CpuPacks::teal_stats)
    }

    /// What the VRAM expert cache did with this run's choices; None without an expert budget.
    pub fn expert_stats(&self) -> Option<gpu::ExpertStats> {
        self.gpu.as_ref().filter(|_| self.expert_budget > 0).map(gpu::Gpu::expert_stats)
    }

    /// `expert_stats` for decode's choices alone, once a prompt has been read.
    pub fn decode_expert_stats(&self) -> Option<gpu::ExpertStats> {
        self.gpu.as_ref().filter(|_| self.expert_budget > 0).and_then(gpu::Gpu::decode_expert_stats)
    }

    /// Write every expert's use count, this run's added to the earlier runs', to `experts_file`.
    /// Does nothing without an expert budget.
    pub fn save_expert_uses(&self) -> Result<(), String> {
        let Some(g) = self.gpu.as_ref().filter(|_| self.expert_budget > 0) else { return Ok(()) };
        let Some(f) = &self.experts_file else { return Ok(()) };
        let (per_layer, uses) = g.expert_uses();
        let layers: Vec<&[u32]> = uses.chunks(per_layer).collect();
        let json = serde_json::json!({ "layers": layers.len(), "experts": per_layer, "uses": layers });
        let tmp = f.with_extension("json.tmp");
        std::fs::write(&tmp, json.to_string()).and_then(|_| std::fs::rename(&tmp, f)).map_err(|e| format!("{}: {e}", f.display()))
    }

    /// Where each expert lives in the file, from its tensor table: per MoE layer, per expert, the
    /// byte ranges of its gate, up and down matrices; and how many experts each token uses. None for
    /// a dense model.
    pub fn expert_ranges(&self) -> Option<(usize, Vec<Vec<Vec<(u64, u64)>>>)> {
        let layers = self.net.moe_layers();
        let used = layers.first()?.used;
        let map = layers
            .iter()
            .map(|m| {
                (0..m.experts)
                    .map(|e| m.expert(e).iter().map(|x| (x.offset as u64, (x.offset + x.bytes()) as u64)).collect())
                    .collect()
            })
            .collect();
        Some((used, map))
    }

    /// Leave the last `n` layers' weight matrices on the SSD: after every token their pages are
    /// unmapped from this process and dropped from the page cache, so the next token reads them
    /// again. Returns the bytes so placed.
    pub fn place_on_ssd(&mut self, n: usize) -> Result<u64, String> {
        let layers = self.net.cfg.n_layer;
        if n + self.vram_layers > layers {
            return Err(format!("--ssd {n} with --vram {}: this model has {layers} layers", self.vram_layers));
        }
        let page = page_size();
        self.ssd_ranges = self
            .net
            .ssd_plan(n)
            .iter()
            .filter_map(|m| {
                // inward, so a neighbouring tensor that is not on the SSD is never evicted
                let start = m.offset.div_ceil(page) * page;
                let end = (m.offset + m.bytes()) / page * page;
                (end > start).then_some((start, end - start))
            })
            .collect();
        self.ssd_layers = n;
        Ok(self.ssd_ranges.iter().map(|r| r.1 as u64).sum())
    }

    fn release_ssd_layers(&self) {
        for &(off, len) in &self.ssd_ranges {
            // SAFETY: the range lies inside our read-only shared file mapping. MADV_DONTNEED on it
            // drops our page-table entries only; the next read faults the page back in from the file.
            unsafe {
                libc::madvise(self.map.as_ptr().add(off) as *mut libc::c_void, len, libc::MADV_DONTNEED);
                libc::posix_fadvise(self.file.as_raw_fd(), off as i64, len as i64, libc::POSIX_FADV_DONTNEED);
            }
        }
    }

    /// Ready the model for a run of `n` positions, prompt and answer: past the GGUF's context, YaRN
    /// rope scaling turns on, on the CPU and the card, and stays on; inside it nothing changes.
    pub fn reach(&mut self, n: usize) {
        self.net.cfg.reach(n);
        if let Some(g) = &mut self.gpu {
            g.set_yarn(self.net.cfg.yarn);
        }
    }

    /// What the KV cache stores, on the CPU and on the card, from the next generation on. f16 is the
    /// default, reading half the bytes per token of context; f32 is the reference, and the
    /// default's output may differ from it.
    pub fn set_kv(&mut self, kv: qwen3::KvType) {
        self.kv = kv;
    }

    /// Save each prompt's cache to `save` once it is read, and start each prompt from the cache in
    /// `load`, which must have been saved under the same model, level, cache type, placement and
    /// every `named` entry (the build, the flags: `kv_file::Identity`). A load keeps the positions
    /// the prompt shares with the saved one and reads only the rest, so the answer is the one
    /// reading the whole prompt gives.
    pub fn set_kv_file(&mut self, save: Option<PathBuf>, load: Option<PathBuf>, named: Vec<(String, String)>) {
        self.kv_file = KvFile { save, load, named, ..Default::default() };
    }

    /// Err with the one line a `--kv-load` file is refused by before any prompt is read: not a
    /// saved cache, or saved under another identity. Ok without a load. Damage past the header is
    /// found while the prompt loads.
    pub fn kv_load_check(&self) -> Result<(), String> {
        let Some(path) = &self.kv_file.load else { return Ok(()) };
        kv_file::Reader::open(path).and_then(|r| r.check(&self.kv_identity())).map_err(|e| format!("--kv-load {}: {e}", path.display()))
    }

    /// What the last prompt did with its saved-cache files, one line each, `--kv-save` and
    /// `--kv-load` named in them.
    pub fn kv_file_notes(&self) -> Vec<String> {
        self.kv_file.note.lock().unwrap().clone()
    }

    /// Everything a saved cache's bits depend on, for this run.
    fn kv_identity(&self) -> kv_file::Identity {
        let c = &self.net.cfg;
        kv_file::Identity {
            model: kv_file::fingerprint(&self.map, self.gguf.data_offset),
            level: self.warp_level(),
            elem: if self.kv == qwen3::KvType::F16 { 2 } else { 4 },
            card_layers: self.gpu.as_ref().map_or(0, gpu::Gpu::n_layers),
            n_layer: c.n_layer,
            kvd: c.n_kv * c.head_dim,
            named: self.kv_file.named.clone(),
        }
    }

    /// Before a prompt: the saved cache's positions `prompt_ids` can keep, put in `s` and on the
    /// card, and the saved next token where the prompt is the saved one. (0, None) with no load.
    fn kv_load(&self, s: &mut qwen3::Session, prompt_ids: &[u32], want_logits: bool) -> Result<(usize, Option<u32>), String> {
        let Some(path) = &self.kv_file.load else { return Ok((0, None)) };
        let fail = |e: String| format!("--kv-load {}: {e}", path.display());
        let r = kv_file::Reader::open(path).map_err(fail)?;
        r.check(&self.kv_identity()).map_err(fail)?;
        let reuse = kv_file::reuse(&r.tokens, prompt_ids, want_logits);
        let (n, kvd, card, saved, next) = (reuse.positions, r.id.kvd, r.id.card_layers, r.tokens.len(), r.next);
        let hd = self.net.cfg.head_dim;
        r.layers(n, |li, k, v| match &self.gpu {
            Some(g) if li < card => g.set_kv_layer_bytes(li, n, k, v),
            _ => {
                s.set_layer_bytes(li, n, kvd, hd, k, v);
                Ok(())
            }
        })
        .map_err(fail)?;
        s.pos = n;
        self.kv_file.note.lock().unwrap().push(format!("lemur: --kv-load: {n} of {} prompt positions from {} (of {saved} saved)", prompt_ids.len(), path.display()));
        Ok((n, reuse.whole.then_some(next)))
    }

    /// After a prompt: its cache, tokens and `next` written to the save file, if there is one.
    fn kv_save(&self, s: &qwen3::Session, prompt_ids: &[u32], next: u32) -> Result<(), String> {
        let Some(path) = &self.kv_file.save else { return Ok(()) };
        let id = self.kv_identity();
        let (n, kvd) = (prompt_ids.len(), id.kvd);
        let t = std::time::Instant::now();
        kv_file::write(path, &id, prompt_ids, next, |li| match &self.gpu {
            Some(g) if li < id.card_layers => g.kv_layer_bytes(li, n),
            // A layer that never ran (a dropped one) holds no cache: zeros.
            _ => Ok(s.layer_bytes(li, n, kvd, self.net.cfg.head_dim).unwrap_or_else(|| (vec![0; n * kvd * id.elem], vec![0; n * kvd * id.elem]))),
        })
        .map_err(|e| format!("--kv-save {}: {e}", path.display()))?;
        let bytes = 2 * id.n_layer * n * kvd * id.elem;
        self.kv_file.note.lock().unwrap().push(format!("lemur: --kv-save: {n} prompt positions ({:.1} MiB) to {} in {:.2} s", bytes as f64 / f64::from(1u32 << 20), path.display(), t.elapsed().as_secs_f64()));
        Ok(())
    }

    /// Whether greedy generation speculates: with the whole model on a card, each step drafts the
    /// tokens that followed the context's last n-gram where it occurred before, and verifies them in
    /// one pass, which leaves the bits one token at a time leaves, so the text is the same. Off by
    /// default here and in the CLI, which turns it on with --speculate or --draft-model.
    pub fn set_speculate(&mut self, on: bool) {
        self.speculate = on;
    }

    /// How warp level 8 and up take the `.warp` sidecar's rotated 4-bit projections (`proj.q4h`):
    /// call before `warp_rotated` or `warp_q4_body`.
    pub fn set_warp_proj(&mut self, proj: WarpProj) {
        self.proj = proj;
    }

    /// Whether level 7 and up take the `.warp` sidecar's TEAL thresholds (`act.teal`), which make
    /// some answers loop: off unless this turns them on. Call before `warp_prune`.
    /// Say, before `place_in_vram`, that `warp` follows: the card then compiles warp's kernels at
    /// placement instead of compiling the strict ones and then warp's (seconds each where there is no
    /// CUDA cache). `warp` puts the strict ones back if it does not take.
    pub fn plan_warp(&mut self, planned: bool) {
        self.warp_planned = planned;
    }

    pub fn set_warp_teal(&mut self, on: bool) {
        self.teal_on = on;
    }

    /// Whether level 10 takes a MoE model's rotated 4-bit experts (`expert.q4h`), not yet checked for
    /// looping answers: off unless this turns them on. Call before `warp_rotated_experts`.
    pub fn set_warp_q4h_experts(&mut self, on: bool) {
        self.experts_q4h_on = on;
    }

    /// Whether level 4 and up round the prompt at the sidecar's static act.clip scales (`HELD_GEARS`):
    /// off unless this turns them on. Call before `warp_clip`.
    pub fn set_warp_clip(&mut self, on: bool) {
        self.clip_on = on;
    }

    /// Whether every prompt attends in int8 at warp level 3 and up: on the card, not only where int8
    /// was measured to beat f16 (`gpu::Gpu::int8_attn_from`); on the CPU at all, where its int8 scores
    /// are otherwise held (`qwen3::cpu_int8_attn`). For timing the two. True when a card took it, or
    /// where the CPU reads the whole prompt at level 3.
    pub fn set_warp_int8_attn(&mut self, on: bool) -> bool {
        qwen3::set_cpu_int8_attn(on);
        let card = self.gpu.as_mut().map(|g| g.set_int8_prompt_attn(on)).is_some();
        card || self.cpu_prompt_at_three()
    }

    /// Whether the CPU prompt's int8 attention scores are held at the level in force: what the run
    /// names beside the level, which stays the one asked for (`warp_level`).
    pub fn warp_cpu_int8_held(&self) -> bool {
        self.cpu_prompt_at_three() && !qwen3::cpu_int8_attn()
    }

    /// From how many tokens a warp prompt on the card scores in int8 from keys stored once, with its
    /// P·V in f16 at every level (WB10): the planar length, where the card and model take the gear.
    pub fn warp_stored_keys_from(&self) -> Option<usize> {
        let here = self.gpu.as_ref().is_some_and(|g| g.stored_keys_here(self.kv == qwen3::KvType::F16));
        self.warp_planar_from().filter(|_| here)
    }

    /// From how many tokens a warp prompt on the card reads far blocks a page at a time (WB11): the
    /// planar length, at the levels and on the cards that take the gear.
    pub fn warp_sparse_prompt_from(&self) -> Option<usize> {
        let here = self.gpu.as_ref().is_some_and(|g| g.sparse_prompt_here(self.kv == qwen3::KvType::F16));
        self.warp_planar_from().filter(|_| here)
    }

    /// The most card memory, in MiB, WB10's stored keys may take; None for whatever the card has
    /// free. A prompt whose keys need more is read without them, and the run says so.
    pub fn set_warp_stored_keys_cap(&mut self, mib: Option<u64>) {
        if let Some(g) = &self.gpu {
            g.set_stored_keys_cap(mib);
        }
    }

    /// Where the last prompt would have been read from stored int8 keys and did not get their room.
    pub fn stored_keys_refused(&self) -> Option<planar_prefill::StoredRefused> {
        *self.stored_refused.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// From how many tokens a warp prompt on the card attends in int8 (`gpu::Gpu::int8_attn_from`);
    /// None with no card, or where no prompt does.
    pub fn warp_int8_attn_from(&self) -> Option<usize> {
        self.gpu.as_ref().and_then(|g| g.int8_attn_from(self.kv == qwen3::KvType::F16))
    }

    /// The prompt length from which warp level 3 and up rewrite the cache as planar int8 once the
    /// prompt is read (WB04); `PLANAR_FROM` unless set here.
    pub fn set_warp_planar_from(&mut self, tokens: usize) {
        self.planar_from = tokens;
    }

    /// The length of the prompt this run will read, so `warp_level` counts level 3's long-document
    /// gears (the planar cache, WB04) where that prompt reaches the planar length on a card.
    pub fn set_prompt_len(&mut self, tokens: usize) {
        self.prompt_len = Some(tokens);
    }

    /// The planar quantiser's sub-gears: Hadamard rotation and position-keyed dither, both off
    /// unless the census earns them (design-warp.md WB04's falsifiers).
    pub fn set_warp_planar_gears(&mut self, gears: planar::Gears) {
        self.planar_gears = gears;
    }

    /// With warp level 3 or more in force, the prompt length from which a run decodes from the
    /// planar cache; None below level 3, and where drafts are verified (a verify reads the float cache).
    pub fn warp_planar_from(&self) -> Option<usize> {
        (qwen3::cpu_warp_level() >= 3 && !self.speculate).then_some(self.planar_from)
    }

    /// What the last prompt's cache became, where it went planar.
    pub fn planar_ran(&self) -> Option<planar::Made> {
        *self.planar_made.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// What the last prompt's attention read from stored int8 keys, where warp level 3 or more read
    /// a long prompt on the card (WB10).
    pub fn stored_keys_ran(&self) -> Option<planar_prefill::StoredKeys> {
        *self.stored_keys.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// What the last run's decode reads did, where warp level 4 or more read a planar cache's CPU
    /// layers coarsely first.
    pub fn planar_read_ran(&self) -> Option<planar_read::Ran> {
        self.planar_read.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    fn note_read(&self, s: &qwen3::Session) {
        let card = self.gpu.as_ref().and_then(|g| g.planar_read().ok().flatten());
        *self.planar_read.lock().unwrap_or_else(|p| p.into_inner()) = planar_read::Ran::join(card, s.read_tally());
    }

    /// Whether warp took on a card: `warp` placed its gears there, not on the CPU.
    pub fn warp_on_card(&self) -> bool {
        self.gpu.is_some()
    }

    /// With every layer on the CPU, whether the warp prompt takes G10's int8 rows and int8 attention
    /// scores at the level in force; (false, false) where the CPU does not read the whole prompt.
    pub fn warp_cpu_int8(&self) -> (bool, bool) {
        let Some(g) = self.cpu_gears() else { return (false, false) };
        let level = qwen3::cpu_warp_level();
        (g.rows && level >= 2, g.int8 && level >= 3)
    }

    /// Whether the run holds `section`'s gear: asked for at its level, off, and in the sidecar
    /// (`hold` records only a section the sidecar has).
    pub fn warp_holds(&self, section: &str) -> bool {
        self.held.iter().any(|&(_, s)| s == section)
    }

    /// Whether the CPU reads the whole prompt at warp level 3 or more with AVX-VNNI for int8 scores:
    /// `warp_level`'s CPU side at 3.
    fn cpu_prompt_at_three(&self) -> bool {
        self.gpu.is_none() && self.ssd_ranges.is_empty() && qwen3::cpu_warp_level() >= 3 && quant::Packed8::available()
    }

    /// The opt-in warp speed at `level`, 1 to `WARP_BUILT`, which CHANGES THE TEXT (`gpu::Gpu::warp`):
    /// call after placing the model. True when it took: on the card, any model wholly in VRAM on a
    /// card with int8 tensor cores; with no card, where every layer runs on the CPU (`warp_level`).
    /// A level not built is an error. The CPU's part
    /// (`qwen3::set_cpu_warp`, process-wide) follows `cpu_side`: with a card, the level only when the
    /// card took it; with none, from level 1 the prompt's warp softmax and from level 2 its G10 rows (one scale a weight row and one
    /// a token), made by `pack_for_cpu`, so call this before it; from level 6 the prompt's softmax is the integer base-2
    /// exponential (`attn8::exp_q`, G15 W-L6a), on the card's int8 attention and the CPU's alike. On the card level 2 is level 1, and level 3 adds int8 attention scores
    /// where the prompt attends on tensor cores (an f16 cache, heads of 128: `gpu::Gpu::warp`).
    pub fn warp(&mut self, level: u8) -> Result<bool, String> {
        if !warp_is_built(level) {
            return Err(not_built(level));
        }
        // Whether it took is what `warp_level` reports, so run's "is on" and its warp_level field
        // never disagree: with no card the CPU side is set from level 1, but it engages only where every
        // layer runs on the CPU, and G10's rows only where the CPU packs a dense model.
        warp_on(self.gpu.as_mut(), level).map(|_| self.warp_level() > 0)
    }

    /// G19's level-4 half, after `warp` took on the card: from `level` 4 every residual add and norm
    /// that feeds the prompt's int8 tokens rounds them in the same pass, at the static scale the
    /// model's `.warp` sidecar holds for that layer and site (`clip`, written by `warp-pack --calib`),
    /// instead of a second pass finding each token's maximum (`gpu::Gpu::static_scales`). A token past
    /// its clip saturates. A held gear (`HELD_GEARS`): unless `set_warp_clip` asked, a sidecar's
    /// act.clip is held and each prompt token keeps its own scale. None below level 4 and with no
    /// card, where the gear does not apply.
    pub fn warp_clip(&mut self, level: u8) -> Result<Option<StaticScales>, String> {
        if level < 4 || self.gpu.is_none() {
            return Ok(None);
        }
        let Some(side) = self.warp_sidecar()? else { return Ok(Some(StaticScales::Took(0))) };
        if !self.clip_on && side.names().any(|n| n == clip::SECTION) {
            self.hold(4, clip::SECTION)?;
            return Ok(Some(StaticScales::Held));
        }
        let Some(clip) = clip::Clip::read(&side)? else { return Ok(Some(StaticScales::Took(0))) };
        Ok(self.gpu.as_mut().map(|g| StaticScales::Took(g.static_scales(|li, site| clip.scale(li, site)))))
    }

    /// G23, warp level 8, after `warp` took on the card: each layer's q, k, v, o, and a dense layer's
    /// gate and up, multiply as the rotated 4-bit rows the model's `.warp` sidecar holds (`proj.q4h`,
    /// written by `warp-pack`): a prompt chunk against 4-bit tokens on int4 tensor cores (W4A4), decode
    /// and a chunk below GEMM_MIN one f32 token at a time (W4A16), via `gpu::Gpu::rotated_from`; a
    /// feed-forward's down stays int8. How many matrices took
    /// their rows (0 with no `proj.q4h` section); None below level 8 and with no card.
    /// `set_warp_proj`: WarpProj::Off takes none (Some(0)), so the projections stay level 7's int8;
    /// WarpProj::A16 multiplies every prompt chunk as decode does (`gpu::Gpu::q4h_a16`).
    pub fn warp_rotated(&mut self, level: u8) -> Result<Option<usize>, String> {
        if level < 8 || self.gpu.is_none() {
            return Ok(None);
        }
        if self.proj == WarpProj::Off {
            self.hold(8, q4h::SECTION)?;
            return Ok(Some(0));
        }
        let Some(side) = self.warp_sidecar()? else { return Ok(Some(0)) };
        let Some(p) = q4h::ProjQ4H::read(&side)? else { return Ok(Some(0)) };
        let a16 = self.proj == WarpProj::A16;
        if let Some(g) = self.gpu.as_mut() {
            g.q4h_a16(a16);
        }
        self.gpu.as_mut().map(|g| g.rotated_from(&p)).transpose()
    }

    /// The projections the `.warp` sidecar's `proj.q4h` kept at int8 (`warp-pack --int8`): a run that
    /// takes the section reads these as the model's own int8 rows. Empty with no sidecar or section.
    pub fn warp_int8(&self) -> Result<Vec<&'static str>, String> {
        let Some(side) = self.warp_sidecar()? else { return Ok(Vec::new()) };
        Ok(q4h::ProjQ4H::read(&side)?.map(|p| p.int8().to_vec()).unwrap_or_default())
    }

    /// G23 for the experts, warp level 10, after `warp` took on the card and before any expert is on
    /// it (call after `warp_experts`): each expert the card copies in takes its gate's and up's
    /// rotated 4-bit rows from the `.warp` sidecar's `expert.q4h` section, in place of G05's Q4_0
    /// where the 4-bit gear streams the experts (`gpu::Gpu::experts_q4h`). How many matrices the
    /// section gives (0 with no such section); None below level 10, with no card, or no MoE layer on
    /// it.
    pub fn warp_rotated_experts(&mut self, level: u8) -> Result<Option<ExpertsQ4h>, String> {
        let on_card = self.gpu.as_ref().is_some_and(|g| g.n_layers() > 0);
        match experts_q4h_gear(level, !self.net.moe_layers().is_empty(), on_card, self.experts_q4h_on) {
            None => return Ok(None),
            Some(false) => {
                self.hold(10, q4h::EXPERT_SECTION)?;
                return Ok(Some(ExpertsQ4h::Held));
            }
            Some(true) => {}
        }
        let Some(side) = self.warp_sidecar()? else { return Ok(Some(ExpertsQ4h::Took(0))) };
        let Some(src) = q4_stream::SidecarExpertsQ4H::new(side, &self.net)? else { return Ok(Some(ExpertsQ4h::Took(0))) };
        let net = &self.net;
        let took = self.gpu.as_ref().map(|g| g.experts_q4h(net, std::sync::Arc::new(src))).transpose()?;
        self.experts_q4h_took = took.is_some_and(|n| n > 0);
        Ok(took.map(ExpertsQ4h::Took))
    }

    /// Level 10's 4-bit decode body (G23, the 0.6B), after `warp` took on the card: `warp_rotated`'s
    /// six matrices a layer and each dense layer's down too, for decode alone (`gpu::Gpu::q4_body`),
    /// from the sidecar's `proj.q4h` as `q4_body` checks it (every matrix at the model's shape, or
    /// refused by name). How many matrices took their rows (0 with no `proj.q4h` section); None
    /// below level 10 and with no card.
    /// `set_warp_proj` as for `warp_rotated`.
    pub fn warp_q4_body(&mut self, level: u8) -> Result<Option<usize>, String> {
        if level < 10 || self.gpu.is_none() {
            return Ok(None);
        }
        if self.proj == WarpProj::Off {
            self.hold(10, q4h::SECTION)?;
            return Ok(Some(0));
        }
        let a16 = self.proj == WarpProj::A16;
        if let Some(g) = self.gpu.as_mut() {
            g.q4h_a16(a16);
        }
        let Some(body) = self.q4_body()? else { return Ok(Some(0)) };
        self.gpu.as_mut().map(|g| g.q4_body(&body)).transpose()
    }

    /// G09, warp's top-k gear: from `level` 4 every MoE layer runs three quarters of its experts a
    /// token (the 30B: 6 of 8), their weights renormalised (`qwen3::Qwen3::warp_k`), on the card and
    /// the CPU alike, which CHANGES THE TEXT. Call before placing the model, which sizes its buffers
    /// by it, and once. A level not built is refused; a dense model, or one with too few experts to
    /// run fewer, is unchanged. Each layer that runs fewer takes the LDA correction fitted for its k
    /// from the model's `.warp` sidecar, where `warp-pack --calib` wrote one (`lda`). The experts a
    /// token runs from now on, and how many layers took a correction.
    pub fn warp_route(&mut self, level: u8) -> Result<Option<(usize, usize)>, String> {
        if !warp_is_built(level) {
            return Err(not_built(level));
        }
        let Some(own) = self.net.moe_layers().iter().map(|m| m.used).min() else { return Ok(None) };
        let k = qwen3::Qwen3::warp_k(level, own);
        if k >= own {
            return Ok(None);
        }
        self.net.route_k(k)?;
        self.routed = Some(routing_level(k, own));
        let lda = match self.warp_sidecar()? {
            Some(side) => lda::Lda::read(&side)?,
            None => None,
        };
        Ok(Some((k, lda.map_or(0, |l| self.net.correct(&l)))))
    }

    /// G24, warp's pruning gear, which CHANGES THE TEXT: from `level` 7 every MoE layer with a REAP
    /// keep-list in the model's `.warp` sidecar routes among its kept experts alone, on the card and
    /// the CPU alike (`qwen3::Qwen3::prune`: call before placing the model), and a dense model's CPU
    /// decode takes the sidecar's TEAL 25% thresholds (`pack_for_cpu`). Both are written by
    /// `warp-pack --calib FILE`; what the sidecar lacks is reported, not refused. Once. No level
    /// drops a layer (`prune_sections`).
    pub fn warp_prune(&mut self, level: u8) -> Result<Pruned, String> {
        if !warp_is_built(level) {
            return Err(not_built(level));
        }
        let mut done = Pruned::default();
        let moe = !self.net.moe_layers().is_empty();
        let gears = prune_sections(level, moe, self.teal_on);
        done.teal_off = level >= 7 && !moe && !self.teal_on;
        self.teal_held = done.teal_off && self.warp_sidecar()?.is_some_and(|s| s.names().any(|n| n == teal::SECTION));
        if gears.is_empty() {
            return Ok(done);
        }
        let Some(side) = self.warp_sidecar()? else {
            done.missing.extend(gears);
            return Ok(done);
        };
        if moe {
            match reap::Keep::read(&side)? {
                Some(keep) => {
                    done.layers = self.net.prune(&keep);
                    self.pruned = done.layers;
                    if let Some(m) = self.net.moe_layers().into_iter().find(|m| m.dropped.is_some()) {
                        (done.kept, done.experts) = (m.experts - m.dropped.as_ref().map_or(0, Vec::len), m.experts);
                    }
                }
                None => done.missing.push(reap::SECTION),
            }
        } else {
            match teal::Teal::read(&side)? {
                Some(t) => {
                    done.teal = t.percent_for(level);
                    self.teal = Some(t);
                }
                None => done.missing.push(teal::SECTION),
            }
        }
        Ok(done)
    }

    /// Warp level 5's 4-bit experts (G05), which CHANGE THE TEXT (`gpu::Gpu::experts_q4`): call after
    /// placing the model, with the `.warp` sidecar's `experts.q4_0` section as `src`. Every expert of
    /// the card's MoE layers is then streamed from it as Q4_0 the first time it is chosen and kept on
    /// the card. Ok(None) with no MoE layer on a card; Ok(Some(bytes of 4-bit experts)) when it took.
    pub fn experts_q4(&mut self, src: std::sync::Arc<dyn gpu::Q4Source>) -> Result<Option<u64>, String> {
        match &self.gpu {
            Some(g) if g.n_layers() > 0 && !self.net.moe_layers().is_empty() => g.experts_q4(&self.net, src).map(Some),
            _ => Ok(None),
        }
    }

    /// [`Model::experts_q4`] from this model's own `.warp` sidecar ([`Model::warp_sidecar`]): its
    /// `experts.q4_0` section, mapped for the model's life ([`q4_stream::SidecarExperts`]). Ok(None)
    /// with no sidecar, a sidecar without that section, or no MoE layer on a card; an error for a
    /// sidecar of other weights, or one with no record of an expert the card holds.
    pub fn experts_q4_sidecar(&mut self) -> Result<Option<u64>, String> {
        let Some(side) = self.warp_sidecar()? else { return Ok(None) };
        let Some(src) = q4_stream::SidecarExperts::new(side, &self.net)? else { return Ok(None) };
        self.experts_q4(std::sync::Arc::new(src))
    }

    /// G05 at its level: from `level` 5 the experts of the card's MoE layers run in 4 bits, streamed
    /// from this model's `.warp` sidecar ([`Model::experts_q4_sidecar`]) and kept, which CHANGES THE
    /// TEXT. The budget `cache_experts_in_vram` set stays the limit, capped at every 4-bit expert's
    /// bytes, which it is with none set. A missing sidecar is built first, beside the model, once `building` has been told
    /// where (`warp_pack`, without calibration text: the 4-bit experts need none). The sidecar's
    /// path and the 4-bit bytes when it took; Ok(None) below level 5, or with no MoE layer on a card;
    /// an error, the experts left as they were, where the sidecar cannot serve them.
    pub fn warp_experts(&mut self, level: u8, building: impl FnOnce(&Path)) -> Result<Option<(PathBuf, u64)>, String> {
        if !warp_is_built(level) {
            return Err(not_built(level));
        }
        let on_card = self.gpu.as_ref().is_some_and(|g| g.n_layers() > 0);
        if level < 5 || !on_card || self.net.moe_layers().is_empty() {
            return Ok(None);
        }
        let side = warp_pack::path_for(&self.path);
        if self.warp_sidecar()?.is_none() {
            building(&side);
            self.warp_pack(None, &warp_pack::Inputs::default())?;
        }
        let none = || format!("{} has no {} section: `lemur warp-pack` writes it", side.display(), q4::SECTION);
        let bytes = self.experts_q4_sidecar()?.ok_or_else(none)?;
        self.expert_budget = gpu::expert_limit(self.expert_budget, bytes);
        self.expert_total = bytes;
        self.q4 = true;
        Ok(Some((side, bytes)))
    }

    /// The warp level in force, on the card and on the experts the CPU runs alike: 0 for the exact
    /// default, and when `warp` did not take here. The card's level (`gpu::card_level`), or where
    /// the CPU reads the whole prompt, the CPU's (`cpu_level`); whichever is higher. A held gear
    /// (the card's, whose section the sidecar holds, or the CPU's, `cpu_held`) keeps its level's
    /// name (`reported_level`); `warp_ran` says which level's arithmetic ran.
    pub fn warp_level(&self) -> u8 {
        reported_level(self.warp_ran_level(), &self.all_held()).0
    }

    /// Where a held gear names the level reported (`warp_level`), the level whose arithmetic ran and
    /// the held gears; None where the level reported is the level that ran.
    pub fn warp_ran(&self) -> Option<(u8, Vec<&'static str>)> {
        let ran = self.warp_ran_level();
        let held = self.all_held();
        let (said, under) = reported_level(ran, &held);
        under.map(|r| {
            let mut names: Vec<&'static str> = held.iter().filter(|&&(l, _)| l > r && l <= said).map(|&(_, s)| s).collect();
            names.dedup();
            (r, names)
        })
    }

    /// Where a MoE model on a card was asked for a level none of whose gears above the level in force
    /// run here (the 30B at 2 or 3: no card gear of either, and its CPU experts take level 1's), the
    /// level whose arithmetic ran, which `warp_level` reports. None where the level asked for runs,
    /// where a held gear keeps the asked level's name (`warp_ran`), and for a dense model or the CPU.
    pub fn warp_absent(&self, asked: u8) -> Option<u8> {
        let card_moe = self.gpu.is_some() && self.net.layers.iter().any(|l| matches!(l.ffn, qwen3::Ffn::Moe(_)));
        let said = self.warp_level();
        (card_moe && said > 0 && said < asked && self.warp_ran().is_none()).then_some(said)
    }

    /// The held gears in force: the card's (`hold`) and, where every layer runs on the CPU, the
    /// CPU's at the level it took (`cpu_held`).
    fn all_held(&self) -> Vec<(u8, &'static str)> {
        let mut held = self.held.clone();
        if let Some(g) = self.cpu_gears() {
            held.extend(cpu_held(qwen3::cpu_warp_level(), g, self.teal_held));
        }
        held
    }

    /// The CPU's gears (`CpuGears`) where every layer runs on it (`read_prompt`'s cpu_only); None
    /// otherwise. TEAL's thresholds sparsify decode where the packing makes its columns, the 25% set
    /// from level 7 and the 40% from 9 (`teal::Teal::index_for`), where the sidecar holds them.
    fn cpu_gears(&self) -> Option<CpuGears> {
        if self.gpu.is_some() || !self.ssd_ranges.is_empty() {
            return None;
        }
        let teal_set = |l: u8| self.teal.as_ref().and_then(|t| t.index_for(l)).is_some();
        let teal = self.net.cpu_teal_engages();
        let vnni = quant::Packed8::available();
        Some(CpuGears {
            vnni,
            int8: vnni && qwen3::cpu_int8_attn(),
            pv8: vnni && self.net.cfg.head_dim % 8 == 0,
            rows: self.net.cpu_rows_engage(),
            teal7: teal && teal_set(7),
            teal9: teal && teal_set(9),
        })
    }

    /// A held gear (`HELD_GEARS`) at `level`, where the sidecar holds its section.
    fn hold(&mut self, level: u8, section: &'static str) -> Result<(), String> {
        let has = self.warp_sidecar()?.is_some_and(|s| s.names().any(|n| n == section));
        if has && !self.held.contains(&(level, section)) {
            self.held.push((level, section));
        }
        Ok(())
    }

    /// The highest level whose gear runs, on the card and on the experts the CPU runs alike.
    fn warp_ran_level(&self) -> u8 {
        let card = self.gpu.as_ref().map_or(0, gpu::Gpu::warp_level);
        let cpu = self.cpu_gears().map_or(0, |g| cpu_level(qwen3::cpu_warp_level(), g));
        // Fewer experts a token (`warp_route`) is level 4, and level 8's fewer still is 8, wherever the
        // experts run.
        let routed = self.routed.unwrap_or(0);
        // The card's experts in 4 bits from the sidecar (`warp_experts`) is level 5.
        let q4 = if self.q4 { 5 } else { 0 };
        // A MoE model pruned by its keep-lists (`warp_prune`) is level 7 wherever the experts run.
        let pruned = if self.pruned > 0 { 7 } else { 0 };
        // The experts' rotated 4-bit gate and up (`warp_rotated_experts`, taken) is level 10.
        let experts = if self.experts_q4h_took { 10 } else { 0 };
        // A card prompt as long as the planar length is read by level 3's long-document gears.
        let long = self.prompt_len.zip(self.warp_planar_from()).is_some_and(|(n, from)| self.gpu.is_some() && n >= from);
        let long = if long { 3 } else { 0 };
        // The experts the CPU runs beside the card take `quant::matmul_expert` at the CPU's level.
        let beside = if self.cpu_runs_card_experts() { expert_cpu_level(qwen3::cpu_warp_level()) } else { 0 };
        card.max(cpu).max(routed).max(q4).max(pruned).max(experts).max(beside).max(long)
    }

    /// Whether the CPU runs some of the experts of the card's MoE layers (`gpu::Gpu::cpu_experts`):
    /// a card holds a MoE layer, and its experts have no budget or one smaller than they are.
    fn cpu_runs_card_experts(&self) -> bool {
        let card_moe = self.gpu.as_ref().is_some_and(|g| g.n_layers() > 0)
            && self.net.layers.iter().take(self.vram_layers).any(|l| matches!(l.ffn, qwen3::Ffn::Moe(_)));
        card_moe && (self.expert_budget == 0 || self.expert_budget < self.expert_total)
    }

    /// Read the prompt `n` tokens at a time (at least 1), on the CPU or wholly in VRAM, as told: the
    /// card's floor (`gpu_prompt_chunk`) is for a run that was not told. A chunk under GEMM_MIN (32)
    /// tokens leaves the bits of one token at a time, on the CPU and on the card, dense or with
    /// experts. From 32 a chunk multiplies in another order (a dense model on the CPU in 8 bits), so
    /// its numbers can differ in their last bits and its text at a near-tie.
    pub fn set_prompt_chunk(&mut self, n: usize) {
        self.prompt_chunk = Some(n.max(1));
    }

    /// Positions the CPU reads a prompt at once: as told, or DEFAULT_PROMPT_CHUNK.
    fn cpu_prompt_chunk(&self) -> usize {
        self.prompt_chunk.unwrap_or(DEFAULT_PROMPT_CHUNK as usize)
    }

    /// Positions the card reads a `prompt`-token prompt at once when the whole model is in VRAM.
    pub fn gpu_prompt_chunk(&self, prompt: usize) -> usize {
        // A model with experts attends in the f32 flash kernel: past two chunks of its floor, the floor
        // rounds up to whole waves of that kernel's blocks on the card (1312 on a 3090). Its expert
        // outputs follow the chunk (`gpu::whole_wave_chunk`), so warp's prompt.whole is a level-1 gear.
        let c = &self.net.cfg;
        let warp = self.gpu.as_ref().map_or(0, gpu::Gpu::warp_level);
        let floor = if self.net.moe_layers().is_empty() {
            DENSE_PROMPT_CHUNK
        } else if warp >= 1 && whole_prompt(prompt, self.expert_budget, self.expert_total) {
            prompt.max(1)
        } else {
            gpu::moe_prompt_chunk(MOE_PROMPT_CHUNK, prompt, gpu::sm_count(), c.n_head, c.n_kv)
        };
        card_chunk(self.prompt_chunk, floor)
    }

    /// Bytes of the buffers the card reads a prompt of `prompt` tokens in, its KV cache reserved for
    /// `positions`: what `gpu::Gpu::prefill` allocates for its largest chunk.
    pub fn prompt_buffer_bytes(&self, prompt: usize, positions: usize) -> usize {
        let (experts, used) = self.net.moe_layers().first().map_or((0, 0), |m| (m.experts, m.used));
        gpu::ChunkFloats::of(&self.net.cfg, experts, used, self.gpu_prompt_chunk(prompt).min(prompt), positions).bytes()
    }

    /// Greedy generation. `emit` is called once per generated token with its text (possibly empty
    /// while a UTF-8 character is incomplete); the end-of-turn token is not emitted. With
    /// `ignore_eos`, an end-of-turn token is fed back like any other, so exactly `max_new` come out.
    pub fn generate(&self, prompt_ids: &[u32], max_new: usize, ignore_eos: bool, mut emit: impl FnMut(&str)) -> Result<usize, String> {
        let (mut s, next, packs) = self.read_prompt(prompt_ids, prompt_ids.len() + max_new, None)?;
        if max_new == 0 {
            return Ok(0);
        }
        if let Some(g) = self.gpu.as_ref().filter(|_| std::env::var_os("LEMUR_PHASE_STATS").is_some()) {
            eprintln!("lemur: experts after the prompt ({} tokens) — {:?}", prompt_ids.len(), g.expert_stats());
        }
        let mut text = tokenizer::Utf8Stream::default();
        let mut n = 0;
        let mut history = prompt_ids.to_vec();
        let mut by_model = match &self.draft {
            Some(d) => Some(qwen3::ModelDrafter::new(&d.net, &d.map, d.gpu.as_ref(), prompt_ids.len() + max_new, d.kv)?),
            None => None,
        };
        let mut by_lookup = |h: &[u32], max: usize| Ok(qwen3::lookup_draft(h, max));
        let mut by_draft = |h: &[u32], max: usize| by_model.as_mut().map_or(Ok(Vec::new()), |m| m.draft(h, max));
        let drafter: Option<&mut qwen3::Drafter> = match (self.speculate && self.ssd_ranges.is_empty(), self.draft.is_some()) {
            (false, _) => None,
            (true, true) => Some(&mut by_draft),
            (true, false) => Some(&mut by_lookup),
        };
        let _on = threads::on_performance_cpus();
        self.net.decode_greedy(&self.map, self.gpu.as_ref(), &mut s, &mut history, next, packs, drafter, |t| {
            if !ignore_eos && self.tok.eos.contains(&t) {
                return false;
            }
            emit(&text.push(&self.tok.token_bytes(t)));
            n += 1;
            self.release_ssd_layers();
            n < max_new
        })?;
        self.note_read(&s);
        Ok(n)
    }

    /// Teacher-forced: how likely the model finds `text` after `prompt_ids`, one entry per token of
    /// `text`. The prompt is read as `generate` reads it and the text fed one token at a time as
    /// `generate` feeds its own answer, so where `text` is the greedy answer every `argmax` is its
    /// token. The first token is scored after the prompt, so the prompt may not be empty.
    /// Each position also carries its entropy and its `top_k` likeliest tokens (none at 0).
    pub fn score(&self, prompt_ids: &[u32], text: &[u32], top_k: usize) -> Result<Vec<Scored>, String> {
        if prompt_ids.is_empty() {
            return Err("score needs a prompt: the text's first token is scored after it".into());
        }
        let mut logits = Vec::new();
        let (mut s, mut next, packs) = self.read_prompt(prompt_ids, prompt_ids.len() + text.len(), Some(&mut logits))?;
        let mut out = Vec::with_capacity(text.len());
        for (i, &t) in text.iter().enumerate() {
            out.push(Scored {
                token: t,
                logprob: log_softmax_at(&logits, t as usize),
                argmax: next,
                margin: top_margin(&logits),
                top: top_logprobs(&logits, top_k),
                entropy: entropy_nats(&logits),
            });
            if i + 1 < text.len() {
                next = self.net.next_token_logits(&self.map, self.gpu.as_ref(), &mut s, t, packs, Some(&mut logits))?;
                self.release_ssd_layers();
            }
        }
        self.note_read(&s);
        Ok(out)
    }

    /// A fresh session for `positions`, the prompt read by the path its placement takes: the session,
    /// the greedy next token, and the packs decode reads. With `want`, the logits that token was
    /// picked from.
    fn read_prompt(&self, prompt_ids: &[u32], positions: usize, mut want: Option<&mut Vec<f32>>) -> Result<(qwen3::Session, u32, Option<&qwen3::CpuPacks>), String> {
        let mut s = self.net.session(positions, self.kv);
        threads::use_team(self.gpu.is_none());
        if let Some(g) = &self.gpu {
            g.begin_kv(positions, self.kv == qwen3::KvType::F16)?;
            g.set_stored_keys_from(self.warp_planar_from());
        }
        // A saved cache's shared positions are in place before the prompt is read, and only the
        // rest is read; where the prompt is the saved one, nothing is.
        let (loaded, saved_next) = self.kv_load(&mut s, prompt_ids, want.is_some())?;
        let rest = if saved_next.is_some() { &[][..] } else { &prompt_ids[loaded..] };
        let mut next = saved_next.unwrap_or(0);
        let read_before = self.kv_file.read.load(std::sync::atomic::Ordering::Relaxed);
        let cpu_only = self.gpu.is_none() && self.ssd_ranges.is_empty();
        if cpu_only {
            self.pack_for_cpu();
        }
        // Decode reads the packed matrices from their packing, as the prompt does.
        let packs = self.packs.get().and_then(Option::as_ref).filter(|_| cpu_only);
        if cpu_only && !rest.is_empty() {
            // Every layer on the CPU: the prompt in chunks, each layer's weights read once a chunk.
            self.kv_file.read.fetch_add(rest.len(), std::sync::atomic::Ordering::Relaxed);
            let logits = self.net.prefill_packed(&self.map, &mut s, rest, self.cpu_prompt_chunk(), packs)?;
            next = qwen3::argmax_on(&logits, threads::active_team());
            if let Some(w) = want.as_deref_mut() {
                *w = logits;
            }
        } else if let Some(g) = self.gpu.as_ref().filter(|g| g.can_prefill() && !rest.is_empty() && self.cpu_prompt_chunk() > 1) {
            // The whole model in VRAM: the prompt in chunks, each matrix read once a chunk.
            g.prompt_begins(rest.len());
            self.kv_file.read.fetch_add(rest.len(), std::sync::atomic::Ordering::Relaxed);
            next = self.net.prefill_gpu(&self.map, g, &mut s, rest, self.gpu_prompt_chunk(rest.len()))?;
            if let Some(w) = want.as_deref_mut() {
                *w = g.logits()?.ok_or("the card read the prompt without its head")?;
            }
        } else {
            if let Some(g) = self.gpu.as_ref().filter(|_| !rest.is_empty()) {
                g.prompt_begins(rest.len());
            }
            for &t in rest {
                self.kv_file.read.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                next = self.net.next_token_logits(&self.map, self.gpu.as_ref(), &mut s, t, None, want.as_deref_mut())?;
                self.release_ssd_layers();
            }
        }
        // WB04: whether this prompt's cache is rewritten planar once it is read.
        let planar = self.warp_planar_from().is_some_and(|from| !prompt_ids.is_empty() && prompt_ids.len() >= from);
        // Every prompt path joins here: from this point a long prompt's expert counts are discounted.
        if let Some(g) = &self.gpu {
            g.prompt_done(rest.len(), planar && g.planar_takes(self.planar_gears));
        }
        if self.kv_file.load.is_some() {
            let read = self.kv_file.read.load(std::sync::atomic::Ordering::Relaxed) - read_before;
            self.kv_file.note.lock().unwrap().push(format!("lemur: --kv-load: prompt tokens read: {read}"));
        }
        if !prompt_ids.is_empty() {
            self.kv_save(&s, prompt_ids, next)?;
        }
        // WB10: what the prompt's scores read from stored keys, whose room is free before WB04's.
        let (stored, refused) = match &self.gpu {
            Some(g) => (g.stored_keys_ran()?, g.stored_keys_refused()),
            None => (None, None),
        };
        *self.stored_keys.lock().unwrap_or_else(|p| p.into_inner()) = stored;
        *self.stored_refused.lock().unwrap_or_else(|p| p.into_inner()) = refused;
        // WB04: a long prompt's cache is rewritten once as planar int8, and decode reads that.
        let mut made = None;
        if planar {
            let audit = std::env::var_os("LEMUR_WARP_AUDIT").is_some();
            let card = match &self.gpu {
                Some(g) => g.make_planar(prompt_ids.len(), self.planar_gears, audit)?,
                None => None,
            };
            let cpu = self.net.make_planar(&mut s, self.planar_gears);
            if cpu.layers > 0 {
                // One run, one set of gears: CPU layers beside a planar card run what the card can.
                let to = if card.is_some() { gpu::PLANAR_READ_TO } else { u8::MAX };
                s.read_gears(qwen3::cpu_warp_level().min(to), audit);
            }
            let m = card.unwrap_or_default().join(cpu);
            made = (m.layers > 0).then_some(m);
        }
        *self.planar_made.lock().unwrap_or_else(|p| p.into_inner()) = made;
        self.note_read(&s);
        Ok((s, next, packs))
    }
}

/// One position of a scored text: the token that came, its natural-log probability under the
/// model, and the token greedy decoding would have picked there.
#[derive(Clone, Debug, PartialEq)]
pub struct Scored {
    pub token: u32,
    pub logprob: f64,
    pub argmax: u32,
    /// How far the first choice there leads the second, in nats (`top_margin`): a near-tie is small.
    pub margin: f64,
    /// The likeliest tokens there and their log probabilities, most likely first (`top_logprobs`).
    pub top: Vec<(u32, f64)>,
    /// The entropy of the whole distribution there, in nats (`entropy_nats`).
    pub entropy: f64,
}

/// How far the model's first choice leads its second at one position, in nats: the top log
/// probability minus the next (softmax's normaliser cancels, so the top two logits' difference).
fn top_margin(logits: &[f32]) -> f64 {
    let (mut first, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &l in logits {
        if l > first {
            (first, second) = (l, first);
        } else if l > second {
            second = l;
        }
    }
    first as f64 - second as f64
}

/// `ln softmax(logits)[i]`, summed in f64 from the largest logit down so no term overflows.
fn log_softmax_at(logits: &[f32], i: usize) -> f64 {
    logits[i] as f64 - log_normaliser(logits)
}

/// The `k` likeliest tokens and their natural-log probabilities, most likely first, a tie to the
/// lower id; all of them when `k` is past the vocabulary.
pub fn top_logprobs(logits: &[f32], k: usize) -> Vec<(u32, f64)> {
    let k = k.min(logits.len());
    if k == 0 {
        return Vec::new();
    }
    let mut ids: Vec<u32> = (0..logits.len() as u32).collect();
    let order = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
    ids.select_nth_unstable_by(k - 1, order);
    ids.truncate(k);
    ids.sort_unstable_by(order);
    let norm = log_normaliser(logits);
    ids.into_iter().map(|i| (i, logits[i as usize] as f64 - norm)).collect()
}

/// The entropy of `softmax(logits)`, in nats, over the whole vocabulary.
pub fn entropy_nats(logits: &[f32]) -> f64 {
    let norm = log_normaliser(logits);
    // -Σ p ln p, with ln p = l - norm; a p that underflows to 0 adds nothing.
    logits
        .iter()
        .map(|&l| {
            let lp = l as f64 - norm;
            let p = lp.exp();
            if p > 0.0 { -p * lp } else { 0.0 }
        })
        .sum()
}

/// `ln Σ exp(logits)`, summed in f64 from the largest logit down so no term overflows.
fn log_normaliser(logits: &[f32]) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    max + logits.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln()
}

/// The flat use counts from an experts file: `uses` is one array of counts per layer.
fn read_uses(bytes: &[u8]) -> Result<Vec<u32>, String> {
    let v: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let layers = v["uses"].as_array().ok_or("no \"uses\" array")?;
    let mut out = Vec::new();
    for l in layers {
        for n in l.as_array().ok_or("a layer of \"uses\" is not an array")? {
            out.push(n.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or("a use count is not a count")?);
        }
    }
    Ok(out)
}

pub(crate) fn page_size() -> usize {
    // SAFETY: sysconf has no preconditions.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

/// Qwen3's chat template for a single user turn, thinking switched off.
pub fn chat_prompt(user: &str) -> String {
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

/// `Model::warp` at an already checked `level`, on the card `gpu` if the model has one: whether warp
/// took anywhere. With a card, the card's answer; with none, whether the CPU took the level. The CPU's
/// side is `cpu_side`, so `warp_level` is the whole of what is in force.
fn warp_on(gpu: Option<&mut gpu::Gpu>, level: u8) -> Result<bool, String> {
    let card = gpu.map(|g| g.warp(level));
    let cpu = cpu_side(card.as_ref(), level);
    qwen3::set_cpu_warp(cpu);
    card.unwrap_or(Ok(cpu > 0))
}

/// --warp's CPU level for `level`, given the card's answer to it (None: no card). With a card, the
/// level only when the card took it: a card that refused leaves the run strict everywhere, as the CLI
/// says. With none, the levels the CPU has a gear of its own for, from `CPU_ALONE_FROM`.
fn cpu_side(card: Option<&Result<bool, String>>, level: u8) -> u8 {
    match card {
        Some(Ok(true)) => level,
        Some(_) => 0,
        None if level >= CPU_ALONE_FROM => level,
        None => 0,
    }
}

/// The lowest --warp level a model with no card takes on the CPU: 1, the prompt's attention taking
/// `qwen3::softmax_warp` (G10's rows join at 2).
const CPU_ALONE_FROM: u8 = 1;

#[cfg(test)]
mod tests {
    /// prompt.whole on the 30B at WARP level 1, ready to first token against level 1's default chunks
    /// (p104): a 3090 with 21 GiB of experts won at 3,203, 6,965 and 9,665 tokens and lost at 13,930
    /// and 20,895; a 12 GiB card with 8 GiB won at all four lengths it ran, 3,203 to 20,895. A card
    /// with no expert cache, or one holding every expert, or a prompt past the longest measured,
    /// keeps the default.
    #[test]
    fn a_whole_prompt_chunk_is_taken_where_the_30b_sweep_measured_it_faster() {
        use super::whole_prompt;
        const GIB: u64 = 1 << 30;
        let experts: u64 = 48 * 128 * 3 * 768 * 2048 * 34 / 32;
        for (prompt, budget, whole) in [
            (3_203, 21 * GIB, true),
            (6_965, 21 * GIB, true),
            (9_665, 21 * GIB, true),
            (13_930, 21 * GIB, false),
            (20_895, 21 * GIB, false),
            (3_203, 8 * GIB, true),
            (6_965, 8 * GIB, true),
            (13_930, 8 * GIB, true),
            (20_895, 8 * GIB, true),
            (21_001, 8 * GIB, false),
            (3_203, 0, false),
            (13_930, experts, false),
        ] {
            assert_eq!(whole_prompt(prompt, budget, experts), whole, "{prompt} tokens, {} MiB of {} MiB of experts", budget >> 20, experts >> 20);
        }
    }

    /// Level 10's gear set drops no layer, on the dense 0.6B or the MoE 30B: on the 0.6B dropping
    /// its calibrated layer cost +29 PPL points and 8 exact answers (sense rail, probe 6dc2e82).
    /// Level 10 still prunes by the level-7 section of each.
    #[test]
    fn level_10s_gear_set_drops_no_layer_on_the_dense_06b_or_the_moe_30b() {
        use super::{layer_drop, prune_sections, reap, teal};
        for (model, moe, prune) in [("0.6B", false, teal::SECTION), ("30B", true, reap::SECTION)] {
            let gears = prune_sections(10, moe, true);
            assert!(gears.contains(&prune), "{model}: level 10 prunes by {prune}: {gears:?}");
            assert!(!gears.contains(&layer_drop::SECTION), "{model}: level 10 drops a layer: {gears:?}");
        }
    }

    /// TEAL's thresholds (act.teal) make some answers loop, so a dense model takes them only when
    /// asked; a MoE model's REAP keep-lists are unchanged. Both looping gears are in HELD_GEARS, each
    /// with the flag that turns it back on.
    #[test]
    fn teal_is_off_unless_asked_and_both_looping_gears_are_held_with_their_flags() {
        use super::{prune_sections, q4h, reap, teal, HELD_GEARS};
        assert_eq!(prune_sections(7, false, false), Vec::<&str>::new(), "TEAL is off by default");
        assert_eq!(prune_sections(7, false, true), vec![teal::SECTION], "and on when asked");
        assert_eq!(prune_sections(7, true, false), vec![reap::SECTION], "REAP is not held");
        assert_eq!(prune_sections(6, false, true), Vec::<&str>::new(), "nor is TEAL below level 7");
        let flag = |s: &str| HELD_GEARS.iter().find(|g| g.section == s).map(|g| g.flag);
        assert_eq!(flag(teal::SECTION), Some("--warp-teal"));
        assert_eq!(flag(q4h::SECTION), Some("--warp-q4h"));
        assert_eq!(flag(q4h::EXPERT_SECTION), Some("--warp-q4h-experts"));
        assert!(HELD_GEARS.iter().all(|g| g.why.contains("loop")), "each says why");
    }

    /// Level 10's rotated 4-bit experts (expert.q4h) have not been checked for looping on a MoE
    /// model, so they are held: a level 10 MoE run on the card takes them only when asked, and below
    /// level 10, on a dense model or with no card the gear does not apply at all.
    #[test]
    fn level_10s_rotated_experts_are_held_unless_asked() {
        use super::experts_q4h_gear;
        assert_eq!(experts_q4h_gear(10, true, true, false), Some(false), "held by default");
        assert_eq!(experts_q4h_gear(10, true, true, true), Some(true), "taken when asked");
        assert_eq!(experts_q4h_gear(9, true, true, true), None, "below level 10");
        assert_eq!(experts_q4h_gear(10, false, true, true), None, "a dense model has no experts");
        assert_eq!(experts_q4h_gear(10, true, false, true), None, "no card");
    }

    /// A near-tie reads as the gap between the top two log probabilities, wherever they sit and
    /// whatever the rest are; a tie is 0. The rail's near-tie excuse reads it at 0.5 nats.
    /// The CPU says the highest level whose gear it runs: the 0.6B (heads of 128) on a CPU with
    /// AVX-VNNI runs a gear at every level but 4, 5 and 8, so 4 and 5 say 3 and 8 says 7 or 6; with
    /// no TEAL in the sidecar 7 and 8 say 6; with no AVX-VNNI 9 says 6 and 3 says 2.
    #[test]
    fn the_cpu_says_the_level_whose_gear_ran() {
        use super::{cpu_level, CpuGears};
        let levels = |g: CpuGears| (0..=10u8).map(|l| cpu_level(l, g)).collect::<Vec<_>>();
        let all = CpuGears { vnni: true, int8: true, pv8: true, rows: true, teal7: true, teal9: true };
        assert_eq!(levels(all), [0, 1, 2, 3, 3, 3, 6, 7, 7, 9, 10], "AVX-VNNI and TEAL");
        let no_teal = CpuGears { teal7: false, teal9: false, ..all };
        assert_eq!(levels(no_teal), [0, 1, 2, 3, 3, 3, 6, 6, 6, 9, 10], "no TEAL section");
        let no_vnni = CpuGears { vnni: false, int8: false, pv8: false, ..no_teal };
        assert_eq!(levels(no_vnni), [0, 1, 2, 2, 2, 2, 6, 6, 6, 6, 10], "no AVX-VNNI");
        let bare = CpuGears { rows: false, ..no_vnni };
        assert_eq!(levels(bare), [0, 1, 1, 1, 1, 1, 6, 6, 6, 6, 10], "no rows either");
    }

    /// The CPU's held gears keep their level's name: level 3's int8 scores (present with AVX-VNNI, off
    /// unless --warp-int8-attn) and TEAL at 7 and 9 (act.teal in the sidecar, off unless --warp-teal).
    /// The run says the level asked for and, beside it, the level whose arithmetic ran.
    #[test]
    fn the_cpus_held_gears_keep_their_levels_name() {
        use super::{cpu_held, cpu_level, reported_level, CpuGears};
        let vnni = CpuGears { vnni: true, pv8: true, rows: true, ..CpuGears::default() };
        let say = |asked: u8, g: CpuGears, teal_held: bool| reported_level(cpu_level(asked, g), &cpu_held(asked, g, teal_held));
        assert_eq!(say(3, vnni, false), (3, Some(2)), "level 3, its int8 scores held, runs level 2's rows");
        assert_eq!(say(3, CpuGears { int8: true, ..vnni }, false), (3, None), "level 3 with --warp-int8-attn");
        assert_eq!(say(6, vnni, false), (6, None), "level 6 runs its own exponentials over the held scores");
        assert_eq!(say(7, vnni, true), (7, Some(6)), "level 7, TEAL held, runs level 6's");
        assert_eq!(say(7, vnni, false), (6, None), "level 7 with no act.teal runs, and says, 6");
        assert_eq!(say(9, vnni, true), (9, None), "level 9 runs its P x V, TEAL held or not");
        let plain = CpuGears { rows: false, ..CpuGears::default() };
        assert_eq!(say(9, plain, true), (9, Some(6)), "level 9 with no AVX-VNNI, TEAL held, runs level 6's");
        assert_eq!(say(3, plain, false), (1, None), "no AVX-VNNI: no int8 scores to hold");
    }

    /// A held gear keeps its level's name, with the level whose arithmetic ran beside it: the 30B at
    /// level 10 with expert.q4h held runs level 9's and says 10; the 0.6B at 8 with proj.q4h held
    /// runs level 3's and says 8. With nothing held, or a held gear below what ran, it says what ran.
    #[test]
    fn a_held_gear_keeps_its_levels_name_and_the_run_says_which_level_ran() {
        use super::reported_level;
        assert_eq!(reported_level(9, &[(10, "expert.q4h")]), (10, Some(9)), "the 30B at 10, expert.q4h held");
        assert_eq!(reported_level(3, &[(8, "proj.q4h")]), (8, Some(3)), "the 0.6B at 8, proj.q4h held");
        assert_eq!(reported_level(3, &[(8, "proj.q4h"), (10, "proj.q4h")]), (10, Some(3)), "the 0.6B at 10, its body held too");
        assert_eq!(reported_level(8, &[]), (8, None), "nothing held");
        assert_eq!(reported_level(9, &[(7, "act.teal")]), (9, None), "a held gear below what ran");
        assert_eq!(reported_level(10, &[(10, "expert.q4h")]), (10, None), "level 10 ran anyway");
    }

    /// Each level's top-k names itself: a MoE layer of the 30B's 8 runs 6 from level 4, reported as
    /// 4, and 4 from level 8, reported as 8, so a level-8 run is judged as level 8; below level 4 it
    /// runs its own and reports nothing. Two experts run one from level 4 on, level 4's gear.
    #[test]
    fn the_experts_a_token_runs_report_the_level_whose_gear_they_are() {
        use super::{qwen3::Qwen3, routing_level};
        let want = |level: u8| match level {
            0..=3 => 0,
            4..=7 => 4,
            _ => 8,
        };
        for level in 0..=10 {
            assert_eq!(routing_level(Qwen3::warp_k(level, 8), 8), want(level), "the 30B's 8 at level {level}");
        }
        assert_eq!(routing_level(Qwen3::warp_k(10, 2), 2), 4, "two experts run one: level 4's gear, at level 10 too");
        assert_eq!(routing_level(Qwen3::warp_k(10, 1), 1), 0, "one expert runs its own");
    }

    #[test]
    fn the_margin_is_the_top_log_probability_less_the_second() {
        use super::{log_softmax_at, top_margin};
        let near = [1.0_f32, 3.0, -2.0, 2.68];
        let want = log_softmax_at(&near, 1) - log_softmax_at(&near, 3);
        assert!((top_margin(&near) - want).abs() < 1e-9, "{} against {want}", top_margin(&near));
        assert!((top_margin(&near) - 0.32).abs() < 1e-6, "{}", top_margin(&near));
        assert!((top_margin(&[0.8_f32, -5.0, 0.0]) - 0.8).abs() < 1e-6, "the top first");
        assert_eq!(top_margin(&[2.0_f32, 7.5, 7.5]), 0.0, "a tie");
    }

    #[test]
    fn the_top_k_are_the_k_likeliest_tokens_most_likely_first_with_their_log_softmax() {
        use super::{log_softmax_at, top_logprobs};
        let logits = [1.0_f32, 3.0, 2.0, 3.0, -1.0];
        let top = top_logprobs(&logits, 3);
        let ids: Vec<u32> = top.iter().map(|p| p.0).collect();
        assert_eq!(ids, [1, 3, 2], "most likely first; a tie goes to the lower id");
        for &(id, lp) in &top {
            assert!((lp - log_softmax_at(&logits, id as usize)).abs() < 1e-12, "token {id}: {lp}");
        }
        assert!(top.windows(2).all(|w| w[0].1 >= w[1].1), "sorted: {top:?}");
        assert_eq!(top_logprobs(&logits, 9).len(), 5, "k past the vocabulary is all of it");
        assert!(top_logprobs(&logits, 0).is_empty());
    }

    #[test]
    fn the_entropy_is_the_whole_distributions_in_nats() {
        use super::entropy_nats;
        assert!((entropy_nats(&[0.0_f32; 4]) - 4f64.ln()).abs() < 1e-9, "uniform over 4: ln 4");
        let halves = [0.5f64.ln() as f32, 0.25f64.ln() as f32, 0.25f64.ln() as f32];
        assert!((entropy_nats(&halves) - 1.5 * 2f64.ln()).abs() < 1e-6, "1/2, 1/4, 1/4: 1.5 ln 2, got {}", entropy_nats(&halves));
        assert!(entropy_nats(&[50.0_f32, -50.0, -50.0]) < 1e-30, "one certain token: 0");
    }

    #[test]
    fn a_prompt_chunk_the_run_was_told_is_the_chunk_the_card_reads_below_its_floor_too() {
        use super::card_chunk;
        // Told 31, a MoE model on the card reads 31-row chunks: the floor is for the default alone.
        assert_eq!(card_chunk(Some(31), 1024), 31, "told 31 under a floor of 1024");
        assert_eq!(card_chunk(Some(1), 1312), 1, "told 1");
        assert_eq!(card_chunk(Some(2048), 1024), 2048, "told more than the floor");
        // Not told: the floor, which pays for each chunk's copies.
        assert_eq!(card_chunk(None, 1024), 1024, "the default under a floor of 1024");
        assert_eq!(card_chunk(None, 1312), 1312, "the default under a floor of 1312");
    }

    #[test]
    fn the_cpu_takes_warp_with_the_card_or_alone_but_never_against_a_card_that_refused() {
        use super::cpu_side;
        let (took, refused, failed) = (Ok(true), Ok(false), Err(String::from("alloc")));
        // A card that took: the CPU's experts take the same level.
        assert_eq!(cpu_side(Some(&took), 1), 1);
        assert_eq!(cpu_side(Some(&took), 2), 2);
        // A card that refused or failed: the CLI says warp does nothing, so the CPU stays strict too.
        assert_eq!(cpu_side(Some(&refused), 1), 0, "a refusing card at level 1");
        assert_eq!(cpu_side(Some(&refused), 2), 0, "a refusing card at level 2");
        assert_eq!(cpu_side(Some(&failed), 2), 0, "a card that failed part-way");
        // No card: the CPU alone takes every level it has a gear for: the attention's softmax from 1,
        // G10's rows from 2.
        assert_eq!(cpu_side(None, 1), 1, "no card at level 1");
        assert_eq!(cpu_side(None, 2), 2, "no card at level 2");
    }
}
