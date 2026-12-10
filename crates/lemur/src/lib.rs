//! lemur — an LLM runtime that decides where every tensor of a model lives.
//!
//! Three tiers: VRAM (`place_in_vram`), RAM (the default — the mapped file, resident once read) and
//! the SSD (`place_on_ssd` — released after every use, so every token reads it again).

pub mod gguf;
pub mod gpu;
pub mod attn8;
pub mod head_sketch;
pub mod layer_drop;
pub mod lda;
pub mod prefault;
pub mod reap;
pub mod teal;
pub mod q4;
pub mod q4h;
pub mod quant;
pub mod qwen3;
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
    /// Where the experts' use counts are read and written; None keeps none.
    experts_file: Option<PathBuf>,
    /// Lay every expert out split in pinned RAM at load ([`gpu::Gpu::pin_experts`]); off unless asked.
    pin_experts: bool,
    /// Byte ranges of the file released after every token, page-aligned inward.
    ssd_ranges: Vec<(usize, usize)>,
    /// What the CPU layers' KV cache stores.
    kv: qwen3::KvType,
    /// How many prompt tokens a run reads at once, on the CPU or wholly in VRAM.
    prompt_chunk: usize,
    /// The dense matrices packed for the CPU's 8-bit prompt, once a run reads its prompt there.
    packs: std::sync::OnceLock<Option<qwen3::CpuPacks>>,
    /// Greedy generation drafts by prompt lookup and verifies on the card (`set_speculate`); off.
    speculate: bool,
    /// A smaller model drafting for this one (`set_draft`), in place of prompt lookup.
    draft: Option<Box<Model>>,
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
pub const WARP_BUILT: u8 = 3;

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
            experts_file: Some(path.with_extension("experts.json")),
            pin_experts: false,
            ssd_ranges: Vec::new(),
            kv: qwen3::KvType::default(),
            prompt_chunk: DEFAULT_PROMPT_CHUNK as usize,
            packs: std::sync::OnceLock::new(),
            speculate: false,
            draft: None,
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
            self.net.pack_for_cpu_releasing(&self.map, &mut |off, len| {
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
        let g = gpu::Gpu::place(&self.map, &self.net, n, head)?;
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
        self.expert_budget = bytes;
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

    /// Whether greedy generation speculates: with the whole model on a card, each step drafts the
    /// tokens that followed the context's last n-gram where it occurred before, and verifies them in
    /// one pass. Off by default: the verify's rows can pick a different token than one token at a
    /// time does, so it CAN CHANGE THE TEXT (the CLI turns it on only under --warp-speed).
    pub fn set_speculate(&mut self, on: bool) {
        self.speculate = on;
    }

    /// The opt-in warp speed at `level`, 1 to `WARP_BUILT`, which CHANGES THE TEXT (`gpu::Gpu::warp`):
    /// call after placing the model. True when it took: on the card, any model wholly in VRAM on a
    /// card with int8 tensor cores; with no card, where every layer runs on the CPU (`warp_level`).
    /// A level not built is an error. The CPU's part
    /// (`qwen3::set_cpu_warp`, process-wide) follows `cpu_side`: with a card, the level only when the
    /// card took it; with none, from level 1 the prompt's warp softmax and from level 2 its G10 rows (one scale a weight row and one
    /// a token), made by `pack_for_cpu`, so call this before it. On the card level 2 is level 1, and level 3 adds int8 attention scores
    /// where the prompt attends on tensor cores (an f16 cache, heads of 128: `gpu::Gpu::warp`).
    pub fn warp(&mut self, level: u8) -> Result<bool, String> {
        if level == 0 || level > WARP_BUILT {
            return Err(format!("warp level {level} is not built: the levels built are 1 to {WARP_BUILT}"));
        }
        // Whether it took is what `warp_level` reports, so run's "is on" and its warp_level field
        // never disagree: with no card the CPU side is set from level 1, but it engages only where every
        // layer runs on the CPU, and G10's rows only where the CPU packs a dense model.
        warp_on(self.gpu.as_mut(), level).map(|_| self.warp_level() > 0)
    }

    /// The warp level in force, on the card and on the experts the CPU runs alike: 0 for the exact
    /// default, and when `warp` did not take here. The card's level, or where the CPU reads the
    /// whole prompt: 3 where it has AVX-VNNI for int8 attention scores (G15, the CPU at level 3), 2
    /// where `pack_for_cpu` will make G10's rows (a dense model the CPU packs, the CPU at level 2),
    /// 1 for the warp softmax; whichever is higher.
    pub fn warp_level(&self) -> u8 {
        let card = self.gpu.as_ref().map_or(0, gpu::Gpu::warp_level);
        let cpu_only = self.gpu.is_none() && self.ssd_ranges.is_empty();
        // Every layer on the CPU (`read_prompt`'s cpu_only): the prompt's attention takes the warp
        // softmax from level 1, and G10's rows add level 2 where the packing makes them.
        let cpu = match qwen3::cpu_warp_level() {
            l if cpu_only && l >= 3 && quant::Packed8::available() => 3,
            l if cpu_only && l >= 2 && self.net.cpu_rows_engage() => 2,
            l if cpu_only && l >= 1 => 1,
            _ => 0,
        };
        card.max(cpu)
    }

    /// Read the prompt `n` tokens at a time (at least 1), on the CPU or with a dense model wholly in
    /// VRAM. The answer is the same at every `n`.
    pub fn set_prompt_chunk(&mut self, n: usize) {
        self.prompt_chunk = n.max(1);
    }

    /// Positions the card reads a `prompt`-token prompt at once when the whole model is in VRAM.
    pub fn gpu_prompt_chunk(&self, prompt: usize) -> usize {
        // A model with experts attends in the f32 flash kernel: past two chunks of its floor, the floor
        // rounds up to whole waves of that kernel's blocks on the card (1312 on a 3090), the same bits
        // a row at any chunk size.
        let c = &self.net.cfg;
        let floor = if self.net.moe_layers().is_empty() {
            DENSE_PROMPT_CHUNK
        } else {
            gpu::moe_prompt_chunk(MOE_PROMPT_CHUNK, prompt, gpu::sm_count(), c.n_head, c.n_kv)
        };
        self.prompt_chunk.max(floor)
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
        self.net.decode_greedy(&self.map, self.gpu.as_ref(), &mut s, &mut history, next, packs, drafter, |t| {
            if !ignore_eos && self.tok.eos.contains(&t) {
                return false;
            }
            emit(&text.push(&self.tok.token_bytes(t)));
            n += 1;
            self.release_ssd_layers();
            n < max_new
        })?;
        Ok(n)
    }

    /// Teacher-forced: how likely the model finds `text` after `prompt_ids`, one entry per token of
    /// `text`. The prompt is read as `generate` reads it and the text fed one token at a time as
    /// `generate` feeds its own answer, so where `text` is the greedy answer every `argmax` is its
    /// token. The first token is scored after the prompt, so the prompt may not be empty.
    pub fn score(&self, prompt_ids: &[u32], text: &[u32]) -> Result<Vec<Scored>, String> {
        if prompt_ids.is_empty() {
            return Err("score needs a prompt: the text's first token is scored after it".into());
        }
        let mut logits = Vec::new();
        let (mut s, mut next, packs) = self.read_prompt(prompt_ids, prompt_ids.len() + text.len(), Some(&mut logits))?;
        let mut out = Vec::with_capacity(text.len());
        for (i, &t) in text.iter().enumerate() {
            out.push(Scored { token: t, logprob: log_softmax_at(&logits, t as usize), argmax: next });
            if i + 1 < text.len() {
                next = self.net.next_token_logits(&self.map, self.gpu.as_ref(), &mut s, t, packs, Some(&mut logits))?;
                self.release_ssd_layers();
            }
        }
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
        }
        let mut next = 0;
        let cpu_only = self.gpu.is_none() && self.ssd_ranges.is_empty();
        if cpu_only {
            self.pack_for_cpu();
        }
        // Decode reads the packed matrices from their packing, as the prompt does.
        let packs = self.packs.get().and_then(Option::as_ref).filter(|_| cpu_only);
        if cpu_only && !prompt_ids.is_empty() {
            // Every layer on the CPU: the prompt in chunks, each layer's weights read once a chunk.
            let logits = self.net.prefill_packed(&self.map, &mut s, prompt_ids, self.prompt_chunk, packs)?;
            next = qwen3::argmax_on(&logits, threads::active_team());
            if let Some(w) = want.as_deref_mut() {
                *w = logits;
            }
        } else if let Some(g) = self.gpu.as_ref().filter(|g| g.can_prefill() && !prompt_ids.is_empty() && self.prompt_chunk > 1) {
            // The whole model in VRAM: the prompt in chunks, each matrix read once a chunk.
            g.prompt_begins(prompt_ids.len());
            next = self.net.prefill_gpu(&self.map, g, &mut s, prompt_ids, self.gpu_prompt_chunk(prompt_ids.len()))?;
            if let Some(w) = want.as_deref_mut() {
                *w = g.logits()?.ok_or("the card read the prompt without its head")?;
            }
        } else {
            for &t in prompt_ids {
                next = self.net.next_token_logits(&self.map, self.gpu.as_ref(), &mut s, t, None, want.as_deref_mut())?;
                self.release_ssd_layers();
            }
        }
        // Every prompt path joins here: from this point a long prompt's expert counts are discounted.
        if let Some(g) = &self.gpu {
            g.prompt_done(prompt_ids.len());
        }
        Ok((s, next, packs))
    }
}

/// One position of a scored text: the token that came, its natural-log probability under the
/// model, and the token greedy decoding would have picked there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scored {
    pub token: u32,
    pub logprob: f64,
    pub argmax: u32,
}

/// `ln softmax(logits)[i]`, summed in f64 from the largest logit down so no term overflows.
fn log_softmax_at(logits: &[f32], i: usize) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max).exp()).sum();
    logits[i] as f64 - max - sum.ln()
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
