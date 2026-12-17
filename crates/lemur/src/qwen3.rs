//! Qwen3 forward pass on the CPU — the reference path every placement is compared against.
//!
//! GQA with per-head QK RMSNorm before NeoX RoPE, tied or separate LM head. The FFN is a SwiGLU MLP
//! (`qwen3`) or a mixture of SwiGLU experts behind a softmax router (`qwen3moe`).
//! Weights are read in place from the mapped file: where they live is the kernel's business,
//! and lemur-trace is what reports it.

use crate::gguf::{DType, Gguf, TensorInfo, Value};
use crate::gpu::Gpu;
use crate::quant;
use crate::threads::Team;
use half::{f16, slice::HalfFloatSliceExt, vec::HalfBitsVecExt};
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct Config {
    pub n_layer: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub vocab: usize,
    /// The GGUF's context_length: how far the run reaches without rope scaling.
    pub ctx_max: usize,
    /// YaRN, on only for a run that needs more than `ctx_max` ([`Config::reach`]).
    pub yarn: Option<Yarn>,
}

impl Config {
    /// Ready the model for `n` positions: past the native context, with YaRN; at or below it,
    /// nothing changes, so a run that fits computes exactly what it did before YaRN existed. Call it
    /// before the model is placed on a card, which copies this config.
    pub fn reach(&mut self, n: usize) {
        if n > self.ctx_max && self.yarn.is_none() {
            self.yarn = Some(Yarn::qwen3(self.head_dim, self.rope_theta));
        }
    }

    /// The most positions a run can have: YaRN's reach, or the native one if that is further.
    pub fn reach_max(&self) -> usize {
        self.ctx_max.max(YARN_CTX)
    }

    /// The positions this run has now: the native context, or YaRN's once [`Config::reach`] turned it on.
    pub fn ctx_now(&self) -> usize {
        if self.yarn.is_some() {
            self.reach_max()
        } else {
            self.ctx_max
        }
    }
}

/// A weight matrix: `rows` rows of `cols` elements, each row contiguous in the file. A 3-D tensor
/// (an expert stack) is its experts' rows one after another.
#[derive(Clone, Copy)]
pub struct Mat {
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub dtype: DType,
    pub(crate) row_bytes: usize,
}

impl Mat {
    fn from(t: &TensorInfo) -> Mat {
        let cols = t.dims[0] as usize;
        let rows = t.dims[1..].iter().product::<u64>() as usize;
        let (be, bb) = t.dtype.block();
        Mat { offset: t.offset, rows, cols, dtype: t.dtype, row_bytes: cols / be * bb }
    }
    pub fn bytes(&self) -> usize {
        self.row_bytes * self.rows
    }
    /// Rows `[from, from + n)` as a matrix of their own.
    pub fn rows_slice(&self, from: usize, n: usize) -> Mat {
        Mat { offset: self.offset + from * self.row_bytes, rows: n, ..*self }
    }
    pub(crate) fn row<'a>(&self, file: &'a [u8], r: usize) -> &'a [u8] {
        let s = self.offset + r * self.row_bytes;
        &file[s..s + self.row_bytes]
    }
}

pub(crate) struct Layer {
    pub(crate) attn_norm: Mat,
    pub(crate) q: Mat,
    pub(crate) k: Mat,
    pub(crate) v: Mat,
    pub(crate) o: Mat,
    pub(crate) q_norm: Mat,
    pub(crate) k_norm: Mat,
    pub(crate) ffn_norm: Mat,
    pub(crate) ffn: Ffn,
}

pub(crate) enum Ffn {
    Dense { gate: Mat, up: Mat, down: Mat },
    Moe(Moe),
}

/// A mixture of experts: the router scores every expert, the `used` best run, weighted by their
/// renormalised softmax scores. `gate`, `up` and `down` hold every expert's rows, expert by expert.
pub struct Moe {
    pub router: Mat,
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
    pub experts: usize,
    pub used: usize,
    /// G09's LDA for running `used` experts, `(a, b)`: the experts' weighted sum `y` becomes
    /// `a ⊙ y + b`. Written only by [`Qwen3::correct`], cleared by [`Qwen3::route_k`].
    pub fix: Option<(Vec<f32>, Vec<f32>)>,
    /// G24's pruning (REAP, --warp level 7): the experts this layer's keep-list drops, ascending. The
    /// router never chooses them: their scores are -inf before the softmax, on the CPU and the card.
    /// Written only by [`Qwen3::prune`].
    pub dropped: Option<Vec<usize>>,
}

impl Moe {
    /// Mask this layer's dropped experts out of `score` (their scores -inf), rows of `experts` each.
    pub fn mask(&self, score: &mut [f32]) {
        if let Some(d) = &self.dropped {
            for row in score.chunks_exact_mut(self.experts) {
                for &e in d {
                    row[e] = f32::NEG_INFINITY;
                }
            }
        }
    }

    /// Expert `e`'s gate, up and down matrices.
    pub fn expert(&self, e: usize) -> [Mat; 3] {
        let (f, d) = (self.gate.rows / self.experts, self.down.rows / self.experts);
        [self.gate.rows_slice(e * f, f), self.up.rows_slice(e * f, f), self.down.rows_slice(e * d, d)]
    }
}

pub struct Qwen3 {
    pub cfg: Config,
    embed: Mat,
    pub(crate) layers: Vec<Layer>,
    pub(crate) out_norm: Mat,
    pub(crate) lm_head: Mat,
    /// G24's dropped layer (--warp level 10, `drop_layer`): skipped wherever the layers run, on the
    /// CPU and the card, so its residual passes straight through. None: every layer runs.
    dropped: Option<usize>,
}

impl Qwen3 {
    /// G24's one dropped layer (--warp level 10), which CHANGES THE TEXT: layer `li` is skipped in
    /// the prompt and decode, on the CPU and the card alike, as if it added nothing to the residual.
    /// Call before placing the model. Layer numbers stay the model's own, so every per-layer table
    /// (keep-lists, TEAL, the 4-bit experts) still finds its layer. A layer past the model's is refused.
    pub fn drop_layer(&mut self, li: usize) -> Result<(), String> {
        if li >= self.layers.len() || self.layers.len() < 2 {
            return Err(format!("layer {li}: this model has {} layers, and one must run", self.layers.len()));
        }
        self.dropped = Some(li);
        Ok(())
    }

    /// The dropped layer (`drop_layer`), if any.
    pub fn dropped_layer(&self) -> Option<usize> {
        self.dropped
    }

    /// Run every layer again.
    pub fn keep_every_layer(&mut self) {
        self.dropped = None;
    }

    /// Whether layer `li` runs (it is not the dropped one).
    pub fn runs(&self, li: usize) -> bool {
        self.dropped != Some(li)
    }

    /// Whether the head is the token embedding itself (a tied head), in Q8_0: then a card holding
    /// the head holds every token's embedding too.
    pub(crate) fn head_is_q8_embed(&self) -> bool {
        self.lm_head.offset == self.embed.offset && self.embed.dtype == DType::Q8_0
    }
}

/// What the KV cache stores, on the CPU and on the card: f16, the default — half the bytes a token
/// of context reads, its output held to the same text on a fixed prompt and to finding every
/// needle, not to f32's bits — or f32, the reference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvType {
    F32,
    #[default]
    F16,
}

/// The KV cache of every layer, per layer, in RAM, in one element type.
enum Cache {
    F32 { k: Vec<Vec<f32>>, v: Vec<Vec<f32>> },
    F16 { k: Vec<Vec<f16>>, v: Vec<Vec<f16>> },
}

/// Per-sequence state: the KV cache and the next position. A layer's cache is allocated when a
/// layer first runs on the CPU: one on the card keeps its cache there, and a model wholly in VRAM
/// starts reading its prompt without zeroing RAM it never touches.
/// The most tokens a prompt-lookup draft proposes.
pub const DRAFT_MAX: usize = 8;

/// Prompt lookup: the tokens that followed the latest earlier occurrence of `history`'s last 3, 2
/// or 1 tokens (the longest that occurs), at most `max`; empty when none does.
pub fn lookup_draft(history: &[u32], max: usize) -> Vec<u32> {
    for n in (1..=3).rev() {
        if history.len() <= n {
            continue;
        }
        let tail = &history[history.len() - n..];
        if let Some(at) = (0..history.len() - n).rev().find(|&i| &history[i..i + n] == tail) {
            let from = at + n;
            return history[from..(from + max).min(history.len())].to_vec();
        }
    }
    Vec::new()
}

/// What proposes a draft for `Qwen3::decode_greedy`: given the tokens so far and a most, the tokens
/// it expects next; empty for none.
pub type Drafter<'a> = dyn FnMut(&[u32], usize) -> Result<Vec<u32>, String> + 'a;

/// A smaller model with the same vocabulary drafting greedily for a larger one: it keeps its own
/// session, reads only the tokens of the history it has not read, and goes back to where its reading
/// last agreed with the history when the larger model kept less than it drafted.
pub struct ModelDrafter<'a> {
    net: &'a Qwen3,
    file: &'a [u8],
    gpu: Option<&'a Gpu>,
    s: Session,
    /// The tokens at the session's positions, in order.
    read: Vec<u32>,
}

impl<'a> ModelDrafter<'a> {
    pub fn new(net: &'a Qwen3, file: &'a [u8], gpu: Option<&'a Gpu>, cap: usize, kv: KvType) -> Result<Self, String> {
        if let Some(g) = gpu {
            g.begin(cap)?;
        }
        Ok(Self { net, file, gpu, s: net.session(cap, kv), read: Vec::new() })
    }

    /// Up to `max` greedy tokens to follow `history`.
    pub fn draft(&mut self, history: &[u32], max: usize) -> Result<Vec<u32>, String> {
        // It reads history's tokens and then all but the last of its own: the context must hold them.
        if history.is_empty() || history.len() > self.s.cap {
            return Ok(Vec::new());
        }
        let max = max.min(self.s.cap + 1 - history.len());
        if max == 0 {
            return Ok(Vec::new());
        }
        // Keep what it read that the history still holds, but read the last token again: what
        // follows it is the first draft.
        let agree = self.read.iter().zip(history).take_while(|(a, b)| a == b).count().min(history.len() - 1);
        self.read.truncate(agree);
        self.s.pos = agree;
        let fresh = &history[agree..];
        let mut pick = match self.gpu {
            Some(g) if fresh.len() > 1 && g.can_prefill() => self.net.prefill_gpu(self.file, g, &mut self.s, fresh, 64)?,
            _ => {
                let mut p = 0;
                for &t in fresh {
                    p = self.net.next_token(self.file, self.gpu, &mut self.s, t)?;
                }
                p
            }
        };
        self.read.extend_from_slice(fresh);
        let mut out = vec![pick];
        while out.len() < max {
            self.read.push(pick);
            pick = self.net.next_token(self.file, self.gpu, &mut self.s, pick)?;
            out.push(pick);
        }
        Ok(out)
    }
}

/// What `decode_greedy`'s drafts did: how many were verified, their tokens, and how many of those
/// decoding would have picked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Speculation {
    pub drafts: usize,
    pub drafted: usize,
    pub accepted: usize,
}

pub struct Session {
    cache: Cache,
    pub pos: usize,
    cap: usize,
    lens: (usize, usize),
    /// WB04: a layer's planar int8 cache once `Qwen3::make_planar` made it, in place of `cache`'s;
    /// empty for a session never made planar.
    planar: Vec<Option<crate::planar::Planes>>,
    /// The gears the planar layers' decode reads run at (`read_gears`); None reads both planes for
    /// every key.
    read: Option<PlanarRead>,
}

/// A session's decode read over its planar layers (`planar_read`): the warp level whose gears it
/// runs, each layer's kept rankings, and what the reads did.
struct PlanarRead {
    level: u8,
    audit: bool,
    kept: Vec<crate::planar_read::Kept>,
    tally: crate::planar_read::Tally,
}

/// The highest warp level whose decode read gears a session runs.
const READ_GEARS_TO: u8 = 6;

impl Session {
    /// Decode reads this session's planar layers with warp `level`'s gears (`planar_read::Read::at`);
    /// with `audit`, each read is also held to the full int8 read.
    pub fn read_gears(&mut self, level: u8, audit: bool) {
        self.read = Some(PlanarRead { level: level.min(READ_GEARS_TO), audit, kept: Vec::new(), tally: Default::default() });
    }

    /// What the planar layers' decode reads did, where `read_gears` asked for a gear that ran.
    pub fn read_tally(&self) -> Option<crate::planar_read::Ran> {
        let layers = self.planar.iter().flatten().count();
        self.read.as_ref().filter(|r| r.tally.heads > 0).map(|r| crate::planar_read::Ran { level: r.level, layers, card: 0, tally: r.tally.clone() })
    }

    /// Whether layer `li` decodes from a planar cache.
    fn is_planar(&self, li: usize) -> bool {
        self.planar.get(li).is_some_and(Option::is_some)
    }

    /// Layer `li`'s cache, allocated if no CPU layer has run there yet.
    fn reserve(&mut self, li: usize) {
        if self.is_planar(li) {
            return;
        }
        match &mut self.cache {
            Cache::F32 { k, v } => reserve(k, v, li, self.lens),
            Cache::F16 { k, v } => reserve(k, v, li, self.lens),
        }
    }

    /// Bytes of KV cache this session holds in RAM.
    pub fn cache_bytes(&self) -> usize {
        let float: usize = match &self.cache {
            Cache::F32 { k, v } => k.iter().chain(v).map(|c| c.len() * 4).sum(),
            Cache::F16 { k, v } => k.iter().chain(v).map(|c| c.len() * 2).sum(),
        };
        float + self.planar.iter().flatten().map(crate::planar::Planes::bytes).sum::<usize>()
    }

    /// What the cache stores.
    pub fn kv_type(&self) -> KvType {
        match self.cache {
            Cache::F32 { .. } => KvType::F32,
            Cache::F16 { .. } => KvType::F16,
        }
    }

    /// Layer `li`'s K and V for positions `0..n`, position-major (`kvd` elements a position, heads of
    /// `hd`), each element's little-endian bytes: `kv_file`'s layout. None where no CPU layer ran.
    pub fn layer_bytes(&self, li: usize, n: usize, kvd: usize, hd: usize) -> Option<(Vec<u8>, Vec<u8>)> {
        match &self.cache {
            Cache::F32 { k, v } => layer_out(&k[li], &v[li], n, kvd, hd),
            Cache::F16 { k, v } => layer_out(&k[li], &v[li], n, kvd, hd),
        }
    }

    /// Set layer `li`'s K and V for positions `0..n` from `layer_bytes`' layout, making its cache.
    pub fn set_layer_bytes(&mut self, li: usize, n: usize, kvd: usize, hd: usize, kb: &[u8], vb: &[u8]) {
        self.reserve(li);
        match &mut self.cache {
            Cache::F32 { k, v } => layer_in(&mut k[li], &mut v[li], n, kvd, hd, kb, vb),
            Cache::F16 { k, v } => layer_in(&mut k[li], &mut v[li], n, kvd, hd, kb, vb),
        }
    }
}

/// K's index of element `e` of position `p` in the blocked layout (`k_cache_len`).
fn k_at(p: usize, e: usize, kvd: usize) -> usize {
    p / STEPS * kvd * STEPS + e * STEPS + p % STEPS
}

/// V's index of element `e` (head `e / hd`, lane `e % hd`) of position `p`: each head's values for
/// every position the cache holds, `cap` of them, one after the other (`prep_and_put_chunk`).
fn v_at(p: usize, e: usize, hd: usize, cap: usize) -> usize {
    (e / hd * cap + p) * hd + e % hd
}

fn layer_out<E: KvElem>(k: &[E], v: &[E], n: usize, kvd: usize, hd: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    if k.is_empty() {
        return None;
    }
    let cap = v.len() / kvd;
    let (mut kb, mut vb) = (Vec::with_capacity(n * kvd * E::BYTES), Vec::with_capacity(n * kvd * E::BYTES));
    for p in 0..n {
        for e in 0..kvd {
            k[k_at(p, e, kvd)].put_le(&mut kb);
            v[v_at(p, e, hd, cap)].put_le(&mut vb);
        }
    }
    Some((kb, vb))
}

fn layer_in<E: KvElem>(k: &mut [E], v: &mut [E], n: usize, kvd: usize, hd: usize, kb: &[u8], vb: &[u8]) {
    let (b, cap) = (E::BYTES, v.len() / kvd);
    for p in 0..n {
        for e in 0..kvd {
            let i = (p * kvd + e) * b;
            k[k_at(p, e, kvd)] = E::from_le(&kb[i..i + b]);
            v[v_at(p, e, hd, cap)] = E::from_le(&vb[i..i + b]);
        }
    }
}

/// An element of the KV cache. Attention reads every element as f32, so the two types run the same
/// arithmetic on the same values: an f16 cache gives what an f32 cache holding its values would.
pub(crate) trait KvElem: Copy + Send + Sync + 'static {
    fn narrow(x: f32) -> Self;
    /// `len` zeros from zeroed memory, so a page of cache is resident only once a position is
    /// written to it, as RAM is in use only for the context reached.
    fn zeroed(len: usize) -> Vec<Self>;
    /// `src` as f32: itself for f32, and widened into `buf` for f16.
    fn widen<'a>(src: &'a [Self], buf: &'a mut Vec<f32>) -> &'a [f32];
    /// `src` itself where it is f32 already.
    fn as_f32(src: &[Self]) -> Option<&[f32]>;
    /// `src` widened into `dst`, of the same length.
    fn widen_into(src: &[Self], dst: &mut [f32]);
    /// `src` itself where it is f16: what a chunk's attention reads in place, widening as it loads.
    fn as_f16(src: &[Self]) -> Option<&[f16]>;
    /// Bytes an element.
    const BYTES: usize;
    /// The element's little-endian bytes, appended to `out`.
    fn put_le(self, out: &mut Vec<u8>);
    /// An element from `BYTES` little-endian bytes.
    fn from_le(b: &[u8]) -> Self;
}

impl KvElem for f32 {
    fn narrow(x: f32) -> f32 {
        x
    }
    fn zeroed(len: usize) -> Vec<f32> {
        vec![0.0; len]
    }
    fn widen<'a>(src: &'a [f32], _: &'a mut Vec<f32>) -> &'a [f32] {
        src
    }
    fn as_f32(src: &[f32]) -> Option<&[f32]> {
        Some(src)
    }
    fn widen_into(src: &[f32], dst: &mut [f32]) {
        dst.copy_from_slice(src);
    }
    fn as_f16(_: &[f32]) -> Option<&[f16]> {
        None
    }
    const BYTES: usize = 4;
    fn put_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_bits().to_le_bytes());
    }
    fn from_le(b: &[u8]) -> f32 {
        f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

impl KvElem for f16 {
    fn narrow(x: f32) -> f16 {
        f16::from_f32(x)
    }
    fn zeroed(len: usize) -> Vec<f16> {
        // As bits: `vec!` of a zero integer is zeroed memory, of an `f16` a write to every element.
        vec![0u16; len].reinterpret_into()
    }
    fn widen<'a>(src: &'a [f16], buf: &'a mut Vec<f32>) -> &'a [f32] {
        buf.resize(src.len(), 0.0);
        src.convert_to_f32_slice(buf);
        buf
    }
    fn as_f32(_: &[f16]) -> Option<&[f32]> {
        None
    }
    fn widen_into(src: &[f16], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len());
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("f16c") {
            // SAFETY: the features the copy is compiled for were just detected; lengths are equal.
            return unsafe { widen_f16c(src, dst) };
        }
        src.convert_to_f32_slice(dst);
    }
    fn as_f16(src: &[f16]) -> Option<&[f16]> {
        Some(src)
    }
    const BYTES: usize = 2;
    fn put_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_bits().to_le_bytes());
    }
    fn from_le(b: &[u8]) -> f16 {
        f16::from_bits(u16::from_le_bytes([b[0], b[1]]))
    }
}

/// f16 to f32 eight at a time by the F16C instruction: exact, as every widening is.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn widen_f16c(src: &[f16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n8 = src.len() / 8 * 8;
    // SAFETY: elements i..i+8 of both, i + 8 <= n8 <= len, are in bounds.
    unsafe {
        for i in (0..n8).step_by(8) {
            let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_cvtph_ps(h));
        }
    }
    for (d, s) in dst[n8..].iter_mut().zip(&src[n8..]) {
        *d = s.to_f32();
    }
}

fn reserve<E: KvElem>(k: &mut [Vec<E>], v: &mut [Vec<E>], li: usize, (kl, vl): (usize, usize)) {
    if k[li].is_empty() {
        k[li] = E::zeroed(kl);
        v[li] = E::zeroed(vl);
    }
}

impl Qwen3 {
    pub fn from_gguf(g: &Gguf) -> Result<Qwen3, String> {
        let arch = g.get("general.architecture").and_then(Value::as_str).unwrap_or("?");
        if arch != "qwen3" && arch != "qwen3moe" {
            return Err(format!("architecture {arch:?} is not supported yet (qwen3 and qwen3moe are)"));
        }
        let u = |k: &str| -> Result<usize, String> {
            g.get(&format!("{arch}.{k}")).and_then(Value::as_u64).map(|v| v as usize).ok_or(format!("GGUF has no {arch}.{k}"))
        };
        let f = |k: &str, d: f64| g.get(&format!("{arch}.{k}")).and_then(Value::as_f64).unwrap_or(d) as f32;
        let t = |name: &str| g.tensor(name).map(Mat::from).ok_or(format!("GGUF has no tensor {name}"));
        let embed = t("token_embd.weight")?;
        let n_head = u("attention.head_count")?;
        let d_model = u("embedding_length")?;
        let cfg = Config {
            n_layer: u("block_count")?,
            d_model,
            d_ff: if arch == "qwen3moe" { u("expert_feed_forward_length")? } else { u("feed_forward_length")? },
            n_head,
            n_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length").unwrap_or(d_model / n_head),
            rope_theta: f("rope.freq_base", 1e6),
            eps: f("attention.layer_norm_rms_epsilon", 1e-6),
            vocab: embed.rows,
            ctx_max: u("context_length")?,
            yarn: None,
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let l = |n: &str| t(&format!("blk.{i}.{n}.weight"));
            layers.push(Layer {
                attn_norm: l("attn_norm")?,
                q: l("attn_q")?,
                k: l("attn_k")?,
                v: l("attn_v")?,
                o: l("attn_output")?,
                q_norm: l("attn_q_norm")?,
                k_norm: l("attn_k_norm")?,
                ffn_norm: l("ffn_norm")?,
                ffn: if arch == "qwen3moe" {
                    Ffn::Moe(Moe {
                        router: l("ffn_gate_inp")?,
                        gate: l("ffn_gate_exps")?,
                        up: l("ffn_up_exps")?,
                        down: l("ffn_down_exps")?,
                        experts: u("expert_count")?,
                        used: u("expert_used_count")?,
                        fix: None,
                        dropped: None,
                    })
                } else {
                    Ffn::Dense { gate: l("ffn_gate")?, up: l("ffn_up")?, down: l("ffn_down")? }
                },
            });
        }
        let lm_head = t("output.weight").unwrap_or(embed);
        Ok(Qwen3 { embed, layers, out_norm: t("output_norm.weight")?, lm_head, cfg, dropped: None })
    }

    pub fn session(&self, cap: usize, kv: KvType) -> Session {
        let kvd = self.cfg.n_kv * self.cfg.head_dim;
        let cap = cap.min(self.cfg.ctx_now());
        let n = self.cfg.n_layer;
        let cache = match kv {
            KvType::F32 => Cache::F32 { k: vec![Vec::new(); n], v: vec![Vec::new(); n] },
            KvType::F16 => Cache::F16 { k: vec![Vec::new(); n], v: vec![Vec::new(); n] },
        };
        Session { cache, pos: 0, cap, lens: (k_cache_len(cap, kvd), cap * kvd), planar: Vec::new(), read: None }
    }

    /// The weight matrices a plan of `n` SSD layers leaves on the SSD: the last `n` layers.
    pub fn ssd_plan(&self, n: usize) -> Vec<Mat> {
        let from = self.layers.len().saturating_sub(n);
        self.layers[from..]
            .iter()
            .flat_map(|l| {
                let ffn = match &l.ffn {
                    Ffn::Dense { gate, up, down } => vec![*gate, *up, *down],
                    Ffn::Moe(m) => vec![m.router, m.gate, m.up, m.down],
                };
                [l.q, l.k, l.v, l.o].into_iter().chain(ffn)
            })
            .collect()
    }

    /// Every MoE layer's expert stacks, layer by layer: what a placement of experts chooses among.
    /// The weight bytes each layer puts in VRAM — attention, its norms, and a dense layer's FFN or a
    /// MoE layer's router; a MoE layer's experts are cached apart — and the head's.
    pub fn vram_bytes(&self) -> (Vec<usize>, usize) {
        let layers = self
            .layers
            .iter()
            .map(|l| {
                let ffn = match &l.ffn {
                    Ffn::Dense { gate, up, down } => gate.bytes() + up.bytes() + down.bytes(),
                    Ffn::Moe(m) => m.router.bytes(),
                };
                [l.attn_norm, l.q, l.k, l.v, l.o, l.q_norm, l.k_norm, l.ffn_norm].iter().map(Mat::bytes).sum::<usize>() + ffn
            })
            .collect();
        (layers, self.out_norm.bytes() + self.lm_head.bytes())
    }

    pub fn moe_layers(&self) -> Vec<&Moe> {
        self.layers.iter().filter_map(|l| if let Ffn::Moe(m) = &l.ffn { Some(m) } else { None }).collect()
    }

    /// Every MoE layer runs its `k` best experts instead of the model's own number, their weights
    /// renormalised over the `k` (warp's top-k gear, which CHANGES THE TEXT). Call before placing the
    /// model, which sizes its buffers by it. More than the model's own number, or 0, is refused.
    pub fn route_k(&mut self, k: usize) -> Result<(), String> {
        let own = self.moe_layers().iter().map(|m| m.used).min().unwrap_or(0);
        if k == 0 || k > own {
            return Err(format!("top-k {k}: this model routes each token to {own} experts, and k must be 1 to {own}"));
        }
        for l in &mut self.layers {
            if let Ffn::Moe(m) = &mut l.ffn {
                m.used = k;
                // A correction is fitted for one k: none survives a change of it.
                m.fix = None;
            }
        }
        Ok(())
    }

    /// G24's pruning (REAP, --warp level 7), which CHANGES THE TEXT: every MoE layer with a keep-list
    /// in `keep` routes among its kept experts alone, on the CPU and the card. Call before placing the
    /// model. How many layers were pruned; a layer whose list is for another expert count, or keeps
    /// fewer experts than a token runs, is left whole.
    pub fn prune(&mut self, keep: &crate::reap::Keep) -> usize {
        let mut pruned = 0;
        for (li, l) in self.layers.iter_mut().enumerate() {
            let Ffn::Moe(m) = &mut l.ffn else { continue };
            let Some(kept) = keep.kept(li).filter(|k| k.len() >= m.used && k.iter().all(|&e| e < m.experts)) else { continue };
            let dropped: Vec<usize> = (0..m.experts).filter(|e| !kept.contains(e)).collect();
            if !dropped.is_empty() {
                m.dropped = Some(dropped);
                pruned += 1;
            }
        }
        pruned
    }

    /// Give every MoE layer `lda`'s correction for the experts it now runs (G09); how many took one.
    pub fn correct(&mut self, lda: &crate::lda::Lda) -> usize {
        let mut took = 0;
        for (li, l) in self.layers.iter_mut().enumerate() {
            if let Ffn::Moe(m) = &mut l.ffn {
                m.fix = lda.get(li, m.used).map(|(a, b)| (a.to_vec(), b.to_vec()));
                took += usize::from(m.fix.is_some());
            }
        }
        took
    }

    /// The experts a token runs at warp `level` (G09) in a layer trained with `used`: its own below
    /// level 4, three quarters of them from 4 and half from 8 (the 30B's 8: 6, then 4), the counts
    /// the sidecar's LDA is fitted for (`lda::ks`); its own where a layer has too few to run fewer.
    pub fn warp_k(level: u8, used: usize) -> usize {
        let ks = crate::lda::ks(used);
        let pick = match level {
            0..=3 => None,
            4..=7 => ks.first(),
            _ => ks.last(),
        };
        pick.copied().unwrap_or(used)
    }

    /// [`Self::moe_layers`] with each one's index among all the layers.
    pub fn moe_layers_indexed(&self) -> Vec<(usize, &Moe)> {
        self.layers.iter().enumerate().filter_map(|(i, l)| if let Ffn::Moe(m) = &l.ffn { Some((i, m)) } else { None }).collect()
    }

    /// Feed one token at `s.pos`; returns the greedy next token, the argmax of the logits. With the
    /// head in VRAM the argmax is taken there, so the logits never cross to the host.
    pub fn next_token(&self, file: &[u8], gpu: Option<&Gpu>, s: &mut Session, token: u32) -> Result<u32, String> {
        self.next_token_packed(file, gpu, s, token, None)
    }

    /// `next_token`, reading the matrices in `packs` from their packing rather than the file's rows:
    /// the same bits, and those rows are never read.
    pub fn next_token_packed(&self, file: &[u8], gpu: Option<&Gpu>, s: &mut Session, token: u32, packs: Option<&CpuPacks>) -> Result<u32, String> {
        self.next_token_logits(file, gpu, s, token, packs, None)
    }

    /// `next_token_packed`, and with `want`, the logits its argmax read written into it: downloaded
    /// from the card when the head runs there, else the CPU's own.
    pub fn next_token_logits(&self, file: &[u8], gpu: Option<&Gpu>, s: &mut Session, token: u32, packs: Option<&CpuPacks>, want: Option<&mut Vec<f32>>) -> Result<u32, String> {
        // --warp level 7 (G24, TEAL): every site's input sparsified, and multiplied a column at a time.
        let tp = packs.and_then(CpuPacks::teal);
        let mvg = |jobs: &mut [(Mat, &[f32], &mut [f32])]| match tp {
            Some(t) => matvec_group_teal_on(file, jobs, t, packs, crate::threads::active_team()),
            None => matvec_group_packed_on(file, jobs, packs, crate::threads::active_team()),
        };
        let mv = |m: Mat, x: &[f32], out: &mut [f32]| -> Result<(), String> {
            mvg(&mut [(m, x, out)]);
            Ok(())
        };
        let sparse = |li: usize, site: Site, x: &[f32]| tp.map(|t| t.sparsify(li, site, x));
        let c = &self.cfg;
        if s.pos >= s.cap {
            return Err(format!("context full at {} tokens", s.cap));
        }
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_kv);
        let kvd = nkv * hd;
        let mut x = vec![0.0f32; c.d_model];
        quant::dequant(self.embed.dtype, self.embed.row(file, token as usize), &mut x);
        let mut h = vec![0.0f32; c.d_model];
        let mut q = vec![0.0f32; nh * hd];
        let mut k = vec![0.0f32; kvd];
        let mut v = vec![0.0f32; kvd];
        let mut att = vec![0.0f32; nh * hd];
        let mut g = vec![0.0f32; c.d_ff];
        let mut up = vec![0.0f32; c.d_ff];
        let pos = s.pos;

        // The GPU layers come first and run whole on the device.
        let on_gpu = gpu.map_or(0, Gpu::n_layers);
        if let Some(g) = gpu.filter(|_| on_gpu > 0) {
            if let Some(next) = g.forward(&mut x, pos, self, file)? {
                s.pos += 1;
                if let Some(w) = want {
                    *w = g.logits()?.ok_or("the card picked a token without its head")?;
                }
                return Ok(next);
            }
        }

        let rope = rope_table_scaled(hd, pos, c.rope_theta, c.yarn.as_ref());
        // --warp level 10 (G24): the dropped layer's residual passes straight through.
        for (li, l) in self.layers.iter().enumerate().skip(on_gpu).filter(|(li, _)| self.runs(*li)) {
            rmsnorm(&mut h, &x, &norm_of(file, l.attn_norm), c.eps);
            let hs = sparse(li, Site::Qkv, &h);
            let hq = hs.as_deref().unwrap_or(&h);
            mvg(&mut [(l.q, hq, &mut q[..]), (l.k, hq, &mut k[..]), (l.v, hq, &mut v[..])]);
            let (qn, kn) = (norm_of(file, l.q_norm), norm_of(file, l.k_norm));
            let p = Prep { qn: &qn, kn: &kn, rope: &rope, eps: c.eps };
            let (heads, team) = (Heads { hd, nh, nkv }, crate::threads::active_team());
            s.reserve(li);
            if let Some(pl) = s.planar.get_mut(li).and_then(Option::as_mut) {
                // WB04: the position joins the planes, and attention reads them.
                prep_only(&mut q, &mut k, &p, hd);
                pl.put(pos, &k, &v);
                let scale = 1.0 / (hd as f32).sqrt();
                match s.read.as_mut().and_then(|r| crate::planar_read::Read::at(r.level, li).map(|g| (r, g))) {
                    Some((r, gears)) => {
                        r.kept.resize_with(c.n_layer, Default::default);
                        pl.read(&q, pos + 1, nh, scale, &gears, &mut r.kept[li], r.audit, &mut r.tally, &mut att);
                    }
                    None => pl.attend(&q, pos + 1, nh, scale, &mut att),
                }
            } else {
                match &mut s.cache {
                    Cache::F32 { k: kc, v: vc } => put_and_attend(&mut q, &mut k, &v, &p, &mut kc[li], &mut vc[li], pos, heads, &mut att, team),
                    Cache::F16 { k: kc, v: vc } => put_and_attend(&mut q, &mut k, &v, &p, &mut kc[li], &mut vc[li], pos, heads, &mut att, team),
                }
            }
            let atts = sparse(li, Site::O, &att);
            mv(l.o, atts.as_deref().unwrap_or(&att), &mut h)?;
            for (a, b) in x.iter_mut().zip(&h) {
                *a += b;
            }

            rmsnorm(&mut h, &x, &norm_of(file, l.ffn_norm), c.eps);
            let swiglu = |[gm, um, dm]: [Mat; 3], h: &[f32], g: &mut [f32], up: &mut [f32], out: &mut [f32]| {
                let hs = sparse(li, Site::GateUp, h);
                let h = hs.as_deref().unwrap_or(h);
                mvg(&mut [(gm, h, &mut *g), (um, h, &mut *up)]);
                silu_mul_on(g, up, crate::threads::active_team());
                let gs = sparse(li, Site::Down, g);
                mvg(&mut [(dm, gs.as_deref().unwrap_or(g), out)]);
            };
            match &l.ffn {
                Ffn::Dense { gate, up: u, down } => {
                    let mut out = vec![0.0f32; c.d_model];
                    swiglu([*gate, *u, *down], &h, &mut g, &mut up, &mut out);
                    for (a, b) in x.iter_mut().zip(&out) {
                        *a += b;
                    }
                }
                Ffn::Moe(m) => {
                    let mut score = vec![0.0f32; m.experts];
                    matvec(file, m.router, &h, &mut score);
                    let mut out = vec![0.0f32; c.d_model];
                    moe_ffn(file, m, c.d_ff, &h, &mut score, &mut out);
                    for (a, b) in x.iter_mut().zip(&out) {
                        *a += b;
                    }
                }
            }
        }
        if let Some((g, next)) = gpu.map(|g| g.head_next(&x).map(|n| n.map(|n| (g, n)))).transpose()?.flatten() {
            s.pos += 1;
            if let Some(w) = want {
                *w = g.logits()?.ok_or("the card picked a token without its head")?;
            }
            return Ok(next);
        }
        // --warp level 2 (G18): only the argmax is wanted, so the head's sketch picks it.
        if let (None, Some(sk)) = (&want, packs.and_then(CpuPacks::sketch)) {
            let h = self.head_input(file, &x);
            s.pos += 1;
            return Ok(sk.pick(file, self.lm_head, &h).0);
        }
        let logits = self.head_logits(file, &x);
        s.pos += 1;
        let next = argmax_on(&logits, crate::threads::active_team());
        if let Some(w) = want {
            *w = logits;
        }
        Ok(next)
    }

    /// What the head multiplies: the hidden state `x` that leaves the last layer, normed.
    fn head_input(&self, file: &[u8], x: &[f32]) -> Vec<f32> {
        let mut h = vec![0.0f32; self.cfg.d_model];
        rmsnorm(&mut h, x, &norm_of(file, self.out_norm), self.cfg.eps);
        h
    }

    /// WB04: turn `s`'s cache, as the prompt left it, into the planar int8 cache (`planar::Planes`),
    /// layer by layer, and free the float cache: every later token decodes from the planes. K's
    /// centre and scales are fitted to the prompt's own keys. A layer the card holds has no cache here.
    pub fn make_planar(&self, s: &mut Session, gears: crate::planar::Gears) -> crate::planar::Made {
        let (hd, nkv, n, cap) = (self.cfg.head_dim, self.cfg.n_kv, s.pos, s.cap);
        fn of<E: KvElem>(li: usize, kc: &[E], vc: &[E], shape: (usize, usize, usize, usize), gears: crate::planar::Gears) -> crate::planar::Planes {
            let (hd, nkv, n, cap) = shape;
            let kvd = nkv * hd;
            let (mut buf, mut k, mut v) = (Vec::new(), vec![0.0f32; kvd], vec![0.0f32; kvd]);
            let mut key = |pos: usize, k: &mut [f32]| {
                let block = E::widen(&kc[pos / STEPS * kvd * STEPS..(pos / STEPS + 1) * kvd * STEPS], &mut buf);
                k.iter_mut().enumerate().for_each(|(e, x)| *x = block[e * STEPS + pos % STEPS]);
            };
            let mut fit = crate::planar::KFit::new(hd, nkv, gears.rotate);
            for pos in 0..n {
                key(pos, &mut k);
                fit.mean(&k);
            }
            fit.centred();
            for pos in 0..n {
                key(pos, &mut k);
                fit.peak(&k);
            }
            let mut planes = crate::planar::Planes::new(li, hd, nkv, cap, gears, fit.scales());
            let vcap = vc.len() / kvd;
            for pos in 0..n {
                key(pos, &mut k);
                for kvh in 0..nkv {
                    E::widen_into(&vc[(kvh * vcap + pos) * hd..(kvh * vcap + pos + 1) * hd], &mut v[kvh * hd..(kvh + 1) * hd]);
                }
                planes.put(pos, &k, &v);
            }
            planes
        }
        let mut made = crate::planar::Made::default();
        s.planar.resize_with(self.cfg.n_layer, || None);
        for li in 0..self.cfg.n_layer {
            let (planes, replaced) = match &mut s.cache {
                Cache::F32 { k, v } if !k[li].is_empty() => {
                    let p = of(li, &k[li], &v[li], (hd, nkv, n, cap), gears);
                    (p, 4 * (std::mem::take(&mut k[li]).len() + std::mem::take(&mut v[li]).len()))
                }
                Cache::F16 { k, v } if !k[li].is_empty() => {
                    let p = of(li, &k[li], &v[li], (hd, nkv, n, cap), gears);
                    (p, 2 * (std::mem::take(&mut k[li]).len() + std::mem::take(&mut v[li]).len()))
                }
                _ => continue,
            };
            made.add(&planes, replaced as u64);
            s.planar[li] = Some(planes);
        }
        made
    }

    /// The logits of the hidden state `x` that leaves the last layer.
    fn head_logits(&self, file: &[u8], x: &[f32]) -> Vec<f32> {
        let h = self.head_input(file, x);
        let mut logits = vec![0.0f32; self.lm_head.rows];
        matvec(file, self.lm_head, &h, &mut logits);
        logits
    }

    /// Feed `tokens` from `s.pos` on, every layer on the CPU, `chunk` at a time; return the logits
    /// after the last. Each chunk reads every layer's weights once for all its tokens, attends
    /// causally, and stores every position's keys and values. The logits and the cache are the
    /// same bits whatever the chunk size; with Q8_0 matrices they are near `next_token`'s, not on
    /// them, as the prompt rounds its activations to 8 bits (`matmul_group_on`) and decode does not.
    pub fn prefill(&self, file: &[u8], s: &mut Session, tokens: &[u32], chunk: usize) -> Result<Vec<f32>, String> {
        self.prefill_packed(file, s, tokens, chunk, None)
    }

    /// `prefill`, reading the matrices in `packs` from their packing: the same bits, faster. On the
    /// prompt's team, which can be wider than decode's: every task's arithmetic is its own, so the
    /// bits do not depend on how many threads share them.
    pub fn prefill_packed(&self, file: &[u8], s: &mut Session, tokens: &[u32], chunk: usize, packs: Option<&CpuPacks>) -> Result<Vec<f32>, String> {
        self.prefill_on(file, s, tokens, chunk, packs, crate::threads::active_prompt_team())
    }

    /// Read `tokens` from position 0 in a session of their own, every layer on the CPU, `chunk` at a
    /// time, `tap` seeing what each layer reads and writes (`Seen`): what a calibration pass fits to
    /// (`lda`, `reap`, `teal`, `layer_drop`). The model's own arithmetic, `prefill`'s.
    pub(crate) fn calibrate(&self, file: &[u8], tokens: &[u32], chunk: usize, tap: &mut Tap) -> Result<(), String> {
        if tokens.is_empty() {
            return Err("calibration: no tokens".into());
        }
        #[cfg(test)]
        CALIBRATIONS.with(|n| n.set(n.get() + 1));
        let mut s = self.session(tokens.len(), KvType::F32);
        for part in tokens.chunks(chunk.max(1)) {
            self.forward_chunk(file, &mut s, part, None, None, Some(&mut *tap));
        }
        Ok(())
    }

    /// `prefill_packed` on `team`, or on the pool when there is none: the same bits either way.
    pub(crate) fn prefill_on(&self, file: &[u8], s: &mut Session, tokens: &[u32], chunk: usize, packs: Option<&CpuPacks>, team: Option<&Team>) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("prefill: no tokens".into());
        }
        if s.pos + tokens.len() > s.cap {
            return Err(format!("context full at {} tokens", s.cap));
        }
        if !s.planar.is_empty() {
            return Err("prefill: this session's cache is planar (written once after its prompt); a second prompt needs a new session".into());
        }
        // Equal chunks of at most `chunk`, as `prefill_gpu` reads them: 535 tokens in chunks of 64
        // are nine of 59 or 60, all read in 8 bits, not eight of 64 and a 23-token tail under
        // GEMM_MIN that reads the whole model again in decode's f32. Only a packed run splits so:
        // an unpacked one (a model with experts, a CPU without AVX-VNNI) reads every chunk in f32,
        // so it keeps chunks of `chunk` and a remainder, as it always has.
        let parts = tokens.len().div_ceil(chunk.max(1));
        let size = if packs.is_some() { tokens.len().div_ceil(parts) } else { chunk.max(1) };
        let mut last = Vec::new();
        for part in tokens.chunks(size) {
            last = self.forward_chunk(file, s, part, packs, team, None);
        }
        Ok(self.head_logits(file, &last))
    }

    /// Every dense layer's Q8_0 matrices packed for the CPU, from the mapped `file`; None where the
    /// CPU cannot run the packed dot, for a model with experts, whose prompt keeps f32 activations,
    /// or past `PACK_LIMIT`. The prompt and decode then read the packing in place of the matrices'
    /// rows: new memory, the same size as those rows (and 1/17 more for the prompt's sums).
    pub fn pack_for_cpu(&self, file: &[u8]) -> Option<CpuPacks> {
        self.pack_for_cpu_within(file, PACK_LIMIT)
    }

    /// `pack_for_cpu`, calling `packed(offset, length)` with each matrix's bytes in the file as soon
    /// as it is packed, so the caller can let those pages go one matrix at a time.
    /// At --warp level 2 or more (`set_cpu_warp`, read here once) the packing holds G10's rows too.
    /// With `teal` (the sidecar's thresholds) it holds TEAL's columns too, from --warp level 7.
    pub fn pack_for_cpu_releasing(&self, file: &[u8], teal: Option<crate::teal::Teal>, packed: &mut dyn FnMut(usize, usize)) -> Option<CpuPacks> {
        self.pack_for_cpu_at_warp(file, teal, cpu_warp_level(), packed)
    }

    /// `pack_for_cpu_releasing` at --warp level `warp` rather than the process's. G18's head sketch
    /// is held (`warp_g18`): made only where LEMUR_WARP_G18=1 asks for it.
    pub fn pack_for_cpu_at_warp(&self, file: &[u8], teal: Option<crate::teal::Teal>, warp: u8, packed: &mut dyn FnMut(usize, usize)) -> Option<CpuPacks> {
        self.pack_for_cpu_at_warp_g18(file, teal, warp, warp_g18(|k| std::env::var(k).ok()), packed)
    }

    /// `pack_for_cpu_at_warp`, with G18's head sketch beside G10's rows where `g18`.
    pub fn pack_for_cpu_at_warp_g18(&self, file: &[u8], teal: Option<crate::teal::Teal>, warp: u8, g18: bool, packed: &mut dyn FnMut(usize, usize)) -> Option<CpuPacks> {
        // The 25% thresholds from level 7, the 40% from level 9 (`Teal::index_for`).
        let teal = teal.and_then(|t| t.index_for(warp).map(|i| (t, i)));
        self.pack_where_releasing(file, PACK_LIMIT, quant::Packed8::available(), warp >= 2, g18, teal, packed)
    }

    /// `pack_for_cpu_within` with --warp level 2's rows (G10) and G18's head sketch as well, whatever
    /// the process's level.
    pub fn pack_for_cpu_with_rows(&self, file: &[u8], limit: usize) -> Option<CpuPacks> {
        self.pack_where_releasing(file, limit, quant::Packed8::available(), true, true, None, &mut |_, _| {})
    }

    /// `pack_for_cpu_within` with TEAL (G24) at `teal`'s level `level` (0: 25%), whatever the
    /// process's level, and without G10's rows.
    pub fn pack_for_cpu_with_teal(&self, file: &[u8], limit: usize, teal: crate::teal::Teal, level: usize) -> Option<CpuPacks> {
        self.pack_where_releasing(file, limit, quant::Packed8::available(), false, false, Some((teal, level)), &mut |_, _| {})
    }

    /// `pack_for_cpu`, packing nothing where the packing would hold more than `limit` bytes.
    pub fn pack_for_cpu_within(&self, file: &[u8], limit: usize) -> Option<CpuPacks> {
        self.pack_where(file, limit, quant::Packed8::available())
    }

    /// `pack_for_cpu_within` on a CPU with AVX-VNNI or without it, as `vnni` says.
    fn pack_where(&self, file: &[u8], limit: usize, vnni: bool) -> Option<CpuPacks> {
        self.pack_where_releasing(file, limit, vnni, false, false, None, &mut |_, _| {})
    }

    /// What `pack_where_releasing` would make within `limit`, decided without making it: the
    /// matrices it packs, whether it packs at all, and whether G10's rows fit beside the packing.
    /// The one place the decision is written, so `Model::warp_level` reports what the packing does.
    fn packing_plan(&self, limit: usize, vnni: bool) -> (Vec<Mat>, bool, bool) {
        if !vnni || !self.moe_layers().is_empty() {
            return (Vec::new(), false, false);
        }
        let mut mats: Vec<Mat> = Vec::new();
        for l in &self.layers {
            let Ffn::Dense { gate, up, down } = &l.ffn else { continue };
            for m in [l.q, l.k, l.v, l.o, *gate, *up, *down] {
                if m.dtype == DType::Q8_0 && m.cols % 32 == 0 && m.rows >= 8 && !mats.iter().any(|x| x.offset == m.offset) {
                    mats.push(m);
                }
            }
        }
        let pack_bytes = mats.iter().map(|m| quant::Packed8::bytes_for(m.rows, m.cols)).sum::<usize>();
        if pack_bytes > limit {
            return (mats, false, false);
        }
        // G10's rows and, with them, G18's head sketch.
        let row_bytes = mats.iter().map(|m| quant::RowQ8x8::bytes_for(m.rows, m.cols)).sum::<usize>() + crate::head_sketch::HeadSketch::bytes_for(self.lm_head);
        let rows_fit = !mats.is_empty() && mats.iter().all(|m| m.rows % 8 == 0) && pack_bytes + row_bytes <= limit;
        (mats, true, rows_fit)
    }

    /// Whether `pack_for_cpu_releasing` at --warp level 2 makes G10's rows for this model on this CPU.
    pub fn cpu_rows_engage(&self) -> bool {
        self.packing_plan(PACK_LIMIT, quant::Packed8::available()).2
    }

    /// With `rows`, each matrix rounded to one scale a row as well (G10), made from the file before
    /// `packed` lets its pages go; none where every matrix's rows do not come in eights, or where
    /// the packing and the rows together would pass `limit` (the prompt then takes the packing).
    /// With `teal` (G24, --warp level 7), each matrix a column at a time as well, for decode's
    /// sparsified inputs; none where that would take the packing past `limit`. With `g18` as well as
    /// the rows, the head's 4-bit sketch (G18).
    #[allow(clippy::too_many_arguments)]
    fn pack_where_releasing(&self, file: &[u8], limit: usize, vnni: bool, rows: bool, g18: bool, teal: Option<(crate::teal::Teal, usize)>, packed: &mut dyn FnMut(usize, usize)) -> Option<CpuPacks> {
        let (mats, packs, rows_fit) = self.packing_plan(limit, vnni);
        if !packs {
            return None;
        }
        let rows = rows && rows_fit;
        let teal = teal.filter(|_| self.teal_fits(limit, vnni, rows));
        let mut by_offset = std::collections::HashMap::new();
        let mut by_rows = std::collections::HashMap::new();
        let mut cols = std::collections::HashMap::new();
        for m in &mats {
            let bytes = &file[m.offset..m.offset + m.bytes()];
            by_offset.insert(m.offset, quant::Packed8::of(bytes, m.rows, m.cols));
            if rows {
                by_rows.insert(m.offset, quant::RowQ8x8::of(bytes, m.rows, m.cols));
            }
            if teal.is_some() {
                cols.insert(m.offset, quant::ColQ8::of(bytes, m.rows, m.cols));
            }
            packed(m.offset, m.bytes());
        }
        let ranges = mats.iter().map(|m| (m.offset, m.bytes())).collect();
        // G18 rides with G10's rows when asked for: the head is never among the packed matrices, so
        // its rows stay in the file for the exact rescoring.
        let sketch = if rows && g18 { crate::head_sketch::HeadSketch::of(file, self.lm_head) } else { None };
        let teal = teal.map(|(teal, level)| TealPacks { teal, level, cols, zeroed: 0.into(), seen: 0.into() });
        Some(CpuPacks { by_offset, rows: by_rows, sketch, teal, ranges })
    }

    /// Whether TEAL's columns (G24) fit beside the packing, with G10's rows and the head sketch where
    /// `rows`, within `limit`.
    fn teal_fits(&self, limit: usize, vnni: bool, rows: bool) -> bool {
        let (mats, packs, rows_fit) = self.packing_plan(limit, vnni);
        let sum = |f: fn(usize, usize) -> usize| mats.iter().map(|m| f(m.rows, m.cols)).sum::<usize>();
        let row_bytes = if rows && rows_fit { sum(quant::RowQ8x8::bytes_for) + crate::head_sketch::HeadSketch::bytes_for(self.lm_head) } else { 0 };
        packs && sum(quant::Packed8::bytes_for) + row_bytes + sum(quant::ColQ8::bytes_for) <= limit
    }

    /// Whether `pack_for_cpu_releasing` at --warp level 7 makes TEAL's columns for this model on this
    /// CPU, given the sidecar's thresholds.
    pub fn cpu_teal_engages(&self) -> bool {
        let vnni = quant::Packed8::available();
        self.teal_fits(PACK_LIMIT, vnni, true)
    }

    /// Feed `tokens` from `s.pos` on with the whole model in VRAM, `chunk` at a time; return the
    /// greedy token after the last. Needs `gpu.can_prefill()`. The tokens and the cache on the card
    /// are `next_token`'s, one token at a time, bit for bit.
    pub fn prefill_gpu(&self, file: &[u8], gpu: &Gpu, s: &mut Session, tokens: &[u32], chunk: usize) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err("prefill: no tokens".into());
        }
        if s.pos + tokens.len() > s.cap {
            return Err(format!("context full at {} tokens", s.cap));
        }
        let d = self.cfg.d_model;
        // Equal chunks of at most `chunk`: 535 tokens read as 268 + 267, not 512 and a 23-token tail
        // below GEMM_MIN that runs decode's per-row sums.
        let parts = tokens.len().div_ceil(chunk.max(1));
        let mut chunks = Vec::with_capacity(parts);
        let mut pos = s.pos;
        for part in tokens.chunks(tokens.len().div_ceil(parts)) {
            chunks.push((pos, part));
            pos += part.len();
        }
        // A tied head on the card holds the embeddings: send the ids, not the rows.
        let embeds = |part: &[u32]| {
            let mut xs = vec![0.0f32; part.len() * d];
            for (&t, x) in part.iter().zip(xs.chunks_exact_mut(d)) {
                quant::dequant(self.embed.dtype, self.embed.row(file, t as usize), x);
            }
            xs
        };
        let embeds: Option<crate::gpu::ChunkEmbeds> = if self.head_is_q8_embed() { None } else { Some(&embeds) };
        // The chunks are one prompt, read in order: the card carries what each leaves for the next.
        gpu.prompt_open(s.pos + tokens.len());
        let read = gpu.prefill_chunks(&chunks, embeds, self, file);
        gpu.prompt_close();
        let next = read?;
        s.pos += tokens.len();
        Ok(next)
    }

    /// Greedy tokens after `history`, starting with `next`, handed to `take` one at a time until it
    /// returns false; each taken token joins `history`. With a `drafter` and the whole model on a card,
    /// each step first asks the drafter for up to n tokens to follow `history` (prompt lookup, or a
    /// smaller model) and verifies them in one pass, keeping what decoding one token at a time would
    /// have picked: the tokens are the same either way.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_greedy(&self, file: &[u8], gpu: Option<&Gpu>, s: &mut Session, history: &mut Vec<u32>, mut next: u32, packs: Option<&CpuPacks>, mut drafter: Option<&mut Drafter>, mut take: impl FnMut(u32) -> bool) -> Result<Speculation, String> {
        let card = gpu.filter(|g| drafter.is_some() && g.can_prefill());
        let mut spec = Speculation::default();
        loop {
            if !take(next) {
                return Ok(spec);
            }
            history.push(next);
            // Room for the token and its draft in the context and in one verify.
            let room = s.cap.saturating_sub(s.pos + 1).min(crate::gpu::VERIFY_MAX - 1).min(DRAFT_MAX);
            let draft = match (card, drafter.as_deref_mut()) {
                (Some(_), Some(d)) if room > 0 => d(history, room)?,
                _ => Vec::new(),
            };
            let Some(g) = card.filter(|_| !draft.is_empty()) else {
                next = self.next_token_packed(file, gpu, s, next, packs)?;
                continue;
            };
            // Row i's greedy token is what follows row i; the draft's tokens stand while each is the
            // one its row before picks, and the first that is not is replaced by that pick.
            let rows: Vec<u32> = std::iter::once(next).chain(draft.iter().copied()).collect();
            let p0 = s.pos;
            let picks = self.verify_gpu(file, g, s, &rows)?;
            let kept = draft.iter().zip(&picks).take_while(|(d, p)| d == p).count();
            s.pos = p0 + 1 + kept;
            spec.drafts += 1;
            spec.drafted += draft.len();
            spec.accepted += kept;
            for &t in &draft[..kept] {
                if !take(t) {
                    return Ok(spec);
                }
                history.push(t);
            }
            next = picks[kept];
        }
    }

    /// Read `tokens` from `s.pos` on in one pass with the whole model in VRAM, and return the greedy
    /// token after each: what decoding each position alone picks. At most `gpu::VERIFY_MAX` tokens.
    pub fn verify_gpu(&self, file: &[u8], gpu: &Gpu, s: &mut Session, tokens: &[u32]) -> Result<Vec<u32>, String> {
        if tokens.is_empty() {
            return Err("verify: no tokens".into());
        }
        if s.pos + tokens.len() > s.cap {
            return Err(format!("context full at {} tokens", s.cap));
        }
        let picks = if self.head_is_q8_embed() {
            gpu.verify(crate::gpu::PromptRows::Tokens(tokens), s.pos, tokens.len(), self, file)?
        } else {
            let d = self.cfg.d_model;
            let mut xs = vec![0.0f32; tokens.len() * d];
            for (&t, x) in tokens.iter().zip(xs.chunks_exact_mut(d)) {
                quant::dequant(self.embed.dtype, self.embed.row(file, t as usize), x);
            }
            gpu.verify(crate::gpu::PromptRows::Embeds(&xs), s.pos, tokens.len(), self, file)?
        };
        s.pos += tokens.len();
        Ok(picks)
    }

    /// `tokens` at positions `s.pos..`, through every layer: the hidden state of the last.
    /// The first of a `b`-row chunk's rows layer `li` runs past its K and V store (G11): the last
    /// row alone in the last layer, the only one whose hidden state leaves the chunk, unless a
    /// calibration pass is `tapped` and sees every row; every row in any other layer.
    fn rows_from(&self, li: usize, b: usize, tapped: bool) -> usize {
        if !tapped && li + 1 == self.layers.len() {
            b - 1
        } else {
            0
        }
    }

    fn forward_chunk(&self, file: &[u8], s: &mut Session, tokens: &[u32], packs: Option<&CpuPacks>, team: Option<&Team>, mut tap: Option<&mut Tap>) -> Vec<f32> {
        let c = &self.cfg;
        let (hd, nh, nkv, d, b) = (c.head_dim, c.n_head, c.n_kv, c.d_model, tokens.len());
        let (qd, kvd) = (nh * hd, nkv * hd);
        let pos0 = s.pos;
        // 8-bit activations by the card's rule, so the CPU and the card read a prompt alike: for a
        // dense model only (on one with experts they changed the 30B's text on long prompts), and
        // only for a chunk of GEMM_MIN tokens or more; a shorter one keeps decode's f32 sums.
        let q8 = self.moe_layers().is_empty() && b >= crate::gpu::GEMM_MIN;
        let mut x = vec![0.0f32; b * d];
        for (xi, &t) in x.chunks_exact_mut(d).zip(tokens) {
            quant::dequant(self.embed.dtype, self.embed.row(file, t as usize), xi);
        }
        let (mut h, mut out) = (vec![0.0f32; b * d], vec![0.0f32; b * d]);
        let (mut q, mut k, mut v, mut att) = (vec![0.0f32; b * qd], vec![0.0f32; b * kvd], vec![0.0f32; b * kvd], vec![0.0f32; b * qd]);
        let (mut g, mut up) = (vec![0.0f32; b * c.d_ff], vec![0.0f32; b * c.d_ff]);
        let ropes: Vec<Vec<(f32, f32)>> = (0..b).map(|i| rope_table_scaled(hd, pos0 + i, c.rope_theta, c.yarn.as_ref())).collect();
        let heads = Heads { hd, nh, nkv };
        // Every row of the chunk normed, and every row's residual added, one token per task in one
        // dispatch: each row gets the serial loop's arithmetic, so the bits are the same.
        let norm_all = |h: &mut [f32], x: &[f32], w: &[f32]| rows_on(team, h, d, |i, hi| rmsnorm(hi, &x[i * d..(i + 1) * d], w, c.eps));
        let add_all = |x: &mut [f32], h: &[f32]| {
            rows_on(team, x, d, |i, xi| {
                for (a, hv) in xi.iter_mut().zip(&h[i * d..(i + 1) * d]) {
                    *a += hv;
                }
            })
        };
        // --warp level 10 (G24): the dropped layer's residual passes straight through.
        for (li, l) in self.layers.iter().enumerate().filter(|(li, _)| self.runs(*li)) {
            if let Some(t) = tap.as_deref_mut() {
                t(li, Seen::Input(&x));
            }
            norm_all(&mut h, &x, &norm_of(file, l.attn_norm));
            if let Some(t) = tap.as_deref_mut() {
                t(li, Seen::Act(Site::Qkv, &h));
            }
            matmul_group_on(file, &mut [(l.q, &h[..], &mut q[..]), (l.k, &h[..], &mut k[..]), (l.v, &h[..], &mut v[..])], b, q8, packs, team);
            let (qn, kn) = (norm_of(file, l.q_norm), norm_of(file, l.k_norm));
            s.reserve(li);
            match &mut s.cache {
                Cache::F32 { k: kc, v: vc } => prep_and_put_chunk(&mut q, &mut k, &v, &qn, &kn, &ropes, c.eps, &mut kc[li], &mut vc[li], pos0, heads, team),
                Cache::F16 { k: kc, v: vc } => prep_and_put_chunk(&mut q, &mut k, &v, &qn, &kn, &ropes, c.eps, &mut kc[li], &mut vc[li], pos0, heads, team),
            }
            // G11 (STRICT): only the last row's hidden state leaves the chunk, and the cache already
            // holds every row's K and V, so past this point the last layer runs the last row alone.
            // Each row's arithmetic is its own (attention per query, matmuls per column, norms and
            // SwiGLU per row, experts per row) and q8 stays the whole chunk's choice, so that row
            // keeps its bits. A calibration pass (`tap`) sees every row, so it keeps them all.
            let r = self.rows_from(li, b, tap.is_some());
            let n = b - r;
            let (q, att, x) = (&q[r * qd..], &mut att[r * qd..], &mut x[r * d..]);
            let (h, out, g, up) = (&mut h[r * d..], &mut out[r * d..], &mut g[r * c.d_ff..], &mut up[r * c.d_ff..]);
            // Every position of the chunk is in the cache now: attend for all of them in one dispatch.
            match &s.cache {
                Cache::F32 { k: kc, v: vc } => attention_chunk(q, &kc[li], &vc[li], pos0 + r, n, heads, att, team),
                Cache::F16 { k: kc, v: vc } => attention_chunk(q, &kc[li], &vc[li], pos0 + r, n, heads, att, team),
            }
            if let Some(t) = tap.as_deref_mut() {
                t(li, Seen::Act(Site::O, att));
            }
            matmul_group_on(file, &mut [(l.o, &att[..], &mut h[..])], n, q8, packs, team);
            add_all(x, h);

            norm_all(h, x, &norm_of(file, l.ffn_norm));
            if let Some(t) = tap.as_deref_mut() {
                t(li, Seen::Act(Site::GateUp, h));
            }
            match &l.ffn {
                Ffn::Dense { gate, up: u, down } => {
                    matmul_group_on(file, &mut [(*gate, &h[..], &mut g[..]), (*u, &h[..], &mut up[..])], n, q8, packs, team);
                    silu_mul_on(g, up, team);
                    if let Some(t) = tap.as_deref_mut() {
                        t(li, Seen::Act(Site::Down, g));
                    }
                    matmul_group_on(file, &mut [(*down, &g[..], &mut out[..])], n, q8, packs, team);
                }
                Ffn::Moe(m) => {
                    for (hi, oi) in h.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
                        let mut score = vec![0.0f32; m.experts];
                        matvec(file, m.router, hi, &mut score);
                        if let Some(t) = tap.as_deref_mut() {
                            t(li, Seen::Moe { m, h: hi, score: &score });
                        }
                        moe_ffn(file, m, c.d_ff, hi, &mut score, oi);
                    }
                }
            }
            add_all(x, out);
            if let Some(t) = tap.as_deref_mut() {
                t(li, Seen::Output(x));
            }
        }
        s.pos += b;
        x.split_off((b - 1) * d)
    }
}

/// The experts' part of a MoE layer: route on `score` (the router's output for `h`), run the chosen
/// experts' SwiGLU on `h`, and write their weighted sum to `out`, corrected by the layer's LDA where
/// it runs fewer experts than it was trained with (G09).
pub(crate) fn moe_ffn(file: &[u8], m: &Moe, d_ff: usize, h: &[f32], score: &mut [f32], out: &mut [f32]) {
    m.mask(score);
    experts_ffn(file, m, d_ff, h, &route(score, m.used), out);
    if let Some((a, b)) = &m.fix {
        crate::lda::affine(a, b, out);
    }
}

/// The `chosen` experts' SwiGLU on `h`, each weighted by its `f32`, summed into `out` in the order
/// given. Equal, bit for bit, to running `expert_ffn` per expert and accumulating in that order.
pub(crate) fn experts_ffn(file: &[u8], m: &Moe, d_ff: usize, h: &[f32], chosen: &[(usize, f32)], out: &mut [f32]) {
    // Two parallel regions in all: every expert's gate and up rows, then every expert's down rows.
    let (n, d) = (chosen.len(), out.len());
    let g = experts_act(file, m, d_ff, h, chosen);
    let mut y = vec![0.0f32; n * d];
    let mut jobs: Vec<(Mat, &[f32], &mut [f32])> =
        chosen.iter().zip(g.chunks(d_ff)).zip(y.chunks_mut(d)).map(|((&(e, _), ge), ye)| (m.expert(e)[2], ge, ye)).collect();
    matvec_group(file, &mut jobs);
    drop(jobs);
    out.fill(0.0);
    for (&(_, w), ye) in chosen.iter().zip(y.chunks(d)) {
        for (o, v) in out.iter_mut().zip(ye) {
            *o += w * v;
        }
    }
}

/// What each of the `chosen` experts' down rows read for `h`: `silu(gate h) * (up h)`, `d_ff` values
/// an expert, in `chosen`'s order. `experts_ffn`'s first parallel region.
pub(crate) fn experts_act(file: &[u8], m: &Moe, d_ff: usize, h: &[f32], chosen: &[(usize, f32)]) -> Vec<f32> {
    let n = chosen.len();
    let (mut g, mut up) = (vec![0.0f32; n * d_ff], vec![0.0f32; n * d_ff]);
    let mut jobs: Vec<(Mat, &[f32], &mut [f32])> = Vec::with_capacity(2 * n);
    for ((&(e, _), ge), ue) in chosen.iter().zip(g.chunks_mut(d_ff)).zip(up.chunks_mut(d_ff)) {
        let [gm, um, _] = m.expert(e);
        jobs.push((gm, h, ge));
        jobs.push((um, h, ue));
    }
    matvec_group(file, &mut jobs);
    drop(jobs);
    silu_mul(&mut g, &up);
    g
}

/// Expert `e`'s SwiGLU on `h`, unweighted, into `y`: one expert at a time, the definition
/// `experts_ffn` is held to.
#[cfg(test)]
pub(crate) fn expert_ffn(file: &[u8], m: &Moe, e: usize, d_ff: usize, h: &[f32], y: &mut [f32]) {
    let (mut g, mut up) = (vec![0.0f32; d_ff], vec![0.0f32; d_ff]);
    let [gm, um, dm] = m.expert(e);
    matvec(file, gm, h, &mut g);
    matvec(file, um, h, &mut up);
    for (a, b) in g.iter_mut().zip(&up) {
        *a = *a / (1.0 + (-*a).exp()) * b;
    }
    matvec(file, dm, &g, y);
}

/// A norm's weights (G22 K12): an F32 tensor the file holds aligned is lent as it lies, with no copy
/// a token; any other is converted (`vec_of`). The same values either way.
pub(crate) fn norm_of(file: &[u8], m: Mat) -> std::borrow::Cow<'_, [f32]> {
    let bytes = &file[m.offset..m.offset + m.row_bytes * m.rows];
    if cfg!(target_endian = "little") && m.dtype == DType::F32 && bytes.as_ptr() as usize % std::mem::align_of::<f32>() == 0 {
        // SAFETY: the bytes are in bounds (sliced above), aligned for f32 (just checked), every bit
        // pattern is an f32, and the file is little-endian as this target is; they live as long as file.
        return std::borrow::Cow::Borrowed(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) });
    }
    std::borrow::Cow::Owned(vec_of(file, m))
}

pub(crate) fn vec_of(file: &[u8], m: Mat) -> Vec<f32> {
    let mut v = vec![0.0; m.cols * m.rows];
    quant::dequant(m.dtype, &file[m.offset..m.offset + m.row_bytes * m.rows], &mut v);
    v
}

pub fn matvec(file: &[u8], m: Mat, x: &[f32], out: &mut [f32]) {
    if let Some(team) = crate::threads::active_team() {
        return matvec_group_on(file, &mut [(m, x, out)], Some(team));
    }
    debug_assert_eq!(x.len(), m.cols);
    debug_assert_eq!(out.len(), m.rows);
    out.par_chunks_mut(16).enumerate().for_each(|(ci, o)| {
        for (j, v) in o.iter_mut().enumerate() {
            *v = quant::dot(m.dtype, m.row(file, ci * 16 + j), x);
        }
    });
}

/// One task's share of a matvec: rows `r0..r0 + len` of `m`, written from `out` on.
struct Rows<'a> {
    m: Mat,
    pk: Option<&'a quant::Packed8>,
    x: &'a [f32],
    r0: usize,
    out: *mut f32,
    len: usize,
}

// SAFETY: every task's `out` is a disjoint slice of a `&mut [f32]` borrowed for the whole dispatch.
unsafe impl Sync for Rows<'_> {}

/// One task's share of TEAL's matvec: rows `r0..r0 + len` of `c` times the input `nz` was made of.
struct ColTask<'a> {
    c: &'a quant::ColQ8,
    nz: &'a quant::Nonzero,
    r0: usize,
    out: *mut f32,
    len: usize,
}

// SAFETY: each task's `out` rows are its own, written by that task alone.
unsafe impl Sync for ColTask<'_> {}

/// `matvec_group_packed_on` for decode under TEAL (G24, --warp level 7): every matrix TEAL holds a
/// column at a time is multiplied so, reading only the columns of its input's nonzero entries (the
/// caller has sparsified them); any other goes as `matvec_group_packed_on` would take it. 64 rows
/// a task.
fn matvec_group_teal_on(file: &[u8], jobs: &mut [(Mat, &[f32], &mut [f32])], teal: &TealPacks, packs: Option<&CpuPacks>, team: Option<&Team>) {
    let nzs: Vec<Option<quant::Nonzero>> = jobs.iter().map(|(m, x, _)| teal.cols.get(&m.offset).map(|_| quant::ColQ8::nonzero(x))).collect();
    let mut tasks: Vec<ColTask> = Vec::new();
    for ((m, x, out), nz) in jobs.iter_mut().zip(&nzs) {
        debug_assert_eq!((x.len(), out.len()), (m.cols, m.rows));
        match (teal.cols.get(&m.offset), nz) {
            (Some(c), Some(nz)) => {
                for (ci, o) in out.chunks_mut(64).enumerate() {
                    tasks.push(ColTask { c, nz, r0: ci * 64, out: o.as_mut_ptr(), len: o.len() });
                }
            }
            _ => matvec_group_packed_on(file, &mut [(*m, *x, &mut **out)], packs, team),
        }
    }
    let run = |t: &ColTask| {
        // SAFETY: task `t` alone writes these rows, and `jobs` outlives the dispatch.
        let o = unsafe { std::slice::from_raw_parts_mut(t.out, t.len) };
        t.c.matvec(t.nz, t.r0, o);
    };
    match team {
        Some(team) => team.run(tasks.len(), &|i| run(&tasks[i])),
        None => tasks.par_iter().for_each(run),
    }
}

/// Several matvecs, each `(matrix, input, output)`, in one parallel region: one dispatch where
/// `matvec` would pay one per matrix. Sixteen rows a task, every row one `quant::dot`.
pub fn matvec_group(file: &[u8], jobs: &mut [(Mat, &[f32], &mut [f32])]) {
    matvec_group_on(file, jobs, crate::threads::active_team());
}

/// `matvec_group` on `team`, or on the rayon pool when `None`.
pub(crate) fn matvec_group_on(file: &[u8], jobs: &mut [(Mat, &[f32], &mut [f32])], team: Option<&Team>) {
    matvec_group_packed_on(file, jobs, None, team)
}

/// Rows `r0..r0 + o.len()` of `m` dotted with `x` into `o`: whole groups of eight from the packing
/// where `m` has one, which gives `quant::dot`'s bits without reading the file's rows; the rest from
/// the file.
fn dot_rows(file: &[u8], m: Mat, pk: Option<&quant::Packed8>, x: &[f32], r0: usize, o: &mut [f32]) {
    let mut j = 0;
    if let Some(p) = pk {
        while j + 8 <= o.len() && (r0 + j) % 8 == 0 && (r0 + j) / 8 < p.groups() {
            p.dot_f32((r0 + j) / 8, x, &mut o[j..j + 8]);
            j += 8;
        }
    }
    for (i, v) in o.iter_mut().enumerate().skip(j) {
        *v = quant::dot(m.dtype, m.row(file, r0 + i), x);
    }
}

/// `matvec_group_on`, reading the matrices in `packs` from their packing: the same bits.
pub(crate) fn matvec_group_packed_on(file: &[u8], jobs: &mut [(Mat, &[f32], &mut [f32])], packs: Option<&CpuPacks>, team: Option<&Team>) {
    let pk = |m: &Mat| packs.and_then(|p| p.get(m));
    let Some(team) = team else {
        let mut tasks: Vec<(Mat, Option<&quant::Packed8>, &[f32], usize, &mut [f32])> = Vec::new();
        for (m, x, out) in jobs.iter_mut() {
            debug_assert_eq!(x.len(), m.cols);
            debug_assert_eq!(out.len(), m.rows);
            let p = pk(m);
            for (ci, o) in out.chunks_mut(16).enumerate() {
                tasks.push((*m, p, *x, ci * 16, o));
            }
        }
        return tasks.into_par_iter().for_each(|(m, p, x, r0, o)| dot_rows(file, m, p, x, r0, o));
    };
    let mut tasks: Vec<Rows> = Vec::new();
    for (m, x, out) in jobs.iter_mut() {
        debug_assert_eq!(x.len(), m.cols);
        debug_assert_eq!(out.len(), m.rows);
        let p = pk(m);
        for (ci, o) in out.chunks_mut(16).enumerate() {
            tasks.push(Rows { m: *m, pk: p, x, r0: ci * 16, out: o.as_mut_ptr(), len: o.len() });
        }
    }
    team.run(tasks.len(), &|t| {
        let r = &tasks[t];
        // SAFETY: task `t` alone writes these rows, and `jobs` outlives the dispatch.
        let o = unsafe { std::slice::from_raw_parts_mut(r.out, r.len) };
        dot_rows(file, r.m, r.pk, r.x, r.r0, o);
    });
}

/// The most new memory `Qwen3::pack_for_cpu` gives a packing: 2 GiB, the 0.6B's 525 MiB and room
/// for a dense model of about 1.7 GB of Q8_0 matrices. A larger dense model reads its prompt from the
/// file's rows (the same bits, slower) until the user rules on the memory (2026-12-09, via LEAD).
pub const PACK_LIMIT: usize = 2 << 30;

/// A dense model's Q8_0 matrices packed for the CPU's 8-bit prompt (`Qwen3::pack_for_cpu`), each
/// found by where it starts in the file.
pub struct CpuPacks {
    by_offset: std::collections::HashMap<usize, quant::Packed8>,
    /// Under --warp level 2 (G10), each packed matrix again, rounded to one scale a row: a prompt
    /// chunk of GEMM_MIN tokens or more multiplies by these, its tokens rounded to one scale each.
    /// Decode keeps `by_offset`. Empty below level 2.
    rows: std::collections::HashMap<usize, quant::RowQ8x8>,
    /// Under --warp level 2 (G18), with the rows: a 4-bit sketch of the head, through which decode
    /// picks its token when nobody wants the logits. None below level 2.
    sketch: Option<crate::head_sketch::HeadSketch>,
    /// Under --warp level 7 (G24, TEAL 25%): the sidecar's thresholds and every packed matrix again,
    /// a column at a time, which decode multiplies its sparsified inputs by. None below level 7.
    teal: Option<TealPacks>,
    /// Each packed matrix's bytes in the file, `(offset, length)`.
    ranges: Vec<(usize, usize)>,
}

/// TEAL's share of a packing (see `CpuPacks::teal`).
pub struct TealPacks {
    teal: crate::teal::Teal,
    /// The index into `teal.levels` decode zeroes at: 0 for 25%.
    level: usize,
    cols: std::collections::HashMap<usize, quant::ColQ8>,
    /// Decode's input entries zeroed, and seen, at every site.
    zeroed: std::sync::atomic::AtomicU64,
    seen: std::sync::atomic::AtomicU64,
}

impl TealPacks {
    /// `x`, the input layer `li` reads at `site`, with the entries under the site's threshold zeroed.
    fn sparsify(&self, li: usize, site: Site, x: &[f32]) -> Vec<f32> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut v = x.to_vec();
        let z = self.teal.sparsify(li, site, self.level, &mut v);
        self.zeroed.fetch_add(z as u64, Relaxed);
        self.seen.fetch_add(x.len() as u64, Relaxed);
        v
    }
}

impl CpuPacks {
    /// Each packed matrix's bytes in the file, `(offset, length)`: what the CPU no longer reads.
    pub fn ranges(&self) -> &[(usize, usize)] {
        &self.ranges
    }

    fn get(&self, m: &Mat) -> Option<&quant::Packed8> {
        self.by_offset.get(&m.offset)
    }

    fn rows_of(&self, m: &Mat) -> Option<&quant::RowQ8x8> {
        self.rows.get(&m.offset)
    }

    /// The bytes the packing holds, beside the file's own.
    pub fn bytes(&self) -> usize {
        self.by_offset.values().map(quant::Packed8::bytes).sum::<usize>()
            + self.rows.values().map(quant::RowQ8x8::bytes).sum::<usize>()
            + self.sketch.as_ref().map_or(0, crate::head_sketch::HeadSketch::bytes)
            + self.teal.as_ref().map_or(0, |t| t.cols.values().map(quant::ColQ8::bytes).sum())
    }

    /// --warp level 7's TEAL (G24), when the packing holds it.
    pub fn teal(&self) -> Option<&TealPacks> {
        self.teal.as_ref()
    }

    /// TEAL's count so far: decode's input entries zeroed, and seen. None without TEAL.
    pub fn teal_stats(&self) -> Option<(u64, u64)> {
        use std::sync::atomic::Ordering::Relaxed;
        self.teal.as_ref().map(|t| (t.zeroed.load(Relaxed), t.seen.load(Relaxed)))
    }

    /// Whether it holds --warp level 2's rows (G10).
    pub fn has_rows(&self) -> bool {
        !self.rows.is_empty()
    }

    /// --warp level 2's head sketch (G18), when the packing holds one.
    pub fn sketch(&self) -> Option<&crate::head_sketch::HeadSketch> {
        self.sketch.as_ref()
    }
}

/// One task's share of a matrix product: rows `r0..r0 + len` of `m` for all `b` columns of `x`,
/// written into the `b` columns of the output from `out` on, `m.rows` apart.
struct ColRows<'a> {
    m: Mat,
    x: &'a [f32],
    /// The inputs rounded to 8 bits, for a Q8_0 matrix: its rows are dotted as whole numbers.
    qx: Option<&'a quant::Q8Cols>,
    /// The matrix packed eight rows at a time, where `qx` is and the CPU can run it.
    pk: Option<&'a quant::Packed8>,
    /// Under --warp level 2, the matrix rounded to one scale a row and its inputs to one a token
    /// (G10): every whole group of eight rows is read from these, in place of `pk` and `qx`.
    rows: Option<(&'a quant::RowQ8x8, &'a quant::TokQ8)>,
    r0: usize,
    len: usize,
    out: *mut f32,
}

// SAFETY: every task writes its own rows of every column of a `&mut [f32]` borrowed for the dispatch.
unsafe impl Sync for ColRows<'_> {}

// G10's tile takes eight columns, the width `matmul_group_on` steps by.
const _: () = assert!(quant::TILE == 8, "matmul_group_on hands RowQ8x8::dot eight columns at a time");

/// Several matrix products in one parallel region, each `(matrix, inputs, outputs)` with `b`
/// columns: `inputs` holds `b` vectors of `m.cols` one after another, `outputs` `b` of `m.rows`.
/// With `q8`, a Q8_0 matrix's inputs are rounded to 8 bits first, each column on its own, once per
/// distinct input, and its rows dotted with them as whole numbers (`quant::dot_many_q8`), as
/// llama.cpp reads a prompt: column `c` of its output is then the same bits whichever columns share
/// the dispatch, but no longer `matvec`'s, which keeps the activations in f32. Otherwise column `c`
/// is `matvec` of column `c`, bit for bit. Sixteen rows a task, as `matvec_group_on`; each task dots
/// its rows with `quant::TILE` columns at a time, so the columns stay in cache while the rows are read.
/// A matrix in `packs` is read from its packing eight rows at a time, to the same bits.
pub(crate) fn matmul_group_on(file: &[u8], jobs: &mut [(Mat, &[f32], &mut [f32])], b: usize, q8: bool, packs: Option<&CpuPacks>, team: Option<&Team>) {
    // One rounding per distinct input: q, k and v share theirs, as do gate and up.
    // Only a packed matrix reads in 8 bits: the row-at-a-time 8-bit tile is slower than the f32 one,
    // so with no packing (no AVX-VNNI, or past PACK_LIMIT) the prompt keeps f32 and is never slower.
    let packed = |m: &Mat| packs.and_then(|p| p.get(m)).is_some();
    let mut quants: Vec<(*const f32, quant::Q8Cols)> = Vec::new();
    // The roundings are made into the last call's buffers, kept on this thread (`Q8Cols::refill_on`).
    let mut spare = Q8_SPARE.with(|s| std::mem::take(&mut *s.borrow_mut()));
    for (m, x, _) in jobs.iter() {
        if q8 && packed(m) && m.dtype == DType::Q8_0 && m.cols % 32 == 0 && !quants.iter().any(|(p, _)| *p == x.as_ptr()) {
            // The spare that held this size last time, so its buffers neither grow nor shrink.
            let at = spare.iter().position(|s| s.q.len() == x.len());
            let into = at.map(|i| spare.remove(i)).unwrap_or_else(|| quant::Q8Cols { q: Vec::new(), u: Vec::new(), d: Vec::new(), n: m.cols });
            quants.push((x.as_ptr(), into.refill_on(x, m.cols, team)));
        }
    }
    // --warp level 2 (G10): a matrix with rows rounded to one scale each takes its input rounded
    // to one scale a token, once per distinct input, in place of the per-block rounding above.
    let rows_of = |m: &Mat| packs.and_then(|p| p.rows_of(m)).filter(|_| q8);
    let mut toks: Vec<(*const f32, quant::TokQ8)> = Vec::new();
    for (m, x, _) in jobs.iter() {
        if rows_of(m).is_some() && !toks.iter().any(|(p, _)| *p == x.as_ptr()) {
            toks.push((x.as_ptr(), quant::TokQ8::of_on(x, m.cols, team)));
        }
    }
    let mut tasks: Vec<ColRows> = Vec::new();
    for (m, x, out) in jobs.iter_mut() {
        debug_assert_eq!(x.len(), b * m.cols);
        debug_assert_eq!(out.len(), b * m.rows);
        let qx = if q8 && packed(m) && m.dtype == DType::Q8_0 { quants.iter().find(|(p, _)| *p == x.as_ptr()).map(|(_, q)| q) } else { None };
        let pk = packs.and_then(|p| p.get(m));
        let rows = rows_of(m).and_then(|r| toks.iter().find(|(p, _)| *p == x.as_ptr()).map(|(_, t)| (r, t)));
        for r0 in (0..m.rows).step_by(16) {
            tasks.push(ColRows { m: *m, x, qx, pk, rows, r0, len: 16.min(m.rows - r0), out: out.as_mut_ptr() });
        }
    }
    let one = |t: &ColRows| {
        let (m, n) = (t.m, t.m.cols);
        let mut tile = [0.0f32; quant::TILE];
        let mut eights = [0.0f32; 8 * quant::TILE];
        for c0 in (0..b).step_by(quant::TILE) {
            let cols = quant::TILE.min(b - c0);
            // Whole groups of eight rows from the packing (r0 is a multiple of 16), the rest one by one.
            // In 8 bits from the columns rounded to bytes; in f32 (a chunk under GEMM_MIN) one column
            // at a time, `quant::dot`'s bits, without reading the file's rows either way.
            let mut from = t.r0;
            if let Some((rq, tq)) = t.rows {
                while from + 8 <= t.r0 + t.len && from / 8 < rq.groups() {
                    // The tile takes eight columns; `tq` is padded to whole eights, so the columns past
                    // b are zeros, computed and not written.
                    rq.dot(from / 8, tq, c0, &mut eights[..64]);
                    for j in 0..cols {
                        for i in 0..8 {
                            // SAFETY: row from + i of column c0 + j is this task's alone, inside the output.
                            unsafe { *t.out.add((c0 + j) * m.rows + from + i) = eights[j * 8 + i] };
                        }
                    }
                    from += 8;
                }
            }
            if let Some(p) = t.pk {
                while from + 8 <= t.r0 + t.len && from / 8 < p.groups() {
                    match t.qx {
                        Some(q) => p.dot(from / 8, q, c0, &mut eights[..cols * 8]),
                        None => {
                            for j in 0..cols {
                                p.dot_f32(from / 8, &t.x[(c0 + j) * n..(c0 + j + 1) * n], &mut eights[j * 8..j * 8 + 8]);
                            }
                        }
                    }
                    for j in 0..cols {
                        for i in 0..8 {
                            // SAFETY: row from + i of column c0 + j is this task's alone, inside the output.
                            unsafe { *t.out.add((c0 + j) * m.rows + from + i) = eights[j * 8 + i] };
                        }
                    }
                    from += 8;
                }
            }
            for r in from..t.r0 + t.len {
                let row = m.row(file, r);
                if t.qx.and_then(|q| quant::dot_many_q8(row, q, c0, &mut tile[..cols])).is_none() {
                    quant::dot_many(m.dtype, row, &t.x[c0 * n..(c0 + cols) * n], &mut tile[..cols]);
                }
                for (j, &val) in tile[..cols].iter().enumerate() {
                    // SAFETY: row r of column c0 + j is this task's alone, inside the output.
                    unsafe { *t.out.add((c0 + j) * m.rows + r) = val };
                }
            }
        }
    };
    match team {
        Some(team) => team.run(tasks.len(), &|i| one(&tasks[i])),
        None => tasks.par_iter().for_each(one),
    }
    drop(tasks);
    spare.extend(quants.into_iter().map(|(_, q)| q));
    let keep = spare.len().saturating_sub(Q8_SPARES);
    spare.drain(..keep);
    Q8_SPARE.with(|s| *s.borrow_mut() = spare);
}

/// Roundings kept per thread: one per input size a dense layer rounds (q/k/v's and gate/up's input,
/// o's, down's), with one to spare.
const Q8_SPARES: usize = 4;

thread_local! {
    /// `matmul_group_on`'s roundings of its inputs, kept for the next call on this thread, the
    /// least recently used dropped past Q8_SPARES; each is reused only for an input of its size.
    static Q8_SPARE: std::cell::RefCell<Vec<quant::Q8Cols>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for ((o, xv), wv) in out.iter_mut().zip(x).zip(w) {
        *o = xv * r * wv;
    }
}

fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for (xv, wv) in x.iter_mut().zip(w) {
        *xv *= r * wv;
    }
}

/// NeoX rotation: element i pairs with i + d/2.
pub fn rope_neox(x: &mut [f32], pos: usize, theta: f32) {
    rope_apply(x, &rope_table(x.len(), pos, theta));
}

/// The (sin, cos) of each rotated pair of a head of `hd` at `pos`: the same for every head of every
/// layer at that position, so one table serves the whole token.
pub fn rope_table(hd: usize, pos: usize, theta: f32) -> Vec<(f32, f32)> {
    rope_table_scaled(hd, pos, theta, None)
}

/// [`rope_table`], with each pair's frequency and magnitude scaled by `yarn` when the run has it.
/// Without it, the same arithmetic as before YaRN existed, so a run inside the native context is
/// unchanged to the bit.
pub fn rope_table_scaled(hd: usize, pos: usize, theta: f32, yarn: Option<&Yarn>) -> Vec<(f32, f32)> {
    (0..hd / 2)
        .map(|i| {
            let freq = theta.powf(-((2 * i) as f32) / hd as f32);
            match yarn {
                None => (pos as f32 * freq).sin_cos(),
                Some(y) => {
                    let (s, c) = (pos as f32 * y.freq(i, freq)).sin_cos();
                    (s * y.mscale, c * y.mscale)
                }
            }
        })
        .collect()
}

/// How far YaRN reaches for Qwen3: factor 4 over the 32 768 positions it was trained on, the
/// rope_scaling the Qwen3-30B-A3B card publishes, validated there to 131 072. The Qwen3-0.6B card
/// documents no YaRN; the same setting reads it past 40 960 as llama.cpp's YaRN does, but Qwen does
/// not vouch for its answers there. The GGUF's context_length, 40 960, is the reach without it.
pub const YARN_FACTOR: f32 = 4.0;
pub const YARN_TRAINED_CTX: usize = 32_768;
pub const YARN_CTX: usize = 131_072;

/// YaRN rope scaling (Peng et al. 2023), as llama.cpp's `rope_yarn` and Hugging Face's
/// `_compute_yarn_parameters` compute it: pairs that turn fewer than `beta_slow` = 1 times over the
/// trained context are interpolated (frequency × 1/factor), pairs that turn more than `beta_fast` =
/// 32 times keep their frequency, the pairs between ramp linearly, and both sin and cos are scaled
/// by `mscale` = 1 + 0.1 ln(factor).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Yarn {
    pub freq_scale: f32,
    /// The ramp runs from pair `low` (still its own frequency) to pair `high` (wholly interpolated).
    pub low: f32,
    pub high: f32,
    pub mscale: f32,
}

impl Yarn {
    pub fn new(factor: f32, trained_ctx: usize, hd: usize, theta: f32) -> Yarn {
        // The pair that turns `rot` times over the trained context, as llama.cpp's corr_dim.
        let pair = |rot: f32| hd as f32 * (trained_ctx as f32 / (rot * 2.0 * std::f32::consts::PI)).ln() / (2.0 * theta.ln());
        let low = pair(32.0).floor().max(0.0);
        let high = pair(1.0).ceil().min(hd as f32 - 1.0);
        Yarn { freq_scale: 1.0 / factor, low, high, mscale: 1.0 + 0.1 * factor.ln() }
    }

    /// The setting the Qwen3-30B-A3B card publishes (see [`YARN_CTX`]).
    pub fn qwen3(hd: usize, theta: f32) -> Yarn {
        Yarn::new(YARN_FACTOR, YARN_TRAINED_CTX, hd, theta)
    }

    /// Pair `i`'s frequency, from its unscaled `freq`.
    pub fn freq(&self, i: usize, freq: f32) -> f32 {
        let y = (i as f32 - self.low) / (self.high - self.low).max(0.001);
        let keep = 1.0 - y.clamp(0.0, 1.0);
        freq * self.freq_scale * (1.0 - keep) + freq * keep
    }
}

/// Rotate a head's pairs `(x[i], x[i + half])` by the angles of `table`.
pub fn rope_apply(x: &mut [f32], table: &[(f32, f32)]) {
    let half = x.len() / 2;
    for (i, &(sin, cos)) in table.iter().enumerate().take(half) {
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos - b * sin;
        x[i + half] = a * sin + b * cos;
    }
}

/// Attention's head shape: `nh` query heads of `hd`, sharing `nkv` key/value heads.
#[derive(Clone, Copy)]
pub(crate) struct Heads {
    pub hd: usize,
    pub nh: usize,
    pub nkv: usize,
}

/// Positions per block of the key cache: their scores are computed together, one lane each.
const STEPS: usize = 8;

/// Floats in a key cache of `cap` positions of `kvd` keys: whole blocks of STEPS positions.
pub(crate) fn k_cache_len(cap: usize, kvd: usize) -> usize {
    cap.div_ceil(STEPS) * STEPS * kvd
}

/// Store position `pos`'s keys `k` (`nkv * hd`) into the key cache `kc`, in the layout `attention`
/// reads: blocks of STEPS positions, and inside a block key element `e` of every position side by
/// side, at `block * kvd * STEPS + e * STEPS + pos % STEPS`. A score pass then reads one contiguous
/// row of STEPS floats per key element, one lane per position.
#[cfg(test)]
pub(crate) fn k_put<E: KvElem>(kc: &mut [E], pos: usize, k: &[f32]) {
    let block = &mut kc[pos / STEPS * k.len() * STEPS..(pos / STEPS + 1) * k.len() * STEPS];
    for (e, &v) in k.iter().enumerate() {
        block[e * STEPS + pos % STEPS] = E::narrow(v);
    }
}

/// Store position `pos`'s values `v` (`nkv * hd`) into the value cache `vc` of `cap` positions, in
/// the layout `attention` reads: head-major, `[kvh][pos][hd]`, so one head's values over every
/// position are one contiguous run.
#[cfg(test)]
pub(crate) fn v_put<E: KvElem>(vc: &mut [E], pos: usize, v: &[f32], hd: usize) {
    let cap = vc.len() / v.len();
    for (kvh, x) in v.chunks_exact(hd).enumerate() {
        for (c, &e) in vc[(kvh * cap + pos) * hd..(kvh * cap + pos + 1) * hd].iter_mut().zip(x) {
            *c = E::narrow(e);
        }
    }
}

/// What the queries and keys of one layer are normed and rotated by.
pub(crate) struct Prep<'a> {
    pub qn: &'a [f32],
    pub kn: &'a [f32],
    pub rope: &'a [(f32, f32)],
    pub eps: f32,
}

/// Norm and rotate position `pos`'s queries `q` and keys `k`, and store its keys and values in the
/// cache, as `k_put` and `v_put` do.
#[allow(clippy::too_many_arguments)]
///
/// One task per key/value head: its query heads, its key head, its column of the key block and its
/// row of the value cache, all disjoint from every other task's. Each element gets the same
/// arithmetic as one head after another, so the result is bit-identical to it.
fn prep_and_put<E: KvElem>(q: &mut [f32], k: &mut [f32], v: &[f32], p: &Prep, kc: &mut [E], vc: &mut [E], pos: usize, s: Heads, team: Option<&Team>) {
    let (hd, kvd) = (s.hd, s.nkv * s.hd);
    let cap = vc.len() / kvd;
    let block = &mut kc[pos / STEPS * kvd * STEPS..(pos / STEPS + 1) * kvd * STEPS];
    let one = |(qh, kh, vh, kb, vrow): (&mut [f32], &mut [f32], &[f32], &mut [E], &mut [E])| {
        for hq in qh.chunks_exact_mut(hd) {
            rmsnorm_inplace(hq, p.qn, p.eps);
            rope_apply(hq, p.rope);
        }
        rmsnorm_inplace(kh, p.kn, p.eps);
        rope_apply(kh, p.rope);
        for (e, &x) in kh.iter().enumerate() {
            kb[e * STEPS + pos % STEPS] = E::narrow(x);
        }
        for (c, &x) in vrow[pos * hd..(pos + 1) * hd].iter_mut().zip(vh) {
            *c = E::narrow(x);
        }
    };
    let tasks = q
        .chunks_exact_mut(s.nh / s.nkv * hd)
        .zip(k.chunks_exact_mut(hd))
        .zip(v.chunks_exact(hd))
        .zip(block.chunks_exact_mut(hd * STEPS))
        .zip(vc.chunks_exact_mut(cap * hd))
        .map(|((((qh, kh), vh), kb), vrow)| (qh, kh, vh, kb, vrow));
    match team {
        Some(team) => {
            let tasks: Vec<_> = tasks.map(|t| std::sync::Mutex::new(Some(t))).collect();
            team.run(tasks.len(), &|i| one(tasks[i].lock().unwrap_or_else(|p| p.into_inner()).take().expect("each task runs once")));
        }
        None => tasks.collect::<Vec<_>>().into_par_iter().for_each(one),
    }
}

/// Norm and rotate one position's queries `q` and keys `k` (heads of `hd`) as `prep_and_put` does,
/// storing nothing: a planar cache takes the keys itself.
fn prep_only(q: &mut [f32], k: &mut [f32], p: &Prep, hd: usize) {
    for (h, w) in q.chunks_exact_mut(hd).map(|h| (h, p.qn)).chain(k.chunks_exact_mut(hd).map(|h| (h, p.kn))) {
        rmsnorm_inplace(h, w, p.eps);
        rope_apply(h, p.rope);
    }
}

/// Prepare position `pos` and store it in one layer's cache, then attend over it.
#[allow(clippy::too_many_arguments)]
fn put_and_attend<E: KvElem>(q: &mut [f32], k: &mut [f32], v: &[f32], p: &Prep, kc: &mut [E], vc: &mut [E], pos: usize, s: Heads, att: &mut [f32], team: Option<&Team>) {
    prep_and_put(q, k, v, p, kc, vc, pos, s, team);
    attention(q, kc, vc, pos, s, att, team);
}

/// One decode step's attention over positions `0..=pos` of the cache `kc`/`vc` (`nkv * hd` per
/// position; `kc` in `k_put`'s blocks, `vc` in `v_put`'s), into `att` (`nh * hd`). Each score is the same left-to-right
/// sum, scaled, softmax and weighted sum as one head at a time, so the result is bit-identical to it.
///
/// Three regions: the scores in tasks of one key/value head and SCORE_SPAN positions, so every
/// thread of the pool reads keys (a block's STEPS scores are one lane each of the same
/// multiply-adds); the softmax one task per query head; and the weighted sum one task per key/value
/// head, reading that head's values (`vc` in `v_put`'s head-major layout) as one contiguous run. A
/// task serves every query head that shares its key/value head, so the cache is read once per
/// key/value head, and each output element still sums over the positions in order.
pub(crate) fn attention<E: KvElem>(q: &[f32], kc: &[E], vc: &[E], pos: usize, s: Heads, att: &mut [f32], team: Option<&Team>) {
    let Heads { hd, nh, nkv } = s;
    let (grp, kvd, n) = (nh / nkv, nkv * hd, pos + 1);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut sc = vec![0.0f32; nh * n];
    let spans = n.div_ceil(SCORE_SPAN);
    {
        let sc = Shared(sc.as_mut_ptr());
        run_on(team, nkv * spans, &|task| {
            let (kvh, span) = (task / spans, task % spans);
            let mut buf = Vec::new();
            for t0 in (span * SCORE_SPAN..((span + 1) * SCORE_SPAN).min(n)).step_by(STEPS) {
                let b = t0 / STEPS * kvd * STEPS + kvh * hd * STEPS;
                let block = E::widen(&kc[b..b + hd * STEPS], &mut buf);
                for h in kvh * grp..(kvh + 1) * grp {
                    let qh = &q[h * hd..(h + 1) * hd];
                    let mut acc = [-0.0f32; STEPS];
                    for (a, ks) in qh.iter().zip(block.chunks_exact(STEPS)) {
                        for j in 0..STEPS {
                            acc[j] += a * ks[j];
                        }
                    }
                    // Lanes past `pos` hold no key yet; they are not scores.
                    for (j, a) in acc.into_iter().enumerate().take(n - t0) {
                        // SAFETY: task (kvh, span) alone writes heads kvh*grp.. of positions in its span.
                        unsafe { *sc.at(h * n + t0 + j) = a * scale };
                    }
                }
            }
        });
    }
    match team {
        Some(team) => team.for_each_chunk(&mut sc, n, |_, row| softmax(row)),
        None => sc.par_chunks_mut(n).for_each(softmax),
    }
    let cap = vc.len() / kvd;
    let vsum = |kvh: usize, out: &mut [f32]| {
        let vk = &vc[kvh * cap * hd..(kvh * cap + n) * hd];
        let mut buf = Vec::new();
        out.fill(0.0);
        // VSUM_RUN positions at a time, each widened once for every head of the group; each output
        // element still sums over the positions in order.
        for t0 in (0..n).step_by(VSUM_RUN) {
            let t1 = (t0 + VSUM_RUN).min(n);
            let run = E::widen(&vk[t0 * hd..t1 * hd], &mut buf);
            for (h, o) in (kvh * grp..).zip(out.chunks_exact_mut(hd)) {
                for (w, v) in sc[h * n + t0..h * n + t1].iter().zip(run.chunks_exact(hd)) {
                    for (o, vv) in o.iter_mut().zip(v) {
                        *o += w * vv;
                    }
                }
            }
        }
    };
    match team {
        Some(team) => team.for_each_chunk(att, grp * hd, vsum),
        None => att.par_chunks_mut(grp * hd).enumerate().for_each(|(kvh, out)| vsum(kvh, out)),
    }
}

/// `attention` for `b` queries at positions `pos0..pos0 + b`, query `i` in `q[i * nh * hd..]`, over a
/// cache already holding every one of those positions; query `i`'s result into `att[i * nh * hd..]`.
/// Bit-identical to `attention` called once per query: each score, softmax and weighted sum is the
/// same arithmetic in the same order. The difference is the dispatch: three regions for the whole
/// chunk instead of three per query, so a prompt chunk's attention keeps every thread busy.
/// At --warp's CPU level (`cpu_warp_level`), as `attention_chunk_at`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_chunk<E: KvElem>(q: &[f32], kc: &[E], vc: &[E], pos0: usize, b: usize, s: Heads, att: &mut [f32], team: Option<&Team>) {
    attention_chunk_gear(cpu_warp_level(), cpu_int8_attn(), q, kc, vc, pos0, b, s, att, team)
}

/// `attention_chunk_gear` with level 3's int8 scores in use: the gear as built, whatever the CPU
/// holds, as the tests take each level.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_chunk_at<E: KvElem>(level: u8, q: &[f32], kc: &[E], vc: &[E], pos0: usize, b: usize, s: Heads, att: &mut [f32], team: Option<&Team>) {
    attention_chunk_gear(level, true, q, kc, vc, pos0, b, s, att, team)
}

/// `attention_chunk` at --warp's CPU level `level`: from 1 the warp softmax, and, where the CPU has
/// FMA, every score and weighted sum a chain of fused multiply-adds (G20: one rounding a step, not
/// two); from 3, where the CPU has AVX-VNNI, a prompt chunk's int8 scores (`attn8`, G15; decode, one
/// query, keeps level 1's): the queries rounded to one scale a row, the keys
/// centred by their mean and rounded to one scale a position a head; from 6 the softmax
/// `softmax_q`, the integer base-2 exponential the card shares (`attn8::exp_q`, G15 W-L6a); from 9, where the CPU has
/// AVX-VNNI and the head is a multiple of 8 wide, a prompt chunk's u8 P x i8 V weighted sums (`attn8::ValsQ8`, G15
/// W-L9a): each softmax row rounded to u8 with a dither by position, the values to i8 at one scale a
/// dimension; at 10 the softmax `softmax_s`, the first-order exponential (`attn8::exp_s`, §3 [A]).
/// Level 0 is the default's bits. The int8 scores only where `int8` is true too: the CPU holds them
/// (`warp_int8_attn`), so its prompt at level 3 is level 1's bits unless they are asked for.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_chunk_gear<E: KvElem>(level: u8, int8: bool, q: &[f32], kc: &[E], vc: &[E], pos0: usize, b: usize, s: Heads, att: &mut [f32], team: Option<&Team>) {
    let Heads { hd, nh, nkv } = s;
    let (grp, kvd, qd) = (nh / nkv, nkv * hd, nh * hd);
    let scale = 1.0 / (hd as f32).sqrt();
    // Query i sees positions 0..=pos0 + i: n(i) of them, its scores at off[i], nh rows of n(i).
    let n = |i: usize| pos0 + i + 1;
    let mut off = Vec::with_capacity(b + 1);
    off.push(0);
    for i in 0..b {
        off.push(off[i] + nh * n(i));
    }
    // The scores and widened keys and values live in buffers kept from call to call: allocated
    // fresh, megabytes each, every layer of every chunk paid for their pages again.
    let [mut sc, mut kbuf, mut vbuf] = ATT_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
    // Every score is written before it is read, so no clearing is needed.
    sc.resize(off[b], 0.0);
    // Score tasks: (run of SCORE_QUERIES queries, key/value head, span), the queries one after
    // another, so a span's keys are read from memory once for the run and from cache after.
    let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
    for i0 in (0..b).step_by(SCORE_QUERIES) {
        for kvh in 0..nkv {
            for span in 0..n((i0 + SCORE_QUERIES).min(b) - 1).div_ceil(SCORE_SPAN) {
                tasks.push((i0, kvh, span));
            }
        }
    }
    let total = pos0 + b;
    let cap = vc.len() / kvd;
    // An f16 cache is read in place where the CPU widens as it loads (F16C): each key and value is
    // widened in a register on its way to the same multiply, which is exact, so every score and sum
    // is the one it was, without a widened copy of the cache per chunk. Otherwise the chunk's keys
    // and values are widened to f32 once for all its queries (an f32 cache is used as it is).
    // Level 3's int8 keys are made from the widened keys, so it never reads the cache in place.
    // The queries round a head at a time (`TokQ8`), which takes 32 at once: another head size keeps
    // level 1's f32 scores rather than stopping.
    // Both round the prompt's keys and values, never decode's: one query (a decode step, b == 1) would
    // round every key and value in the cache again, every layer, every token, for one score row, which
    // costs more than the integer dots save; the card's decode never takes them either. Decode keeps the
    // level below's bits: level 1's scores, level 8's sums.
    let prompt = b > 1;
    let int8 = int8 && prompt && level >= 3 && hd % 32 == 0 && quant::Packed8::available();
    // Level 9's i8 values are made from the widened values, so it never reads the cache in place either.
    let pv8 = prompt && level >= 9 && hd % 8 == 0 && quant::Packed8::available();
    let fma = fma_on(level);
    let in_place = match (E::as_f16(kc), E::as_f16(vc)) {
        (Some(kh), Some(vh)) if f16_in_place() && !int8 && !pv8 => Some((kh, vh)),
        _ => None,
    };
    let (kf, vf): (&[f32], Vec<&[f32]>) = match in_place {
        Some(_) => (&[], Vec::new()),
        None => (
            widened(&kc[..total.div_ceil(STEPS) * kvd * STEPS], team, &mut kbuf),
            {
                let parts: Vec<&[E]> = (0..nkv).map(|kvh| &vc[kvh * cap * hd..(kvh * cap + total) * hd]).collect();
                widened_parts(&parts, team, &mut vbuf)
            },
        ),
    };
    // A chunk of FUSE_QUERIES queries or more runs as one region: each weighted-sum task (below)
    // first scores its own queries, span after span, into their own rows, so each row is scored,
    // softmaxed and summed while it is in cache, with no region's wait between. The same calls on the
    // same rows, so the same bits. A shorter chunk keeps a region of its own for the scores, whose
    // spans of keys give its few queries enough tasks.
    let fused = b >= FUSE_QUERIES;
    let scs = Shared(sc.as_mut_ptr());
    let k = ScoreArgs { kf, kvd, hd, grp, scale };
    // Level 3: the chunk's keys and queries rounded once, for every score task.
    let int8 = int8.then(|| (crate::attn8::KeysQ8::of_on(kf, total, hd, nkv, team), crate::attn8::queries(&q[..b * qd], hd, team)));
    // Level 9: the chunk's values rounded once, for every sum task.
    let vals = pv8.then(|| crate::attn8::ValsQ8::of(&vf, total, hd));
    // Queries qa..qb's scores for key/value head kvh's heads at span `span`, into their rows.
    let score = |qa: usize, qb: usize, kvh: usize, span: usize| {
        let sc = &scs;
        {
            if let Some((keys, qs)) = &int8 {
                for i in qa..qb {
                    let n = n(i);
                    let (lo, hi) = (span * SCORE_SPAN, ((span + 1) * SCORE_SPAN).min(n));
                    if lo >= n {
                        continue;
                    }
                    let rows = Rows8 { dst: sc, row0: off[i], n };
                    for h in kvh * grp..(kvh + 1) * grp {
                        for t0 in (lo..hi).step_by(STEPS) {
                            let lanes = keys.scores(t0 / STEPS, kvh, qs, i * nh + h, scale);
                            for (l, v) in lanes.iter().enumerate().take(hi - t0) {
                                rows.put(h, t0 + l, *v);
                            }
                        }
                    }
                }
                return;
            }
            if let Some((kh, _)) = in_place {
                // Tiles of SCORE_ROWS (query, head) rows, so each key is loaded and widened once
                // for all of them.
                let (kh, lo) = (&kh[..total.div_ceil(STEPS) * kvd * STEPS], span * SCORE_SPAN);
                let mut tile = [ScoreRow { qh: &[], h: 0, row0: 0, n: 0, hi: 0 }; SCORE_ROWS];
                let mut m = 0;
                for i in qa..qb {
                    let n = n(i);
                    if lo >= n {
                        continue;
                    }
                    for h in kvh * grp..(kvh + 1) * grp {
                        tile[m] = ScoreRow { qh: &q[i * qd + h * hd..i * qd + (h + 1) * hd], h, row0: off[i], n, hi: ((span + 1) * SCORE_SPAN).min(n) };
                        m += 1;
                        if m == SCORE_ROWS {
                            score_rows_f16(kh, &k, sc, kvh, lo, &tile, fma);
                            m = 0;
                        }
                    }
                }
                score_rows_f16(kh, &k, sc, kvh, lo, &tile[..m], fma);
                return;
            }
            for i in qa..qb {
                let (n, qi) = (n(i), &q[i * qd..(i + 1) * qd]);
                if span * SCORE_SPAN >= n {
                    continue;
                }
                // The caller alone writes queries qa..qb's heads kvh*grp.. at this span: rows of n from off[i].
                let rows = Rows8 { dst: sc, row0: off[i], n };
                let (lo, hi) = (span * SCORE_SPAN, ((span + 1) * SCORE_SPAN).min(n));
                score_span(&k, qi, kvh, lo, hi, &rows, fma);
            }
        }
    };
    if !fused {
        run_on(team, tasks.len(), &|t| {
            let (i0, kvh, span) = tasks[t];
            score(i0, (i0 + SCORE_QUERIES).min(b), kvh, span);
        });
    }
    // Softmax and weighted sums: one task per (run of SUM_QUERIES queries, key/value head), the
    // queries one after another so the head's values are read from memory once for the run; each
    // query's sums are `attention`'s `vsum`. A (query, head) row of scores belongs to one task, which
    // takes its softmax just before summing with it, while it is in cache: the same softmax of the
    // same row, so the same bits as a region of its own, without that region's wait and its pass
    // over every score.
    let rows = Shared(sc.as_mut_ptr());
    let soft = softmax_at(level);
    // Query i's head h's row of n(i) scores, its softmax taken; this task's alone (see above).
    let row = |i: usize, h: usize| -> &[f32] {
        // SAFETY: row (i, h) lies inside `sc`, and only the task holding query i and head h's
        // key/value head touches it, here, once.
        let r = unsafe { std::slice::from_raw_parts_mut(rows.at(off[i] + h * n(i)), n(i)) };
        soft(r);
        r
    };
    let out = Shared(att.as_mut_ptr());
    let runs = b.div_ceil(SUM_QUERIES);
    run_on(team, runs * nkv, &|t| {
        let (r, kvh) = (t / nkv, t % nkv);
        let run = r * SUM_QUERIES..(r * SUM_QUERIES + SUM_QUERIES).min(b);
        if fused {
            for span in 0..n(run.end - 1).div_ceil(SCORE_SPAN) {
                score(run.start, run.end, kvh, span);
            }
        }
        if let Some((_, vh)) = in_place {
            // Tiles of SUM_ROWS (query, head) rows, so each value is loaded and widened once for
            // all of them; the rows come in order of their query, so of how many positions they sum.
            let vh = &vh[kvh * cap * hd..(kvh * cap + n(run.end - 1)) * hd];
            let mut tile = Vec::with_capacity(SUM_ROWS);
            for i in run {
                for h in kvh * grp..(kvh + 1) * grp {
                    // SAFETY: query i's head h is this task's alone, inside `att`.
                    let o = unsafe { std::slice::from_raw_parts_mut(out.at(i * qd + h * hd), hd) };
                    tile.push(SumRow { w: row(i, h), o });
                    if tile.len() == SUM_ROWS {
                        sum_rows_f16(vh, hd, std::mem::replace(&mut tile, Vec::with_capacity(SUM_ROWS)), fma);
                    }
                }
            }
            sum_rows_f16(vh, hd, tile, fma);
            return;
        }
        if let Some(vals) = &vals {
            let mut bytes = Vec::new();
            for i in run {
                for h in kvh * grp..(kvh + 1) * grp {
                    // SAFETY: query i's head h is this task's alone, inside `att`.
                    let o = unsafe { std::slice::from_raw_parts_mut(out.at(i * qd + h * hd), hd) };
                    vals.sums(kvh, row(i, h), o, &mut bytes);
                }
            }
            return;
        }
        for i in run {
            let n = n(i);
            for h in kvh * grp..(kvh + 1) * grp {
                row(i, h);
            }
            // SAFETY: query i's heads kvh*grp.. are this task's alone, inside `att`; their score
            // rows, just softmaxed above, are consecutive in `sc` and this task's alone.
            let o = unsafe { std::slice::from_raw_parts_mut(out.at(i * qd + kvh * grp * hd), grp * hd) };
            let si = unsafe { std::slice::from_raw_parts(rows.at(off[i] + kvh * grp * n), grp * n) };
            weighted_sums(o, si, &vf[kvh][..n * hd], n, hd, fma);
        }
    });
    drop(vf);
    ATT_SCRATCH.with(|s| *s.borrow_mut() = [sc, kbuf, vbuf]);
}

thread_local! {
    /// `attention_chunk`'s scores and widened keys and values, kept for the next call on this thread.
    static ATT_SCRATCH: std::cell::RefCell<[Vec<f32>; 3]> = const { std::cell::RefCell::new([Vec::new(), Vec::new(), Vec::new()]) };
}

/// `src` as f32, widened in parallel pieces into `buf` where it is not f32 already.
fn widened<'a, E: KvElem>(src: &'a [E], team: Option<&Team>, buf: &'a mut Vec<f32>) -> &'a [f32] {
    if let Some(f) = E::as_f32(src) {
        return f;
    }
    widened_parts(&[src], team, buf)[0]
}

/// Each of `parts` as f32, widened in parallel pieces into `buf` one after another (or the part
/// itself where it is f32 already).
fn widened_parts<'a, E: KvElem>(parts: &[&'a [E]], team: Option<&Team>, buf: &'a mut Vec<f32>) -> Vec<&'a [f32]> {
    if let Some(fs) = parts.iter().map(|p| E::as_f32(p)).collect::<Option<Vec<_>>>() {
        return fs;
    }
    const PIECE: usize = 1 << 14;
    let starts: Vec<usize> = parts.iter().scan(0, |a, p| Some(std::mem::replace(a, *a + p.len()))).collect();
    let total: usize = parts.iter().map(|p| p.len()).sum();
    buf.resize(total, 0.0);
    let pieces: Vec<(usize, usize)> = parts.iter().enumerate().flat_map(|(k, p)| (0..p.len()).step_by(PIECE).map(move |a| (k, a))).collect();
    let dst = Shared(buf.as_mut_ptr());
    run_on(team, pieces.len(), &|t| {
        let (k, a) = pieces[t];
        let src = &parts[k][a..(a + PIECE).min(parts[k].len())];
        // SAFETY: piece t alone writes buf[starts[k] + a ..][..src.len()], inside `buf`.
        E::widen_into(src, unsafe { std::slice::from_raw_parts_mut(dst.at(starts[k] + a), src.len()) });
    });
    let buf: &'a [f32] = buf;
    parts.iter().zip(&starts).map(|(p, &s)| &buf[s..s + p.len()]).collect()
}

/// Where a score task writes: head h's score at position p is `dst[row0 + h * n + p]`.
struct Rows8<'a> {
    dst: &'a Shared,
    row0: usize,
    n: usize,
}

impl Rows8<'_> {
    #[inline(always)]
    fn put(&self, h: usize, p: usize, v: f32) {
        debug_assert!(p < self.n);
        // SAFETY: the task holding these rows alone writes them, inside the scores buffer.
        unsafe { *self.dst.at(self.row0 + h * self.n + p) = v };
    }
}

/// What a score task reads: the widened keys, in `k_put`'s blocks of STEPS positions.
struct ScoreArgs<'a> {
    kf: &'a [f32],
    kvd: usize,
    hd: usize,
    grp: usize,
    scale: f32,
}

/// The scores of every head sharing key/value head `kvh` against positions `lo..hi` (`lo` a
/// multiple of STEPS), each into `rows`: per score the same left-to-right sum of
/// products from -0, scaled, as `attention`. SCORE_BLOCKS blocks of keys at a time, so that many
/// independent sums are in flight rather than one chain of `hd` additions; AVX2 where the CPU has it, the same
/// multiplies and additions eight lanes wide (Rust fuses none of them). With `fma` (`fma_on`) each
/// multiply and addition is one fused step instead.
fn score_span(k: &ScoreArgs, qi: &[f32], kvh: usize, lo: usize, hi: usize, rows: &Rows8, fma: bool) {
    #[cfg(target_arch = "x86_64")]
    if fma {
        // SAFETY: `fma_on` gave `fma` only where it found AVX2 and FMA.
        return unsafe { score_span_fma(k, qi, kvh, lo, hi, rows) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature this copy is compiled for was just detected.
        return unsafe { score_span_avx2(k, qi, kvh, lo, hi, rows) };
    }
    score_span_any::<false>(k, qi, kvh, lo, hi, rows)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn score_span_avx2(k: &ScoreArgs, qi: &[f32], kvh: usize, lo: usize, hi: usize, rows: &Rows8) {
    score_span_any::<false>(k, qi, kvh, lo, hi, rows)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn score_span_fma(k: &ScoreArgs, qi: &[f32], kvh: usize, lo: usize, hi: usize, rows: &Rows8) {
    score_span_any::<true>(k, qi, kvh, lo, hi, rows)
}

#[inline(always)]
fn score_span_any<const FMA: bool>(k: &ScoreArgs, qi: &[f32], kvh: usize, lo: usize, hi: usize, rows: &Rows8) {
    let &ScoreArgs { kf, kvd, hd, grp, scale } = k;
    let block = |t0: usize| {
        let b = t0 / STEPS * kvd * STEPS + kvh * hd * STEPS;
        &kf[b..b + hd * STEPS]
    };
    let mut t0 = lo;
    while t0 < hi {
        if hi - t0 > (SCORE_BLOCKS - 1) * STEPS {
            let blocks: [&[f32]; SCORE_BLOCKS] = std::array::from_fn(|j| block(t0 + j * STEPS));
            for h in kvh * grp..(kvh + 1) * grp {
                let acc = score_blocks::<SCORE_BLOCKS, FMA>(&qi[h * hd..(h + 1) * hd], blocks);
                for (j, a) in acc.iter().enumerate() {
                    for (l, s) in a.iter().enumerate().take(hi - (t0 + j * STEPS)) {
                        rows.put(h, t0 + j * STEPS + l, s * scale);
                    }
                }
            }
            t0 += SCORE_BLOCKS * STEPS;
        } else {
            for h in kvh * grp..(kvh + 1) * grp {
                let [a] = score_blocks::<1, FMA>(&qi[h * hd..(h + 1) * hd], [block(t0)]);
                for (l, s) in a.iter().enumerate().take(hi - t0) {
                    rows.put(h, t0 + l, s * scale);
                }
            }
            t0 += STEPS;
        }
    }
}

/// `K` blocks' STEPS scores against `qh`: each lane's sum over the head's dimensions in order, from -0;
/// with FMA each step one fused multiply-add (inlined only into a copy compiled for FMA).
#[inline(always)]
fn score_blocks<const K: usize, const FMA: bool>(qh: &[f32], blocks: [&[f32]; K]) -> [[f32; STEPS]; K] {
    assert!(blocks.iter().all(|b| b.len() >= qh.len() * STEPS));
    let mut acc = [[-0.0f32; STEPS]; K];
    for (d, &a) in qh.iter().enumerate() {
        for (acc, blk) in acc.iter_mut().zip(&blocks) {
            for j in 0..STEPS {
                // SAFETY: d * STEPS + j < qh.len() * STEPS <= blk.len(), by the assert.
                let k = unsafe { *blk.get_unchecked(d * STEPS + j) };
                acc[j] = if FMA { a.mul_add(k, acc[j]) } else { acc[j] + a * k };
            }
        }
    }
    acc
}

/// The weighted sums of a group of heads, `o` (`hd` per head) from their score rows `si` (`n` per
/// head) and the widened values `vf` (`hd` per position): each element summed over the positions in
/// order, from 0, as `attention`'s `vsum`. AVX2 where the CPU has it, the same arithmetic. With
/// `fma` (`fma_on`) each step is one fused multiply-add instead.
fn weighted_sums(o: &mut [f32], si: &[f32], vf: &[f32], n: usize, hd: usize, fma: bool) {
    #[cfg(target_arch = "x86_64")]
    if fma {
        // SAFETY: `fma_on` gave `fma` only where it found AVX2 and FMA.
        return unsafe { weighted_sums_fma(o, si, vf, n, hd) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature this copy is compiled for was just detected.
        return unsafe { weighted_sums_avx2(o, si, vf, n, hd) };
    }
    weighted_sums_any::<false>(o, si, vf, n, hd)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weighted_sums_avx2(o: &mut [f32], si: &[f32], vf: &[f32], n: usize, hd: usize) {
    weighted_sums_any::<false>(o, si, vf, n, hd)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn weighted_sums_fma(o: &mut [f32], si: &[f32], vf: &[f32], n: usize, hd: usize) {
    weighted_sums_any::<true>(o, si, vf, n, hd)
}

#[inline(always)]
fn weighted_sums_any<const FMA: bool>(o: &mut [f32], si: &[f32], vf: &[f32], n: usize, hd: usize) {
    // 64 elements of a head at a time, held in registers across every position rather than loaded
    // and stored once per position; each element's sum is still over the positions in order, from 0.
    const T: usize = 64;
    for (oh, sh) in o.chunks_exact_mut(hd).zip(si.chunks_exact(n)) {
        let mut e0 = 0;
        while e0 + T <= hd {
            let mut acc = [0.0f32; T];
            for (w, v) in sh.iter().zip(vf.chunks_exact(hd)) {
                let v: &[f32; T] = v[e0..e0 + T].try_into().unwrap();
                for e in 0..T {
                    acc[e] = if FMA { w.mul_add(v[e], acc[e]) } else { acc[e] + w * v[e] };
                }
            }
            oh[e0..e0 + T].copy_from_slice(&acc);
            e0 += T;
        }
        oh[e0..].fill(0.0);
        for (w, v) in sh.iter().zip(vf.chunks_exact(hd)) {
            for (ov, vv) in oh[e0..].iter_mut().zip(&v[e0..]) {
                *ov = if FMA { w.mul_add(*vv, *ov) } else { *ov + w * vv };
            }
        }
    }
}

/// Whether a chunk's attention can read an f16 cache in place: AVX2 and F16C.
fn f16_in_place() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// One row of a score tile: head `h` of a query, `qh` its `hd` elements, its scores into the row of
/// `n` at `row0` for positions up to `hi`.
#[derive(Clone, Copy)]
struct ScoreRow<'a> {
    qh: &'a [f32],
    h: usize,
    row0: usize,
    n: usize,
    hi: usize,
}

/// The scores of `rows` (heads sharing key/value head `kvh`, at most SCORE_ROWS, ordered by `hi`)
/// against positions `lo..` each row's `hi`, over an f16 cache `kh` in `k_put`'s blocks read in place.
/// Each eight keys are widened in a register (exact) once for every row of the tile; each row's
/// score is still its own left-to-right sum of products from -0, a multiply then an addition per
/// dimension, scaled: `score_span`'s bits over the widened cache. Needs `f16_in_place()`.
/// With `fma` (`fma_on`) each step of a score is one fused multiply-add.
fn score_rows_f16(kh: &[f16], k: &ScoreArgs, dst: &Shared, kvh: usize, lo: usize, rows: &[ScoreRow], fma: bool) {
    assert!(f16_in_place() && rows.iter().all(|r| r.qh.len() == k.hd && r.hi <= r.n));
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the features the copies are compiled for were just asserted (FMA's by `fma_on`).
    unsafe {
        let r = |i: usize| rows[i];
        match (rows.len(), fma) {
            (0, _) => {}
            (1, false) => score_tile_f16c::<1, false>(kh, k, dst, kvh, lo, std::array::from_fn(r)),
            (2, false) => score_tile_f16c::<2, false>(kh, k, dst, kvh, lo, std::array::from_fn(r)),
            (3, false) => score_tile_f16c::<3, false>(kh, k, dst, kvh, lo, std::array::from_fn(r)),
            (4, false) => score_tile_f16c::<4, false>(kh, k, dst, kvh, lo, std::array::from_fn(r)),
            (1, true) => score_tile_f16c::<1, true>(kh, k, dst, kvh, lo, std::array::from_fn(r)),
            (2, true) => score_tile_f16c::<2, true>(kh, k, dst, kvh, lo, std::array::from_fn(r)),
            (3, true) => score_tile_f16c::<3, true>(kh, k, dst, kvh, lo, std::array::from_fn(r)),
            (4, true) => score_tile_f16c::<4, true>(kh, k, dst, kvh, lo, std::array::from_fn(r)),
            _ => unreachable!("at most SCORE_ROWS rows"),
        }
    }
}

/// With FMA, the inner kernel is `score_tile_blocks_fma`, which needs the CPU's FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn score_tile_f16c<const R: usize, const FMA: bool>(kh: &[f16], k: &ScoreArgs, dst: &Shared, kvh: usize, lo: usize, rows: [ScoreRow; R]) {
    let &ScoreArgs { kvd, hd, scale, .. } = k;
    let hi = rows.iter().map(|r| r.hi).max().unwrap_or(0);
    let block = |t0: usize| {
        let b = t0 / STEPS * kvd * STEPS + kvh * hd * STEPS;
        &kh[b..b + hd * STEPS]
    };
    let qs: [&[f32]; R] = rows.map(|r| r.qh);
    let put = |t0: usize, acc: &[[[f32; STEPS]; TILE_BLOCKS]], blocks: usize| {
        for (r, a) in rows.iter().zip(acc) {
            for (j, lanes) in a.iter().enumerate().take(blocks) {
                for (l, s) in lanes.iter().enumerate() {
                    let p = t0 + j * STEPS + l;
                    if p < r.hi {
                        // SAFETY: row (query, h) at row0 is this task's alone, p < hi <= n, inside the scores.
                        unsafe { *dst.at(r.row0 + r.h * r.n + p) = s * scale };
                    }
                }
            }
        }
    };
    let mut t0 = lo;
    while t0 < hi {
        if hi - t0 > (TILE_BLOCKS - 1) * STEPS {
            let blocks: [&[f16]; TILE_BLOCKS] = std::array::from_fn(|j| block(t0 + j * STEPS));
            // SAFETY: this function's features are the kernel's, and FMA's the caller's promise.
            let acc = unsafe { if FMA { score_tile_blocks_fma::<R, TILE_BLOCKS>(qs, blocks) } else { score_tile_blocks::<R, TILE_BLOCKS>(qs, blocks) } };
            put(t0, &acc, TILE_BLOCKS);
            t0 += TILE_BLOCKS * STEPS;
        } else {
            let mut acc = [[[0.0f32; STEPS]; TILE_BLOCKS]; R];
            // SAFETY: as above.
            let one = unsafe { if FMA { score_tile_blocks_fma::<R, 1>(qs, [block(t0)]) } else { score_tile_blocks::<R, 1>(qs, [block(t0)]) } };
            for (a, o) in acc.iter_mut().zip(&one) {
                a[0] = o[0];
            }
            put(t0, &acc, 1);
            t0 += STEPS;
        }
    }
}

/// Defines `$name`: `K` blocks' STEPS scores against each of `R` query heads: per dimension, each
/// block's eight keys widened (F16C) once, then for every head multiplied by its element and added
/// to the lane's sum, which starts from -0. Each sum is over the dimensions in order: with `$fma`
/// false one multiply and one addition each, no fused multiply-add (`score_tile_blocks`); with it
/// true one fused multiply-add each (`score_tile_blocks_fma`, compiled for FMA).
macro_rules! score_tile_blocks_as {
    ($name:ident, #[$features:meta], $fma:literal) => {
#[cfg(target_arch = "x86_64")]
#[$features]
unsafe fn $name<const R: usize, const K: usize>(qs: [&[f32]; R], blocks: [&[f16]; K]) -> [[[f32; STEPS]; K]; R] {
    use std::arch::x86_64::*;
    const { assert!(STEPS == 8) };
    let hd = qs[0].len();
    assert!(qs.iter().all(|q| q.len() == hd) && blocks.iter().all(|b| b.len() >= hd * STEPS));
    let mut out = [[[0.0f32; STEPS]; K]; R];
    // SAFETY: block k's keys d*8 .. d*8+8 lie inside it and qs[r][d] inside its head, d < hd, by
    // the assert; out holds R by K rows of eight.
    unsafe {
        let mut acc = [[_mm256_set1_ps(-0.0); K]; R];
        let mut kv = [_mm256_setzero_ps(); K];
        for d in 0..hd {
            for (v, blk) in kv.iter_mut().zip(&blocks) {
                *v = _mm256_cvtph_ps(_mm_loadu_si128(blk.as_ptr().add(d * STEPS) as *const __m128i));
            }
            for (acc, q) in acc.iter_mut().zip(&qs) {
                let a = _mm256_set1_ps(*q.get_unchecked(d));
                for (acc, v) in acc.iter_mut().zip(&kv) {
                    *acc = if $fma { _mm256_fmadd_ps(a, *v, *acc) } else { _mm256_add_ps(*acc, _mm256_mul_ps(a, *v)) };
                }
            }
        }
        for (o, a) in out.iter_mut().zip(&acc) {
            for (o, a) in o.iter_mut().zip(a) {
                _mm256_storeu_ps(o.as_mut_ptr(), *a);
            }
        }
    }
    out
}
    };
}
score_tile_blocks_as!(score_tile_blocks, #[target_feature(enable = "avx2,f16c")], false);
score_tile_blocks_as!(score_tile_blocks_fma, #[target_feature(enable = "avx2,f16c,fma")], true);

/// One row of a weighted-sum tile: a head's score row `w` (its `n` positions) and its `hd` outputs.
struct SumRow<'a> {
    w: &'a [f32],
    o: &'a mut [f32],
}

/// The weighted sums of `rows` (heads sharing one key/value head, at most SUM_ROWS, ordered by
/// `w.len()`), over that head's f16 values `vh` (`hd` per position) read in place. Each value is
/// widened in a register (exact) once for every row of the tile; each element is still its own sum
/// over the positions in order from 0, a multiply then an addition per position: `weighted_sums`'s
/// bits over the widened values. Needs `f16_in_place()`.
/// With `fma` (`fma_on`) each step of a sum is one fused multiply-add.
fn sum_rows_f16(vh: &[f16], hd: usize, rows: Vec<SumRow>, fma: bool) {
    assert!(f16_in_place() && rows.iter().all(|r| r.o.len() == hd && vh.len() >= r.w.len() * hd));
    assert!(rows.windows(2).all(|p| p[0].w.len() <= p[1].w.len()));
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the features the copies are compiled for were just asserted (FMA's by `fma_on`).
    unsafe {
        let m = rows.len();
        let mut it = rows.into_iter();
        let mut r = |_| it.next().unwrap();
        match (m, fma) {
            (0, _) => {}
            (1, false) => sum_tile_f16c::<1, false>(vh, hd, std::array::from_fn(&mut r)),
            (2, false) => sum_tile_f16c::<2, false>(vh, hd, std::array::from_fn(&mut r)),
            (3, false) => sum_tile_f16c::<3, false>(vh, hd, std::array::from_fn(&mut r)),
            (4, false) => sum_tile_f16c::<4, false>(vh, hd, std::array::from_fn(&mut r)),
            (1, true) => sum_tile_f16c::<1, true>(vh, hd, std::array::from_fn(&mut r)),
            (2, true) => sum_tile_f16c::<2, true>(vh, hd, std::array::from_fn(&mut r)),
            (3, true) => sum_tile_f16c::<3, true>(vh, hd, std::array::from_fn(&mut r)),
            (4, true) => sum_tile_f16c::<4, true>(vh, hd, std::array::from_fn(&mut r)),
            _ => unreachable!("at most SUM_ROWS rows"),
        }
    }
}

/// With FMA, the inner kernel is `sum_tile_regs_fma`, which needs the CPU's FMA; the tail under
/// eight elements fuses with `mul_add`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn sum_tile_f16c<const R: usize, const FMA: bool>(vh: &[f16], hd: usize, mut rows: [SumRow; R]) {
    let mut e0 = 0;
    while e0 + SUM_REGS * STEPS <= hd {
        // SAFETY: this function's features are the kernel's, and FMA's the caller's promise.
        unsafe { if FMA { sum_tile_regs_fma::<R, SUM_REGS>(vh, hd, e0, &mut rows) } else { sum_tile_regs::<R, SUM_REGS>(vh, hd, e0, &mut rows) } };
        e0 += SUM_REGS * STEPS;
    }
    while e0 + STEPS <= hd {
        // SAFETY: as above.
        unsafe { if FMA { sum_tile_regs_fma::<R, 1>(vh, hd, e0, &mut rows) } else { sum_tile_regs::<R, 1>(vh, hd, e0, &mut rows) } };
        e0 += STEPS;
    }
    for r in rows.iter_mut() {
        r.o[e0..].fill(0.0);
        for (p, &w) in r.w.iter().enumerate() {
            for (ov, vv) in r.o[e0..].iter_mut().zip(&vh[p * hd + e0..(p + 1) * hd]) {
                *ov = if FMA { w.mul_add(vv.to_f32(), *ov) } else { *ov + w * vv.to_f32() };
            }
        }
    }
}

/// Defines `$name`: elements `e0 .. e0 + 8V` of every row's sums: the positions all rows see with
/// each value widened once for all of them, then each row's own further positions, in order; with
/// `$fma` false a multiply and an addition a step (`sum_tile_regs`), with it true one fused
/// multiply-add (`sum_tile_regs_fma`, compiled for FMA).
macro_rules! sum_tile_regs_as {
    ($name:ident, #[$features:meta], $fma:literal) => {
#[cfg(target_arch = "x86_64")]
#[$features]
unsafe fn $name<const R: usize, const V: usize>(vh: &[f16], hd: usize, e0: usize, rows: &mut [SumRow; R]) {
    use std::arch::x86_64::*;
    const { assert!(STEPS == 8) };
    assert!(e0 + V * STEPS <= hd && rows.iter().all(|r| vh.len() >= r.w.len() * hd && r.o.len() >= e0 + V * STEPS));
    let n0 = rows.iter().map(|r| r.w.len()).min().unwrap_or(0);
    // SAFETY: position p's elements e0 .. e0+8V lie inside vh for p < each row's n (asserted), and
    // the row's outputs e0 .. e0+8V inside its o.
    unsafe {
        let load = |p: usize, v: usize| _mm256_cvtph_ps(_mm_loadu_si128(vh.as_ptr().add(p * hd + e0 + v * STEPS) as *const __m128i));
        let mut acc = [[_mm256_setzero_ps(); V]; R];
        let mut val = [_mm256_setzero_ps(); V];
        for p in 0..n0 {
            for (v, x) in val.iter_mut().enumerate() {
                *x = load(p, v);
            }
            for (acc, r) in acc.iter_mut().zip(rows.iter()) {
                let w = _mm256_set1_ps(*r.w.get_unchecked(p));
                for (a, x) in acc.iter_mut().zip(&val) {
                    *a = if $fma { _mm256_fmadd_ps(w, *x, *a) } else { _mm256_add_ps(*a, _mm256_mul_ps(w, *x)) };
                }
            }
        }
        for (acc, r) in acc.iter_mut().zip(rows.iter_mut()) {
            for p in n0..r.w.len() {
                let w = _mm256_set1_ps(*r.w.get_unchecked(p));
                for (v, a) in acc.iter_mut().enumerate() {
                    *a = if $fma { _mm256_fmadd_ps(w, load(p, v), *a) } else { _mm256_add_ps(*a, _mm256_mul_ps(w, load(p, v))) };
                }
            }
            for (v, a) in acc.iter().enumerate() {
                _mm256_storeu_ps(r.o.as_mut_ptr().add(e0 + v * STEPS), *a);
            }
        }
    }
}
    };
}
sum_tile_regs_as!(sum_tile_regs, #[target_feature(enable = "avx2,f16c")], false);
sum_tile_regs_as!(sum_tile_regs_fma, #[target_feature(enable = "avx2,f16c,fma")], true);

/// Whether a prompt chunk's attention fuses its multiply-adds at --warp CPU level `level` (G20):
/// from level 1, where the CPU has AVX2 and FMA. Level 0 never does: STRICT's bits.
fn fma_on(level: u8) -> bool {
    #[cfg(target_arch = "x86_64")]
    return level >= 1 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Positions per score task.
const SCORE_SPAN: usize = 64;
/// Queries in a chunk from which `attention_chunk` scores inside its weighted-sum tasks, one region:
/// (FUSE_QUERIES / SUM_QUERIES) x the key/value heads is tasks enough for the pool.
const FUSE_QUERIES: usize = 32;
/// Blocks of keys a score step takes at once: that many independent sums in flight.
const SCORE_BLOCKS: usize = 4;
/// Queries per score task, which read the same keys.
const SCORE_QUERIES: usize = 8;
/// Queries per weighted-sum task, which read the same values.
const SUM_QUERIES: usize = 4;
/// (Query, head) rows of an in-place score tile, which share each widened key.
const SCORE_ROWS: usize = 4;
/// Blocks of keys an in-place score tile takes at once.
const TILE_BLOCKS: usize = 2;
/// (Query, head) rows of an in-place weighted-sum tile, which share each widened value.
const SUM_ROWS: usize = 2;
/// Registers of eight elements each row of an in-place weighted-sum tile holds.
const SUM_REGS: usize = 4;
/// Positions of values the weighted sum widens at a time: 16 KiB of f32 at the 0.6B's head size.
const VSUM_RUN: usize = 32;

/// A pointer tasks write through, each to its own disjoint part.
#[derive(Clone, Copy)]
struct Shared(*mut f32);
// SAFETY: every task that writes through it writes a part no other task touches, and the buffer
// outlives the dispatch.
unsafe impl Sync for Shared {}

impl Shared {
    /// Element `i`; a method, so a closure captures the whole `Shared` and not its bare pointer.
    fn at(&self, i: usize) -> *mut f32 {
        // SAFETY: callers index inside the buffer the pointer was taken from.
        unsafe { self.0.add(i) }
    }
}

/// `f(i, row)` for every `n`-float row of `data`, one row per task, on the team or on the pool.
fn rows_on(team: Option<&Team>, data: &mut [f32], n: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    match team {
        Some(team) => team.for_each_chunk(data, n, f),
        None => data.par_chunks_mut(n).enumerate().for_each(|(i, row)| f(i, row)),
    }
}

/// `prep_and_put` for every position of a chunk, `pos0` on, in one dispatch: one task per position,
/// each with every head of its own row of `q` and `k`, its own lane of the key blocks and its own row
/// of the value cache. Each element gets `prep_and_put`'s arithmetic, so the bits are the same as
/// calling it once per position; a prompt makes one dispatch per layer instead of one per token.
#[allow(clippy::too_many_arguments)]
fn prep_and_put_chunk<E: KvElem>(q: &mut [f32], k: &mut [f32], v: &[f32], qn: &[f32], kn: &[f32], ropes: &[Vec<(f32, f32)>], eps: f32, kc: &mut [E], vc: &mut [E], pos0: usize, s: Heads, team: Option<&Team>) {
    let (hd, b) = (s.hd, ropes.len());
    let (qd, kvd, grp) = (s.nh * hd, s.nkv * hd, s.nh / s.nkv);
    let cap = vc.len() / kvd;
    assert!(q.len() == b * qd && k.len() == b * kvd && v.len() == b * kvd, "prep_and_put_chunk: rows of q, k and v for every position");
    assert!(pos0 + b <= cap && (pos0 + b).div_ceil(STEPS) * kvd * STEPS <= kc.len(), "prep_and_put_chunk: every position inside the cache");
    struct Ptr<T>(*mut T);
    // SAFETY: task i writes only row i of q and k, lane (pos0 + i) % STEPS of its key block and row
    // pos0 + i of each head's values, which no other task touches; all outlive the dispatch.
    unsafe impl<T> Sync for Ptr<T> {}
    impl<T> Ptr<T> {
        fn at(&self, i: usize) -> *mut T {
            self.0.wrapping_add(i)
        }
    }
    let (qp, kp, kcp, vcp) = (Ptr(q.as_mut_ptr()), Ptr(k.as_mut_ptr()), Ptr(kc.as_mut_ptr()), Ptr(vc.as_mut_ptr()));
    let one = |i: usize| {
        let pos = pos0 + i;
        // SAFETY: as above, and in bounds by the asserts.
        let (qi, ki) = unsafe { (std::slice::from_raw_parts_mut(qp.at(i * qd), qd), std::slice::from_raw_parts_mut(kp.at(i * kvd), kvd)) };
        let vi = &v[i * kvd..(i + 1) * kvd];
        let rope = &ropes[i];
        let block = pos / STEPS * kvd * STEPS;
        for h in 0..s.nkv {
            for hq in qi[h * grp * hd..(h + 1) * grp * hd].chunks_exact_mut(hd) {
                rmsnorm_inplace(hq, qn, eps);
                rope_apply(hq, rope);
            }
            let kh = &mut ki[h * hd..(h + 1) * hd];
            rmsnorm_inplace(kh, kn, eps);
            rope_apply(kh, rope);
            for (e, &x) in kh.iter().enumerate() {
                // SAFETY: as above.
                unsafe { *kcp.at(block + h * hd * STEPS + e * STEPS + pos % STEPS) = E::narrow(x) };
            }
            for (j, &x) in vi[h * hd..(h + 1) * hd].iter().enumerate() {
                // SAFETY: as above.
                unsafe { *vcp.at((h * cap + pos) * hd + j) = E::narrow(x) };
            }
        }
    };
    run_on(team, b, &one);
}

/// Tasks `0..tasks` on the team, or on the pool when there is none.
pub(crate) fn run_on(team: Option<&Team>, tasks: usize, f: &(dyn Fn(usize) + Sync)) {
    match team {
        Some(team) => team.run(tasks, f),
        None => (0..tasks).into_par_iter().for_each(f),
    }
}

pub fn softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    exp_less(x, m);
    let mut sum = 0.0;
    for v in x.iter() {
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// --warp's CPU side, its level, 0 (off) unless set: from level 1 the experts a card-run MoE model
/// hands the CPU take `quant::matmul_q8_warp` and the prompt's attention takes `softmax_warp`;
/// from level 2 a dense model's packing also
/// holds each matrix rounded to one scale a row, which the prompt multiplies by (`CpuPacks`, G10),
/// and those experts take the same rows, rounded as they stream past (`quant::matmul_expert`, G04);
/// from level 3, where the CPU has AVX-VNNI and --warp-int8-attn asks for them (held otherwise:
/// `CPU_INT8_ATTN`), the prompt's attention scores are int8 (`attn8`, G15). So
/// THE TEXT CAN DIFFER from the default's. `lemur::Model::warp` sets it (`lemur::cpu_side`): with a
/// card, to its level only when the card took warp; with none, from level 1, where the CPU alone has
/// a gear. It is never on while `warp_level` reads 0.
static CPU_WARP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Set --warp's CPU side to `level` for this process, 0 for off (see `CPU_WARP`).
pub(crate) fn set_cpu_warp(level: u8) {
    CPU_WARP.store(level, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the CPU prompt at --warp level 3 or more takes int8 attention scores (G15): held, so only
/// where `lemur::Model::set_warp_int8_attn` turns them on (--warp-int8-attn, or LEMUR_WARP_INT8_ATTN=1,
/// the card's switch). On the server CPU they cost the 0.6B's first token 0.353 s against level 1's
/// 0.306 s and STRICT's 0.321 s (5 rounds, b751ce0); the CPU's decode never takes them, so held,
/// level 3's attention is level 1's.
static CPU_INT8_ATTN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turn the CPU prompt's int8 scores on or off for this process (see `CPU_INT8_ATTN`).
pub(crate) fn set_cpu_int8_attn(on: bool) {
    CPU_INT8_ATTN.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the CPU prompt's attention takes level 3's int8 scores (see `CPU_INT8_ATTN`).
pub(crate) fn cpu_int8_attn() -> bool {
    CPU_INT8_ATTN.load(std::sync::atomic::Ordering::Relaxed)
}

/// --warp's CPU side, the level `set_cpu_warp` gave it (see `CPU_WARP`).
pub(crate) fn cpu_warp_level() -> u8 {
    CPU_WARP.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether CPU decode at --warp level 2 or more picks its tokens through G18's head sketch: held,
/// so only where `env` gives LEMUR_WARP_G18=1. On the server CPU the sketch's sweep over every head
/// row cost the 0.6B's decode 45.5 tok/s against 63.1 without it, the same tokens either way.
pub(crate) fn warp_g18(env: impl Fn(&str) -> Option<String>) -> bool {
    env("LEMUR_WARP_G18").is_some_and(|v| v == "1")
}

/// Softmax for --warp level 6 (G15 W-L6a): the row maximum taken on the f32 scores (level 3's carry
/// a scale a key position, so their integer dots are not comparable), each `score - max` turned
/// into `attn8::exp_q`'s fixed-point exponent (`exp_q_in`) and raised by the integer base-2
/// exponential the card's kernel shares bit for bit, summed in f32 in order, then one multiply by
/// 1/sum. The maximum's weight before the multiply is exactly 1. Each weight is within 0.27% of
/// e^(score - max) (`attn8`'s bound), so within about twice that of `softmax`'s after the sum.
pub fn softmax_q(x: &mut [f32]) {
    softmax_exp2(x, crate::attn8::exp_q)
}

/// Softmax for --warp level 10 (docs/WARP_GEARBOX.md §3 [A], G15): `softmax_q` with the first-order
/// exponential `attn8::exp_s` in place of `exp_q`, the card's kernel sharing it bit for bit. Each
/// exponential is within 3.94% of e^(score - max), 1.770% rms, and the error repeats each octave, so
/// a weight's is what remains of that after the division by the sum. The maximum's weight before
/// the multiply is `exp_s(0)`, not 1.
pub fn softmax_s(x: &mut [f32]) {
    softmax_exp2(x, crate::attn8::exp_s)
}

/// The prompt softmax at --warp level `level`: `softmax` at 0, `softmax_warp` from 1, `softmax_q`
/// from 6 and `softmax_s` from 10.
pub(crate) fn softmax_at(level: u8) -> fn(&mut [f32]) {
    match level {
        0 => softmax,
        1..=5 => softmax_warp,
        6..=9 => softmax_q,
        _ => softmax_s,
    }
}

/// `softmax_q`'s arithmetic with base-2 exponential `e` of `attn8::exp_q_in`'s fixed-point input.
fn softmax_exp2(x: &mut [f32], e: fn(i32) -> f32) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = e(crate::attn8::exp_q_in(*v - m));
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Softmax for --warp, not to `softmax`'s bits: exp as a degree-5 polynomial on 2^k (Cephes'
/// expf, about an ulp or two, ggml's kind), eight lanes at a time with the sum kept in eight lanes,
/// and one multiply by 1/sum. Where the CPU has no AVX2 and FMA it is `softmax`.
pub fn softmax_warp(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: the features the function is compiled for were just detected.
        return unsafe { softmax_warp_avx2(x) };
    }
    softmax(x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_warp_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mv = _mm256_set1_ps(m);
    let mut acc = _mm256_setzero_ps();
    let mut sum = 0.0f32;
    let mut chunks = x.chunks_exact_mut(8);
    for c in &mut chunks {
        // SAFETY: c holds eight floats.
        unsafe {
            let e = exp8_warp(_mm256_sub_ps(_mm256_loadu_ps(c.as_ptr()), mv));
            _mm256_storeu_ps(c.as_mut_ptr(), e);
            acc = _mm256_add_ps(acc, e);
        }
    }
    for v in chunks.into_remainder() {
        *v = (*v - m).exp();
        sum += *v;
    }
    let mut lanes = [0.0f32; 8];
    // SAFETY: lanes holds eight floats.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    let inv = _mm256_set1_ps(1.0 / (sum + lanes.iter().sum::<f32>()));
    let mut chunks = x.chunks_exact_mut(8);
    for c in &mut chunks {
        // SAFETY: c holds eight floats.
        unsafe { _mm256_storeu_ps(c.as_mut_ptr(), _mm256_mul_ps(_mm256_loadu_ps(c.as_ptr()), inv)) };
    }
    let inv = 1.0 / (sum + lanes.iter().sum::<f32>());
    for v in chunks.into_remainder() {
        *v *= inv;
    }
}

/// e^x on eight lanes, Cephes' expf: k = round(x log2 e), r = x - k ln 2 in two parts, then
/// 1 + r + r^2 p(r) with p of degree 5, times 2^k made in the exponent bits. x is held to
/// [-87.3, 88.4] first (k from -126 to 127), so the result is never zero, infinite or NaN for a finite x.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp8_warp(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.336_54)), _mm256_set1_ps(88.376_26));
    let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)));
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693_359_4), x);
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.121_944_4e-4), r);
    let mut p = _mm256_set1_ps(1.987_569_2e-4);
    for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    }
    let y = _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, _mm256_add_ps(r, _mm256_set1_ps(1.0)));
    let e = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)));
    _mm256_mul_ps(y, _mm256_castsi256_ps(e))
}

/// `x[i] = (x[i] - m).exp()`, to glibc expf's bit: four at a time where the CPU has AVX2 and FMA.
pub fn exp_less(x: &mut [f32], m: f32) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: the features the function is compiled for were just detected.
        return unsafe { exp_less_avx2::<EXPF_CONTRACT>(x, m) };
    }
    for v in x.iter_mut() {
        *v = (*v - m).exp();
    }
}

/// `g[i] = g[i] / (1 + exp(-g[i])) * up[i]`, to the scalar loop's bit (G22 K10): four at a time
/// where the CPU has AVX2 and FMA, each exp glibc's expf (`expf4_avx2`), then the same three f32
/// steps. A lane whose -g is NaN or at or past |88| takes the scalar loop, as `exp_less`'s do.
pub(crate) fn silu_mul(g: &mut [f32], up: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: the features the function is compiled for were just detected.
        return unsafe { silu_mul_avx2(g, up) };
    }
    for (a, b) in g.iter_mut().zip(up) {
        *a = *a / (1.0 + (-*a).exp()) * b;
    }
}

/// `silu_mul` four lanes at a time; see there.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_avx2(g: &mut [f32], up: &[f32]) {
    use std::arch::x86_64::*;
    let n = g.len().min(up.len());
    let (g, up) = (&mut g[..n], &up[..n]);
    let mut chunks = g.chunks_exact_mut(4);
    let mut ups = up.chunks_exact(4);
    for (c, u) in (&mut chunks).zip(&mut ups) {
        // SAFETY: c and u hold four floats each.
        let (a, b) = unsafe { (_mm_loadu_ps(c.as_ptr()), _mm_loadu_ps(u.as_ptr())) };
        let v = _mm_xor_ps(a, _mm_set1_ps(-0.0));
        // Not below 88 in magnitude, NaN included (unordered): glibc's special cases, done scalar.
        let big = _mm_movemask_ps(_mm_cmp_ps::<_CMP_NLT_UQ>(_mm_andnot_ps(_mm_set1_ps(-0.0), v), _mm_set1_ps(88.0)));
        // SAFETY: this function's features are the kernel's.
        let e = unsafe { expf4_avx2::<EXPF_CONTRACT>(v) };
        let y = _mm_mul_ps(_mm_div_ps(a, _mm_add_ps(_mm_set1_ps(1.0), e)), b);
        let mut out = [0.0f32; 4];
        // SAFETY: out holds four floats.
        unsafe { _mm_storeu_ps(out.as_mut_ptr(), y) };
        for (k, (o, b)) in c.iter_mut().zip(u).enumerate() {
            *o = if big & (1 << k) != 0 { *o / (1.0 + (-*o).exp()) * b } else { out[k] };
        }
    }
    for (a, b) in chunks.into_remainder().iter_mut().zip(ups.remainder()) {
        *a = *a / (1.0 + (-*a).exp()) * b;
    }
}

/// glibc's expf table (sysdeps/ieee754/flt-32/e_exp2f_data.c, EXP2F_TABLE_BITS 5): entry i is the
/// bits of 2^(i/32) less i << 47, so that adding k << 47 for k ≡ i (mod 32) scales it by 2^(k/32 - i/32).
#[cfg(target_arch = "x86_64")]
const EXP2F_T: [u64; 32] = [
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51, 0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d, 0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13, 0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069, 0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
];

/// Which of glibc expf's steps its FMA build fuses: bit 0 z = C0 r + C1, bit 1 y = C2 r + 1, bit 2
/// y = z r^2 + y, bit 3 kd = InvLn2N x + SHIFT, bit 4 r = InvLn2N x - kd. Bit 4 is the one that
/// shows: without it, 2 of the 2,241,855,488 floats from -112 to 96 differ from glibc 2.39's expf
/// by an ulp (-63.09946 and 32.564632); with it none do, whatever bits 0-3 are (the ignored test
/// `expf_contraction`, on a 6P+4E desktop, 2026-12-10). So all five are fused, the fewest steps.
/// The same on the server's glibc 2.41 (Debian 2.41-12+deb13u4, main 4dd60d7, 2026-12-10): masks
/// 16-31, 31 among them, 0 mismatches over all 2,241,855,488 floats; masks 0-15 the same two.
#[cfg(target_arch = "x86_64")]
const EXPF_CONTRACT: u8 = 31;

// Strict's exp must fuse bit 4: a mask without it (0-15) is an ulp off glibc's expf at two floats,
// on both glibcs measured. A build that picks one fails here.
#[cfg(target_arch = "x86_64")]
const _: () = assert!(EXPF_CONTRACT & 16 != 0 && EXPF_CONTRACT < 32, "strict's expf mask must fuse bit 4 (r = InvLn2N x - kd): masks 0-15 differ from glibc's expf");

/// `exp_less` eight lanes at a time, each lane glibc's expf (e_expf.c) step for step in double:
/// z = x 32/ln2, k = z rounded by adding 1.5 * 2^52, r = z - k, s = 2^(k/32) from the table,
/// then s (C2 r + 1 + (C0 r + C1) r^2), rounded once to float. A lane at or past |x| = 88 takes
/// the scalar expf, as glibc's own special cases do.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_less_avx2<const C: u8>(x: &mut [f32], m: f32) {
    use std::arch::x86_64::*;
    let mv = _mm_set1_ps(m);
    let mut chunks = x.chunks_exact_mut(4);
    for c in &mut chunks {
        // SAFETY: c holds four floats.
        let v = _mm_sub_ps(unsafe { _mm_loadu_ps(c.as_ptr()) }, mv);
        let big = _mm_movemask_ps(_mm_cmpge_ps(_mm_andnot_ps(_mm_set1_ps(-0.0), v), _mm_set1_ps(88.0)));
        let mut out = [0.0f32; 4];
        // SAFETY: out holds four floats, and this function's features are the kernel's.
        unsafe { _mm_storeu_ps(out.as_mut_ptr(), expf4_avx2::<C>(v)) };
        for (k, o) in c.iter_mut().enumerate() {
            *o = if big & (1 << k) != 0 { (*o - m).exp() } else { out[k] };
        }
    }
    for v in chunks.into_remainder() {
        *v = (*v - m).exp();
    }
}

/// glibc's expf main path on four lanes; see `exp_less_avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn expf4_avx2<const C: u8>(v: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    const N: f64 = 32.0;
    let inv_ln2_n = _mm256_set1_pd(f64::from_bits(0x3ff71547652b82fe) * N);
    let shift = _mm256_set1_pd(f64::from_bits(0x4338000000000000));
    let c0 = _mm256_set1_pd(f64::from_bits(0x3fac6af84b912394) / N / N / N);
    let c1 = _mm256_set1_pd(f64::from_bits(0x3fcebfce50fac4f3) / N / N);
    let c2 = _mm256_set1_pd(f64::from_bits(0x3fe62e42ff0c52d6) / N);
    let xd = _mm256_cvtps_pd(v);
    let z = _mm256_mul_pd(inv_ln2_n, xd);
    let kd = if C & 8 != 0 { _mm256_fmadd_pd(inv_ln2_n, xd, shift) } else { _mm256_add_pd(z, shift) };
    let ki = _mm256_castpd_si256(kd);
    let kd = _mm256_sub_pd(kd, shift);
    let r = if C & 16 != 0 { _mm256_fmsub_pd(inv_ln2_n, xd, kd) } else { _mm256_sub_pd(z, kd) };
    let idx = _mm256_and_si256(ki, _mm256_set1_epi64x(31));
    // SAFETY: every index is masked to 0..32, inside the table.
    let t = unsafe { _mm256_i64gather_epi64::<8>(EXP2F_T.as_ptr() as *const i64, idx) };
    let s = _mm256_castsi256_pd(_mm256_add_epi64(t, _mm256_slli_epi64::<47>(ki)));
    let zz = if C & 1 != 0 { _mm256_fmadd_pd(c0, r, c1) } else { _mm256_add_pd(_mm256_mul_pd(c0, r), c1) };
    let r2 = _mm256_mul_pd(r, r);
    let one = _mm256_set1_pd(1.0);
    let y = if C & 2 != 0 { _mm256_fmadd_pd(c2, r, one) } else { _mm256_add_pd(_mm256_mul_pd(c2, r), one) };
    let y = if C & 4 != 0 { _mm256_fmadd_pd(zz, r2, y) } else { _mm256_add_pd(_mm256_mul_pd(zz, r2), y) };
    _mm256_cvtpd_ps(_mm256_mul_pd(y, s))
}

/// The input a layer's matmul group reads: the normed rows Q, K and V read; the attention output
/// O reads; the normed rows gate and up (or a MoE layer's router and experts) read; and the SwiGLU
/// product a dense layer's down reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Site {
    Qkv,
    O,
    GateUp,
    Down,
}

impl Site {
    pub const ALL: [Site; 4] = [Site::Qkv, Site::O, Site::GateUp, Site::Down];

    pub fn name(self) -> &'static str {
        match self {
            Site::Qkv => "qkv",
            Site::O => "o",
            Site::GateUp => "gate_up",
            Site::Down => "down",
        }
    }
}

/// What a calibration pass (`Qwen3::calibrate`) sees as a layer runs on the CPU, for a chunk of `b`
/// rows: in order, the layer's input rows, each site's input (`Act`), each MoE row before its experts
/// run, and the layer's output rows.
#[derive(Clone, Copy)]
pub(crate) enum Seen<'t> {
    /// The residual rows the layer reads, `b` of `d_model`.
    Input(&'t [f32]),
    /// The rows a site's matmul group reads, `b` of its columns.
    Act(Site, &'t [f32]),
    /// One row's input to a MoE layer's experts, and that row's router logits.
    Moe { m: &'t Moe, h: &'t [f32], score: &'t [f32] },
    /// The residual rows the layer writes, `b` of `d_model`.
    Output(&'t [f32]),
}

#[cfg(test)]
thread_local! {
    /// How many times this thread has read a calibration text through the model.
    static CALIBRATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many times this thread has read a calibration text through the model (`Qwen3::calibrate`):
/// a `warp-pack` costs that many forwards of the whole text. Test builds only.
#[cfg(test)]
pub(crate) fn calibrations() -> usize {
    CALIBRATIONS.with(|n| n.get())
}

/// A calibration pass's tap: the layer's index among all layers, and what it saw.
pub(crate) type Tap<'a> = dyn FnMut(usize, Seen<'_>) + 'a;

/// Softmax over every expert's score, keep the `k` best, renormalise their weights to sum to one.
pub fn route(score: &mut [f32], k: usize) -> Vec<(usize, f32)> {
    softmax(score);
    let mut idx: Vec<usize> = (0..score.len()).collect();
    idx.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    idx.truncate(k);
    let sum: f32 = idx.iter().map(|&e| score[e]).sum();
    idx.into_iter().map(|e| (e, score[e] / sum)).collect()
}

/// Tail-expert rerouting, warp's G08: a chunk's least-chosen experts vanish, neither copied nor
/// computed. `routes` are the chunk's rows as [`route`] gave them and `probs` each row's softmax over
/// its `ne` experts, as `route` leaves its scores. Experts go fewest rows first (then lowest index)
/// for as long as the gates of the pairs dropped stay within `budget` times the rows (each row's
/// gates sum to one, so that is the budget's share of the chunk's gate mass); an expert with any
/// gate over `keep_gate` is never dropped. Each row that lost a choice takes, in its place, its
/// highest-probability expert among those the chunk still uses and the row does not, and its gates
/// are renormalised as `route` does it. Returns the experts that vanished, in the order dropped.
pub fn reroute_tail(routes: &mut [Vec<(usize, f32)>], probs: &[f32], ne: usize, budget: f32, keep_gate: f32) -> Vec<usize> {
    let mut rows_of = vec![0usize; ne];
    let mut mass_of = vec![0.0f32; ne];
    let mut strong = vec![false; ne];
    for &(ex, w) in routes.iter().flatten() {
        rows_of[ex] += 1;
        mass_of[ex] += w;
        strong[ex] |= w > keep_gate;
    }
    let mut order: Vec<usize> = (0..ne).filter(|&ex| rows_of[ex] > 0 && !strong[ex]).collect();
    order.sort_by_key(|&ex| (rows_of[ex], ex));
    let (limit, mut spent) = (budget * routes.len() as f32, 0.0f32);
    let mut gone = Vec::new();
    for ex in order {
        if spent + mass_of[ex] > limit {
            break;
        }
        spent += mass_of[ex];
        gone.push(ex);
    }
    if gone.is_empty() {
        return gone;
    }
    let mut kept = rows_of.iter().map(|&n| n > 0).collect::<Vec<bool>>();
    for &ex in &gone {
        kept[ex] = false;
    }
    for (r, row) in routes.iter_mut().enumerate() {
        if row.iter().all(|&(ex, _)| kept[ex]) {
            continue;
        }
        let p = &probs[r * ne..(r + 1) * ne];
        let mut set: Vec<usize> = row.iter().map(|&(ex, _)| ex).filter(|&ex| kept[ex]).collect();
        let lost = row.len() - set.len();
        let mut spare: Vec<usize> = (0..ne).filter(|&ex| kept[ex] && !set.contains(&ex)).collect();
        spare.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
        set.extend(spare.into_iter().take(lost));
        set.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
        let sum: f32 = set.iter().map(|&ex| p[ex]).sum();
        *row = set.into_iter().map(|ex| (ex, p[ex] / sum)).collect();
    }
    gone
}

pub fn argmax(x: &[f32]) -> u32 {
    best_of(x, 0).0 as u32
}

/// The first index of the largest of `x` (offset by `base`) and its value; NaN is never chosen,
/// and `(base, -inf)` when nothing exceeds -inf.
fn best_of(x: &[f32], base: usize) -> (usize, f32) {
    x.iter().enumerate().fold((base, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (base + i, v) } else { b })
}

/// Logits per share of a parallel argmax: a share is a few cache lines' worth of work per thread.
const ARGMAX_SHARE: usize = 8192;

/// `argmax`, its shares scanned in parallel. The shares are joined in order and a later share wins
/// only with a strictly larger value, so the first index of the maximum still wins: the same token.
pub(crate) fn argmax_on(x: &[f32], team: Option<&Team>) -> u32 {
    let shares = x.len().div_ceil(ARGMAX_SHARE).max(1);
    let best: Vec<std::sync::Mutex<(usize, f32)>> = (0..shares).map(|_| std::sync::Mutex::new((0, f32::NEG_INFINITY))).collect();
    let scan = |s: usize| {
        let from = s * ARGMAX_SHARE;
        let b = best_of(&x[from..(from + ARGMAX_SHARE).min(x.len())], from);
        *best[s].lock().unwrap_or_else(|p| p.into_inner()) = b;
    };
    match team {
        Some(team) => team.run(shares, &scan),
        None => (0..shares).into_par_iter().for_each(scan),
    }
    let join = |b: (usize, f32), s: &std::sync::Mutex<(usize, f32)>| {
        let c = *s.lock().unwrap_or_else(|p| p.into_inner());
        if c.1 > b.1 { c } else { b }
    };
    best.iter().fold((0, f32::NEG_INFINITY), join).0 as u32
}

/// `g[i] = silu(g[i]) * up[i]`, in shares across the team: each element is the same expression the
/// serial loop computes, so the result is bit-identical.
pub(crate) fn silu_mul_on(g: &mut [f32], up: &[f32], team: Option<&Team>) {
    const SHARE: usize = 256;
    let one = |s: usize, gs: &mut [f32]| {
        silu_mul(gs, &up[s * SHARE..]);
    };
    match team {
        Some(team) => team.for_each_chunk(g, SHARE, one),
        None => g.par_chunks_mut(SHARE).enumerate().for_each(|(s, gs)| one(s, gs)),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn rope_at_position_zero_is_identity_and_preserves_norm_elsewhere() {
        let x0: Vec<f32> = (0..8).map(|i| i as f32 + 1.0).collect();
        let mut x = x0.clone();
        rope_neox(&mut x, 0, 1e6);
        assert_eq!(x, x0);
        rope_neox(&mut x, 7, 1e6);
        let n = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
        assert!((n(&x) - n(&x0)).abs() < 1e-3);
        // the first pair rotates by exactly pos radians (freq 1)
        let (s, c) = 7f32.sin_cos();
        assert!((x[0] - (1.0 * c - 5.0 * s)).abs() < 1e-5);
    }

    #[test]
    fn the_parallel_argmax_picks_the_first_of_equal_maxima_across_shares() {
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        let n = 3 * ARGMAX_SHARE + 5;
        let cases: Vec<(&str, Vec<f32>, u32)> = vec![
            {
                // Equal maxima at the end of share 0, the start of share 1 and inside share 2.
                let mut x = vec![0.0f32; n];
                for i in [ARGMAX_SHARE - 1, ARGMAX_SHARE, 2 * ARGMAX_SHARE + 7] {
                    x[i] = 7.0;
                }
                ("ties across shares", x, (ARGMAX_SHARE - 1) as u32)
            },
            {
                // Equal maxima only in the last two shares: the earlier of them wins.
                let mut x = vec![-1.0f32; n];
                x[2 * ARGMAX_SHARE + 3] = 2.0;
                x[3 * ARGMAX_SHARE + 1] = 2.0;
                ("ties in later shares", x, (2 * ARGMAX_SHARE + 3) as u32)
            },
            {
                let mut x = vec![f32::NAN; n];
                x[ARGMAX_SHARE + 9] = -3.0;
                ("NaN is never chosen", x, (ARGMAX_SHARE + 9) as u32)
            },
            ("nothing above -inf", vec![f32::NEG_INFINITY; n], 0),
            ("all NaN", vec![f32::NAN; n], 0),
        ];
        for (what, x, want) in &cases {
            assert_eq!(argmax(x), *want, "{what}: the serial argmax");
            for (how, t) in [("the pool", None), ("a team", Some(&team))] {
                assert_eq!(argmax_on(x, t), *want, "{what}: on {how}");
            }
        }
    }

    #[test]
    fn silu_times_up_in_shares_is_bit_identical_to_the_serial_loop() {
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        for n in [3072, 3000, 7] {
            let g0: Vec<f32> = (0..n).map(|i| ((i * 7919) % 2001) as f32 / 200.0 - 5.0).collect();
            let up: Vec<f32> = (0..n).map(|i| ((i * 104729) % 1999) as f32 / 1000.0 - 1.0).collect();
            let mut want = g0.clone();
            for (a, b) in want.iter_mut().zip(&up) {
                *a = *a / (1.0 + (-*a).exp()) * b;
            }
            for (how, t) in [("the pool", None), ("a team", Some(&team))] {
                let mut g = g0.clone();
                silu_mul_on(&mut g, &up, t);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert!(bits(&g) == bits(&want), "{n} elements on {how}: not bit-identical");
            }
        }
    }

    #[test]
    fn one_rope_table_per_token_is_bit_identical_to_the_angles_computed_per_head() {
        // The angles computed inside the rotation, pair by pair, as each head once did.
        let per_head = |x: &mut [f32], pos: usize, theta: f32| {
            let half = x.len() / 2;
            for i in 0..half {
                let freq = theta.powf(-((2 * i) as f32) / x.len() as f32);
                let (sin, cos) = (pos as f32 * freq).sin_cos();
                let (a, b) = (x[i], x[i + half]);
                x[i] = a * cos - b * sin;
                x[i + half] = a * sin + b * cos;
            }
        };
        let heads: Vec<f32> = (0..24 * 128).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        for pos in [0, 1, 2, 17, 255, 4095, 40959] {
            let table = rope_table(128, pos, 1e6);
            let (mut want, mut got) = (heads.clone(), heads.clone());
            for (w, g) in want.chunks_exact_mut(128).zip(got.chunks_exact_mut(128)) {
                per_head(w, pos, 1e6);
                rope_apply(g, &table);
            }
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert!(bits(&got) == bits(&want), "the table at pos {pos} is not bit-identical to the per-head angles");
        }
    }

    #[test]
    fn yarn_for_qwen3_ramps_from_pair_23_to_pair_40_as_llama_cpp_computes_it() {
        // By hand from llama.cpp's ggml_rope_yarn_corr_dim: 128 ln(32768 / (32·2π)) / (2 ln 1e6) =
        // 23.6 → floor 23; with 1 turn, 39.65 → ceil 40. mscale 1 + 0.1 ln 4 = 1.13863.
        let y = Yarn::qwen3(128, 1e6);
        assert_eq!((y.low, y.high, y.freq_scale), (23.0, 40.0, 0.25), "{y:?}");
        assert!((y.mscale - 1.138_629).abs() < 1e-5, "{y:?}");
        // Fast pairs keep their frequency, slow ones are interpolated, the ramp is halfway at 31.5.
        assert_eq!(y.freq(0, 1.0), 1.0);
        assert_eq!(y.freq(23, 0.5), 0.5);
        assert_eq!(y.freq(40, 0.5), 0.125);
        assert_eq!(y.freq(63, 0.5), 0.125);
        let mid = y.freq(31, 1.0);
        assert!(mid > 0.25 && mid < 1.0, "{mid}");
        // And the table: pair 63 at position 4·p turns as far as the plain pair at p, scaled by mscale.
        let (plain, scaled) = (rope_table(128, 1000, 1e6), rope_table_scaled(128, 4000, 1e6, Some(&y)));
        assert!((scaled[63].0 - plain[63].0 * y.mscale).abs() < 1e-5 && (scaled[63].1 - plain[63].1 * y.mscale).abs() < 1e-5);
    }

    #[test]
    fn a_run_inside_the_native_context_never_turns_yarn_on() {
        let mut c = Config { n_layer: 28, d_model: 1024, d_ff: 3072, n_head: 16, n_kv: 8, head_dim: 128, rope_theta: 1e6, eps: 1e-6,
                             vocab: 151_936, ctx_max: 40_960, yarn: None };
        for n in [0, 1, 16_384, 32_768, 40_960] {
            c.reach(n);
            assert_eq!((c.yarn, c.ctx_now()), (None, 40_960), "a run of {n} positions turned YaRN on");
        }
        c.reach(40_961);
        assert_eq!((c.yarn, c.ctx_now()), (Some(Yarn::qwen3(128, 1e6)), YARN_CTX));
    }

    #[test]
    fn attention_by_shared_head_is_bit_identical_to_one_query_head_at_a_time() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        // One query head at a time: each scores every position, softmax, weighted sum of values.
        let one_head = |q: &[f32], kc: &[f32], vc: &[f32], pos: usize, s: Heads| {
            let (kvd, scale) = (s.nkv * s.hd, 1.0 / (s.hd as f32).sqrt());
            let mut att = vec![0.0f32; s.nh * s.hd];
            for (head, out) in att.chunks_exact_mut(s.hd).enumerate() {
                let kvh = head / (s.nh / s.nkv);
                let qh = &q[head * s.hd..(head + 1) * s.hd];
                let mut sc: Vec<f32> = (0..=pos)
                    .map(|t| qh.iter().zip(&kc[t * kvd + kvh * s.hd..]).map(|(a, b)| a * b).sum::<f32>() * scale)
                    .collect();
                softmax(&mut sc);
                for (t, w) in sc.iter().enumerate() {
                    for (o, vv) in out.iter_mut().zip(&vc[t * kvd + kvh * s.hd..]) {
                        *o += w * vv;
                    }
                }
            }
            att
        };
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        // The 0.6B's shape (2 query heads per key/value head) and the 30B's (8 per head).
        // A long context too: 4095 positions, where a person generating at length spends most of a token.
        for (s, cap) in [(Heads { hd: 128, nh: 16, nkv: 8 }, 4096), (Heads { hd: 128, nh: 32, nkv: 4 }, 200)] {
            let kvd = s.nkv * s.hd;
            let flat: Vec<f32> = (0..cap * kvd).map(|_| rnd()).collect();
            let vflat: Vec<f32> = (0..cap * kvd).map(|_| rnd()).collect();
            // The cache attention reads, filled the way the decode fills it.
            let mut kc = vec![0.0f32; k_cache_len(cap, kvd)];
            let mut vc = vec![0.0f32; cap * kvd];
            for (t, (k, v)) in flat.chunks_exact(kvd).zip(vflat.chunks_exact(kvd)).enumerate() {
                k_put(&mut kc, t, k);
                v_put(&mut vc, t, v, s.hd);
            }
            for pos in [0, 1, 7, 8, 9, 63, 199, 4095].into_iter().filter(|&p| p < cap) {
                let q: Vec<f32> = (0..s.nh * s.hd).map(|_| rnd()).collect();
                let want: Vec<u32> = one_head(&q, &flat, &vflat, pos, s).iter().map(|x| x.to_bits()).collect();
                for (how, t) in [("the pool", None), ("a team", Some(&team))] {
                    let mut att = vec![f32::NAN; s.nh * s.hd];
                    attention(&q, &kc, &vc, pos, s, &mut att, t);
                    let got: Vec<u32> = att.iter().map(|x| x.to_bits()).collect();
                    assert!(got == want, "{} query heads on {} at pos {pos}, on {how}: not bit-identical", s.nh, s.nkv);
                }
            }
        }
    }

    #[test]
    fn a_chunk_of_queries_attended_in_one_dispatch_is_bit_identical_to_one_query_at_a_time() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        // Chunks starting on and off a STEPS block, inside one SCORE_SPAN and across several, of one
        // query and of the default 64; the 0.6B's head shape and the 30B's.
        for (s, cap) in [(Heads { hd: 128, nh: 16, nkv: 8 }, 600), (Heads { hd: 128, nh: 32, nkv: 4 }, 200)] {
            let kvd = s.nkv * s.hd;
            let mut kc = vec![0.0f32; k_cache_len(cap, kvd)];
            let mut vc = vec![0.0f32; cap * kvd];
            for t in 0..cap {
                let (k, v): (Vec<f32>, Vec<f32>) = ((0..kvd).map(|_| rnd()).collect(), (0..kvd).map(|_| rnd()).collect());
                k_put(&mut kc, t, &k);
                v_put(&mut vc, t, &v, s.hd);
            }
            for (pos0, b) in [(0, 1), (0, 64), (5, 3), (60, 9), (71, 64), (130, 64), (520, 64)].into_iter().filter(|&(p, b)| p + b <= cap) {
                let qd = s.nh * s.hd;
                let q: Vec<f32> = (0..b * qd).map(|_| rnd()).collect();
                let mut want = vec![f32::NAN; b * qd];
                for i in 0..b {
                    attention(&q[i * qd..(i + 1) * qd], &kc, &vc, pos0 + i, s, &mut want[i * qd..(i + 1) * qd], None);
                }
                let want: Vec<u32> = want.iter().map(|x| x.to_bits()).collect();
                for (how, t) in [("the pool", None), ("a team", Some(&team))] {
                    let mut att = vec![f32::NAN; b * qd];
                    attention_chunk(&q, &kc, &vc, pos0, b, s, &mut att, t);
                    let got: Vec<u32> = att.iter().map(|x| x.to_bits()).collect();
                    let first = got.iter().zip(&want).position(|(g, w)| g != w);
                    assert!(got == want, "{} heads on {}: {b} queries from {pos0} on {how}, first difference at {first:?}", s.nh, s.nkv);
                }
            }
        }
    }

    /// A random Qwen3 small enough to run in a unit test: Q8_0 matrices and f32 norms in one buffer,
    /// a layer for each of `moe`, MoE where it is true.
    fn tiny_qwen3(rnd: &mut impl FnMut() -> u64, moe: &[bool]) -> (Qwen3, Vec<u8>) {
        tiny_qwen3_shaped(rnd, moe, 4, 64, 96)
    }

    /// [`tiny_qwen3`] with `experts` experts in each MoE layer, `d` wide, `d_ff` wide in its FFNs.
    pub(crate) fn tiny_qwen3_shaped(rnd: &mut impl FnMut() -> u64, moe: &[bool], experts: usize, d: usize, d_ff: usize) -> (Qwen3, Vec<u8>) {
        tiny_qwen3_heads(rnd, moe, experts, d, d_ff, 32)
    }

    /// [`tiny_qwen3_shaped`] with heads `hd` wide (the card's tensor-core attention takes 128).
    fn tiny_qwen3_heads(rnd: &mut impl FnMut() -> u64, moe: &[bool], experts: usize, d: usize, d_ff: usize, hd: usize) -> (Qwen3, Vec<u8>) {
        let (nh, nkv, vocab) = (4, 2, 50);
        let mut file = Vec::new();
        let mut q8 = |file: &mut Vec<u8>, rows: usize, cols: usize| {
            let offset = file.len();
            for _ in 0..rows * cols / 32 {
                file.extend(f16::from_f32((rnd() % 100) as f32 * 2e-3 + 1e-3).to_le_bytes());
                file.extend((0..32).map(|_| rnd() as u8));
            }
            Mat { offset, rows, cols, dtype: DType::Q8_0, row_bytes: cols / 32 * 34 }
        };
        let norm = |file: &mut Vec<u8>, n: usize| {
            let offset = file.len();
            for i in 0..n {
                file.extend((1.0 + (i as f32 * 0.37).sin() * 0.25).to_le_bytes());
            }
            Mat { offset, rows: 1, cols: n, dtype: DType::F32, row_bytes: 4 * n }
        };
        let embed = q8(&mut file, vocab, d);
        let mut layers = Vec::new();
        for &moe in moe {
            let (attn_norm, q, k, v, o) = (norm(&mut file, d), q8(&mut file, nh * hd, d), q8(&mut file, nkv * hd, d), q8(&mut file, nkv * hd, d), q8(&mut file, d, nh * hd));
            let (q_norm, k_norm, ffn_norm) = (norm(&mut file, hd), norm(&mut file, hd), norm(&mut file, d));
            let ffn = if moe {
                let router = q8(&mut file, experts, d);
                let (gate, up, down) = (q8(&mut file, experts * d_ff, d), q8(&mut file, experts * d_ff, d), q8(&mut file, experts * d, d_ff));
                Ffn::Moe(Moe { router, gate, up, down, experts, used: 2, fix: None, dropped: None })
            } else {
                Ffn::Dense { gate: q8(&mut file, d_ff, d), up: q8(&mut file, d_ff, d), down: q8(&mut file, d, d_ff) }
            };
            layers.push(Layer { attn_norm, q, k, v, o, q_norm, k_norm, ffn_norm, ffn });
        }
        let out_norm = norm(&mut file, d);
        let lm_head = q8(&mut file, vocab, d);
        let cfg = Config { n_layer: layers.len(), d_model: d, d_ff, n_head: nh, n_kv: nkv, head_dim: hd, rope_theta: 1e6, eps: 1e-6, vocab, ctx_max: 2048, yarn: None };
        (Qwen3 { cfg, embed, layers, out_norm, lm_head, dropped: None }, file)
    }

    /// --warp level 2 (G18): a packing with G10's rows holds the head's sketch, and decode picks every
    /// token through it, the same tokens as the full head's argmax; asked for the logits, decode
    /// still reads the whole head. Without the rows there is no sketch.
    #[test]
    fn warp_two_decode_picks_each_token_through_the_head_sketch() {
        if !quant::Packed8::available() {
            return println!("SKIPPED — no AVX-VNNI for the packing");
        }
        let mut rnd = xorshift(0x9e18_0002_5ce7_c400);
        let (net, file) = tiny_qwen3(&mut rnd, &[false, false]);
        let plain = net.pack_for_cpu_within(&file, PACK_LIMIT).expect("a dense model packs");
        assert!(plain.sketch().is_none(), "no sketch below level 2");
        let packs = net.pack_for_cpu_with_rows(&file, PACK_LIMIT).expect("a dense model packs");
        let sk = packs.sketch().expect("a sketch with the rows");
        let (mut a, mut b) = (net.session(64, KvType::F32), net.session(64, KvType::F32));
        let (mut ta, mut tb) = (3u32, 3u32);
        for i in 0..24 {
            ta = net.next_token_packed(&file, None, &mut a, ta, Some(&plain)).unwrap();
            tb = net.next_token_packed(&file, None, &mut b, tb, Some(&packs)).unwrap();
            assert_eq!(tb, ta, "token {i}");
        }
        assert_eq!(sk.stats().0, 24, "every token picked through the sketch");
        let mut logits = Vec::new();
        net.next_token_logits(&file, None, &mut b, tb, Some(&packs), Some(&mut logits)).unwrap();
        assert_eq!((logits.len(), sk.stats().0), (net.cfg.vocab, 24), "logits asked for: the whole head, not the sketch");
    }

    /// G18 is held on the CPU: a level-2 run's packing holds G10's rows but no head sketch, so decode
    /// reads the full head (the sketch's scalar sweep cost the 0.6B 28% of its CPU decode); asked for
    /// (LEMUR_WARP_G18=1), the packing holds it again.
    #[test]
    fn a_warp_two_run_holds_the_head_sketch_unless_asked_for() {
        if !quant::Packed8::available() {
            return println!("SKIPPED — no AVX-VNNI for the packing");
        }
        let mut rnd = xorshift(0x9e18_0002_401d_0ff0);
        let (net, file) = tiny_qwen3(&mut rnd, &[false, false]);
        let held = net.pack_for_cpu_at_warp_g18(&file, None, 2, false, &mut |_, _| {}).expect("a dense model packs");
        assert!(held.has_rows() && held.sketch().is_none(), "level 2 keeps G10's rows and holds G18");
        let asked = net.pack_for_cpu_at_warp_g18(&file, None, 2, true, &mut |_, _| {}).expect("a dense model packs");
        assert!(asked.has_rows() && asked.sketch().is_some(), "asked for, G18 is back");
        assert!(!warp_g18(|_| None) && warp_g18(|k| (k == "LEMUR_WARP_G18").then(|| "1".into())) && !warp_g18(|_| Some("0".into())));
    }

    /// --warp level 2 (G10): with rows in the packing, a prompt chunk's every packed matrix is G10's
    /// tile, column for column and to the bit, at a width that leaves a part-filled last eight; the
    /// rows are made only when asked for and only within the limit; and a whole prompt reads them.
    #[test]
    fn warp_two_reads_every_packed_matrix_through_the_row_tile() {
        if !quant::Packed8::available() {
            return println!("SKIPPED — no AVX-VNNI for the packing or the tile");
        }
        let mut rnd = xorshift(0x9e10_0002_0a7b_5eed);
        let (net, file) = tiny_qwen3(&mut rnd, &[false, false]);
        let plain = net.pack_for_cpu_within(&file, PACK_LIMIT).expect("a dense model packs");
        assert!(!plain.has_rows(), "no rows unless asked for");
        let packs = net.pack_for_cpu_with_rows(&file, PACK_LIMIT).expect("a dense model packs");
        assert!(packs.has_rows(), "rows when asked for, within the limit");
        assert!(!net.pack_for_cpu_with_rows(&file, packs.bytes() - 1).expect("the packing alone fits").has_rows(), "rows past the limit are not made");
        let b = 37;
        let l = &net.layers[1];
        let Ffn::Dense { gate, up, down } = &l.ffn else { unreachable!("dense") };
        for m in [l.q, l.k, l.v, l.o, *gate, *up, *down] {
            let x: Vec<f32> = (0..b * m.cols).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect();
            let mut got = vec![0.0f32; b * m.rows];
            matmul_group_on(&file, &mut [(m, &x[..], &mut got[..])], b, true, Some(&packs), None);
            let (rq, tq) = (quant::RowQ8x8::of(&file[m.offset..m.offset + m.bytes()], m.rows, m.cols), quant::TokQ8::of(&x, m.cols));
            assert_eq!(rq.groups() * 8, m.rows, "every row in a group");
            let mut e = [0.0f32; 64];
            for g in 0..rq.groups() {
                for c0 in (0..b).step_by(8) {
                    rq.dot(g, &tq, c0, &mut e);
                    for c in 0..8.min(b - c0) {
                        for i in 0..8 {
                            let (want, have) = (e[c * 8 + i], got[(c0 + c) * m.rows + g * 8 + i]);
                            assert!(want.to_bits() == have.to_bits(), "{}x{}: row {} column {}: {have} from the prompt, {want} from the tile", m.rows, m.cols, g * 8 + i, c0 + c);
                        }
                    }
                }
            }
        }
        // A whole 37-token prompt reads them: its logits leave the packing's.
        let tokens: Vec<u32> = (0..b).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let read = |p: &CpuPacks| {
            let mut s = net.session(64, KvType::F32);
            net.prefill_packed(&file, &mut s, &tokens, 64, Some(p)).unwrap()
        };
        let (a, r) = (read(&plain), read(&packs));
        assert!(r.iter().all(|v| v.is_finite()), "the rows' logits are finite");
        assert!(a.iter().zip(&r).any(|(x, y)| x.to_bits() != y.to_bits()), "a prompt with rows reads them, not the packing");
    }

    /// The largest |a - b| over the largest |b|: how far a chunked read lands from a token at a time.
    pub(crate) fn rel_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let top = b.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let diff = a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        if top == 0.0 { diff } else { diff / top }
    }

    /// How far a tiled-GEMM chunk may land from a token at a time, as a share of the largest value:
    /// with an f32 cache measured at 1.4e-6, with an f16 one 4.2e-4, under one f16 step (2^-10)
    /// of the largest value, as a cache value rounded the other way lands.
    const CHUNK_TOL: f32 = 1e-5;
    const CHUNK_TOL_F16: f32 = 1.0 / 1024.0;
    /// The same when the chunk rounds its activations to int8 (a card with mma over s8): on this random
    /// tiny model, far rougher than a trained one, measured 4.8e-2 with an f32 cache and 7.4e-2 with an
    /// f16 one, held to 1.5 times that. The real guard for int8 is the story-level check that a
    /// prompt read keeps the token-at-a-time text.
    const CHUNK_TOL_INT8: f32 = 0.072;
    /// A model with experts in f32 chunks: its experts sum in another order again, measured 3.2e-5,
    /// held to 1.5 times that. Int8 there measured 0.56.
    pub(crate) const CHUNK_TOL_EXPERTS: f32 = 4.8e-5;
    const CHUNK_TOL_INT8_F16: f32 = 0.11;

    fn xorshift(mut seed: u64) -> impl FnMut() -> u64 {
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        }
    }

    /// The card filled until `room` bytes are left, freed when dropped. Every byte the card hands
    /// out is taken, in pieces down to 1 MiB; the smallest are given back until `room` is, and the
    /// excess taken back. A card that drives a display reports bytes free that it will not hand out,
    /// so one allocation of (reported free - room) fails there: the room is counted in what was
    /// given back, never in what the driver reports.
    struct Ballast(Vec<cudarc::driver::sys::CUdeviceptr>);

    impl Ballast {
        fn leaving(room: usize) -> Ballast {
            let (mut held, mut piece) = (Vec::new(), cudarc::driver::result::mem_get_info().unwrap().0);
            while piece >= 1 << 20 {
                // SAFETY: freed on drop; nothing reads it.
                match unsafe { cudarc::driver::result::malloc_sync(piece) } {
                    Ok(p) => held.push((p, piece)),
                    Err(_) => piece /= 2,
                }
            }
            let mut given = 0;
            while given < room {
                let (p, n) = held.pop().expect("the ballast holds the room it leaves");
                // SAFETY: allocated above, and nothing reads it.
                unsafe { cudarc::driver::result::free_sync(p) }.unwrap();
                given += n;
            }
            let mut ballast = Ballast(held.into_iter().map(|(p, _)| p).collect());
            if given > room {
                // SAFETY: freed on drop; nothing reads it.
                let trim = unsafe { cudarc::driver::result::malloc_sync(given - room) };
                ballast.0.push(trim.unwrap_or_else(|why| panic!("taking back {} bytes of the room given: {why}", given - room)));
            }
            ballast
        }
    }

    impl Drop for Ballast {
        fn drop(&mut self) {
            for &p in &self.0 {
                // SAFETY: allocated in `leaving`, and nothing queued reads it once it is dropped.
                let _ = unsafe { cudarc::driver::result::free_sync(p) };
            }
        }
    }

    #[test]
    fn a_prompt_fed_to_the_card_in_chunks_leaves_the_token_logits_and_cache_of_one_token_at_a_time() {
        let _card = crate::gpu::card_alone();
        let mut rnd = xorshift(0x5eed_9a11_c0de_f00d);
        let (net, file) = tiny_qwen3(&mut rnd, &[false, false, false]);
        let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g,
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        assert!(gpu.can_prefill(), "a dense Q8_0 model wholly in VRAM");
        let tokens: Vec<u32> = (0..1100).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        // One token at a time, through the captured forward every decode step runs.
        gpu.begin(1152).unwrap();
        let mut one = net.session(1152, KvType::F32);
        let mut want = 0;
        for &t in &tokens {
            want = net.next_token(&file, Some(&gpu), &mut one, t).unwrap();
        }
        let (logits, kc, vc) = gpu.on_card(tokens.len()).unwrap();
        // Below GEMM_MIN a chunk runs decode's per-row sums and must match it to the bit; from it on,
        // the tiled GEMM sums in another order: the same token, and every value within CHUNK_TOL.
        for chunk in [1, 5, 16, 64] {
            gpu.begin(1152).unwrap();
            let mut s = net.session(1152, KvType::F32);
            let got = net.prefill_gpu(&file, &gpu, &mut s, &tokens, chunk).unwrap();
            let (l2, k2, v2) = gpu.on_card(tokens.len()).unwrap();
            assert_eq!((got, s.pos), (want, one.pos), "chunks of {chunk}: the next token and position");
            let mut worst = rel_err(&l2, &logits);
            for li in 0..kc.len() {
                worst = worst.max(rel_err(&k2[li], &kc[li])).max(rel_err(&v2[li], &vc[li]));
            }
            println!("chunks of {chunk}: largest difference from one token at a time {worst:.3e} of the largest value");
            if chunk < crate::gpu::GEMM_MIN {
                assert!(bits(&l2) == bits(&logits), "chunks of {chunk}: the last logits differ from one token at a time");
                for li in 0..kc.len() {
                    assert!(bits(&k2[li]) == bits(&kc[li]), "chunks of {chunk}: layer {li}'s keys differ from one token at a time");
                    assert!(bits(&v2[li]) == bits(&vc[li]), "chunks of {chunk}: layer {li}'s values differ from one token at a time");
                }
            } else {
                let tol = if gpu.int8_prompt() { CHUNK_TOL_INT8 } else { CHUNK_TOL };
                assert!(worst <= tol, "chunks of {chunk}: logits or cache {worst:.3e} away from one token at a time");
            }
        }
    }

    #[test]
    fn a_model_with_experts_reads_a_prompt_on_the_card_without_rounding_it_to_int8() {
        let _card = crate::gpu::card_shared();
        // Rounding the 30B's activations to int8 moved its text at ~4k tokens where main's f32 chunks
        // did not, so a model with experts keeps the f32 GEMM: chunks of 64 within CHUNK_TOL_EXPERTS.
        let mut rnd = xorshift(0x0e9e_47a5_c0de_beef);
        let (net, file) = tiny_qwen3(&mut rnd, &[true, false, true]);
        let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g,
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        assert!(gpu.can_prefill(), "a Q8_0 model with experts wholly in VRAM");
        let tokens: Vec<u32> = (0..300).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        gpu.begin(384).unwrap();
        let mut one = net.session(384, KvType::F32);
        let mut want = 0;
        for &t in &tokens {
            want = net.next_token(&file, Some(&gpu), &mut one, t).unwrap();
        }
        let (logits, kc, vc) = gpu.on_card(tokens.len()).unwrap();
        gpu.begin(384).unwrap();
        let mut s = net.session(384, KvType::F32);
        let got = net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
        let (l2, k2, v2) = gpu.on_card(tokens.len()).unwrap();
        assert_eq!((got, s.pos), (want, one.pos), "the next token and position");
        let mut worst = rel_err(&l2, &logits);
        for li in 0..kc.len() {
            worst = worst.max(rel_err(&k2[li], &kc[li])).max(rel_err(&v2[li], &vc[li]));
        }
        println!("experts, chunks of 64: largest difference from one token at a time {worst:.3e} of the largest value");
        assert!(worst <= CHUNK_TOL_EXPERTS, "experts, chunks of 64: logits or cache {worst:.3e} away from one token at a time");
    }

    #[test]
    fn a_model_with_experts_reads_a_prompt_in_small_chunks_to_the_bits_of_one_token_at_a_time() {
        let _card = crate::gpu::card_shared();
        // Below GEMM_MIN rows every matrix runs column by column, as decode's do: a chunked prompt and
        // one read a token at a time (decode's path) then differ only if a row's experts are summed in
        // another order. Each sums its experts in the router's order. Decode here runs every expert
        // on the CPU (nothing is cached for it) and the prompt on the card; the CPU repeats the card's
        // arithmetic only for columns in 128s, as a real model's are, so the matrices are 128 and 256
        // wide: at 64 and 96 the CPU's own arithmetic differs from the card's by ~3e-7.
        let mut rnd = xorshift(0x5107_0de5_c0de_cafe);
        let (net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 4, 128, 256);
        let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g,
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        assert!(gpu.can_prefill(), "a Q8_0 model whose prompt runs on the card");
        let tokens: Vec<u32> = (0..40).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        gpu.begin(64).unwrap();
        let mut one = net.session(64, KvType::F32);
        let mut want = 0;
        for &t in &tokens {
            want = net.next_token(&file, Some(&gpu), &mut one, t).unwrap();
        }
        let (logits, kc, vc) = gpu.on_card(tokens.len()).unwrap();
        gpu.begin(64).unwrap();
        let mut s = net.session(64, KvType::F32);
        let got = net.prefill_gpu(&file, &gpu, &mut s, &tokens, 5).unwrap();
        let (l2, k2, v2) = gpu.on_card(tokens.len()).unwrap();
        assert_eq!((got, s.pos), (want, one.pos), "the next token and position");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for li in 0..kc.len() {
            let at = kc[li].iter().zip(&k2[li]).position(|(a, b)| a.to_bits() != b.to_bits());
            assert!(at.is_none(), "chunks of 5: layer {li}'s keys differ from one token at a time from value {at:?} (position {:?}), by {:.3e}", at.map(|i| i / (net.cfg.n_kv * net.cfg.head_dim)), rel_err(&k2[li], &kc[li]));
            assert!(bits(&v2[li]) == bits(&vc[li]), "chunks of 5: layer {li}'s values differ from one token at a time, by {:.3e}", rel_err(&v2[li], &vc[li]));
        }
        assert!(bits(&l2) == bits(&logits), "chunks of 5: the logits differ from one token at a time, by {:.3e}", rel_err(&l2, &logits));
    }

    #[test]
    fn a_prompt_read_a_token_at_a_time_leaves_its_experts_on_the_card_as_a_chunked_one_does() {
        let _card = crate::gpu::card_shared();
        // `--prompt-chunk 1`: Model reads the prompt through decode's step, a token at a time. Its
        // misses are still a prompt's, so they go to the card as a chunked prompt's do; were they
        // priced as decode's (FILL_PRICE over the positions left), a short run would copy none, and
        // every expert decode then chooses would run on the CPU. 64 experts, two chosen, 96
        // positions: decode's price never pays here, so only the prompt's rule can fill the cache.
        let mut rnd = xorshift(0x7a3b_c01d_cac4_e001);
        let (net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 64, 128, 128);
        let tokens: Vec<u32> = (0..40).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        // (experts held after the prompt, decode's choices of a held expert) after the prompt read
        // `chunked` or a token at a time, then 16 tokens decoded.
        let run = |chunked: bool| {
            let gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).ok()?;
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            gpu.begin(96).unwrap();
            let mut s = net.session(96, KvType::F32);
            gpu.prompt_begins(tokens.len());
            let mut next = if chunked {
                net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap()
            } else {
                let mut t = 0;
                for &x in &tokens {
                    t = net.next_token(&file, Some(&gpu), &mut s, x).unwrap();
                }
                t
            };
            gpu.prompt_done(tokens.len(), false);
            let held = gpu.expert_stats().held;
            for _ in 0..16 {
                next = net.next_token(&file, Some(&gpu), &mut s, next).unwrap();
            }
            let d = gpu.decode_expert_stats().expect("the prompt is done");
            println!("{}: {held} experts held after the prompt; decode {} chosen, {} in VRAM, {} on the CPU", if chunked { "chunked" } else { "a token at a time" }, d.chosen, d.in_vram, d.on_cpu);
            Some((held, d.in_vram))
        };
        let Some((held_c, _)) = run(true) else { return println!("SKIPPED — no GPU to place the model on") };
        let (held_t, in_vram_t) = run(false).unwrap();
        assert!(held_c > 0, "a chunked prompt leaves its experts on the card");
        // The chunked prompt runs some few-row experts on the CPU instead (`cpu_runs`); a token at a
        // time copies every one it chooses.
        assert!(held_t >= held_c, "a prompt read a token at a time leaves {held_t} experts on the card, a chunked one {held_c}");
        assert!(in_vram_t > 0, "decode after a prompt read a token at a time finds no expert on the card");
    }

    #[test]
    fn a_decode_layer_whose_experts_run_on_the_cpu_waits_for_the_card_twice_and_uploads_twice_and_keeps_its_bits() {
        let _card = crate::gpu::card_shared();
        // BS-03: at 121k on the 30B a decode token spends ~13 ms with the card idle between layers,
        // the host waiting on readbacks and making small uploads. A MoE layer whose experts the CPU
        // runs needs two waits — the choices with h, and swiglu's activations — and two uploads —
        // gate and up, and the experts' outputs — however many experts the CPU ran. The logits are
        // the bits the card gives running every expert itself.
        let mut rnd = xorshift(0x0b53_0003_0002_0001);
        let (net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 64, 128, 128);
        let moe_layers = 2u64;
        let tokens: Vec<u32> = (0..40).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        const DECODED: usize = 16;
        let run = |vram: u64| {
            let gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).ok()?;
            gpu.cache_experts(vram, None).unwrap();
            gpu.begin(96).unwrap();
            let mut s = net.session(96, KvType::F32);
            let mut next = net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
            gpu.prompt_done(tokens.len(), false);
            let mut out = Vec::new();
            for _ in 0..DECODED {
                next = net.next_token(&file, Some(&gpu), &mut s, next).unwrap();
                out.push(next);
            }
            let (l, _, _) = gpu.on_card(tokens.len() + DECODED).unwrap();
            let d = gpu.decode_expert_stats().expect("the prompt is done");
            println!("vram {vram}: decode {} chosen, {} on the CPU; {} waits, {} uploads", d.chosen, d.on_cpu, d.host_waits, d.host_uploads);
            Some((out, l.iter().map(|x| x.to_bits()).collect::<Vec<u32>>(), d))
        };
        let Some((card_out, card_bits, _)) = run(u64::MAX / 2) else { return println!("SKIPPED — no GPU to place the model on") };
        let (cpu_out, cpu_bits, d) = run(0).unwrap();
        assert!(d.on_cpu >= d.chosen / 2, "only {} of {} decode choices ran on the CPU, so its round trip is not under test", d.on_cpu, d.chosen);
        let steps = DECODED as u64 * moe_layers;
        assert!(d.host_waits <= 2 * steps, "{} waits for the card over {steps} MoE layer steps: more than two a layer", d.host_waits);
        assert!(d.host_uploads <= 2 * steps, "{} uploads over {steps} MoE layer steps: more than two a layer", d.host_uploads);
        assert_eq!(cpu_out, card_out, "the decoded tokens differ when decode's experts run on the CPU");
        assert!(cpu_bits == card_bits, "the last logits differ when decode's experts run on the CPU");
    }

    #[test]
    fn a_short_prompt_reads_to_the_same_bits_whether_its_rarely_chosen_experts_run_on_the_cpu_or_the_card() {
        let _card = crate::gpu::card_shared();
        // 64 experts, two chosen a row, 128 rows: an expert few rows choose runs on the CPU once the
        // prompt says how long it is (prompt_begins), and on the card otherwise. The CPU repeats the
        // card's arithmetic, so the logits and the KV cache are the same bits both ways. Its matrices
        // are 128 wide: the CPU's copy of the card's order needs columns in 128s, as a real model's are.
        let mut rnd = xorshift(0x57a6_ed0c_0de0_0004);
        let (net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 64, 128, 128);
        let tokens: Vec<u32> = (0..128).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let mut runs = Vec::new();
        for cpu in [false, true] {
            let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                Ok(g) => g,
                Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
            };
            gpu.cache_experts(0, None).unwrap();
            gpu.begin(256).unwrap();
            if cpu {
                gpu.prompt_begins(tokens.len());
            }
            let mut s = net.session(256, KvType::F32);
            let got = net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
            let (l, k, v) = gpu.on_card(tokens.len()).unwrap();
            let st = gpu.expert_stats();
            println!("CPU experts {cpu}: {} of {} choices on the CPU, {} for a chunk", st.on_cpu, st.chosen, st.for_a_chunk);
            if cpu {
                assert!(st.on_cpu > 0, "no expert ran on the CPU, so the CPU's path is not under test");
            } else {
                assert_eq!(st.on_cpu, 0, "a prompt that did not say its length ran an expert on the CPU");
            }
            let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            runs.push((got, bits(&l), k.iter().map(|x| bits(x)).collect::<Vec<_>>(), v.iter().map(|x| bits(x)).collect::<Vec<_>>()));
        }
        assert_eq!(runs[1].0, runs[0].0, "the next token");
        assert!(runs[1].1 == runs[0].1, "the last logits differ when rarely chosen experts run on the CPU");
        assert!(runs[1].2 == runs[0].2 && runs[1].3 == runs[0].3, "the cache differs when rarely chosen experts run on the CPU");
    }

    #[test]
    fn a_prompt_read_as_a_wavefront_overlaps_the_cpus_experts_with_the_next_chunk_to_the_same_bits() {
        let _card = crate::gpu::card_shared();
        // BS-07: while the CPU runs one chunk's few-row experts, the card works on the next chunk's
        // earlier layers, whose keys and values the first chunk has already stored. Four chunks of 64,
        // some experts on the CPU (prompt_begins); the logits and the cache are the same bits read as
        // a wavefront or a chunk at a time, and the wavefront overlaps at least one CPU wait.
        let mut rnd = xorshift(0x57a6_ed0c_0de0_0007);
        let (net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 64, 128, 128);
        let tokens: Vec<u32> = (0..256).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let mut runs = Vec::new();
        for wave in [false, true] {
            let mut gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                Ok(g) => g,
                Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
            };
            gpu.set_wavefront(wave);
            gpu.cache_experts(0, None).unwrap();
            gpu.begin(384).unwrap();
            gpu.prompt_begins(tokens.len());
            let mut s = net.session(384, KvType::F32);
            let got = net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
            let (l, k, v) = gpu.on_card(tokens.len()).unwrap();
            let st = gpu.expert_stats();
            println!("wavefront {wave}: {} choices on the CPU, {} CPU waits overlapped", st.on_cpu, st.overlapped);
            assert!(st.on_cpu > 0, "no expert ran on the CPU, so there is nothing to overlap");
            if wave {
                assert!(st.overlapped > 0, "the wavefront overlapped no CPU wait with the next chunk's card work");
            } else {
                assert_eq!(st.overlapped, 0, "a chunk at a time overlapped a CPU wait");
            }
            let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            runs.push((got, bits(&l), k.iter().map(|x| bits(x)).collect::<Vec<_>>(), v.iter().map(|x| bits(x)).collect::<Vec<_>>()));
        }
        assert_eq!(runs[1].0, runs[0].0, "the next token");
        assert!(runs[1].1 == runs[0].1, "the last logits differ read as a wavefront");
        assert!(runs[1].2 == runs[0].2 && runs[1].3 == runs[0].3, "the cache differs read as a wavefront");
    }

    #[test]
    fn experts_whose_columns_are_not_in_128s_stay_on_the_card_when_the_prompt_says_its_length() {
        let _card = crate::gpu::card_shared();
        // The CPU's copy of the card's order reads columns 128 at a time. A model 64 wide with an FFN
        // 96 wide cannot use it, so prompt_begins puts none of its experts on the CPU, and the prompt
        // reads to the bits it reads to without it.
        let mut rnd = xorshift(0x57a6_ed0c_0de0_0005);
        let (net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 64, 64, 96);
        let tokens: Vec<u32> = (0..128).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let mut runs = Vec::new();
        for told in [false, true] {
            let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                Ok(g) => g,
                Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
            };
            gpu.cache_experts(0, None).unwrap();
            gpu.begin(256).unwrap();
            if told {
                gpu.prompt_begins(tokens.len());
            }
            let mut s = net.session(256, KvType::F32);
            let got = net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
            let (l, _, _) = gpu.on_card(tokens.len()).unwrap();
            let st = gpu.expert_stats();
            assert_eq!(st.on_cpu, 0, "told the prompt's length {told}: {} of {} choices ran on the CPU, which cannot read 64 or 96 columns", st.on_cpu, st.chosen);
            runs.push((got, l.iter().map(|x| x.to_bits()).collect::<Vec<u32>>()));
        }
        assert!(runs[1] == runs[0], "the next token or the last logits differ once the prompt says its length");
    }

    #[test]
    fn a_prompt_reads_to_the_same_bits_whether_its_experts_are_copied_in_to_stay_or_only_for_the_chunk() {
        let _card = crate::gpu::card_shared();
        // With no budget every expert reaches the card through a spare for its chunk; with room for all
        // of them each is admitted and its weights staged into the VRAM it was given; with room for
        // three, residents are evicted and replaced as the prompt goes. The same bits in all three, in
        // chunks of 64 and of 256, where each expert has rows enough to join a run of the GEMM.
        let mut rnd = xorshift(0x57a6_ed0c_0de0_0002);
        let (net, file) = tiny_qwen3(&mut rnd, &[true, false, true]);
        let tokens: Vec<u32> = (0..300).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let expert_bytes: u64 = net.moe_layers()[0].expert(0).iter().map(|m| m.bytes() as u64).sum();
        for chunk in [64, 256] {
        let mut runs = Vec::new();
        for budget in [0, u64::MAX / 2, 3 * expert_bytes] {
            let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                Ok(g) => g,
                Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
            };
            gpu.cache_experts(budget, None).unwrap();
            gpu.begin(384).unwrap();
            let mut s = net.session(384, KvType::F32);
            let got = net.prefill_gpu(&file, &gpu, &mut s, &tokens, chunk).unwrap();
            let (l, k, v) = gpu.on_card(tokens.len()).unwrap();
            let st = gpu.expert_stats();
            println!("chunks of {chunk}, budget {budget}: {} copied in, {} for a chunk, {} evicted", st.copied_in, st.for_a_chunk, st.evicted);
            if budget > 0 {
                assert!(st.copied_in > 0, "budget {budget}: no expert was admitted, so nothing was staged into VRAM it was given");
            }
            let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            runs.push((budget, got, bits(&l), k.iter().map(|x| bits(x)).collect::<Vec<_>>(), v.iter().map(|x| bits(x)).collect::<Vec<_>>()));
        }
        let (_, got0, l0, k0, v0) = &runs[0];
        for (budget, got, l, k, v) in &runs[1..] {
            assert_eq!(got, got0, "chunks of {chunk}, budget {budget}: the next token");
            assert!(l == l0, "chunks of {chunk}, budget {budget}: the last logits differ from copying every expert for its chunk");
            assert!(k == k0 && v == v0, "chunks of {chunk}, budget {budget}: the cache differs from copying every expert for its chunk");
        }
        }
    }

    #[test]
    fn a_prompt_that_copies_the_next_layers_guessed_experts_ahead_reads_to_the_same_bits() {
        let _card = crate::gpu::card_alone();
        // Three MoE layers in a row, so each of the first two guesses the next one's experts and
        // copies them ahead on the copy stream (G13); the only test where a MoE layer is followed by
        // another. With room for every expert the guesses are copied, with room for three some are
        // and residents are evicted under them, and with none nothing is: each reads the prompt and
        // decodes 16 tokens to the bits of copying every expert for its chunk (no budget, no
        // prefetch), in chunks of 64 and of 256. Told the prompt's length and not.
        let mut rnd = xorshift(0x57a6_ed0c_0de0_0013);
        let (net, file) = tiny_qwen3(&mut rnd, &[true, true, true]);
        let tokens: Vec<u32> = (0..300).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let expert_bytes: u64 = net.moe_layers()[0].expert(0).iter().map(|m| m.bytes() as u64).sum();
        for told in [false, true] {
            for chunk in [64, 256] {
                let mut runs = Vec::new();
                for budget in [0, u64::MAX / 2, 3 * expert_bytes] {
                    let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                        Ok(g) => g,
                        Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
                    };
                    gpu.cache_experts(budget, None).unwrap();
                    if told {
                        gpu.prompt_begins(tokens.len());
                    }
                    gpu.begin(384).unwrap();
                    let mut s = net.session(384, KvType::F32);
                    let got = net.prefill_gpu(&file, &gpu, &mut s, &tokens, chunk).unwrap();
                    let (l, k, v) = gpu.on_card(tokens.len()).unwrap();
                    let st = gpu.expert_stats();
                    gpu.prompt_done(tokens.len(), false);
                    let mut said = vec![got];
                    for _ in 0..16 {
                        let t = *said.last().unwrap();
                        said.push(net.next_token_logits(&file, Some(&gpu), &mut s, t, None, None).unwrap());
                    }
                    println!("told {told}, chunks of {chunk}, budget {budget}: {} prefetched, {} copied in, {} evicted", st.prefetched, st.copied_in, st.evicted);
                    match budget {
                        0 => assert_eq!(st.prefetched, 0, "no room, no prefetch"),
                        b if b > 3 * expert_bytes => assert!(st.prefetched > 0, "told {told}, chunks of {chunk}: room for every expert and nothing was prefetched"),
                        _ => {}
                    }
                    let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                    runs.push((budget, said, bits(&l), k.iter().map(|x| bits(x)).collect::<Vec<_>>(), v.iter().map(|x| bits(x)).collect::<Vec<_>>()));
                }
                let (_, said0, l0, k0, v0) = &runs[0];
                for (budget, said, l, k, v) in &runs[1..] {
                    assert_eq!(said, said0, "told {told}, chunks of {chunk}, budget {budget}: the tokens");
                    assert!(l == l0, "told {told}, chunks of {chunk}, budget {budget}: the prompt's last logits");
                    assert!(k == k0 && v == v0, "told {told}, chunks of {chunk}, budget {budget}: the KV cache");
                }
            }
        }
    }

    #[test]
    fn the_bytes_a_prompt_uploads_count_every_expert_it_copied_to_the_card_by_any_route() {
        let _card = crate::gpu::card_alone();
        // With room for every expert and none evicted, every expert the card holds after the prompt
        // was copied to it during the prompt: chosen, or copied ahead of its layer (G13's prefetch,
        // which the prompt's length turns on). So what the run reports uploading is what it holds,
        // and an upload route left uncounted shows as a shortfall.
        let mut rnd = xorshift(0x57a6_ed0c_0de0_0d1d);
        let (net, file) = tiny_qwen3(&mut rnd, &[true, true, true]);
        let tokens: Vec<u32> = (0..300).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g,
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        gpu.cache_experts(u64::MAX / 2, None).unwrap();
        gpu.prompt_begins(tokens.len());
        gpu.begin(384).unwrap();
        let mut s = net.session(384, KvType::F32);
        net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
        let st = gpu.expert_stats();
        assert!(st.prefetched > 0 && st.evicted == 0 && st.held > 0, "the case under test: copies ahead of their layer, nothing evicted: {st:?}");
        assert_eq!(
            (st.uploaded, st.uploaded_bytes),
            (st.held, st.held_bytes),
            "the run uploaded every expert it holds, by any route: {} prefetched, {} copied in ({} bytes)",
            st.prefetched,
            st.copied_in,
            st.copied_bytes
        );
    }

    #[test]
    fn a_placed_moe_model_has_its_staging_ring_pinned_before_any_prompt() {
        let _card = crate::gpu::card_alone();
        // Pinning host memory is slow (cuMemHostAlloc), so it belongs to loading, before READY, and
        // not to the first prompt's time to its first token.
        let mut rnd = xorshift(0x5ade_a4ea_d0f0_0001);
        let (net, file) = tiny_qwen3(&mut rnd, &[true, true, true]);
        let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g,
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        assert!(gpu.staging_ring_made(), "the staging ring is pinned at the first prompt, after READY");
    }

    #[test]
    fn a_moe_prompt_read_as_a_wavefront_with_a_routing_guess_finishes() {
        let _card = crate::gpu::card_alone();
        // Two chunks in flight, each guessing the next layer's routing into pinned memory while the
        // expert cache admits its own layer's choices: neither may wait on what the other holds.
        // Run on a thread of its own, so a deadlock fails here instead of hanging the suite.
        let mut rnd = xorshift(0x5ade_a4ea_d0f0_0003);
        let (net, file) = tiny_qwen3(&mut rnd, &[true, true, true]);
        let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g,
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let expert_bytes: u64 = net.moe_layers().iter().map(|m| m.experts as u64 * m.expert(0).iter().map(|w| w.bytes() as u64).sum::<u64>()).sum();
        gpu.cache_experts(expert_bytes, None).unwrap();
        gpu.begin(1024).unwrap();
        let prompts: Vec<Vec<u32>> = (0..6).map(|_| (0..512).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect()).collect();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for tokens in &prompts {
                let mut s = net.session(1024, KvType::F32);
                gpu.prompt_begins(tokens.len());
                net.prefill_gpu(&file, &gpu, &mut s, tokens, 64).unwrap();
                gpu.prompt_done(tokens.len(), false);
            }
            let _ = tx.send(gpu.expert_stats());
        });
        let st = rx.recv_timeout(std::time::Duration::from_secs(60)).expect("six prompts of eight wavefront chunks did not finish in 60 s: a deadlock");
        assert!(st.prefetched > 0, "no expert was copied ahead on the guess, so the guess is not under test: {st:?}");
    }

    #[test]
    fn a_placed_moe_model_pins_its_routing_guess_while_loading_and_keeps_it_across_prompts() {
        let _card = crate::gpu::card_alone();
        // The host memory each chunk's guess at the next layer's routing comes down into is pinned
        // once, with the staging ring, and every prompt reuses it.
        let mut rnd = xorshift(0x5ade_a4ea_d0f0_0002);
        let (net, file) = tiny_qwen3(&mut rnd, &[true, true, true]);
        let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g,
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let at_load = gpu.guess_pinned();
        assert_eq!(at_load.len(), 2, "the routing guess is pinned inside the first prompt, after READY, not once a chunk in flight while loading");
        // Room for every expert: a copy ahead is admitted only into room the cache has free, and
        // never evicts, so a cache the current layer's choices fill admits none.
        let expert_bytes: u64 = net.moe_layers().iter().map(|m| m.experts as u64 * m.expert(0).iter().map(|w| w.bytes() as u64).sum::<u64>()).sum();
        gpu.cache_experts(expert_bytes, None).unwrap();
        gpu.begin(384).unwrap();
        for prompt in 0..2 {
            let tokens: Vec<u32> = (0..200).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
            let mut s = net.session(384, KvType::F32);
            net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
            gpu.prompt_done(tokens.len(), false);
            assert_eq!(gpu.guess_pinned(), at_load, "prompt {prompt} pinned a routing guess of its own");
        }
        let st = gpu.expert_stats();
        assert!(st.prefetched > 0, "no expert was copied ahead on the guess, so the guess is not under test: {st:?}");
    }

    #[test]
    fn experts_copied_from_the_pinned_arena_read_the_prompt_to_the_same_bits_as_experts_repacked_as_they_go() {
        let _card = crate::gpu::card_alone();
        // With no budget every expert is copied for its chunk, with room for three residents are
        // admitted and evicted, in the prompt and in the 64 tokens decoded after it: each from the
        // arena built at load, and each repacked as it goes without one. The same bits and the
        // same tokens both ways, in chunks of 64 and of 256.
        let mut rnd = xorshift(0x57a6_ed0c_0de0_0003);
        let (net, file) = tiny_qwen3(&mut rnd, &[true, false, true]);
        let tokens: Vec<u32> = (0..300).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let expert_bytes: u64 = net.moe_layers()[0].expert(0).iter().map(|m| m.bytes() as u64).sum();
        for chunk in [64, 256] {
            for budget in [0, 3 * expert_bytes] {
                let mut runs = Vec::new();
                for pinned in [false, true] {
                    let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                        Ok(g) => g,
                        Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
                    };
                    if pinned {
                        let want: usize = net.moe_layers().iter().map(|m| m.gate.bytes() + m.up.bytes() + m.down.bytes()).sum();
                        assert_eq!(gpu.pin_experts(&file, &net).unwrap(), want as u64, "the arena holds every expert of the card's layers");
                    }
                    gpu.cache_experts(budget, None).unwrap();
                    gpu.begin(384).unwrap();
                    let mut s = net.session(384, KvType::F32);
                    let got = net.prefill_gpu(&file, &gpu, &mut s, &tokens, chunk).unwrap();
                    let (l, k, v) = gpu.on_card(tokens.len()).unwrap();
                    gpu.prompt_done(tokens.len(), false);
                    // Room for every expert from here: decode copies in the ones it keeps choosing.
                    gpu.cache_experts(u64::MAX / 2, None).unwrap();
                    let mut said = vec![got];
                    for _ in 0..64 {
                        let t = *said.last().unwrap();
                        said.push(net.next_token_logits(&file, Some(&gpu), &mut s, t, None, None).unwrap());
                    }
                    let st = gpu.expert_stats();
                    let dec = gpu.decode_expert_stats().unwrap();
                    println!(
                        "chunks of {chunk}, budget {budget}, arena {pinned}: {} of {} matrices from the arena, {} copied in, {} of them in decode",
                        st.from_arena, st.mats_copied, st.copied_in, dec.copied_in
                    );
                    assert!(st.mats_copied > 0, "chunks of {chunk}, budget {budget}: the prompt copied no expert, so the arena is not under test");
                    if pinned {
                        assert_eq!(st.from_arena, st.mats_copied, "chunks of {chunk}, budget {budget}: every expert copy comes from the arena");
                    } else {
                        assert_eq!(st.from_arena, 0, "no arena, nothing from it");
                    }
                    let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                    assert!(dec.copied_in > 0, "chunks of {chunk}, budget {budget}: decode copied no expert in, so its uploads are not under test");
                    runs.push((said, bits(&l), k.iter().map(|x| bits(x)).collect::<Vec<_>>(), v.iter().map(|x| bits(x)).collect::<Vec<_>>()));
                }
                assert_eq!(runs[1].0, runs[0].0, "chunks of {chunk}, budget {budget}: the tokens after the prompt");
                assert!(runs[1].1 == runs[0].1, "chunks of {chunk}, budget {budget}: the last logits differ from repacking as they go");
                assert!(runs[1].2 == runs[0].2 && runs[1].3 == runs[0].3, "chunks of {chunk}, budget {budget}: the cache differs from repacking as they go");
            }
        }
    }

    /// A record's bytes, and its gate, up and down within them.
    type Q4Record = (Vec<u8>, [std::ops::Range<usize>; 3]);

    /// 4-bit expert records for `net`'s MoE layers, as a `.warp` sidecar holds them, kept in memory.
    struct Q4Records(std::collections::HashMap<(usize, usize), Q4Record>);
    impl crate::gpu::Q4Source for Q4Records {
        fn expert_q4(&self, layer: usize, expert: usize) -> Option<(&[u8], [std::ops::Range<usize>; 3])> {
            self.0.get(&(layer, expert)).map(|(b, r)| (b.as_slice(), r.clone()))
        }
    }

    /// Random Q4_0 records for every expert of `net`'s MoE layers, and a copy of `file` holding the
    /// same weights widened to Q8_0 (q - 8, the same scale) where the GGUF keeps its experts.
    fn q4_records(net: &Qwen3, file: &[u8], rnd: &mut impl FnMut() -> u64) -> (std::sync::Arc<dyn crate::gpu::Q4Source>, Vec<u8>) {
        let mut q4_blocks = |n: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|_| {
                    let d = f16::from_f32((rnd() % 100) as f32 * 2e-3 + 1e-3).to_le_bytes();
                    d.into_iter().chain((0..16).map(|_| rnd() as u8)).collect::<Vec<u8>>()
                })
                .collect()
        };
        let widen = |raw: &[u8]| -> Vec<u8> {
            raw.chunks_exact(18)
                .flat_map(|blk| {
                    let q = &blk[2..];
                    let w = (0..32).map(|i| ((if i < 16 { q[i] & 15 } else { q[i - 16] >> 4 }) as i8 - 8) as u8);
                    blk[..2].iter().copied().chain(w).collect::<Vec<u8>>()
                })
                .collect()
        };
        let mut recs = std::collections::HashMap::new();
        let mut widened = file.to_vec();
        for (li, l) in net.layers.iter().enumerate() {
            let Ffn::Moe(m) = &l.ffn else { continue };
            for ex in 0..m.experts {
                let mut rec = Vec::new();
                let mut ranges = Vec::new();
                for mat in m.expert(ex) {
                    let blocks = q4_blocks(mat.rows * mat.cols / 32);
                    let w8 = widen(&blocks);
                    assert_eq!(w8.len(), mat.bytes(), "a widened matrix is its Q8_0 tensor's size");
                    widened[mat.offset..mat.offset + mat.bytes()].copy_from_slice(&w8);
                    ranges.push(rec.len()..rec.len() + blocks.len());
                    rec.extend(blocks);
                }
                recs.insert((li, ex), (rec, ranges.try_into().unwrap()));
            }
        }
        (std::sync::Arc::new(Q4Records(recs)), widened)
    }

    #[test]
    fn four_bit_experts_streamed_from_their_records_give_the_bits_of_the_same_weights_widened_to_q8_0() {
        let _card = crate::gpu::card_alone();
        // Every expert of the tiny model gets random Q4_0 weights in a record. A second file holds the
        // same weights widened to Q8_0 (q - 8, the same scale) where the GGUF keeps its experts. The
        // 4-bit gear on the ORIGINAL file — whose experts are other weights entirely — must read the
        // prompt, fill the cache and decode to the bits of the widened file run the default way: so it
        // multiplies the records, not the GGUF, and every 4-bit kernel matches its twin. In chunks of
        // 64 and of 256, exact and under warp's int8 prompt where the card has it.
        let mut rnd = xorshift(0x57a6_ed0c_0de0_0005);
        let (net, file) = tiny_qwen3(&mut rnd, &[true, false, true]);
        let tokens: Vec<u32> = (0..300).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let (src, widened) = q4_records(&net, &file, &mut rnd);
        for warp in [false, true] {
            for chunk in [64, 256] {
                let mut runs = Vec::new();
                for q4 in [false, true] {
                    let f = if q4 { &file } else { &widened };
                    let mut gpu = match Gpu::place(f, &net, net.cfg.n_layer, true) {
                        Ok(g) => g,
                        Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
                    };
                    if warp && !gpu.warp(1).unwrap() {
                        println!("warp SKIPPED — the card has no int8 prompt");
                        break;
                    }
                    gpu.cache_experts(u64::MAX / 2, None).unwrap();
                    if q4 {
                        let want: u64 = net.moe_layers().iter().map(|m| (m.gate.rows * m.gate.cols + m.up.rows * m.up.cols + m.down.rows * m.down.cols) as u64 / 32 * 18).sum();
                        assert_eq!(gpu.experts_q4(&net, src.clone()).unwrap(), want, "the 4-bit gear counts every record");
                    }
                    gpu.begin(384).unwrap();
                    let mut s = net.session(384, KvType::F32);
                    let got = net.prefill_gpu(f, &gpu, &mut s, &tokens, chunk).unwrap();
                    let (l, k, v) = gpu.on_card(tokens.len()).unwrap();
                    gpu.prompt_done(tokens.len(), false);
                    let mut said = vec![got];
                    for _ in 0..32 {
                        let t = *said.last().unwrap();
                        said.push(net.next_token_logits(f, Some(&gpu), &mut s, t, None, None).unwrap());
                    }
                    let st = gpu.expert_stats();
                    println!("warp {warp}, chunks of {chunk}, 4-bit {q4}: {} chosen, {} copied in, {} for a chunk, {} on the CPU, {} evicted", st.chosen, st.copied_in, st.for_a_chunk, st.on_cpu, st.evicted);
                    if q4 {
                        assert!(st.copied_in > 0, "the 4-bit gear streamed no expert");
                        assert_eq!((st.for_a_chunk, st.on_cpu, st.evicted), (0, 0, 0), "every 4-bit expert is streamed once and kept");
                        assert_eq!(st.copied_in + st.in_vram, st.chosen, "every choice is a stream-in or a resident");
                    }
                    let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                    runs.push((said, bits(&l), k.iter().map(|x| bits(x)).collect::<Vec<_>>(), v.iter().map(|x| bits(x)).collect::<Vec<_>>()));
                }
                if runs.len() < 2 {
                    continue;
                }
                assert_eq!(runs[1].0, runs[0].0, "warp {warp}, chunks of {chunk}: the next token and the 32 decoded after it");
                assert!(runs[1].1 == runs[0].1, "warp {warp}, chunks of {chunk}: the prompt's last logits");
                assert!(runs[1].2 == runs[0].2 && runs[1].3 == runs[0].3, "warp {warp}, chunks of {chunk}: the KV cache");
            }
        }
    }

    #[test]
    fn a_prompt_without_room_for_every_4_bit_expert_runs_its_rarely_chosen_ones_on_the_cpu_as_q8_0_does() {
        let _card = crate::gpu::card_alone();
        // Level 5 on a card with room for only some of its 4-bit records, as the 30B's 121k prompt
        // leaves 6.6 GB of 15.5. An expert the card cannot keep is copied for its chunk, and again
        // for every chunk after: one few rows choose must run on the CPU instead, as the Q8_0 experts
        // of the same file with the same room do. The file holds the records' weights widened to
        // Q8_0, so the CPU's experts are the card's to the bit: the 4-bit run copies no more experts
        // than the Q8_0 run, and reads the prompt and decodes to its bits. 64 experts and matrices
        // 128 wide, so the CPU repeats the card's order.
        let mut rnd = xorshift(0x57a6_ed0c_0de0_0006);
        let (net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 64, 128, 128);
        let tokens: Vec<u32> = (0..256).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let (src, widened) = q4_records(&net, &file, &mut rnd);
        let q8_expert: usize = net.moe_layers()[0].expert(0).iter().map(|m| m.bytes()).sum();
        let budget = 12 * q8_expert as u64;
        let mut runs = Vec::new();
        for q4 in [false, true] {
            let gpu = match Gpu::place(&widened, &net, net.cfg.n_layer, true) {
                Ok(g) => g,
                Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
            };
            gpu.cache_experts(budget, None).unwrap();
            if q4 {
                gpu.experts_q4(&net, src.clone()).unwrap();
            }
            gpu.begin(384).unwrap();
            gpu.prompt_begins(tokens.len());
            let mut s = net.session(384, KvType::F32);
            let got = net.prefill_gpu(&widened, &gpu, &mut s, &tokens, 64).unwrap();
            let (l, k, v) = gpu.on_card(tokens.len()).unwrap();
            let p = gpu.expert_stats();
            gpu.prompt_done(tokens.len(), false);
            let mut said = vec![got];
            for _ in 0..8 {
                let t = *said.last().unwrap();
                said.push(net.next_token_logits(&widened, Some(&gpu), &mut s, t, None, None).unwrap());
            }
            println!("4-bit {q4}: the prompt's {} choices: {} in VRAM, {} copied in, {} for a chunk, {} on the CPU; {} matrices copied", p.chosen, p.in_vram, p.copied_in, p.for_a_chunk, p.on_cpu, p.mats_copied);
            let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            runs.push((said, bits(&l), k.iter().map(|x| bits(x)).collect::<Vec<_>>(), v.iter().map(|x| bits(x)).collect::<Vec<_>>(), p));
        }
        let (q8, q4) = (runs[0].4, runs[1].4);
        assert!(q8.on_cpu > 0, "no Q8_0 expert ran on the CPU, so the room is not short: {q8:?}");
        assert!(q4.mats_copied <= q8.mats_copied, "the 4-bit run copied {} matrices to the card for the prompt, the Q8_0 run with the same room {}: {q4:?}", q4.mats_copied, q8.mats_copied);
        assert_eq!(runs[1].0, runs[0].0, "the next token and the 8 decoded after it");
        assert!(runs[1].1 == runs[0].1, "the prompt's last logits");
        assert!(runs[1].2 == runs[0].2 && runs[1].3 == runs[0].3, "the KV cache");
    }

    #[test]
    fn experts_prefetched_before_the_prompt_reaches_their_layer_read_it_to_the_same_bits() {
        let _card = crate::gpu::card_shared();
        // Every expert prefetched up front: with room for all, the prompt finds each resident and waits
        // for its copy rather than making one; with room for three, the rest are refused and copied as
        // the prompt goes. The same bits as copying every expert for its chunk.
        let mut rnd = xorshift(0x9ef0_7c40_0de0_0003);
        let (net, file) = tiny_qwen3(&mut rnd, &[true, false, true]);
        let tokens: Vec<u32> = (0..300).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let expert_bytes: u64 = net.moe_layers()[0].expert(0).iter().map(|m| m.bytes() as u64).sum();
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let mut runs = Vec::new();
        for (budget, prefetch) in [(0, false), (u64::MAX / 2, true), (3 * expert_bytes, true)] {
            let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                Ok(g) => g,
                Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
            };
            gpu.cache_experts(budget, None).unwrap();
            for (li, l) in net.layers.iter().enumerate().filter(|_| prefetch) {
                if let Ffn::Moe(m) = &l.ffn {
                    for ex in 0..m.experts {
                        gpu.prefetch(&file, li, ex, m).unwrap();
                    }
                }
            }
            gpu.begin(384).unwrap();
            let mut s = net.session(384, KvType::F32);
            let got = net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
            let (l, k, v) = gpu.on_card(tokens.len()).unwrap();
            let st = gpu.expert_stats();
            println!("budget {budget}, prefetch {prefetch}: {} in VRAM, {} copied in, {} for a chunk", st.in_vram, st.copied_in, st.for_a_chunk);
            if budget == u64::MAX / 2 {
                assert!(st.copied_in == 0 && st.for_a_chunk == 0 && st.in_vram == st.chosen, "every expert prefetched was found resident: {st:?}");
            }
            runs.push((budget, got, bits(&l), k.iter().map(|x| bits(x)).collect::<Vec<_>>(), v.iter().map(|x| bits(x)).collect::<Vec<_>>()));
        }
        let (_, got0, l0, k0, v0) = &runs[0];
        for (budget, got, l, k, v) in &runs[1..] {
            assert_eq!(got, got0, "budget {budget}: the next token");
            assert!(l == l0, "budget {budget}: the last logits differ from copying every expert for its chunk");
            assert!(k == k0 && v == v0, "budget {budget}: the cache differs from copying every expert for its chunk");
        }
    }

    #[test]
    fn a_decoded_token_has_the_same_bits_whether_its_experts_run_on_the_cpu_or_the_card() {
        let _card = crate::gpu::card_alone();
        // Decode with no VRAM for experts runs every chosen expert on the CPU; with room for all of
        // them, each is copied to the card the first time it is chosen and runs there. Which experts
        // sit where must not reach the text: the logits of every step are the same bits both ways.
        // Matrices 128 wide, as a real model's are, so the CPU can repeat the card's order.
        let mut rnd = xorshift(0x57a6_ed0c_0de0_0005);
        let (net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 16, 128, 128);
        let tokens: Vec<u32> = (0..12).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let mut runs = Vec::new();
        for budget in [0, u64::MAX / 2] {
            let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                Ok(g) => g,
                Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
            };
            gpu.cache_experts(budget, None).unwrap();
            // A long run, so a copy repays itself (fill_pays) and every chosen expert is copied in.
            gpu.begin(4096).unwrap();
            let mut s = net.session(4096, KvType::F32);
            let mut steps = Vec::new();
            for &t in &tokens {
                let mut l = Vec::new();
                net.next_token_logits(&file, Some(&gpu), &mut s, t, None, Some(&mut l)).unwrap();
                steps.push(l.iter().map(|x| x.to_bits()).collect::<Vec<u32>>());
            }
            let st = gpu.expert_stats();
            println!("budget {budget}: {} of {} choices on the CPU, {} copied in", st.on_cpu, st.chosen, st.copied_in);
            if budget == 0 {
                assert!(st.on_cpu > 0, "no expert ran on the CPU, so the CPU's path is not under test");
            } else {
                assert_eq!(st.on_cpu, 0, "with room for every expert one still ran on the CPU");
            }
            runs.push(steps);
        }
        let first = runs[0].iter().zip(&runs[1]).position(|(a, b)| a != b);
        assert_eq!(first, None, "step {first:?}: the logits differ between experts on the CPU and on the card");
    }

    #[test]
    fn greedy_decode_with_prompt_lookup_drafts_says_what_one_token_at_a_time_says() {
        let _card = crate::gpu::card_alone();
        // A prompt that repeats, so lookup finds earlier n-grams and drafts what followed them; the
        // verify keeps only what decode picks. Dense and with experts (all on the CPU, and all on the
        // card): the same 48 tokens with lookup as without, and drafts were verified.
        for (shape, moe, budget) in [("dense", false, 0), ("experts on the CPU", true, 0), ("experts on the card", true, u64::MAX / 2)] {
            let mut rnd = xorshift(0x5bec_100c_0000_0021);
            let (net, file) = if moe { tiny_qwen3_shaped(&mut rnd, &[true, false, true], 16, 128, 128) } else { tiny_qwen3(&mut rnd, &[false, false, false]) };
            let motif: Vec<u32> = (0..7).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
            let prompt: Vec<u32> = motif.iter().cycle().take(40).copied().collect();
            let mut runs = Vec::new();
            for lookup in [false, true] {
                let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                    Ok(g) => g,
                    Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
                };
                if moe {
                    gpu.cache_experts(budget, None).unwrap();
                }
                if !gpu.can_prefill() {
                    return println!("SKIPPED — {shape}: the card cannot read a chunk");
                }
                gpu.begin(256).unwrap();
                let mut s = net.session(256, KvType::F32);
                let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
                let mut history = prompt.clone();
                let mut got = Vec::new();
                let mut by_lookup = |h: &[u32], max: usize| Ok(lookup_draft(h, max));
                let drafter: Option<&mut Drafter> = if lookup { Some(&mut by_lookup) } else { None };
                let spec = net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, drafter, |t| {
                    got.push(t);
                    got.len() < 48
                }).unwrap();
                println!("{shape}, lookup {lookup}: {spec:?}");
                if lookup {
                    assert!(spec.drafts > 0, "{shape}: lookup verified no draft");
                }
                runs.push(got);
            }
            assert_eq!(runs[1], runs[0], "{shape}: the tokens with lookup differ from without");
        }
    }

    #[test]
    fn greedy_decode_with_a_smaller_model_drafting_says_what_one_token_at_a_time_says() {
        let _card = crate::gpu::card_alone();
        // A model with experts, wholly on the card, decodes 48 tokens alone and then with a drafter:
        // itself (which decode keeps nearly all of), and a dense model with the same vocabulary (which
        // it keeps little of). The tokens are the same every time, and drafts were verified.
        let mut rnd = xorshift(0x5bec_d4af_0000_0021);
        let (net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 16, 128, 128);
        let (small, small_file) = tiny_qwen3(&mut rnd, &[false, false]);
        assert_eq!(small.cfg.vocab, net.cfg.vocab, "the drafter shares the vocabulary");
        let prompt: Vec<u32> = (0..20).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let mut runs = Vec::new();
        for who in ["alone", "itself", "a dense model"] {
            let place = |f: &[u8], n: &Qwen3| Gpu::place(f, n, n.cfg.n_layer, true);
            let gpu = match place(&file, &net) {
                Ok(g) => g,
                Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
            };
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            if !gpu.can_prefill() {
                return println!("SKIPPED — the card cannot read a chunk");
            }
            gpu.begin(128).unwrap();
            let mut s = net.session(128, KvType::F32);
            let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
            let (self_gpu, small_gpu) = (place(&file, &net).unwrap(), place(&small_file, &small).unwrap());
            self_gpu.cache_experts(u64::MAX / 2, None).unwrap();
            let mut drafter = match who {
                "itself" => Some(ModelDrafter::new(&net, &file, Some(&self_gpu), 128, KvType::F32).unwrap()),
                "a dense model" => Some(ModelDrafter::new(&small, &small_file, Some(&small_gpu), 128, KvType::F32).unwrap()),
                _ => None,
            };
            let mut by_model = |h: &[u32], max: usize| drafter.as_mut().unwrap().draft(h, max);
            let d: Option<&mut Drafter> = if who == "alone" { None } else { Some(&mut by_model) };
            let mut history = prompt.clone();
            let mut got = Vec::new();
            let spec = net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, d, |t| {
                got.push(t);
                got.len() < 48
            }).unwrap();
            println!("drafted by {who}: {spec:?}");
            match who {
                "itself" => assert!(spec.drafts > 0 && spec.accepted * 10 >= spec.drafted * 9, "drafted by itself, decode kept under 90%: {spec:?}"),
                "a dense model" => assert!(spec.drafts > 0, "a dense model drafted nothing: {spec:?}"),
                _ => {}
            }
            runs.push(got);
        }
        assert_eq!(runs[1], runs[0], "drafted by itself, the tokens differ from decoding alone");
        assert_eq!(runs[2], runs[0], "drafted by a dense model, the tokens differ from decoding alone");
    }

    #[test]
    fn decode_packs_each_tile_it_fills_and_decodes_to_the_same_bits() {
        let _card = crate::gpu::card_alone();
        // BS-14: a prompt one segment and 104 positions long leaves tile 65 open at 40 rows; 100
        // decoded tokens fill it and tile 66, which decode packs as each fills: two more tiles of
        // every layer's K and V. The tokens and the last logits are the f16 cache's bits.
        let mut rnd = xorshift(0x0b51_4000_0000_0f11);
        let (mut net, file) = tiny_qwen3_heads(&mut rnd, &[true, false, true], 4, 128, 256, 128);
        let segment = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g.kv_segment_positions().unwrap(),
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let prompt: Vec<u32> = (0..segment + 104).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let cap = (segment + 512).next_multiple_of(64);
        net.cfg.ctx_max = cap;
        let mut runs = Vec::new();
        for pack in [false, true] {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).unwrap();
            gpu.set_kv_pack(pack);
            gpu.set_stream_attn(false); // packing is read through attn_partial_hp only
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            gpu.begin_kv(cap, true).unwrap();
            let mut s = net.session(cap, KvType::F16);
            let mut history = prompt.clone();
            gpu.prompt_begins(prompt.len());
            let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
            gpu.prompt_done(prompt.len(), false);
            let at_prompt = gpu.kv_pack_stats();
            let mut tokens = Vec::new();
            net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, None, |t| {
                tokens.push(t);
                tokens.len() < 100
            })
            .unwrap();
            let after = gpu.kv_pack_stats();
            if pack {
                let per_tile = 2 * net.cfg.n_layer as u64 * net.cfg.n_kv as u64;
                assert_eq!(after.packed + after.kept_f16, at_prompt.packed + at_prompt.kept_f16 + 2 * per_tile, "decode filled two tiles and packed {:?} -> {:?}", at_prompt, after);
            }
            let logits = gpu.on_card(0).unwrap().0.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            runs.push((tokens, logits, s.pos));
        }
        assert_eq!(runs[1].2, runs[0].2, "the runs ended at different positions");
        assert_eq!(runs[1].0, runs[0].0, "the packed cache decoded other tokens");
        assert!(runs[1].1 == runs[0].1, "the last logits are not the f16 cache's bits");
    }

    #[test]
    fn a_cache_saved_while_decode_reads_it_packed_is_the_f16_it_was_packed_from() {
        let _card = crate::gpu::card_alone();
        // BS-14 and WB02: a prompt one segment and 104 positions long packs and frees its first
        // segment; ten decoded tokens later every layer is read for a save. The bytes are the
        // same as those of the same run with the cache left f16.
        let mut rnd = xorshift(0x0b51_4000_0000_0a02);
        let (mut net, file) = tiny_qwen3_heads(&mut rnd, &[true, false, true], 4, 128, 256, 128);
        let segment = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g.kv_segment_positions().unwrap(),
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let prompt: Vec<u32> = (0..segment + 104).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let cap = (segment + 512).next_multiple_of(64);
        net.cfg.ctx_max = cap;
        let mut saves = Vec::new();
        for pack in [false, true] {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).unwrap();
            gpu.set_kv_pack(pack);
            gpu.set_stream_attn(false); // packing is read through attn_partial_hp only
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            gpu.begin_kv(cap, true).unwrap();
            let mut s = net.session(cap, KvType::F16);
            let mut history = prompt.clone();
            gpu.prompt_begins(prompt.len());
            let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
            gpu.prompt_done(prompt.len(), false);
            let mut n = 0;
            net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, None, |_| {
                n += 1;
                n <= 10
            })
            .unwrap();
            if pack {
                assert!(gpu.kv_pack_stats().freed_bytes > 0, "nothing was freed: {:?}", gpu.kv_pack_stats());
            }
            saves.push((0..net.cfg.n_layer).map(|li| gpu.kv_layer_bytes(li, s.pos).unwrap()).collect::<Vec<_>>());
        }
        for (li, (f16, packed)) in saves[0].iter().zip(&saves[1]).enumerate() {
            assert!(f16 == packed, "layer {li}: the save read through the packed cache differs from the f16 one");
        }
    }

    #[test]
    fn a_cache_packed_for_decode_is_rewritten_planar_with_the_bits_of_the_f16_one() {
        let _card = crate::gpu::card_alone();
        // BS-14 and WB04: a prompt one segment and 104 positions long packs and frees its first
        // segment at its end; the planar cache is then written from it, as `lemur run
        // --warp-planar-from` does, and ten tokens decode from the planes. The planes' bytes and
        // the tokens are those of the same run with the cache left f16.
        let mut rnd = xorshift(0x0b51_4000_0000_0b04);
        let (mut net, file) = tiny_qwen3_heads(&mut rnd, &[true, false, true], 4, 128, 256, 128);
        let segment = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g.kv_segment_positions().unwrap(),
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let prompt: Vec<u32> = (0..segment + 104).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let cap = (segment + 512).next_multiple_of(64);
        net.cfg.ctx_max = cap;
        let mut runs = Vec::new();
        for pack in [false, true] {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).unwrap();
            gpu.set_kv_pack(pack);
            gpu.set_stream_attn(false); // packing is read through attn_partial_hp only
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            gpu.begin_kv(cap, true).unwrap();
            let mut s = net.session(cap, KvType::F16);
            let mut history = prompt.clone();
            gpu.prompt_begins(prompt.len());
            let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
            gpu.prompt_done(prompt.len(), false);
            if pack {
                assert!(gpu.kv_pack_stats().freed_bytes > 0, "nothing was freed: {:?}", gpu.kv_pack_stats());
            }
            let made = gpu.make_planar(prompt.len(), crate::planar::Gears::default(), true).unwrap().expect("a planar cache");
            let mut tokens = Vec::new();
            net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, None, |t| {
                tokens.push(t);
                tokens.len() < 10
            })
            .unwrap();
            runs.push((made.hash, made.layers, tokens));
        }
        assert_eq!(runs[1].1, runs[0].1, "a different number of planar layers");
        assert_eq!(runs[1].0, runs[0].0, "the planes written from the packed cache differ from the f16 one's");
        assert_eq!(runs[1].2, runs[0].2, "decode from the planes made other tokens");
    }

    #[test]
    fn decode_from_a_planar_cache_maps_none_of_the_f16_one_back() {
        let _card = crate::gpu::card_alone();
        // O-41 and WB04: a cache mapped as it is written (the KV lent to the experts) is rewritten
        // planar after its prompt, which unmaps every f16 segment; decode stores into and reads the
        // planes. Ten decoded tokens must map none of the f16 cache back: the 30B at warp 3 on a 65k
        // prompt asked for all 6 GiB of it at its first token, on a card the planes and experts had filled.
        let mut rnd = xorshift(0x0b51_4000_0000_0041);
        let (mut net, file) = tiny_qwen3_heads(&mut rnd, &[true, false, true], 4, 128, 256, 128);
        let segment = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g.kv_segment_positions().unwrap(),
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let prompt: Vec<u32> = (0..segment + 104).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let cap = (segment + 512).next_multiple_of(64);
        net.cfg.ctx_max = cap;
        let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).unwrap();
        gpu.set_kv_pack(false);
        gpu.cache_experts(u64::MAX / 2, None).unwrap();
        gpu.lend_kv_room(Some(cap));
        gpu.begin_kv(cap, true).unwrap();
        let mut s = net.session(cap, KvType::F16);
        let mut history = prompt.clone();
        gpu.prompt_begins(prompt.len());
        let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
        gpu.prompt_done(prompt.len(), true);
        gpu.make_planar(prompt.len(), crate::planar::Gears::default(), false).unwrap().expect("a planar cache");
        let unlent = gpu.kv_unlent().expect("a cache mapped as it is written");
        let mut tokens = 0;
        net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, None, |_| {
            tokens += 1;
            tokens < 10
        })
        .unwrap();
        assert_eq!(tokens, 10, "decode stopped early");
        assert_eq!(gpu.kv_unlent(), Some(unlent), "decode from the planes mapped the f16 cache back");
    }

    #[test]
    fn a_prompt_whose_packing_does_not_fit_beside_its_cache_decodes_from_the_f16() {
        let _card = crate::gpu::card_alone();
        // BS-14 on a full card, as the 0.6B at 50,474 tokens on a 12 GB one: a prompt one segment and
        // 104 positions long, after which the card is left half the room the slots of its tiles take
        // beside the f16 cache. The prompt's end packs nothing, and 30 decoded tokens (one tile filled)
        // are those of the same run on a card that never packs, which the same room holds.
        let mut rnd = xorshift(0x0b51_4000_0000_00e1);
        let (mut net, file) = tiny_qwen3_heads(&mut rnd, &[true, false, true], 4, 128, 256, 128);
        let segment = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g.kv_segment_positions().unwrap(),
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let prompt: Vec<u32> = (0..segment + 104).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let cap = (segment + 512).next_multiple_of(64);
        net.cfg.ctx_max = cap;
        let granule = segment * 2 * net.cfg.n_kv * net.cfg.head_dim;
        let tiles = prompt.len() / crate::kv_pack::TILE_ROWS;
        let slots = 2 * net.cfg.n_layer * (tiles * net.cfg.n_kv * crate::kv_pack::SLOT_BYTES).div_ceil(granule) * granule;
        let room = slots / 2;
        let mut runs = Vec::new();
        for pack in [false, true] {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).unwrap();
            gpu.set_kv_pack(pack);
            gpu.set_stream_attn(false); // packing is read through attn_partial_hp only
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            gpu.begin_kv(cap, true).unwrap();
            let mut s = net.session(cap, KvType::F16);
            let mut history = prompt.clone();
            gpu.prompt_begins(prompt.len());
            let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
            let (free, _) = cudarc::driver::result::mem_get_info().unwrap();
            assert!(free > room, "pack {pack}: the card has {free} bytes free, under the {room} the test leaves");
            let ballast = Ballast::leaving(room);
            gpu.prompt_done(prompt.len(), false);
            let at_end = gpu.kv_pack_stats();
            let mut tokens = Vec::new();
            let decoded = net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, None, |t| {
                tokens.push(t);
                tokens.len() < 30
            });
            drop(ballast);
            decoded.unwrap_or_else(|why| panic!("pack {pack}: decode on a card left {} MiB: {why}", room >> 20));
            assert_eq!((at_end.packed, at_end.freed_bytes), (0, 0), "pack {pack}: the prompt's end packed with no room for it: {at_end:?}");
            runs.push(tokens);
        }
        assert_eq!(runs[1], runs[0], "the card that packs decoded other tokens");
    }

    #[test]
    fn a_packed_cache_decodes_to_its_end_when_the_card_fills_after_the_prompt() {
        let _card = crate::gpu::card_alone();
        // BS-14: a prompt one segment and 104 positions long packs at its end with room to spare;
        // then the card is filled to 6 MiB of free memory (as the experts fill the bytes the pack
        // lends them). 300 decoded tokens fill tile 68, whose slot crosses into each half-layer's
        // second granule (six half-layers, 12 MiB): decode must not need it then, and the tokens are
        // those of the same run on a card that never packs, which the same 6 MiB holds.
        let mut rnd = xorshift(0x0b51_4000_0000_00e2);
        let (mut net, file) = tiny_qwen3_heads(&mut rnd, &[true, false, true], 4, 128, 256, 128);
        let segment = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g.kv_segment_positions().unwrap(),
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let prompt: Vec<u32> = (0..segment + 104).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let cap = (segment + 512).next_multiple_of(64);
        net.cfg.ctx_max = cap;
        let granule = segment * 2 * net.cfg.n_kv * net.cfg.head_dim;
        let tile_slots = net.cfg.n_kv * crate::kv_pack::SLOT_BYTES;
        let decode = 300;
        let (first_granule, prompt_tiles, filled) = (granule.div_ceil(tile_slots), prompt.len() / crate::kv_pack::TILE_ROWS, (prompt.len() + decode) / crate::kv_pack::TILE_ROWS);
        assert!(prompt_tiles < first_granule && first_granule <= filled, "the prompt's {prompt_tiles} tiles fit the first slot granule and decode fills {filled}, past its {first_granule}");
        let room = 6 << 20;
        let mut runs = Vec::new();
        for pack in [false, true] {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).unwrap();
            gpu.set_kv_pack(pack);
            gpu.set_stream_attn(false); // packing is read through attn_partial_hp only
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            gpu.begin_kv(cap, true).unwrap();
            let mut s = net.session(cap, KvType::F16);
            let mut history = prompt.clone();
            gpu.prompt_begins(prompt.len());
            let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
            gpu.prompt_done(prompt.len(), false);
            if pack {
                assert!(gpu.kv_pack_stats().packed > 0, "the prompt's end packed nothing: {:?}", gpu.kv_pack_stats());
            }
            let (free, _) = cudarc::driver::result::mem_get_info().unwrap();
            assert!(free > room, "pack {pack}: the card has {free} bytes free, under the {room} the test leaves");
            let ballast = Ballast::leaving(room);
            let mut tokens = Vec::new();
            let decoded = net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, None, |t| {
                tokens.push(t);
                tokens.len() < decode
            });
            drop(ballast);
            decoded.unwrap_or_else(|why| panic!("pack {pack}: decode on a card left {} MiB: {why}", room >> 20));
            assert_eq!(tokens.len(), decode, "pack {pack}: decode stopped short of the tile past the first granule");
            runs.push(tokens);
        }
        assert_eq!(runs[1], runs[0], "the card that packs decoded other tokens");
    }

    #[test]
    fn a_short_prompt_with_a_long_run_ahead_maps_the_slots_of_its_own_tiles_only() {
        let _card = crate::gpu::card_alone();
        // BS-14: a prompt of 100 positions (one tile) packs at its end and frees no f16 segment, so
        // its decode keeps the f16 to fall back on: it reserves nothing for the run ahead. A run of
        // four segments' positions maps one slot granule a half-layer, not the four its end would
        // fill.
        let mut rnd = xorshift(0x0b51_4000_0000_00e3);
        let (mut net, file) = tiny_qwen3_heads(&mut rnd, &[true, false, true], 4, 128, 256, 128);
        let segment = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g.kv_segment_positions().unwrap(),
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let prompt: Vec<u32> = (0..100).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let cap = 4 * segment;
        net.cfg.ctx_max = cap;
        let granule = segment * 2 * net.cfg.n_kv * net.cfg.head_dim;
        let tile_slots = net.cfg.n_kv * crate::kv_pack::SLOT_BYTES;
        assert!(cap / crate::kv_pack::TILE_ROWS * tile_slots > granule, "the run's end fills more than one slot granule");
        let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).unwrap();
        gpu.set_kv_pack(true);
        gpu.set_stream_attn(false); // packing is read through attn_partial_hp only
        gpu.cache_experts(u64::MAX / 2, None).unwrap();
        gpu.begin_kv(cap, true).unwrap();
        let mut s = net.session(cap, KvType::F16);
        gpu.prompt_begins(prompt.len());
        net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
        gpu.prompt_done(prompt.len(), false);
        let at_end = gpu.kv_pack_stats();
        assert!(at_end.packed > 0 && at_end.freed_bytes == 0, "the prompt's tile packed and freed no segment: {at_end:?}");
        assert_eq!(at_end.slot_bytes, (2 * net.cfg.n_layer * granule) as u64, "the slots mapped for one tile: {at_end:?}");
    }

    #[test]
    fn a_strict_decode_with_experts_in_splits_reserves_no_slots_and_packs_nothing() {
        let _card = crate::gpu::card_alone();
        // STRICT never packs where decode splits: a model with experts decodes STRICT on the tensor
        // cores in splits (attn_stream_dh_h), which read the f16 alone, so its cache never packs: packing asked
        // for, at a cap that pays, it reserves no slot and maps none as decode fills its tiles.
        // On a card with the tensor-core decode kernels (sm_80 up).
        let mut rnd = xorshift(0x0b51_4000_0000_0d48);
        let (mut net, file) = tiny_qwen3_heads(&mut rnd, &[true, false, true], 4, 128, 256, 128);
        let segment = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g.kv_segment_positions().unwrap(),
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let prompt: Vec<u32> = (0..segment + 104).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let cap = (segment + 512).next_multiple_of(64);
        net.cfg.ctx_max = cap;
        let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).unwrap();
        gpu.set_kv_pack(true);
        gpu.cache_experts(u64::MAX / 2, None).unwrap();
        gpu.begin_kv(cap, true).unwrap();
        assert_eq!(gpu.kv_slots_reserved(), 0, "the cache began with slots reserved for a decode in splits");
        let mut s = net.session(cap, KvType::F16);
        let mut history = prompt.clone();
        gpu.prompt_begins(prompt.len());
        let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
        gpu.prompt_done(prompt.len(), false);
        let mut n = 0;
        net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, None, |_| {
            n += 1;
            n < 100
        })
        .unwrap();
        let st = gpu.kv_pack_stats();
        assert_eq!((st.packed, st.freed_bytes, st.slot_bytes), (0, 0, 0), "the cache packed: {st:?}");
        assert_eq!(gpu.kv_slots_reserved(), 0, "decode held slots reserved: {st:?}");
    }

    #[test]
    fn a_decode_that_cannot_map_a_slot_before_any_f16_is_freed_reads_the_f16() {
        let _card = crate::gpu::card_alone();
        // BS-14: a prompt a little short of a segment packs at its end and frees no f16, so its slots
        // stay lazy. The f16 is mapped whole when the cache begins, so the card is then filled to
        // 6 MiB free, and decode reaches tile 68, whose slot crosses into each half-layer's second
        // granule (12 MiB across the six): the map fails, the
        // slots go, and decode reads the whole f16 to its end, the tokens those of a card that never
        // packs.
        let mut rnd = xorshift(0x0b51_4000_0000_00e4);
        let (mut net, file) = tiny_qwen3_heads(&mut rnd, &[true, false, true], 4, 128, 256, 128);
        let segment = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g.kv_segment_positions().unwrap(),
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let prompt: Vec<u32> = (0..segment - 96).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let cap = (segment + 512).next_multiple_of(64);
        net.cfg.ctx_max = cap;
        let granule = segment * 2 * net.cfg.n_kv * net.cfg.head_dim;
        let tile_slots = net.cfg.n_kv * crate::kv_pack::SLOT_BYTES;
        let decode = 450;
        let (first_granule, filled) = (granule.div_ceil(tile_slots), (prompt.len() + decode) / crate::kv_pack::TILE_ROWS);
        assert!(prompt.len() < segment && first_granule <= filled, "the prompt frees no segment and decode fills {filled} tiles, the last into the second granule (its first {first_granule} reach it)");
        let room = 6 << 20;
        assert!(room < 2 * net.cfg.n_layer * granule, "the room is under the second granules the slots need");
        let mut runs = Vec::new();
        for pack in [false, true] {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).unwrap();
            gpu.set_kv_pack(pack);
            gpu.set_stream_attn(false); // packing is read through attn_partial_hp only
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            gpu.begin_kv(cap, true).unwrap();
            let mut s = net.session(cap, KvType::F16);
            let mut history = prompt.clone();
            gpu.prompt_begins(prompt.len());
            let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
            gpu.prompt_done(prompt.len(), false);
            let at_end = gpu.kv_pack_stats();
            if pack {
                assert!(at_end.packed > 0 && at_end.freed_bytes == 0, "the prompt packed and freed no segment: {at_end:?}");
            }
            let (free, _) = cudarc::driver::result::mem_get_info().unwrap();
            assert!(free > room, "pack {pack}: the card has {free} bytes free, under the {room} the test leaves");
            let ballast = Ballast::leaving(room);
            let mut tokens = Vec::new();
            let decoded = net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, None, |t| {
                tokens.push(t);
                tokens.len() < decode
            });
            drop(ballast);
            decoded.unwrap_or_else(|why| panic!("pack {pack}: decode on a card left {} MiB: {why}", room >> 20));
            assert_eq!(tokens.len(), decode, "pack {pack}: decode stopped short of the tile past the first granule");
            runs.push(tokens);
        }
        assert_eq!(runs[1], runs[0], "the card that fell back to the f16 decoded other tokens");
    }

    #[test]
    fn a_prompt_whose_cache_goes_planar_is_not_packed_first() {
        let _card = crate::gpu::card_alone();
        // BS-14 and WB04: a prompt one segment and 104 positions long, read by a card that packs,
        // whose cache is rewritten planar straight after (`lemur run` at warp level 3 and up past
        // the planar length): its end packs nothing and lends the experts nothing, since the planes
        // replace the f16 cache before decode reads it. The planes and the tokens decoded from them
        // are those of the same run on a card that never packs.
        let mut rnd = xorshift(0x0b51_4000_0000_0b05);
        let (mut net, file) = tiny_qwen3_heads(&mut rnd, &[true, false, true], 4, 128, 256, 128);
        let segment = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g.kv_segment_positions().unwrap(),
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let prompt: Vec<u32> = (0..segment + 104).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let cap = (segment + 512).next_multiple_of(64);
        net.cfg.ctx_max = cap;
        let gears = crate::planar::Gears::default();
        let mut runs = Vec::new();
        for pack in [false, true] {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).unwrap();
            gpu.set_kv_pack(pack);
            gpu.set_stream_attn(false); // packing is read through attn_partial_hp only
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            gpu.begin_kv(cap, true).unwrap();
            assert!(gpu.planar_takes(gears), "the card takes this cache planar");
            let mut s = net.session(cap, KvType::F16);
            let mut history = prompt.clone();
            gpu.prompt_begins(prompt.len());
            let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
            gpu.prompt_done(prompt.len(), true);
            let at_end = gpu.kv_pack_stats();
            assert_eq!((at_end.packed, at_end.freed_bytes), (0, 0), "pack {pack}: the prompt's end packed a cache the planes replace: {at_end:?}");
            let made = gpu.make_planar(prompt.len(), gears, true).unwrap().expect("a planar cache");
            let mut tokens = Vec::new();
            net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, None, |t| {
                tokens.push(t);
                tokens.len() < 10
            })
            .unwrap();
            runs.push((made.hash, made.layers, tokens));
        }
        assert_eq!(runs[1], runs[0], "the card that packs wrote other planes or decoded other tokens");
    }

    #[test]
    fn a_cache_packed_for_decode_reads_two_prompts_and_their_decodes_to_the_same_bits() {
        let _card = crate::gpu::card_alone();
        // BS-14: an f16 cache packed for decode against the same cache left f16. Memory is given back
        // a segment at a time (the card's granularity: 4,096 positions of this model's 256 halves at
        // 2 MiB), so prompt one runs 104 positions past the first segment: its end packs that
        // segment whole and frees it, and leaves its last tile open, which its 60 decoded tokens
        // fill. Prompt two (100 tokens) starts with packed tiles behind it, which prompt_begins
        // unpacks; its 60 decoded tokens fill another tile. The tokens, every step's last logits,
        // and prompt two's keys and values on the card are the same bits.
        let mut rnd = xorshift(0x0b51_4000_0000_0014);
        let (mut net, file) = tiny_qwen3_heads(&mut rnd, &[true, false, true], 4, 128, 256, 128);
        let segment = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g.kv_segment_positions().unwrap(),
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let first: Vec<u32> = (0..segment + 104).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let second: Vec<u32> = (0..100).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let cap = (segment + 512).next_multiple_of(64);
        // The tiny model's native context (2,048) is shorter than one segment.
        net.cfg.ctx_max = cap;
        let mut runs = Vec::new();
        for pack in [false, true] {
            let mut gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                Ok(g) => g,
                Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
            };
            gpu.set_kv_pack(pack);
            gpu.set_stream_attn(false); // packing is read through attn_partial_hp only
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            gpu.begin_kv(cap, true).unwrap();
            let mut s = net.session(cap, KvType::F16);
            let mut history = Vec::new();
            let (mut tokens, mut logits) = (Vec::new(), Vec::new());
            let mut after_first = None;
            let mut kv = None;
            for (prompt, decode) in [(&first, 60), (&second, 60)] {
                gpu.prompt_begins(prompt.len());
                let next = net.prefill_gpu(&file, &gpu, &mut s, prompt, 64).unwrap();
                history.extend_from_slice(prompt);
                if prompt.len() == second.len() {
                    // Every tile of prompt two's cache is f16 again here, the unpacked ones included.
                    kv = Some(gpu.on_card(s.pos).unwrap());
                }
                gpu.prompt_done(prompt.len(), false);
                let mut n = 0;
                net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, None, |t| {
                    tokens.push(t);
                    n += 1;
                    n <= decode
                })
                .unwrap();
                logits.push(gpu.on_card(0).unwrap().0.iter().map(|x| x.to_bits()).collect::<Vec<u32>>());
                after_first.get_or_insert(gpu.kv_pack_stats());
            }
            let (st1, st) = (after_first.unwrap(), gpu.kv_pack_stats());
            println!("kv_pack {pack}: after prompt one and its decode {st1:?}; at the end {st:?}");
            if pack {
                assert!(st1.packed > 0 && st1.freed_bytes > 0, "prompt one's decode read no packed tile: {st1:?}");
                assert!(st.unpacked > 0, "prompt two began with no packed tile unpacked: {st:?}");
                assert!(st.packed > st1.packed, "prompt two's decode packed no tile: {st:?}");
            } else {
                assert_eq!(st, crate::gpu::KvPackStats::default(), "an f16 cache left f16 packed something");
            }
            let (_, k, v) = kv.unwrap();
            let bits = |m: &[Vec<f32>]| m.iter().map(|l| l.iter().map(|x| x.to_bits()).collect::<Vec<u32>>()).collect::<Vec<_>>();
            runs.push((tokens, logits, bits(&k), bits(&v), s.pos));
        }
        let (a, b) = (&runs[0], &runs[1]);
        assert_eq!(b.4, a.4, "the runs ended at different positions");
        assert_eq!(b.0, a.0, "the packed cache decoded other tokens");
        assert!(b.1 == a.1, "the packed cache's last logits are not the f16 cache's bits");
        assert!(b.2 == a.2 && b.3 == a.3, "prompt two's keys or values on the card are not the f16 cache's bits");
    }

    #[test]
    fn a_speculated_strict_decode_leaves_the_bits_of_one_token_at_a_time() {
        let _card = crate::gpu::card_alone();
        // G21 STRICT: a verify of k rows (below GEMM_MIN) is k one-row steps to the bit, with the
        // experts on the card and on the CPU, so speculation keeps the default's text exactly. The
        // tokens are the same AND every key, value and the last logits are the same bits: a verify
        // that summed in another order would move the cache long before it moved a token. Heads 32
        // wide and 128 wide: the card reads a 128-wide head's chunk in flash tiles.
        for (shape, budget, hd) in [
            ("experts on the card, heads of 32", u64::MAX / 2, 32),
            ("experts on the CPU, heads of 32", 0, 32),
            ("experts on the card, heads of 128", u64::MAX / 2, 128),
            ("experts on the CPU, heads of 128", 0, 128),
        ] {
            let mut rnd = xorshift(0x5bec_57c7_0000_0021);
            let (net, file) = tiny_qwen3_heads(&mut rnd, &[true, false, true], 4, 128, 256, hd);
            let motif: Vec<u32> = (0..7).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
            let prompt: Vec<u32> = motif.iter().cycle().take(40).copied().collect();
            let mut runs = Vec::new();
            for lookup in [false, true] {
                let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                    Ok(g) => g,
                    Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
                };
                gpu.cache_experts(budget, None).unwrap();
                if !gpu.can_prefill() {
                    return println!("SKIPPED — {shape}: the card cannot read a chunk");
                }
                gpu.begin(256).unwrap();
                let mut s = net.session(256, KvType::F32);
                let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
                let mut history = prompt.clone();
                let mut got = Vec::new();
                let mut by_lookup = |h: &[u32], max: usize| Ok(lookup_draft(h, max));
                let drafter: Option<&mut Drafter> = if lookup { Some(&mut by_lookup) } else { None };
                let spec = net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, drafter, |t| {
                    got.push(t);
                    got.len() < 48
                }).unwrap();
                if lookup {
                    assert!(spec.drafts > 0 && spec.accepted > 0, "{shape}: lookup kept no draft: {spec:?}");
                }
                let (_, kc, vc) = gpu.on_card(s.pos).unwrap();
                runs.push((got, s.pos, kc, vc));
            }
            let ((t0, p0, k0, v0), (t1, p1, k1, v1)) = (&runs[0], &runs[1]);
            assert_eq!((t1, p1), (t0, p0), "{shape}: the tokens and position with lookup differ from without");
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            for li in 0..k0.len() {
                let at = k0[li].iter().zip(&k1[li]).position(|(a, b)| a.to_bits() != b.to_bits());
                assert!(at.is_none(), "{shape}: layer {li}'s keys differ with lookup from value {at:?}, by {:.3e}", rel_err(&k1[li], &k0[li]));
                assert!(bits(&v1[li]) == bits(&v0[li]), "{shape}: layer {li}'s values differ with lookup, by {:.3e}", rel_err(&v1[li], &v0[li]));
            }
        }
    }

    #[test]
    fn a_speculated_warp_decode_attends_as_one_token_at_a_time_does() {
        let _card = crate::gpu::card_alone();
        // G25: warp decode over an f16 cache with heads of 128 attends in attn_stream_h, so a verify
        // must too, or speculation would move the cache and then the text. With lookup drafts and
        // without: the same tokens and every key and value the same bits. With G25 turned off, the
        // cache's bits move: the gear engaged.
        for (shape, budget) in [("experts on the card", u64::MAX / 2), ("experts on the CPU", 0)] {
            let mut rnd = xorshift(0x5bec_57c7_0000_0025);
            let (net, file) = tiny_qwen3_heads(&mut rnd, &[true, false, true], 4, 128, 256, 128);
            let motif: Vec<u32> = (0..7).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
            let prompt: Vec<u32> = motif.iter().cycle().take(40).copied().collect();
            let mut runs = Vec::new();
            for (lookup, stream) in [(false, true), (true, true), (false, false)] {
                let mut gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                    Ok(g) => g,
                    Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
                };
                if !gpu.has_int8_mma() || !gpu.warp(1).unwrap() {
                    return println!("SKIPPED — {shape}: warp does not take on this card");
                }
                gpu.set_stream_attn(stream);
                gpu.cache_experts(budget, None).unwrap();
                gpu.begin_kv(256, true).unwrap();
                let mut s = net.session(256, KvType::F16);
                let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
                let mut history = prompt.clone();
                let mut got = Vec::new();
                let mut by_lookup = |h: &[u32], max: usize| Ok(lookup_draft(h, max));
                let drafter: Option<&mut Drafter> = if lookup { Some(&mut by_lookup) } else { None };
                let spec = net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, drafter, |t| {
                    got.push(t);
                    got.len() < 48
                }).unwrap();
                if lookup {
                    assert!(spec.drafts > 0 && spec.accepted > 0, "{shape}: lookup kept no draft: {spec:?}");
                }
                let (_, kc, vc) = gpu.on_card(s.pos).unwrap();
                runs.push((got, s.pos, kc, vc));
            }
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            let ((t0, p0, k0, v0), (t1, p1, k1, v1), (_, p2, k2, v2)) = (&runs[0], &runs[1], &runs[2]);
            assert_eq!(t1, t0, "{shape}: the tokens with lookup differ from without");
            // A verify can accept drafts past the token the callback stopped at, so the run with lookup
            // may hold more positions: the cache is compared over the positions both runs hold, which
            // must reach well past the prompt into what was decoded.
            let n = (*p0).min(*p1).min(*p2);
            assert!(n >= prompt.len() + 40, "{shape}: only {n} positions in common, the prompt being {}", prompt.len());
            let kvd = net.cfg.n_kv * net.cfg.head_dim;
            let head = |v: &[f32]| bits(&v[..n * kvd]);
            for li in 0..k0.len() {
                let at = k0[li][..n * kvd].iter().zip(&k1[li][..n * kvd]).position(|(a, b)| a.to_bits() != b.to_bits());
                assert!(at.is_none(), "{shape}: layer {li}'s keys differ with lookup from value {at:?} of {}, by {:.3e}", n * kvd, rel_err(&k1[li][..n * kvd], &k0[li][..n * kvd]));
                assert!(head(&v1[li]) == head(&v0[li]), "{shape}: layer {li}'s values differ with lookup, by {:.3e}", rel_err(&v1[li][..n * kvd], &v0[li][..n * kvd]));
            }
            let moved = (0..k0.len()).any(|li| head(&k2[li]) != head(&k0[li]) || head(&v2[li]) != head(&v0[li]));
            assert!(moved, "{shape}: warp decode with G25 off leaves the cache of G25 on: G25 never attended");
        }
    }

    #[test]
    fn a_verify_runs_the_experts_the_card_does_not_hold_on_the_cpu_as_decode_does() {
        let _card = crate::gpu::card_alone();
        // With no VRAM for experts, decode runs every chosen expert on the CPU and copies none. A
        // verify is decode for several tokens at once, so it copies none either: each expert the card
        // does not hold runs on the CPU, in the card's order, and the tokens are decode's.
        let mut rnd = xorshift(0x5bec_100c_0000_0022);
        let (net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 16, 128, 128);
        let motif: Vec<u32> = (0..7).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let prompt: Vec<u32> = motif.iter().cycle().take(40).copied().collect();
        let mut runs = Vec::new();
        for lookup in [false, true] {
            let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                Ok(g) => g,
                Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
            };
            gpu.cache_experts(0, None).unwrap();
            if !gpu.can_prefill() {
                return println!("SKIPPED — the card cannot read a chunk");
            }
            gpu.begin(256).unwrap();
            let mut s = net.session(256, KvType::F32);
            let next = net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
            let after_prompt = gpu.expert_stats();
            let mut history = prompt.clone();
            let mut got = Vec::new();
            let mut by_lookup = |h: &[u32], max: usize| Ok(lookup_draft(h, max));
            let drafter: Option<&mut Drafter> = if lookup { Some(&mut by_lookup) } else { None };
            let spec = net.decode_greedy(&file, Some(&gpu), &mut s, &mut history, next, None, drafter, |t| {
                got.push(t);
                got.len() < 48
            }).unwrap();
            let st = gpu.expert_stats();
            let (copied, on_cpu) = (st.mats_copied - after_prompt.mats_copied, st.on_cpu - after_prompt.on_cpu);
            println!("lookup {lookup}: {spec:?}; after the prompt {copied} expert matrices copied, {on_cpu} choices on the CPU");
            if lookup {
                assert!(spec.drafts > 0, "lookup verified no draft, so no verify is under test");
            }
            assert_eq!(copied, 0, "lookup {lookup}: decode copied {copied} expert matrices with no VRAM for experts");
            assert!(on_cpu > 0, "lookup {lookup}: no expert ran on the CPU");
            runs.push(got);
        }
        assert_eq!(runs[1], runs[0], "the tokens with lookup differ from without");
    }

    #[test]
    fn a_model_with_experts_decodes_its_host_free_spans_as_graphs_to_the_same_bits() {
        let _card = crate::gpu::card_alone();
        // The host chooses where each MoE layer's experts run, so a token is cut there into spans the
        // card runs alone; each is captured at the first token and replayed after it. Every step's
        // logits are the same bits as decoding without graphs, with experts on the CPU and on the card.
        let mut rnd = xorshift(0x9a4f_0c12_dec0_0012);
        let (net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 16, 128, 128);
        let tokens: Vec<u32> = (0..12).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let moe_layers = net.moe_layers().len();
        for budget in [0, u64::MAX / 2] {
            let mut runs = Vec::new();
            for graphs in [false, true] {
                let mut gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                    Ok(g) => g,
                    Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
                };
                gpu.moe_graph(graphs);
                gpu.cache_experts(budget, None).unwrap();
                gpu.begin(4096).unwrap();
                let mut s = net.session(4096, KvType::F32);
                let mut steps = Vec::new();
                for &t in &tokens {
                    let mut l = Vec::new();
                    net.next_token_logits(&file, Some(&gpu), &mut s, t, None, Some(&mut l)).unwrap();
                    steps.push(l.iter().map(|x| x.to_bits()).collect::<Vec<u32>>());
                }
                let want = if graphs { moe_layers + 1 } else { 0 };
                assert_eq!(gpu.moe_graph_spans(), want, "budget {budget}, graphs {graphs}: spans held as graphs");
                runs.push(steps);
            }
            let first = runs[0].iter().zip(&runs[1]).position(|(a, b)| a != b);
            assert_eq!(first, None, "budget {budget}: step {first:?}'s logits differ between graphs and none");
        }
    }

    #[test]
    fn with_graphs_the_card_runs_the_experts_it_holds_from_its_own_routing_to_the_same_bits() {
        let _card = crate::gpu::card_alone();
        // G12: inside a captured span the card reads its own routing and runs every chosen expert it
        // already holds; the host runs only the rest. Every step's logits are the bits of decoding
        // with no graphs, where the host launches every expert, and once the experts are resident
        // the card runs every choice of an expert it held. Under warp too: there the card's experts
        // round with its intrinsics (G20) whichever launched them.
        let mut rnd = xorshift(0x9a4f_0c12_dec0_0012);
        let (net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 16, 128, 128);
        let tokens: Vec<u32> = (0..12).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        for level in [0u8, 1] {
            let mut runs = Vec::new();
            for graphs in [false, true] {
                let mut gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                    Ok(g) => g,
                    Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
                };
                if level > 0 && !gpu.warp(level).unwrap() {
                    return println!("SKIPPED — warp {level} does not take on this card");
                }
                gpu.moe_graph(graphs);
                gpu.cache_experts(u64::MAX / 2, None).unwrap();
                gpu.begin(4096).unwrap();
                let mut s = net.session(4096, KvType::F32);
                let mut steps = Vec::new();
                for &t in &tokens {
                    let mut l = Vec::new();
                    net.next_token_logits(&file, Some(&gpu), &mut s, t, None, Some(&mut l)).unwrap();
                    steps.push(l.iter().map(|x| x.to_bits()).collect::<Vec<u32>>());
                }
                let st = gpu.expert_stats();
                if graphs {
                    assert!(st.card_routed > 0, "no choice ran from the card's own routing: {st:?}");
                    assert_eq!(st.card_routed, st.in_vram, "every choice of an expert the card held ran from its routing: {st:?}");
                } else {
                    assert_eq!(st.card_routed, 0, "without graphs the host launches every expert: {st:?}");
                }
                runs.push(steps);
            }
            let first = runs[0].iter().zip(&runs[1]).position(|(a, b)| a != b);
            assert_eq!(first, None, "warp {level}: step {first:?}'s logits differ between the card's routing and the host's");
        }
    }

    #[test]
    fn under_warp_a_model_with_experts_reads_its_prompt_in_int8_as_near_a_token_at_a_time_as_a_dense_one() {
        let _card = crate::gpu::card_shared();
        // Warp waives text identity for every model: the experts and the attention multiply in int8
        // too. What it may not waive is sense: chunks of 64 stay within the dense int8 tolerance of a
        // token at a time at the last logits and at nearly every position of the cache.
        let mut rnd = xorshift(0x0a7b_5eed_0030_0b0b);
        let (net, file) = tiny_qwen3(&mut rnd, &[true, false, true]);
        let mut gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g,
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        if !gpu.has_int8_mma() {
            return println!("SKIPPED — the card has no mma over s8");
        }
        assert_eq!(gpu.warp_level(), 0, "no warp until asked");
        let past = crate::WARP_BUILT + 1;
        let e = gpu.warp(past).expect_err("a level past the built ones is refused");
        assert!(e.contains(&format!("warp level {past} is not built")), "{e}");
        assert_eq!(gpu.warp_level(), 0, "a refused level leaves warp off");
        assert!(gpu.warp(1).unwrap(), "warp takes on a model with experts wholly in VRAM");
        assert_eq!(gpu.warp_level(), 1, "the level asked for is the level in force");
        assert!(gpu.int8_prompt(), "under warp a model with experts reads its prompt in int8");
        assert!(gpu.tensor_prompt_attn(), "under warp a model with experts attends on the tensor cores");
        let tokens: Vec<u32> = (0..300).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        gpu.begin(384).unwrap();
        let mut one = net.session(384, KvType::F32);
        for &t in &tokens {
            net.next_token(&file, Some(&gpu), &mut one, t).unwrap();
        }
        let (logits, kc, vc) = gpu.on_card(tokens.len()).unwrap();
        gpu.begin(384).unwrap();
        let mut s = net.session(384, KvType::F32);
        net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
        let (l2, k2, v2) = gpu.on_card(tokens.len()).unwrap();
        assert_eq!(s.pos, one.pos, "the position");
        let last = rel_err(&l2, &logits);
        println!("warp, experts, chunks of 64: the last logits {last:.3e} of the largest value from one token at a time");
        assert!(last <= CHUNK_TOL_INT8, "warp, experts, chunks of 64: the last logits {last:.3e} away from one token at a time");
        // A position whose rounding tips a near-tied router to another expert is far off, as its text
        // may be; every other position must be as near as a dense model's.
        let kvd = kc[0].len() / tokens.len();
        for li in 0..kc.len() {
            for (name, got, want) in [("keys", &k2[li], &kc[li]), ("values", &v2[li], &vc[li])] {
                let far = (0..tokens.len()).filter(|&t| rel_err(&got[t * kvd..(t + 1) * kvd], &want[t * kvd..(t + 1) * kvd]) > CHUNK_TOL_INT8).count();
                println!("warp, experts, chunks of 64: layer {li}'s {name}: {far} of {} positions beyond the dense tolerance", tokens.len());
                assert!(far * 8 <= tokens.len(), "warp, experts, chunks of 64: layer {li}'s {name} are beyond the dense tolerance at {far} of {} positions", tokens.len());
            }
        }
    }

    /// A copy of `file` in which layer `li` writes nothing to the residual: its O rows and its down
    /// rows (every expert's, for a MoE layer) zero, so the layer adds exactly 0.
    fn silenced(net: &Qwen3, file: &[u8], li: usize) -> Vec<u8> {
        let mut f = file.to_vec();
        let l = &net.layers[li];
        let down = match &l.ffn {
            Ffn::Dense { down, .. } => *down,
            Ffn::Moe(m) => m.down,
        };
        for m in [l.o, down] {
            f[m.offset..m.offset + m.bytes()].fill(0);
        }
        f
    }

    /// The prompt's last logits and then 8 decode steps' logits, as bits, on the CPU or with every
    /// layer on the card (None where there is no card).
    fn prompt_and_decode_bits(net: &Qwen3, file: &[u8], tokens: &[u32], card: bool) -> Option<Vec<Vec<u32>>> {
        let bits = |l: &[f32]| l.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let mut s = net.session(64, KvType::F32);
        let mut steps = Vec::new();
        let gpu = if card {
            let g = Gpu::place(file, net, net.cfg.n_layer, true).ok()?;
            g.cache_experts(u64::MAX / 2, None).unwrap();
            g.begin(64).unwrap();
            Some(g)
        } else {
            None
        };
        let mut t = match &gpu {
            Some(g) => net.prefill_gpu(file, g, &mut s, tokens, 8).unwrap(),
            None => {
                let last = net.prefill(file, &mut s, tokens, 8).unwrap();
                steps.push(bits(&last));
                argmax(&last)
            }
        };
        for _ in 0..8 {
            let mut l = Vec::new();
            t = net.next_token_logits(file, gpu.as_ref(), &mut s, t, None, Some(&mut l)).unwrap();
            steps.push(bits(&l));
        }
        Some(steps)
    }

    /// --warp level 10 (G24, one calibrated layer dropped): a dropped layer's residual passes straight
    /// through. A model with layer `li` dropped gives, to the bit, the logits of the same model with
    /// that layer silenced (adding exactly 0), and not the whole model's (the control). It holds over
    /// the prompt and decode, for the first layer, a MoE layer in the middle and the last layer.
    /// On the CPU here; `on_the_card_a_dropped_layer_passes_its_residual_through` is the card's.
    #[test]
    fn a_dropped_layer_passes_its_residual_straight_through() {
        let mut rnd = xorshift(0x0024_d40b_ca1b_0010);
        let (mut net, file) = tiny_qwen3_shaped(&mut rnd, &[false, true, false, true], 8, 64, 96);
        let tokens: Vec<u32> = (0..20).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let whole = prompt_and_decode_bits(&net, &file, &tokens, false).unwrap();
        assert!(net.drop_layer(4).is_err(), "a layer past the model's is refused");
        for li in [0, 1, 3] {
            let quiet = silenced(&net, &file, li);
            let want = prompt_and_decode_bits(&net, &quiet, &tokens, false).unwrap();
            assert_ne!(want, whole, "layer {li}: silencing it changes nothing, so the test cannot see a drop");
            net.drop_layer(li).unwrap();
            assert_eq!(net.dropped_layer(), Some(li));
            let got = prompt_and_decode_bits(&net, &file, &tokens, false).unwrap();
            let first = got.iter().zip(&want).position(|(a, b)| a != b);
            assert_eq!(first, None, "layer {li} dropped: step {first:?}'s logits differ from the silenced layer's");
            net.keep_every_layer();
        }
        assert_eq!(net.dropped_layer(), None);
        assert_eq!(prompt_and_decode_bits(&net, &file, &tokens, false).unwrap(), whole, "kept again, the model is whole");
    }

    /// `a_dropped_layer_passes_its_residual_straight_through` with every layer and the head on the
    /// card: the card's fused step into the next layer's norm skips the dropped one too.
    #[test]
    fn on_the_card_a_dropped_layer_passes_its_residual_through() {
        let _card = crate::gpu::card_alone();
        let mut rnd = xorshift(0x0024_d40b_ca1b_0011);
        let (mut net, file) = tiny_qwen3_shaped(&mut rnd, &[false, true, false, true], 8, 128, 128);
        let tokens: Vec<u32> = (0..20).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let Some(whole) = prompt_and_decode_bits(&net, &file, &tokens, true) else {
            return println!("SKIPPED — no GPU to place the model on");
        };
        for li in [0, 1, 3] {
            let quiet = silenced(&net, &file, li);
            let want = prompt_and_decode_bits(&net, &quiet, &tokens, true).unwrap();
            assert_ne!(want, whole, "layer {li}: silencing it changes nothing, so the test cannot see a drop");
            net.drop_layer(li).unwrap();
            let got = prompt_and_decode_bits(&net, &file, &tokens, true).unwrap();
            let first = got.iter().zip(&want).position(|(a, b)| a != b);
            assert_eq!(first, None, "on the card, layer {li} dropped: step {first:?}'s logits differ from the silenced layer's");
            net.keep_every_layer();
        }
    }

    #[test]
    fn a_model_routed_to_fewer_experts_decodes_them_alike_with_its_experts_resident_or_copied() {
        let _card = crate::gpu::card_alone();
        // Top-k 2 of 16 cut to 1. On the card, experts resident and experts copied give the same
        // logits bits as each other, as they do at the model's own 2, and not the model's own logits;
        // the CPU's logits move too. More than 2, or 0, is refused.
        let mut rnd = xorshift(0x6009_70bc_0000_0009);
        let (mut net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 16, 128, 128);
        let tokens: Vec<u32> = (0..12).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let decode = |n: &Qwen3, budget: Option<u64>| -> Option<Vec<Vec<u32>>> {
            let gpu = match budget {
                None => None,
                Some(b) => {
                    let g = Gpu::place(&file, n, n.cfg.n_layer, true).ok()?;
                    g.cache_experts(b, None).unwrap();
                    g.begin(64).unwrap();
                    Some(g)
                }
            };
            let mut s = n.session(64, KvType::F32);
            let mut steps = Vec::new();
            for &t in &tokens {
                let mut l = Vec::new();
                n.next_token_logits(&file, gpu.as_ref(), &mut s, t, None, Some(&mut l)).unwrap();
                steps.push(l.iter().map(|x| x.to_bits()).collect());
            }
            Some(steps)
        };
        let own_cpu = decode(&net, None).unwrap();
        let Some(own_card) = decode(&net, Some(0)) else {
            return println!("SKIPPED — no GPU to place the model on");
        };
        assert_eq!(decode(&net, Some(u64::MAX / 2)).unwrap(), own_card, "the control: at the model's own k, resident and copied agree");
        assert!(net.route_k(3).is_err(), "more experts than the model routes to is refused");
        assert!(net.route_k(0).is_err(), "no experts is refused");
        net.route_k(1).unwrap();
        assert!(net.moe_layers().iter().all(|m| m.used == 1), "every MoE layer runs its best one");
        assert_ne!(decode(&net, None).unwrap(), own_cpu, "on the CPU, one expert decodes as two do");
        let copied = decode(&net, Some(0)).unwrap();
        assert_ne!(copied, own_card, "on the card, one expert decodes as two do");
        let resident = decode(&net, Some(u64::MAX / 2)).unwrap();
        let first = resident.iter().zip(&copied).position(|(a, b)| a != b);
        assert_eq!(first, None, "at k 1, step {first:?}'s logits differ between experts resident and copied");
    }

    #[test]
    fn at_warp_three_a_prompt_attends_in_f16_unless_int8_wins_or_is_asked_for() {
        let _card = crate::gpu::card_alone();
        // Heads of 128 over an f16 cache, so the prompt attends on the tensor cores. Int8 was never
        // measured to win for this model, so level 3 attends in f16, as level 1 does, to its logits'
        // bits; asked to (set_int8_prompt_attn), its int8 scores move them from level 1's, not far.
        let mut rnd = xorshift(0x6015_0003_c4d0_0003);
        let (net, file) = tiny_qwen3_heads(&mut rnd, &[false, false], 1, 128, 128, 128);
        let tokens: Vec<u32> = (0..200).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let run = |level: u8, int8: bool| -> Option<Vec<f32>> {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).ok()?;
            if !gpu.has_int8_mma() || !gpu.warp(level).unwrap() {
                return None;
            }
            gpu.set_int8_prompt_attn(int8);
            gpu.begin_kv(256, true).unwrap();
            let mut s = net.session(256, KvType::F16);
            net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
            Some(gpu.on_card(tokens.len()).unwrap().0)
        };
        let Some(one) = run(1, false) else {
            return println!("SKIPPED — no GPU with mma over s8");
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let three = run(3, false).expect("the same card");
        assert_eq!(bits(&three), bits(&one), "level 3 attends in int8 where int8 was never measured to win");
        assert_eq!(bits(&run(1, true).expect("the same card")), bits(&one), "level 1 has no int8 attention to ask for");
        let three = run(3, true).expect("the same card");
        let worst = one.iter().zip(&three).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let top = one.iter().map(|x| x.abs()).fold(0f32, f32::max);
        assert!(worst > 0.0, "level 3 asked for int8 attention reads the prompt to level 1's logits: its scores are not int8");
        assert!(worst < 0.05 * top, "level 3's logits are {worst} from level 1's, whose largest is {top}");
    }

    /// G19's level-4 half on the card: at warp level 4 with each layer's static clips (the amax a
    /// calibration over the prompt itself finds, so nothing saturates), every add-and-norm feeding
    /// Q/K/V or gate/up rounds its tokens at the clip; the logits move from the per-token scales'
    /// (the static scale is in use) and keep their direction.
    #[test]
    fn at_warp_four_a_dense_prompt_rounds_each_norm_at_its_static_clip() {
        let _card = crate::gpu::card_alone();
        let mut rnd = xorshift(0x0019_c11b_0004_0001);
        let (net, file) = tiny_qwen3_heads(&mut rnd, &[false, false, false], 1, 256, 384, 128);
        let tokens: Vec<u32> = (0..200).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let mut amax: std::collections::BTreeMap<(usize, Site), f32> = Default::default();
        net.calibrate(&file, &tokens, 64, &mut |li: usize, seen: Seen<'_>| {
            if let Seen::Act(site, rows) = seen {
                let m = amax.entry((li, site)).or_insert(0.0);
                *m = rows.iter().fold(*m, |a, x| a.max(x.abs()));
            }
        })
        .unwrap();
        let run = |clips: bool| -> Option<(Vec<f32>, usize)> {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).ok()?;
            if !gpu.has_int8_mma() || !gpu.warp(4).unwrap() {
                return None;
            }
            let took = if clips { gpu.static_scales(|li, site| amax.get(&(li, site)).map(|a| a / 127.0)) } else { 0 };
            gpu.begin(256).unwrap();
            let mut s = net.session(256, KvType::F32);
            net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
            Some((gpu.on_card(tokens.len()).unwrap().0, took))
        };
        let Some((tokenwise, _)) = run(false) else {
            return println!("SKIPPED — no GPU with mma over s8");
        };
        let (fixed, took) = run(true).expect("the same card");
        let n = net.cfg.n_layer;
        assert_eq!(took, (n - 1) + n, "every add-and-norm before Q/K/V (layers 1 on) and before gate/up takes its clip");
        assert!(tokenwise != fixed, "the logits are the per-token scales': the static scale is not in use");
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let cos = dot(&tokenwise, &fixed) / (dot(&tokenwise, &tokenwise) * dot(&fixed, &fixed)).sqrt();
        println!("static clips: the logits' cosine with the per-token scales' is {cos:.5}");
        assert!(cos > 0.99, "the static clips' logits point away from the per-token scales': cosine {cos}");
    }

    /// Level 4's static clips beside rotated 4-bit rows on k alone: the rotated rows turn the f32
    /// norm, so the norm before Q/K/V must still write it. The logits move from the clips' without the
    /// rows (k reads them) and keep their direction.
    #[test]
    fn at_warp_four_static_clips_leave_the_norm_a_rotated_k_reads() {
        use crate::q4h::{rotate_and_round, RotatedQ4, MATRICES};
        let _card = crate::gpu::card_alone();
        let mut rnd = xorshift(0x0019_c11b_0004_0e0c);
        let (net, file) = tiny_qwen3_heads(&mut rnd, &[false, false], 1, 256, 384, 128);
        let tokens: Vec<u32> = (0..200).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let mut amax: std::collections::BTreeMap<(usize, Site), f32> = Default::default();
        net.calibrate(&file, &tokens, 64, &mut |li: usize, seen: Seen<'_>| {
            if let Seen::Act(site, rows) = seen {
                let m = amax.entry((li, site)).or_insert(0.0);
                *m = rows.iter().fold(*m, |a, x| a.max(x.abs()));
            }
        })
        .unwrap();
        let k_rows: Vec<Vec<u8>> = net.layers.iter().map(|l| rotate_and_round(&l.k, &file)).collect();
        let run = |four_k: bool| -> Option<Vec<f32>> {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).ok()?;
            if !gpu.has_int8_mma() || !gpu.warp(4).unwrap() {
                return None;
            }
            if four_k {
                let took = gpu
                    .rotated(|li, name| {
                        (name == "k" && MATRICES.contains(&name)).then(|| RotatedQ4 { bytes: &k_rows[li], rows: net.layers[li].k.rows, cols: net.layers[li].k.cols })
                    })
                    .unwrap();
                assert_eq!(took, net.cfg.n_layer, "every layer's k takes its rotated rows");
            }
            assert!(gpu.static_scales(|li, site| amax.get(&(li, site)).map(|a| a / 127.0)) > 0, "the clips are in use");
            gpu.begin(256).unwrap();
            let mut s = net.session(256, KvType::F32);
            net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
            Some(gpu.on_card(tokens.len()).unwrap().0)
        };
        let Some(plain) = run(false) else {
            return println!("SKIPPED — no GPU with mma over s8");
        };
        let four = run(true).expect("the same card");
        assert!(plain != four, "the prompt reads to the clips' logits without the rows, so k's int4 GEMM is not in use");
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let cos = dot(&plain, &four) / (dot(&plain, &plain) * dot(&four, &four)).sqrt();
        println!("static clips with a rotated k: cosine {cos:.4} with the clips' logits without it");
        assert!(cos > 0.9, "a rotated k beside the static clips points away from the clips alone: cosine {cos}");
    }

    /// Level 8's decode: with rotated 4-bit rows on the card, one token at a time multiplies q, k, v,
    /// o, gate and up as those rows, and so does a chunk below GEMM_MIN (a speculation's verify): each
    /// one's logits are not its own without the rows, and point the same way.
    #[test]
    fn at_level_eight_decode_and_a_small_chunk_read_the_rotated_4_bit_rows() {
        use crate::q4h::{rotate_and_round, RotatedQ4, MATRICES};
        let _card = crate::gpu::card_alone();
        let mut rnd = xorshift(0x0023_4ada_dec0_0008);
        let (net, file) = tiny_qwen3_heads(&mut rnd, &[false, false], 1, 256, 384, 128);
        let tokens: Vec<u32> = (0..30).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let rot: Vec<Vec<Vec<u8>>> = net
            .layers
            .iter()
            .map(|l| {
                let Ffn::Dense { gate, up, down } = &l.ffn else { unreachable!("a dense model") };
                [l.q, l.k, l.v, l.o, *gate, *up, *down].iter().map(|m| rotate_and_round(m, &file)).collect()
            })
            .collect();
        let shapes: Vec<Vec<(usize, usize)>> = net
            .layers
            .iter()
            .map(|l| {
                let Ffn::Dense { gate, up, down } = &l.ffn else { unreachable!("a dense model") };
                [l.q, l.k, l.v, l.o, *gate, *up, *down].iter().map(|m| (m.rows, m.cols)).collect()
            })
            .collect();
        // (rotated rows, chunk): chunk 1 is one token at a time; the cache's keys and the logits.
        let run = |four: bool, chunk: usize| -> Option<(Vec<f32>, Vec<Vec<f32>>)> {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).ok()?;
            if !gpu.has_int8_mma() || !gpu.warp(1).unwrap() {
                return None;
            }
            if four {
                let took = gpu
                    .rotated(|li, name| {
                        let i = MATRICES.iter().position(|n| *n == name)?;
                        let (rows, cols) = shapes[li][i];
                        Some(RotatedQ4 { bytes: &rot[li][i], rows, cols })
                    })
                    .unwrap();
                assert_eq!(took, 6 * net.cfg.n_layer);
            }
            gpu.begin(64).unwrap();
            let mut s = net.session(64, KvType::F32);
            if chunk == 1 {
                for &t in &tokens {
                    net.next_token(&file, Some(&gpu), &mut s, t).unwrap();
                }
            } else {
                net.prefill_gpu(&file, &gpu, &mut s, &tokens, chunk).unwrap();
            }
            let (logits, kc, _) = gpu.on_card(tokens.len()).unwrap();
            Some((logits, kc))
        };
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let cos = |a: &[f32], b: &[f32]| dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
        for (what, chunk) in [("decode", 1), ("chunks of 5", 5)] {
            let Some((plain, _)) = run(false, chunk) else {
                return println!("SKIPPED — no GPU with mma over s8");
            };
            let (four, _) = run(true, chunk).expect("the same card");
            assert!(four != plain, "{what}: the logits with rotated rows are those without: the 4-bit rows are not in use");
            let c = cos(&plain, &four);
            println!("level 8, {what}: cosine {c:.4} with the logits without the 4-bit rows");
            assert!(c > 0.5, "{what}: the 4-bit logits point away from the 8-bit ones, cosine {c}");
        }
    }

    /// Level 10's 4-bit decode body (G23, `q4_body::Q4Body` on the card through `Gpu::q4_body`): every
    /// layer's seven matrices take their rotated rows from the sidecar, down included. Decode then
    /// multiplies down as its 4-bit rows too: its logits move from level 8's (the same body less down)
    /// and keep their direction. The prompt keeps down int8 (the body is decode's): a prompt read in
    /// chunks of 64 gives level 8's logits to the bit. (A chunk under GEMM_MIN, like a speculation's
    /// verify, multiplies as decode does, as at level 8.)
    #[test]
    fn at_level_ten_decode_reads_the_whole_4_bit_body_and_the_prompt_keeps_down_int8() {
        use crate::warp_pack::{Fingerprint, Sidecar, Writer};
        let _card = crate::gpu::card_alone();
        let mut rnd = xorshift(0x0023_4ada_b0d7_0010);
        let (net, file) = tiny_qwen3_heads(&mut rnd, &[false, false], 1, 256, 384, 128);
        let tokens: Vec<u32> = (0..200).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let dir = std::env::temp_dir().join(format!("lemur-l10q-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = Fingerprint { bytes: file.len() as u64, hash: 10 };
        let mut w = Writer::create(&path, fp).unwrap();
        w.section(crate::q4h::SECTION, |s| crate::q4h::fill(&net, &file, s)).unwrap();
        w.finish().unwrap();
        let body = crate::q4_body::Q4Body::new(Sidecar::open(&path, fp).unwrap(), &net).unwrap().expect("the section is there");
        let p_side = Sidecar::open(&path, fp).unwrap();
        let p = crate::q4h::ProjQ4H::read(&p_side).unwrap().expect("the section is there");
        // (level 10: the whole body; else level 8's six), then decode one token at a time (chunk 1)
        // or read the prompt in chunks: the last logits.
        let run = |ten: bool, chunk: usize| -> Option<Vec<f32>> {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).ok()?;
            if !gpu.has_int8_mma() || !gpu.warp(1).unwrap() {
                return None;
            }
            let took = if ten { gpu.q4_body(&body).unwrap() } else { gpu.rotated_from(&p).unwrap() };
            assert_eq!(took, if ten { 7 } else { 6 } * net.cfg.n_layer, "level {}: matrices that took their rows", if ten { 10 } else { 8 });
            gpu.begin(256).unwrap();
            let mut s = net.session(256, KvType::F32);
            if chunk == 1 {
                for &t in &tokens[..30] {
                    net.next_token(&file, Some(&gpu), &mut s, t).unwrap();
                }
            } else {
                // 3 chunks of 64, each at or over GEMM_MIN: a smaller one multiplies as decode does.
                net.prefill_gpu(&file, &gpu, &mut s, &tokens[..192], chunk).unwrap();
            }
            Some(gpu.on_card(if chunk == 1 { 30 } else { 192 }).unwrap().0)
        };
        let Some(eight) = run(false, 1) else {
            std::fs::remove_dir_all(&dir).ok();
            return println!("SKIPPED — no GPU with mma over s8");
        };
        let ten = run(true, 1).expect("the same card");
        let (p8, p10) = (run(false, 64).expect("the same card"), run(true, 64).expect("the same card"));
        std::fs::remove_dir_all(&dir).ok();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let c = dot(&eight, &ten) / (dot(&eight, &eight) * dot(&ten, &ten)).sqrt();
        println!("level 10 decode: cosine {c:.4} with level 8's");
        assert!(ten != eight, "level 10's decode gives level 8's logits: down's 4-bit rows are not in use");
        assert!(c > 0.5, "level 10's decode points away from level 8's: cosine {c}");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        assert!(bits(&p10) == bits(&p8), "level 10's prompt is not level 8's: down left int8 in the prompt");
    }

    /// Level 8's wiring: the rotated rows `warp-pack` writes to a `.warp` sidecar reach the card as
    /// packed. A prompt read over the sidecar's six matrices a layer gives the bits of one read over
    /// the same rows handed straight from `rotate_and_round`, and not level 1's.
    #[test]
    fn a_sidecars_rotated_4_bit_rows_reach_the_card_as_the_packer_wrote_them() {
        use crate::q4h::{rotate_and_round, ProjQ4H, RotatedQ4, MATRICES};
        use crate::warp_pack::{Fingerprint, Sidecar, Writer};
        let _card = crate::gpu::card_alone();
        let mut rnd = xorshift(0x0023_4ada_517e_0008);
        let (net, file) = tiny_qwen3_heads(&mut rnd, &[false, false], 1, 256, 384, 128);
        let tokens: Vec<u32> = (0..200).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let dir = std::env::temp_dir().join(format!("lemur-l8-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = Fingerprint { bytes: file.len() as u64, hash: 8 };
        let mut w = Writer::create(&path, fp).unwrap();
        w.section(crate::q4h::SECTION, |s| crate::q4h::fill(&net, &file, s)).unwrap();
        w.finish().unwrap();
        let side = Sidecar::open(&path, fp).unwrap();
        let p = ProjQ4H::read(&side).unwrap().expect("the section is there");
        let direct: Vec<Vec<Vec<u8>>> = net
            .layers
            .iter()
            .map(|l| {
                let Ffn::Dense { gate, up, down } = &l.ffn else { unreachable!("a dense model") };
                [l.q, l.k, l.v, l.o, *gate, *up, *down].iter().map(|m| rotate_and_round(m, &file)).collect()
            })
            .collect();
        // 0: level 1 alone; 1: the sidecar's rows; 2: rotate_and_round's, handed over by name.
        let run = |how: u8| -> Option<(Vec<f32>, usize)> {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).ok()?;
            if !gpu.has_int8_mma() || !gpu.warp(1).unwrap() {
                return None;
            }
            let took = match how {
                1 => gpu.rotated_from(&p).unwrap(),
                2 => gpu
                    .rotated(|li, name| {
                        let i = MATRICES.iter().position(|n| *n == name)?;
                        let m = p.get(li, name)?;
                        Some(RotatedQ4 { bytes: &direct[li][i], rows: m.rows, cols: m.cols })
                    })
                    .unwrap(),
                _ => 0,
            };
            gpu.begin(256).unwrap();
            let mut s = net.session(256, KvType::F32);
            net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
            Some((gpu.on_card(tokens.len()).unwrap().0, took))
        };
        let Some((one, _)) = run(0) else {
            std::fs::remove_dir_all(&dir).ok();
            return println!("SKIPPED — no GPU with mma over s8");
        };
        let ((packed, took), (handed, _)) = (run(1).expect("the same card"), run(2).expect("the same card"));
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(took, 6 * net.cfg.n_layer, "q, k, v, o, gate and up of every layer come from the sidecar, and down does not");
        assert!(packed != one, "the prompt reads to level 1's logits: the sidecar's rows are not in use");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        assert!(bits(&packed) == bits(&handed), "the sidecar's rows give other logits than the same rows handed straight to the card");
    }

    /// G23 on the card: q, k, v, o, gate and up given as rotated 4-bit rows, one at a time and then
    /// all together, move a prompt's logits from warp level 1's (the int4 GEMM is in use) and keep
    /// their direction; down keeps its int8 copy. Direction, not size: this tiny random model's
    /// logits run to the hundreds and 4-bit tokens move them by tens, while a matmul fed the wrong
    /// vector, or none (`quant_q4h` zeroing its tokens), takes one matrix alone under 0.9.
    #[test]
    fn rotated_4_bit_projections_read_a_prompt_on_int4_tensor_cores_and_down_stays_int8() {
        use crate::q4h::{rotate_and_round, RotatedQ4, MATRICES};
        let _card = crate::gpu::card_alone();
        let mut rnd = xorshift(0x0023_4ada_317e_0008);
        let (net, file) = tiny_qwen3_heads(&mut rnd, &[false, false], 1, 256, 384, 128);
        let tokens: Vec<u32> = (0..200).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let mats = |li: usize| -> [Mat; 7] {
            let l = &net.layers[li];
            let Ffn::Dense { gate, up, down } = &l.ffn else { unreachable!("a dense model") };
            [l.q, l.k, l.v, l.o, *gate, *up, *down]
        };
        let rot: Vec<Vec<Vec<u8>>> = (0..net.cfg.n_layer).map(|li| mats(li).iter().map(|m| rotate_and_round(m, &file)).collect()).collect();
        // Which matrices get rotated rows: None, none; Some(""), all of them; Some(name), that one.
        let run = |four: Option<&str>| -> Option<(Vec<f32>, usize)> {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).ok()?;
            if !gpu.has_int8_mma() || !gpu.warp(1).unwrap() {
                return None;
            }
            let took = if let Some(only) = four {
                gpu.rotated(|li, name| {
                    if !only.is_empty() && only != name {
                        return None;
                    }
                    let i = MATRICES.iter().position(|n| *n == name)?;
                    let m = mats(li)[i];
                    Some(RotatedQ4 { bytes: &rot[li][i], rows: m.rows, cols: m.cols })
                })
                .unwrap()
            } else {
                0
            };
            gpu.begin(256).unwrap();
            let mut s = net.session(256, KvType::F32);
            net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
            Some((gpu.on_card(tokens.len()).unwrap().0, took))
        };
        let Some((one, _)) = run(None) else {
            return println!("SKIPPED — no GPU with mma over s8");
        };
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let cos = |b: &[f32]| dot(&one, b) / (dot(&one, &one) * dot(b, b)).sqrt();
        for name in ["q", "k", "v", "o", "gate", "up"] {
            let (four, took) = run(Some(name)).expect("the same card");
            assert_eq!(took, net.cfg.n_layer, "{name}: every layer takes its rotated rows");
            assert!(one != four, "{name}: the prompt reads to level 1's logits, so its int4 GEMM is not in use");
            let c = cos(&four);
            println!("rotated 4-bit {name} alone: cosine {c:.4} with level 1's logits");
            assert!(c > 0.9, "{name} alone: the 4-bit logits point away from level 1's, cosine {c}");
        }
        let (four, took) = run(Some("")).expect("the same card");
        assert_eq!(took, 6 * net.cfg.n_layer, "q, k, v, o, gate and up take rotated rows in every layer, and down does not");
        let c = cos(&four);
        println!("rotated 4-bit, all six: cosine {c:.4} with level 1's logits");
        assert!(c > 0.5, "all six: the 4-bit logits point away from level 1's, cosine {c}");
    }

    #[test]
    fn under_warp_an_expert_multiplies_its_rows_as_a_dense_matrix_does() {
        let _card = crate::gpu::card_alone();
        // One expert a MoE layer, chosen with weight 1: the layer is a dense FFN with that expert's
        // matrices. Under warp a dense matrix multiplies as int8 rows with a scale a row, and so must an
        // expert, resident or copied for the chunk: the prompt's logits are the same bits either way.
        let mut rnd = xorshift(0x9606_e8e7_0000_0006);
        let (mut net, file) = tiny_qwen3_shaped(&mut rnd, &[true, false, true], 1, 128, 128);
        let mut dense = tiny_qwen3_shaped(&mut xorshift(1), &[false, false, false], 1, 128, 128).0;
        for (l, d) in net.layers.iter_mut().zip(dense.layers.iter_mut()) {
            *d = Layer { attn_norm: l.attn_norm, q: l.q, k: l.k, v: l.v, o: l.o, q_norm: l.q_norm, k_norm: l.k_norm, ffn_norm: l.ffn_norm, ffn: match &mut l.ffn {
                Ffn::Moe(m) => {
                    m.used = 1;
                    Ffn::Dense { gate: m.gate, up: m.up, down: m.down }
                }
                Ffn::Dense { gate, up, down } => Ffn::Dense { gate: *gate, up: *up, down: *down },
            } };
        }
        (dense.embed, dense.out_norm, dense.lm_head) = (net.embed, net.out_norm, net.lm_head);
        let tokens: Vec<u32> = (0..200).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let run = |n: &Qwen3, budget: Option<u64>| -> Option<Vec<u32>> {
            let mut gpu = Gpu::place(&file, n, n.cfg.n_layer, true).ok()?;
            if !gpu.has_int8_mma() {
                return None;
            }
            if let Some(b) = budget {
                gpu.cache_experts(b, None).unwrap();
            }
            assert!(gpu.warp(1).unwrap(), "warp takes");
            gpu.begin(256).unwrap();
            let mut s = n.session(256, KvType::F32);
            n.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
            Some(gpu.on_card(tokens.len()).unwrap().0.iter().map(|x| x.to_bits()).collect())
        };
        let Some(want) = run(&dense, None) else {
            return println!("SKIPPED — no GPU with mma over s8");
        };
        for (how, budget) in [("copied", 0), ("resident", u64::MAX / 2)] {
            let got = run(&net, Some(budget)).expect("the same card");
            let first = got.iter().zip(&want).position(|(a, b)| a != b);
            assert_eq!(first, None, "the expert {how}: the logits leave the dense twin's at {first:?}");
        }
    }

    #[test]
    fn a_model_with_experts_reads_a_prompt_to_the_same_bits_in_chunks_of_984_1024_or_1312() {
        // The 30B's prompt chunk may be any size from GEMM_MIN on without moving a bit: each row's
        // sums run in one order whatever the chunk around it. An f16 cache, as the 30B reads with;
        // 2 000 tokens, so the sizes cut the prompt in different places: 984+984+32, 1024+976, 1312+688.
        // Its one-token-at-a-time control decodes host-free spans as graphs: it holds the card alone.
        let _card = crate::gpu::card_alone();
        let mut rnd = xorshift(0x0984_1024_c0de_0030);
        let (net, file) = tiny_qwen3(&mut rnd, &[true, false, true]);
        let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g,
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        assert!(gpu.can_prefill(), "a Q8_0 model with experts wholly in VRAM");
        assert!(!gpu.int8_prompt(), "a model with experts reads its prompt in f32");
        assert!(!gpu.tensor_prompt_attn(), "a model with experts attends in f32 unless warp is on: its text stays the default's");
        let tokens: Vec<u32> = (0..2000).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let run = |chunk: usize| {
            gpu.begin_kv(2048, true).unwrap();
            let mut s = net.session(2048, KvType::F32);
            let next = if chunk == 0 {
                tokens.iter().fold(0, |_, &t| net.next_token(&file, Some(&gpu), &mut s, t).unwrap())
            } else {
                net.prefill_gpu(&file, &gpu, &mut s, &tokens, chunk).unwrap()
            };
            (next, gpu.on_card(tokens.len()).unwrap())
        };
        let (want, (logits, kc, vc)) = run(1024);
        // The control: one token at a time sums in decode's order, and this comparison sees it.
        let (_, (l1, _, _)) = run(0);
        assert!(bits(&l1) != bits(&logits), "one token at a time gave chunks of 1024's very bits: the comparison sees nothing");
        for chunk in [984, 1312] {
            let (got, (l2, k2, v2)) = run(chunk);
            assert_eq!(got, want, "chunks of {chunk}: the next token");
            assert!(bits(&l2) == bits(&logits), "chunks of {chunk}: the last logits differ from chunks of 1024");
            for li in 0..kc.len() {
                assert!(bits(&k2[li]) == bits(&kc[li]), "chunks of {chunk}: layer {li}'s keys differ from chunks of 1024");
                assert!(bits(&v2[li]) == bits(&vc[li]), "chunks of {chunk}: layer {li}'s values differ from chunks of 1024");
            }
            println!("chunks of {chunk}: the logits and every layer's keys and values are chunks of 1024's bits");
        }
    }

    #[test]
    fn a_card_with_an_f16_cache_holds_the_f32_values_rounded_and_reads_chunks_as_one_token_at_a_time() {
        let _card = crate::gpu::card_alone();
        let mut rnd = xorshift(0x0f16_ca5e_d00d_b10b);
        let (net, file) = tiny_qwen3(&mut rnd, &[false, false, false]);
        let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
            Ok(g) => g,
            Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
        };
        let tokens: Vec<u32> = (0..1100).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let run = |kv16: bool, chunk: usize| {
            gpu.begin_kv(1152, kv16).unwrap();
            let mut s = net.session(1152, KvType::F32);
            let next = if chunk == 0 {
                tokens.iter().fold(0, |_, &t| net.next_token(&file, Some(&gpu), &mut s, t).unwrap())
            } else {
                net.prefill_gpu(&file, &gpu, &mut s, &tokens, chunk).unwrap()
            };
            (next, gpu.on_card(tokens.len()).unwrap())
        };
        // The first layer's K and V come from the embeddings alone, so the f16 cache holds exactly
        // the f32 cache's values rounded to nearest even: an f32 cache in disguise fails here.
        let (_, (_, k32, v32)) = run(false, 0);
        let (want, (logits, k16, v16)) = run(true, 0);
        let round = |a: &[f32]| a.iter().map(|&x| half::f16::from_f32(x).to_f32().to_bits()).collect::<Vec<u32>>();
        assert!(bits(&k16[0]) == round(&k32[0]), "layer 0's f16 keys are not the f32 keys rounded");
        assert!(bits(&v16[0]) == round(&v32[0]), "layer 0's f16 values are not the f32 values rounded");
        assert!(bits(&k16[0]) != bits(&k32[0]), "the f16 cache holds the f32 keys unrounded");
        // A chunk below GEMM_MIN reads the f16 cache as a token at a time does, to the bit; from it
        // on, the same token and every value within CHUNK_TOL_F16.
        for chunk in [5, 64] {
            let (got, (l2, k2, v2)) = run(true, chunk);
            assert_eq!(got, want, "f16, chunks of {chunk}: the next token");
            let mut worst = rel_err(&l2, &logits);
            for li in 0..k16.len() {
                worst = worst.max(rel_err(&k2[li], &k16[li])).max(rel_err(&v2[li], &v16[li]));
            }
            println!("f16, chunks of {chunk}: largest difference from one token at a time {worst:.3e} of the largest value");
            if chunk < crate::gpu::GEMM_MIN {
                assert!(bits(&l2) == bits(&logits), "f16, chunks of {chunk}: the last logits differ from one token at a time");
                for li in 0..k16.len() {
                    assert!(bits(&k2[li]) == bits(&k16[li]), "f16, chunks of {chunk}: layer {li}'s keys differ");
                    assert!(bits(&v2[li]) == bits(&v16[li]), "f16, chunks of {chunk}: layer {li}'s values differ");
                }
            } else {
                let tol = if gpu.int8_prompt() { CHUNK_TOL_INT8_F16 } else { CHUNK_TOL_F16 };
                assert!(worst <= tol, "f16, chunks of {chunk}: logits or cache {worst:.3e} away from one token at a time");
            }
        }
    }

    /// How far a CPU prompt read with 8-bit activations may land from decode's f32 activations, as a
    /// share of the largest value, on the tiny random model: measured at 3.1e-2 with an f32 cache
    /// and 2.4e-2 with an f16 one (2026-12-09), given about half as much again.
    const Q8_PROMPT_TOL: f32 = 0.05;

    #[test]
    fn a_session_holds_no_host_cache_until_a_layer_runs_on_the_cpu() {
        let mut rnd = xorshift(0x0c0f_fee5_ca5e_0001);
        let (net, file) = tiny_qwen3(&mut rnd, &[false, false, false]);
        let tokens: Vec<u32> = (0..19).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let kvd = net.cfg.n_kv * net.cfg.head_dim;
        for (kv, bytes) in [(KvType::F32, 4), (KvType::F16, 2)] {
            let mut s = net.session(64, kv);
            assert_eq!(s.cache_bytes(), 0, "{kv:?}: a session before any CPU layer runs");
            net.prefill(&file, &mut s, &tokens, 8).unwrap();
            let full = net.cfg.n_layer * (k_cache_len(64, kvd) + 64 * kvd) * bytes;
            assert_eq!(s.cache_bytes(), full, "{kv:?}: every layer read on the CPU holds its whole cache");
        }
    }

    /// --warp level 3 (G15): a prompt chunk's scores come from int8 queries and centred int8 keys.
    /// With either cache, its attention is the same bits on the pool and on a team; it differs from
    /// level 1's (the int8 scores are in use) by no more than int8's noise on the weights.
    #[test]
    fn warp_three_scores_a_chunk_in_int8_close_to_level_one() {
        if !quant::Packed8::available() {
            return println!("SKIPPED — no AVX-VNNI for the int8 scores");
        }
        let mut rnd = xorshift(0x0015_c0a1_e5ce_0003);
        let mut f = move || (rnd() % 20001) as f32 * 1e-4 - 1.0;
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        let s = Heads { hd: 128, nh: 16, nkv: 8 };
        let (kvd, qd, cap, pos0, b) = (s.nkv * s.hd, s.nh * s.hd, 300, 71, 64);
        let kf: Vec<f32> = (0..k_cache_len(cap, kvd)).map(|_| f() + 2.0).collect();
        let vf: Vec<f32> = (0..cap * kvd).map(|_| f()).collect();
        let q: Vec<f32> = (0..b * qd).map(|_| 6.0 * f()).collect();
        fn check<E: KvElem>(q: &[f32], kc: &[E], vc: &[E], pos0: usize, b: usize, s: Heads, team: &crate::threads::Team) {
            let qd = s.nh * s.hd;
            let run = |level: u8, t: Option<&crate::threads::Team>| {
                let mut att = vec![f32::NAN; b * qd];
                attention_chunk_at(level, q, kc, vc, pos0, b, s, &mut att, t);
                att
            };
            let (one, three, three_team) = (run(1, None), run(3, None), run(3, Some(team)));
            let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            let name = std::any::type_name::<E>();
            assert!(bits(&three) == bits(&three_team), "{name}: level 3 on the pool and on a team differ");
            assert!(bits(&three) != bits(&one), "{name}: level 3 gave level 1's bits, so its int8 scores are not in use");
            let worst = one.iter().zip(&three).map(|(a, c)| (a - c).abs()).fold(0f32, f32::max);
            assert!(worst < 0.05, "{name}: level 3 is {worst} off level 1 at worst");
        }
        check::<f32>(&q, &kf, &vf, pos0, b, s, &team);
        let (kh, vh): (Vec<f16>, Vec<f16>) = (kf.iter().map(|&x| f16::from_f32(x)).collect(), vf.iter().map(|&x| f16::from_f32(x)).collect());
        check::<f16>(&q, &kh, &vh, pos0, b, s, &team);
    }

    /// --warp level 3's int8 scores are held on the CPU prompt: unless --warp-int8-attn asks for them
    /// (the process starts held), a level-3 chunk is level 1's bits, as is level 6's but for its own
    /// softmax; asked for, it is the int8 chunk `attention_chunk_at` gives. Either cache, on the pool
    /// and on a team.
    #[test]
    fn warp_three_holds_its_int8_scores_on_the_cpu_prompt_unless_asked_for() {
        assert!(!CPU_INT8_ATTN.load(std::sync::atomic::Ordering::Relaxed), "the CPU prompt starts with its int8 scores on");
        if !quant::Packed8::available() {
            return println!("SKIPPED — no AVX-VNNI for the int8 scores");
        }
        let mut rnd = xorshift(0x0015_401d_0003_c9a0);
        let mut f = move || (rnd() % 20001) as f32 * 1e-4 - 1.0;
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        let s = Heads { hd: 128, nh: 16, nkv: 8 };
        let (kvd, qd, cap, pos0, b) = (s.nkv * s.hd, s.nh * s.hd, 300, 71, 64);
        let kf: Vec<f32> = (0..k_cache_len(cap, kvd)).map(|_| f() + 2.0).collect();
        let vf: Vec<f32> = (0..cap * kvd).map(|_| f()).collect();
        let q: Vec<f32> = (0..b * qd).map(|_| 6.0 * f()).collect();
        let (kh, vh): (Vec<f16>, Vec<f16>) = (kf.iter().map(|&x| f16::from_f32(x)).collect(), vf.iter().map(|&x| f16::from_f32(x)).collect());
        fn check<E: KvElem>(q: &[f32], kc: &[E], vc: &[E], pos0: usize, b: usize, s: Heads, team: &crate::threads::Team) {
            let qd = s.nh * s.hd;
            let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            let name = std::any::type_name::<E>();
            for t in [None, Some(team)] {
                let at = |level: u8| {
                    let mut att = vec![f32::NAN; b * qd];
                    attention_chunk_at(level, q, kc, vc, pos0, b, s, &mut att, t);
                    bits(&att)
                };
                let gear = |level: u8, int8: bool| {
                    let mut att = vec![f32::NAN; b * qd];
                    attention_chunk_gear(level, int8, q, kc, vc, pos0, b, s, &mut att, t);
                    bits(&att)
                };
                let team = t.is_some();
                assert!(gear(3, false) == at(1), "{name}, team {team}: level 3 held is not level 1's bits");
                assert!(gear(3, true) == at(3), "{name}, team {team}: level 3 asked for is not the int8 chunk");
                assert!(gear(3, true) != gear(3, false), "{name}, team {team}: asking for int8 scores changed nothing");
                assert!(gear(6, false) != gear(6, true), "{name}, team {team}: level 6 held still takes int8 scores");
            }
        }
        check::<f32>(&q, &kf, &vf, pos0, b, s, &team);
        check::<f16>(&q, &kh, &vh, pos0, b, s, &team);
    }

    /// --warp levels 3 and 9 round the prompt's keys and values, not decode's: one query (a decode
    /// step) would round every key and value in the cache again, every layer, every token, for one
    /// score row, and the card's decode never takes them either. So decode at level 3 has level 1's
    /// bits and at level 9 level 8's, with either cache, while a chunk of two queries still differs.
    #[test]
    fn decode_keeps_the_scores_and_sums_of_the_level_below_int8_attention() {
        if !quant::Packed8::available() {
            return println!("SKIPPED — no AVX-VNNI for the int8 scores");
        }
        let mut rnd = xorshift(0x0015_dec0_de00_0003);
        let mut f = move || (rnd() % 20001) as f32 * 1e-4 - 1.0;
        let s = Heads { hd: 128, nh: 16, nkv: 8 };
        let (kvd, qd, cap, pos0) = (s.nkv * s.hd, s.nh * s.hd, 300, 211);
        let kf: Vec<f32> = (0..k_cache_len(cap, kvd)).map(|_| f() + 2.0).collect();
        let vf: Vec<f32> = (0..cap * kvd).map(|_| f()).collect();
        let q: Vec<f32> = (0..2 * qd).map(|_| 6.0 * f()).collect();
        fn check<E: KvElem>(q: &[f32], kc: &[E], vc: &[E], pos0: usize, s: Heads) {
            let qd = s.nh * s.hd;
            let run = |level: u8, b: usize| {
                let mut att = vec![f32::NAN; b * qd];
                attention_chunk_at(level, &q[..b * qd], kc, vc, pos0, b, s, &mut att, None);
                att.iter().map(|x| x.to_bits()).collect::<Vec<u32>>()
            };
            let name = std::any::type_name::<E>();
            assert!(run(3, 1) == run(1, 1), "{name}: level 3's decode is not level 1's bits: it rounds the cache's keys for one query");
            assert!(run(9, 1) == run(8, 1), "{name}: level 9's decode is not level 8's bits: it rounds the cache's values for one query");
            assert!(run(3, 2) != run(1, 2), "{name}: a chunk of two at level 3 gave level 1's bits, so the prompt lost its int8 scores");
            assert!(run(9, 2) != run(8, 2), "{name}: a chunk of two at level 9 gave level 8's bits, so the prompt lost its int8 sums");
        }
        check::<f32>(&q, &kf, &vf, pos0, s);
        let (kh, vh): (Vec<f16>, Vec<f16>) = (kf.iter().map(|&x| f16::from_f32(x)).collect(), vf.iter().map(|&x| f16::from_f32(x)).collect());
        check::<f16>(&q, &kh, &vh, pos0, s);
    }

    /// --warp level 9 (G15 W-L9a): a prompt chunk's weighted sums are u8 P x i8 V. With either cache
    /// its attention is the same bits on the pool and on a team; it differs from level 8's (the
    /// integer sums are in use) by no more than their rounding; and a head size that is no multiple
    /// of 8 keeps level 8's bits, where the kernel does not run.
    #[test]
    fn warp_nine_sums_a_chunk_as_u8_weights_times_i8_values_close_to_level_eight() {
        if !quant::Packed8::available() {
            return println!("SKIPPED — no AVX-VNNI for the int8 sums");
        }
        let mut rnd = xorshift(0x0015_9c0a_e5ce_0009);
        let mut f = move || (rnd() % 20001) as f32 * 1e-4 - 1.0;
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        #[allow(clippy::too_many_arguments)]
        fn run<E: KvElem>(level: u8, q: &[f32], kc: &[E], vc: &[E], pos0: usize, b: usize, s: Heads, t: Option<&crate::threads::Team>) -> Vec<f32> {
            let mut att = vec![f32::NAN; b * s.nh * s.hd];
            attention_chunk_at(level, q, kc, vc, pos0, b, s, &mut att, t);
            att
        }
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for (hd, nh, nkv) in [(128, 16, 8), (20, 3, 1)] {
            let s = Heads { hd, nh, nkv };
            let (kvd, qd, cap, pos0, b) = (s.nkv * s.hd, s.nh * s.hd, 300, 71, 64);
            let kf: Vec<f32> = (0..k_cache_len(cap, kvd)).map(|_| f() + 2.0).collect();
            let vf: Vec<f32> = (0..cap * kvd).map(|_| f()).collect();
            let q: Vec<f32> = (0..b * qd).map(|_| 6.0 * f()).collect();
            let (kh, vh): (Vec<f16>, Vec<f16>) = (kf.iter().map(|&x| f16::from_f32(x)).collect(), vf.iter().map(|&x| f16::from_f32(x)).collect());
            let check = |name: &str, eight: Vec<f32>, nine: Vec<f32>, nine_team: Vec<f32>| {
                assert!(bits(&nine) == bits(&nine_team), "hd {hd}, {name}: level 9 on the pool and on a team differ");
                if hd % 8 != 0 {
                    assert!(bits(&nine) == bits(&eight), "hd {hd}, {name}: level 9 left level 8's bits where its kernel cannot run");
                    return;
                }
                assert!(bits(&nine) != bits(&eight), "hd {hd}, {name}: level 9 gave level 8's bits, so its int8 sums are not in use");
                let worst = eight.iter().zip(&nine).map(|(a, c)| (a - c).abs()).fold(0f32, f32::max);
                println!("hd {hd}, {name}: level 9 is {worst} off level 8 at worst");
                assert!(worst < PV_TOL, "hd {hd}, {name}: level 9 is {worst} off level 8 at worst");
            };
            check("f32 cache", run(8, &q, &kf, &vf, pos0, b, s, None), run(9, &q, &kf, &vf, pos0, b, s, None), run(9, &q, &kf, &vf, pos0, b, s, Some(&team)));
            check("f16 cache", run(8, &q, &kh, &vh, pos0, b, s, None), run(9, &q, &kh, &vh, pos0, b, s, None), run(9, &q, &kh, &vh, pos0, b, s, Some(&team)));
        }
    }

    /// Level 9's largest deviation from level 8 on `warp_nine_sums…`'s case, values in [-1, 1]:
    /// measured at 2.04e-2 with an f32 cache and 2.05e-2 with an f16 one, given twice that.
    const PV_TOL: f32 = 0.04;

    /// --warp level 6 (G15 W-L6a): a prompt chunk's softmax is `softmax_q`, the integer base-2
    /// exponential. With either cache, on the int8 path (hd 128) and off it (hd 20), its attention is
    /// the same bits on the pool and on a team, differs from level 5's (the integer exp2 is in use),
    /// and is within `SOFTQ_TOL` of it.
    #[test]
    fn warp_six_takes_a_chunks_softmax_through_the_integer_exp2_close_to_level_five() {
        let mut rnd = xorshift(0x0015_6e2a_e5ce_0006);
        let mut f = move || (rnd() % 20001) as f32 * 1e-4 - 1.0;
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        #[allow(clippy::too_many_arguments)]
        fn run<E: KvElem>(level: u8, q: &[f32], kc: &[E], vc: &[E], pos0: usize, b: usize, s: Heads, t: Option<&crate::threads::Team>) -> Vec<f32> {
            let mut att = vec![f32::NAN; b * s.nh * s.hd];
            attention_chunk_at(level, q, kc, vc, pos0, b, s, &mut att, t);
            att
        }
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for (hd, nh, nkv) in [(128, 16, 8), (20, 3, 1)] {
            let s = Heads { hd, nh, nkv };
            let (kvd, qd, cap, pos0, b) = (s.nkv * s.hd, s.nh * s.hd, 300, 71, 64);
            let kf: Vec<f32> = (0..k_cache_len(cap, kvd)).map(|_| f() + 2.0).collect();
            let vf: Vec<f32> = (0..cap * kvd).map(|_| f()).collect();
            let q: Vec<f32> = (0..b * qd).map(|_| 6.0 * f()).collect();
            let (kh, vh): (Vec<f16>, Vec<f16>) = (kf.iter().map(|&x| f16::from_f32(x)).collect(), vf.iter().map(|&x| f16::from_f32(x)).collect());
            let check = |name: &str, five: Vec<f32>, six: Vec<f32>, six_team: Vec<f32>| {
                assert!(bits(&six) == bits(&six_team), "hd {hd}, {name}: level 6 on the pool and on a team differ");
                assert!(bits(&six) != bits(&five), "hd {hd}, {name}: level 6 gave level 5's bits, so the integer exp2 is not in use");
                let worst = five.iter().zip(&six).map(|(a, c)| (a - c).abs()).fold(0f32, f32::max);
                println!("hd {hd}, {name}: level 6 is {worst} off level 5 at worst");
                assert!(worst < SOFTQ_TOL, "hd {hd}, {name}: level 6 is {worst} off level 5 at worst");
            };
            check("f32 cache", run(5, &q, &kf, &vf, pos0, b, s, None), run(6, &q, &kf, &vf, pos0, b, s, None), run(6, &q, &kf, &vf, pos0, b, s, Some(&team)));
            check("f16 cache", run(5, &q, &kh, &vh, pos0, b, s, None), run(6, &q, &kh, &vh, pos0, b, s, None), run(6, &q, &kh, &vh, pos0, b, s, Some(&team)));
        }
    }

    /// --warp level 10 (§3 [A], G15): a prompt chunk's softmax is `softmax_s`, the first-order
    /// exponential, and level 9's is still `softmax_q`. Row by row, the level's softmax gives those
    /// bits; with either cache, on the int8 path (hd 128) and off it (hd 20), level 10's attention is
    /// the same bits on the pool and on a team, differs from level 9's, and is within `SOFTS_TOL` of it.
    #[test]
    fn warp_ten_takes_a_chunks_softmax_through_the_first_order_exp2_and_nine_does_not() {
        let mut rnd = xorshift(0x0015_6e2a_e5ce_0010);
        let mut f = move || (rnd() % 20001) as f32 * 1e-4 - 1.0;
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let x: Vec<f32> = (0..300).map(|_| 8.0 * f()).collect();
        for (level, want) in [(9u8, softmax_q as fn(&mut [f32])), (10, softmax_s)] {
            let (mut got, mut w) = (x.clone(), x.clone());
            softmax_at(level)(&mut got);
            want(&mut w);
            assert!(bits(&got) == bits(&w), "level {level}'s row softmax is not the one it names");
        }
        let (mut q6, mut s10) = (x.clone(), x.clone());
        softmax_q(&mut q6);
        softmax_s(&mut s10);
        assert!(bits(&q6) != bits(&s10), "the case tells the two exponentials apart");
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        #[allow(clippy::too_many_arguments)]
        fn run<E: KvElem>(level: u8, q: &[f32], kc: &[E], vc: &[E], pos0: usize, b: usize, s: Heads, t: Option<&crate::threads::Team>) -> Vec<f32> {
            let mut att = vec![f32::NAN; b * s.nh * s.hd];
            attention_chunk_at(level, q, kc, vc, pos0, b, s, &mut att, t);
            att
        }
        for (hd, nh, nkv) in [(128, 16, 8), (20, 3, 1)] {
            let s = Heads { hd, nh, nkv };
            let (kvd, qd, cap, pos0, b) = (s.nkv * s.hd, s.nh * s.hd, 300, 71, 64);
            let kf: Vec<f32> = (0..k_cache_len(cap, kvd)).map(|_| f() + 2.0).collect();
            let vf: Vec<f32> = (0..cap * kvd).map(|_| f()).collect();
            let q: Vec<f32> = (0..b * qd).map(|_| 6.0 * f()).collect();
            let (kh, vh): (Vec<f16>, Vec<f16>) = (kf.iter().map(|&x| f16::from_f32(x)).collect(), vf.iter().map(|&x| f16::from_f32(x)).collect());
            let check = |name: &str, nine: Vec<f32>, ten: Vec<f32>, ten_team: Vec<f32>| {
                assert!(bits(&ten) == bits(&ten_team), "hd {hd}, {name}: level 10 on the pool and on a team differ");
                assert!(bits(&ten) != bits(&nine), "hd {hd}, {name}: level 10 gave level 9's bits, so the first-order exp2 is not in use");
                let worst = nine.iter().zip(&ten).map(|(a, c)| (a - c).abs()).fold(0f32, f32::max);
                println!("hd {hd}, {name}: level 10 is {worst} off level 9 at worst");
                assert!(worst < SOFTS_TOL, "hd {hd}, {name}: level 10 is {worst} off level 9 at worst");
            };
            check("f32 cache", run(9, &q, &kf, &vf, pos0, b, s, None), run(10, &q, &kf, &vf, pos0, b, s, None), run(10, &q, &kf, &vf, pos0, b, s, Some(&team)));
            check("f16 cache", run(9, &q, &kh, &vh, pos0, b, s, None), run(10, &q, &kh, &vh, pos0, b, s, None), run(10, &q, &kh, &vh, pos0, b, s, Some(&team)));
        }
    }

    /// Level 10's largest deviation from level 9 on `warp_ten_takes…`'s case, values in [-1, 1]:
    /// measured at 1.23e-2 (hd 20) to 2.06e-2 (hd 128, f32 cache), given twice that.
    const SOFTS_TOL: f32 = 0.042;

    /// Level 6's largest deviation from level 5 on `warp_six_takes…`'s case, values in [-1, 1]:
    /// measured at 9.7e-4 (hd 128, f32 cache) to 1.00e-3 (hd 128, f16), given twice that.
    const SOFTQ_TOL: f32 = 0.002;

    #[test]
    fn a_chunks_attention_is_each_querys_own_attention_bit_for_bit() {
        // Many queries, several spans of scores, query runs and key blocks cut short, a head size
        // with a tile and a remainder of the weighted sums: every output element must be the one
        // `attention` gives for that query alone, with either cache.
        let mut rnd = xorshift(0x5eed_a77e_0000_0001);
        let mut f = move || (rnd() % 20001) as f32 * 1e-4 - 1.0;
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        // Groups of 2 (the 0.6B's), 8 (the 30B's), 1 and 3: tiles of rows filled, cut short and
        // spanning queries; head sizes leaving no remainder, a remainder of eights, and one under eight.
        for (hd, nh, nkv) in [(128, 4, 2), (80, 6, 3), (128, 8, 1), (64, 2, 2), (20, 3, 1)] {
            let heads = Heads { hd, nh, nkv };
            let (kvd, qd, cap, pos0, b) = (nkv * hd, nh * hd, 200, 70, 61);
            let kf: Vec<f32> = (0..k_cache_len(cap, kvd)).map(|_| f()).collect();
            let vf: Vec<f32> = (0..cap * kvd).map(|_| f()).collect();
            let q: Vec<f32> = (0..b * qd).map(|_| f()).collect();
            fn check<E: KvElem>(q: &[f32], kc: &[E], vc: &[E], pos0: usize, b: usize, s: Heads, bits: &dyn Fn(&[f32]) -> Vec<u32>) {
                let qd = s.nh * s.hd;
                let mut got = vec![f32::NAN; b * qd];
                attention_chunk(q, kc, vc, pos0, b, s, &mut got, None);
                for i in 0..b {
                    let mut want = vec![0.0f32; qd];
                    attention(&q[i * qd..(i + 1) * qd], kc, vc, pos0 + i, s, &mut want, None);
                    let at = bits(&got[i * qd..(i + 1) * qd]).iter().zip(bits(&want)).position(|(a, b)| *a != b);
                    assert!(at.is_none(), "hd {}, {}: query {i} differs from its own attention, first at element {at:?}", s.hd, std::any::type_name::<E>());
                }
            }
            check::<f32>(&q, &kf, &vf, pos0, b, heads, &bits);
            let k16: Vec<f16> = kf.iter().map(|&x| f16::from_f32(x)).collect();
            let v16: Vec<f16> = vf.iter().map(|&x| f16::from_f32(x)).collect();
            check::<f16>(&q, &k16, &v16, pos0, b, heads, &bits);
        }
    }

    /// --warp level 1 (G20): every score of a prompt chunk is a chain of fused multiply-adds over the
    /// head's dimensions from -0, scaled; its softmax `softmax_warp`'s; every weighted sum a chain
    /// of fused multiply-adds over the positions from 0. The oracle is scalar `f32::mul_add` (one
    /// rounding, libm's) one query at a time over the cache's layout, not the SIMD kernels: the
    /// chunk must match it bit for bit, on the pool and on a team, with either cache, at head sizes
    /// with and without a remainder; and level 0 must not (its sums round twice a step).
    #[test]
    fn warp_one_fuses_every_multiply_add_of_a_chunks_attention_scores_and_sums() {
        if !fma_on(1) {
            return println!("SKIPPED — no AVX2 and FMA");
        }
        let mut rnd = xorshift(0x0020_f3a0_0000_0001);
        let mut f = move || (rnd() % 20001) as f32 * 1e-4 - 1.0;
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        /// Query `qi`'s attention at position `pos` over caches widened to f32 (`k_put`'s blocks,
        /// `v_put`'s head-major values), every multiply-add fused.
        fn fused(qi: &[f32], kc: &[f32], vc: &[f32], pos: usize, s: Heads) -> Vec<f32> {
            let Heads { hd, nh, nkv } = s;
            let (grp, kvd, n) = (nh / nkv, nkv * hd, pos + 1);
            let cap = vc.len() / kvd;
            let scale = 1.0 / (hd as f32).sqrt();
            let mut out = vec![0.0f32; nh * hd];
            for h in 0..nh {
                let kvh = h / grp;
                let mut row: Vec<f32> = (0..n)
                    .map(|t| {
                        let b = t / STEPS * kvd * STEPS + kvh * hd * STEPS + t % STEPS;
                        let acc = (0..hd).fold(-0.0f32, |acc, d| qi[h * hd + d].mul_add(kc[b + d * STEPS], acc));
                        acc * scale
                    })
                    .collect();
                softmax_warp(&mut row);
                for e in 0..hd {
                    out[h * hd + e] = row.iter().enumerate().fold(0.0f32, |acc, (t, w)| w.mul_add(vc[(kvh * cap + t) * hd + e], acc));
                }
            }
            out
        }
        for (hd, nh, nkv) in [(128, 4, 2), (80, 6, 3), (20, 3, 1)] {
            let s = Heads { hd, nh, nkv };
            let (kvd, qd, cap, pos0, b) = (nkv * hd, nh * hd, 160, 70, 40);
            let kf: Vec<f32> = (0..k_cache_len(cap, kvd)).map(|_| f()).collect();
            let vf: Vec<f32> = (0..cap * kvd).map(|_| f()).collect();
            let q: Vec<f32> = (0..b * qd).map(|_| f()).collect();
            let (kh, vh): (Vec<f16>, Vec<f16>) = (kf.iter().map(|&x| f16::from_f32(x)).collect(), vf.iter().map(|&x| f16::from_f32(x)).collect());
            let (kw, vw): (Vec<f32>, Vec<f32>) = (kh.iter().map(|x| x.to_f32()).collect(), vh.iter().map(|x| x.to_f32()).collect());
            fn run<E: KvElem>(level: u8, q: &[f32], kc: &[E], vc: &[E], pos0: usize, b: usize, s: Heads, t: Option<&crate::threads::Team>) -> Vec<f32> {
                let mut att = vec![f32::NAN; b * s.nh * s.hd];
                attention_chunk_at(level, q, kc, vc, pos0, b, s, &mut att, t);
                att
            }
            let want: Vec<f32> = (0..b).flat_map(|i| fused(&q[i * qd..(i + 1) * qd], &kf, &vf, pos0 + i, s)).collect();
            let want16: Vec<f32> = (0..b).flat_map(|i| fused(&q[i * qd..(i + 1) * qd], &kw, &vw, pos0 + i, s)).collect();
            for (how, t) in [("the pool", None), ("a team", Some(&team))] {
                let got = run(1, &q, &kf, &vf, pos0, b, s, t);
                let at = bits(&got).iter().zip(bits(&want)).position(|(a, w)| *a != w);
                assert!(at.is_none(), "hd {hd}, f32 cache, {how}: level 1 is not the fused reference, first at {at:?}");
                let got = run(1, &q, &kh, &vh, pos0, b, s, t);
                let at = bits(&got).iter().zip(bits(&want16)).position(|(a, w)| *a != w);
                assert!(at.is_none(), "hd {hd}, f16 cache, {how}: level 1 is not the fused reference, first at {at:?}");
            }
            assert!(bits(&run(0, &q, &kf, &vf, pos0, b, s, None)) != bits(&want), "hd {hd}: level 0 gave the fused bits");
        }
    }

    #[test]
    fn prepping_a_whole_chunk_at_once_leaves_the_bits_of_one_position_at_a_time() {
        // 37 positions from 5: they cross blocks of STEPS keys, and 37 is no multiple of a team of 4.
        fn check<E: KvElem>(team: Option<&crate::threads::Team>, how: &str) {
            let mut rnd = xorshift(0x9e37_79b9_7f4a_7c15);
            let mut f = || (rnd() % 2001) as f32 / 500.0 - 2.0;
            let s = Heads { hd: 16, nh: 4, nkv: 2 };
            let (qd, kvd, b, pos0, cap) = (s.nh * s.hd, s.nkv * s.hd, 37, 5, 48);
            assert!(cap % STEPS == 0 && pos0 + b <= cap && b % 4 != 0 && pos0 % STEPS != 0, "the positions straddle blocks");
            let q0: Vec<f32> = (0..b * qd).map(|_| f()).collect();
            let k0: Vec<f32> = (0..b * kvd).map(|_| f()).collect();
            let v: Vec<f32> = (0..b * kvd).map(|_| f()).collect();
            let qn: Vec<f32> = (0..s.hd).map(|_| f()).collect();
            let kn: Vec<f32> = (0..s.hd).map(|_| f()).collect();
            let ropes: Vec<Vec<(f32, f32)>> = (0..b).map(|i| rope_table_scaled(s.hd, pos0 + i, 1e6, None)).collect();
            let fresh = || (q0.clone(), k0.clone(), E::zeroed(k_cache_len(cap, kvd)), E::zeroed(cap * kvd));
            let (mut q1, mut k1, mut kc1, mut vc1) = fresh();
            for i in 0..b {
                let p = Prep { qn: &qn, kn: &kn, rope: &ropes[i], eps: 1e-6 };
                prep_and_put(&mut q1[i * qd..(i + 1) * qd], &mut k1[i * kvd..(i + 1) * kvd], &v[i * kvd..(i + 1) * kvd], &p, &mut kc1, &mut vc1, pos0 + i, s, None);
            }
            let (mut q2, mut k2, mut kc2, mut vc2) = fresh();
            prep_and_put_chunk(&mut q2, &mut k2, &v, &qn, &kn, &ropes, 1e-6, &mut kc2, &mut vc2, pos0, s, team);
            let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            let wide = |c: &[E]| {
                let mut w = vec![0.0f32; c.len()];
                E::widen_into(c, &mut w);
                bits(&w)
            };
            assert!(bits(&q1) == bits(&q2), "{how}: the queries differ from one position at a time");
            assert!(bits(&k1) == bits(&k2), "{how}: the keys differ from one position at a time");
            assert!(wide(&kc1) == wide(&kc2), "{how}: the key cache differs from one position at a time");
            assert!(wide(&vc1) == wide(&vc2), "{how}: the value cache differs from one position at a time");
        }
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        check::<f32>(None, "f32 cache, the pool");
        check::<f32>(Some(&team), "f32 cache, a team of 4");
        check::<f16>(None, "f16 cache, the pool");
        check::<f16>(Some(&team), "f16 cache, a team of 4");
    }

    #[test]
    fn a_chunk_read_on_a_team_leaves_the_bits_it_leaves_on_the_pool_and_one_token_at_a_time() {
        // Every layer of a 37-token chunk on a team of 4, which does not divide it: its norms, residual
        // adds and prep split by tokens must keep each row's own arithmetic, so the logits and the cache
        // are those of one token at a time (unpacked), and of the pool (packed, read in 8 bits).
        let mut rnd = xorshift(0x2545_f491_4f6c_dd1d);
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let same_cache = |a: &Session, b: &Session| match (&a.cache, &b.cache) {
            (Cache::F32 { k, v }, Cache::F32 { k: k1, v: v1 }) => k.iter().zip(k1).chain(v.iter().zip(v1)).all(|(a, b)| bits(a) == bits(b)),
            (Cache::F16 { k, v }, Cache::F16 { k: k1, v: v1 }) => k == k1 && v == v1,
            _ => false,
        };
        for moe in [&[false, false][..], &[false, true][..]] {
            let (net, file) = tiny_qwen3(&mut rnd, moe);
            let tokens: Vec<u32> = (0..37).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
            let packs = net.pack_for_cpu(&file);
            for kv in [KvType::F32, KvType::F16] {
                let read = |chunk: usize, packs: Option<&CpuPacks>, team: Option<&crate::threads::Team>| {
                    let mut s = net.session(64, kv);
                    let l = net.prefill_on(&file, &mut s, &tokens, chunk, packs, team).unwrap();
                    (l, s)
                };
                let (one, s1) = read(1, None, None);
                let (got, s37) = read(37, None, Some(&team));
                let at = bits(&got).iter().zip(bits(&one)).position(|(a, b)| *a != b);
                assert!(at.is_none(), "moe {moe:?}, {kv:?}: unpacked, 37 tokens on a team differ from one at a time, first at {at:?}");
                assert!(same_cache(&s37, &s1), "moe {moe:?}, {kv:?}: unpacked, the cache of 37 tokens on a team differs from one at a time");
                if let Some(p) = packs.as_ref() {
                    let (pool, sp) = read(37, Some(p), None);
                    let (on_team, st) = read(37, Some(p), Some(&team));
                    let at = bits(&on_team).iter().zip(bits(&pool)).position(|(a, b)| *a != b);
                    assert!(at.is_none(), "moe {moe:?}, {kv:?}: packed, 37 tokens on a team differ from the pool, first at {at:?}");
                    assert!(same_cache(&st, &sp), "moe {moe:?}, {kv:?}: packed, the cache on a team differs from the pool");
                }
            }
        }
    }

    #[test]
    fn a_packed_prompt_with_a_short_remainder_reads_every_token_in_8_bits_in_even_chunks() {
        // 70 tokens in chunks of at most 64 are 35 + 35, as the card splits them, not 64 and a 6-token
        // tail read in decode's f32: a tail under GEMM_MIN read the whole model again for a few tokens.
        let mut rnd = xorshift(0x3c6e_f372_fe94_f82b);
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let (net, file) = tiny_qwen3(&mut rnd, &[false, false]);
        let Some(packs) = net.pack_for_cpu(&file) else {
            println!("no AVX-VNNI here: nothing is packed and every chunk keeps f32, so there is nothing to split");
            return;
        };
        let tokens: Vec<u32> = (0..70).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        assert!(70 - 64 < crate::gpu::GEMM_MIN && 35 >= crate::gpu::GEMM_MIN, "64 leaves a tail under GEMM_MIN and 35 does not");
        for kv in [KvType::F32, KvType::F16] {
            let read = |chunk: usize| {
                let mut s = net.session(80, kv);
                let l = net.prefill_packed(&file, &mut s, &tokens, chunk, Some(&packs)).unwrap();
                assert_eq!(s.pos, 70, "{kv:?}, chunks of {chunk}: position");
                l
            };
            let at = bits(&read(64)).iter().zip(bits(&read(35))).position(|(a, b)| *a != b);
            assert!(at.is_none(), "{kv:?}: 70 tokens in chunks of 64 differ from 35 + 35, first at {at:?}");
        }
    }

    /// G11 (STRICT): the last layer runs its last row alone past the K/V store, and leaves the bits
    /// of running every row. The reference is the same chunk read with a tap, which keeps every row:
    /// a dense model (packed, 8-bit at 40 rows, f32 at 5) and one with experts, over f32 and f16
    /// caches, on the pool and a team, for a first chunk and a second at pos0 > 0. The last row's
    /// hidden state and every layer's K and V must hash the same.
    #[test]
    fn the_last_layer_runs_its_last_row_alone_and_leaves_every_bit_of_running_them_all() {
        let mut rnd = xorshift(0x0011_7a11_1a7e_0001);
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        for moe in [&[false, false][..], &[false, true][..]] {
            let (net, file) = tiny_qwen3(&mut rnd, moe);
            let last = net.layers.len() - 1;
            assert_eq!((net.rows_from(last, 40, false), net.rows_from(last, 40, true), net.rows_from(0, 40, false)), (39, 0, 0), "only the untapped last layer trims");
            let packs = if net.moe_layers().is_empty() { net.pack_for_cpu(&file) } else { None };
            let tokens: Vec<u32> = (0..80).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
            for kv in [KvType::F32, KvType::F16] {
                for t in [None, Some(&team)] {
                    for (first, second) in [(40, 40), (5, 5)] {
                        let read = |tapped: bool| {
                            let mut s = net.session(96, kv);
                            let mut noop = |_: usize, _: Seen<'_>| {};
                            let mut outs = Vec::new();
                            for part in [&tokens[..first], &tokens[first..first + second]] {
                                let tap: Option<&mut Tap> = if tapped { Some(&mut noop) } else { None };
                                outs.push(bits(&net.forward_chunk(&file, &mut s, part, packs.as_ref(), t, tap)));
                            }
                            (outs, s)
                        };
                        let ((got, s), (want, s1)) = (read(false), read(true));
                        let what = format!("moe {moe:?}, {kv:?}, team {}, chunks {first}+{second}", t.is_some());
                        assert_eq!(got, want, "{what}: the last row's hidden state differs from running every row");
                        let same = match (&s.cache, &s1.cache) {
                            (Cache::F32 { k, v }, Cache::F32 { k: k1, v: v1 }) => k.iter().zip(k1).chain(v.iter().zip(v1)).all(|(a, b)| bits(a) == bits(b)),
                            (Cache::F16 { k, v }, Cache::F16 { k: k1, v: v1 }) => k == k1 && v == v1,
                            _ => false,
                        };
                        assert!(same, "{what}: the cache differs from running every row");
                    }
                }
            }
        }
    }

    /// WB02: a session's cache taken out as bytes and put into a fresh session at position k reads
    /// the rest of the prompt to the bits of the session that kept reading, dense (packed) and with
    /// experts, both cache types, for a remainder under GEMM_MIN and one over it.
    #[test]
    fn a_cache_moved_to_a_fresh_session_reads_the_rest_of_the_prompt_to_the_same_bits() {
        let mut rnd = xorshift(0x5a7e_d0c5_0000_0002);
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for moe in [&[false, false][..], &[false, true][..]] {
            let (net, file) = tiny_qwen3(&mut rnd, moe);
            let packs = if net.moe_layers().is_empty() { net.pack_for_cpu(&file) } else { None };
            let (hd, kvd) = (net.cfg.head_dim, net.cfg.n_kv * net.cfg.head_dim);
            let tokens: Vec<u32> = (0..77).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
            for kv in [KvType::F32, KvType::F16] {
                for k in [37, 70] {
                    let mut kept = net.session(96, kv);
                    net.prefill_packed(&file, &mut kept, &tokens[..k], 64, packs.as_ref()).unwrap();
                    // A session of another length: its caches are laid out for another cap.
                    let mut moved = net.session(88, kv);
                    for li in 0..net.cfg.n_layer {
                        let (kb, vb) = kept.layer_bytes(li, k, kvd, hd).expect("a CPU layer holds its cache");
                        moved.set_layer_bytes(li, k, kvd, hd, &kb, &vb);
                    }
                    moved.pos = k;
                    let want = net.prefill_packed(&file, &mut kept, &tokens[k..], 64, packs.as_ref()).unwrap();
                    let got = net.prefill_packed(&file, &mut moved, &tokens[k..], 64, packs.as_ref()).unwrap();
                    let at = bits(&got).iter().zip(bits(&want)).position(|(a, b)| *a != b);
                    assert!(at.is_none(), "moe {moe:?}, {kv:?}, moved at {k}: the rest's logits differ, first at {at:?}");
                }
            }
        }
    }

    #[test]
    fn a_prompt_fed_in_chunks_leaves_the_logits_and_cache_of_one_token_at_a_time() {
        let mut rnd = xorshift(0xa54f_f53a_5f1d_36f1);
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        // A dense model reads its prompt in 8 bits; one with experts keeps f32, decode's bits.
        for moe in [&[false, false][..], &[false, true][..]] {
            let (net, file) = tiny_qwen3(&mut rnd, moe);
            let dense = net.moe_layers().is_empty();
            let tokens: Vec<u32> = (0..37).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
            for kv in [KvType::F32, KvType::F16] {
                // The prompt one token at a time: every chunk under GEMM_MIN tokens must leave these
                // bits, as the card's chunks under it do.
                assert!(16 < crate::gpu::GEMM_MIN && crate::gpu::GEMM_MIN <= 37, "the chunk sizes below straddle GEMM_MIN");
                let mut one = net.session(64, kv);
                let want = net.prefill(&file, &mut one, &tokens, 1).unwrap();
                for chunk in [5, 16] {
                    let mut s = net.session(64, kv);
                    let got = net.prefill(&file, &mut s, &tokens, chunk).unwrap();
                    assert_eq!(s.pos, one.pos, "{kv:?}, chunks of {chunk}: position");
                    let at = bits(&got).iter().zip(bits(&want)).position(|(a, b)| *a != b);
                    assert!(at.is_none(), "{kv:?}, chunks of {chunk}: the logits differ from one token at a time, first at {at:?}");
                    let same = match (&s.cache, &one.cache) {
                        (Cache::F32 { k, v }, Cache::F32 { k: k1, v: v1 }) => k.iter().zip(k1).chain(v.iter().zip(v1)).all(|(a, b)| bits(a) == bits(b)),
                        (Cache::F16 { k, v }, Cache::F16 { k: k1, v: v1 }) => k == k1 && v == v1,
                        _ => false,
                    };
                    assert!(same, "{kv:?}, chunks of {chunk}: the cache differs from one token at a time");
                }
                // And they are decode's: fed by next_token, the same tokens leave the same bits.
                let mut dec = net.session(64, kv);
                for &t in &tokens[..tokens.len() - 1] {
                    net.next_token(&file, None, &mut dec, t).unwrap();
                }
                let by_decode = net.prefill(&file, &mut dec, &tokens[tokens.len() - 1..], 1).unwrap();
                assert!(bits(&want) == bits(&by_decode), "{kv:?}: one token at a time differs from decode");
                // Without a packing the prompt keeps decode's f32 at every chunk size, so no CPU reads it
                // slower than f32: a CPU without AVX-VNNI packs nothing, nor does a model past PACK_LIMIT.
                assert!(net.pack_where(&file, PACK_LIMIT, false).is_none(), "a CPU without AVX-VNNI packs nothing");
                let mut s = net.session(64, kv);
                let unpacked = net.prefill(&file, &mut s, &tokens, 64).unwrap();
                let at = bits(&unpacked).iter().zip(bits(&want)).position(|(a, b)| *a != b);
                assert!(at.is_none(), "{kv:?}: with no packing a 37-token chunk is not read in f32, decode's bits: first difference at {at:?}");
                // A dense model packs where the CPU has AVX-VNNI, one with experts never; one byte
                // under its size, nothing is packed.
                let packs = net.pack_for_cpu(&file);
                assert_eq!(packs.is_some(), dense && quant::Packed8::available(), "a dense model packs where the CPU has AVX-VNNI, one with experts never");
                if let Some(packs) = &packs {
                    assert!(net.pack_for_cpu_within(&file, packs.bytes() - 1).is_none(), "a packing one byte over its limit is made");
                    assert_eq!(net.pack_for_cpu_within(&file, packs.bytes()).map(|p| p.bytes()), Some(packs.bytes()), "a packing within its limit");
                }
                // From GEMM_MIN tokens a packed matrix's chunk rounds its activations to 8 bits, as the
                // card's does: near decode, not on it. All 37 tokens in one chunk give the same bits
                // however much room the chunk had.
                let read = |chunk: usize| {
                    let mut s = net.session(64, kv);
                    let l = net.prefill_packed(&file, &mut s, &tokens, chunk, packs.as_ref()).unwrap();
                    (l, s)
                };
                let ((l37, _), (l64, s64)) = (read(37), read(64));
                assert!(bits(&l37) == bits(&l64), "{kv:?}: one chunk of 37 tokens differs between chunks of 37 and 64");
                // Packed, the matrices' rows in the file are never read again: with them scrambled
                // after packing, decode, a short prompt and a long one leave the same bits.
                if let Some(packs) = &packs {
                    let mut scrambled = file.clone();
                    for &(off, len) in packs.ranges() {
                        for b in &mut scrambled[off..off + len] {
                            *b ^= 0x5a;
                        }
                    }
                    assert!(scrambled != file, "the packed matrices' rows were scrambled");
                    let mut dec = net.session(64, kv);
                    for &t in &tokens[..tokens.len() - 1] {
                        net.next_token_packed(&scrambled, None, &mut dec, t, Some(packs)).unwrap();
                    }
                    let l = net.prefill_packed(&scrambled, &mut dec, &tokens[tokens.len() - 1..], 1, Some(packs)).unwrap();
                    let at = bits(&l).iter().zip(bits(&want)).position(|(a, b)| *a != b);
                    assert!(at.is_none(), "{kv:?}: decode from the packing reads the file's rows, first difference at {at:?}");
                    let mut s = net.session(64, kv);
                    let l = net.prefill_packed(&scrambled, &mut s, &tokens, 64, Some(packs)).unwrap();
                    assert!(bits(&l) == bits(&l64), "{kv:?}: a 37-token prompt from the packing reads the file's rows");
                }
                let mut worst = rel_err(&l64, &want);
                if let (Cache::F32 { k, v }, Cache::F32 { k: k1, v: v1 }) = (&s64.cache, &one.cache) {
                    for (a, b) in k.iter().zip(k1).chain(v.iter().zip(v1)) {
                        worst = worst.max(rel_err(a, b));
                    }
                }
                let top = |l: &[f32]| (0..l.len()).fold(0, |m, i| if l[i] > l[m] { i } else { m });
                println!("dense {dense}, {kv:?}: a 37-token chunk lands {worst:.3e} of the largest value from decode's f32; top token {} and {}", top(&l64), top(&want));
                if packs.is_some() {
                    assert!(worst > 0.0, "{kv:?}: a packed model's 37-token chunk should be read in 8 bits, and it gave decode's bits");
                    assert!(worst <= Q8_PROMPT_TOL, "{kv:?}: the chunk read in 8 bits is {worst:.3e} away from decode's f32");
                } else {
                    assert!(bits(&l64) == bits(&want), "{kv:?}: with no packing the prompt must keep f32, decode's bits");
                }
            }
        }
    }

    /// The serial order `prep_and_put` must equal: every query and key head normed and rotated, then
    /// the keys and values stored.
    fn prep_one_by_one<E: KvElem>(q: &mut [f32], k: &mut [f32], v: &[f32], p: &Prep, kc: &mut [E], vc: &mut [E], pos: usize, hd: usize) {
        for hq in q.chunks_exact_mut(hd) {
            rmsnorm_inplace(hq, p.qn, p.eps);
            rope_apply(hq, p.rope);
        }
        for hk in k.chunks_exact_mut(hd) {
            rmsnorm_inplace(hk, p.kn, p.eps);
            rope_apply(hk, p.rope);
        }
        k_put(kc, pos, k);
        v_put(vc, pos, v, hd);
    }

    fn prep_matches_one_by_one<E: KvElem + PartialEq + std::fmt::Debug>(team: &Team, rnd: &mut impl FnMut() -> f32) {
        for (s, cap) in [(Heads { hd: 128, nh: 16, nkv: 8 }, 70), (Heads { hd: 128, nh: 32, nkv: 4 }, 19)] {
            let kvd = s.nkv * s.hd;
            let qn: Vec<f32> = (0..s.hd).map(|_| 1.0 + rnd()).collect();
            let kn: Vec<f32> = (0..s.hd).map(|_| 1.0 + rnd()).collect();
            for (how, t) in [("the pool", None), ("a team", Some(team))] {
                let (mut kc, mut vc) = (E::zeroed(k_cache_len(cap, kvd)), E::zeroed(cap * kvd));
                let (mut kr, mut vr) = (E::zeroed(k_cache_len(cap, kvd)), E::zeroed(cap * kvd));
                for pos in 0..cap {
                    let rope = rope_table(s.hd, pos, 1e6);
                    let p = Prep { qn: &qn, kn: &kn, rope: &rope, eps: 1e-6 };
                    let q0: Vec<f32> = (0..s.nh * s.hd).map(|_| 4.0 * rnd()).collect();
                    let k0: Vec<f32> = (0..kvd).map(|_| 4.0 * rnd()).collect();
                    let v: Vec<f32> = (0..kvd).map(|_| rnd()).collect();
                    let (mut q, mut k, mut qr, mut kr0) = (q0.clone(), k0.clone(), q0, k0);
                    prep_and_put(&mut q, &mut k, &v, &p, &mut kc, &mut vc, pos, s, t);
                    prep_one_by_one(&mut qr, &mut kr0, &v, &p, &mut kr, &mut vr, pos, s.hd);
                    let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                    assert!(bits(&q) == bits(&qr), "{} on {} at pos {pos}, on {how}: queries differ", s.nh, s.nkv);
                    assert!(bits(&k) == bits(&kr0), "{} on {} at pos {pos}, on {how}: keys differ", s.nh, s.nkv);
                    assert!(kc == kr && vc == vr, "{} on {} at pos {pos}, on {how}: the cache differs", s.nh, s.nkv);
                }
            }
        }
    }

    #[test]
    fn preparing_a_position_head_by_head_is_bit_identical_to_one_after_another() {
        let mut seed = 0xbb67_ae85_84ca_a73bu64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        prep_matches_one_by_one::<f32>(&team, &mut rnd);
        prep_matches_one_by_one::<f16>(&team, &mut rnd);
    }

    #[test]
    fn attention_over_an_f16_cache_is_attention_over_its_values_in_f32() {
        let mut seed = 0x6a09_e667_f3bc_c908u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        for (s, cap) in [(Heads { hd: 128, nh: 16, nkv: 8 }, 300), (Heads { hd: 128, nh: 32, nkv: 4 }, 70)] {
            let kvd = s.nkv * s.hd;
            let (mut k16, mut v16) = (vec![f16::ZERO; k_cache_len(cap, kvd)], vec![f16::ZERO; cap * kvd]);
            let (mut k32, mut v32) = (vec![0.0f32; k_cache_len(cap, kvd)], vec![0.0f32; cap * kvd]);
            let rounded = |x: &[f32]| -> Vec<f32> { x.iter().map(|&e| f16::from_f32(e).to_f32()).collect() };
            for t in 0..cap {
                let k: Vec<f32> = (0..kvd).map(|_| rnd()).collect();
                let v: Vec<f32> = (0..kvd).map(|_| rnd()).collect();
                k_put(&mut k16, t, &k);
                v_put(&mut v16, t, &v, s.hd);
                k_put(&mut k32, t, &rounded(&k));
                v_put(&mut v32, t, &rounded(&v), s.hd);
            }
            // Across a score span, a weighted-sum run, and the end of the cache.
            for pos in [0, 7, 8, 31, 32, 33, 63, 64, 65, cap - 1] {
                let q: Vec<f32> = (0..s.nh * s.hd).map(|_| rnd()).collect();
                for (how, t) in [("the pool", None), ("a team", Some(&team))] {
                    let (mut a16, mut a32) = (vec![f32::NAN; s.nh * s.hd], vec![f32::NAN; s.nh * s.hd]);
                    attention(&q, &k16, &v16, pos, s, &mut a16, t);
                    attention(&q, &k32, &v32, pos, s, &mut a32, t);
                    let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                    assert!(bits(&a16) == bits(&a32), "{} query heads on {} at pos {pos}, on {how}: f16 differs from f32 of its values", s.nh, s.nkv);
                }
            }
        }
    }

    #[test]
    fn a_group_of_matvecs_is_bit_identical_to_one_matvec_per_matrix() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let cols = 256;
        let row_bytes = cols / 32 * 34;
        // Shapes like the 0.6B's q, k, v (one shared input, rows not all a multiple of 16), then
        // eight experts' downs (one input each).
        let qkv = [200usize, 100, 100];
        let experts = [40usize; 8];
        let total: usize = qkv.iter().chain(&experts).sum();
        let mut file = vec![0u8; total * row_bytes];
        for blk in file.chunks_exact_mut(34) {
            blk[0] = next() as u8;
            blk[1] = 0x28 + (next() % 16) as u8; // an f16 scale between about 2^-5 and 2^-1
            for b in &mut blk[2..] {
                *b = next() as u8;
            }
        }
        let mut rnd = |n: usize| -> Vec<f32> { (0..n).map(|_| (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect() };
        let mut mats = Vec::new();
        let mut offset = 0;
        for &rows in qkv.iter().chain(&experts) {
            mats.push(Mat { offset, rows, cols, dtype: DType::Q8_0, row_bytes });
            offset += rows * row_bytes;
        }
        let shared = rnd(cols);
        let inputs: Vec<Vec<f32>> = (0..mats.len()).map(|i| if i < qkv.len() { shared.clone() } else { rnd(cols) }).collect();

        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        for (on, team) in [("the pool", None), ("a team", Some(&team))] {
            for group in [0..qkv.len(), qkv.len()..mats.len()] {
                let want: Vec<Vec<f32>> = group
                    .clone()
                    .map(|i| (0..mats[i].rows).map(|r| quant::dot(mats[i].dtype, mats[i].row(&file, r), &inputs[i])).collect())
                    .collect();
                let mut got: Vec<Vec<f32>> = group.clone().map(|i| vec![f32::NAN; mats[i].rows]).collect();
                let mut jobs: Vec<(Mat, &[f32], &mut [f32])> =
                    group.clone().zip(got.iter_mut()).map(|(i, o)| (mats[i], &inputs[i][..], &mut o[..])).collect();
                matvec_group_on(&file, &mut jobs, team);
                for (j, (w, g)) in want.iter().zip(&got).enumerate() {
                    let differ = w.iter().zip(g).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert_eq!(differ, 0, "on {on}, group {group:?}, matrix {j}: {differ} of {} rows differ in their bits", w.len());
                }
            }
        }
    }

    #[test]
    fn the_chosen_experts_run_together_bit_identical_to_one_expert_at_a_time() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (experts, d, d_ff) = (16usize, 96usize, 64usize);
        let q8 = |rows: usize, cols: usize, offset: usize| Mat { offset, rows, cols, dtype: DType::Q8_0, row_bytes: cols / 32 * 34 };
        let gate = q8(experts * d_ff, d, 0);
        let up = q8(experts * d_ff, d, gate.bytes());
        let down = q8(experts * d, d_ff, gate.bytes() + up.bytes());
        let mut file = vec![0u8; gate.bytes() + up.bytes() + down.bytes()];
        for blk in file.chunks_exact_mut(34) {
            blk[0] = next() as u8;
            blk[1] = 0x28 + (next() % 16) as u8;
            for b in &mut blk[2..] {
                *b = next() as u8;
            }
        }
        let m = Moe { router: gate, gate, up, down, experts, used: 8, fix: None, dropped: None };
        let h: Vec<f32> = (0..d).map(|_| (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect();
        let chosen: Vec<(usize, f32)> = [11usize, 3, 14, 0, 7, 9, 2, 15].iter().enumerate().map(|(i, &e)| (e, 0.3 / (i + 1) as f32)).collect();

        let mut want = vec![0f32; d];
        let mut y = vec![0f32; d];
        for &(e, w) in &chosen {
            expert_ffn(&file, &m, e, d_ff, &h, &mut y);
            for (o, v) in want.iter_mut().zip(&y) {
                *o += w * v;
            }
        }
        let mut got = vec![f32::NAN; d];
        experts_ffn(&file, &m, d_ff, &h, &chosen, &mut got);
        let differ = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(differ, 0, "{differ} of {d} outputs differ in their bits");
    }

    #[test]
    fn warp_runs_three_quarters_of_a_layers_experts_from_level_4_and_half_from_level_8() {
        for level in 0..=3 {
            assert_eq!(Qwen3::warp_k(level, 8), 8, "level {level} runs the 30B's own 8");
        }
        for level in 4..=7 {
            assert_eq!(Qwen3::warp_k(level, 8), 6, "level {level}: top-6 of 8");
        }
        for level in 8..=10 {
            assert_eq!(Qwen3::warp_k(level, 8), 4, "level {level}: top-4 of 8");
        }
        for level in 4..=10 {
            assert!(crate::lda::ks(8).contains(&Qwen3::warp_k(level, 8)), "level {level}'s k has an LDA fit");
        }
        assert_eq!(Qwen3::warp_k(10, 2), 1, "two experts run one at levels 4 and 8 alike");
        assert_eq!(Qwen3::warp_k(10, 1), 1, "one expert cannot run fewer");
    }

    #[test]
    fn route_keeps_the_k_best_and_their_weights_sum_to_one() {
        let mut s = vec![0.0, 3.0, 1.0, 2.0, -1.0];
        let r = route(&mut s, 2);
        assert_eq!(r.iter().map(|p| p.0).collect::<Vec<_>>(), vec![1, 3]);
        assert!((r[0].1 + r[1].1 - 1.0).abs() < 1e-6);
        // renormalised softmax of [3, 2] is [e/(e+1), 1/(e+1)]
        let e = std::f32::consts::E;
        assert!((r[0].1 - e / (e + 1.0)).abs() < 1e-6);
    }

    /// Eight rows over four experts, two chosen a row. Rows 0 to 6 choose experts 0 and 1; row 7
    /// has probabilities `last` and chooses 0 and 3, so expert 3 is chosen by row 7 alone.
    fn tail_chunk(last: [f32; 4]) -> (Vec<Vec<(usize, f32)>>, Vec<f32>) {
        let mut probs = Vec::new();
        let mut routes = Vec::new();
        for r in 0..8 {
            let p = if r == 7 { last } else { [0.5, 0.3, 0.15, 0.05] };
            let mut s: Vec<f32> = p.iter().map(|x| x.ln()).collect();
            routes.push(route(&mut s, 2));
            probs.extend_from_slice(&s);
        }
        (routes, probs)
    }

    #[test]
    fn a_tail_expert_under_the_budget_vanishes_and_its_row_takes_the_best_expert_the_chunk_keeps() {
        // Row 7's gate for expert 3 is 0.15 / 0.85, about 0.18: under 0.2.
        let (mut routes, probs) = tail_chunk([0.7, 0.1, 0.05, 0.15]);
        assert_eq!(routes[7].iter().map(|p| p.0).collect::<Vec<_>>(), vec![0, 3], "the fixture: row 7 chose 0 and 3");
        let before = routes.clone();
        let gone = reroute_tail(&mut routes, &probs, 4, 0.06, 0.2);
        assert_eq!(gone, vec![3], "expert 3, chosen by one row with a gate under 0.2, vanishes");
        assert!(routes.iter().flatten().all(|&(e, _)| e != 3), "no row still chooses expert 3");
        // Row 7's best remaining expert the chunk keeps is 1 (0.1 against 2's 0.05).
        assert_eq!(routes[7].iter().map(|p| p.0).collect::<Vec<_>>(), vec![0, 1]);
        let (p0, p1) = (probs[7 * 4], probs[7 * 4 + 1]);
        assert!((routes[7][0].1 - p0 / (p0 + p1)).abs() < 1e-6 && (routes[7][1].1 - p1 / (p0 + p1)).abs() < 1e-6, "renormalised: {:?}", routes[7]);
        assert_eq!(routes[..7], before[..7], "rows that never chose expert 3 are untouched");
    }

    #[test]
    fn a_tail_expert_over_the_budget_or_with_a_strong_gate_stays() {
        let (mut routes, probs) = tail_chunk([0.7, 0.1, 0.05, 0.15]);
        let before = routes.clone();
        // Its pair weighs about 0.18; a budget of 1% of 8 rows' gate mass is 0.08.
        assert!(reroute_tail(&mut routes, &probs, 4, 0.01, 0.2).is_empty());
        assert_eq!(routes, before);
        // Row 7's gate for expert 3 is 0.35 / 0.85, about 0.41: over 0.2, never dropped, at any budget.
        let (mut routes, probs) = tail_chunk([0.5, 0.1, 0.05, 0.35]);
        let before = routes.clone();
        assert!(reroute_tail(&mut routes, &probs, 4, 0.5, 0.2).is_empty());
        assert_eq!(routes, before);
    }

    #[test]
    fn softmax_sums_to_one_and_argmax_finds_the_peak() {
        let mut v = vec![1.0, 3.0, 2.0];
        softmax(&mut v);
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(argmax(&v), 1);
    }

    /// Every float from 0 to -104 (and some past it) whose bit pattern is a multiple of `stride`, the
    /// specials, and the same on the positive side up to 88, with each one's place in a run of 4
    /// varied, so the vector lanes and the scalar tail both see them.
    fn exp_inputs(stride: u32) -> Vec<f32> {
        let mut v: Vec<f32> = (0..=0x42d0_0000u32).step_by(stride as usize).map(|b| -f32::from_bits(b)).collect();
        v.extend((0..=0x42b0_0000u32).step_by(stride as usize).map(f32::from_bits));
        v.extend([0.0, -0.0, f32::NEG_INFINITY, -88.0, -87.9, -88.1, -103.97, -103.98, -104.0, -1e-30, -1e-45, 88.0, 87.9, -150.0]);
        v
    }

    /// The bits of `exp_less` against the scalar expf, the bit pattern of every mismatch.
    fn exp_mismatches(run: impl Fn(&mut [f32], f32), xs: &[f32]) -> Vec<u32> {
        let mut bad = Vec::new();
        for shift in 0..4 {
            let mut got: Vec<f32> = std::iter::repeat_n(0.0, shift).chain(xs.iter().copied()).collect();
            run(&mut got, 0.0);
            for (x, g) in xs.iter().zip(&got[shift..]) {
                if g.to_bits() != x.exp().to_bits() && !(g.is_nan() && x.exp().is_nan()) {
                    bad.push(x.to_bits());
                }
            }
        }
        bad
    }

    /// G22 K10: `silu_mul` is the scalar SiLU-times-up loop to the bit, on a sample of every float
    /// exp can be given (as -g), NaN and infinities among them, at every offset into the lanes.
    #[test]
    fn silu_mul_gives_the_scalar_loops_bits() {
        let mut gs: Vec<f32> = exp_inputs(4099).iter().map(|x| -x).collect();
        // and the two floats whose exp an unfused r puts an ulp off glibc's (see EXPF_CONTRACT)
        gs.extend([f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 88.0, -88.0, 1e-40, -1e-40, 63.09946, -32.564632]);
        let ups: Vec<f32> = (0..gs.len()).map(|i| ((i * 104_729) % 1999) as f32 / 1000.0 - 1.0).collect();
        for shift in 0..4 {
            let (g0, up) = (&gs[shift..], &ups[shift..]);
            let mut want = g0.to_vec();
            for (a, b) in want.iter_mut().zip(up) {
                *a = *a / (1.0 + (-*a).exp()) * b;
            }
            let mut got = g0.to_vec();
            silu_mul(&mut got, up);
            let bad: Vec<(f32, u32, u32)> = g0.iter().zip(got.iter().zip(&want)).filter(|(_, (g, w))| g.to_bits() != w.to_bits()).map(|(x, (g, w))| (*x, g.to_bits(), w.to_bits())).collect();
            assert!(bad.is_empty(), "offset {shift}: {} of {} differ, first (g, got, want) {:?}", bad.len(), g0.len(), &bad[..bad.len().min(4)]);
        }
    }

    /// G22 K12: `norm_of` lends an aligned F32 tensor's own floats from the file, and copies only
    /// one it cannot lend (misaligned, or not F32), the same values either way.
    #[test]
    fn norm_of_lends_an_aligned_f32_tensor_and_copies_any_other() {
        let n = 24usize;
        let mut file = vec![0u8; 8 + 4 * n + 2 * n];
        let lend_at = (file.as_ptr() as usize).next_multiple_of(4) - file.as_ptr() as usize;
        let odd_at = lend_at + 1;
        let vals: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin() + 1.0).collect();
        let put = |file: &mut [u8], at: usize| file[at..at + 4 * n].copy_from_slice(&vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let f32_at = |offset| Mat { offset, rows: 1, cols: n, dtype: DType::F32, row_bytes: 4 * n };
        put(&mut file, lend_at);
        let lent = norm_of(&file, f32_at(lend_at));
        assert!(matches!(lent, std::borrow::Cow::Borrowed(_)), "an aligned F32 tensor is lent");
        assert_eq!(lent.as_ptr() as usize, file.as_ptr() as usize + lend_at, "from the file itself");
        assert_eq!(&*lent, &vals[..]);
        put(&mut file, odd_at);
        let copied = norm_of(&file, f32_at(odd_at));
        assert!(matches!(copied, std::borrow::Cow::Owned(_)), "a misaligned one is copied");
        assert_eq!(&*copied, &vals[..]);
        let h = Mat { offset: 0, rows: 1, cols: n, dtype: DType::F16, row_bytes: 2 * n };
        let halves: Vec<u8> = vals.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect();
        let copied = norm_of(&halves, h);
        assert!(matches!(copied, std::borrow::Cow::Owned(_)), "an F16 one is converted");
        assert_eq!(&*copied, &vec_of(&halves, h)[..]);
    }

    /// `exp_less` gives the scalar expf's bits, softmax's rows being its use: a sample of every float
    /// it can be given, a few hundred thousand, through the vector lanes and the scalar tail.
    #[test]
    fn exp_less_gives_the_scalar_expfs_bits() {
        let bad = exp_mismatches(exp_less, &exp_inputs(4099));
        assert!(bad.is_empty(), "{} mismatches, first {:?}", bad.len(), bad.iter().take(5).map(|&b| f32::from_bits(b)).collect::<Vec<_>>());
        let mut m = vec![3.0f32, -1.0, 0.5, 2.0, 7.0, -40.0, 1.0];
        let want: Vec<u32> = m.iter().map(|v| (v - 1.5f32).exp().to_bits()).collect();
        exp_less(&mut m, 1.5);
        assert_eq!(m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want, "with m = 1.5");
    }

    /// What softmax's exp costs, scalar against `exp_less`, on one thread: rows of 264 and 528 scores,
    /// the CPU prompt's lengths, best of 7 passes over 4M scores each.
    /// `cargo test --release -p lemur --lib exp_less_price -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn exp_less_price() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 2_000_001) as f32 / 1e5 - 10.0
        };
        for len in [264usize, 528] {
            let rows: Vec<f32> = (0..(4 << 20) / len * len).map(|_| rnd()).collect();
            let time = |f: &dyn Fn(&mut [f32])| {
                (0..7).map(|_| {
                    let mut v = rows.clone();
                    let t = std::time::Instant::now();
                    for row in v.chunks_mut(len) {
                        f(row);
                    }
                    std::hint::black_box(&v);
                    t.elapsed().as_secs_f64()
                }).fold(f64::INFINITY, f64::min)
            };
            let scalar = time(&|row| {
                for v in row.iter_mut() {
                    *v = (*v - 10.0).exp();
                }
            });
            let vector = time(&|row| exp_less(row, 10.0));
            println!("exp_less_price: rows of {len}: scalar {:.2} ns/score · exp_less {:.2} ns/score · scalar/vector {:.2}", scalar / rows.len() as f64 * 1e9, vector / rows.len() as f64 * 1e9, scalar / vector);
        }
    }

    /// The bound on the warp softmax's relative difference, from two populations (the rows
    /// below): as written the worst is 1.36e-6; with the r^3 coefficient 1/6 bent to 0.1667 it is
    /// 3.0e-6, and with ln 2's low part dropped 4.3e-3. Dropping the degree-5 term gives 1.40e-6,
    /// which f32 cannot tell from the full polynomial, so the bound does not try to.
    const WARP_SOFTMAX_TOL: f32 = 2e-6;

    /// --warp's softmax is `softmax` to within two millionths of each weight, on rows of every
    /// length from 1 to 600 (each remainder of eight), of scores as spread as a prompt's, and as
    /// close as -100 apart; and its weights sum to one as closely.
    #[test]
    fn the_warp_softmax_is_the_strict_one_to_a_few_millionths() {
        let mut rnd = xorshift(0x5eed_0000_cafe_0001);
        let mut overall = 0.0f32;
        for len in 1..=600usize {
            let spread = [0.5f32, 8.0, 100.0][len % 3];
            let x: Vec<f32> = (0..len).map(|_| ((rnd() % 2_000_001) as f32 / 1e6 - 1.0) * spread).collect();
            let (mut want, mut got) = (x.clone(), x.clone());
            softmax(&mut want);
            softmax_warp(&mut got);
            // Relative to the weight, for the weights that matter (over a millionth of the row).
            let worst = want.iter().zip(&got).filter(|(w, _)| **w > 1e-6).map(|(w, g)| (w - g).abs() / w).fold(0.0f32, f32::max);
            overall = overall.max(worst);
            assert!(worst <= WARP_SOFTMAX_TOL, "len {len}, spread {spread}: worst relative difference {worst}");
            let sum: f32 = got.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "len {len}: the weights sum to {sum}");
        }
        println!("the warp softmax: worst relative difference {overall} of the bound {WARP_SOFTMAX_TOL}");
    }

    /// Level 6's softmax (`softmax_q`) is `softmax` to within `SOFTQ_WEIGHT_TOL` of each weight, on
    /// `the_warp_softmax…`'s rows; it keeps the row's largest weight where it was; its weights sum to
    /// one; and it reads `attn8::exp_q`, not e^x.
    #[test]
    fn the_level_six_softmax_is_the_strict_one_within_the_integer_exp2s_bound() {
        let mut rnd = xorshift(0x5eed_0000_cafe_0006);
        let mut overall = 0.0f32;
        for len in 1..=600usize {
            let spread = [0.5f32, 8.0, 100.0][len % 3];
            let x: Vec<f32> = (0..len).map(|_| ((rnd() % 2_000_001) as f32 / 1e6 - 1.0) * spread).collect();
            let (mut want, mut got) = (x.clone(), x.clone());
            softmax(&mut want);
            softmax_q(&mut got);
            let worst = want.iter().zip(&got).filter(|(w, _)| **w > 1e-6).map(|(w, g)| (w - g).abs() / w).fold(0.0f32, f32::max);
            overall = overall.max(worst);
            assert!(worst <= SOFTQ_WEIGHT_TOL, "len {len}, spread {spread}: worst relative difference {worst}");
            let arg = |v: &[f32]| v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &w)| if w > b.1 { (i, w) } else { b }).0;
            assert_eq!(arg(&got), arg(&want), "len {len}: the largest weight moved");
            let sum: f32 = got.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "len {len}: the weights sum to {sum}");
        }
        println!("the level 6 softmax: worst relative difference {overall} of the bound {SOFTQ_WEIGHT_TOL}");
        // Two scores 0.35 apart: the lower weighs exactly exp_q of the gap times the top (whose
        // exponential is exactly 1), where exp_q is 0.053% off e^-0.35 (thousands of f32 roundings),
        // so the f32 exp would not do.
        let x = -0.35f32;
        let e = crate::attn8::exp_q(crate::attn8::exp_q_in(x));
        assert!((e / x.exp() - 1.0).abs() > 1e-4, "the case tells the integer exp2 from e^x: {e} against {}", x.exp());
        let mut two = [0.0f32, x];
        softmax_q(&mut two);
        assert_eq!(two[1], e * two[0], "the lower weight is exp_q(exp_q_in({x})) times the top: {two:?}");
    }

    /// `softmax_q`'s bound on a weight's relative difference from `softmax`: each exponential is within
    /// 0.269% (`attn8`), so a weight over their sum within about twice that.
    const SOFTQ_WEIGHT_TOL: f32 = 0.0055;

    /// What --warp's softmax saves on a prompt's rows, one thread: `softmax` against `softmax_warp`
    /// on rows of 264 and 528 scores, best of 7 passes over 4M scores each.
    /// `cargo test --release -p lemur --lib softmax_warp_price -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn softmax_warp_price() {
        let mut rnd = xorshift(0x5eed_0000_cafe_0002);
        for len in [264usize, 528] {
            let rows: Vec<f32> = (0..(4 << 20) / len * len).map(|_| ((rnd() % 2_000_001) as f32 / 1e6 - 1.0) * 8.0).collect();
            let time = |f: &dyn Fn(&mut [f32])| {
                (0..7).map(|_| {
                    let mut v = rows.clone();
                    let t = std::time::Instant::now();
                    for row in v.chunks_mut(len) {
                        f(row);
                    }
                    std::hint::black_box(&v);
                    t.elapsed().as_secs_f64()
                }).fold(f64::INFINITY, f64::min)
            };
            let (strict, warp) = (time(&|r| softmax(r)), time(&|r| softmax_warp(r)));
            println!("softmax_warp_price: rows of {len}: softmax {:.2} ns/score · softmax_warp {:.2} ns/score · strict/warp {:.2}", strict / rows.len() as f64 * 1e9, warp / rows.len() as f64 * 1e9, strict / warp);
        }
    }

    /// Which of glibc expf's steps does its FMA build fuse? Each choice's mismatches over a sample, then
    /// every float of the range for the best. `cargo test --release -p lemur --lib expf_contraction -- --ignored --nocapture`
    #[test]
    #[ignore]
    #[cfg(target_arch = "x86_64")]
    fn expf_contraction() {
        macro_rules! each {
            ($($c:literal)*) => { [$((|x: &mut [f32], m: f32| unsafe { exp_less_avx2::<$c>(x, m) }) as fn(&mut [f32], f32)),*] };
        }
        let runs = each!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
        let xs = exp_inputs(101);
        let mut best = (usize::MAX, 0);
        for (c, run) in runs.iter().enumerate() {
            let bad = exp_mismatches(run, &xs).len();
            println!("expf contraction {c:2}: {bad} mismatches of {}", xs.len() * 4);
            best = best.min((bad, c));
        }
        use rayon::prelude::*;
        let ranges: Vec<(u32, bool)> = (0..=0x42d0_0000u32 >> 20).map(|h| (h, true)).chain((0..=0x42b0_0000u32 >> 20).map(|h| (h, false))).collect();
        for (c, &run) in runs.iter().enumerate() {
            let (bad, seen) = ranges.par_iter().map(|&(h, neg)| {
                let xs: Vec<f32> = (h << 20..(h + 1) << 20).map(|b| if neg { -f32::from_bits(b) } else { f32::from_bits(b) }).collect();
                let mut got = xs.clone();
                run(&mut got, 0.0);
                let bad: Vec<(f32, f32, f32)> = xs.iter().zip(&got).filter(|(x, g)| g.to_bits() != x.exp().to_bits() && !(g.is_nan() && x.exp().is_nan())).map(|(x, g)| (*x, *g, x.exp())).collect();
                (bad, xs.len())
            }).reduce(|| (Vec::new(), 0), |mut a, b| { a.0.extend(b.0); (a.0, a.1 + b.1) });
            println!("expf contraction {c:2}: {} mismatches of every one of {seen} floats from -{} to {} · first (x, vector, scalar) {:?}", bad.len(), f32::from_bits(0x42df_ffff), f32::from_bits(0x42bf_ffff), &bad[..bad.len().min(4)]);
        }
    }

    /// What each softmax level loses on a real prompt, layer by layer: the prompt's last 64 queries
    /// against every position, every head. Level 3 against the exact softmax of the f32 scores (its
    /// int8 scores, `attn8::KeysQ8` and `quant::TokQ8`, weighed by exp); level 6 against level 3 (the
    /// same int8 scores weighed by `softmax_q`, attn8::exp_q, which the card's attn_mma_q8x matches
    /// bit for bit): the probability mass moved (sum of |dp|) and the worst relative change of a weight
    /// of 1e-3 or more. The queries and keys are the model's own (`calibrate`'s normed inputs through
    /// q, k, their norms and rope, as `forward_chunk` makes them).
    /// `LEMUR_06B=<gguf> LEMUR_PROMPT=<text file> cargo test --release -p lemur --lib softmax_losses_on_a_prompt -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn softmax_losses_on_a_prompt() {
        use rayon::prelude::*;
        let (Ok(path), Ok(prompt)) = (std::env::var("LEMUR_06B"), std::env::var("LEMUR_PROMPT")) else {
            return println!("SKIPPED — set LEMUR_06B and LEMUR_PROMPT");
        };
        if !quant::Packed8::available() {
            return println!("SKIPPED — no AVX-VNNI for level 3's scores");
        }
        let model = crate::Model::open(std::path::Path::new(&path)).unwrap();
        let (net, file) = (&model.net, &model.map[..]);
        let tokens = model.tok.encode(&std::fs::read_to_string(&prompt).unwrap());
        let c = &net.cfg;
        let (hd, nh, nkv, n) = (c.head_dim, c.n_head, c.n_kv, tokens.len());
        let (qd, kvd, grp) = (nh * hd, nkv * hd, nh / nkv);
        let mut hs: Vec<Vec<f32>> = vec![Vec::new(); net.layers.len()];
        {
            let mut tap = |li: usize, seen: Seen| {
                if let Seen::Act(Site::Qkv, h) = seen {
                    hs[li].extend_from_slice(h);
                }
            };
            net.calibrate(file, &tokens, 1024, &mut tap).unwrap();
        }
        let ropes: Vec<Vec<(f32, f32)>> = (0..n).map(|i| rope_table_scaled(hd, i, c.rope_theta, c.yarn.as_ref())).collect();
        let heads = Heads { hd, nh, nkv };
        let (last, scale) = (64.min(n), 1.0 / (hd as f32).sqrt());
        println!("softmax losses: {n} tokens, the last {last} queries, {nh} heads, {} layers", net.layers.len());
        let mut s = net.session(n, KvType::F32);
        let (mut all3, mut all6) = ((0f64, 0f64, 0f64), (0f64, 0f64, 0f64));
        for (li, l) in net.layers.iter().enumerate() {
            let h = &hs[li];
            assert_eq!(h.len(), n * c.d_model, "layer {li}: every row tapped");
            let (mut q, mut k, mut v) = (vec![0f32; n * qd], vec![0f32; n * kvd], vec![0f32; n * kvd]);
            matmul_group_on(file, &mut [(l.q, &h[..], &mut q[..]), (l.k, &h[..], &mut k[..]), (l.v, &h[..], &mut v[..])], n, n >= crate::gpu::GEMM_MIN, None, None);
            let (qn, kn) = (norm_of(file, l.q_norm), norm_of(file, l.k_norm));
            s.reserve(li);
            let Cache::F32 { k: kc, v: vc } = &mut s.cache else { unreachable!() };
            prep_and_put_chunk(&mut q, &mut k, &v, &qn, &kn, &ropes, c.eps, &mut kc[li], &mut vc[li], 0, heads, None);
            let kf = &kc[li][..n.div_ceil(STEPS) * kvd * STEPS];
            let keys = crate::attn8::KeysQ8::of(kf, n, hd, nkv);
            let toks = crate::attn8::queries(&q, hd, None);
            // Per (query, head): (mass moved, worst relative change) for level 3 and for level 6.
            type Loss = ((f64, f64), (f64, f64), usize);
            let per: Vec<Loss> = (n - last..n)
                .flat_map(|i| (0..nh).map(move |h| (i, h)))
                .collect::<Vec<_>>()
                .par_iter()
                .map(|&(i, h)| {
                    let kvh = h / grp;
                    let qh = &q[i * qd + h * hd..i * qd + (h + 1) * hd];
                    let exact: Vec<f32> = (0..=i).map(|t| (0..hd).map(|d| qh[d] * kf[t / STEPS * kvd * STEPS + (kvh * hd + d) * STEPS + t % STEPS]).sum::<f32>() * scale).collect();
                    let s3: Vec<f32> = (0..=i).map(|t| keys.scores(t / STEPS, kvh, &toks, i * nh + h, scale)[t % STEPS]).collect();
                    let soft = |x: &[f32]| {
                        let m = x.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
                        let w: Vec<f64> = x.iter().map(|&v| (v as f64 - m).exp()).collect();
                        let z: f64 = w.iter().sum();
                        w.into_iter().map(|v| v / z).collect::<Vec<f64>>()
                    };
                    let (pe, p3) = (soft(&exact), soft(&s3));
                    let mut p6 = s3.clone();
                    softmax_q(&mut p6);
                    let lost = |got: &[f64], base: &[f64]| {
                        let mass = got.iter().zip(base).map(|(a, b)| (a - b).abs()).sum::<f64>();
                        let rel = got.iter().zip(base).filter(|(_, b)| **b >= 1e-3).map(|(a, b)| (a / b - 1.0).abs()).fold(0f64, f64::max);
                        (mass, rel)
                    };
                    let p6: Vec<f64> = p6.iter().map(|&v| v as f64).collect();
                    (lost(&p3, &pe), lost(&p6, &p3), h)
                })
                .collect();
            let fold = |pick: &dyn Fn(&Loss) -> (f64, f64)| {
                let (mut mean, mut max, mut rel, mut head) = (0f64, 0f64, 0f64, 0);
                for p in &per {
                    let (m, r) = pick(p);
                    mean += m / per.len() as f64;
                    if m > max {
                        (max, head) = (m, p.2);
                    }
                    rel = rel.max(r);
                }
                (mean, max, rel, head)
            };
            let (a, b) = (fold(&|p| p.0), fold(&|p| p.1));
            println!(
                "layer {li:2}: level 3 vs exact: mass moved mean {:.5} max {:.5} (head {:2}), weight rel max {:.4} · level 6 vs level 3: mass moved mean {:.5} max {:.5} (head {:2}), weight rel max {:.4} · ratio of means {:.3}",
                a.0, a.1, a.3, a.2, b.0, b.1, b.3, b.2, b.0 / a.0
            );
            assert!(a.0 < 0.2, "layer {li}: level 3's weights are far from the exact ones ({:.3}): the keys are read in another layout", a.0);
            all3 = (all3.0 + a.0 / net.layers.len() as f64, all3.1.max(a.1), all3.2.max(a.2));
            all6 = (all6.0 + b.0 / net.layers.len() as f64, all6.1.max(b.1), all6.2.max(b.2));
        }
        println!(
            "all layers: level 3 vs exact mass moved mean {:.5} max {:.5}, rel max {:.4} · level 6 vs level 3 mass moved mean {:.5} max {:.5}, rel max {:.4}",
            all3.0, all3.1, all3.2, all6.0, all6.1, all6.2
        );
    }
}
