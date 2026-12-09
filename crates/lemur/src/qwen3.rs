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
    pub ctx_max: usize,
}

/// A weight matrix: `rows` rows of `cols` elements, each row contiguous in the file. A 3-D tensor
/// (an expert stack) is its experts' rows one after another.
#[derive(Clone, Copy)]
pub struct Mat {
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub dtype: DType,
    row_bytes: usize,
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
    fn row<'a>(&self, file: &'a [u8], r: usize) -> &'a [u8] {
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
}

impl Moe {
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

/// Per-sequence state: the KV cache and the next position.
pub struct Session {
    cache: Cache,
    pub pos: usize,
    cap: usize,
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
}

fn kv_cache<E: KvElem>(layers: usize, len: usize) -> Vec<Vec<E>> {
    (0..layers).map(|_| E::zeroed(len)).collect()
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
                    })
                } else {
                    Ffn::Dense { gate: l("ffn_gate")?, up: l("ffn_up")?, down: l("ffn_down")? }
                },
            });
        }
        let lm_head = t("output.weight").unwrap_or(embed);
        Ok(Qwen3 { embed, layers, out_norm: t("output_norm.weight")?, lm_head, cfg })
    }

    pub fn session(&self, cap: usize, kv: KvType) -> Session {
        let kvd = self.cfg.n_kv * self.cfg.head_dim;
        let cap = cap.min(self.cfg.ctx_max);
        let (n, kl, vl) = (self.cfg.n_layer, k_cache_len(cap, kvd), cap * kvd);
        let cache = match kv {
            KvType::F32 => Cache::F32 { k: kv_cache(n, kl), v: kv_cache(n, vl) },
            KvType::F16 => Cache::F16 { k: kv_cache(n, kl), v: kv_cache(n, vl) },
        };
        Session { cache, pos: 0, cap }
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

    /// Feed one token at `s.pos`; returns the greedy next token, the argmax of the logits. With the
    /// head in VRAM the argmax is taken there, so the logits never cross to the host.
    pub fn next_token(&self, file: &[u8], gpu: Option<&Gpu>, s: &mut Session, token: u32) -> Result<u32, String> {
        let mv = |m: Mat, x: &[f32], out: &mut [f32]| -> Result<(), String> {
            matvec(file, m, x, out);
            Ok(())
        };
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
                return Ok(next);
            }
        }

        let rope = rope_table(hd, pos, c.rope_theta);
        for (li, l) in self.layers.iter().enumerate().skip(on_gpu) {
            rmsnorm(&mut h, &x, &vec_of(file, l.attn_norm), c.eps);
            matvec_group(file, &mut [(l.q, &h[..], &mut q[..]), (l.k, &h[..], &mut k[..]), (l.v, &h[..], &mut v[..])]);
            let (qn, kn) = (vec_of(file, l.q_norm), vec_of(file, l.k_norm));
            let p = Prep { qn: &qn, kn: &kn, rope: &rope, eps: c.eps };
            let (heads, team) = (Heads { hd, nh, nkv }, crate::threads::active_team());
            match &mut s.cache {
                Cache::F32 { k: kc, v: vc } => put_and_attend(&mut q, &mut k, &v, &p, &mut kc[li], &mut vc[li], pos, heads, &mut att, team),
                Cache::F16 { k: kc, v: vc } => put_and_attend(&mut q, &mut k, &v, &p, &mut kc[li], &mut vc[li], pos, heads, &mut att, team),
            }
            mv(l.o, &att, &mut h)?;
            for (a, b) in x.iter_mut().zip(&h) {
                *a += b;
            }

            rmsnorm(&mut h, &x, &vec_of(file, l.ffn_norm), c.eps);
            let swiglu = |[gm, um, dm]: [Mat; 3], h: &[f32], g: &mut [f32], up: &mut [f32], out: &mut [f32]| {
                matvec_group(file, &mut [(gm, h, &mut *g), (um, h, &mut *up)]);
                silu_mul_on(g, up, crate::threads::active_team());
                matvec(file, dm, g, out);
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
        if let Some(next) = gpu.map(|g| g.head_next(&x)).transpose()?.flatten() {
            s.pos += 1;
            return Ok(next);
        }
        let logits = self.head_logits(file, &x);
        s.pos += 1;
        Ok(argmax_on(&logits, crate::threads::active_team()))
    }

    /// The logits of the hidden state `x` that leaves the last layer.
    fn head_logits(&self, file: &[u8], x: &[f32]) -> Vec<f32> {
        let mut h = vec![0.0f32; self.cfg.d_model];
        rmsnorm(&mut h, x, &vec_of(file, self.out_norm), self.cfg.eps);
        let mut logits = vec![0.0f32; self.lm_head.rows];
        matvec(file, self.lm_head, &h, &mut logits);
        logits
    }

    /// Feed `tokens` from `s.pos` on, every layer on the CPU, `chunk` at a time; return the logits
    /// after the last. Each chunk reads every layer's weights once for all its tokens, attends
    /// causally, and stores every position's keys and values. The logits and the cache are
    /// `next_token`'s, one token at a time, bit for bit.
    pub fn prefill(&self, file: &[u8], s: &mut Session, tokens: &[u32], chunk: usize) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("prefill: no tokens".into());
        }
        if s.pos + tokens.len() > s.cap {
            return Err(format!("context full at {} tokens", s.cap));
        }
        let mut last = Vec::new();
        for part in tokens.chunks(chunk.max(1)) {
            last = self.forward_chunk(file, s, part);
        }
        Ok(self.head_logits(file, &last))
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
        let mut next = 0;
        for part in tokens.chunks(chunk.max(1)) {
            let mut xs = vec![0.0f32; part.len() * d];
            for (&t, x) in part.iter().zip(xs.chunks_exact_mut(d)) {
                quant::dequant(self.embed.dtype, self.embed.row(file, t as usize), x);
            }
            next = gpu.prefill(&xs, s.pos, part.len(), self, file)?;
            s.pos += part.len();
        }
        Ok(next)
    }

    /// `tokens` at positions `s.pos..`, through every layer: the hidden state of the last.
    fn forward_chunk(&self, file: &[u8], s: &mut Session, tokens: &[u32]) -> Vec<f32> {
        let c = &self.cfg;
        let (hd, nh, nkv, d, b) = (c.head_dim, c.n_head, c.n_kv, c.d_model, tokens.len());
        let (qd, kvd) = (nh * hd, nkv * hd);
        let pos0 = s.pos;
        let team = crate::threads::active_team();
        let mut x = vec![0.0f32; b * d];
        for (xi, &t) in x.chunks_exact_mut(d).zip(tokens) {
            quant::dequant(self.embed.dtype, self.embed.row(file, t as usize), xi);
        }
        let (mut h, mut out) = (vec![0.0f32; b * d], vec![0.0f32; b * d]);
        let (mut q, mut k, mut v, mut att) = (vec![0.0f32; b * qd], vec![0.0f32; b * kvd], vec![0.0f32; b * kvd], vec![0.0f32; b * qd]);
        let (mut g, mut up) = (vec![0.0f32; b * c.d_ff], vec![0.0f32; b * c.d_ff]);
        let ropes: Vec<Vec<(f32, f32)>> = (0..b).map(|i| rope_table(hd, pos0 + i, c.rope_theta)).collect();
        let heads = Heads { hd, nh, nkv };
        let norm_all = |h: &mut [f32], x: &[f32], w: &[f32]| {
            for (hi, xi) in h.chunks_exact_mut(d).zip(x.chunks_exact(d)) {
                rmsnorm(hi, xi, w, c.eps);
            }
        };
        for (li, l) in self.layers.iter().enumerate() {
            norm_all(&mut h, &x, &vec_of(file, l.attn_norm));
            matmul_group_on(file, &mut [(l.q, &h[..], &mut q[..]), (l.k, &h[..], &mut k[..]), (l.v, &h[..], &mut v[..])], b, team);
            let (qn, kn) = (vec_of(file, l.q_norm), vec_of(file, l.k_norm));
            for i in 0..b {
                let p = Prep { qn: &qn, kn: &kn, rope: &ropes[i], eps: c.eps };
                let (qi, ki, vi) = (&mut q[i * qd..(i + 1) * qd], &mut k[i * kvd..(i + 1) * kvd], &v[i * kvd..(i + 1) * kvd]);
                match &mut s.cache {
                    Cache::F32 { k: kc, v: vc } => prep_and_put(qi, ki, vi, &p, &mut kc[li], &mut vc[li], pos0 + i, heads, team),
                    Cache::F16 { k: kc, v: vc } => prep_and_put(qi, ki, vi, &p, &mut kc[li], &mut vc[li], pos0 + i, heads, team),
                }
            }
            // Every position of the chunk is in the cache now: attend for all of them in one dispatch.
            match &s.cache {
                Cache::F32 { k: kc, v: vc } => attention_chunk(&q, &kc[li], &vc[li], pos0, b, heads, &mut att, team),
                Cache::F16 { k: kc, v: vc } => attention_chunk(&q, &kc[li], &vc[li], pos0, b, heads, &mut att, team),
            }
            matmul_group_on(file, &mut [(l.o, &att[..], &mut h[..])], b, team);
            for (a, hv) in x.iter_mut().zip(&h) {
                *a += hv;
            }

            norm_all(&mut h, &x, &vec_of(file, l.ffn_norm));
            match &l.ffn {
                Ffn::Dense { gate, up: u, down } => {
                    matmul_group_on(file, &mut [(*gate, &h[..], &mut g[..]), (*u, &h[..], &mut up[..])], b, team);
                    silu_mul_on(&mut g, &up, team);
                    matmul_group_on(file, &mut [(*down, &g[..], &mut out[..])], b, team);
                }
                Ffn::Moe(m) => {
                    for (hi, oi) in h.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
                        let mut score = vec![0.0f32; m.experts];
                        matvec(file, m.router, hi, &mut score);
                        moe_ffn(file, m, c.d_ff, hi, &mut score, oi);
                    }
                }
            }
            for (a, o) in x.iter_mut().zip(&out) {
                *a += o;
            }
        }
        s.pos += b;
        x.split_off((b - 1) * d)
    }
}

/// The experts' part of a MoE layer: route on `score` (the router's output for `h`), run the chosen
/// experts' SwiGLU on `h`, and write their weighted sum to `out`.
pub(crate) fn moe_ffn(file: &[u8], m: &Moe, d_ff: usize, h: &[f32], score: &mut [f32], out: &mut [f32]) {
    experts_ffn(file, m, d_ff, h, &route(score, m.used), out);
}

/// The `chosen` experts' SwiGLU on `h`, each weighted by its `f32`, summed into `out` in the order
/// given. Equal, bit for bit, to running `expert_ffn` per expert and accumulating in that order.
pub(crate) fn experts_ffn(file: &[u8], m: &Moe, d_ff: usize, h: &[f32], chosen: &[(usize, f32)], out: &mut [f32]) {
    // Two parallel regions in all: every expert's gate and up rows, then every expert's down rows.
    let (n, d) = (chosen.len(), out.len());
    let (mut g, mut up) = (vec![0.0f32; n * d_ff], vec![0.0f32; n * d_ff]);
    let mut jobs: Vec<(Mat, &[f32], &mut [f32])> = Vec::with_capacity(2 * n);
    for ((&(e, _), ge), ue) in chosen.iter().zip(g.chunks_mut(d_ff)).zip(up.chunks_mut(d_ff)) {
        let [gm, um, _] = m.expert(e);
        jobs.push((gm, h, ge));
        jobs.push((um, h, ue));
    }
    matvec_group(file, &mut jobs);
    drop(jobs);
    for (a, b) in g.iter_mut().zip(&up) {
        *a = *a / (1.0 + (-*a).exp()) * b;
    }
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
    x: &'a [f32],
    r0: usize,
    out: *mut f32,
    len: usize,
}

// SAFETY: every task's `out` is a disjoint slice of a `&mut [f32]` borrowed for the whole dispatch.
unsafe impl Sync for Rows<'_> {}

/// Several matvecs, each `(matrix, input, output)`, in one parallel region: one dispatch where
/// `matvec` would pay one per matrix. Sixteen rows a task, every row one `quant::dot`.
pub fn matvec_group(file: &[u8], jobs: &mut [(Mat, &[f32], &mut [f32])]) {
    matvec_group_on(file, jobs, crate::threads::active_team());
}

/// `matvec_group` on `team`, or on the rayon pool when `None`.
pub(crate) fn matvec_group_on(file: &[u8], jobs: &mut [(Mat, &[f32], &mut [f32])], team: Option<&Team>) {
    let Some(team) = team else {
        let mut tasks: Vec<(Mat, &[f32], usize, &mut [f32])> = Vec::new();
        for (m, x, out) in jobs.iter_mut() {
            debug_assert_eq!(x.len(), m.cols);
            debug_assert_eq!(out.len(), m.rows);
            for (ci, o) in out.chunks_mut(16).enumerate() {
                tasks.push((*m, *x, ci * 16, o));
            }
        }
        return tasks.into_par_iter().for_each(|(m, x, r0, o)| {
            for (j, v) in o.iter_mut().enumerate() {
                *v = quant::dot(m.dtype, m.row(file, r0 + j), x);
            }
        });
    };
    let mut tasks: Vec<Rows> = Vec::new();
    for (m, x, out) in jobs.iter_mut() {
        debug_assert_eq!(x.len(), m.cols);
        debug_assert_eq!(out.len(), m.rows);
        for (ci, o) in out.chunks_mut(16).enumerate() {
            tasks.push(Rows { m: *m, x, r0: ci * 16, out: o.as_mut_ptr(), len: o.len() });
        }
    }
    team.run(tasks.len(), &|t| {
        let r = &tasks[t];
        // SAFETY: task `t` alone writes these rows, and `jobs` outlives the dispatch.
        let o = unsafe { std::slice::from_raw_parts_mut(r.out, r.len) };
        for (j, v) in o.iter_mut().enumerate() {
            *v = quant::dot(r.m.dtype, r.m.row(file, r.r0 + j), r.x);
        }
    });
}

/// One task's share of a matrix product: rows `r0..r0 + len` of `m` for all `b` columns of `x`,
/// written into the `b` columns of the output from `out` on, `m.rows` apart.
struct ColRows<'a> {
    m: Mat,
    x: &'a [f32],
    r0: usize,
    len: usize,
    out: *mut f32,
}

// SAFETY: every task writes its own rows of every column of a `&mut [f32]` borrowed for the dispatch.
unsafe impl Sync for ColRows<'_> {}

/// Several matrix products in one parallel region, each `(matrix, inputs, outputs)` with `b`
/// columns: `inputs` holds `b` vectors of `m.cols` one after another, `outputs` `b` of `m.rows`.
/// Column `c` of every output is `matvec` of column `c` of its input, bit for bit. Sixteen rows a
/// task, as `matvec_group_on`; each task dots its rows with `quant::TILE` columns at a time, so the
/// columns stay in cache while the rows are read.
pub(crate) fn matmul_group_on(file: &[u8], jobs: &mut [(Mat, &[f32], &mut [f32])], b: usize, team: Option<&Team>) {
    let mut tasks: Vec<ColRows> = Vec::new();
    for (m, x, out) in jobs.iter_mut() {
        debug_assert_eq!(x.len(), b * m.cols);
        debug_assert_eq!(out.len(), b * m.rows);
        for r0 in (0..m.rows).step_by(16) {
            tasks.push(ColRows { m: *m, x, r0, len: 16.min(m.rows - r0), out: out.as_mut_ptr() });
        }
    }
    let one = |t: &ColRows| {
        let (m, n) = (t.m, t.m.cols);
        let mut tile = [0.0f32; quant::TILE];
        for c0 in (0..b).step_by(quant::TILE) {
            let cols = quant::TILE.min(b - c0);
            for r in t.r0..t.r0 + t.len {
                quant::dot_many(m.dtype, m.row(file, r), &t.x[c0 * n..(c0 + cols) * n], &mut tile[..cols]);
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
    (0..hd / 2)
        .map(|i| {
            let freq = theta.powf(-((2 * i) as f32) / hd as f32);
            (pos as f32 * freq).sin_cos()
        })
        .collect()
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_chunk<E: KvElem>(q: &[f32], kc: &[E], vc: &[E], pos0: usize, b: usize, s: Heads, att: &mut [f32], team: Option<&Team>) {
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
    let mut sc = vec![0.0f32; off[b]];
    // Score tasks: (query, key/value head, span), as `attention` makes for each query.
    let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
    for i in 0..b {
        for kvh in 0..nkv {
            for span in 0..n(i).div_ceil(SCORE_SPAN) {
                tasks.push((i, kvh, span));
            }
        }
    }
    {
        let sc = Shared(sc.as_mut_ptr());
        run_on(team, tasks.len(), &|t| {
            let (i, kvh, span) = tasks[t];
            let (n, qi) = (n(i), &q[i * qd..(i + 1) * qd]);
            let mut buf = Vec::new();
            for t0 in (span * SCORE_SPAN..((span + 1) * SCORE_SPAN).min(n)).step_by(STEPS) {
                let bk = t0 / STEPS * kvd * STEPS + kvh * hd * STEPS;
                let block = E::widen(&kc[bk..bk + hd * STEPS], &mut buf);
                for h in kvh * grp..(kvh + 1) * grp {
                    let qh = &qi[h * hd..(h + 1) * hd];
                    let mut acc = [-0.0f32; STEPS];
                    for (a, ks) in qh.iter().zip(block.chunks_exact(STEPS)) {
                        for j in 0..STEPS {
                            acc[j] += a * ks[j];
                        }
                    }
                    for (j, a) in acc.into_iter().enumerate().take(n - t0) {
                        // SAFETY: task (i, kvh, span) alone writes query i's heads kvh*grp.. at its span.
                        unsafe { *sc.at(off[i] + h * n + t0 + j) = a * scale };
                    }
                }
            }
        });
    }
    // Softmax: one task per (query, head) row.
    {
        let rows = Shared(sc.as_mut_ptr());
        run_on(team, b * nh, &|t| {
            let (i, h) = (t / nh, t % nh);
            // SAFETY: row (i, h) is this task's alone, inside `sc`.
            softmax(unsafe { std::slice::from_raw_parts_mut(rows.at(off[i] + h * n(i)), n(i)) });
        });
    }
    // Weighted sums: one task per (query, key/value head), as `attention`'s `vsum`.
    let cap = vc.len() / kvd;
    let out = Shared(att.as_mut_ptr());
    run_on(team, b * nkv, &|t| {
        let (i, kvh) = (t / nkv, t % nkv);
        let (n, si) = (n(i), &sc[off[i]..off[i + 1]]);
        // SAFETY: query i's heads kvh*grp.. are this task's alone, inside `att`.
        let o = unsafe { std::slice::from_raw_parts_mut(out.at(i * qd + kvh * grp * hd), grp * hd) };
        let vk = &vc[kvh * cap * hd..(kvh * cap + n) * hd];
        let mut buf = Vec::new();
        o.fill(0.0);
        for t0 in (0..n).step_by(VSUM_RUN) {
            let t1 = (t0 + VSUM_RUN).min(n);
            let run = E::widen(&vk[t0 * hd..t1 * hd], &mut buf);
            for (h, oh) in (kvh * grp..).zip(o.chunks_exact_mut(hd)) {
                for (w, v) in si[h * n + t0..h * n + t1].iter().zip(run.chunks_exact(hd)) {
                    for (ov, vv) in oh.iter_mut().zip(v) {
                        *ov += w * vv;
                    }
                }
            }
        }
    });
}

/// Positions per score task.
const SCORE_SPAN: usize = 64;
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

/// Tasks `0..tasks` on the team, or on the pool when there is none.
fn run_on(team: Option<&Team>, tasks: usize, f: &(dyn Fn(usize) + Sync)) {
    match team {
        Some(team) => team.run(tasks, f),
        None => (0..tasks).into_par_iter().for_each(f),
    }
}

pub fn softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// Softmax over every expert's score, keep the `k` best, renormalise their weights to sum to one.
pub fn route(score: &mut [f32], k: usize) -> Vec<(usize, f32)> {
    softmax(score);
    let mut idx: Vec<usize> = (0..score.len()).collect();
    idx.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    idx.truncate(k);
    let sum: f32 = idx.iter().map(|&e| score[e]).sum();
    idx.into_iter().map(|e| (e, score[e] / sum)).collect()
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
        for (a, b) in gs.iter_mut().zip(&up[s * SHARE..]) {
            *a = *a / (1.0 + (-*a).exp()) * b;
        }
    };
    match team {
        Some(team) => team.for_each_chunk(g, SHARE, one),
        None => g.par_chunks_mut(SHARE).enumerate().for_each(|(s, gs)| one(s, gs)),
    }
}

#[cfg(test)]
mod tests {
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
        let (d, hd, nh, nkv, d_ff, vocab, experts) = (64, 32, 4, 2, 96, 50, 4);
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
                Ffn::Moe(Moe { router, gate, up, down, experts, used: 2 })
            } else {
                Ffn::Dense { gate: q8(&mut file, d_ff, d), up: q8(&mut file, d_ff, d), down: q8(&mut file, d, d_ff) }
            };
            layers.push(Layer { attn_norm, q, k, v, o, q_norm, k_norm, ffn_norm, ffn });
        }
        let out_norm = norm(&mut file, d);
        let lm_head = q8(&mut file, vocab, d);
        let cfg = Config { n_layer: layers.len(), d_model: d, d_ff, n_head: nh, n_kv: nkv, head_dim: hd, rope_theta: 1e6, eps: 1e-6, vocab, ctx_max: 2048 };
        (Qwen3 { cfg, embed, layers, out_norm, lm_head }, file)
    }

    /// The largest |a - b| over the largest |b|: how far a chunked read lands from a token at a time.
    fn rel_err(a: &[f32], b: &[f32]) -> f32 {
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

    fn xorshift(mut seed: u64) -> impl FnMut() -> u64 {
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        }
    }

    #[test]
    fn a_prompt_fed_to_the_card_in_chunks_leaves_the_token_logits_and_cache_of_one_token_at_a_time() {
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
                assert!(worst <= CHUNK_TOL, "chunks of {chunk}: logits or cache {worst:.3e} away from one token at a time");
            }
        }
    }

    #[test]
    fn a_card_with_an_f16_cache_holds_the_f32_values_rounded_and_reads_chunks_as_one_token_at_a_time() {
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
                assert!(worst <= CHUNK_TOL_F16, "f16, chunks of {chunk}: logits or cache {worst:.3e} away from one token at a time");
            }
        }
    }

    #[test]
    fn a_prompt_fed_in_chunks_leaves_the_logits_and_cache_of_one_token_at_a_time() {
        let mut rnd = xorshift(0xa54f_f53a_5f1d_36f1);
        let (net, file) = tiny_qwen3(&mut rnd, &[false, true]);
        let tokens: Vec<u32> = (0..37).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let bits = |a: &[f32]| a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for kv in [KvType::F32, KvType::F16] {
            // One token at a time, as next_token feeds it; the last token's logits by hand.
            let mut one = net.session(64, kv);
            for &t in &tokens[..tokens.len() - 1] {
                net.next_token(&file, None, &mut one, t).unwrap();
            }
            let want = net.prefill(&file, &mut one, &tokens[tokens.len() - 1..], 1).unwrap();
            for chunk in [1, 5, 16, 64] {
                let mut s = net.session(64, kv);
                let got = net.prefill(&file, &mut s, &tokens, chunk).unwrap();
                assert_eq!(s.pos, one.pos, "{kv:?}, chunks of {chunk}: position");
                assert!(bits(&got) == bits(&want), "{kv:?}, chunks of {chunk}: the logits differ from one token at a time");
                let same = match (&s.cache, &one.cache) {
                    (Cache::F32 { k, v }, Cache::F32 { k: k1, v: v1 }) => k.iter().zip(k1).chain(v.iter().zip(v1)).all(|(a, b)| bits(a) == bits(b)),
                    (Cache::F16 { k, v }, Cache::F16 { k: k1, v: v1 }) => k == k1 && v == v1,
                    _ => false,
                };
                assert!(same, "{kv:?}, chunks of {chunk}: the cache differs from one token at a time");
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
        let m = Moe { router: gate, gate, up, down, experts, used: 8 };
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
    fn route_keeps_the_k_best_and_their_weights_sum_to_one() {
        let mut s = vec![0.0, 3.0, 1.0, 2.0, -1.0];
        let r = route(&mut s, 2);
        assert_eq!(r.iter().map(|p| p.0).collect::<Vec<_>>(), vec![1, 3]);
        assert!((r[0].1 + r[1].1 - 1.0).abs() < 1e-6);
        // renormalised softmax of [3, 2] is [e/(e+1), 1/(e+1)]
        let e = std::f32::consts::E;
        assert!((r[0].1 - e / (e + 1.0)).abs() < 1e-6);
    }

    #[test]
    fn softmax_sums_to_one_and_argmax_finds_the_peak() {
        let mut v = vec![1.0, 3.0, 2.0];
        softmax(&mut v);
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(argmax(&v), 1);
    }
}
