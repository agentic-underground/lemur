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

/// Per-sequence state: the KV cache, in f32, in RAM.
pub struct Session {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub pos: usize,
    cap: usize,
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

    pub fn session(&self, cap: usize) -> Session {
        let kv = self.cfg.n_kv * self.cfg.head_dim;
        let cap = cap.min(self.cfg.ctx_max);
        Session {
            k: (0..self.cfg.n_layer).map(|_| vec![0.0; cap * kv]).collect(),
            v: (0..self.cfg.n_layer).map(|_| vec![0.0; cap * kv]).collect(),
            pos: 0,
            cap,
        }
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

        for (li, l) in self.layers.iter().enumerate().skip(on_gpu) {
            rmsnorm(&mut h, &x, &vec_of(file, l.attn_norm), c.eps);
            matvec_group(file, &mut [(l.q, &h[..], &mut q[..]), (l.k, &h[..], &mut k[..]), (l.v, &h[..], &mut v[..])]);
            let qn = vec_of(file, l.q_norm);
            let kn = vec_of(file, l.k_norm);
            for hq in q.chunks_exact_mut(hd) {
                rmsnorm_inplace(hq, &qn, c.eps);
                rope_neox(hq, pos, c.rope_theta);
            }
            for hk in k.chunks_exact_mut(hd) {
                rmsnorm_inplace(hk, &kn, c.eps);
                rope_neox(hk, pos, c.rope_theta);
            }
            s.k[li][pos * kvd..(pos + 1) * kvd].copy_from_slice(&k);
            s.v[li][pos * kvd..(pos + 1) * kvd].copy_from_slice(&v);

            let (kc, vc) = (&s.k[li], &s.v[li]);
            let scale = 1.0 / (hd as f32).sqrt();
            let head_out = |head: usize, out: &mut [f32]| {
                let kvh = head / (nh / nkv);
                let qh = &q[head * hd..(head + 1) * hd];
                let mut sc: Vec<f32> = (0..=pos)
                    .map(|t| {
                        let kt = &kc[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd];
                        qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                softmax(&mut sc);
                out.fill(0.0);
                for (t, w) in sc.iter().enumerate() {
                    let vt = &vc[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd];
                    for (o, vv) in out.iter_mut().zip(vt) {
                        *o += w * vv;
                    }
                }
            };
            match crate::threads::active_team() {
                Some(team) => team.for_each_chunk(&mut att, hd, head_out),
                None => att.par_chunks_mut(hd).enumerate().for_each(|(head, out)| head_out(head, out)),
            }
            mv(l.o, &att, &mut h)?;
            for (a, b) in x.iter_mut().zip(&h) {
                *a += b;
            }

            rmsnorm(&mut h, &x, &vec_of(file, l.ffn_norm), c.eps);
            let swiglu = |[gm, um, dm]: [Mat; 3], h: &[f32], g: &mut [f32], up: &mut [f32], out: &mut [f32]| {
                matvec_group(file, &mut [(gm, h, &mut *g), (um, h, &mut *up)]);
                for (a, b) in g.iter_mut().zip(up.iter()) {
                    *a = *a / (1.0 + (-*a).exp()) * b;
                }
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
        rmsnorm(&mut h, &x, &vec_of(file, self.out_norm), c.eps);
        let mut logits = vec![0.0f32; self.lm_head.rows];
        mv(self.lm_head, &h, &mut logits)?;
        s.pos += 1;
        Ok(argmax(&logits))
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
    let half = x.len() / 2;
    for i in 0..half {
        let freq = theta.powf(-((2 * i) as f32) / x.len() as f32);
        let (sin, cos) = (pos as f32 * freq).sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos - b * sin;
        x[i + half] = a * sin + b * cos;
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
    x.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32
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
