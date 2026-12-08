//! Qwen3 (dense) forward pass on the CPU — the reference path every placement is compared against.
//!
//! GQA with per-head QK RMSNorm before NeoX RoPE, SwiGLU MLP, tied or separate LM head.
//! Weights are read in place from the mapped file: where they live is the kernel's business,
//! and lemur-trace is what reports it.

use crate::gguf::{DType, Gguf, TensorInfo, Value};
use crate::gpu::Gpu;
use crate::quant;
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

/// A weight matrix: `rows` rows of `cols` elements, each row contiguous in the file.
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
        let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
        let (be, bb) = t.dtype.block();
        Mat { offset: t.offset, rows, cols, dtype: t.dtype, row_bytes: cols / be * bb }
    }
    pub fn bytes(&self) -> usize {
        self.row_bytes * self.rows
    }
    fn row<'a>(&self, file: &'a [u8], r: usize) -> &'a [u8] {
        let s = self.offset + r * self.row_bytes;
        &file[s..s + self.row_bytes]
    }
}

struct Layer {
    attn_norm: Mat,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Mat,
    k_norm: Mat,
    ffn_norm: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
}

pub struct Qwen3 {
    pub cfg: Config,
    embed: Mat,
    layers: Vec<Layer>,
    out_norm: Mat,
    lm_head: Mat,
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
        if arch != "qwen3" {
            return Err(format!("architecture {arch:?} is not supported yet (qwen3 is)"));
        }
        let u = |k: &str| -> Result<usize, String> {
            g.get(&format!("qwen3.{k}")).and_then(Value::as_u64).map(|v| v as usize).ok_or(format!("GGUF has no qwen3.{k}"))
        };
        let f = |k: &str, d: f64| g.get(&format!("qwen3.{k}")).and_then(Value::as_f64).unwrap_or(d) as f32;
        let t = |name: &str| g.tensor(name).map(Mat::from).ok_or(format!("GGUF has no tensor {name}"));
        let embed = t("token_embd.weight")?;
        let n_head = u("attention.head_count")?;
        let d_model = u("embedding_length")?;
        let cfg = Config {
            n_layer: u("block_count")?,
            d_model,
            d_ff: u("feed_forward_length")?,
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
                gate: l("ffn_gate")?,
                up: l("ffn_up")?,
                down: l("ffn_down")?,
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

    /// The weight matrices a plan of `n` GPU layers puts in VRAM: layers 0..n, and the output head
    /// once every layer is there.
    pub fn vram_plan(&self, n: usize) -> Vec<Mat> {
        let mut v: Vec<Mat> = self.layers[..n.min(self.layers.len())]
            .iter()
            .flat_map(|l| [l.q, l.k, l.v, l.o, l.gate, l.up, l.down])
            .collect();
        if n >= self.layers.len() {
            v.push(self.lm_head);
        }
        v
    }

    /// The weight matrices a plan of `n` SSD layers leaves on the SSD: the last `n` layers.
    pub fn ssd_plan(&self, n: usize) -> Vec<Mat> {
        let from = self.layers.len().saturating_sub(n);
        self.layers[from..].iter().flat_map(|l| [l.q, l.k, l.v, l.o, l.gate, l.up, l.down]).collect()
    }

    /// The longest vector a matvec reads or writes.
    pub fn max_vec_len(&self) -> usize {
        let c = &self.cfg;
        [c.d_model, c.d_ff, c.n_head * c.head_dim, self.lm_head.rows].into_iter().max().unwrap()
    }

    /// Feed one token at `s.pos`; returns logits over the vocabulary.
    pub fn forward(&self, file: &[u8], gpu: Option<&Gpu>, s: &mut Session, token: u32) -> Result<Vec<f32>, String> {
        let mv = |m: Mat, x: &[f32], out: &mut [f32]| -> Result<(), String> {
            match gpu {
                Some(g) if g.holds(&m) => g.matvec(&m, x, out),
                _ => {
                    matvec(file, m, x, out);
                    Ok(())
                }
            }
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

        for (li, l) in self.layers.iter().enumerate() {
            rmsnorm(&mut h, &x, &vec_of(file, l.attn_norm), c.eps);
            mv(l.q, &h, &mut q)?;
            mv(l.k, &h, &mut k)?;
            mv(l.v, &h, &mut v)?;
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
            att.par_chunks_mut(hd).enumerate().for_each(|(head, out)| {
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
            });
            mv(l.o, &att, &mut h)?;
            for (a, b) in x.iter_mut().zip(&h) {
                *a += b;
            }

            rmsnorm(&mut h, &x, &vec_of(file, l.ffn_norm), c.eps);
            mv(l.gate, &h, &mut g)?;
            mv(l.up, &h, &mut up)?;
            for (a, b) in g.iter_mut().zip(&up) {
                *a = *a / (1.0 + (-*a).exp()) * b;
            }
            mv(l.down, &g, &mut h)?;
            for (a, b) in x.iter_mut().zip(&h) {
                *a += b;
            }
        }
        rmsnorm(&mut h, &x, &vec_of(file, self.out_norm), c.eps);
        let mut logits = vec![0.0f32; self.lm_head.rows];
        mv(self.lm_head, &h, &mut logits)?;
        s.pos += 1;
        Ok(logits)
    }
}

fn vec_of(file: &[u8], m: Mat) -> Vec<f32> {
    let mut v = vec![0.0; m.cols * m.rows];
    quant::dequant(m.dtype, &file[m.offset..m.offset + m.row_bytes * m.rows], &mut v);
    v
}

pub fn matvec(file: &[u8], m: Mat, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), m.cols);
    debug_assert_eq!(out.len(), m.rows);
    out.par_chunks_mut(64).enumerate().for_each(|(ci, o)| {
        for (j, v) in o.iter_mut().enumerate() {
            *v = quant::dot(m.dtype, m.row(file, ci * 64 + j), x);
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
    fn softmax_sums_to_one_and_argmax_finds_the_peak() {
        let mut v = vec![1.0, 3.0, 2.0];
        softmax(&mut v);
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(argmax(&v), 1);
    }
}
