//! A tiny Qwen3 written as a GGUF in memory, for the BEHAVIOUR level: two dense layers, d_model 64,
//! 4 query heads and 2 KV heads of 16, d_ff 128, a vocabulary of 96, a context of 64. Matrices are
//! Q8_0 and norms F32, as in the real models; the weights are a fixed pseudo-random sequence, so every
//! run reads the same file.

pub const D_MODEL: usize = 64;
pub const N_HEAD: usize = 4;
pub const N_KV: usize = 2;
pub const HEAD_DIM: usize = 16;
pub const D_FF: usize = 128;
pub const VOCAB: usize = 96;
pub const N_LAYER: usize = 2;
pub const CTX: usize = 64;

enum Data {
    F32(Vec<f32>),
    Q8(Vec<f32>),
}

struct Tensor {
    name: String,
    dims: Vec<u64>,
    data: Data,
}

/// The fixed weight sequence: a 64-bit LCG, mapped into [-scale, scale).
struct Lcg(u64);

impl Lcg {
    fn take(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    }
}

/// Q8_0: blocks of 32, each an f16 scale (the block's largest magnitude over 127) and 32 rounded i8s.
fn q8_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 34);
    for b in x.chunks_exact(32) {
        let amax = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = half::f16::from_f32(amax / 127.0);
        let inv = if d.to_f32() == 0.0 { 0.0 } else { 1.0 / d.to_f32() };
        out.extend(d.to_bits().to_le_bytes());
        out.extend(b.iter().map(|v| (v * inv).round().clamp(-127.0, 127.0) as i8 as u8));
    }
    out
}

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

/// The tiny model's GGUF, with the tensor named `without` left out when given.
pub fn qwen3(without: Option<&str>) -> Vec<u8> {
    let mut w = Lcg(0x5eed_1e4d_0000_0001);
    let mat = |w: &mut Lcg, name: &str, cols: usize, rows: usize| Tensor {
        name: name.into(),
        dims: vec![cols as u64, rows as u64],
        data: Data::Q8(w.take(cols * rows, 1.0 / (cols as f32).sqrt())),
    };
    let norm = |name: &str, n: usize| Tensor { name: name.into(), dims: vec![n as u64], data: Data::F32(vec![1.0; n]) };
    let mut ts = vec![
        Tensor { name: "token_embd.weight".into(), dims: vec![D_MODEL as u64, VOCAB as u64], data: Data::Q8(w.take(D_MODEL * VOCAB, 1.0)) },
        norm("output_norm.weight", D_MODEL),
        mat(&mut w, "output.weight", D_MODEL, VOCAB),
    ];
    for i in 0..N_LAYER {
        let p = |n: &str| format!("blk.{i}.{n}.weight");
        ts.push(norm(&p("attn_norm"), D_MODEL));
        ts.push(mat(&mut w, &p("attn_q"), D_MODEL, N_HEAD * HEAD_DIM));
        ts.push(mat(&mut w, &p("attn_k"), D_MODEL, N_KV * HEAD_DIM));
        ts.push(mat(&mut w, &p("attn_v"), D_MODEL, N_KV * HEAD_DIM));
        ts.push(mat(&mut w, &p("attn_output"), N_HEAD * HEAD_DIM, D_MODEL));
        ts.push(norm(&p("attn_q_norm"), HEAD_DIM));
        ts.push(norm(&p("attn_k_norm"), HEAD_DIM));
        ts.push(norm(&p("ffn_norm"), D_MODEL));
        ts.push(mat(&mut w, &p("ffn_gate"), D_MODEL, D_FF));
        ts.push(mat(&mut w, &p("ffn_up"), D_MODEL, D_FF));
        ts.push(mat(&mut w, &p("ffn_down"), D_FF, D_MODEL));
    }
    ts.retain(|t| Some(t.name.as_str()) != without);

    let meta_u32 = [
        ("qwen3.block_count", N_LAYER),
        ("qwen3.embedding_length", D_MODEL),
        ("qwen3.feed_forward_length", D_FF),
        ("qwen3.attention.head_count", N_HEAD),
        ("qwen3.attention.head_count_kv", N_KV),
        ("qwen3.attention.key_length", HEAD_DIM),
        ("qwen3.context_length", CTX),
    ];
    let meta_f32 = [("qwen3.rope.freq_base", 1_000_000.0f32), ("qwen3.attention.layer_norm_rms_epsilon", 1e-6)];

    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((ts.len() as u64).to_le_bytes());
    b.extend(((1 + meta_u32.len() + meta_f32.len()) as u64).to_le_bytes());
    put_str(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    put_str(&mut b, "qwen3");
    for (k, v) in meta_u32 {
        put_str(&mut b, k);
        b.extend(4u32.to_le_bytes());
        b.extend((v as u32).to_le_bytes());
    }
    for (k, v) in meta_f32 {
        put_str(&mut b, k);
        b.extend(6u32.to_le_bytes());
        b.extend(v.to_le_bytes());
    }
    let blobs: Vec<(u32, Vec<u8>)> = ts
        .iter()
        .map(|t| match &t.data {
            Data::F32(v) => (0, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Data::Q8(v) => (8, q8_0(v)),
        })
        .collect();
    let mut off = 0u64;
    for (t, (ty, blob)) in ts.iter().zip(&blobs) {
        put_str(&mut b, &t.name);
        b.extend((t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(ty.to_le_bytes());
        b.extend(off.to_le_bytes());
        off += (blob.len() as u64).div_ceil(32) * 32;
    }
    while b.len() % 32 != 0 {
        b.push(0);
    }
    for (_, blob) in &blobs {
        b.extend(blob);
        while b.len() % 32 != 0 {
            b.push(0);
        }
    }
    b
}
