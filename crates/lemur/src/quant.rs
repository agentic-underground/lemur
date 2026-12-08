//! Reading weights: one row of a tensor, dotted with or dequantised into f32.

use crate::gguf::DType;
use half::{bf16, f16};

/// Dot product of one stored row with `x`. `row` holds exactly `x.len()` elements of `dtype`.
pub fn dot(dtype: DType, row: &[u8], x: &[f32]) -> f32 {
    match dtype {
        DType::Q8_0 => dot_q8_0(row, x),
        DType::F32 => row.chunks_exact(4).zip(x).map(|(b, &v)| f32::from_le_bytes(b.try_into().unwrap()) * v).sum(),
        DType::F16 => row
            .chunks_exact(2)
            .zip(x)
            .map(|(b, &v)| f16::from_le_bytes([b[0], b[1]]).to_f32() * v)
            .sum(),
        DType::BF16 => row
            .chunks_exact(2)
            .zip(x)
            .map(|(b, &v)| bf16::from_le_bytes([b[0], b[1]]).to_f32() * v)
            .sum(),
    }
}

/// One stored row dotted with `out.len()` columns: `xs` holds them one after another, and
/// `out[c]` is `dot(dtype, row, column c)`, bit for bit, with the row read once for all of them.
pub fn dot_many(dtype: DType, row: &[u8], xs: &[f32], out: &mut [f32]) {
    let n = xs.len() / out.len().max(1);
    #[cfg(target_arch = "x86_64")]
    if dtype == DType::Q8_0 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c") {
        let mut c = 0;
        while c < out.len() {
            let x = &xs[c * n..];
            // SAFETY: the features these functions are compiled for were just detected.
            unsafe {
                match out.len() - c {
                    1 => dot_q8_0_tile_avx2::<1>(row, x, n, &mut out[c..]),
                    2 => dot_q8_0_tile_avx2::<2>(row, x, n, &mut out[c..]),
                    3 => dot_q8_0_tile_avx2::<3>(row, x, n, &mut out[c..]),
                    _ => dot_q8_0_tile_avx2::<4>(row, x, n, &mut out[c..]),
                }
            }
            c += TILE;
        }
        return;
    }
    for (c, o) in out.iter_mut().enumerate() {
        *o = dot(dtype, row, &xs[c * n..(c + 1) * n]);
    }
}

/// Columns a Q8_0 tile dots at once: each block's weights are widened once for all of them.
pub(crate) const TILE: usize = 4;

/// `dot_q8_0_avx2` for `N` columns of `n` floats from `xs` on, into `out[..N]`: the same operations
/// in the same order per column, so each result is that function's bit for bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_tile_avx2<const N: usize>(row: &[u8], xs: &[f32], n: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = n / 32;
    assert!(row.len() >= nb * 34 && xs.len() >= (N - 1) * n + nb * 32 && out.len() >= N);
    let (rp, xp) = (row.as_ptr(), xs.as_ptr());
    let mut acc = [_mm256_setzero_ps(); N];
    for b in 0..nb {
        // SAFETY: block b spans rp[b*34 .. b*34+34], and column c's xp[c*n + b*32 .. + 32]; all in
        // bounds by the assert.
        unsafe {
            let blk = rp.add(b * 34);
            let h = (blk as *const u16).read_unaligned();
            let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
            let q = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            let (lo, hi) = (_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
            let w = |v: __m128i| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
            let (w0, w1, w2, w3) = (w(lo), w(_mm_srli_si128::<8>(lo)), w(hi), w(_mm_srli_si128::<8>(hi)));
            let dv = _mm256_set1_ps(d);
            for (c, a) in acc.iter_mut().enumerate() {
                let x = xp.add(c * n + b * 32);
                let mut s = _mm256_mul_ps(w0, _mm256_loadu_ps(x));
                s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x.add(8)), s);
                s = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x.add(16)), s);
                s = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x.add(24)), s);
                *a = _mm256_fmadd_ps(dv, s, *a);
            }
        }
    }
    for (o, a) in out.iter_mut().zip(acc) {
        let v = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
        let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        *o = _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps::<1>(v, v)));
    }
}

/// Q8_0: blocks of 34 bytes — an f16 scale, then 32 signed bytes. AVX2 where the CPU has it.
pub fn dot_q8_0(row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c") {
        // SAFETY: the features this function is compiled for were just detected.
        return unsafe { dot_q8_0_avx2(row, x) };
    }
    dot_q8_0_scalar(row, x)
}

/// Eight f32 lanes per step: each block's 32 signed bytes widen to four vectors of f32, multiply
/// the activations, and the block's sum is scaled into the accumulator by its f16 scale.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let nb = x.len() / 32;
    assert!(row.len() >= nb * 34);
    let (rp, xp) = (row.as_ptr(), x.as_ptr());
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        // SAFETY: block b spans rp[b*34 .. b*34+34] and xp[b*32 .. b*32+32], both in bounds.
        unsafe {
            let blk = rp.add(b * 34);
            let h = (blk as *const u16).read_unaligned();
            let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
            let q = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            let (lo, hi) = (_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
            let w = |v: __m128i| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
            let xs = xp.add(b * 32);
            let mut s = _mm256_mul_ps(w(lo), _mm256_loadu_ps(xs));
            s = _mm256_fmadd_ps(w(_mm_srli_si128::<8>(lo)), _mm256_loadu_ps(xs.add(8)), s);
            s = _mm256_fmadd_ps(w(hi), _mm256_loadu_ps(xs.add(16)), s);
            s = _mm256_fmadd_ps(w(_mm_srli_si128::<8>(hi)), _mm256_loadu_ps(xs.add(24)), s);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), s, acc);
        }
    }
    let v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps::<1>(v, v)))
}

fn dot_q8_0_scalar(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xs) in row.chunks_exact(34).zip(x.chunks_exact(32)) {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let mut s = [0.0f32; 8];
        for (i, (&q, &v)) in blk[2..].iter().zip(xs).enumerate() {
            s[i & 7] += (q as i8) as f32 * v;
        }
        acc += d * s.iter().sum::<f32>();
    }
    acc
}

/// Dequantise one stored row into `out`.
pub fn dequant(dtype: DType, row: &[u8], out: &mut [f32]) {
    match dtype {
        DType::Q8_0 => {
            for (blk, o) in row.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                for (q, v) in blk[2..].iter().zip(o) {
                    *v = (*q as i8) as f32 * d;
                }
            }
        }
        DType::F32 => {
            for (b, v) in row.chunks_exact(4).zip(out) {
                *v = f32::from_le_bytes(b.try_into().unwrap());
            }
        }
        DType::F16 => {
            for (b, v) in row.chunks_exact(2).zip(out) {
                *v = f16::from_le_bytes([b[0], b[1]]).to_f32();
            }
        }
        DType::BF16 => {
            for (b, v) in row.chunks_exact(2).zip(out) {
                *v = bf16::from_le_bytes([b[0], b[1]]).to_f32();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(d: f32, qs: impl Fn(usize) -> i8) -> Vec<u8> {
        let mut b = f16::from_f32(d).to_le_bytes().to_vec();
        b.extend((0..32).map(|i| qs(i) as u8));
        b
    }

    #[test]
    fn q8_0_dot_is_scale_times_integer_dot_per_block() {
        // two blocks: d=0.5 with q=i-16, then d=2 with q=-1
        let mut row = block(0.5, |i| i as i8 - 16);
        row.extend(block(2.0, |_| -1));
        let x: Vec<f32> = (0..64).map(|i| if i < 32 { 1.0 } else { 0.25 }).collect();
        // block 1: 0.5 * sum(i-16 for i in 0..32) = 0.5 * -16 = -8
        // block 2: 2 * (32 * -1 * 0.25) = -16
        assert_eq!(dot_q8_0(&row, &x), -24.0);
    }

    #[test]
    fn the_dispatched_q8_0_dot_agrees_with_the_scalar_one() {
        // 64 blocks of varied scales and bytes, against activations of mixed sign
        let mut row = Vec::new();
        for b in 0..64 {
            row.extend(block(0.01 * (b as f32 + 1.0), |i| ((i * 37 + b * 11) % 255) as u8 as i8));
        }
        let x: Vec<f32> = (0..64 * 32).map(|i| ((i as f32) * 0.37).sin()).collect();
        let (fast, slow) = (dot_q8_0(&row, &x), dot_q8_0_scalar(&row, &x));
        assert!((fast - slow).abs() <= 1e-4 * slow.abs().max(1.0), "{fast} vs {slow}");
    }

    #[test]
    fn one_row_dotted_with_many_columns_is_each_column_dotted_alone_bit_for_bit() {
        let mut seed = 0x3c6e_f372_fe94_f82bu64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let n = 40 * 32;
        let mut q8 = Vec::new();
        for _ in 0..40 {
            let d = (rnd() % 1000) as f32 * 1e-4;
            let qs: Vec<u8> = (0..32).map(|_| rnd() as u8).collect();
            q8.extend(block(d, |i| qs[i] as i8));
        }
        let f32row: Vec<u8> = (0..n).flat_map(|_| ((rnd() % 2001) as f32 * 1e-3 - 1.0).to_le_bytes()).collect();
        for (dtype, row) in [(DType::Q8_0, &q8), (DType::F32, &f32row)] {
            for cols in 1..=11 {
                let xs: Vec<f32> = (0..cols * n).map(|_| (rnd() % 20001) as f32 * 1e-4 - 1.0).collect();
                let mut out = vec![f32::NAN; cols];
                dot_many(dtype, row, &xs, &mut out);
                for (c, o) in out.iter().enumerate() {
                    let alone = dot(dtype, row, &xs[c * n..(c + 1) * n]);
                    assert_eq!(o.to_bits(), alone.to_bits(), "{dtype:?}, column {c} of {cols}: {o} against {alone} alone");
                }
            }
        }
    }

    #[test]
    fn dequant_and_dot_agree() {
        let row = block(0.125, |i| (i as i8) * 3 - 40);
        let x: Vec<f32> = (0..32).map(|i| (i as f32).sin()).collect();
        let mut w = vec![0.0; 32];
        dequant(DType::Q8_0, &row, &mut w);
        let by_hand: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((by_hand - dot(DType::Q8_0, &row, &x)).abs() < 1e-4);
    }
}
