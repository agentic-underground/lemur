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
    fn dequant_and_dot_agree() {
        let row = block(0.125, |i| (i as i8) * 3 - 40);
        let x: Vec<f32> = (0..32).map(|i| (i as f32).sin()).collect();
        let mut w = vec![0.0; 32];
        dequant(DType::Q8_0, &row, &mut w);
        let by_hand: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((by_hand - dot(DType::Q8_0, &row, &x)).abs() < 1e-4);
    }
}
