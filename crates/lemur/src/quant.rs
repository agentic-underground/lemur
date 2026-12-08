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

/// Q8_0: blocks of 34 bytes — an f16 scale, then 32 signed bytes.
pub fn dot_q8_0(row: &[u8], x: &[f32]) -> f32 {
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
    fn dequant_and_dot_agree() {
        let row = block(0.125, |i| (i as i8) * 3 - 40);
        let x: Vec<f32> = (0..32).map(|i| (i as f32).sin()).collect();
        let mut w = vec![0.0; 32];
        dequant(DType::Q8_0, &row, &mut w);
        let by_hand: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((by_hand - dot(DType::Q8_0, &row, &x)).abs() < 1e-4);
    }
}
