//! STRICT's double-f16 attention operands (BS-05): an f32 as two f16 halves, `x ≈ hi + 2^-11 lo`,
//! so the tensor cores multiply it against an f16 K or V as two exact f16 x f16 products. K and V are
//! f16 in the cache already and need no split. The 2^11 keeps the low half out of the subnormals.
//! Two halves carry 22 bits against f32's 24: the f32 kernel's order of rounding, not its operands,
//! then decides the last bits. This is the CPU reference the card's split matches to the bit.

use half::f16;

/// The low half's scale: `x ≈ hi + LOW * lo`.
pub const LOW: f32 = 1.0 / 2048.0;

/// `x` as two f16 halves, the high one `x` rounded to f16, the low one the remainder times 2^11
/// rounded to f16.
pub fn split(x: f32) -> (f16, f16) {
    let hi = f16::from_f32(x);
    // x - hi is exact in f32: hi is x rounded to 11 bits, so the remainder needs at most 13.
    (hi, f16::from_f32((x - hi.to_f32()) * 2048.0))
}

/// `a · b` for f32 `a` and f16 `b` as the card takes it: the high and low halves' exact products,
/// each summed in f64, the low sum scaled by [`LOW`].
pub fn dot(a: &[f32], b: &[f16]) -> f64 {
    let (mut hi, mut lo) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (h, l) = split(x);
        hi += h.to_f64() * y.to_f64();
        lo += l.to_f64() * y.to_f64();
    }
    hi + LOW as f64 * lo
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed walk, so every run tests the same values.
    fn lcg(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// A query's entries after q_norm and RoPE are O(1) to O(10); a softmax weight is in [0, 1] and
    /// down to 1e-4 where it still counts against f32 resolution of the row's sum.
    #[test]
    fn two_halves_carry_an_f32_to_within_2_to_the_minus_21_of_itself() {
        let mut st = 5u64;
        for i in 0..100_000 {
            let x = match i % 3 {
                0 => (lcg(&mut st) * 20.0) as f32,
                1 => lcg(&mut st).abs() as f32,
                _ => (lcg(&mut st).abs() * 1.0e-3 + 1.0e-4) as f32,
            };
            let (h, l) = split(x);
            assert!(h.is_finite() && l.is_finite(), "{x}: {h} {l}");
            let back = h.to_f64() + LOW as f64 * l.to_f64();
            let err = (x as f64 - back).abs();
            assert!(err <= (x as f64).abs() * 2f64.powi(-21), "{x}: {h} + 2^-11 {l} = {back}, off {err} (relative {:e})", err / (x as f64).abs());
        }
    }

    /// A head's score is f32-class: Q in two halves against an f16 key, summed exactly, within an
    /// f32 step of the head's sum of |terms| of the f64 product.
    #[test]
    fn a_split_query_scores_an_f16_key_to_within_an_f32_step_of_the_exact_product() {
        let mut st = 11u64;
        for _ in 0..2_000 {
            let q: Vec<f32> = (0..128).map(|_| (lcg(&mut st) * 8.0) as f32).collect();
            let k: Vec<f16> = (0..128).map(|_| f16::from_f64(lcg(&mut st) * 4.0)).collect();
            let exact: f64 = q.iter().zip(&k).map(|(&a, &b)| a as f64 * b.to_f64()).sum();
            let mag: f64 = q.iter().zip(&k).map(|(&a, &b)| (a as f64 * b.to_f64()).abs()).sum();
            let got = dot(&q, &k);
            assert!((got - exact).abs() <= mag * f32::EPSILON as f64, "{got} vs {exact}, off {} past {}", (got - exact).abs(), mag * f32::EPSILON as f64);
        }
    }
}
