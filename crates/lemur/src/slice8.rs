//! STRICT's sliced activations (BS-06): a 32-block of f32 activations as one f32 scale and four
//! balanced 7-bit digits per entry, `x ≈ s (d1 2^21 + d2 2^14 + d3 2^7 + d4)`, so a Q8_0 block's
//! dot product is four int8 x int8 sums, each exact in int32, recombined in f32. Only the
//! activation is sliced: the weight is already one exact int8 digit. Four digits carry 28 bits
//! against f32's 24, so a block with one massive entry still gives its small entries f32-class
//! resolution; three (21 bits) do not. This is the CPU reference the card's sliced tile matches.

/// The digits per entry, most significant first.
pub const SLICES: usize = 4;
/// The bits each digit carries.
pub const DIGIT_BITS: u32 = 7;

/// One 32-block, sliced: `scale` and, per digit, its 32 entries in `[-64, 64]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Sliced {
    pub scale: f32,
    pub digits: [[i8; 32]; SLICES],
}

/// `x` as one scale and four balanced base-128 digits per entry: each entry rounded to the nearest
/// multiple of `scale`, the largest magnitude to `2^27 - 1` of them.
pub fn slice(x: &[f32; 32]) -> Sliced {
    let max = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let mut digits = [[0i8; 32]; SLICES];
    if max == 0.0 {
        return Sliced { scale: 0.0, digits };
    }
    let scale = (max as f64 / ((1u64 << 27) - 1) as f64) as f32;
    let base = 1i64 << DIGIT_BITS;
    for (i, &v) in x.iter().enumerate() {
        let mut n = (v as f64 / scale as f64).round() as i64;
        // Least significant first, each digit balanced into [-64, 63]; the top one takes the rest.
        for d in (1..SLICES).rev() {
            let mut r = n.rem_euclid(base);
            if r >= base / 2 {
                r -= base;
            }
            digits[d][i] = r as i8;
            n = (n - r) / base;
        }
        debug_assert!((-64..=64).contains(&n), "top digit {n}");
        digits[0][i] = n as i8;
    }
    Sliced { scale, digits }
}

/// The block's dot product with the int8 weights `q`: one exact int32 sum per digit, recombined.
pub fn dot(q: &[i8; 32], s: &Sliced) -> f64 {
    let n = s.digits.iter().fold(0i64, |n, d| {
        let sum: i32 = d.iter().zip(q).map(|(&a, &w)| a as i32 * w as i32).sum();
        (n << DIGIT_BITS) + sum as i64
    });
    s.scale as f64 * n as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed walk of the integers, so every run tests the same blocks.
    fn lcg(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn blocks() -> Vec<([f32; 32], [i8; 32])> {
        let mut st = 7u64;
        let mut out = Vec::new();
        for b in 0..200 {
            let mut x = [0f32; 32];
            let mut q = [0i8; 32];
            for i in 0..32 {
                x[i] = (lcg(&mut st) * 3.0) as f32;
                q[i] = (lcg(&mut st) * 127.0).round() as i8;
            }
            if b % 4 == 0 {
                // One massive activation beside small ones: the case three slices lose.
                x[(b / 4) % 32] = 1.0e4;
                for v in x.iter_mut().filter(|v| v.abs() < 1.0e4) {
                    *v *= 1.0e-3;
                }
            }
            out.push((x, q));
        }
        out
    }

    fn recombined(s: &Sliced, i: usize) -> f64 {
        let n = (0..SLICES).fold(0i64, |n, d| (n << DIGIT_BITS) + s.digits[d][i] as i64);
        s.scale as f64 * n as f64
    }

    #[test]
    fn every_entry_is_four_balanced_digits_within_half_a_step_of_itself() {
        for (x, _) in blocks() {
            let s = slice(&x);
            let max = x.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
            assert!(s.scale > 0.0 && (s.scale as f64) <= max / ((1u64 << 27) - 1) as f64 * (1.0 + 1e-6), "scale {} for max {max}", s.scale);
            for i in 0..32 {
                assert!(s.digits.iter().all(|d| (-64..=64).contains(&d[i])), "entry {i}: {:?}", s.digits.map(|d| d[i]));
                let err = (x[i] as f64 - recombined(&s, i)).abs();
                assert!(err <= s.scale as f64 / 2.0 * (1.0 + 1e-9), "entry {i}: {} vs {}, off {err}", x[i], recombined(&s, i));
            }
        }
    }

    #[test]
    fn the_sliced_dot_product_is_within_an_f32_step_of_the_exact_one() {
        for (b, (x, q)) in blocks().into_iter().enumerate() {
            let s = slice(&x);
            let exact: f64 = x.iter().zip(&q).map(|(&a, &w)| a as f64 * w as f64).sum();
            let max = x.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
            let qsum: f64 = q.iter().map(|&w| (w as f64).abs()).sum();
            // f32-class: one f32 step of the block's own scale, max |x| times sum |q|.
            let bound = max * qsum * f32::EPSILON as f64;
            let got = dot(&q, &s);
            assert!((got - exact).abs() <= bound, "block {b}: {got} vs {exact}, off {} past {bound}", (got - exact).abs());
            // The digits' own sum, taken exactly in i64 and scaled once, is what `dot` must return to
            // the bit. An f64 sum of the 32 products is not exact: with mixed signs it rounds.
            let n: i64 = (0..32).map(|i| (0..SLICES).fold(0i64, |n, d| (n << DIGIT_BITS) + s.digits[d][i] as i64) * q[i] as i64).sum();
            let digits = s.scale as f64 * n as f64;
            assert!(got == digits, "block {b}: {got} vs the digits' {digits}");
        }
    }
}
