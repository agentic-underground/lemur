//! --warp level 2's head sketch (docs/WARP_GEARBOX.md, G18, W-L2d): decode wants the argmax of the
//! head, not its logits, so it reads a 4-bit sketch of the head first and then rescores exactly
//! only the rows the sketch cannot rule out.
//!
//! Each row of the head is rounded again to whole steps of `amax / 7` (signed, -7..=7, two a byte)
//! with its step beside it: 4.03 bits a weight, 78 MB for the 0.6B's 151,936 x 1,024 head against
//! 165.3 MB of Q8_0. Rounding a weight moves it by at most half a step, spread evenly, so a row's
//! sketch logit is off from its exact one by a sum of `cols` such errors times the input: σ =
//! step · ‖h‖ / √12. Every row whose sketch is within `BAND` σ of the best row's lower bound is
//! rescored exactly (`quant::dot`, the head's own arithmetic), and the first largest of those wins,
//! as `qwen3::argmax` would choose. The answer is the full head's argmax unless some row's rounding
//! error passes `BAND` σ: at 6 σ about 2e-9 a row. NOT certified, hence warp, not strict.

use crate::qwen3::Mat;
use crate::quant;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

/// The band, in σ of a row's sketch error, inside which a row is rescored exactly.
pub const BAND: f32 = 6.0;

/// A head's rows in signed 4-bit steps, one step a row (see the module).
pub struct HeadSketch {
    /// Row r's weights, two a byte from `r * cols / 2`: weight 2j in byte j's low nibble, 2j+1 in
    /// its high one, each stored as q + 8.
    nib: Vec<u8>,
    step: Vec<f32>,
    rows: usize,
    cols: usize,
    picks: AtomicU64,
    rescored: AtomicU64,
}

impl HeadSketch {
    /// The sketch of `m`'s rows in `file`; None for an odd width.
    pub fn of(file: &[u8], m: Mat) -> Option<HeadSketch> {
        if m.cols % 2 != 0 || m.rows == 0 {
            return None;
        }
        let (rows, cols) = (m.rows, m.cols);
        let mut nib = vec![0u8; rows * cols / 2];
        let mut step = vec![0f32; rows];
        nib.par_chunks_mut(cols / 2).zip(step.par_iter_mut()).enumerate().for_each_init(
            || vec![0f32; cols],
            |v, (r, (out, st))| {
                quant::dequant(m.dtype, m.row(file, r), v);
                let amax = v.iter().fold(0f32, |a, x| a.max(x.abs()));
                *st = amax / 7.0;
                let id = if amax > 0.0 { 7.0 / amax } else { 0.0 };
                let q = |x: f32| ((x * id).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                for (j, o) in out.iter_mut().enumerate() {
                    *o = q(v[2 * j]) | (q(v[2 * j + 1]) << 4);
                }
            },
        );
        Some(HeadSketch { nib, step, rows, cols, picks: AtomicU64::new(0), rescored: AtomicU64::new(0) })
    }

    /// The bytes the sketch holds.
    pub fn bytes(&self) -> usize {
        self.nib.len() + 4 * self.step.len()
    }

    /// The bytes `of(file, m)` would hold: 0 where it makes none.
    pub fn bytes_for(m: Mat) -> usize {
        if m.cols % 2 != 0 || m.rows == 0 { 0 } else { m.rows * (m.cols / 2 + 4) }
    }

    /// Row `r`'s sketch logit against `h`.
    fn approx(&self, r: usize, h: &[f32]) -> f32 {
        let row = &self.nib[r * self.cols / 2..(r + 1) * self.cols / 2];
        let mut acc = 0f32;
        for (b, x) in row.iter().zip(h.chunks_exact(2)) {
            acc += ((b & 15) as i32 - 8) as f32 * x[0] + ((b >> 4) as i32 - 8) as f32 * x[1];
        }
        acc * self.step[r]
    }

    /// The argmax of `m`'s rows in `file` (the head this sketch was made of) times `h`, and how many
    /// rows it rescored exactly. The first of equal largest wins, as in `qwen3::argmax`.
    pub fn pick(&self, file: &[u8], m: Mat, h: &[f32]) -> (u32, usize) {
        assert!(m.rows == self.rows && m.cols == self.cols && h.len() == self.cols);
        let k = BAND * h.iter().map(|v| v * v).sum::<f32>().sqrt() / 12f32.sqrt();
        let s: Vec<f32> = (0..self.rows).into_par_iter().map(|r| self.approx(r, h)).collect();
        let floor = s.iter().zip(&self.step).map(|(s, st)| s - k * st).fold(f32::NEG_INFINITY, f32::max);
        let (mut best, mut n) = ((0usize, f32::NEG_INFINITY), 0usize);
        for (r, (s, st)) in s.iter().zip(&self.step).enumerate() {
            if s + k * st >= floor {
                n += 1;
                let z = quant::dot(m.dtype, m.row(file, r), h);
                if z > best.1 {
                    best = (r, z);
                }
            }
        }
        self.picks.fetch_add(1, Ordering::Relaxed);
        self.rescored.fetch_add(n as u64, Ordering::Relaxed);
        (best.0 as u32, n)
    }

    /// Tokens picked through the sketch so far, and rows rescored over them all (G18's falsifier:
    /// over 1,000 a token kills it).
    pub fn stats(&self) -> (u64, u64) {
        (self.picks.load(Ordering::Relaxed), self.rescored.load(Ordering::Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::DType;
    use half::f16;

    fn xorshift(mut s: u64) -> impl FnMut() -> u64 {
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// A random Q8_0 head of `rows` x `cols` from `rnd`.
    fn head(rnd: &mut impl FnMut() -> u64, rows: usize, cols: usize) -> (Mat, Vec<u8>) {
        let mut file = Vec::new();
        for _ in 0..rows * cols / 32 {
            file.extend(f16::from_f32((rnd() % 100) as f32 * 2e-3 + 1e-3).to_le_bytes());
            file.extend((0..32).map(|_| rnd() as u8));
        }
        (Mat { offset: 0, rows, cols, dtype: DType::Q8_0, row_bytes: cols / 32 * 34 }, file)
    }

    fn exact_argmax(file: &[u8], m: Mat, h: &[f32]) -> u32 {
        let z: Vec<f32> = (0..m.rows).map(|r| quant::dot(m.dtype, m.row(file, r), h)).collect();
        crate::qwen3::argmax(&z)
    }

    /// G18's falsifier in miniature: on 400 random inputs the sketch picks the full head's argmax
    /// every time, while rescoring under a twentieth of the rows on average.
    #[test]
    fn the_sketch_picks_the_full_heads_argmax_rescoring_few_rows() {
        let mut rnd = xorshift(0x5eed_0018_4ead_5c7e);
        let (rows, cols) = (3000usize, 256usize);
        let (m, file) = head(&mut rnd, rows, cols);
        let sk = HeadSketch::of(&file, m).expect("an even width");
        assert_eq!((sk.bytes(), HeadSketch::bytes_for(m)), (rows * (cols / 2 + 4), rows * (cols / 2 + 4)));
        let trials = 400;
        let mut total = 0;
        for t in 0..trials {
            let h: Vec<f32> = (0..cols).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect();
            let (got, n) = sk.pick(&file, m, &h);
            assert_eq!(got, exact_argmax(&file, m, &h), "input {t}: rescored {n}");
            assert!(n >= 1);
            total += n;
        }
        assert!(total < trials * rows / 20, "{total} rows rescored over {trials} inputs");
        assert_eq!(sk.stats(), (trials as u64, total as u64));
    }

    /// Two equal rows at the top: the first wins, as the full head's argmax chooses.
    #[test]
    fn of_two_equal_largest_rows_the_first_wins() {
        let mut rnd = xorshift(0x0018_7e57_f125_7a11);
        let (rows, cols) = (64usize, 128usize);
        let (m, mut file) = head(&mut rnd, rows, cols);
        let rb = m.row_bytes;
        let five = file[5 * rb..6 * rb].to_vec();
        file[9 * rb..10 * rb].copy_from_slice(&five);
        let mut h = vec![0f32; cols];
        quant::dequant(m.dtype, m.row(&file, 5), &mut h);
        assert_eq!(exact_argmax(&file, m, &h), 5, "the case puts rows 5 and 9 on top");
        let sk = HeadSketch::of(&file, m).unwrap();
        assert_eq!(sk.pick(&file, m, &h).0, 5);
    }
}
