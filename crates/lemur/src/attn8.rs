//! --warp level 3's attention scores on the CPU (docs/WARP_GEARBOX.md, G15, W-L3a): int8 queries
//! against centred int8 keys, summed in int32 by AVX-VNNI.
//!
//! Every key of one key/value head has the same vector `c` taken off before rounding: query q's
//! scores then all move by the same q·c, which the softmax over them cancels exactly (SageAttention's
//! smoothing as an identity), and the rounding sees only what varies from key to key. `c` is the mean
//! of the keys being scored, made afresh each call, so it needs no calibration and no sidecar. Each
//! position's centred keys round to one scale a head (amax / 127, ties to even); each query row to one
//! scale (`quant::TokQ8`, as G10's tokens). A score is the exact integer dot over the head, turned into
//! f32 once and scaled by the two scales and `1/sqrt(hd)`. NOT the default's numbers: warp only.

use crate::quant::TokQ8;

/// Positions a block holds, as the key cache's blocks (`qwen3::STEPS`).
pub const LANES: usize = 8;

/// A chunk's keys for level 3: for each block of LANES positions and each key/value head, the head's
/// `hd` centred values of each position rounded to i8, four dims of all LANES positions to a 32-byte
/// group (`data[((blk * nkv + kvh) * hd / 4 + d / 4) * 32 + lane * 4 + d % 4]`), with each position's
/// scale and its bytes summed and negated beside them.
pub struct KeysQ8 {
    data: Vec<i8>,
    scale: Vec<f32>,
    neg_sums: Vec<i32>,
    hd: usize,
    nkv: usize,
}

impl KeysQ8 {
    /// From `kf`, the widened key cache in `qwen3`'s blocks (key element `e` of position `p` at
    /// `p / LANES * kvd * LANES + e * LANES + p % LANES`), its first `total` positions. `hd` a
    /// multiple of 4. Positions past `total` in the last block are zero, at scale 0.
    pub fn of(kf: &[f32], total: usize, hd: usize, nkv: usize) -> KeysQ8 {
        use rayon::prelude::*;
        let kvd = hd * nkv;
        let blocks = total.div_ceil(LANES);
        assert!(hd % 4 == 0 && kf.len() >= blocks * kvd * LANES);
        let at = |p: usize, e: usize| kf[p / LANES * kvd * LANES + e * LANES + p % LANES];
        // Each head's centre: the mean over the positions of each dimension, summed in order.
        let centre: Vec<f32> = (0..kvd).map(|e| (0..total).fold(0f32, |s, p| s + at(p, e)) / total.max(1) as f32).collect();
        let mut data = vec![0i8; blocks * kvd * LANES];
        let mut scale = vec![0f32; blocks * nkv * LANES];
        let mut neg_sums = vec![0i32; blocks * nkv * LANES];
        data.par_chunks_mut(hd * LANES).zip(scale.par_chunks_mut(LANES)).zip(neg_sums.par_chunks_mut(LANES)).enumerate().for_each(|(bh, ((out, sc), ns))| {
            let (blk, kvh) = (bh / nkv, bh % nkv);
            for lane in 0..LANES {
                let p = blk * LANES + lane;
                if p >= total {
                    continue;
                }
                let v: Vec<f32> = (0..hd).map(|d| at(p, kvh * hd + d) - centre[kvh * hd + d]).collect();
                let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
                let s = amax / 127.0;
                let id = if s > 0.0 { 1.0 / s } else { 0.0 };
                let mut sum = 0i32;
                for (d, x) in v.iter().enumerate() {
                    let q = (x * id).round_ties_even() as i8;
                    out[d / 4 * 32 + lane * 4 + d % 4] = q;
                    sum += q as i32;
                }
                sc[lane] = s;
                ns[lane] = -sum;
            }
        });
        KeysQ8 { data, scale, neg_sums, hd, nkv }
    }

    /// Block `blk`'s LANES scores for key/value head `kvh` against query row `row` of `qs` (its `hd`
    /// bytes and scale), each times `scale`: lane l is position `blk * LANES + l`. Needs AVX-VNNI
    /// (`quant::Packed8::available()`).
    pub fn scores(&self, blk: usize, kvh: usize, qs: &TokQ8, row: usize, scale: f32) -> [f32; LANES] {
        assert!(crate::quant::Packed8::available() && qs.n == self.hd && kvh < self.nkv);
        let g = blk * self.nkv + kvh;
        let (w, sc, ns) = (&self.data[g * self.hd * LANES..(g + 1) * self.hd * LANES], &self.scale[g * LANES..(g + 1) * LANES], &self.neg_sums[g * LANES..(g + 1) * LANES]);
        let u = &qs.u[row * self.hd..(row + 1) * self.hd];
        let f = qs.d[row] * scale;
        // SAFETY: `available` was just asserted, so the features the kernel is compiled for are here.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            scores8(w, sc, ns, u, f)
        }
        #[cfg(not(target_arch = "x86_64"))]
        unreachable!("AVX-VNNI is x86 only")
    }
}

/// One block's LANES scores: per lane the bias `128 · -Σk` then one AVX-VNNI step for each four dims
/// (the query's four bytes, biased by 128, against the lane's four), so the i32 is the exact dot of
/// the query's and the key's bytes; then one convert and one multiply by `f` times the key's scale.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn scores8(w: &[i8], sc: &[f32], ns: &[i32], u: &[u8], f: f32) -> [f32; LANES] {
    use std::arch::x86_64::*;
    assert!(w.len() >= u.len() * LANES && sc.len() >= LANES && ns.len() >= LANES && u.len() % 4 == 0);
    let mut out = [0f32; LANES];
    // SAFETY: group d4 of w is w[d4*32 .. d4*32 + 32] and the query's bytes u[4*d4 .. 4*d4 + 4],
    // all inside their slices by the assert; ns, sc and out hold LANES each.
    unsafe {
        let mut s = _mm256_slli_epi32::<7>(_mm256_loadu_si256(ns.as_ptr() as *const __m256i));
        for d4 in 0..u.len() / 4 {
            let x = (u.as_ptr().add(4 * d4) as *const i32).read_unaligned();
            let k = _mm256_loadu_si256(w.as_ptr().add(d4 * 32) as *const __m256i);
            s = _mm256_dpbusd_avx_epi32(s, _mm256_set1_epi32(x), k);
        }
        let y = _mm256_mul_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(_mm256_set1_ps(f), _mm256_loadu_ps(sc.as_ptr())));
        _mm256_storeu_ps(out.as_mut_ptr(), y);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(mut s: u64) -> impl FnMut() -> u64 {
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// `total` positions of `nkv` heads of `hd` keys in the cache's blocks, each dimension offset by a
    /// large constant (as real keys are), and `rows` query rows of `hd`.
    fn case(rnd: &mut impl FnMut() -> u64, total: usize, hd: usize, nkv: usize, rows: usize) -> (Vec<f32>, Vec<f32>) {
        let kvd = hd * nkv;
        let mut kf = vec![0f32; total.div_ceil(LANES) * kvd * LANES];
        for p in 0..total {
            for e in 0..kvd {
                let off = ((e * 37) % 11) as f32 - 5.0;
                kf[p / LANES * kvd * LANES + e * LANES + p % LANES] = off + (rnd() % 2001) as f32 * 1e-3 - 1.0;
            }
        }
        let q = (0..rows * hd).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect();
        (kf, q)
    }

    /// Each score is the exact integer dot of the query's bytes with the centred key's, scaled once:
    /// a scalar reference built from the definition, bit for bit, every position and head, a part-full
    /// last block included.
    #[test]
    fn each_score_is_the_exact_integer_dot_of_query_and_centred_key_scaled_once() {
        if !crate::quant::Packed8::available() {
            return println!("SKIPPED: no AVX-VNNI");
        }
        let mut rnd = xorshift(0x0015_a77e_5c0e_5eed);
        let (total, hd, nkv, rows) = (37usize, 128usize, 2usize, 3usize);
        let (kf, q) = case(&mut rnd, total, hd, nkv, rows);
        let keys = KeysQ8::of(&kf, total, hd, nkv);
        let qs = TokQ8::of(&q, hd);
        let kvd = hd * nkv;
        let at = |p: usize, e: usize| kf[p / LANES * kvd * LANES + e * LANES + p % LANES];
        let scale = 1.0 / (hd as f32).sqrt();
        for kvh in 0..nkv {
            let centre: Vec<f32> = (0..hd).map(|d| (0..total).fold(0f32, |s, p| s + at(p, kvh * hd + d)) / total as f32).collect();
            for p in 0..total {
                let v: Vec<f32> = (0..hd).map(|d| at(p, kvh * hd + d) - centre[d]).collect();
                let s = v.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
                let kq: Vec<i32> = v.iter().map(|x| (x * (1.0 / s)).round_ties_even() as i8 as i32).collect();
                for row in 0..rows {
                    let uq: Vec<i32> = qs.u[row * hd..(row + 1) * hd].iter().map(|&u| (u ^ 0x80) as i8 as i32).collect();
                    let dot: i32 = uq.iter().zip(&kq).map(|(a, b)| a * b).sum();
                    let want = dot as f32 * (qs.d[row] * scale * s);
                    let got = keys.scores(p / LANES, kvh, &qs, row, scale)[p % LANES];
                    assert_eq!(got.to_bits(), want.to_bits(), "head {kvh} position {p} row {row}: {got} against {want}");
                }
            }
        }
    }

    /// The centring is an identity under softmax: the int8 scores' softmax is the f32 scores' within
    /// int8's noise, though every key carries an offset several times its spread.
    #[test]
    fn the_int8_scores_softmax_is_the_f32_scores_softmax_within_int8s_noise() {
        if !crate::quant::Packed8::available() {
            return println!("SKIPPED: no AVX-VNNI");
        }
        let mut rnd = xorshift(0x0015_50f7_3a10_c0de);
        let (total, hd, nkv) = (200usize, 128usize, 1usize);
        let (kf, q) = case(&mut rnd, total, hd, nkv, 1);
        let keys = KeysQ8::of(&kf, total, hd, nkv);
        let qs = TokQ8::of(&q, hd);
        let scale = 1.0 / (hd as f32).sqrt();
        let exact: Vec<f32> = (0..total).map(|p| (0..hd).map(|d| q[d] * kf[p / LANES * hd * LANES + d * LANES + p % LANES]).sum::<f32>() * scale).collect();
        let int8: Vec<f32> = (0..total).map(|p| keys.scores(p / LANES, 0, &qs, 0, scale)[p % LANES]).collect();
        let soft = |x: &[f32]| {
            let m = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let e: Vec<f32> = x.iter().map(|v| (v - m).exp()).collect();
            let s: f32 = e.iter().sum();
            e.into_iter().map(|v| v / s).collect::<Vec<_>>()
        };
        let (a, b) = (soft(&exact), soft(&int8));
        let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let top = a.iter().fold(0f32, |m, &v| m.max(v));
        assert!(worst < 0.05 * top, "worst weight difference {worst} against the largest weight {top}");
    }
}
