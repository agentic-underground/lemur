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
//!
//! Level 9 (G15, W-L9a) takes the weighted sums the same way: u8 P x i8 V, AVX-VNNI's own signedness
//! (`vpdpbusd` multiplies unsigned bytes by signed ones). Each key/value head's values round to i8 at
//! one scale a dimension (amax over the positions / 127, ties to even), made afresh each call like
//! the keys', so the scale leaves the integer sum over positions. Each query head's softmax row
//! rounds to u8 in steps of its maximum / 255, and down after adding a fixed dither by position (the
//! golden-ratio sequence), not by plain rounding: a weight under half a step is not cut to 0 but
//! kept in expectation, so the row's tail keeps its mass. One lane sums four positions' products in
//! i32, exactly; the sum moves to f32 every `PV_FLUSH` groups, before i32 could overflow.

use crate::quant::TokQ8;

/// Positions a block holds, as the key cache's blocks (`qwen3::STEPS`).
pub const LANES: usize = 8;

/// A head turned by the normalised Walsh-Hadamard transform before it rounds, keys and queries alike
/// (`q4h::hadamard`, a block of `q4h::HAD` at a time): orthonormal, so every dot is unchanged, while a
/// few large dimensions (Qwen3's keys have them) spread over the head instead of setting its one scale
/// and rounding the rest to nothing. A head that is not whole blocks is left as it is.
pub fn turn(head: &mut [f32]) {
    if head.len().is_multiple_of(crate::q4h::HAD) {
        crate::q4h::hadamard(head);
    }
}

/// A pointer tasks write through, each to its own part.
struct Out<T>(*mut T);
// SAFETY: every task that holds one writes only its own part of the buffer, which outlives the dispatch.
unsafe impl<T> Sync for Out<T> {}

/// Heads a task turns: enough that a task is worth dispatching.
const TURN_HEADS: usize = 16;

/// A chunk's query heads of `hd` for level 3's scores: each turned (`turn`), then rounded to one
/// scale a head (`TokQ8`), all shared out over `team` (the rayon pool without one): the prompt's own
/// team, whose workers spin between its regions, so work handed to the rayon pool instead fought them
/// for the cores. Each head turns alone, so the bytes are the same however the heads are shared out.
pub fn queries(q: &[f32], hd: usize, team: Option<&crate::threads::Team>) -> TokQ8 {
    let mut t = q.to_vec();
    let heads = t.len() / hd;
    let out = Out(t.as_mut_ptr());
    crate::qwen3::run_on(team, heads.div_ceil(TURN_HEADS), &|g| {
        let out = &out;
        let (h0, h1) = (g * TURN_HEADS, ((g + 1) * TURN_HEADS).min(heads));
        // SAFETY: heads h0..h1 are this task's alone, inside `t`.
        let part = unsafe { std::slice::from_raw_parts_mut(out.0.add(h0 * hd), (h1 - h0) * hd) };
        part.chunks_exact_mut(hd).for_each(turn);
    });
    TokQ8::of_on(&t, hd, team)
}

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
        KeysQ8::of_on(kf, total, hd, nkv, None)
    }

    /// `of`, shared out over `team` (the rayon pool without one), as `queries` is and for its reason.
    /// Each dimension's centre is its own sum in order and each position rounds alone, so the bytes
    /// are the same however the work is shared out.
    pub fn of_on(kf: &[f32], total: usize, hd: usize, nkv: usize, team: Option<&crate::threads::Team>) -> KeysQ8 {
        let kvd = hd * nkv;
        let blocks = total.div_ceil(LANES);
        assert!(hd % 4 == 0 && kf.len() >= blocks * kvd * LANES);
        let at = |p: usize, e: usize| kf[p / LANES * kvd * LANES + e * LANES + p % LANES];
        // Each head's centre: the mean over the positions of each dimension, summed in order.
        const DIMS: usize = 32;
        let mut centre = vec![0f32; kvd];
        let cout = Out(centre.as_mut_ptr());
        crate::qwen3::run_on(team, kvd.div_ceil(DIMS), &|g| {
            let cout = &cout;
            for e in g * DIMS..((g + 1) * DIMS).min(kvd) {
                // SAFETY: dimension e is this task's alone, inside `centre`.
                unsafe { *cout.0.add(e) = (0..total).fold(0f32, |s, p| s + at(p, e)) / total.max(1) as f32 };
            }
        });
        let mut data = vec![0i8; blocks * kvd * LANES];
        let mut scale = vec![0f32; blocks * nkv * LANES];
        let mut neg_sums = vec![0i32; blocks * nkv * LANES];
        let (dout, sout, nout) = (Out(data.as_mut_ptr()), Out(scale.as_mut_ptr()), Out(neg_sums.as_mut_ptr()));
        crate::qwen3::run_on(team, blocks * nkv, &|bh| {
            let (dout, sout, nout) = (&dout, &sout, &nout);
            // SAFETY: block-head bh's bytes, scales and sums are this task's alone, inside the three.
            let (out, sc, ns) = unsafe {
                (
                    std::slice::from_raw_parts_mut(dout.0.add(bh * hd * LANES), hd * LANES),
                    std::slice::from_raw_parts_mut(sout.0.add(bh * LANES), LANES),
                    std::slice::from_raw_parts_mut(nout.0.add(bh * LANES), LANES),
                )
            };
            let (blk, kvh) = (bh / nkv, bh % nkv);
            // One position's centred head, kept from position to position.
            let mut v = vec![0f32; hd];
            for lane in 0..LANES {
                let p = blk * LANES + lane;
                if p >= total {
                    continue;
                }
                for (d, x) in v.iter_mut().enumerate() {
                    *x = at(p, kvh * hd + d) - centre[kvh * hd + d];
                }
                turn(&mut v);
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
        // A head is one of the queries' chunks (`quant::TOK_CHUNK`), so its one scale is `scale(row, 0)`.
        assert!(crate::quant::Packed8::available() && qs.n == self.hd && self.hd <= crate::quant::TOK_CHUNK && kvh < self.nkv);
        let g = blk * self.nkv + kvh;
        let (w, sc, ns) = (&self.data[g * self.hd * LANES..(g + 1) * self.hd * LANES], &self.scale[g * LANES..(g + 1) * LANES], &self.neg_sums[g * LANES..(g + 1) * LANES]);
        let u = &qs.u[row * self.hd..(row + 1) * self.hd];
        let f = qs.scale(row, 0) * scale;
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

/// Positions one lane of the level-9 sum takes at once: `vpdpbusd` adds four byte products a lane.
pub const PV_GROUP: usize = 4;

/// Groups summed in i32 before the sum moves to f32: a group adds at most 4 · 255 · 128 = 130,560,
/// so 8,192 groups stay under 1.07e9, half of i32's range.
pub const PV_FLUSH: usize = 8192;

/// A chunk's values for level 9: each key/value head's first `total` positions rounded to i8 at one
/// scale a dimension, four positions of a dimension to a 32-bit lane
/// (`data[((kvh * groups + g) * hd + d) * PV_GROUP + t % PV_GROUP]` for position `t` of group `g`).
pub struct ValsQ8 {
    data: Vec<i8>,
    scale: Vec<f32>,
    hd: usize,
    nkv: usize,
    groups: usize,
}

impl ValsQ8 {
    /// From `vf`, each key/value head's values position after position (`vf[kvh][t * hd + d]`), their
    /// first `total` positions. `hd` a multiple of 8. Positions past `total` in the last group are 0.
    pub fn of(vf: &[&[f32]], total: usize, hd: usize) -> ValsQ8 {
        use rayon::prelude::*;
        let nkv = vf.len();
        assert!(hd.is_multiple_of(8) && vf.iter().all(|v| v.len() >= total * hd));
        let groups = total.div_ceil(PV_GROUP);
        let scale: Vec<f32> = (0..nkv * hd)
            .into_par_iter()
            .map(|e| {
                let (kvh, d) = (e / hd, e % hd);
                (0..total).fold(0f32, |m, t| m.max(vf[kvh][t * hd + d].abs())) / 127.0
            })
            .collect();
        let mut data = vec![0i8; nkv * groups * hd * PV_GROUP];
        data.par_chunks_mut(hd * PV_GROUP).enumerate().for_each(|(kg, out)| {
            let (kvh, g) = (kg / groups, kg % groups);
            for j in 0..PV_GROUP {
                let t = g * PV_GROUP + j;
                if t >= total {
                    continue;
                }
                for d in 0..hd {
                    let s = scale[kvh * hd + d];
                    let id = if s > 0.0 { 1.0 / s } else { 0.0 };
                    out[d * PV_GROUP + j] = (vf[kvh][t * hd + d] * id).round_ties_even() as i8;
                }
            }
        });
        ValsQ8 { data, scale, hd, nkv, groups }
    }

    /// Key/value head `kvh`'s value at position `t`, dimension `d`, as rounded.
    #[cfg(test)]
    pub(crate) fn byte(&self, kvh: usize, t: usize, d: usize) -> i8 {
        self.data[((kvh * self.groups + t / PV_GROUP) * self.hd + d) * PV_GROUP + t % PV_GROUP]
    }

    /// Key/value head `kvh`'s scale for dimension `d`.
    #[cfg(test)]
    pub(crate) fn scale_of(&self, kvh: usize, d: usize) -> f32 {
        self.scale[kvh * self.hd + d]
    }

    /// Key/value head `kvh`'s values weighted by `p`, one query head's softmax over its first
    /// `p.len()` positions, into `o` (`hd`): P rounded by `p_bytes` into `bytes`, then the exact i32
    /// sum of u8 P x i8 V, scaled once by P's step and each dimension's scale. Needs AVX-VNNI
    /// (`quant::Packed8::available()`).
    pub fn sums(&self, kvh: usize, p: &[f32], o: &mut [f32], bytes: &mut Vec<u8>) {
        assert!(crate::quant::Packed8::available() && kvh < self.nkv && o.len() == self.hd && p.len().div_ceil(PV_GROUP) <= self.groups);
        let sp = p_bytes(p, bytes);
        let per = self.hd * PV_GROUP;
        let w = &self.data[kvh * self.groups * per..(kvh + 1) * self.groups * per];
        let sv = &self.scale[kvh * self.hd..(kvh + 1) * self.hd];
        // SAFETY: `available` was just asserted, so the features the kernel is compiled for are here.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            sums8(w, bytes, sv, sp, o)
        }
        #[cfg(not(target_arch = "x86_64"))]
        unreachable!("AVX-VNNI is x86 only")
    }
}

/// The fixed dither position `t`'s weight gets before it rounds down: the fractional part of
/// t times the golden ratio's inverse, a sequence that spreads evenly over [0, 1) at every length.
pub fn dither(t: usize) -> f32 {
    (t as f64 * 0.618_033_988_749_894_9).fract() as f32
}

/// `p` rounded to u8 steps of its maximum / 255, each down after adding `dither` of its position,
/// into `bytes`, padded with 0 to a whole number of `PV_GROUP`s; returns the step.
pub fn p_bytes(p: &[f32], bytes: &mut Vec<u8>) -> f32 {
    let pmax = p.iter().fold(0f32, |m, &x| m.max(x));
    let inv = if pmax > 0.0 { 255.0 / pmax } else { 0.0 };
    bytes.clear();
    bytes.extend(p.iter().enumerate().map(|(t, &x)| ((x * inv + dither(t)).floor() as i32).clamp(0, 255) as u8));
    bytes.resize(p.len().div_ceil(PV_GROUP) * PV_GROUP, 0);
    pmax / 255.0
}

/// One head's weighted sums: for each 64 dims, eight lanes of eight dims each take one AVX-VNNI step
/// a group (P's four bytes against the four positions' bytes of each dim), summed in i32 for up to
/// `PV_FLUSH` groups and then added into f32; at the end each dim times `sp` times its scale.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn sums8(w: &[i8], u: &[u8], sv: &[f32], sp: f32, o: &mut [f32]) {
    use std::arch::x86_64::*;
    let (hd, groups) = (o.len(), u.len() / PV_GROUP);
    assert!(hd.is_multiple_of(8) && u.len().is_multiple_of(PV_GROUP) && w.len() >= groups * hd * PV_GROUP && sv.len() >= hd);
    // SAFETY: group g's bytes for dims d0 + 8j .. d0 + 8j + 8 are w[(g * hd + d0 + 8j) * 4 ..][..32],
    // P's are u[4g .. 4g + 4], and sv and o hold hd: all inside their slices by the assert.
    unsafe {
        for d0 in (0..hd).step_by(64) {
            let lanes = (hd - d0).min(64) / 8;
            let mut f = [_mm256_setzero_ps(); 8];
            for f0 in (0..groups).step_by(PV_FLUSH) {
                let mut acc = [_mm256_setzero_si256(); 8];
                for g in f0..(f0 + PV_FLUSH).min(groups) {
                    let x = _mm256_set1_epi32((u.as_ptr().add(PV_GROUP * g) as *const i32).read_unaligned());
                    let base = w.as_ptr().add((g * hd + d0) * PV_GROUP);
                    for (j, a) in acc.iter_mut().enumerate().take(lanes) {
                        *a = _mm256_dpbusd_avx_epi32(*a, x, _mm256_loadu_si256(base.add(j * 32) as *const __m256i));
                    }
                }
                for j in 0..lanes {
                    f[j] = _mm256_add_ps(f[j], _mm256_cvtepi32_ps(acc[j]));
                }
            }
            for (j, fj) in f.iter().enumerate().take(lanes) {
                let s = _mm256_mul_ps(_mm256_set1_ps(sp), _mm256_loadu_ps(sv.as_ptr().add(d0 + 8 * j)));
                _mm256_storeu_ps(o.as_mut_ptr().add(d0 + 8 * j), _mm256_mul_ps(*fj, s));
            }
        }
    }
}

/// Fraction bits of [`exp_q`]'s fixed-point exponent: n stands for n / 2^EXP_FRAC.
pub const EXP_FRAC: u32 = 16;

/// log2(e) * 2^EXP_FRAC: a softmax's `score - row max`, times this and rounded to nearest even
/// ([`exp_q_in`]), is [`exp_q`]'s input. The card's kernels hold the same f32.
pub const EXP_SCALE: f32 = std::f32::consts::LOG2_E * 65536.0;

/// The mantissa's linear term in Q16; the square term is 2^16 minus it, so 2^f is exact at f = 0
/// and f = 1. 43274 minimises the worst relative error over every f: 0.269%
/// (`scripts/l6_c1.py`'s search in the run's materials).
pub const EXP_C1: u64 = 43274;

/// [`exp_q`]'s input for `x` = score − row max: `x * EXP_SCALE` to nearest even, saturating, so a
/// masked score of −3e38 gives i32::MIN.
#[inline]
pub fn exp_q_in(x: f32) -> i32 {
    (x * EXP_SCALE).round_ties_even() as i32
}

/// W-L6a's integer base-2 exponential (docs/WARP_GEARBOX.md, level 6) as f32 bits: 2^(n / 2^16).
/// The whole part is the exponent field; the fraction f (Q16) the mantissa,
/// f·(C1 + (2^16 − C1)·f / 2^16) / 2^16 in integers. 0 below 2^−126. The card's `exp_q` is this,
/// bit for bit.
#[inline]
pub fn exp_q_bits(n: i32) -> u32 {
    let i = n >> EXP_FRAC;
    if i < -126 {
        return 0;
    }
    let i = i.min(127);
    let f = (n & 0xffff) as u64;
    let m = (f * (EXP_C1 + (((65536 - EXP_C1) * f) >> 16))) >> 16;
    (((i + 127) as u32) << 23) | ((m as u32) << 7)
}

/// [`exp_q_bits`] as the f32 it is. n = 0 (the row's maximum) is exactly 1.0.
#[inline]
pub fn exp_q(n: i32) -> f32 {
    f32::from_bits(exp_q_bits(n))
}

/// Level 10's exponent's constant, in units of the f32 mantissa's last place: Schraudolph's 60801 on
/// a double's 20-bit high word, times 8. It minimises the RMS relative error over an octave: 1.770%,
/// 3.94% at worst (`scripts/schraudolph.py` in the run's materials).
pub const EXP_S_C: i64 = 486_408;

/// Level 10's first-order exponential (docs/WARP_GEARBOX.md §3, Schraudolph) on [`exp_q_in`]'s input,
/// as f32 bits: 2^(n / 2^16) as the float whose bits are n·2^7 + 127·2^23 − [`EXP_S_C`], the whole
/// part landing in the exponent field and the fraction in the mantissa as it is, linearly. The error
/// repeats each octave, so it cancels in a softmax's division and only there: never for SiLU. 0 where
/// the exponent field would fall below 1. The card's `exp_s` is this, bit for bit.
#[inline]
pub fn exp_s_bits(n: i32) -> u32 {
    let b = ((n as i64) << 7) + (127 << 23) - EXP_S_C;
    if b < 1 << 23 {
        return 0;
    }
    b.min(0x7f7f_ffff) as u32
}

/// [`exp_s_bits`] as the f32 it is.
#[inline]
pub fn exp_s(n: i32) -> f32 {
    f32::from_bits(exp_s_bits(n))
}

/// [`exp_q`] over a row.
pub fn exp_q_row(n: &[i32], out: &mut [f32]) {
    for (o, &v) in out.iter_mut().zip(n) {
        *o = exp_q(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// W-L6a: within 0.27% of 2^x everywhere it is not zero, exact at whole powers of two, never
    /// rising as n falls, and 0 below 2^-126.
    #[test]
    fn the_integer_exp2_is_two_to_the_power_within_its_bound_and_exact_at_whole_powers() {
        assert_eq!(exp_q(0).to_bits(), 1.0f32.to_bits(), "the row maximum is exactly 1");
        for k in 0..=126 {
            assert_eq!(exp_q(-(k << 16)), (-(k as f32)).exp2(), "2^-{k}");
        }
        let (mut worst, mut prev) = (0f64, f32::INFINITY);
        for n in (-20 * 65536..=0).rev() {
            let got = exp_q(n);
            assert!(got <= prev, "exp_q({n}) = {got} rises past exp_q({}) = {prev}", n + 1);
            prev = got;
            worst = worst.max((got as f64 / (n as f64 / 65536.0).exp2() - 1.0).abs());
        }
        assert!(worst < 0.0027, "worst relative error {worst}");
        assert_eq!(exp_q(-126 * 65536 - 1), 0.0);
        assert_eq!(exp_q(i32::MIN), 0.0);
        assert_eq!(exp_q_in(-3.0e38), i32::MIN, "a masked score");
        let x = -1.5f32;
        assert!((exp_q(exp_q_in(x)) / x.exp() - 1.0).abs() < 0.0027, "e^x through the scale");
    }

    /// Level 10: within Schraudolph's bounds of 2^x over an octave (1.770% rms, 3.94% at worst), the
    /// same error every octave (one octave down is exactly half), never rising as n falls, and 0 where
    /// the exponent field would fall below 1.
    #[test]
    fn the_first_order_exp2_is_within_schraudolphs_bounds_and_the_same_each_octave() {
        let (mut sq, mut worst, mut prev) = (0f64, 0f64, f32::INFINITY);
        for n in (-65536..=0).rev() {
            let got = exp_s(n);
            assert!(got <= prev, "exp_s({n}) = {got} rises past exp_s({}) = {prev}", n + 1);
            prev = got;
            let r = got as f64 / (n as f64 / 65536.0).exp2() - 1.0;
            sq += r * r;
            worst = worst.max(r.abs());
            for k in 1..=60 {
                assert_eq!(exp_s(n - (k << 16)), got * (-(k as f32)).exp2(), "exp_s({n}) and {k} octaves down");
            }
        }
        let rms = (sq / 65537.0).sqrt();
        assert!((0.0176..0.0178).contains(&rms), "rms relative error {rms}");
        assert!((0.0393..0.0395).contains(&worst), "worst relative error {worst}");
        assert_eq!(exp_s(-126 * 65536 - 65536), 0.0, "the exponent field would be 0");
        assert_eq!(exp_s(i32::MIN), 0.0, "a masked score");
        assert!(exp_s(-125 * 65536) > 0.0);
    }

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

    /// The prompt shares the keys and queries out over its team: the same bytes and scales as the
    /// rayon pool's, a part-filled last block and a part-filled last task of heads included.
    #[test]
    fn a_team_rounds_the_same_keys_and_queries_as_the_pool() {
        let mut rnd = xorshift(0x0015_7ea3_0000_5eed);
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        // A part-filled last block, and heads not a whole number of turning tasks.
        let (total, hd, nkv, rows) = (37usize, 128usize, 2usize, 19usize);
        let (kf, q) = case(&mut rnd, total, hd, nkv, rows);
        let (a, b) = (KeysQ8::of(&kf, total, hd, nkv), KeysQ8::of_on(&kf, total, hd, nkv, Some(&team)));
        assert_eq!(a.data, b.data);
        assert_eq!(a.scale.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.scale.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        assert_eq!(a.neg_sums, b.neg_sums);
        let (qa, qb) = (queries(&q, hd, None), queries(&q, hd, Some(&team)));
        assert_eq!(qa.u, qb.u);
        assert_eq!(qa.d.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), qb.d.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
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
        let qs = queries(&q, hd, None);
        let kvd = hd * nkv;
        let at = |p: usize, e: usize| kf[p / LANES * kvd * LANES + e * LANES + p % LANES];
        let scale = 1.0 / (hd as f32).sqrt();
        for kvh in 0..nkv {
            let centre: Vec<f32> = (0..hd).map(|d| (0..total).fold(0f32, |s, p| s + at(p, kvh * hd + d)) / total as f32).collect();
            for p in 0..total {
                let mut v: Vec<f32> = (0..hd).map(|d| at(p, kvh * hd + d) - centre[d]).collect();
                crate::q4h::hadamard(&mut v);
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

    /// `nkv` heads of `total` values of `hd` dims, position after position, and a softmax-shaped row
    /// of `n` weights over them: positive, summing to 1, one of them far the largest.
    fn pv_case(rnd: &mut impl FnMut() -> u64, total: usize, hd: usize, nkv: usize, n: usize) -> (Vec<Vec<f32>>, Vec<f32>) {
        let vf = (0..nkv).map(|_| (0..total * hd).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect()).collect();
        let mut p: Vec<f32> = (0..n).map(|_| ((rnd() % 1000) as f32 * -0.01).exp()).collect();
        p[n / 3] = 40.0;
        let s: f32 = p.iter().sum();
        p.iter_mut().for_each(|x| *x /= s);
        (vf, p)
    }

    /// Level 9's sums, from the definition one position at a time: each value rounded at its
    /// dimension's scale, each weight by `p_bytes`, the products summed in i64 per run of `PV_FLUSH`
    /// groups, each run added into f32 in order, then times the step times the scale.
    fn pv_reference(v: &[f32], total: usize, hd: usize, p: &[f32]) -> Vec<f32> {
        let mut bytes = Vec::new();
        let sp = p_bytes(p, &mut bytes);
        (0..hd)
            .map(|d| {
                let s = (0..total).fold(0f32, |m, t| m.max(v[t * hd + d].abs())) / 127.0;
                let id = if s > 0.0 { 1.0 / s } else { 0.0 };
                let mut f = 0f32;
                for run in (0..p.len()).collect::<Vec<_>>().chunks(PV_FLUSH * PV_GROUP) {
                    let sum: i64 = run.iter().map(|&t| bytes[t] as i64 * (v[t * hd + d] * id).round_ties_even() as i8 as i64).sum();
                    f += sum as f32;
                }
                f * (sp * s)
            })
            .collect()
    }

    /// Each weighted sum is the exact integer sum of u8 P x i8 V scaled once, bit for bit against the
    /// definition: every dimension and head, rows ending mid-group and on a group, and a row long
    /// enough that its sum moves to f32 more than once.
    #[test]
    fn each_level_nine_sum_is_the_exact_integer_sum_of_u8_p_and_i8_v_scaled_once() {
        if !crate::quant::Packed8::available() {
            return println!("SKIPPED: no AVX-VNNI");
        }
        let mut rnd = xorshift(0x0015_9a77_5e5e_0009);
        for (total, hd, nkv, ns) in [(37usize, 128usize, 2usize, vec![37usize, 36, 5, 1]), (2 * PV_FLUSH * PV_GROUP + 9, 16, 1, vec![2 * PV_FLUSH * PV_GROUP + 9, PV_FLUSH * PV_GROUP])] {
            for &n in &ns {
                let (vf, p) = pv_case(&mut rnd, total, hd, nkv, n);
                let parts: Vec<&[f32]> = vf.iter().map(|v| v.as_slice()).collect();
                let vals = ValsQ8::of(&parts, total, hd);
                let mut bytes = Vec::new();
                for (kvh, v) in vf.iter().enumerate() {
                    let mut got = vec![f32::NAN; hd];
                    vals.sums(kvh, &p, &mut got, &mut bytes);
                    let want = pv_reference(v, total, hd, &p);
                    let at = got.iter().zip(&want).position(|(a, b)| a.to_bits() != b.to_bits());
                    assert!(at.is_none(), "{total} positions, row of {n}, head {kvh}: first differs at dim {at:?}");
                }
            }
        }
    }

    /// The dither keeps a row's tail: weights each under half a step, which rounding to nearest would
    /// all make 0, keep their summed mass within 2% (each is rounded to 0 or 1 step, by position).
    #[test]
    fn the_dither_keeps_the_mass_of_weights_under_half_a_step() {
        let n = 4000;
        let mut p = vec![0.3 / 255.0; n];
        p[0] = 1.0;
        let mut bytes = Vec::new();
        let sp = p_bytes(&p, &mut bytes);
        assert_eq!(bytes[0], 255, "the largest weight is the top step");
        assert!((255.0 * sp - 1.0).abs() <= f32::EPSILON, "the top step reads back as {} for the largest weight 1", 255.0 * sp);
        let kept: f32 = bytes[1..n].iter().map(|&b| b as f32 * sp).sum();
        let had: f32 = p[1..].iter().sum();
        assert!((kept - had).abs() < 0.02 * had, "the tail kept {kept} of {had}");
        let nearest = p[1..].iter().filter(|&&x| (x / sp).round() > 0.0).count();
        assert_eq!(nearest, 0, "rounding to nearest would have kept none of it");
    }

    /// Against the f32 sum, each level-9 sum is off by no more than its rounding allows: per position
    /// a step of P times |v| (the dither's floor) plus the weight times half a step of v.
    #[test]
    fn a_level_nine_sum_is_the_f32_sum_within_its_roundings() {
        if !crate::quant::Packed8::available() {
            return println!("SKIPPED: no AVX-VNNI");
        }
        let mut rnd = xorshift(0x0015_9b0d_0000_0009);
        let (total, hd) = (300usize, 128usize);
        let (vf, p) = pv_case(&mut rnd, total, hd, 1, total);
        let vals = ValsQ8::of(&[vf[0].as_slice()], total, hd);
        let (mut got, mut bytes) = (vec![0f32; hd], Vec::new());
        vals.sums(0, &p, &mut got, &mut bytes);
        let sp = p.iter().fold(0f32, |m, &x| m.max(x)) / 255.0;
        for d in 0..hd {
            let v = |t: usize| vf[0][t * hd + d];
            let sv = (0..total).fold(0f32, |m, t| m.max(v(t).abs())) / 127.0;
            let exact: f64 = (0..total).map(|t| p[t] as f64 * v(t) as f64).sum();
            let bound: f64 = (0..total).map(|t| sp as f64 * v(t).abs() as f64 + p[t] as f64 * sv as f64 / 2.0).sum::<f64>() * 1.001;
            let err = (got[d] as f64 - exact).abs();
            assert!(err <= bound, "dim {d}: {} against {exact}, off {err}, bound {bound}", got[d]);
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
        let qs = queries(&q, hd, None);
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
