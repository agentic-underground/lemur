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
                    4 => dot_q8_0_tile_avx2::<4>(row, x, n, &mut out[c..]),
                    5 => dot_q8_0_tile_avx2::<5>(row, x, n, &mut out[c..]),
                    6 => dot_q8_0_tile_avx2::<6>(row, x, n, &mut out[c..]),
                    7 => dot_q8_0_tile_avx2::<7>(row, x, n, &mut out[c..]),
                    _ => dot_q8_0_tile_avx2::<8>(row, x, n, &mut out[c..]),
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
pub(crate) const TILE: usize = 8;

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

/// Columns of activations rounded to 8 bits for an integer dot with Q8_0 rows: `n` values a
/// column, and per block of 32 a scale `d` with the block's 32 signed bytes, its largest magnitude
/// at ±127. Each column is rounded on its own, so a column's bytes do not depend on its neighbours.
pub struct Q8Cols {
    pub q: Vec<i8>,
    /// The bytes plus 128, as unsigned bytes: what `Packed8` multiplies its signed weights by.
    pub u: Vec<u8>,
    pub d: Vec<f32>,
    pub n: usize,
}

impl Q8Cols {
    /// `xs` holds columns of `n` values one after another; `n` is a multiple of 32.
    pub fn of(xs: &[f32], n: usize) -> Q8Cols {
        Q8Cols::of_on(xs, n, None)
    }

    /// `of`, its blocks shared out over `team` (the rayon pool without one). Each block is rounded
    /// alone, so the bytes are the same however the blocks are shared out.
    pub fn of_on(xs: &[f32], n: usize, team: Option<&crate::threads::Team>) -> Q8Cols {
        Q8Cols { q: Vec::new(), u: Vec::new(), d: Vec::new(), n }.refill_on(xs, n, team)
    }

    /// `of_on` into this one's buffers, grown where they are short and never cleared: every byte
    /// and scale is written before it is read, so the result is `of_on`'s, byte for byte. A
    /// prompt's every layer rounds inputs of the same sizes, and fresh buffers of megabytes each
    /// were fresh pages, faulted in on every call.
    pub fn refill_on(self, xs: &[f32], n: usize, team: Option<&crate::threads::Team>) -> Q8Cols {
        use rayon::prelude::*;
        debug_assert!(n % 32 == 0 && xs.len() % n.max(1) == 0);
        let blocks = xs.len() / 32;
        let Q8Cols { mut q, mut u, mut d, .. } = self;
        q.resize(blocks * 32, 0);
        u.resize(blocks * 32, 0);
        d.resize(blocks, 0.0);
        const PER: usize = 128;
        struct Out(*mut i8, *mut u8, *mut f32);
        // SAFETY: each task writes its own blocks of the three buffers, which outlive the dispatch.
        unsafe impl Sync for Out {}
        impl Out {
            #[allow(clippy::mut_from_ref)]
            fn at(&self, b0: usize, nb: usize) -> (&mut [i8], &mut [u8], &mut [f32]) {
                // SAFETY: blocks b0..b0 + nb are this task's alone, inside all three buffers.
                unsafe {
                    (
                        std::slice::from_raw_parts_mut(self.0.add(b0 * 32), nb * 32),
                        std::slice::from_raw_parts_mut(self.1.add(b0 * 32), nb * 32),
                        std::slice::from_raw_parts_mut(self.2.add(b0), nb),
                    )
                }
            }
        }
        let out = Out(q.as_mut_ptr(), u.as_mut_ptr(), d.as_mut_ptr());
        let one = |t: usize| {
            let (b0, b1) = (t * PER, (t * PER + PER).min(blocks));
            let (qs, us, ds) = out.at(b0, b1 - b0);
            round_blocks(&xs[b0 * 32..b1 * 32], qs, us, ds);
        };
        let tasks = blocks.div_ceil(PER);
        match team {
            Some(team) => team.run(tasks, &one),
            None => (0..tasks).into_par_iter().for_each(one),
        }
        Q8Cols { q, u, d, n }
    }
}

/// Blocks of 32 values to a scale and 32 signed bytes, as the card's `quant_q8` kernel rounds them:
/// the scale is amax / 127 and each value times its inverse goes to the nearest byte, ties to even.
/// AVX2 where the CPU has it, which rounds the same products the same way. Each byte also goes to
/// `u` plus 128 (`Q8Cols::u`) in the same pass.
fn round_blocks(xs: &[f32], q: &mut [i8], u: &mut [u8], d: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature this function is compiled for was just detected.
        return unsafe { round_blocks_avx2(xs, q, u, d) };
    }
    for (((blk, qb), ub), db) in xs.chunks_exact(32).zip(q.chunks_exact_mut(32)).zip(u.chunks_exact_mut(32)).zip(d) {
        let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let s = amax / 127.0;
        *db = s;
        // 1 / s, not 127 / amax: the card's quant_q8 kernel rounds with this one, and the two can
        // differ in the last bit, which moves a byte now and then.
        let id = if s > 0.0 { 1.0 / s } else { 0.0 };
        for ((o, ou), v) in qb.iter_mut().zip(ub.iter_mut()).zip(blk) {
            *o = (v * id).round_ties_even() as i8;
            *ou = *o as u8 ^ 0x80;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn round_blocks_avx2(xs: &[f32], q: &mut [i8], u: &mut [u8], d: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = xs.len() / 32;
    assert!(q.len() >= nb * 32 && u.len() >= nb * 32 && d.len() >= nb);
    // SAFETY: block b spans xs[b*32 .. b*32+32], q[b*32 .. b*32+32] and u's, in bounds by the assert.
    unsafe {
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let flip = _mm256_set1_epi8(0x80u8 as i8);
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for b in 0..nb {
            let x = xs.as_ptr().add(b * 32);
            let v = [_mm256_loadu_ps(x), _mm256_loadu_ps(x.add(8)), _mm256_loadu_ps(x.add(16)), _mm256_loadu_ps(x.add(24))];
            let m = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v[0], abs), _mm256_and_ps(v[1], abs)), _mm256_max_ps(_mm256_and_ps(v[2], abs), _mm256_and_ps(v[3], abs)));
            let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
            let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            let amax = _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
            let s = amax / 127.0;
            *d.get_unchecked_mut(b) = s;
            let id = _mm256_set1_ps(if s > 0.0 { 1.0 / s } else { 0.0 });
            // The default rounding mode: nearest, ties to even.
            let i = v.map(|vi| _mm256_cvtps_epi32(_mm256_mul_ps(vi, id)));
            let p = _mm256_packs_epi16(_mm256_packs_epi32(i[0], i[1]), _mm256_packs_epi32(i[2], i[3]));
            let p = _mm256_permutevar8x32_epi32(p, order);
            _mm256_storeu_si256(q.as_mut_ptr().add(b * 32) as *mut __m256i, p);
            _mm256_storeu_si256(u.as_mut_ptr().add(b * 32) as *mut __m256i, _mm256_xor_si256(p, flip));
        }
    }
}

/// One Q8_0 row dotted with columns `c0..c0 + out.len()` of `xs`, as whole numbers: per block, the
/// 32 byte products summed exactly, then `sum * (d_w * d_x)` fused into the f32 total, block after
/// block — the card's arithmetic, and `Packed8`'s, to the bit. Each column's result is the same
/// whichever columns share its tile. AVX-VNNI where the CPU has it, AVX2 otherwise; `None` where it
/// has neither, for the caller's f32 path. Where `Packed8` can run, it is several times faster.
pub fn dot_many_q8(row: &[u8], xs: &Q8Cols, c0: usize, out: &mut [f32]) -> Option<()> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c") {
        let vnni = std::is_x86_feature_detected!("avxvnni");
        let mut c = 0;
        while c < out.len() {
            let rem = out.len() - c;
            let (cc, o) = (c0 + c, &mut out[c..]);
            macro_rules! tile {
                ($n:literal) => {
                    // SAFETY: the features these functions are compiled for were just detected.
                    unsafe {
                        if vnni {
                            dot_q8_q8_tile_vnni::<$n>(row, xs, cc, o)
                        } else {
                            dot_q8_q8_tile_avx2::<$n>(row, xs, cc, o)
                        }
                    }
                };
            }
            match rem {
                1 => tile!(1),
                2 => tile!(2),
                3 => tile!(3),
                4 => tile!(4),
                5 => tile!(5),
                6 => tile!(6),
                7 => tile!(7),
                _ => tile!(8),
            }
            c += TILE;
        }
        return Some(());
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dot_q8_q8_tile_vnni<const N: usize>(row: &[u8], xs: &Q8Cols, c0: usize, out: &mut [f32]) {
    // SAFETY: the caller detected every feature the body needs.
    unsafe { dot_q8_q8_tile::<N, true>(row, xs, c0, out) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_q8_tile_avx2<const N: usize>(row: &[u8], xs: &Q8Cols, c0: usize, out: &mut [f32]) {
    // SAFETY: the caller detected every feature the body needs.
    unsafe { dot_q8_q8_tile::<N, false>(row, xs, c0, out) }
}

/// What a group of eight rows holds per block in a `Packed8`: their eight f16 scales (16 bytes),
/// then their 32 bytes each, interleaved four at a time (256 bytes). 272 bytes, as the file's eight
/// Q8_0 blocks are: decode reads the packing at the file's own cost.
const PACKED_BLOCK: usize = 16 + 256;

/// A Q8_0 matrix's rows in groups of eight, packed once for the CPU. Per group and block: the eight
/// rows' f16 scales, then eight 32-byte registers each holding four consecutive bytes of all eight
/// rows, so one AVX-VNNI instruction does four multiply-adds for each of the eight rows. The same
/// bytes as the file's blocks, rearranged. Beside them, each row's block of bytes summed and
/// negated (`-Σw`, within ±4064, an i16), which only the prompt reads: its columns go in as
/// unsigned bytes, their own plus 128 (`Q8Cols::u`), and `128 · -Σw` takes the 128 back off, so
/// each block's sum is exact and is scaled and summed as the card does (`gpu.rs`), the card's
/// result to the bit. Rows past the last whole group are not held: the caller dots them one at a
/// time.
pub struct Packed8 {
    data: Vec<u8>,
    neg_sums: Vec<i16>,
    groups: usize,
    nb: usize,
}

impl Packed8 {
    /// Whether this CPU can run the packed dot: AVX2, FMA, F16C and AVX-VNNI.
    pub fn available() -> bool {
        #[cfg(target_arch = "x86_64")]
        return std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("avxvnni");
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    /// `rows` Q8_0 rows of `n` values, one after another in `bytes`; `n` is a multiple of 32.
    pub fn of(bytes: &[u8], rows: usize, n: usize) -> Packed8 {
        Packed8 { data: Vec::new(), neg_sums: Vec::new(), groups: 0, nb: 0 }.refill(bytes, rows, n)
    }

    /// `of` into this one's buffers, grown where they are short: every byte and sum is written
    /// before it is read, so the result is `of`'s, byte for byte. Fresh buffers of megabytes are
    /// fresh pages, faulted in on every call; a warp expert packs one each matmul.
    pub fn refill(self, bytes: &[u8], rows: usize, n: usize) -> Packed8 {
        use rayon::prelude::*;
        let (nb, groups) = (n / 32, rows / 8);
        let rb = nb * 34;
        assert!(n % 32 == 0 && bytes.len() >= rows * rb);
        let Packed8 { mut data, mut neg_sums, .. } = self;
        data.resize(groups * nb * PACKED_BLOCK, 0);
        neg_sums.resize(groups * nb * 8, 0);
        data.par_chunks_mut(nb * PACKED_BLOCK).zip(neg_sums.par_chunks_mut(nb * 8)).enumerate().for_each(|(g, (grp, sums))| {
            for (b, (o, s)) in grp.chunks_exact_mut(PACKED_BLOCK).zip(sums.chunks_exact_mut(8)).enumerate() {
                for r in 0..8 {
                    let blk = &bytes[(g * 8 + r) * rb + b * 34..][..34];
                    o[r * 2..r * 2 + 2].copy_from_slice(&blk[..2]);
                    s[r] = -blk[2..].iter().map(|&w| w as i8 as i16).sum::<i16>();
                    for j in 0..8 {
                        o[16 + j * 32 + r * 4..16 + j * 32 + r * 4 + 4].copy_from_slice(&blk[2 + 4 * j..2 + 4 * j + 4]);
                    }
                }
            }
        });
        Packed8 { data, neg_sums, groups, nb }
    }

    /// Whole groups of eight rows held.
    pub fn groups(&self) -> usize {
        self.groups
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        self.data.len() + self.neg_sums.len() * 2
    }

    /// The bytes `of` would hold for `rows` rows of `n` values.
    pub fn bytes_for(rows: usize, n: usize) -> usize {
        rows / 8 * (n / 32) * (PACKED_BLOCK + 16)
    }

    /// Group `g`'s eight rows dotted with `x`, f32 activations, into `out[..8]`: decode's dot, each
    /// row `dot_q8_0` of its row in the file, bit for bit. Needs `available()`.
    pub fn dot_f32(&self, g: usize, x: &[f32], out: &mut [f32]) {
        assert!(Self::available() && g < self.groups && x.len() == self.nb * 32 && out.len() >= 8);
        let grp = &self.data[g * self.nb * PACKED_BLOCK..(g + 1) * self.nb * PACKED_BLOCK];
        // SAFETY: `available` was just asserted, so the features the kernel is compiled for are here.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            packed_dot_f32(grp, x, out)
        }
    }

    /// Group `g`'s eight rows dotted with columns `c0..` of `xs`: column `c0 + c`'s eight results in
    /// `out[c * 8..c * 8 + 8]`, for `out.len() / 8` columns. Each column's bits are the same
    /// whichever columns share its call. Needs `available()`.
    pub fn dot(&self, g: usize, xs: &Q8Cols, c0: usize, out: &mut [f32]) {
        assert!(Self::available() && g < self.groups && xs.n == self.nb * 32 && out.len() % 8 == 0);
        let grp = &self.data[g * self.nb * PACKED_BLOCK..(g + 1) * self.nb * PACKED_BLOCK];
        let sums = &self.neg_sums[g * self.nb * 8..(g + 1) * self.nb * 8];
        let cols = out.len() / 8;
        let mut c = 0;
        while c < cols {
            let o = &mut out[c * 8..];
            let step = if cols - c >= 8 { 8 } else { 4 };
            // SAFETY: `available` was just asserted, so the features the tile is compiled for are here.
            #[cfg(target_arch = "x86_64")]
            unsafe {
                match cols - c {
                    1 => packed_tile::<1>(grp, sums, xs, c0 + c, o),
                    2 => packed_tile::<2>(grp, sums, xs, c0 + c, o),
                    3 => packed_tile::<3>(grp, sums, xs, c0 + c, o),
                    4..=7 => packed_tile::<4>(grp, sums, xs, c0 + c, o),
                    _ => packed_tile8(grp, sums, xs, c0 + c, o),
                }
            }
            c += step;
        }
    }
}

/// One group's eight rows, one lane each, against f32 activations, in `dot_q8_0_avx2`'s arithmetic:
/// that function keeps eight lanes per row, lane l summing elements l, 8+l, 16+l and 24+l of each
/// block (a multiply, then three fused steps) and taking the block into its total by the scale.
/// Here `acc[l]` holds lane l of all eight rows, so each row sees the same operations in the same
/// order, and the lanes are folded as that function folds them: ((0+4)+(2+6))+((1+5)+(3+7)).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn packed_dot_f32(grp: &[u8], x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = x.len() / 32;
    assert!(grp.len() >= nb * PACKED_BLOCK && out.len() >= 8);
    // SAFETY: block b is grp[b*272 .. b*272+272] and x[b*32 .. b*32+32]; out holds 8; all in bounds
    // by the assert.
    unsafe {
        let (gp, xp) = (grp.as_ptr(), x.as_ptr());
        // A register holds bytes t = 0..4 of eight rows, a 32-bit lane per row. One byte shuffle
        // turns each 128-bit half's 4×4 bytes around (dword t = byte t of its four rows) and one
        // dword permute pairs the halves, so 64-bit lane t holds byte t of rows 0..8 in order, ready
        // to widen: shuffle-port work, leaving the multiply ports to the arithmetic.
        let turn = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        let pair = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let wide = |v: __m128i| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
        let mut acc = [_mm256_setzero_ps(); 8];
        for b in 0..nb {
            let p = gp.add(b * PACKED_BLOCK);
            let d = _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i));
            let xb = xp.add(b * 32);
            // Element k = l + 8m sits in register k / 4 = 2m + l / 4, byte k % 4 = l % 4: lanes
            // 0..4 come from the even registers, 4..8 from the odd, m rising through each.
            for half in 0..2 {
                let mut s = [_mm256_setzero_ps(); 4];
                for m in 0..4 {
                    let v = _mm256_loadu_si256(p.add(16 + (2 * m + half) * 32) as *const __m256i);
                    let v = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v, turn), pair);
                    let (lo, hi) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
                    let f = [wide(lo), wide(_mm_srli_si128::<8>(lo)), wide(hi), wide(_mm_srli_si128::<8>(hi))];
                    for (t, st) in s.iter_mut().enumerate() {
                        let xv = _mm256_set1_ps(*xb.add(8 * m + 4 * half + t));
                        *st = if m == 0 { _mm256_mul_ps(f[t], xv) } else { _mm256_fmadd_ps(f[t], xv, *st) };
                    }
                }
                for (t, st) in s.iter().enumerate() {
                    acc[4 * half + t] = _mm256_fmadd_ps(d, *st, acc[4 * half + t]);
                }
            }
        }
        let sum = _mm256_add_ps(
            _mm256_add_ps(_mm256_add_ps(acc[0], acc[4]), _mm256_add_ps(acc[2], acc[6])),
            _mm256_add_ps(_mm256_add_ps(acc[1], acc[5]), _mm256_add_ps(acc[3], acc[7])),
        );
        _mm256_storeu_ps(out.as_mut_ptr(), sum);
    }
}

/// One group's eight rows against `N` columns from `c0`. Per block and column: eight AVX-VNNI
/// steps from the bias give each row's exact integer sum, which is fused into its f32 total with
/// the product of the two scales, block after block, as the card does.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn packed_tile<const N: usize>(grp: &[u8], sums: &[i16], xs: &Q8Cols, c0: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let (n, nb) = (xs.n, xs.n / 32);
    assert!(grp.len() >= nb * PACKED_BLOCK && sums.len() >= nb * 8 && xs.u.len() >= (c0 + N) * n && xs.d.len() >= (c0 + N) * nb && out.len() >= N * 8);
    // SAFETY: block b is grp[b*272 .. b*272+272] and sums[b*8 .. b*8+8]; column c's bytes
    // up[c*n + b*32 .. + 32] and its scale dp[c*nb + b]; out holds N groups of 8; all in bounds by
    // the assert.
    unsafe {
        let (gp, sp, up, dp) = (grp.as_ptr(), sums.as_ptr(), xs.u.as_ptr().add(c0 * n), xs.d.as_ptr().add(c0 * nb));
        let mut acc = [_mm256_setzero_ps(); N];
        for b in 0..nb {
            let p = gp.add(b * PACKED_BLOCK);
            let dw = _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i));
            // 128 · -Σw: the 128 the unsigned columns carry, taken back off.
            let bias = _mm256_slli_epi32::<7>(_mm256_cvtepi16_epi32(_mm_loadu_si128(sp.add(b * 8) as *const __m128i)));
            let w: [__m256i; 8] = std::array::from_fn(|j| _mm256_loadu_si256(p.add(16 + j * 32) as *const __m256i));
            for (c, a) in acc.iter_mut().enumerate() {
                let x = up.add(c * n + b * 32) as *const i32;
                let mut s = bias;
                for (j, wj) in w.iter().enumerate() {
                    s = _mm256_dpbusd_avx_epi32(s, _mm256_set1_epi32(x.add(j).read_unaligned()), *wj);
                }
                *a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(dw, _mm256_set1_ps(*dp.add(c * nb + b))), *a);
            }
        }
        for (c, a) in acc.iter().enumerate() {
            _mm256_storeu_ps(out.as_mut_ptr().add(c * 8), *a);
        }
    }
}

/// `packed_tile` for eight columns, the loops turned around: each of a block's eight weight registers
/// is loaded once and used for all eight columns, and the eight columns' sums are eight independent
/// chains, where `packed_tile` keeps one chain of eight steps per column and reloads the weights for
/// every four columns. The integer sums are exact in any order, and each column's f32 total takes
/// them in the same order as `packed_tile`, so every result is its bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn packed_tile8(grp: &[u8], sums: &[i16], xs: &Q8Cols, c0: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    const N: usize = 8;
    let (n, nb) = (xs.n, xs.n / 32);
    assert!(grp.len() >= nb * PACKED_BLOCK && sums.len() >= nb * 8 && xs.u.len() >= (c0 + N) * n && xs.d.len() >= (c0 + N) * nb && out.len() >= N * 8);
    // SAFETY: as `packed_tile`: block b is grp[b*272 .. b*272+272] and sums[b*8 .. b*8+8]; column
    // c's bytes up[c*n + b*32 .. + 32] and its scale dp[c*nb + b]; out holds N groups of 8; all in
    // bounds by the assert.
    unsafe {
        let (gp, sp, up, dp) = (grp.as_ptr(), sums.as_ptr(), xs.u.as_ptr().add(c0 * n), xs.d.as_ptr().add(c0 * nb));
        let mut acc = [_mm256_setzero_ps(); N];
        for b in 0..nb {
            let p = gp.add(b * PACKED_BLOCK);
            // 128 · -Σw: the 128 the unsigned columns carry, taken back off.
            let bias = _mm256_slli_epi32::<7>(_mm256_cvtepi16_epi32(_mm_loadu_si128(sp.add(b * 8) as *const __m128i)));
            let mut s = [bias; N];
            for j in 0..8 {
                let wj = _mm256_loadu_si256(p.add(16 + j * 32) as *const __m256i);
                for (c, sc) in s.iter_mut().enumerate() {
                    let x = (up.add(c * n + b * 32) as *const i32).add(j).read_unaligned();
                    *sc = _mm256_dpbusd_avx_epi32(*sc, _mm256_set1_epi32(x), wj);
                }
            }
            let dw = _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i));
            for (c, a) in acc.iter_mut().enumerate() {
                *a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s[c]), _mm256_mul_ps(dw, _mm256_set1_ps(*dp.add(c * nb + b))), *a);
            }
        }
        for (c, a) in acc.iter().enumerate() {
            _mm256_storeu_ps(out.as_mut_ptr().add(c * 8), *a);
        }
    }
}

/// The tile, inlined into a caller compiled for its features. A block's byte products are summed
/// as u8 × i8: the row's magnitudes times the columns' bytes carrying the row's signs, which is the
/// signed product. VNNI sums four of them into each i32 lane in one instruction; AVX2 sums pairs
/// into i16 (at most 2 × 127 × 127, never saturating, as both sides are within ±127) and then
/// pairs of those into i32. The eight i32 lanes are then summed, exactly, to the block's sum.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn dot_q8_q8_tile<const N: usize, const VNNI: bool>(row: &[u8], xs: &Q8Cols, c0: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let (n, nb) = (xs.n, xs.n / 32);
    assert!(row.len() >= nb * 34 && xs.q.len() >= (c0 + N) * n && xs.d.len() >= (c0 + N) * nb && out.len() >= N);
    let mut acc = [0.0f32; N];
    // SAFETY: block b spans rp[b*34 .. b*34+34], column c's bytes qp[c*n + b*32 .. + 32] and its
    // scale dp[c*nb + b]; all in bounds by the assert.
    unsafe {
        let (rp, qp, dp) = (row.as_ptr(), xs.q.as_ptr().add(c0 * n), xs.d.as_ptr().add(c0 * nb));
        let ones = _mm256_set1_epi16(1);
        for b in 0..nb {
            let blk = rp.add(b * 34);
            let h = (blk as *const u16).read_unaligned();
            let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
            let w = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            let aw = _mm256_sign_epi8(w, w);
            for (c, a) in acc.iter_mut().enumerate() {
                let x = _mm256_loadu_si256(qp.add(c * n + b * 32) as *const __m256i);
                let sx = _mm256_sign_epi8(x, w);
                let p = if VNNI {
                    _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), aw, sx)
                } else {
                    _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones)
                };
                // The block's exact integer sum, then one fused step: the card's arithmetic.
                let s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p));
                let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
                let s = _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<1>(s)));
                *a = (s as f32).mul_add(dw * *dp.add(c * nb + b), *a);
            }
        }
    }
    out[..N].copy_from_slice(&acc);
}

/// `dot_q8_q8_tile::<8>`'s bits, its eight columns' block sums folded together: one row against
/// columns `c0..c0 + 8` of `xs`, whose scales `dt` holds turned around (`dt[b * cols + c]` is
/// column c's block b, `cols` columns in all). Per block, the eight columns' exact integer sums come
/// out of one tree of horizontal adds into one register, are converted at once and fused into eight
/// f32 totals with their scales' products: the same values in the same order per column as the
/// tile's one column at a time, which reduces each column on its own.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn dot8_q8_q8_folded<const VNNI: bool>(row: &[u8], xs: &Q8Cols, dt: &[f32], cols: usize, c0: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let (n, nb) = (xs.n, xs.n / 32);
    assert!(row.len() >= nb * 34 && xs.q.len() >= (c0 + 8) * n && dt.len() >= (nb - 1) * cols + c0 + 8 && out.len() >= 8);
    // SAFETY: block b spans rp[b*34 .. b*34+34]; column c's bytes qp[c*n + b*32 .. + 32]; the eight
    // scales dt[b*cols + c0 .. + 8]; all in bounds by the assert.
    unsafe {
        let (rp, qp) = (row.as_ptr(), xs.q.as_ptr().add(c0 * n));
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = rp.add(b * 34);
            let dw = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((blk as *const u16).read_unaligned() as i32))));
            let w = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            let aw = _mm256_sign_epi8(w, w);
            let p: [__m256i; 8] = std::array::from_fn(|c| {
                let sx = _mm256_sign_epi8(_mm256_loadu_si256(qp.add(c * n + b * 32) as *const __m256i), w);
                if VNNI { _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), aw, sx) } else { _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones) }
            });
            // Per 128-bit half: [c0, c1, c2, c3] and [c4 .. c7], each its half's four lanes summed.
            let lo = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
            let hi = _mm256_hadd_epi32(_mm256_hadd_epi32(p[4], p[5]), _mm256_hadd_epi32(p[6], p[7]));
            let s = _mm256_add_epi32(_mm256_permute2x128_si256::<0x20>(lo, hi), _mm256_permute2x128_si256::<0x31>(lo, hi));
            let dx = _mm256_loadu_ps(dt.as_ptr().add(b * cols + c0));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(dw, dx), acc);
        }
        _mm256_storeu_ps(out.as_mut_ptr(), acc);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dot8_folded_vnni(row: &[u8], xs: &Q8Cols, dt: &[f32], cols: usize, c0: usize, out: &mut [f32]) {
    // SAFETY: the caller detected every feature the body needs.
    unsafe { dot8_q8_q8_folded::<true>(row, xs, dt, cols, c0, out) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot8_folded_avx2(row: &[u8], xs: &Q8Cols, dt: &[f32], cols: usize, c0: usize, out: &mut [f32]) {
    // SAFETY: the caller detected every feature the body needs.
    unsafe { dot8_q8_q8_folded::<false>(row, xs, dt, cols, c0, out) }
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

/// The card's `q8_0_matmul` on the CPU, bit for bit: `y[b * rows + row]` is Q8_0 row `row` of `w`
/// (`rows` stored rows of `cols`) times column `b` of `x`, for `n` columns, below the card's GEMM
/// threshold of 32. Each value is summed as the card's warp sums it, so a text that depends on the
/// card's last bits stays the same when an expert runs here instead.
pub fn matmul_card_order(w: &[u8], rows: usize, cols: usize, x: &[f32], n: usize, y: &mut [f32]) {
    use rayon::prelude::*;
    debug_assert!(n < 32 && cols.is_multiple_of(128) && w.len() >= rows * cols / 32 * 34);
    let stride = cols / 32 * 34;
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    // Each column's values in lane order, so a lane group's 8 values are one load: see dot_card_order_avx2.
    let xt: Vec<f32> = if avx2 { (0..n).flat_map(|b| lane_major(&x[b * cols..(b + 1) * cols])).collect() } else { Vec::new() };
    let mut by_row = vec![0.0f32; rows * n];
    by_row.par_chunks_mut(n * 16).enumerate().for_each(|(t, out)| {
        for (k, o) in out.chunks_mut(n).enumerate() {
            let q = &w[(t * 16 + k) * stride..(t * 16 + k + 1) * stride];
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: the features this function is compiled for were just detected.
                unsafe { dot_card_order_avx2(q, &xt, cols, o) };
                continue;
            }
            for (b, v) in o.iter_mut().enumerate() {
                *v = dot_card_order(q, &x[b * cols..(b + 1) * cols]);
            }
        }
    });
    for (row, o) in by_row.chunks_exact(n).enumerate() {
        for (b, &v) in o.iter().enumerate() {
            y[b * rows + row] = v;
        }
    }
}

/// Rows of `n` at which `matmul_q8_warp` packs the matrix (`Packed8`) rather than dotting the file's
/// rows as they lie: packing reads the matrix once more, which the packed dot repays only over many
/// columns. See `expert_warp_price`.
const WARP_PACK_N: usize = 16;

/// --warp's `matmul_card_order`, for any `n`: `y[b * rows + row]` is Q8_0 row `row` of `w` times
/// column `b` of `x`, with the columns rounded to 8 bits a block (`Q8Cols`) and dotted in whole
/// numbers, as llama.cpp's CPU does. NOT the card's bits, so only --warp may call it: within about a
/// thousandth of each output's scale. `None` where the CPU has no AVX2, for the caller's card order.
pub fn matmul_q8_warp(w: &[u8], rows: usize, cols: usize, x: &[f32], n: usize, y: &mut [f32]) -> Option<()> {
    matmul_q8_packing_from(w, rows, cols, x, n, y, WARP_PACK_N)
}

/// `matmul_q8_warp`, packing from `pack_n` columns.
fn matmul_q8_packing_from(w: &[u8], rows: usize, cols: usize, x: &[f32], n: usize, y: &mut [f32], pack_n: usize) -> Option<()> {
    use rayon::prelude::*;
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    if !avx2 || cols % 32 != 0 {
        return None;
    }
    let stride = cols / 32 * 34;
    assert!(w.len() >= rows * stride && x.len() >= n * cols && y.len() >= n * rows);
    let xs = Q8Cols::of(&x[..n * cols], cols);
    // Each task writes its own rows of y straight from its results, in parallel: a serial pass
    // turning row-major results around into y was a strided write a value, slower than the dots.
    struct Y(*mut f32);
    // SAFETY: the tasks write disjoint rows of y, which outlives the dispatch.
    unsafe impl Sync for Y {}
    let yp = Y(y.as_mut_ptr());
    let yp = &yp;
    let mut done = 0;
    thread_local! {
        /// The last packing this thread made, its buffers refilled by the next.
        static PACK: std::cell::RefCell<Option<Packed8>> = const { std::cell::RefCell::new(None) };
    }
    let mut packed = None;
    if n >= pack_n && Packed8::available() && rows >= 8 {
        // A call nested on this thread while the buffers are out finds None and packs afresh.
        let old = PACK.with(|p| p.borrow_mut().take());
        let p = match old {
            Some(o) => o.refill(w, rows, cols),
            None => Packed8::of(w, rows, cols),
        };
        done = p.groups() * 8;
        // Group g's results come column-major, eight rows a column: rows g*8.. of column b, which
        // lie together in y.
        (0..p.groups()).into_par_iter().for_each_init(
            || vec![0.0f32; 8 * n],
            |tmp, g| {
                p.dot(g, &xs, 0, tmp);
                for b in 0..n {
                    // SAFETY: rows g*8..g*8+8 of column b are this task's alone, inside y (asserted).
                    unsafe { std::slice::from_raw_parts_mut(yp.0.add(b * rows + g * 8), 8) }.copy_from_slice(&tmp[b * 8..b * 8 + 8]);
                }
            },
        );
        packed = Some(p);
    }
    if let Some(p) = packed {
        PACK.with(|c| *c.borrow_mut() = Some(p));
    }
    // The scales turned around, so a run of eight columns' scales for a block is one load.
    let nb = cols / 32;
    let dt: Vec<f32> = if n >= 8 { (0..nb * n).map(|i| xs.d[(i % n) * nb + i / n]).collect() } else { Vec::new() };
    #[cfg(target_arch = "x86_64")]
    let vnni = std::is_x86_feature_detected!("avxvnni");
    (done..rows).into_par_iter().with_min_len(16).for_each_init(
        || vec![0.0f32; n],
        |o, r| {
            let row = &w[r * stride..][..stride];
            // Runs of eight columns folded together, the rest as `dot_many_q8` takes them: the same bits.
            let whole = n / 8 * 8;
            #[cfg(target_arch = "x86_64")]
            for c0 in (0..whole).step_by(8) {
                // SAFETY: AVX2, FMA and F16C were detected above, and AVX-VNNI where `vnni` says.
                unsafe {
                    if vnni {
                        dot8_folded_vnni(row, &xs, &dt, n, c0, &mut o[c0..c0 + 8])
                    } else {
                        dot8_folded_avx2(row, &xs, &dt, n, c0, &mut o[c0..c0 + 8])
                    }
                }
            }
            if whole < n {
                dot_many_q8(row, &xs, whole, &mut o[whole..]).expect("AVX2 was detected above");
            }
            for (b, &v) in o.iter().enumerate() {
                // SAFETY: row r of every column is this task's alone, inside y (asserted).
                unsafe { *yp.0.add(b * rows + r) = v };
            }
        },
    );
    Some(())
}

/// x reordered so that, in each 128-value window, lane group g's j-th values (x[128i + 32g + 4l + j]
/// for lanes l = 0..8) sit together: index ((i * 4 + g) * 4 + j) * 8 + l.
fn lane_major(x: &[f32]) -> Vec<f32> {
    let mut t = vec![0.0f32; x.len()];
    for (c, &v) in x.iter().enumerate() {
        let (i, g, l, j) = (c / 128, c % 128 / 32, c % 32 / 4, c % 4);
        t[((i * 4 + g) * 4 + j) * 8 + l] = v;
    }
    t
}

/// `dot_card_order` eight lanes at a time. In a 128-value window lanes 8g..8g+8 cover exactly Q8_0
/// block 4i + g, so they share its scale, and lane l's four weights are one little-endian i32, split
/// by the same shifts the card uses. The shuffle-down folds become vector adds in the same pairs.
/// `xt` holds the columns one after another, `cols` values each, in `lane_major` order; `out[b]`
/// gets column b's value, for every b of `out`. The columns go CHUNK at a time to a kernel whose
/// column count is a constant, so its accumulators stay in registers: with a run-time count they
/// went to memory, and one column ran 12% slower than the one-column kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_card_order_avx2(row: &[u8], xt: &[f32], cols: usize, out: &mut [f32]) {
    const CHUNK: usize = 4;
    for (c, o) in out.chunks_mut(CHUNK).enumerate() {
        let xs = &xt[c * CHUNK * cols..];
        // SAFETY: the caller detected the features this function and the kernels are compiled for.
        unsafe {
            match o.len() {
                1 => dot_card_order_avx2_n::<1>(row, xs, cols, o),
                2 => dot_card_order_avx2_n::<2>(row, xs, cols, o),
                3 => dot_card_order_avx2_n::<3>(row, xs, cols, o),
                _ => dot_card_order_avx2_n::<4>(row, xs, cols, o),
            }
        }
    }
}

/// `dot_card_order_avx2` for exactly N columns. Each block's scale and weights are widened once and
/// used for every column, and each column's chain is the one-column chain, step for step.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_card_order_avx2_n<const N: usize>(row: &[u8], xt: &[f32], cols: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let (windows, n) = (cols / 128, N);
    assert!(out.len() == N && row.len() >= windows * 4 * 34 && xt.len() >= n * cols);
    let mut acc = [[_mm256_setzero_ps(); 4]; N];
    for i in 0..windows {
        for g in 0..4 {
            // SAFETY: block 4i + g spans row[(4i+g)*34 .. +34], and column b's lane group spans
            // xt[b*cols + (4i+g)*32 .. +32], inside xt for every b < n.
            unsafe {
                let blk = row.as_ptr().add((i * 4 + g) * 34);
                let h = (blk as *const u16).read_unaligned();
                let d = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32))));
                let v = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let q0 = _mm256_cvtepi32_ps(_mm256_srai_epi32::<24>(_mm256_slli_epi32::<24>(v)));
                let q1 = _mm256_cvtepi32_ps(_mm256_srai_epi32::<24>(_mm256_slli_epi32::<16>(v)));
                let q2 = _mm256_cvtepi32_ps(_mm256_srai_epi32::<24>(_mm256_slli_epi32::<8>(v)));
                let q3 = _mm256_cvtepi32_ps(_mm256_srai_epi32::<24>(v));
                for (b, a) in acc.iter_mut().enumerate() {
                    let xs = xt.as_ptr().add(b * cols + (i * 4 + g) * 32);
                    let s = _mm256_mul_ps(q1, _mm256_loadu_ps(xs.add(8)));
                    let s = _mm256_fmadd_ps(q0, _mm256_loadu_ps(xs), s);
                    let s = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xs.add(16)), s);
                    let s = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xs.add(24)), s);
                    a[g] = _mm256_fmadd_ps(d, s, a[g]);
                }
            }
        }
    }
    for (o, a) in out.iter_mut().zip(&acc) {
        // Folds 16 and 8: lane l + lane l+16, then + l+8; then 4, 2, 1 inside the first eight lanes.
        let v = _mm256_add_ps(_mm256_add_ps(a[0], a[2]), _mm256_add_ps(a[1], a[3]));
        let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        *o = _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps::<1>(v, v)));
    }
}

/// One Q8_0 row times x as a warp of the card sums it: lane l takes the 4 values at 4l + 128i, sums
/// their products as one fused chain, adds that times the block's scale fused into its total, and
/// the 32 totals are folded by shuffle-down, 16 then 8, 4, 2, 1. Changing any step's order or
/// fusion changes the last bits.
fn dot_card_order(row: &[u8], x: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 32];
    for (l, acc) in lanes.iter_mut().enumerate() {
        let mut a = 0.0f32;
        for c in (4 * l..x.len()).step_by(128) {
            let blk = &row[c / 32 * 34..c / 32 * 34 + 34];
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let q = |i: usize| (blk[2 + c % 32 + i] as i8) as f32;
            // The card's compiler multiplies value 1 first and fuses value 0 into it.
            let s = q(1) * x[c + 1];
            let s = q(0).mul_add(x[c], s);
            let s = q(2).mul_add(x[c + 2], s);
            let s = q(3).mul_add(x[c + 3], s);
            a = d.mul_add(s, a);
        }
        *acc = a;
    }
    let mut o = 16;
    while o > 0 {
        for l in 0..o {
            lanes[l] += lanes[l + o];
        }
        o >>= 1;
    }
    lanes[0]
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

/// The matmul an expert the CPU runs takes at --warp's CPU level `level`: 0 (STRICT) the card's
/// order; 1 and up `matmul_q8_warp`, falling back to the card's order where the CPU lacks its
/// instructions. Not `matmul_rowtok` at any level: it re-rounds the whole expert (`RowQ8x8::of`) on
/// every call, about 1.8 ms a 768 x 2048 gate on the server's pool whatever the rows, where level 1's
/// takes 0.05-0.28 ms, and it held level 2's first token on the 30B at 7.92 s for 240 prompt tokens
/// against 2.23 s with these experts in the card's order (runs/gearbox/DECISIONS.md).
pub fn matmul_expert(level: u8, w: &[u8], rows: usize, cols: usize, x: &[f32], n: usize, y: &mut [f32]) {
    if level >= 1 && matmul_q8_warp(w, rows, cols, x, n, y).is_some() {
        return;
    }
    matmul_card_order(w, rows, cols, x, n, y);
}

/// --warp level 2's matmul for an expert the CPU runs (docs/WARP_GEARBOX.md, G04): `y[b * rows +
/// row]` is Q8_0 row `row` of `w` times column `b` of `x`, the row rounded again to one scale
/// (`RowQ8x8`) and the column to one scale a token (`TokQ8`), their exact integer dot over all of K
/// turned into f32 once and scaled by the two scales: G10's tile, the weights rounded once a call as
/// they stream past. Rows past the last whole eight take the same arithmetic one at a time, so every
/// output has the same bits whichever group holds its row. NOT the file's numbers, so only --warp
/// level 2 may call it, and since `matmul_expert` left it nothing does: it is kept for G10's price
/// and for a pack-once tile that would not repack a call. `None` where the CPU has no AVX-VNNI or
/// `cols` is not a multiple of 32.
pub fn matmul_rowtok(w: &[u8], rows: usize, cols: usize, x: &[f32], n: usize, y: &mut [f32]) -> Option<()> {
    use rayon::prelude::*;
    if !Packed8::available() || cols % 32 != 0 {
        return None;
    }
    let stride = cols / 32 * 34;
    assert!(w.len() >= rows * stride && x.len() >= n * cols && y.len() >= n * rows);
    let xs = TokQ8::of(&x[..n * cols], cols);
    let cols8 = n.next_multiple_of(TILE);
    struct Y(*mut f32);
    // SAFETY: the tasks write disjoint rows of y, which outlives the dispatch.
    unsafe impl Sync for Y {}
    let yp = Y(y.as_mut_ptr());
    let yp = &yp;
    let pk = RowQ8x8::of(&w[..rows / 8 * 8 * stride], rows / 8 * 8, cols);
    (0..pk.groups()).into_par_iter().for_each_init(
        || vec![0.0f32; 8 * cols8],
        |out, g| {
            pk.dot(g, &xs, 0, out);
            for b in 0..n {
                for r in 0..8 {
                    // SAFETY: row g*8 + r of column b is this task's alone, inside y by the assert.
                    unsafe { *yp.0.add(b * rows + g * 8 + r) = out[b * 8 + r] };
                }
            }
        },
    );
    // The rows past the last whole eight: the tile's integer dot and scaling a chunk, one at a time.
    let mut v = vec![0f32; cols];
    for row in pk.groups() * 8..rows {
        dequant(DType::Q8_0, &w[row * stride..(row + 1) * stride], &mut v);
        let (qw, sw) = round_row(&v);
        for b in 0..n {
            let u = &xs.u[b * cols..(b + 1) * cols];
            let mut acc: Option<f32> = None;
            for (k, (wk, uk)) in qw.chunks(TOK_CHUNK).zip(u.chunks(TOK_CHUNK)).enumerate() {
                let dot: i32 = wk.iter().zip(uk).map(|(&a, &x)| a as i32 * (x ^ 0x80) as i8 as i32).sum();
                let p = dot as f32 * (sw * xs.scale(b, k));
                acc = Some(acc.map_or(p, |a| a + p));
            }
            y[b * rows + row] = acc.unwrap_or(0.0);
        }
    }
    Some(())
}

/// --warp level 2's CPU tile (docs/WARP_GEARBOX.md, G10): a Q8_0 matrix rounded again to one scale
/// a ROW, so a row's integer sum runs over all of it and is turned into f32 once, where `Packed8`
/// turns each block of 32 into f32 and scales it. Rows in groups of eight, interleaved as
/// `Packed8`'s are (per block, eight 32-byte registers of four bytes from each row), without the
/// per-block scales; beside them each row's scale and, for each of the tokens' chunks of
/// `TOK_CHUNK` values (`tok_chunks`), its bytes there summed and negated (`-Σw`, an i32, as a row
/// of 3072 sums past an i16), eight rows' to a chunk. NOT the file's numbers: each row is its Q8_0
/// values rounded to 255 steps of its largest magnitude, which changes the text, hence warp.
pub struct RowQ8x8 {
    data: Vec<u8>,
    scale: Vec<f32>,
    neg_sums: Vec<i32>,
    groups: usize,
    nb: usize,
}

impl RowQ8x8 {
    /// `rows` Q8_0 rows of `n` values, one after another in `bytes`; `n` is a multiple of 32. Rows
    /// past the last whole group are not held.
    pub fn of(bytes: &[u8], rows: usize, n: usize) -> RowQ8x8 {
        use rayon::prelude::*;
        let (nb, groups, ch) = (n / 32, rows / 8, tok_chunks(n));
        let rb = nb * 34;
        assert!(n % 32 == 0 && bytes.len() >= rows * rb);
        let mut data = vec![0u8; groups * nb * 256];
        let mut scale = vec![0f32; groups * 8];
        let mut neg_sums = vec![0i32; groups * 8 * ch];
        data.par_chunks_mut(nb * 256).zip(scale.par_chunks_mut(8)).zip(neg_sums.par_chunks_mut(8 * ch)).enumerate().for_each(|(g, ((grp, sc), ns))| {
            let mut v = vec![0f32; n];
            for r in 0..8 {
                dequant(DType::Q8_0, &bytes[(g * 8 + r) * rb..(g * 8 + r + 1) * rb], &mut v);
                let (q, s) = round_row(&v);
                sc[r] = s;
                for (k, qk) in q.chunks(TOK_CHUNK).enumerate() {
                    ns[k * 8 + r] = -qk.iter().map(|&w| w as i32).sum::<i32>();
                }
                for b in 0..nb {
                    for j in 0..8 {
                        for t in 0..4 {
                            grp[b * 256 + j * 32 + r * 4 + t] = q[b * 32 + 4 * j + t] as u8;
                        }
                    }
                }
            }
        });
        RowQ8x8 { data, scale, neg_sums, groups, nb }
    }

    /// Whole groups of eight rows held.
    pub fn groups(&self) -> usize {
        self.groups
    }

    /// The bytes held: the rows' bytes, and for each a scale and a sum a chunk.
    pub fn bytes(&self) -> usize {
        self.data.len() + 4 * self.scale.len() + 4 * self.neg_sums.len()
    }

    /// The bytes `of` would hold for `rows` rows of `n` values.
    pub fn bytes_for(rows: usize, n: usize) -> usize {
        let held = rows / 8 * 8;
        held * n + 4 * held + 4 * held * tok_chunks(n)
    }

    /// Group `g`'s eight rows against columns `c0..` of `xs`: column `c0 + c`'s eight results in
    /// `out[c * 8..c * 8 + 8]`, for `out.len() / 8` columns, a multiple of 8. Each column's bits are
    /// the same whichever columns share its call. Needs `Packed8::available()`.
    pub fn dot(&self, g: usize, xs: &TokQ8, c0: usize, out: &mut [f32]) {
        assert!(Packed8::available() && g < self.groups && xs.n == self.nb * 32 && out.len() % 64 == 0);
        let grp = &self.data[g * self.nb * 256..(g + 1) * self.nb * 256];
        let ch = tok_chunks(xs.n);
        let (sc, ns) = (&self.scale[g * 8..g * 8 + 8], &self.neg_sums[g * 8 * ch..(g + 1) * 8 * ch]);
        for c in (0..out.len() / 8).step_by(8) {
            // SAFETY: `available` was just asserted, so the features the tile is compiled for are here.
            #[cfg(target_arch = "x86_64")]
            unsafe {
                row_tile8(grp, sc, ns, xs, c0 + c, &mut out[c * 8..c * 8 + 64])
            }
        }
    }
}

/// Values to bytes at one scale, their largest magnitude at ±127, nearest with ties to even: the
/// rounding of `round_blocks`, over the whole slice.
fn round_row(v: &[f32]) -> (Vec<i8>, f32) {
    let amax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let s = amax / 127.0;
    let id = if s > 0.0 { 1.0 / s } else { 0.0 };
    (v.iter().map(|x| (x * id).round_ties_even() as i8).collect(), s)
}

/// Columns of activations rounded to 8 bits at one scale a chunk of `TOK_CHUNK` values of a column
/// (a token), for `RowQ8x8`: the bytes plus 128 as unsigned bytes, as `Q8Cols::u`, and each
/// column's scales, `tok_chunks(n)` of them one after another (`scale`). A column of up to
/// `TOK_CHUNK` values has the one scale.
pub struct TokQ8 {
    pub u: Vec<u8>,
    pub d: Vec<f32>,
    pub n: usize,
}

/// The values of a token G10 rounds at one scale. One scale over a whole token of the 0.6B's down
/// projection input (3072, after SwiGLU) let its outlier channels take the bits of the rest: the
/// CPU sense rail at level 2 looped on a continuation STRICT does not (runs/gearbox/DECISIONS.md,
/// 0afac1b), and a scale a 1024 values moved its first token back to STRICT's side.
pub const TOK_CHUNK: usize = 1024;

/// The chunks of `TOK_CHUNK` values a token of `n` values rounds in, the last of them short where
/// `n` is not a multiple.
pub const fn tok_chunks(n: usize) -> usize {
    n.div_ceil(TOK_CHUNK)
}

impl TokQ8 {
    /// `xs` holds columns of `n` values one after another; `n` is a multiple of 32.
    pub fn of(xs: &[f32], n: usize) -> TokQ8 {
        TokQ8::of_on(xs, n, None)
    }

    /// Column `c`'s scale for its chunk `k` of `TOK_CHUNK` values.
    pub fn scale(&self, c: usize, k: usize) -> f32 {
        self.d[c * tok_chunks(self.n) + k]
    }

    /// `of`, its columns shared out over `team` (the rayon pool without one). Each column is
    /// rounded alone, so the bytes are the same however they are shared out. The columns are
    /// padded to a whole eight with zeros (scale 0), so `RowQ8x8::dot` can take any column's eight.
    pub fn of_on(xs: &[f32], n: usize, team: Option<&crate::threads::Team>) -> TokQ8 {
        use rayon::prelude::*;
        assert!(n % 32 == 0 && xs.len() % n == 0);
        let (cols, ch) = (xs.len() / n, tok_chunks(n));
        let mut u = vec![0x80u8; cols.next_multiple_of(8) * n];
        let mut d = vec![0f32; cols.next_multiple_of(8) * ch];
        struct Out(*mut u8, *mut f32);
        // SAFETY: each task writes its own column of both buffers, which outlive the dispatch.
        unsafe impl Sync for Out {}
        let out = Out(u.as_mut_ptr(), d.as_mut_ptr());
        let one = |c: usize| {
            let out = &out;
            // SAFETY: column c's n bytes and its ch scales are this task's alone, inside both buffers.
            let (uc, dc) = unsafe { (std::slice::from_raw_parts_mut(out.0.add(c * n), n), std::slice::from_raw_parts_mut(out.1.add(c * ch), ch)) };
            let xc = &xs[c * n..(c + 1) * n];
            for ((uk, xk), dk) in uc.chunks_mut(TOK_CHUNK).zip(xc.chunks(TOK_CHUNK)).zip(dc.iter_mut()) {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: the feature this function is compiled for was just detected.
                    *dk = unsafe { round_tok_avx2(xk, uk) };
                    continue;
                }
                let (q, s) = round_row(xk);
                *dk = s;
                for (o, w) in uk.iter_mut().zip(q) {
                    *o = w as u8 ^ 0x80;
                }
            }
        };
        match team {
            Some(team) => team.run(cols, &one),
            None => (0..cols).into_par_iter().for_each(one),
        }
        TokQ8 { u, d, n }
    }
}

/// `round_row` of one column straight into its unsigned bytes, eight lanes at a time: the largest
/// magnitude is the same in any order, and each product is rounded to nearest, ties to even, by the
/// convert, so every byte and the scale are `round_row`'s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn round_tok_avx2(xs: &[f32], u: &mut [u8]) -> f32 {
    use std::arch::x86_64::*;
    let nb = xs.len() / 32;
    assert!(xs.len() % 32 == 0 && u.len() >= xs.len());
    // SAFETY: block b spans xs[b*32 .. b*32+32] and u's, in bounds by the assert.
    unsafe {
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let mut m = _mm256_setzero_ps();
        for k in (0..xs.len()).step_by(8) {
            m = _mm256_max_ps(m, _mm256_and_ps(_mm256_loadu_ps(xs.as_ptr().add(k)), abs));
        }
        let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let amax = _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
        let s = amax / 127.0;
        let id = _mm256_set1_ps(if s > 0.0 { 1.0 / s } else { 0.0 });
        let flip = _mm256_set1_epi8(0x80u8 as i8);
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for b in 0..nb {
            let x = xs.as_ptr().add(b * 32);
            let i = [0, 8, 16, 24].map(|o| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x.add(o)), id)));
            let p = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(i[0], i[1]), _mm256_packs_epi32(i[2], i[3])), order);
            _mm256_storeu_si256(u.as_mut_ptr().add(b * 32) as *mut __m256i, _mm256_xor_si256(p, flip));
        }
        s
    }
}

/// Eight rows against eight columns, a chunk of `TOK_CHUNK` values at a time: per column one chain
/// of AVX-VNNI steps over the chunk's blocks from the bias `128 · -Σw` of the row's bytes there, so
/// the i32 is the row's exact integer dot with the chunk (within ±127 · 127 · 1024 plus the bias,
/// far inside an i32), then one convert and one multiply by the row's scale times the chunk's, the
/// chunks added in order. A column of up to `TOK_CHUNK` values is one chunk: one integer dot over
/// the whole row, scaled once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn row_tile8(grp: &[u8], sc: &[f32], ns: &[i32], xs: &TokQ8, c0: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    const N: usize = 8;
    const KB: usize = TOK_CHUNK / 32;
    let (n, nb, ch) = (xs.n, xs.n / 32, tok_chunks(xs.n));
    assert!(grp.len() >= nb * 256 && sc.len() >= 8 && ns.len() >= 8 * ch && xs.u.len() >= (c0 + N) * n && xs.d.len() >= (c0 + N) * ch && out.len() >= N * 8);
    // SAFETY: block b is grp[b*256 .. b*256+256]; column c's bytes up[c*n .. c*n + n] and its
    // scales xs.d[(c0 + c) * ch ..][..ch]; chunk k's eight sums ns[k*8 .. k*8+8]; out holds N
    // groups of 8; all in bounds by the assert.
    unsafe {
        let (gp, up) = (grp.as_ptr(), xs.u.as_ptr().add(c0 * n));
        let rs = _mm256_loadu_ps(sc.as_ptr());
        let mut acc = [_mm256_setzero_ps(); N];
        for k in 0..ch {
            let bias = _mm256_slli_epi32::<7>(_mm256_loadu_si256(ns.as_ptr().add(k * 8) as *const __m256i));
            let mut s = [bias; N];
            for b in k * KB..((k + 1) * KB).min(nb) {
                // A fresh chain of eight steps a block, added into the total: one chain of 8 · nb steps
                // a column waits on each step's latency, where short chains overlap block to block.
                let mut blk = [_mm256_setzero_si256(); N];
                for j in 0..8 {
                    let wj = _mm256_loadu_si256(gp.add(b * 256 + j * 32) as *const __m256i);
                    for (c, st) in blk.iter_mut().enumerate() {
                        let x = (up.add(c * n + b * 32) as *const i32).add(j).read_unaligned();
                        *st = _mm256_dpbusd_avx_epi32(*st, _mm256_set1_epi32(x), wj);
                    }
                }
                for (st, bk) in s.iter_mut().zip(blk) {
                    *st = _mm256_add_epi32(*st, bk);
                }
            }
            for (c, (st, a)) in s.iter().zip(acc.iter_mut()).enumerate() {
                let p = _mm256_mul_ps(_mm256_cvtepi32_ps(*st), _mm256_mul_ps(rs, _mm256_set1_ps(xs.d[(c0 + c) * ch + k])));
                // The first chunk is stored, not added to zero, so one chunk is the single scaling.
                *a = if k == 0 { p } else { _mm256_add_ps(*a, p) };
            }
        }
        for (c, a) in acc.iter().enumerate() {
            _mm256_storeu_ps(out.as_mut_ptr().add(c * 8), *a);
        }
    }
}

/// TEAL's matrix (G24, --warp level 7): a Q8_0 matrix held a column at a time, so a matvec whose
/// input is mostly zeros reads only the columns of the entries that are not. Column j's bytes for
/// every row lie together, `rows` apart from column j + 1's; each row's block scales lie together
/// for each block of 32 columns. The values are the file's, bit for bit; the sums run in another
/// order, so a product differs from the row's own Q8_0 dot by f32 rounding.
pub struct ColQ8 {
    rows: usize,
    cols: usize,
    /// Weight (row r, column j) at `j * rows + r`.
    q: Vec<i8>,
    /// Row r's scale for columns 32b..32b + 32 at `b * rows + r`.
    s: Vec<f32>,
}

/// An input's nonzero entries, by block of 32: `(block, first, end)` into `entries`, each entry its
/// column within the block and its value. Made once for every matrix an input multiplies.
pub struct Nonzero {
    blocks: Vec<(u32, u32, u32)>,
    entries: Vec<(u8, f32)>,
}

impl Nonzero {
    /// How many columns a product with this input reads.
    pub fn columns(&self) -> usize {
        self.entries.len()
    }
}

impl ColQ8 {
    /// `rows` Q8_0 rows of `cols`, from their bytes in the file.
    pub fn of(bytes: &[u8], rows: usize, cols: usize) -> ColQ8 {
        let nb = cols / 32;
        assert!(cols.is_multiple_of(32) && bytes.len() >= rows * nb * 34);
        let mut q = vec![0i8; rows * cols];
        let mut s = vec![0f32; rows * nb];
        for r in 0..rows {
            for b in 0..nb {
                let blk = &bytes[(r * nb + b) * 34..(r * nb + b + 1) * 34];
                s[b * rows + r] = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                for (j, &v) in blk[2..].iter().enumerate() {
                    q[(b * 32 + j) * rows + r] = v as i8;
                }
            }
        }
        ColQ8 { rows, cols, q, s }
    }

    /// The bytes `of` holds for `rows` rows of `cols`.
    pub fn bytes_for(rows: usize, cols: usize) -> usize {
        rows * cols + 4 * rows * (cols / 32)
    }

    /// The bytes it holds.
    pub fn bytes(&self) -> usize {
        self.q.len() + 4 * self.s.len()
    }

    /// `x`'s nonzero entries, for `matvec`.
    pub fn nonzero(x: &[f32]) -> Nonzero {
        let (mut blocks, mut entries) = (Vec::new(), Vec::new());
        for (b, xs) in x.chunks(32).enumerate() {
            let first = entries.len() as u32;
            entries.extend(xs.iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(j, &v)| (j as u8, v)));
            if entries.len() as u32 > first {
                blocks.push((b as u32, first, entries.len() as u32));
            }
        }
        Nonzero { blocks, entries }
    }

    /// Rows `r0..r0 + out.len()` of the product with the input `nz` was made of, written into `out`.
    /// Each block's columns are summed for the rows and then scaled by the rows' block scales, as a
    /// Q8_0 dot sums a block before its scale.
    pub fn matvec(&self, nz: &Nonzero, r0: usize, out: &mut [f32]) {
        let n = out.len();
        assert!(r0 + n <= self.rows && nz.blocks.last().is_none_or(|b| (b.0 as usize + 1) * 32 <= self.cols));
        out.fill(0.0);
        let mut acc = vec![0f32; n];
        for &(b, first, end) in &nz.blocks {
            acc.fill(0.0);
            for &(j, v) in &nz.entries[first as usize..end as usize] {
                let at = (b as usize * 32 + j as usize) * self.rows + r0;
                for (a, &w) in acc.iter_mut().zip(&self.q[at..at + n]) {
                    *a += w as f32 * v;
                }
            }
            let sc = &self.s[b as usize * self.rows + r0..][..n];
            for ((o, a), d) in out.iter_mut().zip(&acc).zip(sc) {
                *o += d * a;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// G10's tile gives, for every row and column, the exact integer dot of the row's bytes with the
    /// column's, turned into f32 once and multiplied by the row's scale times the column's: a scalar
    /// reference built from `round_row` alone, compared bit for bit. 1024 values a row, as the
    /// 0.6B's hidden size, so a chain runs over 32 blocks.
    #[test]
    fn the_row_tile_is_each_rows_exact_integer_dot_scaled_once() {
        if !Packed8::available() {
            return println!("SKIPPED: no AVX-VNNI");
        }
        let (rows, cols, n) = (24usize, 1024usize, 16usize);
        let (w, x) = card_order_case(rows, cols, n, 0x6a09_e667_f3bc_c908);
        let (pk, xq) = (RowQ8x8::of(&w, rows, cols), TokQ8::of(&x, cols));
        let mut v = vec![0f32; cols];
        for g in 0..pk.groups() {
            let mut got = vec![f32::NAN; n * 8];
            pk.dot(g, &xq, 0, &mut got);
            for r in 0..8 {
                dequant(DType::Q8_0, &w[(g * 8 + r) * cols / 32 * 34..][..cols / 32 * 34], &mut v);
                let (qw, sw) = round_row(&v);
                for c in 0..n {
                    let want = tile_reference(&qw, sw, &x[c * cols..(c + 1) * cols]);
                    assert_eq!(got[c * 8 + r].to_bits(), want.to_bits(), "group {g} row {r} column {c}: {} against {want}", got[c * 8 + r]);
                }
            }
        }
    }

    /// The scalar reference for G10's tile: the row's bytes `qw` at scale `sw` against column `x`,
    /// rounded a chunk of `TOK_CHUNK` values at a time (`round_row` of each chunk); per chunk the
    /// exact integer dot turned into f32 once and multiplied by the row's scale times the chunk's,
    /// the chunks added in order. A column of up to `TOK_CHUNK` values is one chunk: one integer dot
    /// over the whole row, scaled once.
    fn tile_reference(qw: &[i8], sw: f32, x: &[f32]) -> f32 {
        let mut acc: Option<f32> = None;
        for (wk, xk) in qw.chunks(TOK_CHUNK).zip(x.chunks(TOK_CHUNK)) {
            let (qx, sx) = round_row(xk);
            let dot: i32 = wk.iter().zip(&qx).map(|(&a, &b)| a as i32 * b as i32).sum();
            let p = dot as f32 * (sw * sx);
            acc = Some(acc.map_or(p, |a| a + p));
        }
        acc.unwrap_or(0.0)
    }

    /// G10's tokens keep one scale per 1024 values, so a channel 30 times the rest in one chunk
    /// costs the other chunks none of their bits. A token of the 0.6B's down projection input (3072,
    /// after SwiGLU, where such channels live) with its outlier in the last chunk: the first two
    /// chunks round at their own scale, and the tile is the chunked reference to the bit, for every
    /// row (rows past the last whole eight too, through `matmul_rowtok`) and column.
    #[test]
    fn the_row_tile_keeps_a_tokens_scale_per_1024_values() {
        if !Packed8::available() {
            return println!("SKIPPED: no AVX-VNNI");
        }
        let (rows, cols, n) = (19usize, 3072usize, 9usize);
        let (w, mut x) = card_order_case(rows, cols, n, 0x510e_527f_ade6_82d1);
        for c in 0..n {
            x[c * cols + 2048 + 7 * c] = 30.0;
        }
        let xq = TokQ8::of(&x, cols);
        for c in 0..n {
            let col = &x[c * cols..(c + 1) * cols];
            for k in 0..3 {
                let (_, s) = round_row(&col[k * 1024..(k + 1) * 1024]);
                assert_eq!(xq.scale(c, k).to_bits(), s.to_bits(), "column {c} chunk {k}: its own scale");
            }
            assert!(xq.scale(c, 0) < xq.scale(c, 2) / 10.0, "column {c}: the outlier's chunk alone takes its scale");
        }
        let mut y = vec![f32::NAN; n * rows];
        assert_eq!(matmul_rowtok(&w, rows, cols, &x, n, &mut y), Some(()));
        let mut v = vec![0f32; cols];
        for r in 0..rows {
            dequant(DType::Q8_0, &w[r * cols / 32 * 34..][..cols / 32 * 34], &mut v);
            let (qw, sw) = round_row(&v);
            for c in 0..n {
                let want = tile_reference(&qw, sw, &x[c * cols..(c + 1) * cols]);
                assert_eq!(y[c * rows + r].to_bits(), want.to_bits(), "row {r} column {c}: {} against {want}", y[c * rows + r]);
            }
        }
    }

    /// G04: `matmul_rowtok`, once the CPU experts' level-2 matmul, is for every row and column the row's
    /// exact integer dot with the column, scaled once by the row's scale times the column's: the
    /// same reference as the tile's, bit for bit, including rows past the last whole eight and a
    /// column count that is not a multiple of eight, laid out as `matmul_card_order`'s y.
    #[test]
    fn matmul_rowtok_is_each_rows_exact_integer_dot_for_every_row_and_column() {
        if !Packed8::available() {
            return println!("SKIPPED: no AVX-VNNI");
        }
        let (rows, cols, n) = (27usize, 256usize, 5usize);
        let (w, x) = card_order_case(rows, cols, n, 0x3c6e_f372_fe94_f82b);
        let mut y = vec![f32::NAN; n * rows];
        assert_eq!(matmul_rowtok(&w, rows, cols, &x, n, &mut y), Some(()));
        let mut v = vec![0f32; cols];
        for r in 0..rows {
            dequant(DType::Q8_0, &w[r * cols / 32 * 34..][..cols / 32 * 34], &mut v);
            let (qw, sw) = round_row(&v);
            for c in 0..n {
                let want = tile_reference(&qw, sw, &x[c * cols..(c + 1) * cols]);
                assert_eq!(y[c * rows + r].to_bits(), want.to_bits(), "row {r} column {c}: {} against {want}", y[c * rows + r]);
            }
        }
        assert_eq!(matmul_rowtok(&w[..cols / 32 * 34], 1, cols - 16, &x, 1, &mut y), None, "a width off 32 is refused");
    }

    /// `matmul_expert` at level 0 is the card's order, and from level 1 `matmul_q8_warp` at every
    /// level, bit for bit each: level 2's rows (`matmul_rowtok`) re-round the whole expert on every
    /// call, so no level sends an expert to them, though the case tells them from level 1's.
    #[test]
    fn matmul_expert_takes_the_card_order_then_q8_at_every_level() {
        let (rows, cols, n) = (16usize, 256usize, 3usize);
        let (w, x) = card_order_case(rows, cols, n, 0xa54f_f53a_5f1d_36f1);
        let run = |f: &dyn Fn(&mut [f32])| {
            let mut y = vec![f32::NAN; n * rows];
            f(&mut y);
            y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        let card = run(&|y| matmul_card_order(&w, rows, cols, &x, n, y));
        assert_eq!(run(&|y| matmul_expert(0, &w, rows, cols, &x, n, y)), card, "level 0");
        if matmul_q8_warp(&w, rows, cols, &x, n, &mut vec![0f32; n * rows]).is_some() {
            let q8 = run(&|y| matmul_q8_warp(&w, rows, cols, &x, n, y).unwrap());
            assert_ne!(q8, card, "the case tells the int8 blocks from the card");
            assert_eq!(run(&|y| matmul_expert(1, &w, rows, cols, &x, n, y)), q8, "level 1");
        }
        if !Packed8::available() {
            return println!("SKIPPED levels 2 and up: no AVX-VNNI");
        }
        let one = run(&|y| matmul_expert(1, &w, rows, cols, &x, n, y));
        let rt = run(&|y| matmul_rowtok(&w, rows, cols, &x, n, y).unwrap());
        assert_ne!(rt, one, "the case tells the row tile from level 1");
        for level in 2..=10 {
            assert_eq!(run(&|y| matmul_expert(level, &w, rows, cols, &x, n, y)), one, "level {level} takes level 1's");
        }
    }

    /// G10's falsifier (docs/WARP_GEARBOX.md §6): the int32-over-K tile against today's prompt tile
    /// (`Packed8`, a convert and a scale a block) on the 0.6B's 3072 x 1024 at 64 columns, both packed
    /// and rounded beforehand, all groups shared over lemur's pool; then each with its columns'
    /// rounding inside the clock. Under 1.15x kills G10. Best of 21.
    /// `cargo test --release -p lemur --lib row_tile_price -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn row_tile_price() {
        use rayon::prelude::*;
        crate::threads::init();
        if !Packed8::available() {
            return println!("SKIPPED: no AVX-VNNI");
        }
        let (rows, cols, n) = (3072usize, 1024usize, 64usize);
        let (w, x) = card_order_case(rows, cols, n, 0xbb67_ae85_84ca_a73b);
        let (old, new) = (Packed8::of(&w, rows, cols), RowQ8x8::of(&w, rows, cols));
        let (oq, nq) = (Q8Cols::of(&x, cols), TokQ8::of(&x, cols));
        let mut y = vec![0f32; rows * n];
        println!("row_tile_price: pool {} threads, {rows} x {cols} at {n} columns", rayon::current_num_threads());
        let mut time = |arm: u8| {
            let mut best = f64::MAX;
            for _ in 0..21 {
                let t = std::time::Instant::now();
                match arm {
                    0 => y.par_chunks_mut(n * 8).enumerate().for_each(|(g, o)| old.dot(g, &oq, 0, o)),
                    1 => y.par_chunks_mut(n * 8).enumerate().for_each(|(g, o)| new.dot(g, &nq, 0, o)),
                    2 => {
                        let q = Q8Cols::of(&x, cols);
                        y.par_chunks_mut(n * 8).enumerate().for_each(|(g, o)| old.dot(g, &q, 0, o))
                    }
                    _ => {
                        let q = TokQ8::of(&x, cols);
                        y.par_chunks_mut(n * 8).enumerate().for_each(|(g, o)| new.dot(g, &q, 0, o))
                    }
                }
                best = best.min(t.elapsed().as_secs_f64());
            }
            best * 1e3
        };
        let (a, b, c, d) = (time(0), time(1), time(2), time(3));
        println!("row_tile_price: tile alone: today {a:.3} ms · int32 over K {b:.3} ms · {:.2}x", a / b);
        println!("row_tile_price: with the columns' rounding: today {c:.3} ms · int32 over K {d:.3} ms · {:.2}x", c / d);
    }

    /// A random Q8_0 matrix (GGUF blocks) and `n` columns, for the card-order checks.
    fn card_order_case(rows: usize, cols: usize, n: usize, mut seed: u64) -> (Vec<u8>, Vec<f32>) {
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut w = Vec::with_capacity(rows * cols / 32 * 34);
        for _ in 0..rows * cols / 32 {
            w.extend(f16::from_f32(0.0005 + (rnd() % 1000) as f32 * 2e-5).to_le_bytes());
            w.extend((0..32).map(|_| (rnd() % 255) as u8));
        }
        let x = (0..n * cols).map(|_| ((rnd() % 2_000_001) as f32 / 1e6 - 1.0) * 3.0).collect();
        (w, x)
    }

    /// TEAL's matvec (G24, --warp level 7): a Q8_0 matrix held a column at a time gives every row's
    /// product with a sparse input to within f32 rounding of the row's exact Q8_0 dot, reads only the
    /// columns whose input is not zero, and gives zeros, reading nothing, for an input of zeros. Rows
    /// are asked for in parts, as decode's tasks ask, at a part that leaves a short last one.
    #[test]
    fn a_column_major_q8_0_matvec_reads_only_the_columns_of_nonzero_inputs() {
        let (rows, cols) = (52usize, 256usize);
        let (w, x) = card_order_case(rows, cols, 1, 0x7ea1_0024_0c01_0001);
        let mut x = x;
        // Every fourth entry zero, and the whole of the third block.
        for (j, v) in x.iter_mut().enumerate() {
            if j % 4 == 1 || (64..96).contains(&j) {
                *v = 0.0;
            }
        }
        let nonzero = x.iter().filter(|v| **v != 0.0).count();
        let cq = ColQ8::of(&w, rows, cols);
        assert_eq!(cq.bytes(), ColQ8::bytes_for(rows, cols));
        assert_eq!(ColQ8::bytes_for(rows, cols), rows * cols + 4 * rows * cols / 32);
        let nz = ColQ8::nonzero(&x);
        assert_eq!(nz.columns(), nonzero);
        let mut got = vec![0.0f32; rows];
        for (part, o) in got.chunks_mut(16).enumerate() {
            cq.matvec(&nz, part * 16, o);
        }
        for r in 0..rows {
            let want = dot_q8_0_scalar(&w[r * cols / 32 * 34..(r + 1) * cols / 32 * 34], &x);
            let mag: f32 = (0..cols).map(|j| (x[j] * f16::from_le_bytes([w[r * cols / 32 * 34 + j / 32 * 34], w[r * cols / 32 * 34 + j / 32 * 34 + 1]]).to_f32() * 127.0).abs()).sum();
            assert!((got[r] - want).abs() <= 1e-5 * mag, "row {r}: {} against {want} (scale {mag})", got[r]);
        }
        let zeros = ColQ8::nonzero(&vec![0.0f32; cols]);
        assert_eq!(zeros.columns(), 0);
        let mut z = vec![1.0f32; rows];
        cq.matvec(&zeros, 0, &mut z);
        assert!(z.iter().all(|v| *v == 0.0), "an input of zeros gives zeros");
    }

    /// The vectorised card-order matmul gives the scalar one's bits: the card test proves one of them
    /// against the card, on whichever this CPU dispatches to, so the two must agree.
    #[test]
    fn the_vector_card_order_matmul_gives_the_scalar_ones_bits() {
        // n = 1 to 4 are the CPU expert's own row counts, and each takes its own kernel; 8 and 31
        // take them in chunks.
        let cases = [(768usize, 2048usize, 1usize), (40, 768, 2), (40, 768, 3), (40, 768, 4), (2048, 768, 8), (40, 768, 31)];
        for (rows, cols, n) in cases {
            let (w, x) = card_order_case(rows, cols, n, 0x1357_9bdf_2468_ace0 ^ (rows * n) as u64);
            let mut got = vec![f32::NAN; n * rows];
            matmul_card_order(&w, rows, cols, &x, n, &mut got);
            let stride = cols / 32 * 34;
            for row in 0..rows {
                for b in 0..n {
                    let want = dot_card_order(&w[row * stride..(row + 1) * stride], &x[b * cols..(b + 1) * cols]);
                    assert_eq!(got[b * rows + row].to_bits(), want.to_bits(), "{rows}x{cols}, row {row} column {b}");
                }
            }
        }
    }

    /// --warp's expert matmul, packed (n from WARP_PACK_N) or not, gives every column the bits of that
    /// column alone, unpacked; and each output is the card order's to within WARP_MATMUL_TOL of the
    /// sum of its products' magnitudes. Rows of 44 leave four past the last group of eight.
    #[test]
    fn the_warp_expert_matmul_is_each_columns_own_and_near_the_card_order() {
        let mut worst = 0.0f32;
        for (rows, cols, n) in [(44usize, 256usize, 1usize), (44, 256, 3), (44, 256, 15), (44, 256, 16), (44, 256, 17), (768, 2048, 20), (2048, 768, 64)] {
            let (w, x) = card_order_case(rows, cols, n, 0x2468_ace0_1357_9bdf ^ (rows * n) as u64);
            let mut got = vec![f32::NAN; n * rows];
            matmul_q8_warp(&w, rows, cols, &x, n, &mut got).expect("this CPU has AVX2");
            let stride = cols / 32 * 34;
            for b in 0..n {
                let mut alone = vec![f32::NAN; rows];
                matmul_q8_warp(&w, rows, cols, &x[b * cols..(b + 1) * cols], 1, &mut alone).unwrap();
                for row in 0..rows {
                    let g = got[b * rows + row];
                    assert_eq!(g.to_bits(), alone[row].to_bits(), "{rows}x{cols}, n {n}: row {row} column {b} differs from the column alone");
                    let q = &w[row * stride..(row + 1) * stride];
                    let xc = &x[b * cols..(b + 1) * cols];
                    let want = dot_card_order(q, xc);
                    let scale: f32 = q.chunks_exact(34).zip(xc.chunks_exact(32)).map(|(blk, xb)| f16::from_le_bytes([blk[0], blk[1]]).to_f32().abs() * blk[2..].iter().zip(xb).map(|(&v, &xv)| ((v as i8) as f32 * xv).abs()).sum::<f32>()).sum();
                    let rel = (g - want).abs() / scale;
                    worst = worst.max(rel);
                    assert!(rel <= WARP_MATMUL_TOL, "{rows}x{cols}, n {n}: row {row} column {b}: {g} against {want}, {rel} of the scale {scale}");
                }
            }
        }
        println!("the warp expert matmul: worst {worst} of the scale, bound {WARP_MATMUL_TOL}");
    }

    /// The bound on the warp matmul's difference from the card order, as a share of the sum of the
    /// products' magnitudes. Rounding moves each activation by at most half a step, 1/254 of its
    /// block's largest magnitude: 3.9e-3 at worst. Measured on the cases above: 1.32e-3.
    /// It catches a wrong row or column, which the bit check cannot where both sides take the
    /// unpacked path (each row dotted with its neighbour's weights fails it); it does NOT catch a
    /// small gain error (every activation scale 1% off passes), which `Q8Cols`' own tests hold.
    const WARP_MATMUL_TOL: f32 = 4e-3;

    /// One 30B expert (gate and up 768 x 2048, down 2048 x 768) at 1 to 256 rows: card order (the
    /// strict CPU path, whose bits hold the card's only below 32 rows) against --warp's int8 matmul,
    /// on lemur's CPU pool, best of 5 over 16 experts.
    /// `cargo test --release -p lemur --lib expert_warp_price -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn expert_warp_price() {
        crate::threads::init();
        let experts = 16;
        let mats: Vec<_> = (0..experts)
            .map(|e| [card_order_case(768, 2048, 1, 11 + e).0, card_order_case(768, 2048, 1, 23 + e).0, card_order_case(2048, 768, 1, 37 + e).0])
            .collect();
        println!("expert_warp_price: pool {} threads", rayon::current_num_threads());
        for n in [1usize, 4, 16, 64, 256] {
            let x = card_order_case(1, 2048, n, 5).1;
            let act = card_order_case(1, 768, n, 7).1;
            let (mut g, mut u, mut d) = (vec![0.0; n * 768], vec![0.0; n * 768], vec![0.0; n * 2048]);
            // 0: card order; 1: warp, packed from 1 column; 2: warp, never packed; 3: the packing alone.
            let mut keep: Option<Packed8> = None;
            let mut time = |arm: u8| {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let t = std::time::Instant::now();
                    for [gm, um, dm] in &mats {
                        match arm {
                            0 => {
                                matmul_card_order(gm, 768, 2048, &x, n, &mut g);
                                matmul_card_order(um, 768, 2048, &x, n, &mut u);
                                matmul_card_order(dm, 2048, 768, &act, n, &mut d);
                            }
                            3 => {
                                // Into one buffer, refilled, as the warp matmul packs.
                                let p = keep.take().unwrap_or_else(|| Packed8::of(gm, 768, 2048));
                                let p = p.refill(gm, 768, 2048).refill(um, 768, 2048).refill(dm, 2048, 768);
                                keep = Some(std::hint::black_box(p));
                            }
                            _ => {
                                let from = if arm == 1 { 1 } else { usize::MAX };
                                matmul_q8_packing_from(gm, 768, 2048, &x, n, &mut g, from).unwrap();
                                matmul_q8_packing_from(um, 768, 2048, &x, n, &mut u, from).unwrap();
                                matmul_q8_packing_from(dm, 2048, 768, &act, n, &mut d, from).unwrap();
                            }
                        }
                    }
                    best = best.min(t.elapsed().as_secs_f64() / experts as f64);
                }
                best * 1e3
            };
            let (card, packed, unpacked, pack) = (time(0), time(1), time(2), time(3));
            println!("expert_warp_price: n={n}: card order {card:.3} · warp packed {packed:.3} (packing {pack:.3}) · warp unpacked {unpacked:.3} ms per expert");
        }
    }

    /// What one 30B expert (gate and up 768 x 2048, down 2048 x 768) costs in card order on lemur's
    /// own CPU pool, at 1 to 8 rows. `cargo test --release -p lemur --lib card_order_price -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn card_order_price() {
        crate::threads::init();
        let experts = 16;
        let mats: Vec<_> = (0..experts)
            .map(|e| [card_order_case(768, 2048, 8, 11 + e).0, card_order_case(768, 2048, 8, 23 + e).0, card_order_case(2048, 768, 8, 37 + e).0])
            .collect();
        println!("pool: {} threads", rayon::current_num_threads());
        for n in [1usize, 2, 4, 8] {
            let x = card_order_case(1, 2048, n, 5).1;
            let act = card_order_case(1, 768, n, 7).1;
            let (mut g, mut u, mut d) = (vec![0.0; n * 768], vec![0.0; n * 768], vec![0.0; n * 2048]);
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                for [gm, um, dm] in &mats {
                    matmul_card_order(gm, 768, 2048, &x, n, &mut g);
                    matmul_card_order(um, 768, 2048, &x, n, &mut u);
                    matmul_card_order(dm, 2048, 768, &act, n, &mut d);
                }
                best = best.min(t.elapsed().as_secs_f64() / experts as f64);
            }
            println!("n={n}: {:.3} ms per expert, {:.4} ms per expert-row", best * 1e3, best * 1e3 / n as f64);
        }
    }

    #[test]
    fn columns_rounded_into_old_buffers_are_the_bytes_of_columns_rounded_afresh() {
        // Rounded into buffers that held other values, of the same size, a smaller and a larger:
        // every byte, unsigned byte and scale must be a fresh rounding's, none left from before. The
        // blocks run past one task's 128 so several tasks share the work, and the last block differs.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut cols = |n: usize, b: usize| -> Vec<f32> {
            (0..n * b)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    ((seed % 2_000_001) as f32 / 1e6 - 1.0) * 4.0
                })
                .collect()
        };
        let n = 1024;
        let team = crate::threads::Team::new(4, crate::threads::PARK_AFTER);
        // Old buffers for 9 columns, filled with what no rounding of these columns writes everywhere.
        let blocks = 9 * n / 32;
        let old = Q8Cols { q: vec![0x55; blocks * 32], u: vec![0xaa; blocks * 32], d: vec![-7.0; blocks], n };
        for (b, team) in [(9, None), (5, Some(&team)), (13, Some(&team))] {
            let xs = cols(n, b);
            let fresh = Q8Cols::of(&xs, n);
            let again = Q8Cols { q: old.q.clone(), u: old.u.clone(), d: old.d.clone(), n }.refill_on(&xs, n, team);
            assert!(again.q == fresh.q, "{b} columns: a byte differs from a fresh rounding's, first at {:?}", again.q.iter().zip(&fresh.q).position(|(a, f)| a != f));
            assert!(again.u == fresh.u, "{b} columns: an unsigned byte differs from a fresh rounding's");
            assert!(again.d.iter().map(|d| d.to_bits()).eq(fresh.d.iter().map(|d| d.to_bits())), "{b} columns: a scale differs from a fresh rounding's");
            assert!(fresh.u.iter().zip(&fresh.q).all(|(u, q)| *u == (*q as u8 ^ 0x80)), "{b} columns: u is not q plus 128");
        }
    }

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

    /// A Q8_0 row (each block's f32 scale and bytes) dotted with column `c` of `xs` as the card's
    /// int8 GEMM does it (gpu.rs, `q8_q8_reference`): each block's byte products summed exactly as
    /// an integer, then `sum * (d_w * d_x)` fused into the running f32 total, block after block.
    fn card_dot(wq: &[(f32, Vec<i8>)], xs: &Q8Cols, c: usize) -> f32 {
        let nb = xs.n / 32;
        let mut acc = 0.0f32;
        for (b, (dw, qs)) in wq.iter().enumerate() {
            let at = c * xs.n + b * 32;
            let int: i32 = qs.iter().zip(&xs.q[at..at + 32]).map(|(&w, &x)| w as i32 * x as i32).sum();
            acc = (int as f32).mul_add(dw * xs.d[c * nb + b], acc);
        }
        acc
    }

    #[test]
    fn a_q8_0_matrix_packed_eight_rows_at_a_time_dots_8_bit_columns_as_the_card_does_bit_for_bit() {
        if !Packed8::available() {
            return println!("SKIPPED — this CPU has no AVX-VNNI");
        }
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Two groups of eight rows and three over, which the packing leaves to the row-at-a-time dot.
        let (rows, nb) = (19, 12);
        let n = nb * 32;
        let (mut bytes, mut wq) = (Vec::new(), Vec::new());
        for _ in 0..rows {
            let mut r = Vec::new();
            for _ in 0..nb {
                let d = (rnd() % 1000 + 1) as f32 * 1e-4;
                let qs: Vec<i8> = (0..32).map(|_| ((rnd() % 255) as i32 - 127) as i8).collect();
                bytes.extend(block(d, |i| qs[i]));
                r.push((f16::from_f32(d).to_f32(), qs));
            }
            wq.push(r);
        }
        let p = Packed8::of(&bytes, rows, n);
        assert_eq!(p.groups(), 2, "19 rows pack as two groups of eight");
        // Up to 53 columns, a 264-token prompt's chunk: whole tiles of eight and every remainder.
        for cols in [1, 2, 3, 4, 5, 8, 11, 16, 17, 53] {
            let xs: Vec<f32> = (0..cols * n).map(|_| (rnd() % 20001) as f32 * 1e-4 - 1.0).collect();
            let qc = Q8Cols::of(&xs, n);
            for g in 0..p.groups() {
                // From column 0, from column 1 on, and from a later tile's start: a column's bits do
                // not depend on its tile.
                for c0 in [0, 1.min(cols - 1), 8.min(cols - 1)] {
                    let mut out = vec![f32::NAN; (cols - c0) * 8];
                    p.dot(g, &qc, c0, &mut out);
                    for c in c0..cols {
                        for r in 0..8 {
                            let (got, want) = (out[(c - c0) * 8 + r], card_dot(&wq[g * 8 + r], &qc, c));
                            assert_eq!(got.to_bits(), want.to_bits(), "{cols} columns from {c0}: row {} column {c} is {got}, the card's {want}", g * 8 + r);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_packed_group_dotted_with_f32_activations_is_each_row_by_dot_q8_0_bit_for_bit() {
        if !Packed8::available() {
            return println!("SKIPPED — this CPU has no AVX-VNNI");
        }
        let mut seed = 0x6a09_e667_f3bc_c908u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Decode reads the packing in place of the file's rows: each row's result must be the one it
        // gave from the file, so decode's text does not move. Every byte, -128 included.
        let (rows, nb) = (24, 40);
        let n = nb * 32;
        let mut bytes = Vec::new();
        for _ in 0..rows * nb {
            let d = (rnd() % 1000 + 1) as f32 * 1e-4 * if rnd() % 2 == 0 { 1.0 } else { -1.0 };
            let qs: Vec<u8> = (0..32).map(|_| rnd() as u8).collect();
            bytes.extend(block(d, |i| qs[i] as i8));
        }
        let p = Packed8::of(&bytes, rows, n);
        let rb = nb * 34;
        for _ in 0..3 {
            let x: Vec<f32> = (0..n).map(|_| (rnd() % 20001) as f32 * 1e-3 - 10.0).collect();
            for g in 0..p.groups() {
                let mut out = [f32::NAN; 8];
                p.dot_f32(g, &x, &mut out);
                for r in 0..8 {
                    let want = dot_q8_0(&bytes[(g * 8 + r) * rb..(g * 8 + r + 1) * rb], &x);
                    assert_eq!(out[r].to_bits(), want.to_bits(), "row {}: {} packed, {want} from the file", g * 8 + r, out[r]);
                }
            }
        }
    }

    #[test]
    fn a_q8_0_row_dotted_with_8_bit_columns_is_the_exact_byte_sums_scaled_whichever_columns_share_its_tile() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (nb, n) = (40, 40 * 32);
        let mut row = Vec::new();
        let mut wq = Vec::new();
        for _ in 0..nb {
            let d = (rnd() % 1000 + 1) as f32 * 1e-4;
            // Q8_0 weights sit within ±127, as llama.cpp writes them: -128 never occurs.
            let qs: Vec<i8> = (0..32).map(|_| ((rnd() % 255) as i32 - 127) as i8).collect();
            row.extend(block(d, |i| qs[i]));
            wq.push((f16::from_f32(d).to_f32(), qs));
        }
        for cols in [1, 3, 8, 11] {
            let xs: Vec<f32> = (0..cols * n).map(|_| (rnd() % 20001) as f32 * 1e-4 - 1.0).collect();
            let qc = Q8Cols::of(&xs, n);
            // The rounding: every value is within half a step of its block's scale times its byte.
            // A tie sits at exactly half a step, and the f32 product that rounds it can land a hair
            // either side; a wrong byte is a whole step out, so 1e-3 of a step separates the two.
            for (i, (&x, &q)) in xs.iter().zip(&qc.q).enumerate() {
                let d = qc.d[i / 32] as f64;
                assert!((q as f64 * d - x as f64).abs() <= 0.5 * d * (1.0 + 1e-3), "value {i}: {x} rounds to {q} × {d}");
            }
            let mut out = vec![f32::NAN; cols];
            dot_many_q8(&row, &qc, 0, &mut out).expect("this CPU has AVX2");
            for c in 0..cols {
                // The card's arithmetic, bit for bit: so a chunk the CPU reads in 8 bits is the card's.
                let want = card_dot(&wq, &qc, c);
                assert_eq!(out[c].to_bits(), want.to_bits(), "column {c} of {cols}: {} against the card's {want}", out[c]);
                // Alone in its tile, the column's result is the same bits.
                let mut alone = [f32::NAN];
                dot_many_q8(&row, &qc, c, &mut alone).unwrap();
                assert_eq!(out[c].to_bits(), alone[0].to_bits(), "column {c} of {cols}: {} in a tile, {} alone", out[c], alone[0]);
                // And it is the f32 dot, to within the rounding of the activations.
                let exact = dot(DType::Q8_0, &row, &xs[c * n..(c + 1) * n]);
                let bound: f32 = wq.iter().enumerate().map(|(b, (dw, qs))| dw.abs() * 0.5 * qc.d[c * nb + b] * qs.iter().map(|&w| (w as f32).abs()).sum::<f32>()).sum();
                assert!((out[c] - exact).abs() <= bound * 1.01 + 1e-5, "column {c} of {cols}: {} against the f32 dot {exact}, bound {bound}", out[c]);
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
