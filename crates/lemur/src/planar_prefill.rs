//! Prompt attention from the stored planes (docs/part-b/design-warp.md §4c), in plain Rust: the
//! reference a card kernel is held to.
//!
//! WB10, level 3: a row's scores are int8 Q × the planes' int8 K; P·V reads the f16 values and
//! accumulates in f16, with the 2^3 range offset on P and scores 20 below the row's best flushed.
//!
//! WB11, level 6 and up: a row reads a dense local band and the first block, then far blocks of
//! 128 keys until their estimated share of the mass reaches gamma; a block not chosen contributes
//! through its pages' mean keys and values. The estimate is a chunk's own: a few of its rows
//! scored against every key from K's high plane (`far_blocks`), and every row of the chunk reads
//! the blocks they pick.

use crate::planar::{round_code, Planes, CODE_MAX, PAGE};
use half::f16;

/// P is carried times this, so a small weight keeps bits in f16.
pub const OFFSET: f32 = 8.0;
/// A key scoring this far below the row's best contributes nothing.
pub const FLUSH: f32 = -20.0;
/// Keys accumulated in f16 before the sum is carried out in f32.
pub const TILE: usize = 256;

/// WB10's integrity check, counted over the rows read.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Audit {
    pub rows: u64,
    /// Rows whose accumulated P is further than 1e-3 from 1.
    pub p_off: u64,
    /// Rows with an inf or NaN in their output.
    pub nonfinite: u64,
    /// The largest distance of a row's accumulated P from 1.
    pub p_err_max: f32,
}

impl Audit {
    pub fn join(&mut self, o: &Audit) {
        self.rows += o.rows;
        self.p_off += o.p_off;
        self.nonfinite += o.nonfinite;
        self.p_err_max = self.p_err_max.max(o.p_err_max);
    }
}

/// Positions that share one key centre in a long prompt's stored int8 keys.
pub const KEY_SEGMENT: usize = 4096;

/// The centre a segment's keys are rounded about: the mean of `keys`, positions of `kvd` values
/// each. The one definition of where a segment's centre comes from; the card computes the same mean.
pub fn segment_centre(keys: &[f32], kvd: usize) -> Vec<f32> {
    let n = (keys.len() / kvd).max(1) as f64;
    let mut sum = vec![0f64; kvd];
    for row in keys.chunks_exact(kvd) {
        sum.iter_mut().zip(row).for_each(|(s, k)| *s += *k as f64);
    }
    sum.iter().map(|s| (s / n) as f32).collect()
}

/// What WB10 did for a prompt: int8 scores read from keys rounded once a segment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StoredKeys {
    pub layers: usize,
    pub chunks: u64,
    pub positions: usize,
    pub segments: usize,
    /// Chunk-layers whose attention output was checked, and the values there that were not finite.
    pub audited: u64,
    pub nonfinite: u64,
    /// WB11: the blocks the prompt's rows reached a (group of rows, KV head, layer), and those read
    /// key by key; none where no chunk read a far block a page at a time.
    pub blocks: u64,
    pub dense: u64,
    /// Rows audited against the read of every key, and those further from it than
    /// `planar_read::OUT_ERR` of its largest value.
    pub sparse_audited: u64,
    pub sparse_over: u64,
}

impl StoredKeys {
    /// WB11's line, where it ran.
    pub fn sparse_line(&self) -> Option<String> {
        (self.blocks > 0).then(|| {
            format!(
                "lemur: --warp-speed: block-sparse prompt ran (WB11): {:.1}% of blocks of {BLOCK} keys read key by key, a page of {PAGE} as one key in the rest",
                100.0 * self.dense as f64 / self.blocks as f64
            )
        })
    }

    pub fn sparse_audit_line(&self) -> Option<String> {
        (self.blocks > 0).then(|| format!("lemur: warp audit: gear=wb11 blocks={} dense={} audited={} out_err_bar={:e} out_err_over={}", self.blocks, self.dense, self.sparse_audited, crate::planar_read::OUT_ERR, self.sparse_over))
    }

    pub fn line(&self) -> String {
        format!(
            "lemur: --warp-speed: stored int8 keys ran (WB10): the prompt's int8 scores read {} positions of {} layers from keys rounded once a segment of {KEY_SEGMENT} (segments: {}), its P·V in f16",
            self.positions, self.layers, self.segments
        )
    }

    pub fn audit_line(&self) -> String {
        format!("lemur: warp audit: gear=wb10 segments={} chunks={} checked={} nonfinite={} scores=int8 pv=f16", self.segments, self.chunks, self.audited, self.nonfinite)
    }
}

/// What WB10 says where a prompt it would have read did not get its keys' room: the bytes they
/// need, and the bytes the card had free for them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StoredRefused {
    pub need: u64,
    pub free: u64,
}

impl StoredRefused {
    pub fn line(&self) -> String {
        let mib = |b: u64| b.div_ceil(1 << 20);
        format!(
            "lemur: --warp-speed: stored int8 keys: not run — needs {} MiB, {} MiB free for them; the prompt attends as it does below the planar length",
            mib(self.need),
            self.free >> 20
        )
    }
}

/// A query head as the int8 tensor cores take it: codes, and the scale that makes them the query.
pub fn query_q8(q: &[f32]) -> (Vec<i8>, f32) {
    let peak = q.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let s = if peak > 0.0 { peak / CODE_MAX } else { 1.0 };
    (q.iter().map(|x| round_code(x / s, 0.0).0).collect(), s)
}

/// a + p * v as one f16 operation.
fn fma16(a: f16, p: f16, v: f16) -> f16 {
    f16::from_f32(a.to_f32() + p.to_f32() * v.to_f32())
}

impl Planes {
    /// One prompt row of query head `q` (`hd`, as the model made it) over keys `0..n` of KV head
    /// `kvh`: int8 scores from the planes, then P·V over `v`, the f16 cache's bits `[pos][kvh][hd]`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_row(&self, kvh: usize, q: &[f32], n: usize, scale: f32, v: &[u16], out: &mut [f32], audit: &mut Audit) {
        let hd = q.len();
        let kvd = self.shape().0 * hd;
        let (qi, qs) = query_q8(&self.query(kvh, q, scale));
        let mut row = vec![0i8; hd];
        let s: Vec<f32> = (0..n)
            .map(|t| {
                self.k_row(kvh, t, &mut row);
                qs * qi.iter().zip(&row).map(|(&a, &b)| a as i32 * b as i32).sum::<i32>() as f32
            })
            .collect();
        let best = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = s.iter().map(|x| if x - best < FLUSH { 0.0 } else { (x - best).exp() }).collect();
        let l: f32 = e.iter().sum();
        out.fill(0.0);
        let mut psum = 0.0f32;
        for t0 in (0..n).step_by(TILE) {
            let (mut acc, mut pacc) = (vec![f16::ZERO; hd], f16::ZERO);
            for t in t0..(t0 + TILE).min(n) {
                let p = f16::from_f32(e[t] / l * OFFSET);
                if p == f16::ZERO {
                    continue;
                }
                let vr = &v[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd];
                acc.iter_mut().zip(vr).for_each(|(a, &b)| *a = fma16(*a, p, f16::from_bits(b)));
                pacc = fma16(pacc, p, f16::ONE);
            }
            out.iter_mut().zip(&acc).for_each(|(o, a)| *o += a.to_f32());
            psum += pacc.to_f32();
        }
        out.iter_mut().for_each(|o| *o /= OFFSET);
        let off = (psum / OFFSET - 1.0).abs();
        audit.rows += 1;
        audit.p_off += (off > 1e-3) as u64;
        audit.p_err_max = audit.p_err_max.max(off);
        audit.nonfinite += out.iter().any(|x| !x.is_finite()) as u64;
    }
}

/// Keys a far block holds, and the least keys before a row that are always read densely.
pub const BLOCK: usize = 128;
pub const BAND: usize = 1024;

/// The share of a row's estimated mass warp `level` reads densely in `layer`; None where the row
/// is read whole: below level 6, and in the first two layers.
pub fn gamma(level: u8, layer: usize) -> Option<f32> {
    let g = match level {
        0..=5 => return None,
        6 | 7 => 0.99,
        8 | 9 => 0.95,
        _ => 0.90,
    };
    (layer >= 2).then_some(g)
}

/// The blocks of `blocks` read key by key, given the mass `est` gives each: the first, those from
/// `band` on, and the far blocks of the most mass until `gamma` of the estimate is held. The one
/// selection, for the reference's rows and the card's.
pub fn dense_blocks(est: &[f32], blocks: usize, band: usize, gamma: f32) -> Vec<bool> {
    let total: f32 = est.iter().sum();
    let mut dense: Vec<bool> = (0..blocks).map(|b| b == 0 || b >= band).collect();
    let mut held: f32 = (0..blocks).filter(|&b| dense[b]).map(|b| est[b]).sum();
    let mut far: Vec<usize> = (0..blocks).filter(|&b| !dense[b]).collect();
    far.sort_by(|&a, &b| est[b].total_cmp(&est[a]).then(a.cmp(&b)));
    for b in far {
        if held >= gamma * total {
            break;
        }
        dense[b] = true;
        held += est[b];
    }
    dense
}

/// WB11's figures over the rows read.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sparse {
    pub rows: u64,
    pub blocks: u64,
    /// Blocks read key by key.
    pub dense: u64,
    /// Audited rows, those whose dense keys hold under gamma - 0.02 of the row's true mass, and the
    /// least share held.
    pub audited: u64,
    pub kept_low: u64,
    pub kept_min: f32,
}

impl Sparse {
    /// The share of blocks read key by key.
    pub fn density(&self) -> f64 {
        self.dense as f64 / self.blocks.max(1) as f64
    }
}

impl Planes {
    /// The blocks a chunk's rows read densely over keys `0..n` of KV head `kvh`: the first, those of
    /// the band, and the far blocks holding `gamma` of the mass `samples` (query heads of the chunk,
    /// as the model made them) give each block when scored from K's high plane.
    pub fn far_blocks(&self, kvh: usize, samples: &[&[f32]], n: usize, scale: f32, gamma: f32) -> Vec<bool> {
        let blocks = n.div_ceil(BLOCK);
        let mut est = vec![0.0f32; blocks];
        let mut row = vec![0i8; self.shape().1];
        for q in samples {
            let qf = self.query(kvh, q, scale);
            let mut p: Vec<f32> = (0..n)
                .map(|t| {
                    self.k_coarse_row(kvh, t, &mut row);
                    qf.iter().zip(&row).map(|(a, &b)| a * b as f32).sum()
                })
                .collect();
            crate::planar::weights(&mut p);
            p.iter().enumerate().for_each(|(t, w)| est[t / BLOCK] += w);
        }
        dense_blocks(&est, blocks, n.saturating_sub(BAND) / BLOCK, gamma)
    }

    /// One prompt row as `prefill_row` reads it, but key by key only in the blocks `dense` marks
    /// (`far_blocks`); a page of any other block is one term, its mean key's score and mean value.
    /// With `audit`, the share of the row's true mass its dense keys hold is held to `gamma`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_row_sparse(&self, kvh: usize, q: &[f32], n: usize, scale: f32, v: &[u16], dense: &[bool], gamma: f32, audit: bool, out: &mut [f32], tally: &mut Sparse) {
        let hd = q.len();
        let kvd = self.shape().0 * hd;
        let qf = self.query(kvh, q, scale);
        let dot = |row: &[i8]| qf.iter().zip(row).map(|(a, &b)| a * b as f32).sum::<f32>();
        let (blocks, pages) = (n.div_ceil(BLOCK), n.div_ceil(PAGE));
        let count = |pg: usize| (((pg + 1) * PAGE).min(n) - pg * PAGE) as f32;
        let as_one: Vec<f32> = (0..pages).map(|pg| dot(self.page_row(kvh, pg).0) + count(pg).ln()).collect();
        tally.rows += 1;
        tally.blocks += blocks as u64;
        tally.dense += dense.iter().filter(|&&d| d).count() as u64;

        let mut row = vec![0i8; hd];
        let mut sc = vec![f32::NEG_INFINITY; n];
        for t in (0..n).filter(|t| dense[t / BLOCK]) {
            self.k_row(kvh, t, &mut row);
            sc[t] = dot(&row);
        }
        let best = (0..pages).filter(|pg| !dense[pg * PAGE / BLOCK]).map(|pg| as_one[pg]).chain(sc.iter().copied()).fold(f32::NEG_INFINITY, f32::max);
        out.fill(0.0);
        let mut z = 0.0f32;
        for t in (0..n).filter(|t| dense[t / BLOCK]) {
            let e = (sc[t] - best).exp();
            z += e;
            let vr = &v[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd];
            out.iter_mut().zip(vr).for_each(|(o, &b)| *o += e * f16::from_bits(b).to_f32());
        }
        let mut turned = vec![0.0f32; hd];
        for pg in (0..pages).filter(|pg| !dense[pg * PAGE / BLOCK]) {
            let e = (as_one[pg] - best).exp();
            z += e;
            let (_, pv, ps) = self.page_row(kvh, pg);
            turned.iter_mut().zip(pv).for_each(|(o, &c)| *o += e * ps * c as f32);
        }
        // The page table holds values as the planes do, rotated where the planes are.
        self.turn_back(&mut turned);
        out.iter_mut().zip(&turned).for_each(|(o, t)| *o = (*o + t) / z);

        if audit {
            let mut p: Vec<f32> = (0..n)
                .map(|t| {
                    self.k_row(kvh, t, &mut row);
                    dot(&row)
                })
                .collect();
            crate::planar::weights(&mut p);
            let kept: f32 = (0..n).filter(|t| dense[t / BLOCK]).map(|t| p[t]).sum();
            tally.kept_min = if tally.audited > 0 { tally.kept_min.min(kept) } else { kept };
            tally.audited += 1;
            tally.kept_low += (kept < gamma - 0.02) as u64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planar::tests::{attend_f32, document, planes_of, rnd};
    use crate::planar::Gears;

    fn bits(v: &[f32]) -> Vec<u16> {
        v.iter().map(|&x| f16::from_f32(x).to_bits()).collect()
    }

    #[test]
    fn a_prompt_row_from_the_planes_is_near_f32_attention_and_its_p_sums_to_one() {
        let (n, nkv, hd, nh) = (700usize, 2usize, 128usize, 4usize);
        let (k, v) = document(n, nkv, hd, 5);
        let planes = planes_of(&k, &v, nkv, hd, n, Gears::default());
        let mut f = rnd(9);
        let q: Vec<f32> = (0..nh * hd).map(|_| f() * 0.6).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let want = attend_f32(&q, &k, &v, n, nh, nkv, hd, scale);
        let top = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let (mut audit, mut got) = (Audit::default(), vec![0.0f32; nh * hd]);
        for h in 0..nh {
            planes.prefill_row(h / (nh / nkv), &q[h * hd..(h + 1) * hd], n, scale, &bits(&v), &mut got[h * hd..(h + 1) * hd], &mut audit);
        }
        let err = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(top > 0.0 && err <= 5e-2 * top, "off by {err} of a largest output {top}");
        assert_eq!((audit.rows, audit.p_off, audit.nonfinite), (nh as u64, 0, 0), "{audit:?}");
    }

    #[test]
    fn the_p_sum_check_counts_a_row_whose_f16_accumulate_lost_its_low_bits() {
        // Every key alike: each weight is 8/20000, under half a step of f16 once a tile's sum passes 1/16.
        let (n, nkv, hd) = (20_000usize, 1usize, 16usize);
        let (k, v) = (vec![0.25f32; n * hd], vec![1.0f32; n * hd]);
        let planes = planes_of(&k, &v, nkv, hd, n, Gears::default());
        let (mut audit, mut out) = (Audit::default(), vec![0.0f32; hd]);
        planes.prefill_row(0, &vec![0.5f32; hd], n, 0.25, &bits(&v), &mut out, &mut audit);
        assert_eq!((audit.rows, audit.p_off, audit.nonfinite), (1, 1, 0), "{audit:?}");
        assert!(audit.p_err_max > 1e-3 && audit.p_err_max < 0.2, "{audit:?}");
        println!("a flat row of {n} keys: accumulated P is {:.4} from 1", audit.p_err_max);
    }

    #[test]
    fn the_stored_keys_lines_say_what_ran_and_what_did_not() {
        let k = StoredKeys { layers: 28, chunks: 3, positions: 40_000, segments: 10, audited: 84, nonfinite: 0, ..Default::default() };
        assert!(k.line().contains("int8 scores") && k.line().ends_with("(segments: 10), its P·V in f16"), "{}", k.line());
        assert!(k.audit_line().ends_with("nonfinite=0 scores=int8 pv=f16"), "{}", k.audit_line());
        let no = StoredRefused { need: (3 << 30) + 1, free: 700 << 20 };
        assert_eq!(no.line(), "lemur: --warp-speed: stored int8 keys: not run — needs 3073 MiB, 700 MiB free for them; the prompt attends as it does below the planar length");
    }

    #[test]
    fn the_levels_ask_for_the_prefill_density_the_design_places_at_them() {
        assert_eq!((gamma(5, 9), gamma(6, 9), gamma(7, 9), gamma(8, 9), gamma(9, 9), gamma(10, 9)), (None, Some(0.99), Some(0.99), Some(0.95), Some(0.95), Some(0.90)));
        assert_eq!((gamma(10, 0), gamma(10, 1)), (None, None), "the first two layers are read whole");
    }

    #[test]
    fn a_sparse_prompt_row_reads_the_band_the_first_block_and_the_blocks_that_hold_the_mass() {
        let (n, nkv, hd, needle) = (6000usize, 1usize, 128usize, 2000usize);
        let mut f = rnd(13);
        let k: Vec<f32> = (0..n * hd).map(|_| f()).collect();
        let v: Vec<f32> = (0..n * hd).map(|_| f() * 2.0).collect();
        let q: Vec<f32> = k[needle * hd..(needle + 1) * hd].iter().map(|x| x * 8.0).collect();
        let planes = planes_of(&k, &v, nkv, hd, n, Gears::default());
        let scale = 1.0 / (hd as f32).sqrt();
        let (mut whole, mut got) = (vec![0.0f32; hd], vec![0.0f32; hd]);
        let (mut all, mut tally) = (Sparse::default(), Sparse::default());
        let every = planes.far_blocks(0, &[&q], n, scale, 2.0);
        planes.prefill_row_sparse(0, &q, n, scale, &bits(&v), &every, 2.0, false, &mut whole, &mut all);
        assert_eq!(all.dense, all.blocks, "a gamma no estimate reaches reads every block");
        // The chunk's sample is another row looking at the same place.
        let sample: Vec<f32> = q.iter().map(|x| x * 0.9).collect();
        let dense = planes.far_blocks(0, &[&sample], n, scale, 0.95);
        assert!(dense[needle / BLOCK], "the block the mass is in was not chosen");
        planes.prefill_row_sparse(0, &q, n, scale, &bits(&v), &dense, 0.95, true, &mut got, &mut tally);
        assert!(tally.density() < 0.35, "read {} of {} blocks densely", tally.dense, tally.blocks);
        assert!(tally.dense >= 9, "the first block and eight of band: {tally:?}");
        assert_eq!((tally.audited, tally.kept_low), (1, 0), "{tally:?}");
        let top = whole.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let err = got.iter().zip(&whole).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(top > 0.0 && err <= 2e-2 * top, "off by {err} of a largest output {top}");
    }

    #[test]
    fn a_key_twenty_below_the_best_is_flushed() {
        let (nkv, hd) = (1usize, 16usize);
        // Key 0 lines up with the query; key 1 opposes it, more than 20 below.
        let mut k = vec![4.0f32; hd];
        k.extend(vec![-4.0f32; hd]);
        let v: Vec<f32> = (0..2 * hd).map(|i| if i < hd { 1.0 } else { 1000.0 }).collect();
        let planes = planes_of(&k, &v, nkv, hd, 2, Gears::default());
        let (mut audit, mut out) = (Audit::default(), vec![0.0f32; hd]);
        planes.prefill_row(0, &vec![1.0f32; hd], 2, 1.0, &bits(&v), &mut out, &mut audit);
        assert!(out.iter().all(|&x| x == 1.0), "the flushed key's value leaked: {out:?}");
    }
}
