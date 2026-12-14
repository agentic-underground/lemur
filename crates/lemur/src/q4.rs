//! 4-bit experts for `--warp-speed` level 5 (G05): every expert's gate, up and down rows rounded to
//! ggml's Q4_0, packed once by `lemur warp-pack` into the `.warp` sidecar's `experts.q4_0` section,
//! and read from there by the gears that stream and compute them.
//!
//! **Block** — ggml's Q4_0 exactly, so any ggml Q4_0 reference checks these bytes: 18 bytes a 32
//! weights, an f16 scale `d` then 16 bytes of nibbles; weight `j` (0..16) is byte `j`'s low nibble,
//! weight `16 + j` its high nibble; a weight is `(q - 8) * d`. Rounding is `quantize_row_q4_0`'s:
//! `d = max / -8` where `max` is the weight of largest magnitude (sign kept), `q = min(15,
//! trunc(x / d + 8.5))`. The source rows are the GGUF's, dequantised to f32 first.
//!
//! **Calibrated** — with a calibration text (`warp-pack --calib`), every expert the text's rows
//! chose is rounded instead by `quantize_block_weighted`: the same bytes, its scale searched to
//! least err on the columns those rows drove hardest (ggml's Q4_0 with an importance matrix). An
//! expert no row chose is rounded as above. The meta then says `rounding: weighted` and counts the
//! `unseen` experts; a pack without the text writes the meta it always did.
//!
//! **Record** — one a (layer, expert): its gate rows, then up, then down, each in the GGUF tensor's
//! row order; every record starts on a 4 KiB boundary of the file, so one copy moves one expert and
//! its pages can be pinned. The section's `meta` holds the index: `[layer, expert, offset (from the
//! section's start), bytes, gate bytes, up bytes, down bytes]` per record.

use crate::gguf::DType;
use crate::qwen3::{Mat, Moe, Qwen3, Seen};
use crate::warp_pack::{Collect, Section, Sidecar};
use half::f16;
use rayon::prelude::*;
use std::ops::Range;

/// Bytes of one Q4_0 block of 32 weights.
pub const BLOCK_BYTES: usize = 18;
/// The section `lemur warp-pack` writes the 4-bit experts to.
pub const SECTION: &str = "experts.q4_0";
/// Records start on this boundary of the file.
const RECORD_ALIGN: u64 = 4096;

/// Round 32 weights to one Q4_0 block, as ggml's `quantize_row_q4_0` does.
pub fn quantize_block(x: &[f32; 32]) -> [u8; BLOCK_BYTES] {
    let (mut amax, mut max) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut out = [0u8; BLOCK_BYTES];
    out[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
    for j in 0..16 {
        // `as i8` truncates toward zero and saturates, as ggml's (int8_t) cast does on these values
        let q0 = ((x[j] * id + 8.5) as i8).min(15) as u8;
        let q1 = ((x[16 + j] * id + 8.5) as i8).min(15) as u8;
        out[2 + j] = q0 | (q1 << 4);
    }
    out
}

/// Round 32 weights to one Q4_0 block, choosing the scale that least errs where `w` says the weights
/// matter: the block whose `weighted_error` under `w` is least. Same 18 bytes as `quantize_block`.
///
/// The search is ggml's `make_qx_quants` for Q4_0 with an importance matrix: nineteen trial steps
/// `max / -(8 + 0.1 i)`, i in -9..=9, each rounding the block to nibbles and then refitting the scale
/// to those nibbles by weighted least squares, twice. Every trial, and plain rounding itself, is
/// scored by `weighted_error` with its scale as stored (f16), so the result is never worse than
/// `quantize_block` under `w`.
pub fn quantize_block_weighted(x: &[f32; 32], w: &[f32; 32]) -> [u8; BLOCK_BYTES] {
    let mut best = quantize_block(x);
    let mut best_err = weighted_error(x, &best, w);
    let (mut amax, mut max) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax == 0.0 {
        return best;
    }
    let mut l = [0i32; 32];
    for i in -9..=9 {
        let mut inv = -(8.0 + 0.1 * i as f32) / max;
        for _ in 0..2 {
            let (mut sxl, mut sll) = (0.0f64, 0.0f64);
            for j in 0..32 {
                l[j] = ((x[j] * inv).round() as i32).clamp(-8, 7);
                sxl += w[j] as f64 * x[j] as f64 * l[j] as f64;
                sll += w[j] as f64 * (l[j] * l[j]) as f64;
            }
            if sll <= 0.0 || sxl == 0.0 {
                break;
            }
            let d = (sxl / sll) as f32;
            let mut b = [0u8; BLOCK_BYTES];
            b[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
            for j in 0..16 {
                b[2 + j] = (l[j] + 8) as u8 | (((l[16 + j] + 8) as u8) << 4);
            }
            let e = weighted_error(x, &b, w);
            if e < best_err {
                (best, best_err) = (b, e);
            }
            inv = 1.0 / d;
        }
    }
    best
}

/// The weights `quantize_block_weighted` gives a block of row `row` from its input columns'
/// importance `imp` (their mean square over a calibration text): `imp[j] * sqrt(s2 + x[j]^2)`,
/// `s2` the row's mean square, as ggml's `quantize_row_q4_0_impl` weighs them.
pub fn block_weights(x: &[f32; 32], imp: &[f32], s2: f32) -> [f32; 32] {
    std::array::from_fn(|j| imp[j] * (s2 + x[j] * x[j]).sqrt())
}

/// `sum w[j] (x[j] - b's weight j)^2`: the error of block `b` against `x`, weighted by `w`.
pub fn weighted_error(x: &[f32; 32], b: &[u8], w: &[f32; 32]) -> f64 {
    let back = dequant_block(b);
    (0..32).map(|j| w[j] as f64 * ((x[j] - back[j]) as f64).powi(2)).sum()
}

/// The 32 weights one Q4_0 block holds.
pub fn dequant_block(b: &[u8]) -> [f32; 32] {
    let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
    let mut out = [0.0f32; 32];
    for j in 0..16 {
        out[j] = ((b[2 + j] & 0x0f) as i32 - 8) as f32 * d;
        out[16 + j] = ((b[2 + j] >> 4) as i32 - 8) as f32 * d;
    }
    out
}

/// Bytes a matrix of `rows` x `cols` takes in Q4_0.
pub fn matrix_bytes(rows: usize, cols: usize) -> usize {
    rows * cols / 32 * BLOCK_BYTES
}

/// One stored row of `m` in `file`.
fn row<'a>(m: &Mat, file: &'a [u8], r: usize) -> &'a [u8] {
    let (be, bb) = m.dtype.block();
    let n = m.cols / be * bb;
    &file[m.offset + r * n..m.offset + (r + 1) * n]
}

/// Append matrix `m`'s rows to `out` in Q4_0.
fn quantize_matrix(m: &Mat, file: &[u8], out: &mut Vec<u8>) {
    let mut f = vec![0.0f32; m.cols];
    for r in 0..m.rows {
        crate::quant::dequant(m.dtype, row(m, file, r), &mut f);
        for blk in f.chunks_exact(32) {
            out.extend_from_slice(&quantize_block(blk.try_into().unwrap()));
        }
    }
}

/// Why this model gets no 4-bit experts, or None when it does.
pub fn skip(net: &Qwen3) -> Option<String> {
    let moe = net.moe_layers();
    if moe.is_empty() {
        return Some("a dense model has no experts".into());
    }
    for m in moe {
        for x in [&m.gate, &m.up, &m.down] {
            if x.cols % 32 != 0 {
                return Some(format!("an expert matrix is {} wide, not a multiple of 32", x.cols));
            }
            if !matches!(x.dtype, DType::Q8_0 | DType::F16 | DType::BF16 | DType::F32) {
                return Some(format!("expert matrices are {:?}, which this pack does not read", x.dtype));
            }
        }
    }
    None
}

/// Append matrix `m`'s rows to `out` in Q4_0, each block by `quantize_block_weighted` under the
/// weights `block_weights` gives it from its columns' importance `imp` (`m.cols` of them).
fn quantize_matrix_weighted(m: &Mat, file: &[u8], imp: &[f32], out: &mut Vec<u8>) {
    let mut f = vec![0.0f32; m.cols];
    for r in 0..m.rows {
        crate::quant::dequant(m.dtype, row(m, file, r), &mut f);
        let s2 = f.iter().map(|v| v * v).sum::<f32>() / m.cols as f32;
        for (blk, imp) in f.chunks_exact(32).zip(imp.chunks_exact(32)) {
            let x: &[f32; 32] = blk.try_into().unwrap();
            out.extend_from_slice(&quantize_block_weighted(x, &block_weights(x, imp, s2)));
        }
    }
}

/// Write every MoE layer's experts to `s` as Q4_0 records, and return the section's meta.
pub fn fill(net: &Qwen3, file: &[u8], s: &mut Section) -> Result<serde_json::Value, String> {
    fill_with(net, file, None, s)
}

/// What a calibration text showed each expert: over the rows whose top-k chose it, the sum of the
/// squares of each column its gate and up read (`d_model`) and of each its down reads (`d_ff`).
#[derive(Clone, Debug)]
pub(crate) struct ExpertPower {
    pub gate_up: Vec<f64>,
    pub down: Vec<f64>,
    pub rows: u64,
}

/// [`ExpertPower`] for every expert of every MoE layer, by layer index.
pub(crate) type Importance = std::collections::BTreeMap<usize, Vec<ExpertPower>>;

/// `fill`, with every expert a calibration text chose rounded by `quantize_matrix_weighted` under
/// its columns' mean square in `imp`; an expert it never chose is rounded as `fill` rounds it.
fn fill_with(net: &Qwen3, file: &[u8], imp: Option<&Importance>, s: &mut Section) -> Result<serde_json::Value, String> {
    let mut index = Vec::new();
    let mut shape = None;
    let mut unseen = 0usize;
    for (layer, m) in net.moe_layers_indexed() {
        let power = imp.and_then(|i| i.get(&layer));
        // A layer's experts are rounded in parallel and written in order, so the file does not
        // depend on the thread count.
        let records: Vec<(Vec<u8>, [usize; 3], bool)> = (0..m.experts)
            .into_par_iter()
            .map(|e| {
                let p = power.map(|p| &p[e]).filter(|p| p.rows > 0);
                let mean = |v: &[f64], n: u64| v.iter().map(|s| (s / n as f64) as f32).collect::<Vec<f32>>();
                let means = p.map(|p| [mean(&p.gate_up, p.rows), mean(&p.gate_up, p.rows), mean(&p.down, p.rows)]);
                let mut out = Vec::new();
                let mut parts = [0usize; 3];
                for (i, x) in m.expert(e).iter().enumerate() {
                    let before = out.len();
                    match &means {
                        Some(w) => quantize_matrix_weighted(x, file, &w[i], &mut out),
                        None => quantize_matrix(x, file, &mut out),
                    }
                    parts[i] = out.len() - before;
                }
                (out, parts, imp.is_some() && p.is_none())
            })
            .collect();
        let records: Vec<(Vec<u8>, [usize; 3])> = records
            .into_iter()
            .map(|(b, parts, missed)| {
                unseen += missed as usize;
                (b, parts)
            })
            .collect();
        for (e, (bytes, parts)) in records.into_iter().enumerate() {
            s.align(RECORD_ALIGN)?;
            let at = s.position();
            s.write(&bytes)?;
            index.push(serde_json::json!([layer, e, at, bytes.len(), parts[0], parts[1], parts[2]]));
        }
        shape.get_or_insert_with(|| expert_shape(m));
    }
    let (d_ff, d) = shape.unwrap_or((0, 0));
    let mut meta = serde_json::json!({ "block": "q4_0", "d_ff": d_ff, "d_model": d, "records": index });
    if imp.is_some() {
        // Only a calibrated pack says how it rounded: a plain pack's meta stays what it always was.
        meta["rounding"] = "weighted".into();
        meta["unseen"] = unseen.into();
    }
    Ok(meta)
}

/// [`fill`]'s calibrated form while the calibration text is read (`warp-pack --calib`).
pub(crate) fn collector<'m>(net: &'m Qwen3, file: &'m [u8], _tokens: usize) -> Box<dyn Collect + 'm> {
    Box::new(Power { net, file, imp: Importance::new() })
}

struct Power<'m> {
    net: &'m Qwen3,
    file: &'m [u8],
    imp: Importance,
}

impl Collect for Power<'_> {
    fn see(&mut self, li: usize, seen: Seen<'_>) {
        let Seen::Moe { m, h, score } = seen else { return };
        let (d_ff, d) = expert_shape(m);
        let layer = self.imp.entry(li).or_insert_with(|| vec![ExpertPower { gate_up: vec![0.0; d], down: vec![0.0; d_ff], rows: 0 }; m.experts]);
        // The experts this row's top-k chooses, as the forward routes it (reap's choice of rows).
        let chosen = crate::qwen3::route(&mut score.to_vec(), m.used);
        let act = crate::qwen3::experts_act(self.file, m, d_ff, h, &chosen);
        for (&(e, _), a) in chosen.iter().zip(act.chunks(d_ff)) {
            let p = &mut layer[e];
            for (s, v) in p.gate_up.iter_mut().zip(h) {
                *s += (*v as f64).powi(2);
            }
            for (s, v) in p.down.iter_mut().zip(a) {
                *s += (*v as f64).powi(2);
            }
            p.rows += 1;
        }
    }

    fn write(self: Box<Self>, s: &mut Section) -> Result<serde_json::Value, String> {
        fill_with(self.net, self.file, Some(&self.imp), s)
    }
}

/// One expert's (d_ff, d_model): gate and up are d_ff x d_model, down d_model x d_ff.
fn expert_shape(m: &Moe) -> (usize, usize) {
    (m.gate.rows / m.experts, m.gate.cols)
}

/// One expert's Q4_0 bytes in the sidecar, and where its three matrices lie within them.
#[derive(Clone, Debug)]
pub struct ExpertQ4<'a> {
    pub bytes: &'a [u8],
    /// The record's offset in the `.warp` file: a multiple of 4 KiB, for a reader that pins or
    /// copies by file position.
    pub file_offset: u64,
    pub gate: Range<usize>,
    pub up: Range<usize>,
    pub down: Range<usize>,
}

/// The `experts.q4_0` section of a sidecar, its index read once.
pub struct ExpertsQ4<'a> {
    data: &'a [u8],
    base: u64,
    /// (layer, expert) → (offset, bytes, gate, up, down bytes), sorted for lookup.
    records: Vec<((usize, usize), [usize; 5])>,
    pub d_ff: usize,
    pub d_model: usize,
}

impl<'a> ExpertsQ4<'a> {
    /// The 4-bit experts in `sidecar`: None where it has no such section.
    pub fn read(sidecar: &'a Sidecar) -> Result<Option<ExpertsQ4<'a>>, String> {
        let Some((data, meta)) = sidecar.section(SECTION) else { return Ok(None) };
        let bad = |why: &str| format!("{}: {SECTION}: {why}", sidecar.path().display());
        if meta.get("block").and_then(|b| b.as_str()) != Some("q4_0") {
            return Err(bad("not q4_0 blocks"));
        }
        let num = |v: &serde_json::Value| v.as_u64().map(|n| n as usize);
        let mut records = Vec::new();
        for r in meta.get("records").and_then(|r| r.as_array()).ok_or_else(|| bad("no records"))? {
            let f: Vec<usize> = r.as_array().ok_or_else(|| bad("a record is not a list"))?.iter().map(num).collect::<Option<_>>().ok_or_else(|| bad("a record holds a non-number"))?;
            let [layer, expert, at, n, g, u, d] = f[..] else { return Err(bad("a record is not 7 numbers")) };
            if g + u + d != n || at.checked_add(n).is_none_or(|end| end > data.len()) {
                return Err(bad(&format!("record ({layer}, {expert}) does not fit its section")));
            }
            records.push(((layer, expert), [at, n, g, u, d]));
        }
        records.sort_unstable_by_key(|r| r.0);
        let base = sidecar.section_offset(SECTION).expect("the section just read");
        Ok(Some(ExpertsQ4 { data, base, records, d_ff: meta.get("d_ff").and_then(num).unwrap_or(0), d_model: meta.get("d_model").and_then(num).unwrap_or(0) }))
    }

    /// Expert `expert` of layer `layer` (its index among all the layers), or None.
    pub fn get(&self, layer: usize, expert: usize) -> Option<ExpertQ4<'a>> {
        let i = self.records.binary_search_by_key(&(layer, expert), |r| r.0).ok()?;
        let [at, n, g, u, d] = self.records[i].1;
        Some(ExpertQ4 { bytes: &self.data[at..at + n], file_offset: self.base + at as u64, gate: 0..g, up: g..g + u, down: g + u..g + u + d })
    }

    /// How many records the section holds.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_of_whole_steps_rounds_to_d_one_and_its_own_nibbles() {
        // -8..=7 and then 16 zeros: the largest magnitude is -8, so d = -8 / -8 = 1 and q = x + 8.
        let mut x = [0.0f32; 32];
        for (j, v) in x.iter_mut().enumerate().take(16) {
            *v = j as f32 - 8.0;
        }
        let b = quantize_block(&x);
        assert_eq!(f16::from_le_bytes([b[0], b[1]]).to_f32(), 1.0);
        for j in 0..16 {
            assert_eq!(b[2 + j] & 0x0f, j as u8, "weight {j} in byte {j}'s low nibble");
            assert_eq!(b[2 + j] >> 4, 8, "weight {} (0.0) in byte {j}'s high nibble is q = 8", 16 + j);
        }
        assert_eq!(dequant_block(&b), x);
    }

    #[test]
    fn weight_twenty_lands_in_byte_four_high_nibble_and_the_largest_keeps_its_sign() {
        let mut x = [0.0f32; 32];
        x[20] = 3.0; // the largest magnitude, positive: d = 3 / -8, so x[20] rounds to q = 0
        let b = quantize_block(&x);
        assert!(f16::from_le_bytes([b[0], b[1]]).to_f32() < 0.0, "d carries the sign of -max/8");
        assert_eq!(b[2 + 4] >> 4, 0, "weight 20 is byte 4's high nibble, at q = 0");
        assert_eq!(b[2 + 4] & 0x0f, 8, "weight 4 (0.0) is q = 8");
        let back = dequant_block(&b);
        assert!((back[20] - 3.0).abs() < 3.0 * 1e-3, "the largest weight comes back as itself: {}", back[20]);
    }

    #[test]
    fn every_weight_comes_back_within_half_a_step_and_an_all_zero_block_is_zero() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..500 {
            let mut x = [0.0f32; 32];
            for v in &mut x {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *v = ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * 0.07;
            }
            let b = quantize_block(&x);
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32().abs();
            for (a, z) in x.iter().zip(dequant_block(&b)) {
                // q - 8 spans -8..=7: the largest weight is -8 steps, so one of the other sign past
                // 7.5 steps clips to 7 (ggml's own asymmetry); every other weight is within half a
                // step. Plus the f16 rounding of d times the largest q (8).
                let clip = (a.abs() - 7.0 * d).max(0.0);
                let bound = if a.abs() > 7.5 * d { clip } else { d * 0.5 };
                assert!((a - z).abs() <= bound + 8.0 * d * 1e-3 + 1e-7, "{a} came back as {z} at d = {d}");
            }
        }
        assert_eq!(dequant_block(&quantize_block(&[0.0; 32])), [0.0; 32]);
    }

    /// One outlier that matters little, beside 31 small weights that matter a lot: plain rounding
    /// sets the step from the outlier and serves the small ones badly; the weighted search does not.
    #[test]
    fn where_importance_is_uneven_the_weighted_search_errs_less_than_plain_rounding() {
        let mut x = [0.0f32; 32];
        let mut w = [1.0f32; 32];
        x[0] = 1.0;
        w[0] = 0.01;
        for (j, v) in x.iter_mut().enumerate().skip(1) {
            *v = if j % 2 == 0 { 0.07 } else { -0.1 } + 0.001 * j as f32;
        }
        let (plain, weighted) = (quantize_block(&x), quantize_block_weighted(&x, &w));
        let (ep, ew) = (weighted_error(&x, &plain, &w), weighted_error(&x, &weighted, &w));
        assert!(ew < 0.5 * ep, "weighted error {ew} is not under half of plain rounding's {ep}");
    }

    /// Over random blocks and random importance the weighted search is never worse than plain
    /// rounding by its own measure, and what it writes is a Q4_0 block `dequant_block` reads.
    #[test]
    fn the_weighted_search_is_never_worse_than_plain_rounding() {
        let mut s = 0x51a7_c0de_0005_0001u64;
        let mut uni = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut better, n) = (0, 2000);
        for _ in 0..n {
            let (mut x, mut w) = ([0.0f32; 32], [0.0f32; 32]);
            for j in 0..32 {
                x[j] = ((uni() * 2.0 - 1.0) * 0.05) as f32;
                w[j] = (uni() * uni() * 4.0) as f32;
            }
            if uni() < 0.3 {
                x[(uni() * 32.0) as usize] *= 12.0;
            }
            let (plain, weighted) = (quantize_block(&x), quantize_block_weighted(&x, &w));
            let (ep, ew) = (weighted_error(&x, &plain, &w), weighted_error(&x, &weighted, &w));
            assert!(ew <= ep, "weighted {ew} is worse than plain {ep}");
            better += (ew < ep) as usize;
            assert!(dequant_block(&weighted).iter().all(|v| v.is_finite()));
        }
        assert!(better > n / 2, "the search beat plain rounding on only {better} of {n} blocks");
        assert_eq!(quantize_block_weighted(&[0.0; 32], &[1.0; 32]), quantize_block(&[0.0; 32]), "an all-zero block is plain rounding's");
    }

    #[test]
    fn warp_pack_writes_every_expert_as_an_aligned_record_that_reads_back() {
        let mut s = 7u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let (experts, d, d_ff) = (3, 64, 96);
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, true, true], experts, d, d_ff);
        assert_eq!(skip(&net), None);
        let dir = std::env::temp_dir().join(format!("lemur-q4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = crate::warp_pack::Fingerprint { bytes: file.len() as u64, hash: 42 };
        let mut w = crate::warp_pack::Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| fill(&net, &file, s)).unwrap();
        w.finish().unwrap();

        let side = Sidecar::open(&path, fp).unwrap();
        let q = ExpertsQ4::read(&side).unwrap().expect("the section is there");
        assert_eq!((q.len(), q.d_ff, q.d_model), (2 * experts, d_ff, d));
        assert!(q.get(0, 0).is_none(), "layer 0 is dense: no record");
        for (layer, m) in net.moe_layers_indexed() {
            for e in 0..experts {
                let r = q.get(layer, e).unwrap_or_else(|| panic!("record ({layer}, {e})"));
                assert_eq!(r.file_offset % 4096, 0, "record ({layer}, {e}) starts on a page of the file");
                assert_eq!((r.gate.len(), r.up.len(), r.down.len()), (matrix_bytes(d_ff, d), matrix_bytes(d_ff, d), matrix_bytes(d, d_ff)));
                // Each matrix is its source's rows, block by block, in order.
                for (part, x) in [r.gate.clone(), r.up.clone(), r.down.clone()].into_iter().zip(m.expert(e)) {
                    let mut want = Vec::new();
                    quantize_matrix(&x, &file, &mut want);
                    assert_eq!(&r.bytes[part], &want[..], "record ({layer}, {e})");
                }
            }
        }
        assert!(q.get(1, experts).is_none());
    }

    /// Matrix `part` of a record as f32 rows of `cols`.
    fn record_matrix(bytes: &[u8]) -> Vec<f32> {
        bytes.chunks_exact(BLOCK_BYTES).flat_map(dequant_block).collect()
    }

    /// `x`'s SwiGLU through f32 gate, up and down rows (`d_ff` x `d`, `d_ff` x `d`, `d` x `d_ff`).
    fn swiglu(g: &[f32], u: &[f32], dn: &[f32], x: &[f32], d_ff: usize) -> Vec<f32> {
        let dot = |w: &[f32], r: usize, v: &[f32]| w[r * v.len()..(r + 1) * v.len()].iter().zip(v).map(|(a, b)| (a * b) as f64).sum::<f64>();
        let act: Vec<f32> = (0..d_ff).map(|r| {
            let (a, b) = (dot(g, r, x), dot(u, r, x));
            (a / (1.0 + (-a).exp()) * b) as f32
        }).collect();
        (0..x.len()).map(|r| dot(dn, r, &act) as f32).collect()
    }

    /// `warp-pack --calib`: the experts the calibration text chose are rounded for the inputs it
    /// showed them, and on those inputs their output is nearer the source model's than plain
    /// rounding's; the meta says so, and counts the experts it never chose (rounded plain).
    #[test]
    fn a_calibrated_pack_rounds_the_experts_nearer_on_the_inputs_they_saw() {
        let mut s = 0x0a11_ce55_0005_0002u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let (experts, d, d_ff) = (4, 64, 96);
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, true, true], experts, d, d_ff);
        let tokens: Vec<u32> = (0..300).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let dir = std::env::temp_dir().join(format!("lemur-q4w-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fp = crate::warp_pack::Fingerprint { bytes: file.len() as u64, hash: 43 };
        let pack = |name: &str, calibrated: bool| {
            let path = dir.join(name);
            let mut w = crate::warp_pack::Writer::create(&path, fp).unwrap();
            if calibrated {
                w.section(SECTION, |s| crate::warp_pack::fill_alone(&net, &file, &tokens, collector(&net, &file, tokens.len()), s)).unwrap();
            } else {
                w.section(SECTION, |s| fill(&net, &file, s)).unwrap();
            }
            w.finish().unwrap();
            Sidecar::open(&path, fp).unwrap()
        };
        let (plain, weighted) = (pack("plain.warp", false), pack("weighted.warp", true));
        let meta = weighted.section(SECTION).unwrap().1.clone();
        assert_eq!(meta["rounding"], "weighted", "the meta names the rounding: {meta}");
        assert!(plain.section(SECTION).unwrap().1.get("rounding").is_none(), "a plain pack's meta is unchanged");
        let (qp, qw) = (ExpertsQ4::read(&plain).unwrap().unwrap(), ExpertsQ4::read(&weighted).unwrap().unwrap());

        // The rows each MoE layer's experts read, and which experts each chose.
        let mut rows: Vec<(usize, Vec<f32>, Vec<usize>)> = Vec::new();
        net.calibrate(&file, &tokens, 64, &mut |li: usize, seen: Seen<'_>| {
            if let Seen::Moe { m, h, score } = seen {
                rows.push((li, h.to_vec(), crate::qwen3::route(&mut score.to_vec(), m.used).iter().map(|c| c.0).collect()));
            }
        })
        .unwrap();
        let source = |x: &Mat| {
            let mut out = vec![0.0f32; x.rows * x.cols];
            for (r, o) in out.chunks_mut(x.cols).enumerate() {
                crate::quant::dequant(x.dtype, row(x, &file, r), o);
            }
            out
        };
        let (mut ep, mut ew, mut chosen) = (0.0f64, 0.0f64, std::collections::BTreeSet::new());
        let moe: std::collections::BTreeMap<usize, &Moe> = net.moe_layers_indexed().into_iter().collect();
        for (li, h, es) in &rows {
            for &e in es {
                chosen.insert((*li, e));
                let [g, u, dn] = moe[li].expert(e);
                let want = swiglu(&source(&g), &source(&u), &source(&dn), h, d_ff);
                for (q, err) in [(&qp, &mut ep), (&qw, &mut ew)] {
                    let r = q.get(*li, e).unwrap();
                    let got = swiglu(&record_matrix(&r.bytes[r.gate.clone()]), &record_matrix(&r.bytes[r.up.clone()]), &record_matrix(&r.bytes[r.down.clone()]), h, d_ff);
                    *err += got.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>();
                }
            }
        }
        assert!(ew < ep, "on the calibration rows the weighted experts err {ew}, plain {ep}");
        let all = 2 * experts;
        assert_eq!(meta["unseen"], all - chosen.len(), "the experts no row chose are counted");
        for (li, _) in net.moe_layers_indexed() {
            for e in 0..experts {
                let (a, b) = (qp.get(li, e).unwrap(), qw.get(li, e).unwrap());
                assert_eq!(a.bytes == b.bytes, !chosen.contains(&(li, e)), "expert ({li}, {e}) is rounded plain exactly when no row chose it");
            }
        }
    }

    #[test]
    fn a_dense_model_is_skipped_with_its_reason() {
        let mut s = 3u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            s >> 33
        };
        let (net, _) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, false], 2, 64, 96);
        assert_eq!(skip(&net).as_deref(), Some("a dense model has no experts"));
    }
}
