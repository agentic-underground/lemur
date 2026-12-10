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
//! **Record** — one a (layer, expert): its gate rows, then up, then down, each in the GGUF tensor's
//! row order; every record starts on a 4 KiB boundary of the file, so one copy moves one expert and
//! its pages can be pinned. The section's `meta` holds the index: `[layer, expert, offset (from the
//! section's start), bytes, gate bytes, up bytes, down bytes]` per record.

use crate::gguf::DType;
use crate::qwen3::{Mat, Moe, Qwen3};
use crate::warp_pack::{Section, Sidecar};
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

/// Write every MoE layer's experts to `s` as Q4_0 records, and return the section's meta.
pub fn fill(net: &Qwen3, file: &[u8], s: &mut Section) -> Result<serde_json::Value, String> {
    let mut index = Vec::new();
    let mut shape = None;
    for (layer, m) in net.moe_layers_indexed() {
        // A layer's experts are rounded in parallel and written in order, so the file does not
        // depend on the thread count.
        let records: Vec<(Vec<u8>, [usize; 3])> = (0..m.experts)
            .into_par_iter()
            .map(|e| {
                let mut out = Vec::new();
                let mut parts = [0usize; 3];
                for (i, x) in m.expert(e).iter().enumerate() {
                    let before = out.len();
                    quantize_matrix(x, file, &mut out);
                    parts[i] = out.len() - before;
                }
                (out, parts)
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
    Ok(serde_json::json!({ "block": "q4_0", "d_ff": d_ff, "d_model": d, "records": index }))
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
