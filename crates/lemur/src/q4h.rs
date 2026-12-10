//! G23's pack half (docs/WARP_GEARBOX.md, W4A4 + Hadamard: 4-bit projections at level 8, the 0.6B's
//! 4-bit decode body at level 10): every layer's attention projections (q, k, v, o) and a dense
//! layer's FFN (gate, up, down), each row turned by a normalised Walsh-Hadamard transform in blocks
//! of `HAD` columns and then rounded to ggml's Q4_0 (`q4::quantize_block`). The rotation spreads an
//! outlier column across its block before rounding, so one large weight no longer sets the step for
//! its 31 neighbours (QuaRot, arXiv 2404.00456). A block's transform is symmetric and its own
//! inverse, so `W x = (W H)(H x)`: the kernel that reads these rows turns its input with `hadamard`
//! first. `lemur warp-pack` writes them to the sidecar; `ProjQ4H::read` gives them back.

use crate::gguf::DType;
use crate::q4::{matrix_bytes, quantize_block};
use crate::qwen3::{Ffn, Mat, Qwen3};
use crate::warp_pack::{Section, Sidecar};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// The sidecar section's name.
pub const SECTION: &str = "proj.q4h";

/// Columns a Hadamard block spans.
pub const HAD: usize = 128;

/// The matrices packed, by their index in a record.
pub const MATRICES: [&str; 7] = ["q", "k", "v", "o", "gate", "up", "down"];

/// Records start on this boundary of the section.
const RECORD_ALIGN: u64 = 64;

/// Turn `x` in place by the normalised Walsh-Hadamard transform, block by block of `HAD`: orthonormal,
/// symmetric, and its own inverse. `x.len()` must be a multiple of `HAD`.
pub fn hadamard(x: &mut [f32]) {
    assert_eq!(x.len() % HAD, 0, "hadamard: {} is not a multiple of {HAD}", x.len());
    let scale = 1.0 / (HAD as f32).sqrt();
    for b in x.chunks_exact_mut(HAD) {
        let mut h = 1;
        while h < HAD {
            for i in (0..HAD).step_by(2 * h) {
                for j in i..i + h {
                    let (a, c) = (b[j], b[j + h]);
                    b[j] = a + c;
                    b[j + h] = a - c;
                }
            }
            h *= 2;
        }
        for v in b.iter_mut() {
            *v *= scale;
        }
    }
}

/// A layer's matrices this pack covers, with their index in `MATRICES`.
fn matrices(l: &crate::qwen3::Layer) -> Vec<(usize, Mat)> {
    let mut m = vec![(0, l.q), (1, l.k), (2, l.v), (3, l.o)];
    if let Ffn::Dense { gate, up, down } = &l.ffn {
        m.extend([(4, *gate), (5, *up), (6, *down)]);
    }
    m
}

/// Why `net` gets no rotated 4-bit projections, or None.
pub fn skip(net: &Qwen3) -> Option<String> {
    for (li, l) in net.layers.iter().enumerate() {
        for (i, m) in matrices(l) {
            if m.cols % HAD != 0 {
                return Some(format!("layer {li}'s {} is {} wide, not a multiple of {HAD}", MATRICES[i], m.cols));
            }
            if !matches!(m.dtype, DType::Q8_0 | DType::F16 | DType::BF16 | DType::F32) {
                return Some(format!("layer {li}'s {} is {:?}, which this pack does not read", MATRICES[i], m.dtype));
            }
        }
    }
    None
}

/// Matrix `m`'s rows, each turned by `hadamard` and rounded to Q4_0.
pub(crate) fn rotate_and_round(m: &Mat, file: &[u8]) -> Vec<u8> {
    let (be, bb) = m.dtype.block();
    let row_bytes = m.cols / be * bb;
    let rows: Vec<Vec<u8>> = (0..m.rows)
        .into_par_iter()
        .map(|r| {
            let mut f = vec![0.0f32; m.cols];
            crate::quant::dequant(m.dtype, &file[m.offset + r * row_bytes..m.offset + (r + 1) * row_bytes], &mut f);
            hadamard(&mut f);
            f.chunks_exact(32).flat_map(|b| quantize_block(b.try_into().unwrap())).collect()
        })
        .collect();
    rows.concat()
}

/// Write every layer's covered matrices to `s`, rotated and rounded, a record each on a 64-byte
/// boundary of the section. Meta: `{block: "q4_0", hadamard, matrices, records: [[layer, matrix,
/// offset, rows, cols]...]}`, a matrix by its index in `matrices`.
pub fn fill(net: &Qwen3, file: &[u8], s: &mut Section) -> Result<serde_json::Value, String> {
    let mut records = Vec::new();
    for (li, l) in net.layers.iter().enumerate() {
        for (i, m) in matrices(l) {
            let bytes = rotate_and_round(&m, file);
            s.align(RECORD_ALIGN)?;
            let at = s.position();
            s.write(&bytes)?;
            records.push(serde_json::json!([li, i, at, m.rows, m.cols]));
        }
    }
    Ok(serde_json::json!({ "block": "q4_0", "hadamard": HAD, "matrices": MATRICES, "records": records }))
}

/// One rotated 4-bit matrix: `rows` rows of `cols` weights in Q4_0, each row `W[r] H`.
pub struct RotatedQ4<'a> {
    pub bytes: &'a [u8],
    pub rows: usize,
    pub cols: usize,
}

/// The rotated 4-bit matrices a sidecar holds.
pub struct ProjQ4H<'a> {
    records: BTreeMap<(usize, &'static str), RotatedQ4<'a>>,
}

impl<'a> ProjQ4H<'a> {
    /// The matrices in `sidecar`: None where it has no such section.
    pub fn read(sidecar: &'a Sidecar) -> Result<Option<ProjQ4H<'a>>, String> {
        let Some((data, meta)) = sidecar.section(SECTION) else { return Ok(None) };
        let bad = |why: &str| format!("{}: {SECTION}: {why}", sidecar.path().display());
        if meta.get("block").and_then(|b| b.as_str()) != Some("q4_0") || meta.get("hadamard").and_then(|h| h.as_u64()) != Some(HAD as u64) {
            return Err(bad(&format!("not q4_0 blocks turned in Hadamard blocks of {HAD}")));
        }
        let names: Vec<&'static str> = meta
            .get("matrices")
            .and_then(|m| m.as_array())
            .ok_or_else(|| bad("no matrix names"))?
            .iter()
            .map(|v| MATRICES.into_iter().find(|n| Some(*n) == v.as_str()))
            .collect::<Option<_>>()
            .ok_or_else(|| bad("a matrix this lemur does not know"))?;
        let num = |v: &serde_json::Value| v.as_u64().map(|n| n as usize);
        let mut records = BTreeMap::new();
        for r in meta.get("records").and_then(|r| r.as_array()).ok_or_else(|| bad("no records"))? {
            let f: Vec<usize> = r.as_array().ok_or_else(|| bad("a record is not a list"))?.iter().map(num).collect::<Option<_>>().ok_or_else(|| bad("a record holds a non-number"))?;
            let [layer, m, at, rows, cols] = f[..] else { return Err(bad("a record is not 5 numbers")) };
            let name = *names.get(m).ok_or_else(|| bad(&format!("layer {layer}: matrix {m} is not listed")))?;
            if cols % HAD != 0 {
                return Err(bad(&format!("layer {layer}'s {name} is {cols} wide")));
            }
            let bytes = at.checked_add(matrix_bytes(rows, cols)).and_then(|end| data.get(at..end)).ok_or_else(|| bad(&format!("layer {layer}'s {name} does not fit its section")))?;
            records.insert((layer, name), RotatedQ4 { bytes, rows, cols });
        }
        Ok(Some(ProjQ4H { records }))
    }

    /// Layer `layer`'s matrix `name` (one of `MATRICES`), or None.
    pub fn get(&self, layer: usize, name: &str) -> Option<&RotatedQ4<'a>> {
        let name = MATRICES.into_iter().find(|n| *n == name)?;
        self.records.get(&(layer, name))
    }

    /// How many matrices the section holds.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

/// G23's activations: `x` (already turned by `hadamard`) rounded to int4, a scale `amax / 7` a block of
/// 32, each value its nearest step (ties to even) clamped to [-8, 7]. The card's `quant_q4h` rounds
/// to these bits.
pub fn round_act(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let (mut q, mut d) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len() / 32));
    for b in x.chunks_exact(32) {
        let amax = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let s = amax / 7.0;
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        q.extend(b.iter().map(|v| ((v * inv).round_ties_even() as i32).clamp(-8, 7) as i8));
        d.push(s);
    }
    (q, d)
}

/// Signed 4-bit values two a byte in `mma`'s order: value 2j in the low nibble of byte j, 2j + 1 in
/// the high one, each in two's complement.
pub fn pack_s4(q: &[i8]) -> Vec<u8> {
    q.chunks_exact(2).map(|p| (p[0] as u8 & 15) | ((p[1] as u8 & 15) << 4)).collect()
}

/// A rotated matrix as the card's `q4h_mma_gemm` and `q4h_matvec` read it: every row's weights as signed 4-bit values
/// in `pack_s4`'s order (Q4_0's `q - 8`), rows one after another, then every block's f16 scale in
/// the same order.
pub fn card_rows(m: &RotatedQ4) -> Vec<u8> {
    let nblk = m.rows * m.cols / 32;
    let mut out = Vec::with_capacity(nblk * 18);
    let mut scales = Vec::with_capacity(nblk * 2);
    for b in m.bytes.chunks_exact(crate::q4::BLOCK_BYTES) {
        scales.extend_from_slice(&b[..2]);
        // Q4_0 holds value j in the low nibble of byte j and 16 + j in the high one, offset by 8.
        let q: Vec<i8> = (0..32).map(|j| if j < 16 { (b[2 + j] & 15) as i8 - 8 } else { (b[2 + j - 16] >> 4) as i8 - 8 }).collect();
        out.extend(pack_s4(&q));
    }
    out.extend(scales);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q4::dequant_block;

    fn xorshift(mut s: u64) -> impl FnMut() -> u64 {
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    fn uniform(rnd: &mut impl FnMut() -> u64) -> f32 {
        ((rnd() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// `y = A x` for Q4_0 rows `a` of `cols`.
    fn q4_matvec(a: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        let rb = cols / 32 * 18;
        (0..rows).map(|r| a[r * rb..(r + 1) * rb].chunks_exact(18).zip(x.chunks_exact(32)).map(|(b, xs)| dequant_block(b).iter().zip(xs).map(|(w, x)| w * x).sum::<f32>()).sum()).collect()
    }

    /// The transform keeps a vector's length, is its own inverse, and turns a unit spike into a flat
    /// block of 1/sqrt(HAD).
    #[test]
    fn the_hadamard_transform_is_orthonormal_and_its_own_inverse() {
        let mut rnd = xorshift(0x0023_4ada_0001);
        let x: Vec<f32> = (0..2 * HAD).map(|_| uniform(&mut rnd)).collect();
        let mut y = x.clone();
        hadamard(&mut y);
        let n = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
        assert!((n(&y) / n(&x) - 1.0).abs() < 1e-5, "length kept");
        assert!(y.iter().zip(&x).any(|(a, b)| (a - b).abs() > 1e-3), "it moved");
        hadamard(&mut y);
        assert!(y.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-5), "twice is the identity");
        let mut spike = vec![0.0f32; HAD];
        spike[37] = 1.0;
        hadamard(&mut spike);
        assert!(spike.iter().all(|v| (v.abs() - 1.0 / (HAD as f32).sqrt()).abs() < 1e-6), "a spike spreads flat");
    }

    /// A tiny dense model whose weights carry an outlier column every 64: the pack writes all seven
    /// matrices of every layer; each, applied to an input turned by `hadamard`, gives the source
    /// matrix's product; and its error is under half that of rounding the same rows to Q4_0 unturned.
    #[test]
    fn rotated_rows_rounded_to_4_bits_give_the_product_nearer_than_unrotated_ones() {
        let mut rnd = xorshift(0x0023_4ada_ca1b_0005);
        let (net, mut file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, false], 2, 128, 256);
        assert_eq!(skip(&net), None);
        // Every 64th column is an outlier: its weight 127 steps, every other weight of the row a
        // sixteenth of what it was (8 steps at most).
        for l in &net.layers {
            for (_, m) in matrices(l) {
                for blk in 0..m.rows * m.cols / 32 {
                    let q = &mut file[m.offset + blk * 34 + 2..m.offset + blk * 34 + 34];
                    for v in q.iter_mut() {
                        *v = ((*v as i8) / 16) as u8;
                    }
                    if blk % 2 == 0 {
                        q[0] = 127;
                    }
                }
            }
        }
        let dir = std::env::temp_dir().join(format!("lemur-q4h-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = crate::warp_pack::Fingerprint { bytes: file.len() as u64, hash: 23 };
        let mut w = crate::warp_pack::Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| fill(&net, &file, s)).unwrap();
        w.finish().unwrap();
        let side = Sidecar::open(&path, fp).unwrap();
        let p = ProjQ4H::read(&side).unwrap().expect("the section is there");
        assert_eq!(p.len(), 2 * MATRICES.len());
        for (li, l) in net.layers.iter().enumerate() {
            for (i, m) in matrices(l) {
                let r = p.get(li, MATRICES[i]).unwrap_or_else(|| panic!("layer {li} {}", MATRICES[i]));
                assert_eq!((r.rows, r.cols, r.bytes.as_ptr() as usize % RECORD_ALIGN as usize), (m.rows, m.cols, 0));
                let x: Vec<f32> = (0..m.cols).map(|_| uniform(&mut rnd)).collect();
                let (be, bb) = m.dtype.block();
                let rb = m.cols / be * bb;
                let mut src = vec![0.0f32; m.cols];
                let mut plain = Vec::new();
                let want: Vec<f32> = (0..m.rows)
                    .map(|row| {
                        crate::quant::dequant(m.dtype, &file[m.offset + row * rb..m.offset + (row + 1) * rb], &mut src);
                        plain.extend(src.chunks_exact(32).flat_map(|b| quantize_block(b.try_into().unwrap())));
                        src.iter().zip(&x).map(|(w, x)| w * x).sum()
                    })
                    .collect();
                let mut hx = x.clone();
                hadamard(&mut hx);
                let err = |y: Vec<f32>| y.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
                let (turned, unturned) = (err(q4_matvec(r.bytes, m.rows, m.cols, &hx)), err(q4_matvec(&plain, m.rows, m.cols, &x)));
                let scale = want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
                // Measured on this model: turned 0.03-0.20 of the product, unturned 0.10-0.60.
                assert!(turned < 0.5 * unturned, "layer {li} {}: turned {turned:.4} against unturned {unturned:.4}", MATRICES[i]);
                assert!(turned < 0.3 * scale, "layer {li} {}: turned {turned:.4} of a product {scale:.4}", MATRICES[i]);
            }
        }
        drop(side);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
