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
pub(crate) fn matrices(l: &crate::qwen3::Layer) -> Vec<(usize, Mat)> {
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
    fill_keeping(net, file, &[], s)
}

/// `fill`, leaving out every matrix named in `int8` (`warp-pack --int8`): the section holds no
/// record of it, and its meta lists it under `int8`, so a run reads that matrix as the model's own
/// int8 rows. A name not in `MATRICES` is refused.
pub fn fill_keeping(net: &Qwen3, file: &[u8], int8: &[String], s: &mut Section) -> Result<serde_json::Value, String> {
    if let Some(bad) = int8.iter().find(|n| !MATRICES.contains(&n.as_str())) {
        return Err(format!("--int8 {bad}: not a projection (the projections: {})", MATRICES.join(", ")));
    }
    let kept: Vec<&str> = MATRICES.into_iter().filter(|n| int8.iter().any(|k| k == n)).collect();
    let mut records = Vec::new();
    for (li, l) in net.layers.iter().enumerate() {
        for (i, m) in matrices(l) {
            if kept.contains(&MATRICES[i]) {
                continue;
            }
            let bytes = rotate_and_round(&m, file);
            s.align(RECORD_ALIGN)?;
            let at = s.position();
            s.write(&bytes)?;
            records.push(serde_json::json!([li, i, at, m.rows, m.cols]));
        }
    }
    Ok(serde_json::json!({ "block": "q4_0", "hadamard": HAD, "matrices": MATRICES, "int8": kept, "records": records }))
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
    int8: Vec<&'static str>,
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
        // A section packed before `int8` existed has no such list: it kept nothing.
        let int8: Vec<&'static str> = match meta.get("int8") {
            None => Vec::new(),
            Some(v) => v
                .as_array()
                .ok_or_else(|| bad("int8 is not a list"))?
                .iter()
                .map(|v| MATRICES.into_iter().find(|n| Some(*n) == v.as_str()))
                .collect::<Option<_>>()
                .ok_or_else(|| bad("int8 names a matrix this lemur does not know"))?,
        };
        if let Some(((layer, name), _)) = records.iter().find(|((_, n), _)| int8.contains(n)) {
            return Err(bad(&format!("layer {layer}'s {name} is listed as int8 yet packed")));
        }
        Ok(Some(ProjQ4H { records, int8 }))
    }

    /// Layer `layer`'s matrix `name` (one of `MATRICES`), or None.
    pub fn get(&self, layer: usize, name: &str) -> Option<&RotatedQ4<'a>> {
        let name = MATRICES.into_iter().find(|n| *n == name)?;
        self.records.get(&(layer, name))
    }

    /// The matrices the pack kept at int8 (`fill_keeping`), in `MATRICES` order: none of any layer
    /// is in the section.
    pub fn int8(&self) -> &[&'static str] {
        &self.int8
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

/// The experts' sidecar section (G23 at level 10): every MoE layer's experts' gate and up, each row
/// turned by `hadamard` and rounded to Q4_0 as `rotate_and_round` does the projections. Down stays
/// int8: its 4-bit GEMM measured 1.27x the int8 one with its rounding, under G23's 1.4x bar.
pub const EXPERT_SECTION: &str = "expert.q4h";

/// An expert's matrices the experts' section holds, by their index in a record.
pub const EXPERT_MATRICES: [&str; 2] = ["gate", "up"];

/// Why `net` gets no rotated 4-bit experts, or None.
pub fn expert_skip(net: &Qwen3) -> Option<String> {
    let mut any = false;
    for (li, l) in net.layers.iter().enumerate() {
        let Ffn::Moe(m) = &l.ffn else { continue };
        any = true;
        for (name, s) in [("gate", m.gate), ("up", m.up)] {
            if s.cols % HAD != 0 {
                return Some(format!("layer {li}'s experts' {name} is {} wide, not a multiple of {HAD}", s.cols));
            }
            if !matches!(s.dtype, DType::Q8_0 | DType::F16 | DType::BF16 | DType::F32) {
                return Some(format!("layer {li}'s experts' {name} is {:?}, which this pack does not read", s.dtype));
            }
        }
    }
    (!any).then(|| "the model has no experts".to_string())
}

/// Write every MoE layer's experts' gate and up to `s`, rotated and rounded, a record each on a
/// 64-byte boundary. Meta: `{block: "q4_0", hadamard, matrices, records: [[layer, expert, matrix,
/// offset, rows, cols]...]}`, a matrix by its index in `matrices`.
pub fn expert_fill(net: &Qwen3, file: &[u8], s: &mut Section) -> Result<serde_json::Value, String> {
    let mut records = Vec::new();
    for (li, l) in net.layers.iter().enumerate() {
        let Ffn::Moe(m) = &l.ffn else { continue };
        for ex in 0..m.experts {
            let [gate, up, _] = m.expert(ex);
            for (j, mat) in [gate, up].iter().enumerate() {
                let bytes = rotate_and_round(mat, file);
                s.align(RECORD_ALIGN)?;
                let at = s.position();
                s.write(&bytes)?;
                records.push(serde_json::json!([li, ex, j, at, mat.rows, mat.cols]));
            }
        }
    }
    Ok(serde_json::json!({ "block": "q4_0", "hadamard": HAD, "matrices": EXPERT_MATRICES, "records": records }))
}

/// The rotated 4-bit expert matrices a sidecar holds.
pub struct ExpertsQ4H<'a> {
    records: BTreeMap<(usize, usize, usize), RotatedQ4<'a>>,
}

impl<'a> ExpertsQ4H<'a> {
    /// The experts' matrices in `sidecar`: None where it has no such section.
    pub fn read(sidecar: &'a Sidecar) -> Result<Option<ExpertsQ4H<'a>>, String> {
        let Some((data, meta)) = sidecar.section(EXPERT_SECTION) else { return Ok(None) };
        let bad = |why: &str| format!("{}: {EXPERT_SECTION}: {why}", sidecar.path().display());
        if meta.get("block").and_then(|b| b.as_str()) != Some("q4_0") || meta.get("hadamard").and_then(|h| h.as_u64()) != Some(HAD as u64) {
            return Err(bad(&format!("not q4_0 blocks turned in Hadamard blocks of {HAD}")));
        }
        let names: Vec<serde_json::Value> = meta.get("matrices").and_then(|m| m.as_array()).cloned().ok_or_else(|| bad("no matrix names"))?;
        if names.iter().map(|v| v.as_str()).ne(EXPERT_MATRICES.iter().map(|n| Some(*n))) {
            return Err(bad(&format!("matrices are not {EXPERT_MATRICES:?}")));
        }
        let num = |v: &serde_json::Value| v.as_u64().map(|n| n as usize);
        let mut records = BTreeMap::new();
        for r in meta.get("records").and_then(|r| r.as_array()).ok_or_else(|| bad("no records"))? {
            let f: Vec<usize> = r.as_array().ok_or_else(|| bad("a record is not a list"))?.iter().map(num).collect::<Option<_>>().ok_or_else(|| bad("a record holds a non-number"))?;
            let [layer, expert, m, at, rows, cols] = f[..] else { return Err(bad("a record is not 6 numbers")) };
            if m >= EXPERT_MATRICES.len() || cols % HAD != 0 {
                return Err(bad(&format!("layer {layer} expert {expert}: matrix {m}, {cols} wide")));
            }
            let bytes = at.checked_add(matrix_bytes(rows, cols)).and_then(|end| data.get(at..end)).ok_or_else(|| bad(&format!("layer {layer} expert {expert} does not fit its section")))?;
            records.insert((layer, expert, m), RotatedQ4 { bytes, rows, cols });
        }
        Ok(Some(ExpertsQ4H { records }))
    }

    /// Layer `layer`'s expert `expert`'s gate (`matrix` 0) or up (1), or None.
    pub fn get(&self, layer: usize, expert: usize, matrix: usize) -> Option<&RotatedQ4<'a>> {
        self.records.get(&(layer, expert, matrix))
    }

    /// How many matrices the section holds.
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

    /// The experts' section holds every MoE layer's every expert's gate and up as `rotate_and_round`
    /// rounds that expert's own rows, and nothing for a dense layer; a dense model gets no section.
    #[test]
    fn the_experts_section_holds_each_experts_gate_and_up_rotated_and_rounded() {
        use crate::warp_pack::{Fingerprint, Sidecar, Writer};
        let mut rnd = xorshift(0x0023_4ada_e4e4_0010);
        let (dense, _) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, false], 2, 128, 256);
        assert!(expert_skip(&dense).is_some(), "a dense model has no experts to pack");
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[true, false, true], 4, 128, 256);
        assert_eq!(expert_skip(&net), None, "a MoE model 128 wide packs");
        let dir = std::env::temp_dir().join(format!("lemur-eq4h-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = Fingerprint { bytes: file.len() as u64, hash: 10 };
        let mut w = Writer::create(&path, fp).unwrap();
        w.section(EXPERT_SECTION, |s| expert_fill(&net, &file, s)).unwrap();
        w.finish().unwrap();
        let side = Sidecar::open(&path, fp).unwrap();
        let e = ExpertsQ4H::read(&side).unwrap().expect("the section is there");
        let mut want = 0;
        for (li, l) in net.layers.iter().enumerate() {
            let Ffn::Moe(m) = &l.ffn else {
                assert!(e.get(li, 0, 0).is_none(), "layer {li} is dense and has no experts' record");
                continue;
            };
            for ex in 0..m.experts {
                let [g, u, _] = m.expert(ex);
                for (j, mat) in [g, u].iter().enumerate() {
                    let r = e.get(li, ex, j).unwrap_or_else(|| panic!("layer {li} expert {ex}: no {}", EXPERT_MATRICES[j]));
                    assert_eq!((r.rows, r.cols), (mat.rows, mat.cols), "layer {li} expert {ex} {}: shape", EXPERT_MATRICES[j]);
                    assert!(r.bytes == rotate_and_round(mat, &file), "layer {li} expert {ex} {}: other bytes", EXPERT_MATRICES[j]);
                    want += 1;
                }
            }
        }
        assert_eq!(e.len(), want, "a record for every expert's gate and up, and no more");
        std::fs::remove_dir_all(&dir).unwrap();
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

    /// `warp-pack --int8 v,up`: the section holds no v or up of any layer and lists them under
    /// `int8`, every other matrix as `fill` rounds it; the 4-bit body takes such a section, those two
    /// left to the model's own int8 rows; and a name that is not a projection is refused by name.
    #[test]
    fn matrices_kept_at_int8_are_left_out_of_the_section_and_listed_in_its_meta() {
        let mut rnd = xorshift(0x0023_4ada_ca1b_0008);
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, false], 2, 128, 256);
        let dir = std::env::temp_dir().join(format!("lemur-q4h-int8-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fp = crate::warp_pack::Fingerprint { bytes: file.len() as u64, hash: 24 };
        let keep = ["v".to_string(), "up".to_string()];
        let path = dir.join("kept.warp");
        let mut w = crate::warp_pack::Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| fill_keeping(&net, &file, &keep, s)).unwrap();
        w.finish().unwrap();
        let side = Sidecar::open(&path, fp).unwrap();
        {
            let p = ProjQ4H::read(&side).unwrap().expect("the section is there");
            assert_eq!(p.int8(), ["v", "up"]);
            assert_eq!(p.len(), 2 * (MATRICES.len() - 2));
            for (li, l) in net.layers.iter().enumerate() {
                for (i, m) in matrices(l) {
                    let name = MATRICES[i];
                    match p.get(li, name) {
                        None => assert!(keep.iter().any(|k| k == name), "layer {li}'s {name} is missing, not kept"),
                        Some(r) => {
                            assert!(!keep.iter().any(|k| k == name), "layer {li}'s {name} was kept at int8 yet packed");
                            assert_eq!(r.bytes, &rotate_and_round(&m, &file)[..], "layer {li}'s {name}");
                        }
                    }
                }
            }
        }
        let body = crate::q4_body::Q4Body::new(side, &net).unwrap().expect("the body takes a section with matrices kept at int8");
        assert!(body.matrix(0, "v").is_none() && body.matrix(1, "up").is_none());
        assert!(body.matrix(0, "q").is_some() && body.matrix(1, "down").is_some());
        let mut w = crate::warp_pack::Writer::create(&dir.join("bad.warp"), fp).unwrap();
        let e = w.section(SECTION, |s| fill_keeping(&net, &file, &["vv".to_string()], s)).unwrap_err();
        w.abandon();
        assert!(e.contains("--int8 vv") && e.contains("gate"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
