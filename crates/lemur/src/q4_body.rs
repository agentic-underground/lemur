//! Level 10's 4-bit decode body for the 0.6B (docs/WARP_GEARBOX.md, level 10: bytes 468 → 248 MB a
//! token, decode only; the prompt is compute-bound and keeps its own matrices). The `.warp`
//! sidecar's `proj.q4h` section (G23's pack half, [`crate::q4h`]) owned with its map, so a decode
//! kernel reads every layer's rotated 4-bit rows for as long as the model lives. Each row is
//! `W[r] H` in Q4_0: the kernel turns its input with [`crate::q4h::hadamard`] first.
//!
//! The body is all or nothing: every matrix the pack covers (`q4h::matrices`: q, k, v, o, and a
//! dense layer's gate, up and down) must be in the section at the model's own shape, or the body is
//! refused by the first one that is not, so a decode never mixes 4-bit layers with layers it could
//! not find. The one exception is a matrix the pack kept at int8 by name (`warp-pack --int8`, the
//! section's `int8` list): no layer has it in 4 bits, and each reads the model's own rows.

use crate::q4h::{matrices, ProjQ4H, RotatedQ4, MATRICES, SECTION};
use crate::qwen3::Qwen3;
use crate::warp_pack::Sidecar;
use std::collections::HashMap;
use std::ops::Range;

/// A mapped sidecar and the index of its rotated 4-bit matrices, both owned.
pub struct Q4Body {
    side: Sidecar,
    /// (layer, matrix name) → the record within the section, and its rows and columns.
    index: HashMap<(usize, &'static str), (Range<usize>, usize, usize)>,
}

impl Q4Body {
    /// The 4-bit body of `side` for `net`: Ok(None) where the sidecar has no `proj.q4h` section; an
    /// error naming the first covered matrix of `net` it holds no record of, or holds at a shape
    /// other than the model's.
    pub fn new(side: Sidecar, net: &Qwen3) -> Result<Option<Q4Body>, String> {
        let mut index = HashMap::new();
        {
            let Some(p) = ProjQ4H::read(&side)? else { return Ok(None) };
            let at_of = side.section(SECTION).map(|(data, _)| data.as_ptr() as usize).ok_or_else(|| format!("{}: no {SECTION}", side.path().display()))?;
            for (li, l) in net.layers.iter().enumerate() {
                for (i, m) in matrices(l) {
                    let name = MATRICES[i];
                    if p.int8().contains(&name) {
                        continue;
                    }
                    let r = p.get(li, name).ok_or_else(|| format!("{}: {SECTION} has no {name} of layer {li}", side.path().display()))?;
                    if (r.rows, r.cols) != (m.rows, m.cols) {
                        return Err(format!("{}: {SECTION}: layer {li}'s {name} is {} x {}, the model's {} x {}", side.path().display(), r.rows, r.cols, m.rows, m.cols));
                    }
                    let at = r.bytes.as_ptr() as usize - at_of;
                    index.insert((li, name), (at..at + r.bytes.len(), r.rows, r.cols));
                }
            }
        }
        Ok(Some(Q4Body { side, index }))
    }

    /// Layer `layer`'s matrix `name` (one of `MATRICES`): its rotated Q4_0 rows. None for a matrix
    /// the body does not cover (a MoE layer's experts, a layer past the model's).
    pub fn matrix(&self, layer: usize, name: &str) -> Option<RotatedQ4<'_>> {
        let name = MATRICES.into_iter().find(|n| *n == name)?;
        let (r, rows, cols) = self.index.get(&(layer, name))?;
        let (data, _) = self.side.section(SECTION)?;
        Some(RotatedQ4 { bytes: data.get(r.clone())?, rows: *rows, cols: *cols })
    }

    /// The bytes of every matrix the body holds: what a decode token reads of them.
    pub fn bytes(&self) -> usize {
        self.index.values().map(|(r, _, _)| r.len()).sum()
    }

    /// How many matrices the body holds.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3::Ffn;
    use crate::warp_pack::{Fingerprint, Writer};

    fn xorshift(mut s: u64) -> impl FnMut() -> u64 {
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// `net`'s rotated 4-bit matrices packed into a sidecar of their own under `tag`, opened.
    fn packed(net: &Qwen3, file: &[u8], tag: &str) -> Sidecar {
        let dir = std::env::temp_dir().join(format!("lemur-q4body-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = Fingerprint { bytes: file.len() as u64, hash: 10 };
        let mut w = Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| crate::q4h::fill(net, file, s)).unwrap();
        w.finish().unwrap();
        let side = Sidecar::open(&path, fp).unwrap();
        // The map outlives the file's name.
        let _ = std::fs::remove_dir_all(&dir);
        side
    }

    /// A tiny dense model: the body holds all seven matrices of every layer, each the very record
    /// the pack wrote (its bytes, rows and columns, read again through `ProjQ4H`), at the model's
    /// shape; nothing it does not cover; and its bytes are the records' sum.
    #[test]
    fn the_body_holds_every_layers_seven_rotated_matrices_as_the_pack_wrote_them() {
        let mut rnd = xorshift(0x0010_b0d7_0000_0001);
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, false], 2, 128, 256);
        assert_eq!(crate::q4h::skip(&net), None);
        let body = Q4Body::new(packed(&net, &file, "all"), &net).unwrap().expect("the section is there");
        let again = packed(&net, &file, "again");
        let p = ProjQ4H::read(&again).unwrap().unwrap();
        assert_eq!(body.len(), 2 * MATRICES.len());
        let mut sum = 0;
        for (li, l) in net.layers.iter().enumerate() {
            assert!(matches!(l.ffn, Ffn::Dense { .. }));
            for (i, m) in matrices(l) {
                let got = body.matrix(li, MATRICES[i]).unwrap_or_else(|| panic!("layer {li} {}", MATRICES[i]));
                let want = p.get(li, MATRICES[i]).unwrap();
                assert_eq!((got.rows, got.cols), (m.rows, m.cols), "layer {li} {}: the model's shape", MATRICES[i]);
                assert!(got.bytes == want.bytes, "layer {li} {}: the record's bytes", MATRICES[i]);
                sum += got.bytes.len();
            }
        }
        assert_eq!(body.bytes(), sum);
        assert!(body.matrix(0, "router").is_none() && body.matrix(2, "q").is_none(), "nothing it does not cover");
    }

    /// The body is all or nothing: a sidecar packed from a one-layer model has no matrices for a
    /// second layer, and one packed with another FFN width holds the FFN at another shape; each is
    /// refused naming the first matrix that is missing or misshapen. A sidecar without the section
    /// is no body at all, not an error.
    #[test]
    fn a_body_missing_a_matrix_or_holding_one_at_another_shape_is_refused_by_name() {
        let mut rnd = xorshift(0x0010_b0d7_0000_0002);
        let (one, file1) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false], 2, 128, 256);
        let (two, _) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, false], 2, 128, 256);
        let e = Q4Body::new(packed(&one, &file1, "one"), &two).err().expect("layer 1 is missing");
        assert!(e.contains("proj.q4h has no q of layer 1"), "{e}");
        let (wide, filew) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, false], 2, 128, 384);
        let e = Q4Body::new(packed(&wide, &filew, "wide"), &two).err().expect("the FFN is another shape");
        assert!(e.contains("layer 0's gate is 384 x 128, the model's 256 x 128"), "{e}");
        let dir = std::env::temp_dir().join(format!("lemur-q4body-none-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = Fingerprint { bytes: 1, hash: 11 };
        let mut w = Writer::create(&path, fp).unwrap();
        w.section("act.clip", |s| {
            s.write(&[0u8; 4])?;
            Ok(serde_json::json!({}))
        })
        .unwrap();
        w.finish().unwrap();
        let side = Sidecar::open(&path, fp).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(Q4Body::new(side, &two).unwrap().is_none(), "no proj.q4h section is no body");
    }
}
