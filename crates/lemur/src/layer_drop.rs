//! G24's dropped layer (docs/WARP_GEARBOX.md, level 10, "one calibrated layer dropped"): the layer
//! that changes its input least over a calibration text is the one to skip. A layer's score is
//! ShortGPT's block influence: the mean over rows of 1 - cos(the residual it reads, the residual it
//! writes). `warp-pack --calib FILE` writes every layer's score and the lowest-scoring layer to the
//! sidecar; `LayerDrop::read` gives them back.

use crate::qwen3::{Qwen3, Seen};
use crate::warp_pack::{Collect, Inputs, Section, Sidecar};

/// The sidecar section's name.
pub const SECTION: &str = "layer.drop";

/// Why `net` gets no layer to drop, or None.
pub fn skip(net: &Qwen3, inputs: &Inputs) -> Option<String> {
    if net.layers.len() < 2 {
        return Some("a model of one layer has none to spare".into());
    }
    match inputs.calib {
        Some(t) if !t.is_empty() => None,
        _ => Some("no calibration text (--calib FILE)".into()),
    }
}

/// 1 - cos(a, b); 0 where either is all zeros.
fn influence(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64, y as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa == 0.0 || bb == 0.0 {
        return 0.0;
    }
    1.0 - ab / (aa.sqrt() * bb.sqrt())
}

/// The layer of least influence; ties to the lower index.
fn least(scores: &[f64]) -> usize {
    (0..scores.len()).min_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(a.cmp(&b))).unwrap_or(0)
}

/// Score every layer on `tokens` and write the scores, one little-endian f32 per layer in order.
/// Meta: `{tokens, layers, drop}`, `drop` the layer of least influence.
pub fn fill(net: &Qwen3, file: &[u8], tokens: &[u32], s: &mut Section) -> Result<serde_json::Value, String> {
    crate::warp_pack::fill_alone(net, file, tokens, collector(net, file, tokens.len()), s)
}

/// [`fill`]'s state while the calibration text is read.
pub(crate) fn collector<'m>(net: &'m Qwen3, _file: &'m [u8], tokens: usize) -> Box<dyn Collect + 'm> {
    Box::new(Scores { d: net.cfg.d_model, tokens, sum: vec![0f64; net.layers.len()], rows: 0, input: Vec::new() })
}

struct Scores {
    d: usize,
    tokens: usize,
    sum: Vec<f64>,
    rows: usize,
    input: Vec<f32>,
}

impl Collect for Scores {
    fn see(&mut self, li: usize, seen: Seen<'_>) {
        match seen {
            Seen::Input(x) => self.input = x.to_vec(),
            Seen::Output(x) => {
                for (a, b) in self.input.chunks_exact(self.d).zip(x.chunks_exact(self.d)) {
                    self.sum[li] += influence(a, b);
                }
                if li == 0 {
                    self.rows += x.len() / self.d;
                }
            }
            _ => {}
        }
    }

    fn write(self: Box<Self>, s: &mut Section) -> Result<serde_json::Value, String> {
        let scores: Vec<f64> = self.sum.iter().map(|s| s / self.rows.max(1) as f64).collect();
        s.write(&scores.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(serde_json::json!({ "tokens": self.tokens, "layers": scores.len(), "drop": least(&scores) }))
    }
}

/// A sidecar's layer scores and the layer to drop.
pub struct LayerDrop {
    pub tokens: usize,
    /// Each layer's block influence, in order.
    pub scores: Vec<f32>,
    /// The layer of least influence.
    pub drop: usize,
}

impl LayerDrop {
    /// The scores in `sidecar`: None where it has no such section.
    pub fn read(sidecar: &Sidecar) -> Result<Option<LayerDrop>, String> {
        let Some((data, meta)) = sidecar.section(SECTION) else { return Ok(None) };
        let bad = |why: &str| format!("{}: {SECTION}: {why}", sidecar.path().display());
        let num = |k: &str| meta.get(k).and_then(|v| v.as_u64()).map(|n| n as usize);
        let layers = num("layers").ok_or_else(|| bad("no layer count"))?;
        let drop = num("drop").filter(|&l| l < layers).ok_or_else(|| bad("no layer to drop among its layers"))?;
        let bytes = data.get(..4 * layers).ok_or_else(|| bad("the scores do not fit the section"))?;
        let scores = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(Some(LayerDrop { tokens: num("tokens").unwrap_or(0), scores, drop }))
    }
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

    #[test]
    fn influence_is_one_minus_the_cosine() {
        assert!(influence(&[1.0, 2.0], &[2.0, 4.0]).abs() < 1e-12);
        assert!((influence(&[1.0, 0.0], &[0.0, 3.0]) - 1.0).abs() < 1e-12);
        assert!((influence(&[1.0, 0.0], &[-1.0, 0.0]) - 2.0).abs() < 1e-12);
        assert_eq!(least(&[0.3, 0.1, 0.1, 0.5]), 1, "ties to the lower index");
    }

    /// A tiny 4-layer dense model whose layer 2 writes nothing to the residual (its O and down weights
    /// zeroed): `warp-pack` scores it 0, every other layer above it, and names it the layer to drop;
    /// the scores read back.
    #[test]
    fn the_layer_that_leaves_its_input_unchanged_is_the_one_to_drop() {
        let mut rnd = xorshift(0x0024_d40b_ca1b_0004);
        let (net, mut file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false; 4], 2, 64, 96);
        let still = 2;
        let l = &net.layers[still];
        let crate::qwen3::Ffn::Dense { down, .. } = &l.ffn else { panic!("layer {still} is dense") };
        for m in [l.o, *down] {
            file[m.offset..m.offset + m.rows * m.cols / 32 * 34].fill(0);
        }
        let tokens: Vec<u32> = (0..48).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        assert_eq!(skip(&net, &Inputs { calib: Some(&tokens), ..Default::default() }), None);
        let dir = std::env::temp_dir().join(format!("lemur-layer-drop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = crate::warp_pack::Fingerprint { bytes: file.len() as u64, hash: 26 };
        let mut w = crate::warp_pack::Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| fill(&net, &file, &tokens, s)).unwrap();
        w.finish().unwrap();
        let drop = LayerDrop::read(&Sidecar::open(&path, fp).unwrap()).unwrap().expect("the section is there");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!((drop.tokens, drop.scores.len(), drop.drop), (tokens.len(), 4, still), "scores {:?}", drop.scores);
        assert!(drop.scores[still].abs() < 1e-6, "scores {:?}", drop.scores);
        assert!(drop.scores.iter().enumerate().all(|(i, &s)| i == still || s > 1e-4), "scores {:?}", drop.scores);
    }
}
