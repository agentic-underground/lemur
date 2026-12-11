//! G09's LDA (docs/WARP_GEARBOX.md, W-L4b at level 4, level 8): a MoE layer that runs fewer of its
//! router's experts (top-6, then top-4 of the 30B's 8, the kept weights renormalised) loses the
//! dropped experts' share of its output. The LDA puts a per-layer, per-dimension affine correction
//! on what is left, `a ⊙ y_k + b`, fitted by least squares, dimension by dimension, so that over a
//! calibration text it comes as near as an affine map can to the layer's top-8 output. `warp-pack
//! --calib FILE` fits it on the model's own activations (`Qwen3::calibrate`) and writes it to the
//! sidecar; the router that runs fewer experts reads it with `Lda::read` and applies it.

use crate::qwen3::{experts_ffn, route, Moe, Qwen3, Seen};
use crate::warp_pack::{Collect, Inputs, Section, Sidecar};
use std::collections::BTreeMap;

/// The sidecar section's name.
pub const SECTION: &str = "moe.lda";

/// Prompt tokens the calibration pass reads at once.
const CHUNK: usize = crate::warp_pack::CALIB_CHUNK;

/// The fewer-expert counts fitted for a layer that runs `used`: three quarters and half of it (the
/// 30B's 8: 6 and 4), each at least one and below `used`.
pub fn ks(used: usize) -> Vec<usize> {
    let mut k: Vec<usize> = [used * 3 / 4, used / 2].into_iter().filter(|&k| k >= 1 && k < used).collect();
    k.dedup();
    k
}

/// Why `net` gets no LDA section, or None.
pub fn skip(net: &Qwen3, inputs: &Inputs) -> Option<String> {
    let layers = net.moe_layers_indexed();
    let Some((_, m)) = layers.first() else { return Some("a dense model has no experts".into()) };
    if ks(m.used).is_empty() {
        return Some(format!("its layers run {} expert(s) a token, too few to run fewer", m.used));
    }
    match inputs.calib {
        Some(t) if !t.is_empty() => None,
        _ => Some("no calibration text (--calib FILE)".into()),
    }
}

/// Running sums for one (layer, k): per dimension, of the top-k output x, the top-`used` output y,
/// x², and x·y, over `n` rows.
#[derive(Clone)]
struct Moments {
    n: f64,
    sx: Vec<f64>,
    sy: Vec<f64>,
    sxx: Vec<f64>,
    sxy: Vec<f64>,
}

impl Moments {
    fn new(d: usize) -> Moments {
        Moments { n: 0.0, sx: vec![0.0; d], sy: vec![0.0; d], sxx: vec![0.0; d], sxy: vec![0.0; d] }
    }

    fn add(&mut self, x: &[f32], y: &[f32]) {
        self.n += 1.0;
        for (j, (&x, &y)) in x.iter().zip(y).enumerate() {
            let (x, y) = (x as f64, y as f64);
            self.sx[j] += x;
            self.sy[j] += y;
            self.sxx[j] += x * x;
            self.sxy[j] += x * y;
        }
    }

    /// Each dimension's least-squares `a` and `b` for y ≈ a x + b; a dimension whose x does not vary
    /// keeps a = 1 and takes the mean difference as b.
    fn fit(&self) -> (Vec<f32>, Vec<f32>) {
        let n = self.n.max(1.0);
        let mut a = vec![1f32; self.sx.len()];
        let mut b = vec![0f32; self.sx.len()];
        for j in 0..self.sx.len() {
            let (mx, my) = (self.sx[j] / n, self.sy[j] / n);
            let var = self.sxx[j] / n - mx * mx;
            let cov = self.sxy[j] / n - mx * my;
            let aj = if var > 1e-12 * (self.sxx[j] / n).max(f64::MIN_POSITIVE) { cov / var } else { 1.0 };
            a[j] = aj as f32;
            b[j] = (my - aj * mx) as f32;
        }
        (a, b)
    }
}

/// The MoE output of `chosen` experts of `m` on `h`.
fn moe_out(net: &Qwen3, file: &[u8], m: &Moe, h: &[f32], chosen: &[(usize, f32)]) -> Vec<f32> {
    let mut out = vec![0f32; net.cfg.d_model];
    experts_ffn(file, m, net.cfg.d_ff, h, chosen, &mut out);
    out
}

/// Fit every MoE layer's correction for each of `ks` on `tokens` and write it: per (layer, k) record,
/// `a` then `b`, `d_model` little-endian f32 each. Meta: `{d_model, tokens, records: [[layer, k,
/// offset]...]}`, records in order of layer, then k from the most experts down.
pub fn fill(net: &Qwen3, file: &[u8], tokens: &[u32], s: &mut Section) -> Result<serde_json::Value, String> {
    crate::warp_pack::fill_alone(net, file, tokens, collector(net, file, tokens.len()), s)
}

/// [`fill`]'s state while the calibration text is read.
pub(crate) fn collector<'m>(net: &'m Qwen3, file: &'m [u8], tokens: usize) -> Box<dyn Collect + 'm> {
    Box::new(Fits { net, file, tokens, sums: BTreeMap::new() })
}

struct Fits<'m> {
    net: &'m Qwen3,
    file: &'m [u8],
    tokens: usize,
    sums: BTreeMap<(usize, std::cmp::Reverse<usize>), Moments>,
}

impl Collect for Fits<'_> {
    fn see(&mut self, li: usize, seen: Seen<'_>) {
        let Seen::Moe { m, h, score } = seen else { return };
        let d = self.net.cfg.d_model;
        let full = moe_out(self.net, self.file, m, h, &route(&mut score.to_vec(), m.used));
        for k in ks(m.used) {
            let fewer = moe_out(self.net, self.file, m, h, &route(&mut score.to_vec(), k));
            self.sums.entry((li, std::cmp::Reverse(k))).or_insert_with(|| Moments::new(d)).add(&fewer, &full);
        }
    }

    fn write(self: Box<Self>, s: &mut Section) -> Result<serde_json::Value, String> {
        let mut records = Vec::new();
        for ((layer, std::cmp::Reverse(k)), m) in &self.sums {
            let (a, b) = m.fit();
            let at = s.position();
            let bytes: Vec<u8> = a.iter().chain(&b).flat_map(|v| v.to_le_bytes()).collect();
            s.write(&bytes)?;
            records.push(serde_json::json!([layer, k, at]));
        }
        Ok(serde_json::json!({ "d_model": self.net.cfg.d_model, "tokens": self.tokens, "records": records }))
    }
}

/// The LDA corrections a sidecar holds, by (layer, k).
pub struct Lda {
    pub d_model: usize,
    /// How many calibration tokens they were fitted on.
    pub tokens: usize,
    fits: BTreeMap<(usize, usize), (Vec<f32>, Vec<f32>)>,
}

impl Lda {
    /// The corrections in `sidecar`: None where it has no such section.
    pub fn read(sidecar: &Sidecar) -> Result<Option<Lda>, String> {
        let Some((data, meta)) = sidecar.section(SECTION) else { return Ok(None) };
        let bad = |why: &str| format!("{}: {SECTION}: {why}", sidecar.path().display());
        let num = |v: &serde_json::Value| v.as_u64().map(|n| n as usize);
        let d = meta.get("d_model").and_then(num).ok_or_else(|| bad("no d_model"))?;
        let tokens = meta.get("tokens").and_then(num).unwrap_or(0);
        let mut fits = BTreeMap::new();
        for r in meta.get("records").and_then(|r| r.as_array()).ok_or_else(|| bad("no records"))? {
            let f: Vec<usize> = r.as_array().ok_or_else(|| bad("a record is not a list"))?.iter().map(num).collect::<Option<_>>().ok_or_else(|| bad("a record holds a non-number"))?;
            let [layer, k, at] = f[..] else { return Err(bad("a record is not 3 numbers")) };
            let bytes = at.checked_add(8 * d).and_then(|end| data.get(at..end)).ok_or_else(|| bad(&format!("record ({layer}, {k}) does not fit its section")))?;
            let v: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            fits.insert((layer, k), (v[..d].to_vec(), v[d..].to_vec()));
        }
        Ok(Some(Lda { d_model: d, tokens, fits }))
    }

    /// Layer `layer`'s (its index among all layers) correction for running `k` experts: `(a, b)`.
    pub fn get(&self, layer: usize, k: usize) -> Option<(&[f32], &[f32])> {
        self.fits.get(&(layer, k)).map(|(a, b)| (&a[..], &b[..]))
    }

    /// `y = a ⊙ y + b` with layer `layer`'s correction for `k` experts; false (y untouched) where
    /// there is none.
    pub fn apply(&self, layer: usize, k: usize, y: &mut [f32]) -> bool {
        let Some((a, b)) = self.get(layer, k) else { return false };
        affine(a, b, y);
        true
    }
}

/// `y = a ⊙ y + b`, dimension by dimension: the correction's one definition.
pub fn affine(a: &[f32], b: &[f32], y: &mut [f32]) {
    for ((y, a), b) in y.iter_mut().zip(a).zip(b) {
        *y = a * *y + b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3::Ffn;

    fn xorshift(mut s: u64) -> impl FnMut() -> u64 {
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    #[test]
    fn the_fewer_expert_counts_are_three_quarters_and_half() {
        assert_eq!(ks(8), vec![6, 4]);
        assert_eq!(ks(4), vec![3, 2]);
        assert_eq!(ks(2), vec![1]);
        assert!(ks(1).is_empty());
    }

    /// The fit recovers an exact affine map per dimension, and keeps a = 1 on a dimension whose x does
    /// not vary.
    #[test]
    fn the_fit_recovers_an_affine_map_dimension_by_dimension() {
        let mut m = Moments::new(3);
        for i in 0..50 {
            let x = [i as f32 * 0.1 - 2.0, (i * 7 % 13) as f32, 4.0];
            m.add(&x, &[2.0 * x[0] + 1.0, -0.5 * x[1] + 3.0, 9.0]);
        }
        let (a, b) = m.fit();
        for (j, (wa, wb)) in [(2.0, 1.0), (-0.5, 3.0), (1.0, 5.0)].into_iter().enumerate() {
            assert!((a[j] - wa).abs() < 1e-4 && (b[j] - wb).abs() < 1e-4, "dimension {j}: a {} b {}, want {wa} {wb}", a[j], b[j]);
        }
    }

    /// A tiny MoE whose layers run all 8 experts: `warp-pack` writes a correction for 6 and for 4 in
    /// every MoE layer, it reads back to the bit, and on the calibration rows it brings the fewer
    /// experts' output nearer the full output in every layer and k.
    /// A tiny MoE (layer 0 dense, 1 and 2 MoE, 8 experts each, all 8 run) fitted on 48 random tokens:
    /// the model, its file, its sidecar's LDA read back, and the tokens.
    fn calibrated() -> (Qwen3, Vec<u8>, Lda, Vec<u32>) {
        let mut rnd = xorshift(0x0009_1da0_ca1b_0001);
        let (mut net, mut file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, true, true], 8, 64, 96);
        for l in &mut net.layers {
            if let Ffn::Moe(m) = &mut l.ffn {
                m.used = 8;
                // The tiny model's router logits run to the hundreds, so softmax would put every
                // row's weight on one expert and top-6 would be top-8: a small scale a block spreads it.
                for blk in 0..m.router.rows * m.router.cols / 32 {
                    let at = m.router.offset + blk * 34;
                    file[at..at + 2].copy_from_slice(&half::f16::from_f32(2e-4).to_le_bytes());
                }
            }
        }
        let tokens: Vec<u32> = (0..48).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        assert_eq!(skip(&net, &Inputs { calib: None, ..Default::default() }).as_deref(), Some("no calibration text (--calib FILE)"));
        assert_eq!(skip(&net, &Inputs { calib: Some(&tokens), ..Default::default() }), None);
        // Its own directory per call: tests run in parallel in one process, and each removes its own.
        static CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let call = CALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("lemur-lda-{}-{call}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = crate::warp_pack::Fingerprint { bytes: file.len() as u64, hash: 9 };
        let mut w = crate::warp_pack::Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| fill(&net, &file, &tokens, s)).unwrap();
        w.finish().unwrap();
        let side = Sidecar::open(&path, fp).unwrap();
        let lda = Lda::read(&side).unwrap().expect("the section is there");
        let _ = std::fs::remove_dir_all(&dir);
        (net, file, lda, tokens)
    }

    #[test]
    fn the_correction_brings_fewer_experts_nearer_the_full_output_on_the_calibration_rows() {
        let (net, file, lda, tokens) = calibrated();
        assert_eq!((lda.d_model, lda.tokens), (64, tokens.len()));
        assert!(lda.get(0, 6).is_none(), "layer 0 is dense");
        // The squared error of the fewer experts' output against the full one over the same rows,
        // plain and corrected, per (layer, k).
        let mut err: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();
        let mut tap = |li: usize, seen: Seen<'_>| {
        let Seen::Moe { m, h, score } = seen else { return };
            let full = moe_out(&net, &file, m, h, &route(&mut score.to_vec(), m.used));
            for k in ks(m.used) {
                let plain = moe_out(&net, &file, m, h, &route(&mut score.to_vec(), k));
                let mut fixed = plain.clone();
                assert!(lda.apply(li, k, &mut fixed), "layer {li} k {k} has a correction");
                let e = err.entry((li, k)).or_default();
                e.0 += plain.iter().zip(&full).map(|(p, f)| ((p - f) as f64).powi(2)).sum::<f64>();
                e.1 += fixed.iter().zip(&full).map(|(p, f)| ((p - f) as f64).powi(2)).sum::<f64>();
            }
        };
        net.calibrate(&file, &tokens, CHUNK, &mut tap).unwrap();
        assert_eq!(err.keys().copied().collect::<Vec<_>>(), vec![(1, 4), (1, 6), (2, 4), (2, 6)]);
        for ((li, k), (plain, fixed)) in err {
            assert!(fixed < plain, "layer {li} k {k}: corrected {fixed} not under plain {plain}");
        }
    }

    /// A model routed to fewer experts and given its sidecar's LDA runs each MoE layer's experts and
    /// then that layer's correction for the k it runs; routed to fewer still, no correction fitted
    /// for the old k is left.
    #[test]
    fn a_model_routed_to_fewer_experts_applies_its_layers_correction_after_their_sum() {
        let (mut net, file, lda, _) = calibrated();
        net.route_k(6).unwrap();
        assert_eq!(net.correct(&lda), 2, "both MoE layers take their k=6 correction");
        let mut rnd = xorshift(0x0009_1da0_ca1b_0002);
        let h: Vec<f32> = (0..64).map(|_| (rnd() % 2000) as f32 * 1e-3 - 1.0).collect();
        for li in [1, 2] {
            let Ffn::Moe(m) = &net.layers[li].ffn else { unreachable!() };
            let score: Vec<f32> = (0..m.experts).map(|_| (rnd() % 1000) as f32 * 1e-3).collect();
            let mut want = moe_out(&net, &file, m, &h, &route(&mut score.clone(), 6));
            assert!(lda.apply(li, 6, &mut want));
            let mut got = vec![f32::NAN; 64];
            crate::qwen3::moe_ffn(&file, m, net.cfg.d_ff, &h, &mut score.clone(), &mut got);
            let differ = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(differ, 0, "layer {li}: {differ} of 64 outputs are not the corrected sum's");
        }
        net.route_k(4).unwrap();
        for li in [1, 2] {
            let Ffn::Moe(m) = &net.layers[li].ffn else { unreachable!() };
            assert!(m.fix.is_none(), "layer {li} keeps a k=6 correction at k=4");
        }
    }

    /// The card applies a corrected layer's LDA as the CPU does: a model routed to 6 of its 8 experts
    /// and corrected is placed on the card, its prompt read in chunks of 64 lands within the experts'
    /// chunk tolerance of the same tokens decoded one at a time, and both stand clearly apart from
    /// the uncorrected model's, so both paths apply it.
    #[test]
    fn the_card_applies_a_layers_correction_in_decode_and_in_the_prompt_alike() {
        use crate::gpu::Gpu;
        use crate::qwen3::tests::{rel_err, CHUNK_TOL_EXPERTS};
        use crate::qwen3::KvType;
        let _card = crate::gpu::card_shared();
        let run = |fix: bool| -> Option<(Vec<f32>, Vec<f32>)> {
            let (mut net, file, lda, _) = calibrated();
            net.route_k(6).unwrap();
            if fix {
                assert_eq!(net.correct(&lda), 2);
            }
            let gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                Ok(g) => g,
                Err(why) if why.contains("no CUDA") || why.contains("no GPU") => return None,
                Err(why) => panic!("fix {fix}: the corrected model was not placed on the card: {why}"),
            };
            let mut rnd = xorshift(0x0009_1da0_ca1b_0003);
            let tokens: Vec<u32> = (0..96).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
            gpu.begin(128).unwrap();
            let mut one = net.session(128, KvType::F32);
            for &t in &tokens {
                net.next_token(&file, Some(&gpu), &mut one, t).unwrap();
            }
            let by_decode = gpu.on_card(tokens.len()).unwrap().0;
            gpu.begin(128).unwrap();
            let mut s = net.session(128, KvType::F32);
            net.prefill_gpu(&file, &gpu, &mut s, &tokens, 64).unwrap();
            Some((by_decode, gpu.on_card(tokens.len()).unwrap().0))
        };
        let Some((dec, pre)) = run(true) else { return println!("SKIPPED — no GPU to place the model on") };
        let (plain_dec, plain_pre) = run(false).unwrap();
        let (apart, chunked) = (rel_err(&dec, &plain_dec), rel_err(&pre, &dec));
        println!("corrected against plain, decode: {apart:.3e}; corrected prompt against decode: {chunked:.3e}; plain prompt against decode: {:.3e}", rel_err(&plain_pre, &plain_dec));
        assert!(apart > 100.0 * CHUNK_TOL_EXPERTS, "decode: the correction moved the logits by {apart:.3e}, so the card did not apply it");
        assert!(chunked <= CHUNK_TOL_EXPERTS, "the prompt's chunks land {chunked:.3e} from decode: one path applies the correction and the other does not");
    }
}
