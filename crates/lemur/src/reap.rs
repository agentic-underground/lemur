//! G24's expert pruning (docs/WARP_GEARBOX.md, level 7, REAP-style 25%): each MoE layer keeps the
//! three quarters of its experts that matter most over a calibration text, and its router chooses
//! among those alone. An expert's saliency is REAP's router-weighted activation: over the rows whose
//! top-k chose it, the mean of its renormalised gate weight times the norm of its output. An expert no
//! row chose has saliency 0. `warp-pack --calib FILE` writes the keep-list to the sidecar; `Keep::read`
//! gives it back and `Keep::route` routes with the pruned experts masked.

use crate::qwen3::{experts_ffn, route, Qwen3, Seen};
use crate::warp_pack::{Collect, Inputs, Section, Sidecar};
use std::collections::BTreeMap;

/// The sidecar section's name.
pub const SECTION: &str = "moe.keep";

/// The share of a layer's experts kept.
pub const KEEP: f64 = 0.75;

/// Experts a layer of `experts` keeps: three quarters, rounded up, at least its top-k.
pub fn kept(experts: usize, used: usize) -> usize {
    ((experts as f64 * KEEP).ceil() as usize).clamp(used.min(experts), experts)
}

/// Why `net` gets no keep-list, or None.
pub fn skip(net: &Qwen3, inputs: &Inputs) -> Option<String> {
    let layers = net.moe_layers_indexed();
    let Some((_, m)) = layers.first() else { return Some("a dense model has no experts".into()) };
    if kept(m.experts, m.used) == m.experts {
        return Some(format!("its layers have {} experts, too few to prune", m.experts));
    }
    match inputs.calib {
        Some(t) if !t.is_empty() => None,
        _ => Some("no calibration text (--calib FILE)".into()),
    }
}

/// Each layer's experts by saliency, most salient first, ties to the lower index; then the first
/// `kept` of each, sorted by index.
fn keep_lists(saliency: &BTreeMap<usize, Vec<f64>>, keep: impl Fn(usize, usize) -> usize) -> BTreeMap<usize, Vec<usize>> {
    saliency
        .iter()
        .map(|(&layer, s)| {
            let mut order: Vec<usize> = (0..s.len()).collect();
            order.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
            let mut k = order[..keep(layer, s.len())].to_vec();
            k.sort_unstable();
            (layer, k)
        })
        .collect()
}

/// Score every MoE layer's experts on `tokens` and write each layer's keep-list: the kept experts'
/// indices as little-endian u16, a layer after another. Meta: `{keep, tokens, records: [[layer,
/// experts, count, offset]...]}`.
pub fn fill(net: &Qwen3, file: &[u8], tokens: &[u32], s: &mut Section) -> Result<serde_json::Value, String> {
    crate::warp_pack::fill_alone(net, file, tokens, collector(net, file, tokens.len()), s)
}

/// [`fill`]'s state while the calibration text is read.
pub(crate) fn collector<'m>(net: &'m Qwen3, file: &'m [u8], tokens: usize) -> Box<dyn Collect + 'm> {
    Box::new(Saliency { net, file, tokens, sums: BTreeMap::new(), shape: BTreeMap::new() })
}

struct Saliency<'m> {
    net: &'m Qwen3,
    file: &'m [u8],
    tokens: usize,
    /// Per layer, per expert: the sum of gate x |output| over the rows that chose it, and their count.
    sums: BTreeMap<usize, (Vec<f64>, Vec<f64>)>,
    shape: BTreeMap<usize, (usize, usize)>,
}

impl Collect for Saliency<'_> {
    fn see(&mut self, li: usize, seen: Seen<'_>) {
        let Seen::Moe { m, h, score } = seen else { return };
        let (sum, n) = self.sums.entry(li).or_insert_with(|| (vec![0.0; m.experts], vec![0.0; m.experts]));
        self.shape.insert(li, (m.experts, m.used));
        for (e, w) in route(&mut score.to_vec(), m.used) {
            let mut y = vec![0f32; self.net.cfg.d_model];
            experts_ffn(self.file, m, self.net.cfg.d_ff, h, &[(e, 1.0)], &mut y);
            sum[e] += w as f64 * y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
            n[e] += 1.0;
        }
    }

    fn write(self: Box<Self>, s: &mut Section) -> Result<serde_json::Value, String> {
        let Saliency { tokens, sums, shape, .. } = *self;
        let saliency: BTreeMap<usize, Vec<f64>> = sums.into_iter().map(|(l, (s, n))| (l, s.iter().zip(&n).map(|(s, n)| if *n > 0.0 { s / n } else { 0.0 }).collect())).collect();
        let mut records = Vec::new();
        for (layer, k) in keep_lists(&saliency, |layer, experts| kept(experts, shape[&layer].1)) {
            let at = s.position();
            s.write(&k.iter().flat_map(|&e| (e as u16).to_le_bytes()).collect::<Vec<u8>>())?;
            records.push(serde_json::json!([layer, shape[&layer].0, k.len(), at]));
        }
        Ok(serde_json::json!({ "keep": KEEP, "tokens": tokens, "records": records }))
    }
}

/// The keep-lists a sidecar holds, by layer.
pub struct Keep {
    pub tokens: usize,
    lists: BTreeMap<usize, (usize, Vec<usize>)>,
}

impl Keep {
    /// The keep-lists in `sidecar`: None where it has no such section.
    pub fn read(sidecar: &Sidecar) -> Result<Option<Keep>, String> {
        let Some((data, meta)) = sidecar.section(SECTION) else { return Ok(None) };
        let bad = |why: &str| format!("{}: {SECTION}: {why}", sidecar.path().display());
        let num = |v: &serde_json::Value| v.as_u64().map(|n| n as usize);
        let mut lists = BTreeMap::new();
        for r in meta.get("records").and_then(|r| r.as_array()).ok_or_else(|| bad("no records"))? {
            let f: Vec<usize> = r.as_array().ok_or_else(|| bad("a record is not a list"))?.iter().map(num).collect::<Option<_>>().ok_or_else(|| bad("a record holds a non-number"))?;
            let [layer, experts, count, at] = f[..] else { return Err(bad("a record is not 4 numbers")) };
            let bytes = at.checked_add(2 * count).and_then(|end| data.get(at..end)).ok_or_else(|| bad(&format!("layer {layer}'s list does not fit its section")))?;
            let k: Vec<usize> = bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as usize).collect();
            if k.iter().any(|&e| e >= experts) || k.windows(2).any(|w| w[0] >= w[1]) {
                return Err(bad(&format!("layer {layer}'s list is not ascending experts below {experts}")));
            }
            lists.insert(layer, (experts, k));
        }
        Ok(Some(Keep { tokens: meta.get("tokens").and_then(num).unwrap_or(0), lists }))
    }

    /// Layer `layer`'s kept experts, ascending; None for a layer without a list.
    pub fn kept(&self, layer: usize) -> Option<&[usize]> {
        self.lists.get(&layer).map(|(_, k)| &k[..])
    }

    /// `route(score, k)` with layer `layer`'s pruned experts masked out (their logits -inf), so the
    /// top-k and its weights come from the kept alone. A layer without a list routes as `route`.
    pub fn route(&self, layer: usize, score: &mut [f32], k: usize) -> Vec<(usize, f32)> {
        if let Some((_, kept)) = self.lists.get(&layer) {
            let mut on = vec![false; score.len()];
            for &e in kept {
                on[e] = true;
            }
            for (s, on) in score.iter_mut().zip(on) {
                if !on {
                    *s = f32::NEG_INFINITY;
                }
            }
        }
        route(score, k)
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
    fn a_layer_keeps_three_quarters_of_its_experts_and_never_fewer_than_its_top_k() {
        assert_eq!((kept(128, 8), kept(8, 2), kept(4, 2), kept(2, 2)), (96, 6, 3, 2));
        let s: BTreeMap<usize, Vec<f64>> = [(3, vec![0.5, 2.0, 0.0, 2.0, 1.0])].into_iter().collect();
        assert_eq!(keep_lists(&s, |_, _| 3)[&3], vec![1, 3, 4], "the most salient, ties to the lower index, listed ascending");
    }

    /// A tiny 8-expert MoE in which one expert's down rows are zero (its output is nothing) and one's
    /// are scaled far above the rest: `warp-pack` keeps 6 of 8 in each MoE layer, the silent one never
    /// and the loud one always among them; the list reads back; routing with it never picks a pruned
    /// expert, and its weights still sum to one.
    /// The silent expert and the loud one of `silent_and_loud`.
    const SILENT: usize = 2;
    const LOUD: usize = 5;

    /// A tiny 8-expert MoE (a dense layer, then two MoE layers) whose routers spread the softmax over
    /// every expert, expert `SILENT`'s down rows zero and expert `LOUD`'s scaled far above the rest;
    /// and 48 calibration tokens.
    fn silent_and_loud(rnd: &mut impl FnMut() -> u64) -> (Qwen3, Vec<u8>, Vec<u32>) {
        let (net, mut file) = crate::qwen3::tests::tiny_qwen3_shaped(rnd, &[false, true, true], 8, 64, 96);
        for l in &net.layers {
            if let Ffn::Moe(m) = &l.ffn {
                // A small scale on every router block spreads the softmax over the experts.
                for blk in 0..m.router.rows * m.router.cols / 32 {
                    let at = m.router.offset + blk * 34;
                    file[at..at + 2].copy_from_slice(&half::f16::from_f32(2e-4).to_le_bytes());
                }
                let [_, _, down] = m.expert(SILENT);
                file[down.offset..down.offset + down.rows * down.cols / 32 * 34].fill(0);
                let [_, _, down] = m.expert(LOUD);
                for blk in 0..down.rows * down.cols / 32 {
                    let at = down.offset + blk * 34;
                    file[at..at + 2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
                }
            }
        }
        let tokens: Vec<u32> = (0..48).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        (net, file, tokens)
    }

    /// `warp-pack`'s keep-lists for `net` over `tokens`, written to a sidecar and read back.
    fn keep_of(net: &Qwen3, file: &[u8], tokens: &[u32], tag: u64) -> Keep {
        let dir = std::env::temp_dir().join(format!("lemur-reap-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = crate::warp_pack::Fingerprint { bytes: file.len() as u64, hash: tag };
        let mut w = crate::warp_pack::Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| fill(net, file, tokens, s)).unwrap();
        w.finish().unwrap();
        let keep = Keep::read(&Sidecar::open(&path, fp).unwrap()).unwrap().expect("the section is there");
        let _ = std::fs::remove_dir_all(&dir);
        keep
    }

    /// --warp level 7 (G24, REAP) on the CPU: a model pruned by its keep-lists routes every MoE token
    /// among the kept experts alone, as `Keep::route` does, to the bit; a score that favours a dropped
    /// expert moves the output from the unpruned model's. A dense layer is untouched, and a layer
    /// count is returned.
    #[test]
    fn a_pruned_model_routes_every_token_among_its_kept_experts_alone() {
        let mut rnd = xorshift(0x0024_0eef_ca1b_0007);
        let (mut net, file, tokens) = silent_and_loud(&mut rnd);
        let keep = keep_of(&net, &file, &tokens, 27);
        let d_ff = net.cfg.d_ff;
        let h: Vec<f32> = (0..net.cfg.d_model).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect();
        // Every expert's score low but the first dropped one's: unpruned, it is chosen.
        let favour = |dropped: usize| -> Vec<f32> { (0..8).map(|e| if e == dropped { 9.0 } else { e as f32 * 0.1 }).collect() };
        let mut before = Vec::new();
        for (li, l) in net.layers.iter().enumerate() {
            if let Ffn::Moe(m) = &l.ffn {
                let dropped = (0..8).find(|e| !keep.kept(li).unwrap().contains(e)).unwrap();
                let mut out = vec![0.0f32; net.cfg.d_model];
                crate::qwen3::moe_ffn(&file, m, d_ff, &h, &mut favour(dropped), &mut out);
                before.push(out);
            }
        }
        assert_eq!(net.prune(&keep), 2, "both MoE layers are pruned");
        let mut i = 0;
        for (li, l) in net.layers.iter().enumerate() {
            let Ffn::Moe(m) = &l.ffn else { continue };
            let kept = keep.kept(li).unwrap();
            let dropped = (0..8).find(|e| !kept.contains(e)).unwrap();
            for t in 0..6 {
                let mut score: Vec<f32> = if t == 0 { favour(dropped) } else { (0..8).map(|_| (rnd() % 2001) as f32 * 1e-3).collect() };
                let mut want = vec![0.0f32; net.cfg.d_model];
                experts_ffn(&file, m, d_ff, &h, &keep.route(li, &mut score.clone(), m.used), &mut want);
                let mut got = vec![0.0f32; net.cfg.d_model];
                crate::qwen3::moe_ffn(&file, m, d_ff, &h, &mut score, &mut got);
                assert_eq!(got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "layer {li}, score {t}");
                if t == 0 {
                    assert_ne!(got, before[i], "layer {li}: the pruned layer still ran its dropped expert {dropped}");
                }
            }
            i += 1;
        }
    }

    /// --warp level 7 (G24, REAP) on the card: over a prompt and a decode, the unpruned model chooses
    /// some expert its keep-lists drop (the control); pruned, the card chooses none of them, in the
    /// prompt's routing or decode's.
    #[test]
    fn on_the_card_a_pruned_model_never_chooses_a_dropped_expert() {
        let _card = crate::gpu::card_alone();
        let mut rnd = xorshift(0x0024_0eef_ca1b_0008);
        let (mut net, file, tokens) = silent_and_loud(&mut rnd);
        let keep = keep_of(&net, &file, &tokens, 28);
        let moe: Vec<usize> = (0..net.layers.len()).filter(|&li| matches!(net.layers[li].ffn, Ffn::Moe(_))).collect();
        // Each MoE layer's dropped experts' use counts, in the card's order of its layers.
        let dropped_uses = |net: &Qwen3| -> Option<(u32, u32)> {
            let g = crate::gpu::Gpu::place(&file, net, net.cfg.n_layer, true).ok()?;
            g.cache_experts(0, None).unwrap();
            g.begin(64).unwrap();
            let mut s = net.session(64, crate::qwen3::KvType::F32);
            let mut t = net.prefill_gpu(&file, &g, &mut s, &tokens[..24], 8).unwrap();
            for _ in 0..12 {
                t = net.next_token_packed(&file, Some(&g), &mut s, t, None).unwrap();
            }
            let (per, uses) = g.expert_uses();
            let layers: Vec<&[u32]> = uses.chunks(per).collect();
            let of = |li: usize| if layers.len() == net.cfg.n_layer { layers[li] } else { layers[moe.iter().position(|&m| m == li).unwrap()] };
            let (mut dropped, mut all) = (0, 0);
            for &li in &moe {
                let kept = keep.kept(li).unwrap();
                for (e, &n) in of(li).iter().enumerate() {
                    all += n;
                    if !kept.contains(&e) {
                        dropped += n;
                    }
                }
            }
            Some((dropped, all))
        };
        let Some((control, _)) = dropped_uses(&net) else {
            return println!("SKIPPED — no GPU to place the model on");
        };
        assert!(control > 0, "the control: unpruned, the card never chose a dropped expert, so the test cannot see pruning");
        net.prune(&keep);
        let (dropped, all) = dropped_uses(&net).unwrap();
        assert!(all > 0, "the pruned model chose no expert at all");
        assert_eq!(dropped, 0, "pruned, the card chose a dropped expert {dropped} times of {all}");
    }

    /// The card says the highest warp level whose gear it runs (`gpu::card_level`). Level 7's gears on
    /// the card are REAP's masks and a MoE prompt's 6% rerouting: asked for 7, a MoE says 7 pruned or
    /// not, and a dense model with no int8 attention, clips or rows runs none of levels 2 to 10's
    /// gears and says 1. Asked for 8 with no rotated rows, a pruned MoE says 7. Asked for 5, a MoE
    /// runs level 4's 1% rerouting and says 4 (no 4-bit experts on the card here).
    #[test]
    fn the_card_says_the_level_whose_gears_ran_with_and_without_a_keep_list() {
        let _card = crate::gpu::card_alone();
        let mut rnd = xorshift(0x0024_0eef_ca1b_0077);
        let (dense, dfile) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, false], 2, 64, 96);
        let (mut moe, mfile, tokens) = silent_and_loud(&mut rnd);
        let keep = keep_of(&moe, &mfile, &tokens, 77);
        let said = |net: &Qwen3, file: &[u8], level: u8| -> Option<u8> {
            let mut g = crate::gpu::Gpu::place(file, net, net.cfg.n_layer, true).ok()?;
            g.warp(level).unwrap().then(|| g.warp_level())
        };
        let Some(five) = said(&dense, &dfile, 5) else {
            return println!("SKIPPED — no GPU that takes warp");
        };
        assert_eq!((five, said(&dense, &dfile, 6)), (1, Some(1)), "a dense model asked for 5 or 6 runs level 1");
        assert_eq!(said(&dense, &dfile, 7), Some(1), "a dense model asked for 7 runs level 1");
        assert_eq!(said(&dense, &dfile, 8), Some(1), "a dense model asked for 8 with no rotated rows runs level 1");
        assert_eq!(said(&moe, &mfile, 5), Some(4), "a MoE asked for 5 runs level 4's rerouting");
        assert_eq!(said(&moe, &mfile, 7), Some(7), "an unpruned MoE asked for 7 runs level 7's rerouting");
        assert_eq!(moe.prune(&keep), 2);
        assert_eq!(said(&moe, &mfile, 7), Some(7), "a pruned MoE runs level 7");
        assert_eq!(said(&moe, &mfile, 8), Some(7), "a pruned MoE asked for 8 with no rotated rows runs level 7");
    }

    #[test]
    fn the_keep_list_drops_an_expert_with_no_output_and_keeps_the_loudest() {
        let mut rnd = xorshift(0x0024_0eef_ca1b_0002);
        let (net, mut file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, true, true], 8, 64, 96);
        let (silent, loud) = (2usize, 5usize);
        for l in &net.layers {
            if let Ffn::Moe(m) = &l.ffn {
                // A small scale on every router block spreads the softmax over the experts.
                for blk in 0..m.router.rows * m.router.cols / 32 {
                    let at = m.router.offset + blk * 34;
                    file[at..at + 2].copy_from_slice(&half::f16::from_f32(2e-4).to_le_bytes());
                }
                let [_, _, down] = m.expert(silent);
                file[down.offset..down.offset + down.rows * down.cols / 32 * 34].fill(0);
                let [_, _, down] = m.expert(loud);
                for blk in 0..down.rows * down.cols / 32 {
                    let at = down.offset + blk * 34;
                    file[at..at + 2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
                }
            }
        }
        let tokens: Vec<u32> = (0..48).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        assert_eq!(skip(&net, &Inputs { calib: Some(&tokens), ..Default::default() }), None);
        let dir = std::env::temp_dir().join(format!("lemur-reap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = crate::warp_pack::Fingerprint { bytes: file.len() as u64, hash: 24 };
        let mut w = crate::warp_pack::Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| fill(&net, &file, &tokens, s)).unwrap();
        w.finish().unwrap();
        let keep = Keep::read(&Sidecar::open(&path, fp).unwrap()).unwrap().expect("the section is there");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(keep.kept(0).is_none(), "layer 0 is dense");
        for layer in [1, 2] {
            let k = keep.kept(layer).expect("a list for each MoE layer");
            assert_eq!(k.len(), 6, "layer {layer}: {k:?}");
            assert!(!k.contains(&silent) && k.contains(&loud), "layer {layer}: {k:?} keeps the silent expert {silent} or drops the loud one {loud}");
            let mut score: Vec<f32> = (0..8).map(|e| if e == silent { 9.0 } else { e as f32 * 0.1 }).collect();
            let r = keep.route(layer, &mut score, 2);
            assert!(r.iter().all(|(e, _)| k.contains(e)), "layer {layer} routed to a pruned expert: {r:?}");
            assert!((r.iter().map(|(_, w)| w).sum::<f32>() - 1.0).abs() < 1e-6);
        }
    }
}
