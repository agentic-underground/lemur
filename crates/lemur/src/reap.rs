//! G24's expert pruning (docs/WARP_GEARBOX.md, level 7, REAP-style 25%): each MoE layer keeps the
//! three quarters of its experts that matter most over a calibration text, and its router chooses
//! among those alone. An expert's saliency is REAP's router-weighted activation: over the rows whose
//! top-k chose it, the mean of its renormalised gate weight times the norm of its output. An expert no
//! row chose has saliency 0. `warp-pack --calib FILE` writes the keep-list to the sidecar; `Keep::read`
//! gives it back and `Keep::route` routes with the pruned experts masked.

use crate::qwen3::{experts_ffn, route, Qwen3, Seen};
use crate::warp_pack::{Inputs, Section, Sidecar};
use std::collections::BTreeMap;

/// The sidecar section's name.
pub const SECTION: &str = "moe.keep";

/// The share of a layer's experts kept.
pub const KEEP: f64 = 0.75;

/// Prompt tokens the calibration pass reads at once.
const CHUNK: usize = 256;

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
    // Per layer, per expert: the sum of gate x |output| over the rows that chose it, and their count.
    let mut sums: BTreeMap<usize, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    let mut shape: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut tap = |li: usize, seen: Seen<'_>| {
        let Seen::Moe { m, h, score } = seen else { return };
        let (sum, n) = sums.entry(li).or_insert_with(|| (vec![0.0; m.experts], vec![0.0; m.experts]));
        shape.insert(li, (m.experts, m.used));
        for (e, w) in route(&mut score.to_vec(), m.used) {
            let mut y = vec![0f32; net.cfg.d_model];
            experts_ffn(file, m, net.cfg.d_ff, h, &[(e, 1.0)], &mut y);
            sum[e] += w as f64 * y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
            n[e] += 1.0;
        }
    };
    net.calibrate(file, tokens, CHUNK, &mut tap)?;
    let saliency: BTreeMap<usize, Vec<f64>> = sums.into_iter().map(|(l, (s, n))| (l, s.iter().zip(&n).map(|(s, n)| if *n > 0.0 { s / n } else { 0.0 }).collect())).collect();
    let mut records = Vec::new();
    for (layer, k) in keep_lists(&saliency, |layer, experts| kept(experts, shape[&layer].1)) {
        let at = s.position();
        s.write(&k.iter().flat_map(|&e| (e as u16).to_le_bytes()).collect::<Vec<u8>>())?;
        records.push(serde_json::json!([layer, shape[&layer].0, k.len(), at]));
    }
    Ok(serde_json::json!({ "keep": KEEP, "tokens": tokens.len(), "records": records }))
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
        assert_eq!(skip(&net, &Inputs { calib: Some(&tokens) }), None);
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
