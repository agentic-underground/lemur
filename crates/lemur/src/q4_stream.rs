//! G05's two halves joined: the `.warp` sidecar's `experts.q4_0` section (the pack half, [`crate::q4`])
//! as the card's [`Q4Source`] (the stream half, [`crate::gpu::Gpu::experts_q4`]).

use crate::gpu::Q4Source;
use crate::q4::{ExpertsQ4, SECTION};
use crate::qwen3::{Ffn, Qwen3};
use crate::warp_pack::Sidecar;
use std::collections::HashMap;
use std::ops::Range;

/// A mapped sidecar and the index of its 4-bit experts, both owned, so the card streams records
/// from the map for as long as the model lives. A record's bytes are ggml Q4_0 as the pack wrote
/// them; the card splits them into its own layout as it copies them in.
/// A record's byte range within the section, then its gate, up and down within the record.
type RecordRanges = (Range<usize>, [Range<usize>; 3]);

pub struct SidecarExperts {
    side: Sidecar,
    /// (layer, expert) → the record within the section, and its gate, up and down within the record.
    index: HashMap<(usize, usize), RecordRanges>,
}

impl SidecarExperts {
    /// The 4-bit experts of `side` for `net`: Ok(None) where the sidecar has no `experts.q4_0`
    /// section; an error naming the first expert of a MoE layer of `net` it holds no record of.
    pub fn new(side: Sidecar, net: &Qwen3) -> Result<Option<SidecarExperts>, String> {
        let mut index = HashMap::new();
        {
            let Some(q) = ExpertsQ4::read(&side)? else { return Ok(None) };
            let base = side.section_offset(SECTION).ok_or_else(|| format!("{}: no {SECTION} offset", side.path().display()))?;
            for (li, l) in net.layers.iter().enumerate() {
                let Ffn::Moe(m) = &l.ffn else { continue };
                for ex in 0..m.experts {
                    let r = q.get(li, ex).ok_or_else(|| format!("{}: {SECTION} has no record of expert {ex} of layer {li}", side.path().display()))?;
                    let at = (r.file_offset - base) as usize;
                    index.insert((li, ex), (at..at + r.bytes.len(), [r.gate, r.up, r.down]));
                }
            }
        }
        Ok(Some(SidecarExperts { side, index }))
    }
}

impl Q4Source for SidecarExperts {
    fn expert_q4(&self, layer: usize, expert: usize) -> Option<(&[u8], [Range<usize>; 3])> {
        let (data, _) = self.side.section(SECTION)?;
        let (r, ranges) = self.index.get(&(layer, expert))?;
        Some((data.get(r.clone())?, ranges.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Gpu;
    use crate::qwen3::KvType;
    use crate::warp_pack::{Fingerprint, Writer};
    use std::path::PathBuf;

    fn xorshift(mut s: u64) -> impl FnMut() -> u64 {
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// A tiny MoE (layers 1 and 2 MoE), its file, and its sidecar packed by the pack half's own `fill`.
    fn packed(tag: &str) -> (Qwen3, Vec<u8>, PathBuf, Fingerprint) {
        let mut rnd = xorshift(0x5eed_51de_ca70_0005 ^ tag.len() as u64);
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, true, true], 4, 64, 96);
        let dir = std::env::temp_dir().join(format!("lemur-q4-stream-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = Fingerprint { bytes: file.len() as u64, hash: 5 };
        let mut w = Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| crate::q4::fill(&net, &file, s)).unwrap();
        w.finish().unwrap();
        (net, file, path, fp)
    }

    #[test]
    fn the_sidecar_source_gives_every_expert_the_bytes_and_ranges_the_reader_finds() {
        let (net, _, path, fp) = packed("bytes");
        let src = SidecarExperts::new(Sidecar::open(&path, fp).unwrap(), &net).unwrap().expect("the section is there");
        let side = Sidecar::open(&path, fp).unwrap();
        let q = ExpertsQ4::read(&side).unwrap().unwrap();
        let mut n = 0;
        for (li, m) in net.moe_layers_indexed() {
            for ex in 0..m.experts {
                let want = q.get(li, ex).unwrap();
                let (got, ranges) = src.expert_q4(li, ex).unwrap_or_else(|| panic!("expert {ex} of layer {li}"));
                assert_eq!(got, want.bytes, "expert {ex} of layer {li}: the record's bytes");
                assert_eq!(ranges, [want.gate, want.up, want.down], "expert {ex} of layer {li}: its matrices");
                n += 1;
            }
        }
        assert_eq!(n, 8, "two MoE layers of four experts");
        assert!(src.expert_q4(0, 0).is_none(), "layer 0 is dense");
        assert!(src.expert_q4(1, 4).is_none(), "layer 1 has four experts");
    }

    #[test]
    fn a_sidecar_without_the_section_gives_none_and_one_missing_an_expert_is_refused() {
        let (net, file, path, fp) = packed("none");
        let bare = path.with_file_name("bare.warp");
        let mut w = Writer::create(&bare, fp).unwrap();
        w.section("other", |s| s.write(&[1, 2, 3]).map(|_| serde_json::json!({}))).unwrap();
        w.finish().unwrap();
        assert!(SidecarExperts::new(Sidecar::open(&bare, fp).unwrap(), &net).unwrap().is_none());
        // A model with more experts than the sidecar was packed for.
        let mut rnd = xorshift(9);
        let (wide, _) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, true, true], 5, 64, 96);
        let err = SidecarExperts::new(Sidecar::open(&path, fp).unwrap(), &wide).err().expect("refused");
        assert!(err.contains("no record of expert 4 of layer 1"), "{err}");
        let _ = file;
    }

    #[test]
    fn a_packed_sidecar_streamed_on_the_card_reads_to_the_bits_of_its_records_widened_to_q8_0() {
        let _card = crate::gpu::card_shared();
        // The pack half's records, through the adapter, on the card: the prompt and 16 decoded tokens
        // must be the bits of the same records widened to Q8_0 (q - 8, the same scale) run the default
        // way, with every expert streamed once and none on the CPU.
        let (net, file, path, fp) = packed("card");
        let src = SidecarExperts::new(Sidecar::open(&path, fp).unwrap(), &net).unwrap().unwrap();
        let mut widened = file.clone();
        for (li, m) in net.moe_layers_indexed() {
            for ex in 0..m.experts {
                let (rec, ranges) = src.expert_q4(li, ex).unwrap();
                for (mat, r) in m.expert(ex).iter().zip(ranges) {
                    let w8: Vec<u8> = rec[r]
                        .chunks_exact(18)
                        .flat_map(|blk| {
                            let q = &blk[2..];
                            let w = (0..32).map(|i| ((if i < 16 { q[i] & 15 } else { q[i - 16] >> 4 }) as i8 - 8) as u8);
                            blk[..2].iter().copied().chain(w).collect::<Vec<u8>>()
                        })
                        .collect();
                    assert_eq!(w8.len(), mat.bytes(), "a widened record is its Q8_0 tensor's size");
                    widened[mat.offset..mat.offset + mat.bytes()].copy_from_slice(&w8);
                }
            }
        }
        let src: std::sync::Arc<dyn Q4Source> = std::sync::Arc::new(src);
        let mut rnd = xorshift(77);
        let tokens: Vec<u32> = (0..200).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let mut runs = Vec::new();
        for q4 in [false, true] {
            let f = if q4 { &file } else { &widened };
            let gpu = match Gpu::place(f, &net, net.cfg.n_layer, true) {
                Ok(g) => g,
                Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
            };
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            if q4 {
                assert!(gpu.experts_q4(&net, src.clone()).unwrap() > 0, "the 4-bit gear took");
            }
            gpu.begin(256).unwrap();
            let mut s = net.session(256, KvType::F32);
            let mut said = vec![net.prefill_gpu(f, &gpu, &mut s, &tokens, 64).unwrap()];
            let (l, _, _) = gpu.on_card(tokens.len()).unwrap();
            gpu.prompt_done(tokens.len());
            for _ in 0..16 {
                let t = *said.last().unwrap();
                said.push(net.next_token_logits(f, Some(&gpu), &mut s, t, None, None).unwrap());
            }
            let st = gpu.expert_stats();
            println!("4-bit {q4}: {} chosen, {} copied in, {} on the CPU, {} evicted", st.chosen, st.copied_in, st.on_cpu, st.evicted);
            if q4 {
                assert!(st.copied_in > 0, "the sidecar's experts were streamed");
                assert_eq!((st.on_cpu, st.evicted), (0, 0), "none on the CPU, none evicted");
            }
            runs.push((said, l.iter().map(|x| x.to_bits()).collect::<Vec<u32>>()));
        }
        assert_eq!(runs[1].0, runs[0].0, "the next token and the 16 decoded after it");
        assert!(runs[1].1 == runs[0].1, "the prompt's last logits");
    }
}
