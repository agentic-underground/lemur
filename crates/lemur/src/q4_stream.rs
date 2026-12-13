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

/// G23's experts (warp level 10): the sidecar's `expert.q4h` section, mapped and indexed and both
/// owned, as the card's [`Q4hSource`]. A matrix's bytes are `q4h`'s rotated rows as the pack wrote
/// them; the card lays them out with `q4h::card_rows` as it copies them in.
pub struct SidecarExpertsQ4H {
    side: Sidecar,
    /// (layer, expert, matrix) → the matrix within the section, and its rows and columns.
    index: HashMap<(usize, usize, usize), Placed>,
}

/// A rotated matrix's bytes within the section, its rows and its columns.
type Placed = (Range<usize>, usize, usize);

impl SidecarExpertsQ4H {
    /// The rotated experts of `side` for `net`: Ok(None) where the sidecar has no `expert.q4h`
    /// section; an error naming the first gate or up of a MoE layer of `net` it holds no record of.
    pub fn new(side: Sidecar, net: &Qwen3) -> Result<Option<SidecarExpertsQ4H>, String> {
        use crate::q4h::{ExpertsQ4H, EXPERT_MATRICES, EXPERT_SECTION};
        let mut index = HashMap::new();
        {
            let Some(q) = ExpertsQ4H::read(&side)? else { return Ok(None) };
            let (data, _) = side.section(EXPERT_SECTION).ok_or_else(|| format!("{}: no {EXPERT_SECTION}", side.path().display()))?;
            let base = data.as_ptr() as usize;
            for (li, l) in net.layers.iter().enumerate() {
                let Ffn::Moe(m) = &l.ffn else { continue };
                for ex in 0..m.experts {
                    for (j, name) in EXPERT_MATRICES.iter().enumerate() {
                        let r = q.get(li, ex, j).ok_or_else(|| format!("{}: {EXPERT_SECTION} has no {name} of expert {ex} of layer {li}", side.path().display()))?;
                        let at = r.bytes.as_ptr() as usize - base;
                        index.insert((li, ex, j), (at..at + r.bytes.len(), r.rows, r.cols));
                    }
                }
            }
        }
        Ok(Some(SidecarExpertsQ4H { side, index }))
    }
}

impl crate::gpu::Q4hSource for SidecarExpertsQ4H {
    fn expert_q4h(&self, layer: usize, expert: usize, matrix: usize) -> Option<crate::q4h::RotatedQ4<'_>> {
        let (data, _) = self.side.section(crate::q4h::EXPERT_SECTION)?;
        let (r, rows, cols) = self.index.get(&(layer, expert, matrix))?;
        Some(crate::q4h::RotatedQ4 { bytes: data.get(r.clone())?, rows: *rows, cols: *cols })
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
        let _card = crate::gpu::card_alone();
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
            gpu.prompt_done(tokens.len(), false);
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

    #[test]
    fn at_level_ten_decode_multiplies_the_cards_experts_gate_and_up_as_the_sidecars_rotated_rows() {
        // Level 10's experts (G23): each expert the cache admits takes its gate's and up's rotated
        // 4-bit rows from the sidecar's expert.q4h, and decode multiplies them there, down int8; a
        // prompt chunk under GEMM_MIN multiplies as decode does, to its bits.
        use crate::gpu::Q4hSource;
        let _card = crate::gpu::card_shared();
        let mut rnd = xorshift(0x0023_e4e4_0000_0010);
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, true, true], 4, 128, 128);
        let dir = std::env::temp_dir().join(format!("lemur-q4h-experts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = Fingerprint { bytes: file.len() as u64, hash: 10 };
        let mut w = Writer::create(&path, fp).unwrap();
        w.section(crate::q4h::EXPERT_SECTION, |s| crate::q4h::expert_fill(&net, &file, s)).unwrap();
        w.finish().unwrap();
        let src = SidecarExpertsQ4H::new(Sidecar::open(&path, fp).unwrap(), &net).unwrap().expect("the section is there");
        assert!(src.expert_q4h(1, 3, 1).is_some() && src.expert_q4h(0, 0, 0).is_none(), "layer 1 MoE, layer 0 dense");
        let src: std::sync::Arc<dyn Q4hSource> = std::sync::Arc::new(src);
        let prompt: Vec<u32> = (0..100).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let then: Vec<u32> = (0..16).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let mut runs = Vec::new();
        // Each level reads the 16 tokens two ways: decoded one at a time, and as one prompt chunk of
        // 16, under GEMM_MIN, which multiplies as decode does (as a speculation's verify must).
        for (ten, chunk) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                Ok(g) => g,
                Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
            };
            if !gpu.has_int8_mma() || !gpu.warp(1).unwrap() {
                std::fs::remove_dir_all(&dir).ok();
                return println!("SKIPPED — no GPU with mma over s8");
            }
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            if ten {
                assert_eq!(gpu.experts_q4h(&net, src.clone()).unwrap(), 2 * 4 * 2, "two MoE layers' four experts' gate and up");
            }
            gpu.begin(256).unwrap();
            let mut s = net.session(256, KvType::F32);
            net.prefill_gpu(&file, &gpu, &mut s, &prompt, 64).unwrap();
            gpu.prompt_done(prompt.len(), false);
            // The same tokens fed in every run, so the last logits differ only by the arithmetic.
            if chunk {
                net.prefill_gpu(&file, &gpu, &mut s, &then, then.len()).unwrap();
            } else {
                for &t in &then {
                    net.next_token(&file, Some(&gpu), &mut s, t).unwrap();
                }
            }
            let d = gpu.on_card(prompt.len() + then.len()).unwrap().0;
            let st = gpu.expert_stats();
            // The 16 tokens alone, after the prompt: decoded or as one chunk, level 10 reads rotated rows.
            let after = gpu.decode_expert_stats().expect("the prompt is done");
            println!("level {}, {}: {} chosen, {} in VRAM, {} by rotated 4-bit rows after the prompt, {} on the CPU", if ten { 10 } else { 1 }, if chunk { "one chunk" } else { "decoded" }, st.chosen, st.in_vram, after.q4h_runs, st.on_cpu);
            assert_eq!(st.on_cpu, 0, "every expert on the card");
            assert_eq!(after.q4h_runs > 0, ten, "the 16 tokens run experts as rotated 4-bit rows only at level 10");
            if !chunk {
                // G12: decode's card runs every expert it holds inside the captured span, rotated or not.
                assert!(after.card_routed > 0 && after.card_routed == after.in_vram, "decoded choices of held experts ran outside the card's own routing: {after:?}");
            }
            runs.push(d);
        }
        std::fs::remove_dir_all(&dir).ok();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        assert!(bits(&runs[1]) == bits(&runs[0]), "level 1: a chunk of 16 is not decode's bits");
        assert!(bits(&runs[3]) == bits(&runs[2]), "level 10: a chunk of 16 is not decode's bits");
        let (a, b) = (&runs[0], &runs[2]);
        assert!(a != b, "level 10's decode gives level 1's logits: the rotated rows are not in use");
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let c = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
        println!("level 10 decode: cosine {c:.4} with level 1's");
        assert!(c > 0.5, "level 10's decode points away from level 1's: cosine {c}");
    }

    #[test]
    fn at_level_ten_a_prompt_chunk_of_gemm_min_rows_multiplies_the_experts_gate_and_up_as_rotated_rows() {
        // Level 10's prompt (G23): an expert given GEMM_MIN or more of a chunk's rows multiplies its
        // gate and up by the int4 GEMM over the same rotated rows decode reads, down as before.
        use crate::gpu::Q4hSource;
        let _card = crate::gpu::card_shared();
        let mut rnd = xorshift(0x0023_e4e4_0000_0011);
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, true, true], 4, 128, 128);
        let dir = std::env::temp_dir().join(format!("lemur-q4h-prompt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = Fingerprint { bytes: file.len() as u64, hash: 11 };
        let mut w = Writer::create(&path, fp).unwrap();
        w.section(crate::q4h::EXPERT_SECTION, |s| crate::q4h::expert_fill(&net, &file, s)).unwrap();
        w.finish().unwrap();
        let src = SidecarExpertsQ4H::new(Sidecar::open(&path, fp).unwrap(), &net).unwrap().expect("the section is there");
        let src: std::sync::Arc<dyn Q4hSource> = std::sync::Arc::new(src);
        // 128 rows over four experts: every expert's share of the chunk is GEMM_MIN or more.
        let prompt: Vec<u32> = (0..128).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let mut runs = Vec::new();
        for ten in [false, true] {
            let mut gpu = match Gpu::place(&file, &net, net.cfg.n_layer, true) {
                Ok(g) => g,
                Err(why) => return println!("SKIPPED — no GPU to place the model on: {why}"),
            };
            if !gpu.has_int8_mma() || !gpu.warp(1).unwrap() {
                std::fs::remove_dir_all(&dir).ok();
                return println!("SKIPPED — no GPU with mma over s8");
            }
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            if ten {
                gpu.experts_q4h(&net, src.clone()).unwrap();
            }
            gpu.begin(256).unwrap();
            let mut s = net.session(256, KvType::F32);
            net.prefill_gpu(&file, &gpu, &mut s, &prompt, prompt.len()).unwrap();
            let st = gpu.expert_stats();
            println!("level {}: {} chosen, {} in VRAM, {} by rotated 4-bit rows, {} on the CPU", if ten { 10 } else { 1 }, st.chosen, st.in_vram, st.q4h_runs, st.on_cpu);
            assert_eq!(st.on_cpu, 0, "every expert on the card");
            assert_eq!(st.q4h_runs > 0, ten, "a chunk of 128 runs experts as rotated 4-bit rows only at level 10");
            runs.push(gpu.on_card(prompt.len()).unwrap().0);
        }
        std::fs::remove_dir_all(&dir).ok();
        let (a, b) = (&runs[0], &runs[1]);
        assert!(a != b, "level 10's prompt gives level 1's logits: the rotated rows are not in use");
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let c = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
        println!("level 10 prompt: cosine {c:.4} with level 1's");
        assert!(c > 0.5, "level 10's prompt points away from level 1's: cosine {c}");
    }

    #[test]
    fn at_level_ten_the_4_bit_stream_carries_rotated_gate_and_up_and_g05s_down() {
        // Levels stack: at 10 the G05 stream holds every expert, gate and up as expert.q4h's rotated
        // rows and down as experts.q4_0's Q4_0, so the whole expert set stays the size G05 made it.
        // Decode multiplies the rotated rows; a chunk under GEMM_MIN gives decode's bits, as G05's
        // does alone; a chunk past it multiplies them by the int4 GEMM. Gate and up hold no Q4_0.
        use crate::gpu::Q4hSource;
        let _card = crate::gpu::card_shared();
        let mut rnd = xorshift(0x0023_e4e4_0005_0010);
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, true, true], 4, 128, 128);
        let dir = std::env::temp_dir().join(format!("lemur-q4h-g05-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = Fingerprint { bytes: file.len() as u64, hash: 105 };
        let mut w = Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| crate::q4::fill(&net, &file, s)).unwrap();
        w.section(crate::q4h::EXPERT_SECTION, |s| crate::q4h::expert_fill(&net, &file, s)).unwrap();
        w.finish().unwrap();
        let q4: std::sync::Arc<dyn Q4Source> = std::sync::Arc::new(SidecarExperts::new(Sidecar::open(&path, fp).unwrap(), &net).unwrap().expect("experts.q4_0"));
        let q4h: std::sync::Arc<dyn Q4hSource> = std::sync::Arc::new(SidecarExpertsQ4H::new(Sidecar::open(&path, fp).unwrap(), &net).unwrap().expect("expert.q4h"));
        let prompt: Vec<u32> = (0..96).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let then: Vec<u32> = (0..16).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let open = |ten: bool| -> Option<Gpu> {
            let mut gpu = Gpu::place(&file, &net, net.cfg.n_layer, true).ok()?;
            if !gpu.has_int8_mma() || !gpu.warp(1).unwrap() {
                return None;
            }
            gpu.cache_experts(u64::MAX / 2, None).unwrap();
            assert!(gpu.experts_q4(&net, q4.clone()).unwrap() > 0, "G05 took");
            if ten {
                assert_eq!(gpu.experts_q4h(&net, q4h.clone()).unwrap(), 2 * 4 * 2, "two MoE layers' four experts' gate and up");
            }
            Some(gpu)
        };
        let (mut runs, mut held) = (Vec::new(), Vec::new());
        for (ten, chunk) in [(false, false), (false, true), (true, false), (true, true)] {
            let Some(gpu) = open(ten) else {
                std::fs::remove_dir_all(&dir).ok();
                return println!("SKIPPED — no GPU with mma over s8");
            };
            gpu.begin(256).unwrap();
            let mut s = net.session(256, KvType::F32);
            // Chunks of 16: no expert reaches GEMM_MIN rows.
            net.prefill_gpu(&file, &gpu, &mut s, &prompt, 16).unwrap();
            gpu.prompt_done(prompt.len(), false);
            let before = gpu.expert_stats();
            if chunk {
                net.prefill_gpu(&file, &gpu, &mut s, &then, then.len()).unwrap();
            } else {
                for &t in &then {
                    net.next_token(&file, Some(&gpu), &mut s, t).unwrap();
                }
            }
            let d = gpu.on_card(prompt.len() + then.len()).unwrap().0;
            let st = gpu.expert_stats().since(&before);
            println!("G05{}, {}: {} chosen, {} by rotated 4-bit rows, {} on the CPU", if ten { " + rotated" } else { "" }, if chunk { "one chunk" } else { "decoded" }, st.chosen, st.q4h_runs, st.on_cpu);
            assert_eq!(st.on_cpu, 0, "every expert on the card");
            assert_eq!(st.q4h_runs > 0, ten, "experts run as rotated rows exactly when they are there");
            if !chunk {
                // G12 over the 4-bit stream: every decoded choice runs inside the captured span.
                assert!(st.card_routed > 0 && st.card_routed == st.chosen, "decoded 4-bit choices ran outside the card's own routing: {st:?}");
            }
            runs.push(d);
            held.push(gpu.expert_stats().held_bytes);
        }
        // Rotated rows and Q4_0 both take 18 bytes a block of 32: the card holds what G05 held.
        assert!(held[0] > 0 && held[2] == held[0], "bytes held, G05 then G05 + rotated: {held:?}");
        // One chunk of 96 rows chooses 192 experts among four, so one has at least 48, past GEMM_MIN:
        // its gate and up go through the int4 GEMM over the rotated rows, never their empty .w.
        let whole = |ten: bool| -> Vec<f32> {
            let gpu = open(ten).expect("the same card");
            gpu.begin(256).unwrap();
            let mut s = net.session(256, KvType::F32);
            net.prefill_gpu(&file, &gpu, &mut s, &prompt, prompt.len()).unwrap();
            gpu.on_card(prompt.len()).unwrap().0
        };
        let (w5, w10) = (whole(false), whole(true));
        std::fs::remove_dir_all(&dir).ok();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        assert!(bits(&runs[1]) == bits(&runs[0]), "G05: a chunk of 16 is not decode's bits");
        assert!(bits(&runs[3]) == bits(&runs[2]), "G05 + rotated: a chunk of 16 is not decode's bits");
        let (a, b) = (&runs[0], &runs[2]);
        assert!(a != b, "the rotated rows are not in use");
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let c = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
        println!("G05 + rotated decode: cosine {c:.4} with G05's");
        assert!(c > 0.5, "the rotated rows point away from G05's: cosine {c}");
        assert!(w10 != w5, "a chunk past GEMM_MIN: the rotated rows are not in use");
        let c = dot(&w5, &w10) / (dot(&w5, &w5) * dot(&w10, &w10)).sqrt();
        println!("G05 + rotated, one chunk of 96: cosine {c:.4} with G05's");
        assert!(c > 0.5, "a chunk past GEMM_MIN points away from G05's: cosine {c}");
    }
}
