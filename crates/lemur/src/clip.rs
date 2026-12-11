//! Static activation clips for G19's level-4 GEMM epilogue (docs/WARP_GEARBOX.md): the largest
//! magnitude each layer's matmul inputs reach over a calibration text, at the two norm outputs (what
//! Q/K/V read, `Site::Qkv`, and what gate/up read, `Site::GateUp`) and the SwiGLU output (what down
//! reads, `Site::Down`; in a MoE layer, every routed expert's, as `experts_ffn` makes it). An epilogue
//! that rounds its output for the next GEMM at a static scale (amax / 127) takes the amax from here
//! instead of finding each row's maximum. `warp-pack --calib FILE` writes them; `Clip::read` reads
//! them. A row past its clip saturates: the clip is the calibration text's maximum, not a quantile.

use crate::qwen3::{matvec, route, silu_mul, Qwen3, Seen, Site};
use crate::warp_pack::{Collect, Inputs, Section, Sidecar};
use std::collections::BTreeMap;

/// The sidecar section's name.
pub const SECTION: &str = "act.clip";

/// The sites clipped: the attention norm's output, the FFN norm's output, and the SwiGLU output.
pub const SITES: [Site; 3] = [Site::Qkv, Site::GateUp, Site::Down];

/// What a record holds, as the meta names it.
pub const STAT: &str = "max |x|";

/// Prompt tokens the calibration pass reads at once.
const CHUNK: usize = crate::warp_pack::CALIB_CHUNK;

/// Why `net` gets no clips, or None.
pub fn skip(_net: &Qwen3, inputs: &Inputs) -> Option<String> {
    match inputs.calib {
        Some(t) if !t.is_empty() => None,
        _ => Some("no calibration text (--calib FILE)".into()),
    }
}

/// The largest magnitude in `xs` folded into `m`.
fn fold_max(m: &mut f32, xs: &[f32]) {
    *m = xs.iter().fold(*m, |a, x| a.max(x.abs()));
}

/// Every layer's clip at each of `SITES` over `tokens`, one little-endian f32 a (layer, site). Meta:
/// `{stat, sites, tokens, records: [[layer, site, offset]...]}`, a site by its index in `sites`.
pub fn fill(net: &Qwen3, file: &[u8], tokens: &[u32], s: &mut Section) -> Result<serde_json::Value, String> {
    crate::warp_pack::fill_alone(net, file, tokens, collector(net, file, tokens.len()), s)
}

/// [`fill`]'s state while the calibration text is read.
pub(crate) fn collector<'m>(net: &'m Qwen3, file: &'m [u8], tokens: usize) -> Box<dyn Collect + 'm> {
    Box::new(Amax { d_ff: net.cfg.d_ff, file, tokens, amax: BTreeMap::new() })
}

struct Amax<'m> {
    d_ff: usize,
    file: &'m [u8],
    tokens: usize,
    amax: BTreeMap<(usize, Site), f32>,
}

impl Collect for Amax<'_> {
    fn see(&mut self, li: usize, seen: Seen<'_>) {
        match seen {
            Seen::Act(site, rows) if SITES.contains(&site) => fold_max(self.amax.entry((li, site)).or_insert(0.0), rows),
            Seen::Moe { m, h, score } => {
                // The experts this row routes to, each's SwiGLU output as `experts_ffn` makes it.
                let m_down = self.amax.entry((li, Site::Down)).or_insert(0.0);
                for (e, _) in route(&mut score.to_vec(), m.used) {
                    let [gm, um, _] = m.expert(e);
                    let (mut g, mut up) = (vec![0f32; self.d_ff], vec![0f32; self.d_ff]);
                    matvec(self.file, gm, h, &mut g);
                    matvec(self.file, um, h, &mut up);
                    silu_mul(&mut g, &up);
                    fold_max(m_down, &g);
                }
            }
            _ => {}
        }
    }

    fn write(self: Box<Self>, s: &mut Section) -> Result<serde_json::Value, String> {
        let mut records = Vec::new();
        for ((layer, site), a) in &self.amax {
            let at = s.position();
            s.write(&a.to_le_bytes())?;
            let si = SITES.iter().position(|x| x == site).expect("only SITES are kept");
            records.push(serde_json::json!([layer, si, at]));
        }
        let sites: Vec<&str> = SITES.iter().map(|s| s.name()).collect();
        Ok(serde_json::json!({ "stat": STAT, "sites": sites, "tokens": self.tokens, "records": records }))
    }
}

/// The clips a sidecar holds, by (layer, site).
pub struct Clip {
    pub tokens: usize,
    amax: BTreeMap<(usize, Site), f32>,
}

impl Clip {
    /// The clips in `sidecar`: None where it has no such section; an error where the section is not
    /// one this lemur wrote (another statistic, an unknown site, a record out of its bytes).
    pub fn read(sidecar: &Sidecar) -> Result<Option<Clip>, String> {
        let Some((data, meta)) = sidecar.section(SECTION) else { return Ok(None) };
        let bad = |why: &str| format!("{}: {SECTION}: {why}", sidecar.path().display());
        let num = |v: &serde_json::Value| v.as_u64().map(|n| n as usize);
        if meta.get("stat").and_then(|v| v.as_str()) != Some(STAT) {
            return Err(bad(&format!("not a {STAT} clip")));
        }
        let sites: Vec<Site> = meta
            .get("sites")
            .and_then(|l| l.as_array())
            .ok_or_else(|| bad("no sites"))?
            .iter()
            .map(|v| Site::ALL.into_iter().find(|s| Some(s.name()) == v.as_str()))
            .collect::<Option<_>>()
            .ok_or_else(|| bad("a site this lemur does not know"))?;
        let mut amax = BTreeMap::new();
        for r in meta.get("records").and_then(|r| r.as_array()).ok_or_else(|| bad("no records"))? {
            let f: Vec<usize> = r.as_array().ok_or_else(|| bad("a record is not a list"))?.iter().map(num).collect::<Option<_>>().ok_or_else(|| bad("a record holds a non-number"))?;
            let [layer, site, at] = f[..] else { return Err(bad("a record is not 3 numbers")) };
            let site = *sites.get(site).ok_or_else(|| bad(&format!("layer {layer}: site {site} is not listed")))?;
            let b = at.checked_add(4).and_then(|end| data.get(at..end)).ok_or_else(|| bad(&format!("({layer}, {}) does not fit its section", site.name())))?;
            amax.insert((layer, site), f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        }
        Ok(Some(Clip { tokens: meta.get("tokens").and_then(num).unwrap_or(0), amax }))
    }

    /// Layer `layer`'s clip at `site`: the largest magnitude its input reached on the calibration
    /// text. None where the sidecar holds none (a site not in `SITES`, a layer it did not see).
    pub fn amax(&self, layer: usize, site: Site) -> Option<f32> {
        self.amax.get(&(layer, site)).copied()
    }

    /// `amax` as a symmetric int8 scale: amax / 127.
    pub fn scale(&self, layer: usize, site: Site) -> Option<f32> {
        self.amax(layer, site).map(|a| a / 127.0)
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

    /// Pack `net`'s clips over `tokens` into a sidecar and read them back.
    fn packed(net: &Qwen3, file: &[u8], tokens: &[u32], tag: &str) -> Clip {
        let dir = std::env::temp_dir().join(format!("lemur-clip-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = crate::warp_pack::Fingerprint { bytes: file.len() as u64, hash: 19 };
        let mut w = crate::warp_pack::Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| fill(net, file, tokens, s)).unwrap();
        w.finish().unwrap();
        let clip = Clip::read(&Sidecar::open(&path, fp).unwrap()).unwrap().expect("the section is there");
        let _ = std::fs::remove_dir_all(&dir);
        clip
    }

    /// A dense and a MoE layer: every layer has a clip at each of the three sites, read back from the
    /// sidecar, and each is exactly the largest magnitude a second calibration pass sees at that site
    /// (for the MoE layer's down, the largest over every routed expert's SwiGLU, computed apart here
    /// with the scalar SiLU of `expert_ffn`, so within its rounding). O, which no epilogue needs, has none.
    /// The reference takes magnitudes by its own fold, and the fixture is held to telling the routed
    /// experts from all of them: their maximum over every expert is larger.
    #[test]
    fn each_clip_is_the_largest_magnitude_its_site_reaches_on_the_calibration_text() {
        let mut rnd = xorshift(0x0019_c1a9_0000_0001);
        let (mut net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, true], 8, 64, 96);
        // One expert a row, so the routed ones leave some out.
        if let Ffn::Moe(m) = &mut net.layers[1].ffn {
            m.used = 1;
        }
        let tokens: Vec<u32> = (0..40).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        assert_eq!(skip(&net, &Inputs { calib: None, ..Default::default() }).as_deref(), Some("no calibration text (--calib FILE)"));
        assert_eq!(skip(&net, &Inputs { calib: Some(&tokens), ..Default::default() }), None);
        let clip = packed(&net, &file, &tokens, "seen");
        assert_eq!(clip.tokens, tokens.len());
        let d_ff = net.cfg.d_ff;
        let amax_of = |xs: &[f32]| xs.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let mut seen: BTreeMap<(usize, Site), f32> = BTreeMap::new();
        let mut every = 0.0f32;
        let mut tap = |li: usize, s: Seen<'_>| match s {
            Seen::Act(site, rows) => {
                let e = seen.entry((li, site)).or_insert(0.0);
                *e = e.max(amax_of(rows));
            }
            Seen::Moe { m, h, score } => {
                let routed: Vec<usize> = route(&mut score.to_vec(), m.used).into_iter().map(|(x, _)| x).collect();
                for x in 0..m.experts {
                    let [gm, um, _] = m.expert(x);
                    let (mut g, mut up) = (vec![0f32; d_ff], vec![0f32; d_ff]);
                    matvec(&file, gm, h, &mut g);
                    matvec(&file, um, h, &mut up);
                    for (a, b) in g.iter_mut().zip(&up) {
                        *a = *a / (1.0 + (-*a).exp()) * b;
                    }
                    every = every.max(amax_of(&g));
                    if routed.contains(&x) {
                        let e = seen.entry((li, Site::Down)).or_insert(0.0);
                        *e = e.max(amax_of(&g));
                    }
                }
            }
            _ => {}
        };
        net.calibrate(&file, &tokens, CHUNK, &mut tap).unwrap();
        assert!(every > seen[&(1, Site::Down)] * 1.001, "the fixture tells routed experts from all: {every} against {}", seen[&(1, Site::Down)]);
        assert!(matches!(net.layers[1].ffn, Ffn::Moe(_)), "layer 1 is the MoE layer");
        for layer in 0..2 {
            for site in SITES {
                let got = clip.amax(layer, site).unwrap_or_else(|| panic!("layer {layer} has no {} clip", site.name()));
                let want = seen[&(layer, site)];
                assert!(want > 0.0, "layer {layer} {}: the site saw nothing", site.name());
                if layer == 1 && site == Site::Down {
                    assert!((got / want - 1.0).abs() < 1e-5, "layer 1 down: {got} against the experts' {want}");
                } else {
                    assert_eq!(got.to_bits(), want.to_bits(), "layer {layer} {}: {got} against {want}", site.name());
                }
                assert_eq!(clip.scale(layer, site), Some(got / 127.0));
            }
            assert_eq!(clip.amax(layer, Site::O), None, "layer {layer}: O has no clip");
        }
        assert_eq!(clip.amax(2, Site::Qkv), None, "a layer the model does not have");
    }

    /// A sidecar whose act.clip section holds another statistic is refused by name, not read as clips.
    #[test]
    fn a_clip_section_of_another_statistic_is_refused() {
        let mut rnd = xorshift(0x0019_c1a9_0000_0002);
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false], 2, 64, 96);
        let tokens: Vec<u32> = (0..8).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let dir = std::env::temp_dir().join(format!("lemur-clip-stat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = crate::warp_pack::Fingerprint { bytes: file.len() as u64, hash: 20 };
        let mut w = crate::warp_pack::Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| {
            let mut meta = fill(&net, &file, &tokens, s)?;
            meta["stat"] = serde_json::json!("p99.99 |x|");
            Ok(meta)
        })
        .unwrap();
        w.finish().unwrap();
        let got = Clip::read(&Sidecar::open(&path, fp).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        let err = got.err().expect("another statistic is refused");
        assert!(err.contains("not a max |x| clip"), "{err}");
    }
}
