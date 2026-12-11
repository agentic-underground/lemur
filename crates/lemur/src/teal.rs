//! G24's activation sparsity (docs/WARP_GEARBOX.md, TEAL 25% at level 7, 40% at level 9): every
//! matmul input entry whose magnitude falls under its site's threshold is read as zero, so a matvec
//! that skips zero inputs reads a quarter (then two fifths) fewer weight columns. The thresholds are
//! fitted per layer and per site (`Site`: what Q/K/V, O, gate/up and down read) as the 25% and 40%
//! quantiles of the entries' magnitudes over a calibration text: `warp-pack --calib FILE` writes them
//! to the sidecar, and `Teal::sparsify` applies one.

use crate::qwen3::{Qwen3, Seen, Site};
use crate::warp_pack::{Collect, Inputs, Section, Sidecar};
use std::collections::BTreeMap;

/// The sidecar section's name.
pub const SECTION: &str = "act.teal";

/// The sparsity levels fitted: the share of a site's entries each threshold zeroes.
pub const LEVELS: [f64; 2] = [0.25, 0.40];

/// The magnitudes a histogram covers, as powers of two, and its bins per octave: a quantile is read
/// to within one bin, under 1.1% of its value. Smaller magnitudes count below the range, larger ones
/// in its last bin.
const LO: i32 = -32;
const HI: i32 = 16;
const PER_OCTAVE: usize = 64;
const BINS: usize = (HI - LO) as usize * PER_OCTAVE;

/// The magnitudes of one site's entries, binned on log2.
#[derive(Clone)]
struct Histogram {
    under: u64,
    bins: Vec<u64>,
    n: u64,
}

impl Histogram {
    fn new() -> Histogram {
        Histogram { under: 0, bins: vec![0; BINS], n: 0 }
    }

    fn add(&mut self, xs: &[f32]) {
        for &x in xs {
            self.n += 1;
            let a = x.abs();
            let l = if a > 0.0 { (a as f64).log2() } else { f64::NEG_INFINITY };
            if l < LO as f64 || l.is_nan() {
                self.under += 1;
            } else {
                let i = (((l - LO as f64) * PER_OCTAVE as f64) as usize).min(BINS - 1);
                self.bins[i] += 1;
            }
        }
    }

    /// The magnitude under which a share `p` of the entries fall, interpolated in log2 within its bin.
    fn quantile(&self, p: f64) -> f32 {
        let want = p * self.n as f64;
        let mut cum = self.under as f64;
        if cum >= want {
            return (LO as f64).exp2() as f32;
        }
        for (i, &c) in self.bins.iter().enumerate() {
            if c > 0 && cum + c as f64 >= want {
                let frac = (want - cum) / c as f64;
                return (LO as f64 + (i as f64 + frac) / PER_OCTAVE as f64).exp2() as f32;
            }
            cum += c as f64;
        }
        (HI as f64).exp2() as f32
    }
}

/// Why `net` gets no thresholds, or None.
pub fn skip(_net: &Qwen3, inputs: &Inputs) -> Option<String> {
    match inputs.calib {
        Some(t) if !t.is_empty() => None,
        _ => Some("no calibration text (--calib FILE)".into()),
    }
}

fn site_index(s: Site) -> usize {
    Site::ALL.iter().position(|&x| x == s).expect("every site is in ALL")
}

/// Bin every layer's every site's input over `tokens` and write each (layer, site)'s thresholds, one
/// little-endian f32 per level. Meta: `{levels, sites, tokens, records: [[layer, site, offset]...]}`,
/// a site by its index in `sites`. A MoE layer has no `down` site: its experts' inputs are not seen.
pub fn fill(net: &Qwen3, file: &[u8], tokens: &[u32], s: &mut Section) -> Result<serde_json::Value, String> {
    crate::warp_pack::fill_alone(net, file, tokens, collector(net, file, tokens.len()), s)
}

/// [`fill`]'s state while the calibration text is read.
pub(crate) fn collector<'m>(_net: &'m Qwen3, _file: &'m [u8], tokens: usize) -> Box<dyn Collect + 'm> {
    Box::new(Bins { tokens, hist: BTreeMap::new() })
}

struct Bins {
    tokens: usize,
    hist: BTreeMap<(usize, Site), Histogram>,
}

impl Collect for Bins {
    fn see(&mut self, li: usize, seen: Seen<'_>) {
        if let Seen::Act(site, rows) = seen {
            self.hist.entry((li, site)).or_insert_with(Histogram::new).add(rows);
        }
    }

    fn write(self: Box<Self>, s: &mut Section) -> Result<serde_json::Value, String> {
        let mut records = Vec::new();
        for ((layer, site), h) in &self.hist {
            let at = s.position();
            s.write(&LEVELS.iter().flat_map(|&p| h.quantile(p).to_le_bytes()).collect::<Vec<u8>>())?;
            records.push(serde_json::json!([layer, site_index(*site), at]));
        }
        let sites: Vec<&str> = Site::ALL.iter().map(|s| s.name()).collect();
        Ok(serde_json::json!({ "levels": LEVELS, "sites": sites, "tokens": self.tokens, "records": records }))
    }
}

/// The thresholds a sidecar holds, by (layer, site).
#[derive(Clone)]
pub struct Teal {
    pub levels: Vec<f64>,
    pub tokens: usize,
    thresholds: BTreeMap<(usize, Site), Vec<f32>>,
}

impl Teal {
    /// The thresholds in `sidecar`: None where it has no such section.
    pub fn read(sidecar: &Sidecar) -> Result<Option<Teal>, String> {
        let Some((data, meta)) = sidecar.section(SECTION) else { return Ok(None) };
        let bad = |why: &str| format!("{}: {SECTION}: {why}", sidecar.path().display());
        let num = |v: &serde_json::Value| v.as_u64().map(|n| n as usize);
        let levels: Vec<f64> = meta.get("levels").and_then(|l| l.as_array()).ok_or_else(|| bad("no levels"))?.iter().map(|v| v.as_f64()).collect::<Option<_>>().ok_or_else(|| bad("a level is not a number"))?;
        let sites: Vec<Site> = meta
            .get("sites")
            .and_then(|l| l.as_array())
            .ok_or_else(|| bad("no sites"))?
            .iter()
            .map(|v| Site::ALL.into_iter().find(|s| Some(s.name()) == v.as_str()))
            .collect::<Option<_>>()
            .ok_or_else(|| bad("a site this lemur does not know"))?;
        let mut thresholds = BTreeMap::new();
        for r in meta.get("records").and_then(|r| r.as_array()).ok_or_else(|| bad("no records"))? {
            let f: Vec<usize> = r.as_array().ok_or_else(|| bad("a record is not a list"))?.iter().map(num).collect::<Option<_>>().ok_or_else(|| bad("a record holds a non-number"))?;
            let [layer, site, at] = f[..] else { return Err(bad("a record is not 3 numbers")) };
            let site = *sites.get(site).ok_or_else(|| bad(&format!("layer {layer}: site {site} is not listed")))?;
            let bytes = at.checked_add(4 * levels.len()).and_then(|end| data.get(at..end)).ok_or_else(|| bad(&format!("({layer}, {}) does not fit its section", site.name())))?;
            thresholds.insert((layer, site), bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        }
        Ok(Some(Teal { levels, tokens: meta.get("tokens").and_then(num).unwrap_or(0), thresholds }))
    }

    /// The set (an index into `levels`) --warp level `warp` takes: the 40% from level 9, the 25% from
    /// level 7, none below. None too where the sidecar lacks that set: no other stands in for it.
    pub fn index_for(&self, warp: u8) -> Option<usize> {
        let share = match warp {
            9.. => 0.40,
            7.. => 0.25,
            _ => return None,
        };
        self.levels.iter().position(|&l| (l - share).abs() < 1e-9)
    }

    /// The share, in percent, of each input the set `index_for(warp)` zeroes: what a run at that
    /// level says it takes. None where `index_for` gives no set.
    pub fn percent_for(&self, warp: u8) -> Option<u8> {
        self.index_for(warp).map(|i| (self.levels[i] * 100.0).round() as u8)
    }

    /// Layer `layer`'s threshold at `site` for level `level` (an index into `levels`).
    pub fn threshold(&self, layer: usize, site: Site, level: usize) -> Option<f32> {
        self.thresholds.get(&(layer, site)).and_then(|t| t.get(level)).copied()
    }

    /// Zero every entry of `x` whose magnitude is under the threshold; how many it zeroed (0 where
    /// there is no threshold).
    pub fn sparsify(&self, layer: usize, site: Site, level: usize, x: &mut [f32]) -> usize {
        let Some(t) = self.threshold(layer, site, level) else { return 0 };
        let mut n = 0;
        for v in x.iter_mut() {
            if v.abs() < t {
                *v = 0.0;
                n += 1;
            }
        }
        n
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

    /// Over magnitudes spread across twelve octaves, with zeros among them, the binned quantile lands
    /// within 0.4% of the sorted one.
    #[test]
    fn a_histogram_quantile_is_within_a_fraction_of_a_bin_of_the_sorted_one() {
        let mut rnd = xorshift(0x7ea1_0001);
        let xs: Vec<f32> = (0..20_000)
            .map(|i| {
                if i % 50 == 0 {
                    return 0.0;
                }
                let u = (rnd() >> 11) as f64 / (1u64 << 53) as f64;
                let sign = if rnd() & 1 == 0 { 1.0 } else { -1.0 };
                sign * (u * 12.0 - 8.0).exp2() as f32
            })
            .collect();
        let mut h = Histogram::new();
        h.add(&xs);
        let mut sorted: Vec<f32> = xs.iter().map(|x| x.abs()).collect();
        sorted.sort_by(f32::total_cmp);
        for p in [0.1, 0.25, 0.4, 0.75] {
            let want = sorted[(p * sorted.len() as f64) as usize];
            let got = h.quantile(p);
            // Interpolating within the bin lands well inside it: a bin is 1.1% wide.
            assert!((got / want - 1.0).abs() < 0.004, "p {p}: {got} against sorted {want}");
        }
    }

    /// --warp level 7 (G24, TEAL 25%) in CPU decode. A packing with TEAL's 25% thresholds zeroes the
    /// inputs under them at every site and multiplies by the matrices held a column at a time, reading
    /// only the columns left. The control: with every threshold zero it zeroes nothing and gives the
    /// plain packing's logits to f32 rounding. With the calibrated thresholds it zeroes about a quarter
    /// of decode's inputs, and the logits move.
    #[test]
    fn teal_decode_zeroes_a_quarter_of_its_inputs_and_reads_the_rest_column_by_column() {
        if !crate::quant::Packed8::available() {
            return println!("SKIPPED — no AVX-VNNI for the packing");
        }
        let mut rnd = xorshift(0x0024_7ea1_ca1b_0007);
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, false], 2, 64, 96);
        let tokens: Vec<u32> = (0..48).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let dir = std::env::temp_dir().join(format!("lemur-teal-dec-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = crate::warp_pack::Fingerprint { bytes: file.len() as u64, hash: 27 };
        let mut w = crate::warp_pack::Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| fill(&net, &file, &tokens, s)).unwrap();
        w.finish().unwrap();
        let teal = Teal::read(&Sidecar::open(&path, fp).unwrap()).unwrap().expect("the section is there");
        let _ = std::fs::remove_dir_all(&dir);
        let zero = Teal { levels: teal.levels.clone(), tokens: 0, thresholds: teal.thresholds.keys().map(|k| (*k, vec![0.0; teal.levels.len()])).collect() };
        let limit = crate::qwen3::PACK_LIMIT;
        let plain = net.pack_for_cpu_within(&file, limit).expect("a dense model packs");
        let none = net.pack_for_cpu_with_teal(&file, limit, zero, 0).expect("a dense model packs");
        let sparse = net.pack_for_cpu_with_teal(&file, limit, teal, 0).expect("a dense model packs");
        let mut sessions: Vec<_> = (0..3).map(|_| net.session(64, crate::qwen3::KvType::F32)).collect();
        let (mut t, mut moved) = (3u32, 0);
        for step in 0..16 {
            let mut l: Vec<Vec<f32>> = vec![Vec::new(); 3];
            let mut next = 0;
            for (i, p) in [&plain, &none, &sparse].into_iter().enumerate() {
                let n = net.next_token_logits(&file, None, &mut sessions[i], t, Some(p), Some(&mut l[i])).unwrap();
                if i == 0 {
                    next = n;
                }
            }
            let err = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / b.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(err(&l[1], &l[0]) < 1e-4, "step {step}: zero thresholds move the logits by {}", err(&l[1], &l[0]));
            moved += usize::from(err(&l[2], &l[0]) > 1e-3);
            t = next;
        }
        let (z, n) = none.teal_stats().expect("TEAL in the packing");
        assert_eq!(z, 0, "zero thresholds zero nothing");
        assert!(n > 0, "decode read its inputs through TEAL");
        let (z, n) = sparse.teal_stats().expect("TEAL in the packing");
        let share = z as f64 / n as f64;
        assert!((0.15..0.40).contains(&share), "decode zeroed {z} of {n} inputs ({share:.3}); want about a quarter");
        assert!(moved > 0, "the calibrated thresholds never moved the logits");
        assert!(plain.teal_stats().is_none(), "no TEAL below level 7");
    }

    /// --warp level 9 (G24, TEAL 40%) in CPU decode: from level 9 the packing takes the sidecar's 40%
    /// thresholds, and below it, from level 7, the 25%. Packed at warp 9, decode zeroes about 40% of its
    /// inputs, clearly more than at warp 7; below 7 there is no TEAL. A set the sidecar lacks is not
    /// stood in for by another.
    #[test]
    fn from_warp_level_9_decode_takes_the_40_percent_thresholds() {
        if !crate::quant::Packed8::available() {
            return println!("SKIPPED — no AVX-VNNI for the packing");
        }
        let mut rnd = xorshift(0x0024_7ea1_ca1b_0009);
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, false], 2, 64, 96);
        let tokens: Vec<u32> = (0..48).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let dir = std::env::temp_dir().join(format!("lemur-teal-l9-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = crate::warp_pack::Fingerprint { bytes: file.len() as u64, hash: 29 };
        let mut w = crate::warp_pack::Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| fill(&net, &file, &tokens, s)).unwrap();
        w.finish().unwrap();
        let teal = Teal::read(&Sidecar::open(&path, fp).unwrap()).unwrap().expect("the section is there");
        let _ = std::fs::remove_dir_all(&dir);
        let at = |l: f64| teal.levels.iter().position(|&x| (x - l).abs() < 1e-9);
        for (warp, want) in [(6, None), (7, at(0.25)), (8, at(0.25)), (9, at(0.40)), (10, at(0.40))] {
            assert_eq!(teal.index_for(warp), want, "warp level {warp}");
        }
        assert!(at(0.40).is_some() && at(0.25).is_some(), "warp-pack writes both sets");
        let only25 = Teal { levels: vec![0.25], tokens: 0, thresholds: teal.thresholds.iter().map(|(k, v)| (*k, vec![v[0]])).collect() };
        assert_eq!(only25.index_for(9), None, "no 40% set: level 9 does not take the 25%");
        assert_eq!(only25.index_for(7), Some(0));
        // What a run says it takes is the set it takes.
        for (warp, want) in [(6, None), (7, Some(25)), (8, Some(25)), (9, Some(40)), (10, Some(40))] {
            assert_eq!(teal.percent_for(warp), want, "warp level {warp}");
        }
        assert_eq!(only25.percent_for(9), None, "no 40% set: level 9 names none");
        let share = |warp: u8| {
            let p = net.pack_for_cpu_at_warp(&file, Some(teal.clone()), warp, &mut |_, _| {}).expect("a dense model packs");
            let mut s = net.session(64, crate::qwen3::KvType::F32);
            let mut t = 3u32;
            for _ in 0..16 {
                t = net.next_token_logits(&file, None, &mut s, t, Some(&p), None).unwrap();
            }
            p.teal_stats().map(|(z, n)| z as f64 / n as f64)
        };
        assert_eq!(share(6), None, "no TEAL below level 7");
        let (s7, s9) = (share(7).expect("TEAL at 7"), share(9).expect("TEAL at 9"));
        assert!((0.15..0.40).contains(&s7), "warp 7 zeroed {s7:.3}; want about a quarter");
        assert!((0.30..0.55).contains(&s9), "warp 9 zeroed {s9:.3}; want about 40%");
        assert!(s9 > s7 + 0.05, "warp 9 zeroed {s9:.3}, not clearly more than warp 7's {s7:.3}");
    }

    /// A tiny dense model: `warp-pack` writes thresholds for all four sites of every layer, they read
    /// back, and on the calibration rows each zeroes its level's share of its site's entries, or more
    /// only where the excess is entries already under 2^-32 (the tiny model's SiLU of large negative
    /// gates underflows: a point mass no threshold can split).
    #[test]
    fn each_threshold_zeroes_its_share_of_its_sites_entries_on_the_calibration_rows() {
        let mut rnd = xorshift(0x0024_7ea1_ca1b_0003);
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, false], 2, 64, 96);
        let tokens: Vec<u32> = (0..48).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        assert_eq!(skip(&net, &Inputs { calib: None, ..Default::default() }).as_deref(), Some("no calibration text (--calib FILE)"));
        assert_eq!(skip(&net, &Inputs { calib: Some(&tokens), ..Default::default() }), None);
        let dir = std::env::temp_dir().join(format!("lemur-teal-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = crate::warp_pack::Fingerprint { bytes: file.len() as u64, hash: 25 };
        let mut w = crate::warp_pack::Writer::create(&path, fp).unwrap();
        w.section(SECTION, |s| fill(&net, &file, &tokens, s)).unwrap();
        w.finish().unwrap();
        let teal = Teal::read(&Sidecar::open(&path, fp).unwrap()).unwrap().expect("the section is there");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!((teal.levels.clone(), teal.tokens), (LEVELS.to_vec(), tokens.len()));
        let floor = (LO as f32).exp2();
        let mut zeroed: BTreeMap<(usize, Site, usize), (usize, usize, usize)> = BTreeMap::new();
        let mut tap = |li: usize, seen: Seen<'_>| {
            if let Seen::Act(site, rows) = seen {
                for level in 0..LEVELS.len() {
                    let n = teal.sparsify(li, site, level, &mut rows.to_vec());
                    let e = zeroed.entry((li, site, level)).or_default();
                    e.0 += n;
                    e.1 += rows.len();
                    e.2 += rows.iter().filter(|v| v.abs() < floor).count();
                }
            }
        };
        net.calibrate(&file, &tokens, crate::warp_pack::CALIB_CHUNK, &mut tap).unwrap();
        assert_eq!(zeroed.len(), 2 * Site::ALL.len() * LEVELS.len(), "every layer, site and level: {:?}", zeroed.keys());
        for ((li, site, level), (n, of, tiny)) in zeroed {
            let (share, want) = (n as f64 / of as f64, LEVELS[level].max(tiny as f64 / of as f64));
            assert!((share - want).abs() < 0.02, "layer {li} {}: level {level} zeroes {share:.3} of its entries, want {want:.3}", site.name());
        }
    }
}
