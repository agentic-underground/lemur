//! The K-scale sidecar (WB04 §4a, for WB10 and WB11): one per-layer, per-kv-head, per-channel
//! centre and scale for a model's keys, fitted once from a calibration text and saved beside the
//! model. With it a prompt rounds each key to the planar int8 cache as it is written, so the
//! prompt's own attention can read the stored planes; without it the scales are only known once
//! the prompt has ended.
//!
//! A static scale is honest only where a key channel's reach does not drift along a document: one
//! scale for every token gives every key the same score-noise variance, which the softmax's
//! normaliser removes. So a fit is refused where a channel's peak moves more than SPREAD_MAX across
//! SEGMENT-token stretches of the calibration text, and the scale carries HEADROOM over the
//! calibration peak so a later document's keys rarely clip.

use crate::planar::{hadamard, KScales, CODE_MAX};
use crate::warp_pack::Hash64;
use std::io::{Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"LEMURKS1";
/// The stretch of calibration text a channel's peak is compared across.
pub const SEGMENT: usize = 4096;
/// The shortest stretch a calibration text shorter than two SEGMENTs is compared across.
pub const MIN_SEGMENT: usize = 1024;
/// The most a channel's peak may differ between two segments (WB04's integrity check 2).
pub const SPREAD_MAX: f32 = 1.25;
/// The scale's margin over the calibration peak.
pub const HEADROOM: f32 = 1.25;
/// A channel whose peak is below this share of its head's largest is too quiet to judge drift by.
const QUIET: f32 = 0.01;

/// A model's K scales, layer by layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Sidecar {
    /// What the scales were fitted for; a run of another model refuses them.
    pub model: String,
    pub hd: usize,
    pub nkv: usize,
    /// Fitted to Hadamard-rotated keys (the rotation sub-gear).
    pub rotate: bool,
    pub layers: Vec<KScales>,
}

/// One layer's keys, `positions × nkv × hd` row-major, fitted to a `KScales` with HEADROOM, with
/// its most drifting channel. Err where the median channel's peak drifts past SPREAD_MAX between
/// segments, or for a text too short to have two segments.
pub fn fit_layer(layer: usize, keys: &[f32], hd: usize, nkv: usize, rotate: bool) -> Result<(KScales, Worst), String> {
    let kvd = nkv * hd;
    let n = keys.len() / kvd;
    if n < 2 * MIN_SEGMENT {
        return Err(format!(
            "layer {layer}: the calibration text has {n} positions; a static K scale needs at least {} to show its keys do not drift",
            2 * MIN_SEGMENT
        ));
    }
    let seg_len = SEGMENT.min(n / 2);
    let segments = n / seg_len;
    let rows: Vec<f32> = turned(&keys[..n * kvd], hd, rotate);
    let mut sum = vec![0.0f64; kvd];
    for r in rows.chunks_exact(kvd) {
        sum.iter_mut().zip(r).for_each(|(s, &x)| *s += x as f64);
    }
    let centre: Vec<f32> = sum.iter().map(|s| (s / n as f64) as f32).collect();
    let mut seg_peak = vec![vec![0.0f32; kvd]; segments];
    let mut peak = vec![0.0f32; kvd];
    for (pos, r) in rows.chunks_exact(kvd).enumerate() {
        let seg = (pos / seg_len).min(segments - 1);
        let dev: Vec<f32> = r.iter().zip(&centre).map(|(&x, &c)| x - c).collect();
        for (i, &di) in dev.iter().enumerate() {
            // Unrotated, RoPE turns channels c and c + hd/2 of a head together, further the later the
            // position: their radius is what a longer document keeps, so both are scaled by it.
            let d = if rotate {
                di.abs()
            } else {
                let half = hd / 2;
                let j = if i % hd < half { i + half } else { i - half };
                di.hypot(dev[j])
            };
            peak[i] = peak[i].max(d);
            seg_peak[seg][i] = seg_peak[seg][i].max(d);
        }
    }
    let mut spreads = Vec::with_capacity(kvd);
    let mut worst = Worst { layer, head: 0, channel: 0, spread: 1.0 };
    for h in 0..nkv {
        let loud = peak[h * hd..(h + 1) * hd].iter().cloned().fold(0.0f32, f32::max);
        for c in 0..hd {
            let i = h * hd + c;
            if peak[i] < QUIET * loud {
                continue;
            }
            let (lo, hi) = seg_peak.iter().fold((f32::MAX, 0.0f32), |(lo, hi), s| (lo.min(s[i]), hi.max(s[i])));
            let spread = hi / lo.max(f32::MIN_POSITIVE);
            if spread > worst.spread {
                worst = Worst { layer, head: h, channel: c, spread };
            }
            spreads.push(spread);
        }
    }
    spreads.sort_by(f32::total_cmp);
    let median = spreads.get(spreads.len() / 2).copied().unwrap_or(1.0);
    if median > SPREAD_MAX {
        return Err(format!(
            "layer {layer}: the median key channel's peak moves {median:.2}x between {seg_len}-position segments of the calibration text, past {SPREAD_MAX}x (the census's WB04 static K scale rule), so one static K scale would bias its scores; worst kv head {} channel {} at {:.2}x",
            worst.head, worst.channel, worst.spread
        ));
    }
    let scale = peak.iter().map(|&p| if p > 0.0 { p * HEADROOM / CODE_MAX } else { 1.0 }).collect();
    Ok((KScales { centre, scale }, worst))
}

/// A layer's key channel whose peak moves most between segments of the calibration text: reported,
/// not refused, as the census's rule reads the median.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Worst {
    pub layer: usize,
    pub head: usize,
    pub channel: usize,
    pub spread: f32,
}

/// `keys` with each head's `hd` channels Hadamard-rotated when `rotate`, as the planar cache rounds them.
fn turned(keys: &[f32], hd: usize, rotate: bool) -> Vec<f32> {
    let mut k = keys.to_vec();
    if rotate {
        k.chunks_exact_mut(hd).for_each(hadamard);
    }
    k
}

/// A sidecar for `model` fitted to every layer of a dump of the calibration text, with each layer's
/// most drifting channel.
pub fn fit_dump(d: &crate::census::Dump, model: &str, rotate: bool) -> Result<(Sidecar, Vec<Worst>), String> {
    let fits = (0..d.layers).map(|li| fit_layer(li, &layer_keys(d, li)?, d.hd, d.n_kv, rotate)).collect::<Result<Vec<_>, _>>()?;
    let (layers, worst) = fits.into_iter().unzip();
    Ok((Sidecar { model: model.to_string(), hd: d.hd, nkv: d.n_kv, rotate, layers }, worst))
}

/// Layer `li`'s keys from dump `d`, `positions × n_kv × hd` row-major.
fn layer_keys(d: &crate::census::Dump, li: usize) -> Result<Vec<f32>, String> {
    let heads = (0..d.n_kv).map(|h| d.head("k", li, h)).collect::<Result<Vec<_>, _>>()?;
    let mut k = Vec::with_capacity(d.positions * d.n_kv * d.hd);
    for t in 0..d.positions {
        for h in &heads {
            k.extend_from_slice(&h[t * d.hd..(t + 1) * d.hd]);
        }
    }
    Ok(k)
}

impl Sidecar {
    /// Each layer's clip rate on the keys of dump `d`, a document other than the calibration text.
    pub fn clip_rates(&self, d: &crate::census::Dump) -> Result<Vec<f64>, String> {
        if (d.layers, d.n_kv, d.hd) != (self.layers.len(), self.nkv, self.hd) {
            return Err(format!(
                "the dump has {} layers of {} kv heads of {}, the sidecar {} of {} of {}",
                d.layers,
                d.n_kv,
                d.hd,
                self.layers.len(),
                self.nkv,
                self.hd
            ));
        }
        (0..d.layers).map(|li| Ok(self.clip_rate(li, &layer_keys(d, li)?))).collect()
    }

    /// The share of `keys`' values (`positions × nkv × hd`) that clip under layer `layer`'s scales.
    pub fn clip_rate(&self, layer: usize, keys: &[f32]) -> f64 {
        let s = &self.layers[layer];
        let kvd = self.nkv * self.hd;
        let rows = turned(&keys[..keys.len() / kvd * kvd], self.hd, self.rotate);
        let clipped = rows.chunks_exact(kvd).flat_map(|r| r.iter().zip(s.centre.iter().zip(&s.scale))).filter(|(&x, (&c, &d))| ((x - c) / d).round().abs() > CODE_MAX).count();
        clipped as f64 / rows.len().max(1) as f64
    }

    fn header(&self) -> String {
        serde_json::json!({ "model": self.model, "hd": self.hd, "nkv": self.nkv, "rotate": self.rotate, "layers": self.layers.len() }).to_string()
    }

    /// Writes the sidecar to `path` through `path.tmp`, then renames it: magic, the header's length
    /// and JSON, each layer's centres then scales as little-endian f32, and a hash of all of it.
    pub fn write(&self, path: &Path) -> Result<(), String> {
        let head = self.header();
        let mut b = Vec::with_capacity(16 + head.len() + self.layers.len() * self.nkv * self.hd * 8);
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&(head.len() as u32).to_le_bytes());
        b.extend_from_slice(head.as_bytes());
        for l in &self.layers {
            for x in l.centre.iter().chain(&l.scale) {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        let mut h = Hash64::new();
        h.update(&b);
        b.extend_from_slice(&h.finish().to_le_bytes());
        let tmp = path.with_extension("tmp");
        let put = || -> std::io::Result<()> {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&b)?;
            f.sync_all()?;
            std::fs::rename(&tmp, path)
        };
        put().map_err(|e| format!("the K-scale sidecar {} was not written: {e}", path.display()))
    }

    /// Reads a sidecar for `model`; Err for a file that is not one, is damaged, or is another model's.
    pub fn read(path: &Path, model: &str) -> Result<Sidecar, String> {
        let at = path.display();
        let mut b = Vec::new();
        std::fs::File::open(path).and_then(|mut f| f.read_to_end(&mut b)).map_err(|e| format!("the K-scale sidecar {at} cannot be read: {e}"))?;
        if b.len() < 12 || &b[..8] != MAGIC {
            return Err(format!("{at} is not a K-scale sidecar"));
        }
        let damaged = || format!("the K-scale sidecar {at} is damaged; fit it again");
        let hl = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        let head: serde_json::Value = b.get(12..12 + hl).and_then(|h| serde_json::from_slice(h).ok()).ok_or_else(damaged)?;
        let num = |k: &str| head[k].as_u64().map(|v| v as usize).ok_or_else(damaged);
        let (hd, nkv, nl) = (num("hd")?, num("nkv")?, num("layers")?);
        let kvd = nkv * hd;
        let body = 12 + hl + nl * kvd * 8;
        if b.len() != body + 8 {
            return Err(damaged());
        }
        let mut h = Hash64::new();
        h.update(&b[..body]);
        if h.finish().to_le_bytes() != b[body..] {
            return Err(damaged());
        }
        let fitted = head["model"].as_str().ok_or_else(damaged)?;
        if fitted != model {
            return Err(format!("the K-scale sidecar {at} was fitted for {fitted} (this run's model is {model})"));
        }
        let f32s = |from: usize| -> Vec<f32> { b[from..from + kvd * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        let layers = (0..nl).map(|l| {
            let at = 12 + hl + l * kvd * 8;
            KScales { centre: f32s(at), scale: f32s(at + kvd * 4) }
        });
        Ok(Sidecar { model: model.to_string(), hd, nkv, rotate: head["rotate"].as_bool().ok_or_else(damaged)?, layers: layers.collect() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(mut s: u64) -> impl FnMut() -> f32 {
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
    }

    /// `n` positions of keys whose channel `c` reaches about `reach(c, pos)`.
    fn keys(n: usize, nkv: usize, hd: usize, seed: u64, reach: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        let mut r = xorshift(seed);
        let mut k = vec![0.0f32; n * nkv * hd];
        for (i, x) in k.iter_mut().enumerate() {
            let (pos, c) = (i / (nkv * hd), i % hd);
            *x = 0.3 + r() * reach(c, pos);
        }
        k
    }

    #[test]
    fn a_steady_calibration_text_fits_scales_a_second_document_barely_clips() {
        let (hd, nkv, n) = (64, 2, 3 * SEGMENT);
        // Channel 5 is ten times as wide as the rest, all along the text.
        let reach = |c: usize, _| if c == 5 { 10.0 } else { 1.0 };
        let k = keys(n, nkv, hd, 0x5ca1e, reach);
        let (s, _) = fit_layer(0, &k, hd, nkv, false).expect("a steady text fits");
        assert_eq!((s.centre.len(), s.scale.len()), (nkv * hd, nkv * hd));
        assert!((s.centre[0] - 0.3).abs() < 0.02, "the centre is the channel's mean: {}", s.centre[0]);
        // Channel 5 is RoPE's pair of 37: their radius reaches hypot(10, 1), against hypot(1, 1) for 4 and 36.
        let wide = 10.0f32.hypot(1.0) / 2.0f32.sqrt();
        assert!((s.scale[5] / s.scale[4] - wide).abs() < 0.4, "a wide pair gets a wide scale: {} against {}", s.scale[5], s.scale[4]);
        assert_eq!(s.scale[5], s.scale[37], "a pair shares its scale");
        assert!(s.scale[4] * CODE_MAX >= 1.0 * HEADROOM * 0.95, "the scale carries headroom over the peak: {}", s.scale[4] * CODE_MAX);
        let side = Sidecar { model: "m".into(), hd, nkv, rotate: false, layers: vec![s] };
        let other = keys(SEGMENT, nkv, hd, 0xd0c2, reach);
        assert!(side.clip_rate(0, &other) <= 1e-4, "a second document clips {}", side.clip_rate(0, &other));
        // A document twice as wide clips: the rate is what a run reports.
        let wide = keys(SEGMENT, nkv, hd, 0xd0c3, |c, _| 2.0 * reach(c, 0));
        assert!(side.clip_rate(0, &wide) > 0.1, "keys twice the calibration reach clip {}", side.clip_rate(0, &wide));
    }

    #[test]
    fn a_channel_whose_reach_drifts_along_the_calibration_text_refuses_the_static_scale() {
        let (hd, nkv, n) = (64, 2, 3 * SEGMENT);
        // Every channel doubles its reach in the last segment: the layer's median spread is 2x.
        let k = keys(n, nkv, hd, 0xd21f7, |_, pos| if pos >= 2 * SEGMENT { 2.0 } else { 1.0 });
        let e = fit_layer(7, &k, hd, nkv, false).expect_err("a drifting layer refuses a static scale");
        assert!(e.contains("layer 7") && e.contains("median"), "the refusal names the layer and the rule: {e}");
        // One channel drifting is the census's rule too: the layer fits, and the worst is named.
        let one = keys(n, nkv, hd, 0xd21f8, |c, pos| if c == 9 && pos >= 2 * SEGMENT { 2.0 } else { 1.0 });
        let (_, worst) = fit_layer(7, &one, hd, nkv, false).expect("one drifting channel does not refuse the layer");
        assert_eq!(worst.channel, 9, "{worst:?}");
        // Its RoPE pair is channel 41: the pair's radius goes from hypot(1, 1) to hypot(2, 1).
        assert!(worst.spread > 1.5, "{worst:?}");
        // The pinned calibration text is about 8,000 tokens: it fits, in stretches shorter than SEGMENT.
        let calib = keys(7_900, nkv, hd, 1, |_, _| 1.0);
        fit_layer(0, &calib, hd, nkv, false).expect("a steady 7,900-position text fits");
        let drifting = keys(7_900, nkv, hd, 2, |_, pos| if pos >= 6_000 { 2.0 } else { 1.0 });
        assert!(fit_layer(0, &drifting, hd, nkv, false).is_err(), "drift in a short text is still seen");
        let short = keys(2 * MIN_SEGMENT - 1, nkv, hd, 1, |_, _| 1.0);
        let e = fit_layer(0, &short, hd, nkv, false).expect_err("under two stretches cannot show drift");
        assert!(e.contains(&(2 * MIN_SEGMENT).to_string()), "{e}");
    }

    /// A dump as `LEMUR_DUMP_ATTN` writes it: `layers` layers of `n` positions, keys from `keys`.
    fn dump(tag: &str, n: usize, layers: usize, nkv: usize, hd: usize) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("lemur-kscales-dump-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let meta = serde_json::json!({ "positions": n, "layers": layers, "n_head": 2 * nkv, "n_kv": nkv, "head_dim": hd, "scale": 0.125, "tiles": [], "tile_rows": 0 });
        std::fs::write(dir.join("meta.json"), meta.to_string()).unwrap();
        for li in 0..layers {
            // Layer li's channel c of head h reaches 1 + c + 7h + li: every head and layer its own scale.
            let k = keys(n, nkv, hd, 9 + li as u64, |_, _| 1.0);
            let k: Vec<f32> = k.iter().enumerate().map(|(i, x)| x * (1 + i % (nkv * hd) + li) as f32).collect();
            let bytes: Vec<u8> = k.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect();
            std::fs::write(dir.join(format!("k.L{li:02}.f16")), &bytes).unwrap();
            std::fs::write(dir.join(format!("v.L{li:02}.f16")), &bytes).unwrap();
        }
        dir
    }

    #[test]
    fn a_dump_of_the_calibration_text_fits_every_layer_and_heads_keep_their_own_scales() {
        let (n, layers, nkv, hd) = (2 * SEGMENT, 3, 2, 16);
        let dir = dump("fit", n, layers, nkv, hd);
        let d = crate::census::Dump::open(&dir).unwrap();
        let (side, worst) = fit_dump(&d, "m@1", false).expect("a steady dump fits");
        assert_eq!(worst.iter().map(|w| w.layer).collect::<Vec<_>>(), (0..layers).collect::<Vec<_>>());
        assert_eq!((side.model.as_str(), side.hd, side.nkv, side.layers.len()), ("m@1", hd, nkv, layers));
        // Layer 2, head 1's pair (0, 8) is the dump's (hd, hd + 8), reaching (hd + 3, hd + 11); head 0's
        // reaches (3, 11). Reading the heads the wrong way round gives the inverse ratio.
        let s = &side.layers[2].scale;
        let want = ((hd + 3) as f32).hypot((hd + 11) as f32) / 3.0f32.hypot(11.0);
        assert!((s[hd] / s[0] - want).abs() < 0.15, "head 1 is read as head 1: {} against {}, want {want}", s[hd], s[0]);
        let rates = side.clip_rates(&d).unwrap();
        assert_eq!(rates.len(), layers);
        assert!(rates.iter().all(|&r| r == 0.0), "the dump it was fitted to never clips: {rates:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_rope_pair_turning_along_the_text_is_not_drift_but_a_pair_growing_is() {
        let (hd, nkv, n) = (16, 1, 3 * SEGMENT);
        // Pair (3, 11) turns at 1e-3 rad a token with radius `r(pos)`, as RoPE turns a key; the rest is still.
        let turning = |r: &dyn Fn(usize) -> f32| -> Vec<f32> {
            let mut k = keys(n, nkv, hd, 0xa0e, |_, _| 1.0);
            for pos in 0..n {
                let (s, c) = (pos as f32 * 1e-3).sin_cos();
                k[pos * hd + 3] = r(pos) * c;
                k[pos * hd + 11] = r(pos) * s;
            }
            k
        };
        let steady = turning(&|_| 4.0);
        let (s, worst) = fit_layer(0, &steady, hd, nkv, false).expect("a pair turning at a steady radius fits");
        assert!(![3, 11].contains(&worst.channel) || worst.spread < SPREAD_MAX, "a pair turning is not drift: {worst:?}");
        assert_eq!(s.scale[3], s.scale[11], "both channels of a pair share its scale");
        let side = Sidecar { model: "m".into(), hd, nkv, rotate: false, layers: vec![s] };
        // Further along a longer document the pair has turned on: the same radius never clips.
        let later: Vec<f32> = (0..SEGMENT)
            .flat_map(|t| {
                let (s, c) = ((t as f32 * 1e-3) + 2.0).sin_cos();
                let mut row = vec![0.3f32; hd];
                row[3] = 4.0 * c;
                row[11] = 4.0 * s;
                row
            })
            .collect();
        assert_eq!(side.clip_rate(0, &later), 0.0, "a pair turned further clips nothing");
        let growing = turning(&|pos| if pos >= 2 * SEGMENT { 8.0 } else { 4.0 });
        let (_, worst) = fit_layer(0, &growing, hd, nkv, false).expect("one pair drifting does not refuse the layer");
        assert!([3, 11].contains(&worst.channel) && worst.spread > 1.8, "a pair whose radius doubles is the worst drift: {worst:?}");
    }

    #[test]
    fn rotated_scales_code_the_rotated_keys() {
        let (hd, nkv, n) = (64, 1, 2 * SEGMENT);
        // One spiky channel: rotation spreads it over all 64, so the rotated scales are flatter.
        let k = keys(n, nkv, hd, 0x707, |c, _| if c == 3 { 16.0 } else { 1.0 });
        let plain = fit_layer(0, &k, hd, nkv, false).unwrap().0;
        let turned = fit_layer(0, &k, hd, nkv, true).unwrap().0;
        let ratio = |s: &KScales| s.scale.iter().cloned().fold(0.0f32, f32::max) / s.scale.iter().cloned().fold(f32::MAX, f32::min);
        assert!(ratio(&turned) < ratio(&plain) / 2.0, "rotation flattens the scales: {} against {}", ratio(&turned), ratio(&plain));
        let side = Sidecar { model: "m".into(), hd, nkv, rotate: true, layers: vec![turned] };
        assert!(side.clip_rate(0, &k[..SEGMENT * hd]) <= 1e-4, "rotated keys under rotated scales clip {}", side.clip_rate(0, &k[..SEGMENT * hd]));
    }

    #[test]
    fn a_sidecar_reads_back_as_written_and_refuses_another_model_or_damage() {
        let dir = std::env::temp_dir().join(format!("lemur-kscales-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.kscales");
        let layer = |s: f32| KScales { centre: (0..8).map(|i| i as f32 * s).collect(), scale: (0..8).map(|i| 0.01 + i as f32 * s).collect() };
        let side = Sidecar { model: "qwen3-0.6b@abc".into(), hd: 4, nkv: 2, rotate: true, layers: vec![layer(0.5), layer(0.25)] };
        side.write(&path).unwrap();
        assert_eq!(Sidecar::read(&path, "qwen3-0.6b@abc").unwrap(), side);
        let e = Sidecar::read(&path, "qwen3-30b@def").unwrap_err();
        assert!(e.contains("qwen3-0.6b@abc") && e.contains("qwen3-30b@def"), "names both models: {e}");
        let mut b = std::fs::read(&path).unwrap();
        let at = b.len() - 12;
        b[at] ^= 1;
        std::fs::write(&path, &b).unwrap();
        assert!(Sidecar::read(&path, "qwen3-0.6b@abc").unwrap_err().contains("damaged"));
        std::fs::write(&path, b"not a sidecar at all").unwrap();
        assert!(Sidecar::read(&path, "qwen3-0.6b@abc").unwrap_err().contains("not a K-scale sidecar"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
