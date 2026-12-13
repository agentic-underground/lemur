//! WB03's attention census (docs/part-b/design-warp.md §7): what a long document's attention looks
//! like, from one dump of its cache and queries (`LEMUR_DUMP_ATTN`, `gpu::attn_dump_dir`), on the
//! CPU. Every figure is the arithmetic a later gear would do, done exactly on f32, so each gear's
//! kill line is read off this model before its kernel is written.

/// Keys a page of the planar cache's page table covers.
pub const PAGE: usize = 16;
/// Keys a prefill far block covers (FlexPrefill's).
pub const BLOCK: usize = 128;
/// The last keys every gear reads in full.
pub const WINDOW: usize = 1024;
/// Positions a segment of census (h) covers.
pub const SEGMENT: usize = 4096;
/// The mass a near set may leave out, per level: 4, 6 and 10.
pub const EPS: [f32; 3] = [1e-3, 1e-2, 3e-2];
/// The mass a prefill row keeps, per level: 6, 8 and 10.
pub const GAMMA: [f32; 3] = [0.99, 0.95, 0.90];

/// One row's attention weights over `k`'s keys (`hd` each): softmax of `scale` times q·k.
pub fn probs(q: &[f32], k: &[f32], hd: usize, scale: f32) -> Vec<f32> {
    let s: Vec<f32> = k.chunks_exact(hd).map(|key| scale * q.iter().zip(key).map(|(a, b)| a * b).sum::<f32>()).collect();
    let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = s.iter().map(|&x| ((x - m) as f64).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|&x| (x / sum) as f32).collect()
}

/// The weight each page of PAGE keys holds.
pub fn page_mass(p: &[f32]) -> Vec<f32> {
    p.chunks(PAGE).map(|c| c.iter().sum()).collect()
}

/// The fewest pages whose mass reaches the row's whole mass less `eps`, heaviest first.
pub fn near_set(mass: &[f32], eps: f32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..mass.len()).collect();
    order.sort_by(|&a, &b| mass[b].total_cmp(&mass[a]).then(a.cmp(&b)));
    let want = mass.iter().map(|&m| m as f64).sum::<f64>() * (1.0 - eps as f64);
    let (mut got, mut out) = (0.0f64, Vec::new());
    for i in order {
        if got >= want {
            break;
        }
        got += mass[i] as f64;
        out.push(i);
    }
    out
}

/// A way to order pages before any key of them is scored (design-warp.md §4b step 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ranker {
    /// q against the page's mean key.
    Mean,
    /// Quest's bound: per channel, the larger of q times the page's minimum and its maximum.
    Box,
    /// The largest, over the page's keys, of q rotated against the signs of the key rotated.
    Sign,
    /// q against the page's first key.
    Stride,
}

impl Ranker {
    pub const ALL: [Ranker; 4] = [Ranker::Mean, Ranker::Box, Ranker::Sign, Ranker::Stride];

    pub fn name(self) -> &'static str {
        match self {
            Ranker::Mean => "page mean",
            Ranker::Box => "box bound",
            Ranker::Sign => "sign plane",
            Ranker::Stride => "strided sample",
        }
    }

    /// Bytes the ranker reads for one page of one head: an int8 mean, two int8 bounds, a bit a
    /// channel of every key, or one int8 key.
    pub fn bytes(self, hd: usize) -> usize {
        match self {
            Ranker::Mean | Ranker::Stride => hd,
            Ranker::Box => 2 * hd,
            Ranker::Sign => PAGE * hd / 8,
        }
    }
}

/// The normalised fast Walsh-Hadamard transform of `x`, whose length is a power of two: it keeps
/// every inner product, so q rotated against k rotated is q against k. The planar cache's own
/// (`planar::hadamard`) is a second copy on purpose: the census lands without the cache.
pub fn fwht(x: &mut [f32]) {
    let n = x.len();
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let s = 1.0 / (n as f32).sqrt();
    x.iter_mut().for_each(|v| *v *= s);
}

/// `r`'s score for every page of `k` (`hd` a key) against the query `q`: higher is read sooner.
pub fn rank(r: Ranker, q: &[f32], k: &[f32], hd: usize) -> Vec<f32> {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let rotated = |x: &[f32]| {
        let mut y = x.to_vec();
        if hd.is_power_of_two() {
            fwht(&mut y);
        }
        y
    };
    let qr = if r == Ranker::Sign { rotated(q) } else { Vec::new() };
    k.chunks(PAGE * hd)
        .map(|page| {
            let keys = page.chunks_exact(hd);
            match r {
                Ranker::Stride => dot(q, &page[..hd]),
                Ranker::Mean => {
                    let n = keys.len() as f32;
                    (0..hd).map(|c| q[c] * page.iter().skip(c).step_by(hd).sum::<f32>() / n).sum()
                }
                Ranker::Box => (0..hd)
                    .map(|c| {
                        let col = page.iter().skip(c).step_by(hd);
                        let (lo, hi) = col.fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)));
                        (q[c] * lo).max(q[c] * hi)
                    })
                    .sum(),
                Ranker::Sign => keys
                    .map(|key| rotated(key).iter().zip(&qr).map(|(kc, qc)| if *kc < 0.0 { -qc } else { *qc }).sum::<f32>())
                    .fold(f32::NEG_INFINITY, f32::max),
            }
        })
        .collect()
}

/// The share of the `near` pages a ranking keeps when the coarse pass reads its top `share` of pages:
/// the sinks' page and the pages of the last WINDOW keys are read whatever their rank.
pub fn recall(near: &[usize], scores: &[f32], share: f32) -> f32 {
    if near.is_empty() {
        return 1.0;
    }
    let pages = scores.len();
    let mut order: Vec<usize> = (0..pages).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut kept = vec![false; pages];
    for &i in order.iter().take((share * pages as f32).ceil() as usize) {
        kept[i] = true;
    }
    kept[0] = true;
    for k in kept.iter_mut().skip(pages.saturating_sub(WINDOW / PAGE)) {
        *k = true;
    }
    near.iter().filter(|&&i| kept[i]).count() as f32 / near.len() as f32
}

/// The error of WB07's far term on one row: every page outside `near` gives its mass times its mean
/// value in place of its keys' own; the distance from the exact output, over the exact output's norm.
pub fn far_mean_error(p: &[f32], v: &[f32], hd: usize, near: &[usize]) -> f32 {
    let (mut exact, mut approx) = (vec![0.0f64; hd], vec![0.0f64; hd]);
    for (pi, (pp, pv)) in p.chunks(PAGE).zip(v.chunks(PAGE * hd)).enumerate() {
        let mut own = vec![0.0f64; hd];
        let mut mean = vec![0.0f64; hd];
        for (w, key) in pp.iter().zip(pv.chunks_exact(hd)) {
            for c in 0..hd {
                own[c] += *w as f64 * key[c] as f64;
                mean[c] += key[c] as f64 / pp.len() as f64;
            }
        }
        let mass: f64 = pp.iter().map(|&w| w as f64).sum();
        let is_near = near.contains(&pi);
        for c in 0..hd {
            exact[c] += own[c];
            approx[c] += if is_near { own[c] } else { mass * mean[c] };
        }
    }
    let norm = exact.iter().map(|x| x * x).sum::<f64>().sqrt();
    let dist = exact.iter().zip(&approx).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
    if norm == 0.0 { 0.0 } else { (dist / norm) as f32 }
}

/// The share of a prefill row's keys WB11 computes at mass `gamma`: the first BLOCK and the last
/// WINDOW keys always, then far blocks of BLOCK keys, heaviest first, until the kept mass reaches
/// `gamma` of the row's. The blocks are chosen by their true mass, so no selector does better.
pub fn block_density(p: &[f32], gamma: f32) -> f32 {
    let n = p.len();
    if n <= WINDOW + BLOCK {
        return 1.0;
    }
    let band = n - WINDOW;
    let sum = |s: &[f32]| s.iter().map(|&x| x as f64).sum::<f64>();
    let total = sum(p);
    let mut kept_mass = sum(&p[..BLOCK]) + sum(&p[band..]);
    let mut kept_keys = BLOCK + WINDOW;
    let mut far: Vec<(f64, usize)> = p[BLOCK..band].chunks(BLOCK).map(|b| (sum(b), b.len())).collect();
    far.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (mass, keys) in far {
        if kept_mass >= gamma as f64 * total {
            break;
        }
        kept_mass += mass;
        kept_keys += keys;
    }
    kept_keys as f32 / n as f32
}

/// The mass a row puts outside the sinks' page and the last WINDOW keys.
pub fn beyond(p: &[f32]) -> f32 {
    let band = p.len().saturating_sub(WINDOW).max(PAGE.min(p.len()));
    p[PAGE.min(p.len())..band].iter().sum()
}

/// Per channel of one head's keys `k` (`hd` a key): the largest over the smallest, across whole
/// segments of `segment` positions, of the channel's largest distance from its mean over the
/// document. 1 where the document holds under two segments.
pub fn scale_spread(k: &[f32], hd: usize, segment: usize) -> Vec<f32> {
    let n = k.len() / hd;
    let segs = n / segment;
    (0..hd)
        .map(|c| {
            let col = || k.iter().skip(c).step_by(hd);
            let mean = col().map(|&x| x as f64).sum::<f64>() / n.max(1) as f64;
            let peaks: Vec<f64> = (0..segs)
                .map(|s| col().skip(s * segment).take(segment).map(|&x| (x as f64 - mean).abs()).fold(0.0, f64::max))
                .collect();
            let (lo, hi) = peaks.iter().fold((f64::INFINITY, 0.0f64), |(lo, hi), &x| (lo.min(x), hi.max(x)));
            if segs < 2 || lo == 0.0 { 1.0 } else { (hi / lo) as f32 }
        })
        .collect()
}

/// The share of `b`'s pages that are also in `a`: 1 where `b` is empty.
pub fn overlap(a: &[usize], b: &[usize]) -> f32 {
    if b.is_empty() {
        return 1.0;
    }
    b.iter().filter(|i| a.contains(i)).count() as f32 / b.len() as f32
}

/// The quantiser's four gear settings (b) reads, in this order: plain, rotated, dithered, both.
pub const GEAR_SETS: [crate::planar::Gears; 4] = [
    crate::planar::Gears { rotate: false, dither: false },
    crate::planar::Gears { rotate: true, dither: false },
    crate::planar::Gears { rotate: false, dither: true },
    crate::planar::Gears { rotate: true, dither: true },
];

/// (b) What reading only the high plane does to scores: one KV head's keys `k` ([position][hd]) rounded
/// by WB04's quantiser under `g` (its per-channel centre and scale fitted to these keys), each code
/// read as `planar::coarse` of its high nibble, and each query of `qs` scored against them. Per
/// query, the spread of (coarse score - exact score) over the keys, as a share of the spread of the
/// exact scores: 0 is no noise, 1 is noise as large as the signal. A shift every key shares (q·centre)
/// cancels, as softmax cancels it.
pub fn coarse_noise(k: &[f32], hd: usize, g: crate::planar::Gears, layer: usize, kvh: usize, qs: &[&[f32]]) -> Vec<f32> {
    use crate::planar::{coarse, dither, hadamard, round_code, split, KFit};
    let n = k.len() / hd;
    let mut fit = KFit::new(hd, 1, g.rotate);
    k.chunks_exact(hd).for_each(|r| fit.mean(r));
    fit.centred();
    k.chunks_exact(hd).for_each(|r| fit.peak(r));
    let s = fit.scales();
    // Each key as the high plane says it, in the quantiser's (possibly rotated) space.
    let mut exact = vec![0.0f32; n * hd];
    let mut rough = vec![0.0f32; n * hd];
    for t in 0..n {
        let mut row = k[t * hd..(t + 1) * hd].to_vec();
        if g.rotate {
            hadamard(&mut row);
        }
        for c in 0..hd {
            let d = if g.dither { dither(layer, kvh, t, c, 0) } else { 0.0 };
            let (code, _) = round_code((row[c] - s.centre[c]) / s.scale[c], d);
            exact[t * hd + c] = row[c];
            rough[t * hd + c] = coarse(split(code).0) as f32 * s.scale[c] + s.centre[c];
        }
    }
    let spread = |x: &[f64]| {
        let m = x.iter().sum::<f64>() / x.len().max(1) as f64;
        (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / x.len().max(1) as f64).sqrt()
    };
    qs.iter()
        .map(|q| {
            let mut q = q.to_vec();
            if g.rotate {
                hadamard(&mut q);
            }
            let dot = |r: &[f32]| r.iter().zip(&q).map(|(a, b)| f64::from(a * b)).sum::<f64>();
            let (mut se, mut sd) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for t in 0..n {
                let e = dot(&exact[t * hd..(t + 1) * hd]);
                se.push(e);
                sd.push(dot(&rough[t * hd..(t + 1) * hd]) - e);
            }
            let base = spread(&se);
            if base > 0.0 { (spread(&sd) / base) as f32 } else { f32::NAN }
        })
        .collect()
}

/// A dump written under `LEMUR_DUMP_ATTN`: `meta.json`, each layer's cache as `k.L<layer>.f16` and
/// `v.L<layer>.f16` (f16 bits [position][KV head][dim]) and its query tiles
/// `q.L<layer>.p<first row>.f32` (f32 [row][query head][dim], roped, unscaled).
pub struct Dump {
    pub dir: std::path::PathBuf,
    pub positions: usize,
    pub layers: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub scale: f32,
    pub tiles: Vec<usize>,
    pub tile_rows: usize,
}

impl Dump {
    pub fn open(dir: &std::path::Path) -> Result<Dump, String> {
        let path = dir.join("meta.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("census: {}: {e}", path.display()))?;
        let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("census: {}: {e}", path.display()))?;
        let n = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).ok_or_else(|| format!("census: {}: no {k}", path.display()));
        let tiles = v.get("tiles").and_then(|t| t.as_array()).ok_or_else(|| format!("census: {}: no tiles", path.display()))?;
        Ok(Dump {
            dir: dir.to_path_buf(),
            positions: n("positions")?,
            layers: n("layers")?,
            n_head: n("n_head")?,
            n_kv: n("n_kv")?,
            hd: n("head_dim")?,
            scale: v.get("scale").and_then(|x| x.as_f64()).ok_or_else(|| format!("census: {}: no scale", path.display()))? as f32,
            tiles: tiles.iter().filter_map(|t| t.as_u64().map(|t| t as usize)).collect(),
            tile_rows: n("tile_rows")?,
        })
    }

    fn map(&self, name: &str) -> Result<memmap2::Mmap, String> {
        let path = self.dir.join(name);
        let f = std::fs::File::open(&path).map_err(|e| format!("census: {}: {e}", path.display()))?;
        // SAFETY: a dump is written once and read here; nothing truncates it under the map.
        unsafe { memmap2::Mmap::map(&f) }.map_err(|e| format!("census: {}: {e}", path.display()))
    }

    /// One KV head of layer `li`'s K or V (`name` "k" or "v") as f32, [position][dim].
    pub fn head(&self, name: &str, li: usize, kvh: usize) -> Result<Vec<f32>, String> {
        let file = format!("{name}.L{li:02}.f16");
        let map = self.map(&file)?;
        let row = self.n_kv * self.hd * 2;
        if map.len() != self.positions * row {
            return Err(format!("census: {file} holds {} bytes, not {} positions of {row}", map.len(), self.positions));
        }
        let mut out = Vec::with_capacity(self.positions * self.hd);
        for t in 0..self.positions {
            let at = t * row + kvh * self.hd * 2;
            out.extend(map[at..at + self.hd * 2].chunks_exact(2).map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()));
        }
        Ok(out)
    }

    /// Layer `li`'s query rows of the tile starting at row `tile`: f32 [row][query head][dim].
    pub fn tile(&self, li: usize, tile: usize) -> Result<Vec<f32>, String> {
        let map = self.map(&format!("q.L{li:02}.p{tile:06}.f32"))?;
        Ok(map.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }

    /// A sha-free identity of the document for the tables: Hash64 of meta.json and the first
    /// layer's K.
    pub fn hash(&self) -> Result<u64, String> {
        let mut h = crate::warp_pack::Hash64::new();
        h.update(&std::fs::read(self.dir.join("meta.json")).map_err(|e| format!("census: meta.json: {e}"))?);
        h.update(&self.map("k.L00.f16")?);
        Ok(h.finish())
    }
}

/// What a census reads of a dump.
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    /// The last rows of every query tile that are read, consecutive.
    pub rows: usize,
    /// Every `layer_step`-th layer is read.
    pub layer_step: usize,
    /// A row attending fewer keys than this is left out: a short row says nothing of a long document.
    pub min_keys: usize,
}

impl Opts {
    pub fn for_dump(d: &Dump) -> Opts {
        Opts { rows: 4, layer_step: 1, min_keys: (2 * WINDOW).min(d.positions / 2) }
    }
}

/// One layer's samples, one value a (row, query head) unless said.
#[derive(Default)]
pub struct LayerCensus {
    pub layer: usize,
    /// (a) the near set's share of the row's pages, per EPS.
    pub near_share: [Vec<f32>; 3],
    /// (c) recall of the EPS[1] near set, per ranker, at 25% and 12.5% of pages.
    pub recall: [[Vec<f32>; 2]; 4],
    /// (d) the share of a row's EPS[1] near set already in the row before it.
    pub token_overlap: Vec<f32>,
    /// (d) the EPS[1] near pages of the dump's last row, over every head: compared between layers.
    pub last_row_near: Vec<usize>,
    /// (e) the page-mean far term's error with the EPS[1] near set read exactly.
    pub far_err: Vec<f32>,
    /// (f) the share of keys a prefill row computes, per GAMMA.
    pub density: [Vec<f32>; 3],
    /// (g) per KV head, the mean mass beyond the sinks' page and the window.
    pub beyond: Vec<f32>,
    /// (h) per KV head and channel, the spread of K's scale across SEGMENT-position segments.
    pub spread: Vec<f32>,
    /// (b) per `GEAR_SETS` entry, the high plane's score noise for each query of the last tile.
    pub coarse_noise: [Vec<f32>; 4],
}

/// Keys (b) reads of a document: every key up to this many, else an even sample of this many.
pub const NOISE_KEYS: usize = 16_384;

/// The census of layer `li`.
pub fn layer_census(d: &Dump, li: usize, o: Opts) -> Result<LayerCensus, String> {
    use rayon::prelude::*;
    let (hd, grp) = (d.hd, d.n_head / d.n_kv);
    let mut tiles = Vec::new();
    for &t0 in &d.tiles {
        let q = d.tile(li, t0)?;
        let rows = q.len() / (d.n_head * hd);
        tiles.push((t0, rows, q));
    }
    let per_head: Vec<Result<LayerCensus, String>> = (0..d.n_kv)
        .into_par_iter()
        .map(|kvh| {
            let (k, v) = (d.head("k", li, kvh)?, d.head("v", li, kvh)?);
            let mut c = LayerCensus { layer: li, spread: scale_spread(&k, hd, SEGMENT), ..Default::default() };
            let mut far = Vec::new();
            for (t0, rows, q) in &tiles {
                for h in kvh * grp..(kvh + 1) * grp {
                    let mut before: Option<Vec<usize>> = None;
                    for r in rows.saturating_sub(o.rows)..*rows {
                        let n = t0 + r + 1;
                        if n < o.min_keys || n > d.positions {
                            before = None;
                            continue;
                        }
                        let qh = &q[(r * d.n_head + h) * hd..][..hd];
                        let p = probs(qh, &k[..n * hd], hd, d.scale);
                        let mass = page_mass(&p);
                        let near: Vec<Vec<usize>> = EPS.iter().map(|&e| near_set(&mass, e)).collect();
                        for (i, s) in near.iter().enumerate() {
                            c.near_share[i].push(s.len() as f32 / mass.len() as f32);
                        }
                        for (ri, r) in Ranker::ALL.into_iter().enumerate() {
                            let scores = rank(r, qh, &k[..n * hd], hd);
                            c.recall[ri][0].push(recall(&near[1], &scores, 0.25));
                            c.recall[ri][1].push(recall(&near[1], &scores, 0.125));
                        }
                        if let Some(b) = &before {
                            c.token_overlap.push(overlap(b, &near[1]));
                        }
                        c.far_err.push(far_mean_error(&p, &v[..n * hd], hd, &near[1]));
                        for (i, &g) in GAMMA.iter().enumerate() {
                            c.density[i].push(block_density(&p, g));
                        }
                        far.push(beyond(&p));
                        if n == d.positions {
                            c.last_row_near.extend(&near[1]);
                        }
                        before = Some(near.into_iter().nth(1).unwrap());
                    }
                }
            }
            c.beyond = vec![far.iter().sum::<f32>() / far.len().max(1) as f32];
            // (b): the last tile's queries, which read the whole document, against a key sample.
            if let Some((_, rows, q)) = tiles.last() {
                let stride = d.positions.div_ceil(NOISE_KEYS).max(1);
                let keys: Vec<f32> = k[..d.positions * hd].chunks_exact(hd).step_by(stride).flatten().copied().collect();
                let qs: Vec<&[f32]> = (rows.saturating_sub(o.rows)..*rows).flat_map(|r| (kvh * grp..(kvh + 1) * grp).map(move |h| (r, h))).map(|(r, h)| &q[(r * d.n_head + h) * hd..][..hd]).collect();
                for (i, &g) in GEAR_SETS.iter().enumerate() {
                    c.coarse_noise[i] = coarse_noise(&keys, hd, g, li, kvh, &qs);
                }
            }
            Ok(c)
        })
        .collect();
    let mut out = LayerCensus { layer: li, ..Default::default() };
    for c in per_head {
        let c = c?;
        for i in 0..3 {
            out.near_share[i].extend(&c.near_share[i]);
            out.density[i].extend(&c.density[i]);
        }
        for r in 0..4 {
            for s in 0..2 {
                out.recall[r][s].extend(&c.recall[r][s]);
            }
        }
        out.token_overlap.extend(c.token_overlap);
        out.last_row_near.extend(c.last_row_near);
        out.far_err.extend(c.far_err);
        out.beyond.extend(c.beyond);
        out.spread.extend(c.spread);
        for i in 0..4 {
            out.coarse_noise[i].extend(&c.coarse_noise[i]);
        }
    }
    out.last_row_near.sort_unstable();
    out.last_row_near.dedup();
    Ok(out)
}

/// The `q` quantile of `x` (0 the least, 1 the greatest); NaN of nothing.
pub fn quantile(x: &[f32], q: f32) -> f32 {
    if x.is_empty() {
        return f32::NAN;
    }
    let mut s = x.to_vec();
    s.sort_by(f32::total_cmp);
    s[((s.len() - 1) as f32 * q).round() as usize]
}

/// A design kill line read against the census: the item it gates, what the line says, the figure
/// and whether it fired.
pub struct KillLine {
    pub item: &'static str,
    pub line: &'static str,
    pub value: f32,
    pub fired: bool,
}

/// Every kill line the census decides (design-warp.md §7), over the layers censused.
pub fn kill_lines(layers: &[LayerCensus]) -> Vec<KillLine> {
    let all = |f: &dyn Fn(&LayerCensus) -> &Vec<f32>| layers.iter().flat_map(|l| f(l).iter().copied()).collect::<Vec<f32>>();
    let flat_layers = layers.iter().filter(|l| quantile(&l.near_share[1], 0.5) > 0.25).count() as f32 / layers.len().max(1) as f32;
    let near3 = quantile(&all(&|l| &l.near_share[0]), 0.5);
    let far = quantile(&all(&|l| &l.far_err), 0.5);
    let best = (0..4).map(|r| quantile(&all(&|l| &l.recall[r][0]), 0.5)).fold(f32::NEG_INFINITY, f32::max);
    let tok = quantile(&all(&|l| &l.token_overlap), 0.5);
    let dens = quantile(&all(&|l| &l.density[1]), 0.5);
    let spread = quantile(&all(&|l| &l.spread), 0.5);
    let noise = |i: usize| quantile(&all(&|l| &l.coarse_noise[i]), 0.5);
    let (rot, dith) = (noise(0) / noise(1), noise(0) / noise(2));
    let units = all(&|l| &l.beyond);
    let local = units.iter().filter(|&&b| b < 1e-2).count() as f32 / units.len().max(1) as f32;
    vec![
        KillLine { item: "WB06-WB09", line: "the near set for mass 1 - 1e-2 exceeds 25% of pages in most layers: share of layers", value: flat_layers, fired: flat_layers > 0.5 },
        KillLine { item: "WB06", line: "the near set for mass 1 - 1e-3 is above 50% of pages: median share", value: near3, fired: near3 > 0.5 },
        KillLine { item: "WB07", line: "the page-mean term's error is above 5% of the output: median", value: far, fired: far > 0.05 },
        KillLine { item: "WB08", line: "no ranker reaches 97% recall at 25% of pages: best median recall", value: best, fired: best < 0.97 },
        KillLine { item: "WB09", line: "under 80% of the near set carries over to the next token: median", value: tok, fired: tok < 0.80 },
        KillLine { item: "WB11", line: "far-block density above 35% at gamma 0.95: median", value: dens, fired: dens > 0.35 },
        KillLine { item: "WB04 static K scale", line: "per-channel scale spread above 1.25x across 4,096-token segments: median", value: spread, fired: spread > 1.25 },
        KillLine { item: "WB04 rotation", line: "dropped unless rotation lowers the high plane's score noise 1.5x: plain over rotated, median", value: rot, fired: rot < 1.5 },
        KillLine { item: "WB04 dither (score noise)", line: "dither's own line is the attention output's error; on the high plane's score noise it does not halve it: plain over dithered, median", value: dith, fired: dith < 2.0 },
        KillLine { item: "DuoAttention (parked)", line: "revived if 25% of KV-head units hold under 1e-2 of their mass beyond sinks and window: share", value: local, fired: local >= 0.25 },
    ]
}

/// The tables as JSON: the dump's identity, each layer's figures, and the kill lines.
pub fn report(d: &Dump, layers: &[LayerCensus]) -> Result<serde_json::Value, String> {
    use serde_json::json;
    let q = |x: &[f32], p: f32| {
        let v = quantile(x, p);
        if v.is_finite() { json!(v) } else { serde_json::Value::Null }
    };
    let rows: Vec<serde_json::Value> = layers
        .iter()
        .map(|l| {
            let recall: serde_json::Map<String, serde_json::Value> = Ranker::ALL
                .into_iter()
                .enumerate()
                .map(|(i, r)| {
                    let (a, b) = (quantile(&l.recall[i][0], 0.5), quantile(&l.recall[i][1], 0.5));
                    let kib = r.bytes(d.hd) as f32 / 1024.0;
                    (r.name().to_string(), json!({"at_25": q(&l.recall[i][0], 0.5), "at_12.5": q(&l.recall[i][1], 0.5), "bytes_a_page": r.bytes(d.hd),
                        "recall_per_kib_at_25": if a.is_finite() { json!(a / kib) } else { serde_json::Value::Null },
                        "recall_per_kib_at_12.5": if b.is_finite() { json!(b / kib) } else { serde_json::Value::Null }}))
                })
                .collect();
            json!({
                "layer": l.layer,
                "samples": l.far_err.len(),
                "a_near_share": {"1e-3": {"p50": q(&l.near_share[0], 0.5), "p90": q(&l.near_share[0], 0.9)}, "1e-2": {"p50": q(&l.near_share[1], 0.5), "p90": q(&l.near_share[1], 0.9)}, "3e-2": {"p50": q(&l.near_share[2], 0.5), "p90": q(&l.near_share[2], 0.9)}},
                "c_recall": recall,
                "d_token_overlap": {"p50": q(&l.token_overlap, 0.5), "p10": q(&l.token_overlap, 0.1)},
                "e_far_err": {"p50": q(&l.far_err, 0.5), "p99": q(&l.far_err, 0.99)},
                "f_density": {"0.99": q(&l.density[0], 0.5), "0.95": q(&l.density[1], 0.5), "0.90": q(&l.density[2], 0.5)},
                "g_beyond_per_kv_head": l.beyond,
                "b_coarse_noise": {"plain": q(&l.coarse_noise[0], 0.5), "rotated": q(&l.coarse_noise[1], 0.5), "dithered": q(&l.coarse_noise[2], 0.5), "both": q(&l.coarse_noise[3], 0.5)},
                "h_scale_spread": {"p50": q(&l.spread, 0.5), "p99": q(&l.spread, 0.99), "max": q(&l.spread, 1.0), "over_1.25": l.spread.iter().filter(|&&s| s > 1.25).count() as f32 / l.spread.len().max(1) as f32},
            })
        })
        .collect();
    let between: Vec<f32> = layers.windows(2).map(|w| overlap(&w[0].last_row_near, &w[1].last_row_near)).collect();
    let kills: Vec<serde_json::Value> = kill_lines(layers)
        .iter()
        .map(|k| json!({"item": k.item, "line": k.line, "value": if k.value.is_finite() { json!(k.value) } else { serde_json::Value::Null }, "fired": k.fired && k.value.is_finite()}))
        .collect();
    Ok(json!({
        "document_hash": format!("{:016x}", d.hash()?),
        "positions": d.positions, "layers": d.layers, "n_head": d.n_head, "n_kv": d.n_kv, "head_dim": d.hd,
        "page": PAGE, "block": BLOCK, "window": WINDOW, "segment": SEGMENT,
        "per_layer": rows,
        "d_layer_overlap": {"p50": q(&between, 0.5), "p10": q(&between, 0.1)},
        "kill_lines": kills,
    }))
}

/// The census of `dir`'s dump under `o` (None: `Opts::for_dump`), `said` hearing each layer as it ends.
pub fn census(dir: &std::path::Path, o: Option<Opts>, mut said: impl FnMut(&LayerCensus)) -> Result<serde_json::Value, String> {
    let d = Dump::open(dir)?;
    let o = o.unwrap_or_else(|| Opts::for_dump(&d));
    let mut layers = Vec::new();
    for li in (0..d.layers).step_by(o.layer_step.max(1)) {
        let c = layer_census(&d, li, o)?;
        said(&c);
        layers.push(c);
    }
    report(&d, &layers)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    /// `n` keys of `hd` dims: noise of size `noise`, and key `hot` equal to `q` times `gain`.
    fn keys(n: usize, hd: usize, q: &[f32], hot: &[usize], gain: f32, noise: f32, seed: u64) -> Vec<f32> {
        let mut f = rnd(seed);
        let mut k: Vec<f32> = (0..n * hd).map(|_| f() * noise).collect();
        for &t in hot {
            for c in 0..hd {
                k[t * hd + c] = q[c] * gain;
            }
        }
        k
    }

    #[test]
    fn probabilities_sum_to_one_and_peak_on_the_key_the_query_matches() {
        let hd = 8;
        let q: Vec<f32> = (0..hd).map(|c| if c % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let k = keys(100, hd, &q, &[37], 4.0, 0.1, 1);
        let p = probs(&q, &k, hd, 1.0);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(p[37] > 0.99, "{}", p[37]);
    }

    #[test]
    fn the_near_set_is_the_fewest_pages_holding_the_mass() {
        let mut p = vec![0.0f32; 160];
        p[5] = 0.6;
        p[130] = 0.3995;
        p[70] = 0.0005;
        let mass = page_mass(&p);
        assert_eq!(mass.len(), 10);
        assert_eq!(near_set(&mass, 1e-3), vec![0, 8], "0.9995 in two pages");
        assert_eq!(near_set(&mass, 1e-4), vec![0, 8, 4]);
        let flat = page_mass(&vec![1.0 / 160.0; 160]);
        assert_eq!(near_set(&flat, 1e-2).len(), 10, "a flat row needs every page");
    }

    #[test]
    fn every_ranker_puts_the_page_holding_the_matching_key_first() {
        let hd = 128;
        let mut f = rnd(3);
        let q: Vec<f32> = (0..hd).map(|_| f()).collect();
        let k = keys(320, hd, &q, &[16 * 7], 3.0, 0.2, 4);
        for r in [Ranker::Mean, Ranker::Box, Ranker::Sign, Ranker::Stride] {
            let s = rank(r, &q, &k, hd);
            assert_eq!(s.len(), 20);
            let best = (0..20).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap();
            assert_eq!(best, 7, "{r:?}: {s:?}");
        }
    }

    #[test]
    fn the_box_bound_is_no_lower_than_any_key_of_its_page_scores() {
        let hd = 16;
        let mut f = rnd(9);
        let q: Vec<f32> = (0..hd).map(|_| f()).collect();
        let k: Vec<f32> = (0..64 * hd).map(|_| f()).collect();
        let s = rank(Ranker::Box, &q, &k, hd);
        for t in 0..64 {
            let dot: f32 = (0..hd).map(|c| q[c] * k[t * hd + c]).sum();
            assert!(s[t / PAGE] >= dot - 1e-5, "page {} bound {} under key {t}'s {dot}", t / PAGE, s[t / PAGE]);
        }
    }

    #[test]
    fn recall_counts_the_near_pages_a_ranking_keeps_and_always_keeps_sinks_and_window() {
        let pages = 200;
        let mut scores = vec![0.0f32; pages];
        scores[50] = 9.0;
        scores[60] = 8.0;
        // Page 0 (the sinks) and the last WINDOW / PAGE pages are read whatever the ranker says.
        assert_eq!(recall(&[50, 60, 0, 199], &scores, 0.01), 1.0);
        assert_eq!(recall(&[50, 60, 70, 80], &scores, 0.01), 0.5);
    }

    #[test]
    fn the_page_mean_term_is_exact_on_pages_of_one_value_and_wrong_on_a_page_with_a_distinct_one() {
        let (hd, n) = (4, 64);
        let p = vec![1.0 / n as f32; n];
        let mut v: Vec<f32> = (0..n).flat_map(|t| vec![(t / PAGE) as f32 + 1.0; hd]).collect();
        assert!(far_mean_error(&p, &v, hd, &[]) < 1e-6);
        // One key of page 2 holds another value, and the row looks at it alone in that page.
        let mut p2 = vec![0.0f32; n];
        p2[0] = 0.5;
        p2[40] = 0.5;
        for c in 0..hd {
            v[40 * hd + c] = -30.0;
        }
        let e = far_mean_error(&p2, &v, hd, &[0]);
        assert!(e > 0.5, "{e}");
        assert!(far_mean_error(&p2, &v, hd, &[0, 2]) < 1e-6, "a near page is read exactly");
    }

    #[test]
    fn block_density_is_the_band_and_first_block_when_the_mass_is_local_and_grows_with_far_mass() {
        let n = 8 * WINDOW;
        let mut p = vec![0.0f32; n];
        p[n - 3] = 1.0;
        let floor = (WINDOW + BLOCK) as f32 / n as f32;
        assert!((block_density(&p, 0.99) - floor).abs() < 1e-6);
        p[n - 3] = 0.5;
        p[3000] = 0.3;
        p[5000] = 0.2;
        assert!((block_density(&p, 0.95) - (floor + 2.0 * BLOCK as f32 / n as f32)).abs() < 1e-6);
        assert!((block_density(&p, 0.75) - (floor + BLOCK as f32 / n as f32)).abs() < 1e-6);
    }

    #[test]
    fn mass_beyond_sinks_and_window_is_what_sits_between_them() {
        let n = 4 * WINDOW;
        let mut p = vec![0.0f32; n];
        p[2] = 0.25;
        p[n - 10] = 0.5;
        p[2000] = 0.25;
        assert!((beyond(&p) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn a_channel_whose_range_doubles_along_the_document_has_spread_two() {
        let hd = 2;
        let mut k = Vec::new();
        for t in 0..3 * SEGMENT {
            let s = if t % 2 == 0 { 1.0 } else { -1.0 };
            k.extend([s, s * if t >= SEGMENT { 2.0 } else { 1.0 }]);
        }
        let sp = scale_spread(&k, hd, SEGMENT);
        assert!((sp[0] - 1.0).abs() < 1e-6 && (sp[1] - 2.0).abs() < 1e-6, "{sp:?}");
    }

    #[test]
    fn overlap_is_the_share_of_the_second_set_found_in_the_first() {
        assert_eq!(overlap(&[1, 2, 3, 4], &[3, 4, 5, 6]), 0.5);
        assert_eq!(overlap(&[1], &[]), 1.0);
    }

    /// A dump of 2 layers, 1 KV head, 2 query heads of 16 dims and one tile of the last 64 rows:
    /// keys of size `key` (0 makes every row flat), every query equal to key `hot`.
    fn dump(tag: &str, positions: usize, key: f32, hot: usize) -> std::path::PathBuf {
        let (hd, nh) = (16usize, 2usize);
        let dir = std::env::temp_dir().join(format!("lemur-census-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tile = positions - 64;
        let meta = format!("{{\"positions\": {positions}, \"layers\": 2, \"n_head\": {nh}, \"n_kv\": 1, \"head_dim\": {hd}, \"scale\": 0.25, \"tiles\": [{tile}], \"tile_rows\": 64}}");
        std::fs::write(dir.join("meta.json"), meta).unwrap();
        let mut f = rnd(21);
        for li in 0..2 {
            let k: Vec<f32> = (0..positions * hd).map(|_| f() * key).collect();
            let bytes = |x: &[f32]| x.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect::<Vec<u8>>();
            std::fs::write(dir.join(format!("k.L{li:02}.f16")), bytes(&k)).unwrap();
            std::fs::write(dir.join(format!("v.L{li:02}.f16")), bytes(&(0..positions * hd).map(|_| f()).collect::<Vec<f32>>())).unwrap();
            let q: Vec<u8> = (0..64 * nh).flat_map(|_| k[hot * hd..(hot + 1) * hd].iter().flat_map(|v| (v * 40.0).to_le_bytes()).collect::<Vec<u8>>()).collect();
            std::fs::write(dir.join(format!("q.L{li:02}.p{tile:06}.f32")), q).unwrap();
        }
        dir
    }

    fn fired(v: &serde_json::Value, item: &str) -> bool {
        let k = v["kill_lines"].as_array().unwrap().iter().find(|k| k["item"] == item).unwrap_or_else(|| panic!("no kill line for {item}"));
        k["fired"].as_bool().unwrap()
    }

    #[test]
    fn a_dump_whose_rows_look_at_one_far_key_fires_no_decode_kill_line_and_a_flat_one_fires_the_designs() {
        let n = 2 * SEGMENT + 512;
        let sharp = dump("sharp", n, 1.0, 3000);
        let v = census(&sharp, None, |_| {}).unwrap();
        assert_eq!(v["per_layer"].as_array().unwrap().len(), 2);
        assert_eq!(v["per_layer"][0]["samples"], 8, "4 rows of the tile for each of 2 query heads");
        assert!(v["per_layer"][0]["a_near_share"]["1e-2"]["p50"].as_f64().unwrap() < 0.01, "{}", v["per_layer"][0]);
        for item in ["WB06-WB09", "WB06", "WB09", "WB11", "WB04 static K scale"] {
            assert!(!fired(&v, item), "{item} fired on a sharp document: {}", v["kill_lines"]);
        }
        assert_eq!(v["document_hash"].as_str().unwrap().len(), 16);
        let b = &v["per_layer"][0]["b_coarse_noise"];
        assert!(["plain", "rotated", "dithered", "both"].iter().all(|g| b[g].as_f64().is_some_and(|x| x > 0.0)), "(b) not measured per gear: {b}");
        fired(&v, "WB04 rotation");
        let flat = dump("flat", n, 0.0, 3000);
        let v = census(&flat, None, |_| {}).unwrap();
        assert!(fired(&v, "WB06-WB09") && fired(&v, "WB06"), "a flat document fires the design's line: {}", v["kill_lines"]);
        assert!(fired(&v, "WB11"), "and needs nearly every far block: {}", v["kill_lines"]);
        for d in [sharp, flat] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    /// Keys whose one channel carries a large outlier now and then: rounded per channel, that
    /// channel's scale is set by the outlier and its ordinary values fall into one or two codes, so
    /// a query that reads it sees mostly noise. Rotated, the outlier spreads over every channel.
    /// On keys with no such channel rotation buys nothing, and the line reads that too.
    #[test]
    fn rotation_lowers_the_high_planes_score_noise_where_one_channel_has_outliers_and_not_where_none_has() {
        let (hd, n) = (128, 4096);
        let mut r = rnd(0x0b0b);
        let plain: Vec<f32> = (0..n * hd).map(|_| r() - 0.5).collect();
        let mut spiky = plain.clone();
        for t in 0..n {
            spiky[t * hd + 5] = (r() - 0.5) * 0.3 + if t % 97 == 0 { 40.0 } else { 0.0 };
        }
        let q: Vec<f32> = (0..hd).map(|c| if c == 5 { 4.0 } else { r() - 0.5 }).collect();
        let med = |k: &[f32], g| quantile(&coarse_noise(k, hd, g, 0, 0, &[&q]), 0.5);
        let (sp, sr) = (med(&spiky, GEAR_SETS[0]), med(&spiky, GEAR_SETS[1]));
        assert!(sp > 0.0 && sp.is_finite(), "no noise measured on the high plane: {sp}");
        assert!(sp / sr >= 1.5, "rotation did not lower the noise of an outlier channel: plain {sp:.4}, rotated {sr:.4}");
        let (pp, pr) = (med(&plain, GEAR_SETS[0]), med(&plain, GEAR_SETS[1]));
        assert!(pp > 0.0 && (pp / pr) < 1.5, "rotation earned its line on keys with no outlier: plain {pp:.4}, rotated {pr:.4}");
        // The full int8 code is far quieter than its high nibble: the noise is the plane's, not the fit's.
        assert!(pp < 1.0, "the high plane's noise {pp} is as large as the scores themselves");
    }

    #[test]
    fn a_dump_missing_a_layers_cache_is_an_error_naming_the_file() {
        let d = dump("short", 2 * SEGMENT, 1.0, 100);
        std::fs::remove_file(d.join("v.L01.f16")).unwrap();
        let e = census(&d, None, |_| {}).unwrap_err();
        assert!(e.contains("v.L01.f16"), "{e}");
        let _ = std::fs::remove_dir_all(d);
    }
}
