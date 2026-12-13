//! Decode attention over the planar cache, read coarsely first (docs/part-b/design-warp.md §4b), in
//! plain Rust: what a run's CPU layers compute, and the reference a card kernel is held to.
//!
//! Every key is scored from K's high plane. The near set (the fewest 16-token pages holding
//! estimated mass 1 - eps, a guard band, the first page and the recent window) is then read at full
//! int8; every other key still contributes, at 4 bits or through its page's mean.

use crate::planar::{Planes, PAGE};

/// Tokens before the one decoded that are always read at full int8.
pub const WINDOW: usize = 1024;
/// WB06's audit: the output's distance from the full int8 read's as a share of that read's largest
/// component. The near set's true int8 mass is held to 1 - eps, the read's own.
pub const OUT_ERR: f32 = 2e-2;
/// WB09: a reused ranking is redone when the pages it opens hold less estimated mass than this.
pub const RERANK_BELOW: f32 = 1.0 - 3e-2;
/// The variance of a code read without its low nibble: uniform over 16 codes.
const NIBBLE_VAR: f32 = 21.25;

/// Which of the read's gears run, and how hard.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Read {
    /// The near set holds estimated mass 1 - eps (WB06).
    pub eps: f32,
    /// A far page contributes its summed weight times its mean value from the page table (WB07).
    pub far_pages: bool,
    /// The share of pages the coarse pass opens, picked by the page table's mean keys; the rest
    /// contribute as one term each (WB08). None: every page is opened.
    pub open: Option<f32>,
    /// Tokens one ranking serves (WB09); 1 ranks at every token.
    pub reuse: usize,
    pub window: usize,
}

impl Read {
    /// The gears warp `level` asks of `layer`; None below level 4, where both planes are read for
    /// every key. No level ranks pages or keeps a ranking: the census fired WB08's kill line (best
    /// ranker 0.90 recall at 25% of pages on the 30B at 121,808 tokens, against 0.97), and WB09 reuses
    /// WB08's ranking.
    pub fn at(level: u8, _layer: usize) -> Option<Read> {
        if level < 4 {
            return None;
        }
        Some(Read {
            eps: if level >= 10 { 3e-2 } else if level >= 6 { 1e-2 } else { 1e-3 },
            far_pages: level >= 6,
            open: None,
            reuse: 1,
            window: WINDOW,
        })
    }
}

/// One layer's rankings, kept between tokens (WB09): the pages each query head opened.
#[derive(Clone, Debug, Default)]
pub struct Kept {
    open: Vec<Vec<u32>>,
    age: usize,
}

/// What the reads did, summed over (layer, query head, token).
#[derive(Clone, Debug, Default)]
pub struct Tally {
    pub heads: u64,
    pub pages: u64,
    /// Pages the coarse pass scored key by key, and pages read at full int8.
    pub opened: u64,
    pub near: u64,
    /// Bytes of planes and page table read.
    pub bytes: u64,
    /// Rankings made, rankings reused, and reuses cut short by the captured-mass trigger.
    pub reranks: u64,
    pub reused: u64,
    pub triggers: u64,
    /// Reads audited against the full int8 read, and how they fared: near sets holding under
    /// 1 - eps of the true mass, and the least any held.
    pub audited: u64,
    pub near_mass_low: u64,
    pub near_mass_min: f32,
    pub out_err_over: u64,
    pub out_err_max: f32,
    /// WB07: each audited read's page-mean far term against its per-key far term, over the output's norm.
    pub far_err: Vec<f32>,
    /// WB08: the share of the true near set's pages that the ranking opened.
    pub recalls: u64,
    pub recall_min: f32,
    pub recall_sum: f64,
}

impl Tally {
    pub fn join(&mut self, o: &Tally) {
        if o.audited > 0 {
            self.near_mass_min = if self.audited > 0 { self.near_mass_min.min(o.near_mass_min) } else { o.near_mass_min };
        }
        if o.recalls > 0 {
            self.recall_min = if self.recalls > 0 { self.recall_min.min(o.recall_min) } else { o.recall_min };
        }
        self.heads += o.heads;
        self.pages += o.pages;
        self.opened += o.opened;
        self.near += o.near;
        self.bytes += o.bytes;
        self.reranks += o.reranks;
        self.reused += o.reused;
        self.triggers += o.triggers;
        self.audited += o.audited;
        self.near_mass_low += o.near_mass_low;
        self.out_err_over += o.out_err_over;
        self.out_err_max = self.out_err_max.max(o.out_err_max);
        self.far_err.extend_from_slice(&o.far_err);
        self.recalls += o.recalls;
        self.recall_sum += o.recall_sum;
    }

    /// (median, 99th percentile) of the far-term errors audited.
    pub fn far_err_at(&self) -> Option<(f32, f32)> {
        let mut e = self.far_err.clone();
        e.sort_by(f32::total_cmp);
        let at = |q: f64| e[((e.len() - 1) as f64 * q).round() as usize];
        (!e.is_empty()).then(|| (at(0.5), at(0.99)))
    }
}

/// One run's decode reads: the warp level whose gears ran, the layers they ran on, and their tally.
#[derive(Clone, Debug)]
pub struct Ran {
    pub level: u8,
    pub layers: usize,
    /// How many of the layers are the card's.
    pub card: usize,
    pub tally: Tally,
}

impl Ran {
    /// The run's line naming the gears that ran and what they read.
    pub fn line(&self) -> String {
        let t = &self.tally;
        let pct = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
        let mut gears = vec!["near/far (WB06)"];
        let mut said = format!("{:.1}% of pages read at full int8", pct(t.near, t.pages));
        if self.level >= 6 {
            gears.push("far pages as one term (WB07)");
        }
        said += &format!(", {:.1} KiB of cache a head a token", t.bytes as f64 / t.heads.max(1) as f64 / 1024.0);
        format!("lemur: --warp-speed: decode read ran on {} layers ({} on the card) at level {}: {}: {said}", self.layers, self.card, self.level, gears.join(", "))
    }

    /// The lines the sense rail reads under LEMUR_WARP_AUDIT, one a gear that ran.
    pub fn audit_lines(&self) -> Vec<String> {
        let t = &self.tally;
        let mut out = vec![format!(
            "lemur: warp audit: gear=wb06 audited={} near_mass_min={:e} near_mass_low={} eps={:e} out_err_max={:e} out_err_over={}",
            t.audited,
            t.near_mass_min,
            t.near_mass_low,
            Read::at(self.level, usize::MAX).map_or(0.0, |r| r.eps),
            t.out_err_max,
            t.out_err_over
        )];
        if let Some((median, p99)) = t.far_err_at() {
            out.push(format!("lemur: warp audit: gear=wb07 samples={} far_err_median={median:e} far_err_p99={p99:e}", t.far_err.len()));
        }
        out
    }
}

impl Ran {
    /// The card's layers' reads and the CPU's, of one run.
    pub fn join(a: Option<Ran>, b: Option<Ran>) -> Option<Ran> {
        match (a, b) {
            (Some(mut a), Some(b)) => {
                a.tally.join(&b.tally);
                Some(Ran { level: a.level.min(b.level), layers: a.layers + b.layers, card: a.card + b.card, tally: a.tally })
            }
            (a, b) => a.or(b),
        }
    }
}

/// The near pages of `mass` (one entry a page, 0 for a page not opened): the fewest holding
/// `1 - eps` of `total`, then every page within `guard` (a factor) of the last one taken.
fn near_pages(mass: &[f32], total: f32, eps: f32, guard: f32) -> Vec<bool> {
    let mut order: Vec<usize> = (0..mass.len()).filter(|&p| mass[p] > 0.0).collect();
    order.sort_by(|&a, &b| mass[b].total_cmp(&mass[a]).then(a.cmp(&b)));
    let mut near = vec![false; mass.len()];
    let (mut held, mut last) = (0.0f32, f32::INFINITY);
    for &p in &order {
        if held >= (1.0 - eps) * total {
            break;
        }
        near[p] = true;
        held += mass[p];
        last = mass[p];
    }
    order.iter().filter(|&&p| mass[p] * guard >= last).for_each(|&p| near[p] = true);
    near
}

impl Planes {
    /// One decode step's attention over positions `0..n` with `r`'s gears: `q` holds `nh` query heads,
    /// `att` takes as many. `kept` is this layer's, from the token before. With `audit`, each read is
    /// also made in full int8 and compared.
    #[allow(clippy::too_many_arguments)]
    pub fn read(&self, q: &[f32], n: usize, nh: usize, scale: f32, r: &Read, kept: &mut Kept, audit: bool, tally: &mut Tally, att: &mut [f32]) {
        let (nkv, hd) = self.shape();
        let grp = nh / nkv;
        if kept.open.len() != nh {
            *kept = Kept { open: vec![Vec::new(); nh], age: 0 };
        }
        let fresh = kept.age == 0;
        for h in 0..nh {
            let qh = self.query(h / grp, &q[h * hd..(h + 1) * hd], scale);
            self.read_head(h / grp, &qh, n, r, &mut kept.open[h], fresh, audit, tally, &mut att[h * hd..(h + 1) * hd]);
        }
        self.turn_back(att);
        kept.age = (kept.age + 1) % r.reuse.max(1);
    }

    #[allow(clippy::too_many_arguments)]
    fn read_head(&self, kvh: usize, qh: &[f32], n: usize, r: &Read, kept: &mut Vec<u32>, fresh: bool, audit: bool, tally: &mut Tally, out: &mut [f32]) {
        let hd = qh.len();
        let pages = n.div_ceil(PAGE);
        let span = |pg: usize| pg * PAGE..((pg + 1) * PAGE).min(n);
        let always = |pg: usize| pg == 0 || (pg + 1) * PAGE > n.saturating_sub(r.window);
        let dot = |row: &[i8]| qh.iter().zip(row).map(|(a, &b)| a * b as f32).sum::<f32>();
        let mut row = vec![0i8; hd];
        tally.heads += 1;
        tally.pages += pages as u64;

        // A page as one key: its mean key's score, with the page's count folded in.
        let as_one: Option<Vec<f32>> = r.open.map(|_| {
            tally.bytes += (pages * hd) as u64;
            (0..pages).map(|pg| dot(self.page_row(kvh, pg).0) + (span(pg).len() as f32).ln()).collect()
        });
        let rank = |share: f32, s: &[f32]| -> Vec<u32> {
            let mut order: Vec<u32> = (0..pages as u32).collect();
            order.sort_by(|&a, &b| s[b as usize].total_cmp(&s[a as usize]).then(a.cmp(&b)));
            order.truncate((share * pages as f32).ceil() as usize);
            order
        };
        // The coarse pass over the pages `open` marks: every key's score from the high plane, and
        // each page's estimated mass under the best score seen.
        let coarse = |open: &[bool], row: &mut [i8]| -> (Vec<f32>, Vec<f32>, f32) {
            let mut sc = vec![f32::NEG_INFINITY; n];
            for pg in (0..pages).filter(|&pg| open[pg]) {
                for t in span(pg) {
                    self.k_coarse_row(kvh, t, row);
                    sc[t] = dot(row);
                }
            }
            let closed = |pg: usize| as_one.as_ref().map_or(f32::NEG_INFINITY, |s| s[pg]);
            let best = (0..pages).filter(|&pg| !open[pg]).map(closed).chain(sc.iter().copied()).fold(f32::NEG_INFINITY, f32::max);
            let mass = (0..pages).map(|pg| if open[pg] { span(pg).map(|t| (sc[t] - best).exp()).sum() } else { (closed(pg) - best).exp() }).collect();
            (sc, mass, best)
        };
        let opened = |kept: &[u32]| -> Vec<bool> {
            let mut open: Vec<bool> = (0..pages).map(always).collect();
            kept.iter().filter(|&&p| (p as usize) < pages).for_each(|&p| open[p as usize] = true);
            open
        };

        let mut open = vec![true; pages];
        let (mut sc, mass, _) = match (r.open, &as_one) {
            (Some(share), Some(s)) => {
                let reuse = !fresh && !kept.is_empty();
                if !reuse {
                    *kept = rank(share, s);
                    tally.reranks += 1;
                }
                open = opened(kept);
                let mut got = coarse(&open, &mut row);
                let held: f32 = (0..pages).filter(|&pg| open[pg]).map(|pg| got.1[pg]).sum();
                if reuse && held < RERANK_BELOW * got.1.iter().sum::<f32>() {
                    *kept = rank(share, s);
                    tally.triggers += 1;
                    tally.reranks += 1;
                    open = opened(kept);
                    got = coarse(&open, &mut row);
                } else if reuse {
                    tally.reused += 1;
                }
                got
            }
            _ => coarse(&open, &mut row),
        };
        let keys_open: usize = (0..pages).filter(|&pg| open[pg]).map(|pg| span(pg).len()).sum();
        tally.opened += open.iter().filter(|&&o| o).count() as u64;
        tally.bytes += (keys_open * hd / 2) as u64;

        // The near set, among the opened pages.
        let guard = (3.0 * (NIBBLE_VAR * qh.iter().map(|x| x * x).sum::<f32>()).sqrt()).exp();
        let total: f32 = mass.iter().sum();
        let open_mass: Vec<f32> = (0..pages).map(|pg| if open[pg] { mass[pg] } else { 0.0 }).collect();
        let mut near = near_pages(&open_mass, total, r.eps, guard);
        (0..pages).filter(|&pg| always(pg)).for_each(|pg| near[pg] = true);
        tally.near += near.iter().filter(|&&x| x).count() as u64;

        // Full int8 scores for the near set; then one softmax over near, far and closed together.
        for pg in (0..pages).filter(|&pg| near[pg]) {
            for t in span(pg) {
                self.k_row(kvh, t, &mut row);
                sc[t] = dot(&row);
                tally.bytes += (hd / 2) as u64;
            }
        }
        let closed = |pg: usize| as_one.as_ref().map_or(f32::NEG_INFINITY, |s| s[pg]);
        let best = (0..pages).filter(|&pg| !open[pg]).map(closed).chain(sc.iter().copied()).fold(f32::NEG_INFINITY, f32::max);
        out.fill(0.0);
        let (mut z, mut far_pages_term, mut far_keys_term) = (0.0f32, vec![0.0f32; hd], vec![0.0f32; hd]);
        // The opened far pages' share of far_pages_term: what the audit sets beside far_keys_term.
        let mut far_open_term = vec![0.0f32; hd];
        for pg in 0..pages {
            let by_page = !near[pg] && (r.far_pages || !open[pg]);
            let mut held = 0.0f32;
            if !open[pg] {
                held = (closed(pg) - best).exp();
            } else {
                for t in span(pg) {
                    let e = (sc[t] - best).exp();
                    held += e;
                    let w = e * self.v_scale(kvh, t);
                    if near[pg] {
                        self.v_row(kvh, t, &mut row);
                        out.iter_mut().zip(&row).for_each(|(o, &c)| *o += w * c as f32);
                        tally.bytes += hd as u64;
                    } else if !by_page {
                        self.v_coarse_row(kvh, t, &mut row);
                        out.iter_mut().zip(&row).for_each(|(o, &c)| *o += w * c as f32);
                        tally.bytes += (hd / 2) as u64;
                    } else if audit {
                        // Read only to audit the page's one term against its keys' own values.
                        self.v_row(kvh, t, &mut row);
                        far_keys_term.iter_mut().zip(&row).for_each(|(o, &c)| *o += w * c as f32);
                    }
                }
            }
            z += held;
            if by_page {
                let (_, pv, ps) = self.page_row(kvh, pg);
                far_pages_term.iter_mut().zip(pv).for_each(|(o, &c)| *o += held * ps * c as f32);
                if open[pg] && audit {
                    far_open_term.iter_mut().zip(pv).for_each(|(o, &c)| *o += held * ps * c as f32);
                }
                tally.bytes += hd as u64;
            }
        }
        out.iter_mut().zip(&far_pages_term).for_each(|(o, f)| *o = (*o + f) / z);

        if audit {
            self.audit_head(kvh, qh, n, r, &open, &near, out, (&far_open_term, &far_keys_term, z), tally);
        }
    }

    /// The read just made against the full int8 read of the same query: the near set's true mass,
    /// the output's error, the far term's error (WB07) and the ranking's recall (WB08).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn audit_head(&self, kvh: usize, qh: &[f32], n: usize, r: &Read, open: &[bool], near: &[bool], out: &[f32], far: (&[f32], &[f32], f32), tally: &mut Tally) {
        let hd = qh.len();
        let pages = n.div_ceil(PAGE);
        let dot = |row: &[i8]| qh.iter().zip(row).map(|(a, &b)| a * b as f32).sum::<f32>();
        let mut row = vec![0i8; hd];
        let mut p: Vec<f32> = (0..n)
            .map(|t| {
                self.k_row(kvh, t, &mut row);
                dot(&row)
            })
            .collect();
        crate::planar::weights(&mut p);
        let mut full = vec![0.0f32; hd];
        for (t, w) in p.iter().enumerate() {
            self.v_row(kvh, t, &mut row);
            let w = w * self.v_scale(kvh, t);
            full.iter_mut().zip(&row).for_each(|(o, &c)| *o += w * c as f32);
        }
        let near_mass: f32 = (0..n).filter(|t| near[t / PAGE]).map(|t| p[t]).sum();
        let top = full.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let err = out.iter().zip(&full).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / top.max(f32::MIN_POSITIVE);
        tally.near_mass_min = if tally.audited > 0 { tally.near_mass_min.min(near_mass) } else { near_mass };
        tally.audited += 1;
        tally.near_mass_low += (near_mass < 1.0 - r.eps) as u64;
        tally.out_err_over += (err > OUT_ERR) as u64;
        tally.out_err_max = tally.out_err_max.max(err);
        if r.far_pages {
            let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt().max(f32::MIN_POSITIVE);
            let diff = far.0.iter().zip(far.1).map(|(a, b)| ((a - b) / far.2).powi(2)).sum::<f32>().sqrt();
            tally.far_err.push(diff / norm);
        }
        if r.open.is_some() {
            // The near set a coarse pass over every page would have found.
            let mut best = f32::NEG_INFINITY;
            let sc: Vec<f32> = (0..n)
                .map(|t| {
                    self.k_coarse_row(kvh, t, &mut row);
                    let s = dot(&row);
                    best = best.max(s);
                    s
                })
                .collect();
            let mass: Vec<f32> = (0..pages).map(|pg| (pg * PAGE..((pg + 1) * PAGE).min(n)).map(|t| (sc[t] - best).exp()).sum()).collect();
            let guard = (3.0 * (NIBBLE_VAR * qh.iter().map(|x| x * x).sum::<f32>()).sqrt()).exp();
            let truly = near_pages(&mass, mass.iter().sum(), r.eps, guard);
            let (want, got) = (truly.iter().filter(|&&x| x).count(), (0..pages).filter(|&pg| truly[pg] && open[pg]).count());
            let recall = got as f32 / want.max(1) as f32;
            tally.recall_min = if tally.recalls > 0 { tally.recall_min.min(recall) } else { recall };
            tally.recalls += 1;
            tally.recall_sum += recall as f64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planar::tests::{planes_of, rnd};
    use crate::planar::Gears;

    const HD: usize = 128;
    const SCALE: f32 = 0.088_388_35;

    /// `n` keys and values for `nkv` heads, and `nh` query heads: head h's query is `c` times the
    /// key at `at[h]`, so that key outscores the rest by about `c * 3.8` with the rest spread `c / 3`.
    fn needles(n: usize, nkv: usize, nh: usize, c: f32, at: &[usize], seed: u64) -> (Planes, Vec<f32>) {
        let mut f = rnd(seed);
        let k: Vec<f32> = (0..n * nkv * HD).map(|_| f()).collect();
        let v: Vec<f32> = (0..n * nkv * HD).map(|_| f() * 2.0).collect();
        let grp = nh / nkv;
        let q = (0..nh).flat_map(|h| k[(at[h] * nkv + h / grp) * HD..][..HD].iter().map(|x| x * c).collect::<Vec<f32>>()).collect();
        (planes_of(&k, &v, nkv, HD, n + 16, Gears::default()), q)
    }

    /// (the read's output, the full int8 read's, the largest distance between them over the full
    /// read's largest component).
    fn against_full(p: &Planes, q: &[f32], n: usize, nh: usize, r: &Read, kept: &mut Kept, audit: bool, tally: &mut Tally) -> f32 {
        let (mut got, mut full) = (vec![0.0f32; nh * HD], vec![0.0f32; nh * HD]);
        p.read(q, n, nh, SCALE, r, kept, audit, tally, &mut got);
        p.attend(q, n, nh, SCALE, &mut full);
        let top = full.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        got.iter().zip(&full).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / top
    }

    const L4: Read = Read { eps: 1e-3, far_pages: false, open: None, reuse: 1, window: 64 };

    #[test]
    fn the_levels_ask_for_the_gears_the_design_places_at_them() {
        assert_eq!(Read::at(3, 5), None);
        assert_eq!(Read::at(4, 5), Some(Read { eps: 1e-3, far_pages: false, open: None, reuse: 1, window: WINDOW }));
        assert_eq!(Read::at(5, 5), Read::at(4, 5));
        assert_eq!(Read::at(6, 5), Some(Read { eps: 1e-2, far_pages: true, open: None, reuse: 1, window: WINDOW }));
        // The census killed page ranking (WB08) and its reuse (WB09): every level above 6 reads as
        // level 6 does, bar level 10's wider eps, so no level ranks or keeps a ranking.
        for level in 7..=10u8 {
            for layer in [0, 1, 5] {
                let eps = if level >= 10 { 3e-2 } else { 1e-2 };
                assert_eq!(Read::at(level, layer), Some(Read { eps, ..Read::at(6, layer).unwrap() }), "level {level}, layer {layer}");
            }
        }
    }

    #[test]
    fn near_far_reads_the_fine_half_only_where_the_weight_is_and_stays_by_the_full_read() {
        let (n, nkv, nh) = (4000usize, 2usize, 4usize);
        // A sharp document: the near set is each head's needle page, the first page and the window.
        let (p, q) = needles(n, nkv, nh, 6.0, &[1000, 2500, 700, 3100], 3);
        let mut tally = Tally::default();
        let err = against_full(&p, &q, n, nh, &L4, &mut Kept::default(), true, &mut tally);
        assert!(err <= OUT_ERR, "a sharp row is {err} of the largest output from the full read");
        assert_eq!(tally.near, nh as u64 * 6, "needle page, first page and four pages of window: {tally:?}");
        assert_eq!((tally.audited, tally.near_mass_low, tally.out_err_over), (nh as u64, 0, 0), "{tally:?}");
        let full = (nh * n * 2 * HD) as u64;
        assert!(tally.bytes * 10 < full * 6, "read {} of the full read's {full} bytes", tally.bytes);
        // A softer document: more pages are near, every far key still contributes, and the bound holds.
        let (p, q) = needles(n, nkv, nh, 4.0, &[1000, 2500, 700, 3100], 4);
        let mut tally = Tally::default();
        let err = against_full(&p, &q, n, nh, &L4, &mut Kept::default(), true, &mut tally);
        assert!(err <= OUT_ERR, "a softer row is {err} of the largest output from the full read");
        assert_eq!((tally.near_mass_low, tally.out_err_over), (0, 0), "{tally:?}");
        assert!(tally.near > nh as u64 * 6 && tally.near < tally.pages, "{tally:?}");
    }

    #[test]
    fn far_pages_contribute_as_one_term_each_and_fewer_bytes_are_read() {
        let (n, nkv, nh) = (4000usize, 2usize, 4usize);
        let (p, q) = needles(n, nkv, nh, 4.0, &[1000, 2500, 700, 3100], 4);
        let by_key = Read { eps: 1e-2, ..L4 };
        let by_page = Read { far_pages: true, ..by_key };
        let (mut a, mut b) = (Tally::default(), Tally::default());
        against_full(&p, &q, n, nh, &by_key, &mut Kept::default(), false, &mut a);
        let err = against_full(&p, &q, n, nh, &by_page, &mut Kept::default(), true, &mut b);
        assert!(b.bytes < a.bytes, "page terms read {} bytes, per-key far values {}", b.bytes, a.bytes);
        assert!(err <= 3e-2, "{err} of the largest output from the full read");
        let (median, p99) = b.far_err_at().expect("the far term is audited");
        assert!(median <= 0.02 && p99 <= 0.10, "far term off by {median} median, {p99} at the 99th percentile");
    }

    #[test]
    fn ranking_opens_a_quarter_of_the_pages_and_still_finds_the_needle() {
        let (n, nkv, nh) = (4000usize, 2usize, 4usize);
        let (p, q) = needles(n, nkv, nh, 8.0, &[1000, 2500, 700, 3100], 5);
        let r = Read { eps: 1e-2, far_pages: true, open: Some(0.25), ..L4 };
        let mut tally = Tally::default();
        let err = against_full(&p, &q, n, nh, &r, &mut Kept::default(), true, &mut tally);
        let pages = n.div_ceil(PAGE) as u64;
        assert!(tally.opened <= nh as u64 * (pages / 4 + 6), "opened {} of {} pages", tally.opened, tally.pages);
        assert!(err <= OUT_ERR, "{err} of the largest output from the full read");
        assert_eq!((tally.recalls, tally.recall_min), (nh as u64, 1.0), "{tally:?}");
    }

    #[test]
    fn the_audit_holds_a_near_set_to_the_mass_its_own_eps_declares() {
        let (n, nkv, nh) = (4000usize, 2usize, 8usize);
        let (p, q) = needles(n, nkv, nh, 4.0, &[300, 750, 1200, 1650, 2100, 2550, 3000, 3450], 64);
        let r = Read { window: 64, ..Read::at(6, 0).unwrap() };
        let mut tally = Tally::default();
        against_full(&p, &q, n, nh, &r, &mut Kept::default(), true, &mut tally);
        assert!(tally.near_mass_min < 1.0 - 3e-3 && tally.near_mass_min >= 1.0 - r.eps, "a near set under level 4's reach and within level 6's: {tally:?}");
        assert_eq!(tally.near_mass_low, 0, "{tally:?}");
        let line = Ran { level: 6, layers: 1, card: 0, tally }.audit_lines().remove(0);
        assert!(line.contains("near_mass_low=0 eps=1e-2 "), "{line}");
    }

    #[test]
    fn a_ranking_serves_four_tokens_and_is_redone_when_the_query_turns_elsewhere() {
        let (n, c) = (4000usize, 8.0f32);
        let (p, qa) = needles(n, 1, 1, c, &[1000], 6);
        let r = Read { eps: 1e-2, far_pages: true, open: Some(0.25), reuse: 4, window: 64 };
        let (mut kept, mut tally) = (Kept::default(), Tally::default());
        for _ in 0..8 {
            let err = against_full(&p, &qa, n, 1, &r, &mut kept, false, &mut tally);
            assert!(err <= OUT_ERR, "{err}");
        }
        assert_eq!((tally.reranks, tally.reused, tally.triggers), (2, 6, 0), "{tally:?}");
        // The query turns to a key in a page the kept ranking never opened.
        let (mut kept, mut tally) = (Kept::default(), Tally::default());
        against_full(&p, &qa, n, 1, &r, &mut kept, false, &mut tally);
        let elsewhere = (1..n / PAGE - 8).find(|pg| !kept.open[0].contains(&(*pg as u32))).expect("a page not opened");
        let (_, qb) = needles(n, 1, 1, c, &[elsewhere * PAGE + 3], 6);
        let err = against_full(&p, &qb, n, 1, &r, &mut kept, false, &mut tally);
        assert_eq!((tally.reranks, tally.triggers), (2, 1), "{tally:?}");
        assert!(err <= OUT_ERR, "after the trigger the read is {err} of the largest output from the full read");
    }
}
