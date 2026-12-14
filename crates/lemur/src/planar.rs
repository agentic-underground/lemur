//! WB04's planar int8 KV cache (docs/part-b/design-warp.md §4a) and its CPU reference: the oracle
//! the card's kernels are held to, and what a CPU layer's decode reads at warp level 3 and up on a
//! long document.
//!
//! Per KV head, K is centred by a constant vector (softmax cancels q·centre) and rounded to int8
//! with one scale a channel, the same for every token, so every key carries the same score noise.
//! V is rounded with one scale a token. Each int8 is kept as two nibbles in two arrays, the high
//! plane and the low plane, so a reader can take the high plane alone. Each page of PAGE positions
//! also keeps the mean of its keys and of its values. Written once and never re-rounded.

use crate::warp_pack::Hash64;

/// Positions a page of the page table covers.
pub const PAGE: usize = 16;
/// The largest magnitude a code takes: -127..=127, so a code and its negation both fit.
pub const CODE_MAX: f32 = 127.0;

/// The quantiser's two sub-gears, each off unless the census earns it (WB03 b).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gears {
    /// Hadamard-rotate K, V and q per head before rounding.
    pub rotate: bool,
    /// Round with a fixed dither keyed by (layer, head, position, channel).
    pub dither: bool,
}

/// The normalised fast Walsh-Hadamard transform of `x`, whose length is a power of two: its own
/// inverse, and it keeps every inner product.
pub fn hadamard(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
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

/// The dither of one value, in [-0.5, 0.5): a hash of where it sits, so the same prompt rounds to
/// the same bytes twice. `salt` tells K (0) from V (1).
pub fn dither(layer: usize, head: usize, pos: usize, ch: usize, salt: u64) -> f32 {
    let mut z = (layer as u64) << 56 ^ (head as u64) << 48 ^ (ch as u64) << 32 ^ pos as u64 ^ salt << 63;
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32 - 0.5
}

/// `x` (already divided by its scale) plus the dither `d`, rounded to a code; true when it clipped.
pub fn round_code(x: f32, d: f32) -> (i8, bool) {
    let r = (x + d).round();
    (r.clamp(-CODE_MAX, CODE_MAX) as i8, r.abs() > CODE_MAX)
}

/// A code as its high and low nibble: `16 * high + low` is the code, high signed in 4 bits.
pub fn split(v: i8) -> (u8, u8) {
    ((v as u8) >> 4, (v as u8) & 15)
}

/// The code of a high and a low nibble.
pub fn join(hi: u8, lo: u8) -> i8 {
    (hi << 4 | lo) as i8
}

/// What the high nibble alone says of a code: the middle of the 16 codes that share it.
pub fn coarse(hi: u8) -> i8 {
    join(hi, 8)
}

/// Scores to weights in place: softmax.
pub fn weights(s: &mut [f32]) {
    let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for x in s.iter_mut() {
        *x = (*x - m).exp();
        sum += *x;
    }
    s.iter_mut().for_each(|x| *x /= sum);
}

/// K's per-head, per-channel centre and scale, `[kvh][hd]` each: `(k - centre) / scale` is the code.
#[derive(Clone, Debug, PartialEq)]
pub struct KScales {
    pub centre: Vec<f32>,
    pub scale: Vec<f32>,
}

/// Fits `KScales` to a document's keys in two passes over them: `mean` every key, `centred`, then
/// `peak` every key. The scale is the largest distance from the centre over CODE_MAX, so no key of
/// the document clips.
pub struct KFit {
    hd: usize,
    rotate: bool,
    n: u64,
    sum: Vec<f64>,
    centre: Vec<f32>,
    peak: Vec<f32>,
}

impl KFit {
    pub fn new(hd: usize, nkv: usize, rotate: bool) -> KFit {
        KFit { hd, rotate, n: 0, sum: vec![0.0; nkv * hd], centre: Vec::new(), peak: vec![0.0; nkv * hd] }
    }

    fn turned(&self, k: &[f32]) -> Vec<f32> {
        let mut k = k.to_vec();
        if self.rotate {
            k.chunks_exact_mut(self.hd).for_each(hadamard);
        }
        k
    }

    /// One position's keys (`nkv * hd`), first pass.
    pub fn mean(&mut self, k: &[f32]) {
        let k = self.turned(k);
        for (s, x) in self.sum.iter_mut().zip(k) {
            *s += x as f64;
        }
        self.n += 1;
    }

    /// Ends the first pass.
    pub fn centred(&mut self) {
        self.centre = self.sum.iter().map(|s| (s / self.n.max(1) as f64) as f32).collect();
    }

    /// One position's keys, second pass.
    pub fn peak(&mut self, k: &[f32]) {
        let k = self.turned(k);
        for ((p, x), c) in self.peak.iter_mut().zip(k).zip(&self.centre) {
            *p = p.max((x - c).abs());
        }
    }

    pub fn scales(self) -> KScales {
        let scale = self.peak.iter().map(|&p| if p > 0.0 { p / CODE_MAX } else { 1.0 }).collect();
        KScales { centre: self.centre, scale }
    }
}

/// What making a session's or a card's cache planar did, summed over the layers it held.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Made {
    pub layers: usize,
    pub positions: usize,
    /// Bytes the planar cache holds, and the bytes of the float cache it replaced.
    pub bytes: u64,
    pub replaced: u64,
    pub clipped: u64,
    pub values: u64,
    /// Every layer's `Planes::hash`, folded together.
    pub hash: u64,
    /// WB05: what the card's ledger said once the cache was planar, where it was read.
    pub resident: Option<Resident>,
}

impl Made {
    pub fn add(&mut self, p: &Planes, replaced: u64) {
        let (c, v) = p.clipped();
        self.layers += 1;
        self.positions = self.positions.max(p.len());
        self.bytes += p.bytes() as u64;
        self.replaced += replaced;
        self.clipped += c;
        self.values += v;
        self.hash = self.hash.rotate_left(7) ^ p.hash();
    }

    /// Both halves of one run's cache: the card's layers and the CPU's.
    pub fn join(self, o: Made) -> Made {
        Made {
            layers: self.layers + o.layers,
            positions: self.positions.max(o.positions),
            bytes: self.bytes + o.bytes,
            replaced: self.replaced + o.replaced,
            clipped: self.clipped + o.clipped,
            values: self.values + o.values,
            hash: self.hash.rotate_left(7) ^ o.hash,
            resident: self.resident.or(o.resident),
        }
    }

    /// The share of codes that clipped (WB04's integrity check 1: at most 1e-4).
    pub fn clip_rate(&self) -> f64 {
        self.clipped as f64 / self.values.max(1) as f64
    }
}

/// Card memory kept free beside a resident model and its planar cache (WB05).
pub const RESIDENT_MARGIN: u64 = 512 << 20;

/// WB05's ledger, read once the cache is planar: whether every expert still off the card fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resident {
    /// They fit beside both planes, with this many bytes left over.
    All { margin: u64 },
    /// They fit only with the low planes freed, which decode then reads no more.
    HighPlane { margin: u64 },
    /// They do not fit even so: both planes stay, and this many more bytes of experts are admitted.
    Short { experts: u64 },
}

/// `free` bytes on the card, `to_admit` bytes of experts not yet on it, `low_planes` bytes the low
/// planes hold, at warp `level`. Freeing the low planes is level 8's loss, so only level 8 and up
/// take it: below 8 the text must not depend on how much of the card was free at load.
pub fn resident(level: u8, free: u64, to_admit: u64, low_planes: u64) -> Resident {
    if free >= to_admit + RESIDENT_MARGIN || to_admit == 0 {
        Resident::All { margin: free - to_admit }
    } else if level >= 8 && free + low_planes >= to_admit + RESIDENT_MARGIN {
        Resident::HighPlane { margin: free + low_planes - to_admit }
    } else {
        Resident::Short { experts: free.saturating_sub(RESIDENT_MARGIN) }
    }
}

/// One layer's planar cache of up to `cap` positions.
pub struct Planes {
    layer: usize,
    hd: usize,
    nkv: usize,
    cap: usize,
    len: usize,
    gears: Gears,
    k: KScales,
    /// Each plane `[kvh][pos][hd / 2]`: a byte holds channel 2j in its low nibble and 2j + 1 in its high.
    k_hi: Vec<u8>,
    k_lo: Vec<u8>,
    v_hi: Vec<u8>,
    v_lo: Vec<u8>,
    /// V's scale, `[kvh][pos]`.
    v_scale: Vec<f32>,
    /// The page table: per head and page, the mean of its keys' codes, and the mean of its values
    /// as codes at the page's own scale. `[kvh][page][hd]`, `[kvh][page]`.
    page_k: Vec<i8>,
    page_v: Vec<i8>,
    page_v_scale: Vec<f32>,
    clipped: u64,
    values: u64,
}

fn nib(plane: &[u8], at: usize, c: usize) -> u8 {
    (plane[at + c / 2] >> (4 * (c & 1))) & 15
}

fn set_nib(plane: &mut [u8], at: usize, c: usize, v: u8) {
    let b = &mut plane[at + c / 2];
    *b = (*b & !(15 << (4 * (c & 1)))) | (v << (4 * (c & 1)));
}

impl Planes {
    pub fn new(layer: usize, hd: usize, nkv: usize, cap: usize, gears: Gears, k: KScales) -> Planes {
        assert!(hd.is_multiple_of(2) && (!gears.rotate || hd.is_power_of_two()), "planar cache: heads of {hd}");
        let plane = || vec![0u8; nkv * cap * hd / 2];
        let pages = cap.div_ceil(PAGE);
        Planes {
            layer, hd, nkv, cap, len: 0, gears, k,
            k_hi: plane(), k_lo: plane(), v_hi: plane(), v_lo: plane(),
            v_scale: vec![0.0; nkv * cap],
            page_k: vec![0; nkv * pages * hd], page_v: vec![0; nkv * pages * hd], page_v_scale: vec![0.0; nkv * pages],
            clipped: 0, values: 0,
        }
    }

    /// Positions written.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn gears(&self) -> Gears {
        self.gears
    }

    /// (KV heads, head width).
    pub fn shape(&self) -> (usize, usize) {
        (self.nkv, self.hd)
    }

    /// Bytes held: the four planes, V's scales and the page table.
    pub fn bytes(&self) -> usize {
        2 * self.k_hi.len() + self.k_lo.len() + self.v_lo.len() + 4 * self.v_scale.len() + self.page_k.len() + self.page_v.len() + 4 * self.page_v_scale.len()
    }

    /// Bytes of the four planes alone: half an f16 cache of the same positions.
    pub fn plane_bytes(&self) -> usize {
        2 * self.k_hi.len() + self.k_lo.len() + self.v_lo.len()
    }

    /// Free the low planes (WB05's fallback): every read from here on is the high plane's.
    pub fn drop_low(&mut self) {
        self.k_lo = Vec::new();
        self.v_lo = Vec::new();
    }

    /// (codes that clipped, codes written): a key past the fitted range saturates.
    pub fn clipped(&self) -> (u64, u64) {
        (self.clipped, self.values)
    }

    fn at(&self, kvh: usize, pos: usize) -> usize {
        (kvh * self.cap + pos) * self.hd / 2
    }

    /// Store position `pos`'s keys and values (`nkv * hd` each; K normed and roped as attention reads it).
    pub fn put(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        assert!(pos < self.cap, "planar cache: position {pos} of {}", self.cap);
        let hd = self.hd;
        for kvh in 0..self.nkv {
            let (mut kh, mut vh) = (k[kvh * hd..(kvh + 1) * hd].to_vec(), v[kvh * hd..(kvh + 1) * hd].to_vec());
            if self.gears.rotate {
                hadamard(&mut kh);
                hadamard(&mut vh);
            }
            let at = self.at(kvh, pos);
            let peak = vh.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let vs = if peak > 0.0 { peak / CODE_MAX } else { 1.0 };
            self.v_scale[kvh * self.cap + pos] = vs;
            for c in 0..hd {
                let d = |salt| if self.gears.dither { dither(self.layer, kvh, pos, c, salt) } else { 0.0 };
                let (kc, clip) = round_code((kh[c] - self.k.centre[kvh * hd + c]) / self.k.scale[kvh * hd + c], d(0));
                let (vc, _) = round_code(vh[c] / vs, d(1));
                self.clipped += clip as u64;
                let ((kh4, kl4), (vh4, vl4)) = (split(kc), split(vc));
                set_nib(&mut self.k_hi, at, c, kh4);
                set_nib(&mut self.v_hi, at, c, vh4);
                if !self.k_lo.is_empty() {
                    set_nib(&mut self.k_lo, at, c, kl4);
                    set_nib(&mut self.v_lo, at, c, vl4);
                }
            }
            self.values += hd as u64;
        }
        self.len = self.len.max(pos + 1);
        self.page(pos / PAGE);
    }

    /// Rewrite page `pg`'s row of the page table from the positions of it that are written.
    fn page(&mut self, pg: usize) {
        let (hd, t0, t1) = (self.hd, pg * PAGE, ((pg + 1) * PAGE).min(self.len));
        let n = (t1 - t0) as f32;
        let (mut kr, mut vr) = (vec![0i8; hd], vec![0i8; hd]);
        for kvh in 0..self.nkv {
            let (mut ks, mut vs) = (vec![0.0f32; hd], vec![0.0f32; hd]);
            for t in t0..t1 {
                self.k_row(kvh, t, &mut kr);
                self.v_row(kvh, t, &mut vr);
                let s = self.v_scale[kvh * self.cap + t];
                for c in 0..hd {
                    ks[c] += kr[c] as f32;
                    vs[c] += vr[c] as f32 * s;
                }
            }
            let pages = self.cap.div_ceil(PAGE);
            let row = (kvh * pages + pg) * hd;
            let peak = vs.iter().fold(0.0f32, |m, x| m.max((x / n).abs()));
            let scale = if peak > 0.0 { peak / CODE_MAX } else { 1.0 };
            self.page_v_scale[kvh * pages + pg] = scale;
            for c in 0..hd {
                self.page_k[row + c] = round_code(ks[c] / n, 0.0).0;
                self.page_v[row + c] = round_code(vs[c] / n / scale, 0.0).0;
            }
        }
    }

    /// Head `kvh`'s key codes at `pos`, both planes joined; the high plane's where the low was dropped.
    pub fn k_row(&self, kvh: usize, pos: usize, out: &mut [i8]) {
        if self.k_lo.is_empty() {
            return self.k_coarse_row(kvh, pos, out);
        }
        let at = self.at(kvh, pos);
        for (c, o) in out.iter_mut().enumerate() {
            *o = join(nib(&self.k_hi, at, c), nib(&self.k_lo, at, c));
        }
    }

    /// Head `kvh`'s value codes at `pos`, both planes joined; times `v_scale` they are the values.
    pub fn v_row(&self, kvh: usize, pos: usize, out: &mut [i8]) {
        if self.v_lo.is_empty() {
            return self.v_coarse_row(kvh, pos, out);
        }
        let at = self.at(kvh, pos);
        for (c, o) in out.iter_mut().enumerate() {
            *o = join(nib(&self.v_hi, at, c), nib(&self.v_lo, at, c));
        }
    }

    /// Head `kvh`'s key codes at `pos` from the high plane alone: each within 8 of its int8 code.
    pub fn k_coarse_row(&self, kvh: usize, pos: usize, out: &mut [i8]) {
        let at = self.at(kvh, pos);
        for (c, o) in out.iter_mut().enumerate() {
            *o = coarse(nib(&self.k_hi, at, c));
        }
    }

    /// Head `kvh`'s value codes at `pos` from the high plane alone.
    pub fn v_coarse_row(&self, kvh: usize, pos: usize, out: &mut [i8]) {
        let at = self.at(kvh, pos);
        for (c, o) in out.iter_mut().enumerate() {
            *o = coarse(nib(&self.v_hi, at, c));
        }
    }

    pub fn v_scale(&self, kvh: usize, pos: usize) -> f32 {
        self.v_scale[kvh * self.cap + pos]
    }

    /// Page `pg`'s mean key codes and (mean value codes, their scale) for head `kvh`.
    pub fn page_row(&self, kvh: usize, pg: usize) -> (&[i8], &[i8], f32) {
        let pages = self.cap.div_ceil(PAGE);
        let row = (kvh * pages + pg) * self.hd;
        (&self.page_k[row..row + self.hd], &self.page_v[row..row + self.hd], self.page_v_scale[kvh * pages + pg])
    }

    pub fn k_scales(&self) -> &KScales {
        &self.k
    }

    /// Query head `q` (`hd`) as the scores read it for head `kvh`: rotated as the keys were, times
    /// each channel's key scale and `scale`. Its dot with a key's codes is that key's score, less a
    /// term every key shares (q·centre), which softmax cancels.
    pub fn query(&self, kvh: usize, q: &[f32], scale: f32) -> Vec<f32> {
        let mut q = q.to_vec();
        if self.gears.rotate {
            hadamard(&mut q);
        }
        q.iter().zip(&self.k.scale[kvh * self.hd..]).map(|(x, s)| x * s * scale).collect()
    }

    /// One decode step's attention over positions `0..n`, every key and value read from both planes:
    /// int8 KV. `q` holds `nh` query heads of `hd`, `att` takes as many.
    pub fn attend(&self, q: &[f32], n: usize, nh: usize, scale: f32, att: &mut [f32]) {
        let (hd, grp) = (self.hd, nh / self.nkv);
        let mut row = vec![0i8; hd];
        for kvh in 0..self.nkv {
            let qs: Vec<Vec<f32>> = (kvh * grp..(kvh + 1) * grp).map(|h| self.query(kvh, &q[h * hd..(h + 1) * hd], scale)).collect();
            let mut p = vec![vec![0.0f32; n]; grp];
            for t in 0..n {
                self.k_row(kvh, t, &mut row);
                for (j, qh) in qs.iter().enumerate() {
                    p[j][t] = qh.iter().zip(&row).map(|(a, &b)| a * b as f32).sum();
                }
            }
            p.iter_mut().for_each(|s| weights(s));
            let out = &mut att[kvh * grp * hd..(kvh + 1) * grp * hd];
            out.fill(0.0);
            for t in 0..n {
                self.v_row(kvh, t, &mut row);
                let vs = self.v_scale(kvh, t);
                for (j, o) in out.chunks_exact_mut(hd).enumerate() {
                    let w = p[j][t] * vs;
                    o.iter_mut().zip(&row).for_each(|(o, &c)| *o += w * c as f32);
                }
            }
            self.turn_back(out);
        }
    }

    /// Undo the values' rotation on a head group's outputs (`hd` each).
    pub(crate) fn turn_back(&self, out: &mut [f32]) {
        if self.gears.rotate {
            out.chunks_exact_mut(self.hd).for_each(hadamard);
        }
    }

    /// Every stored array, for a test that holds a card's planes to these.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn raw(&self) -> (&[u8], &[u8], &[u8], &[u8], &[f32], &[i8], &[i8], &[f32]) {
        (&self.k_hi, &self.k_lo, &self.v_hi, &self.v_lo, &self.v_scale, &self.page_k, &self.page_v, &self.page_v_scale)
    }

    /// A hash of every byte a reader can see for positions `0..len`: two runs of one prompt agree.
    pub fn hash(&self) -> u64 {
        let mut h = Hash64::new();
        for kvh in 0..self.nkv {
            let (a, b) = (self.at(kvh, 0), self.at(kvh, self.len));
            for p in [&self.k_hi, &self.k_lo, &self.v_hi, &self.v_lo].into_iter().filter(|p| !p.is_empty()) {
                h.update(&p[a..b]);
            }
            for s in &self.v_scale[kvh * self.cap..kvh * self.cap + self.len] {
                h.update(&s.to_le_bytes());
            }
        }
        h.update(&self.page_k.iter().map(|&x| x as u8).collect::<Vec<u8>>());
        h.update(&self.page_v.iter().map(|&x| x as u8).collect::<Vec<u8>>());
        h.finish()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn rnd(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    /// `n` positions of keys and values for `nkv` heads of `hd`, `[pos][kvh][hd]`: keys with an
    /// offset a channel (what the centre removes) and one channel ten times the rest.
    pub(crate) fn document(n: usize, nkv: usize, hd: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut f = rnd(seed);
        let off: Vec<f32> = (0..nkv * hd).map(|_| f() * 3.0).collect();
        let k = (0..n * nkv * hd).map(|i| off[i % (nkv * hd)] + f() * if i % hd == 5 { 10.0 } else { 1.0 }).collect();
        let v = (0..n * nkv * hd).map(|_| f() * 2.0).collect();
        (k, v)
    }

    /// The planes of `document`'s positions under `gears`, scales fitted to them.
    pub(crate) fn planes_of(k: &[f32], v: &[f32], nkv: usize, hd: usize, cap: usize, gears: Gears) -> Planes {
        let kvd = nkv * hd;
        let mut fit = KFit::new(hd, nkv, gears.rotate);
        k.chunks_exact(kvd).for_each(|r| fit.mean(r));
        fit.centred();
        k.chunks_exact(kvd).for_each(|r| fit.peak(r));
        let mut p = Planes::new(3, hd, nkv, cap, gears, fit.scales());
        for (t, (kr, vr)) in k.chunks_exact(kvd).zip(v.chunks_exact(kvd)).enumerate() {
            p.put(t, kr, vr);
        }
        p
    }

    /// Attention in f32 over the same document: the reference the planar read is bounded against.
    pub(crate) fn attend_f32(q: &[f32], k: &[f32], v: &[f32], n: usize, nh: usize, nkv: usize, hd: usize, scale: f32) -> Vec<f32> {
        let (kvd, grp) = (nkv * hd, nh / nkv);
        let mut att = vec![0.0f32; nh * hd];
        for h in 0..nh {
            let kvh = h / grp;
            let qh = &q[h * hd..(h + 1) * hd];
            let s: Vec<f32> = (0..n).map(|t| scale * (0..hd).map(|c| qh[c] * k[t * kvd + kvh * hd + c]).sum::<f32>()).collect();
            let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = s.iter().map(|x| (x - m).exp()).collect();
            let sum: f32 = e.iter().sum();
            for t in 0..n {
                for c in 0..hd {
                    att[h * hd + c] += e[t] / sum * v[t * kvd + kvh * hd + c];
                }
            }
        }
        att
    }

    pub(crate) const ALL_GEARS: [Gears; 4] = [
        Gears { rotate: false, dither: false },
        Gears { rotate: true, dither: false },
        Gears { rotate: false, dither: true },
        Gears { rotate: true, dither: true },
    ];

    #[test]
    fn the_resident_ledger_admits_every_expert_with_512_mib_over_else_frees_the_low_planes_else_says_what_fits() {
        const GIB: u64 = 1 << 30;
        let tenth = GIB / 10;
        // The design's 30B at 121,700: 15.84 GiB of room for 15.20 GiB of 4-bit experts, 10 held.
        assert_eq!(resident(8, 58 * tenth + 4 * tenth / 10, 52 * tenth, 28 * tenth), Resident::All { margin: 6 * tenth + 4 * tenth / 10 });
        assert_eq!(resident(8, 52 * tenth + RESIDENT_MARGIN, 52 * tenth, 28 * tenth), Resident::All { margin: RESIDENT_MARGIN });
        // 0.4 GiB over: under the margin, so the low planes go.
        assert_eq!(resident(8, 56 * tenth, 52 * tenth, 28 * tenth), Resident::HighPlane { margin: 32 * tenth });
        // Short even so: both planes stay, and what fits under the margin is admitted.
        assert_eq!(resident(8, GIB, 52 * tenth, 28 * tenth), Resident::Short { experts: GIB - RESIDENT_MARGIN });
        assert_eq!(resident(8, RESIDENT_MARGIN / 2, 52 * tenth, 28 * tenth), Resident::Short { experts: 0 });
        assert_eq!(resident(8, GIB, 0, 28 * tenth), Resident::All { margin: GIB }, "nothing to admit");
    }

    #[test]
    fn below_level_8_the_ledger_keeps_both_planes_and_admits_what_fits_where_level_8_would_free_the_low_planes() {
        const GIB: u64 = 1 << 30;
        let tenth = GIB / 10;
        // Room for every expert only with the low planes freed: level 8 frees them, as its loss allows.
        assert_eq!(resident(8, 56 * tenth, 52 * tenth, 28 * tenth), Resident::HighPlane { margin: 32 * tenth });
        assert_eq!(resident(9, 56 * tenth, 52 * tenth, 28 * tenth), Resident::HighPlane { margin: 32 * tenth });
        // Below 8 the decode read must not depend on the card's room: both planes stay, and what fits is admitted.
        for level in 5..8 {
            assert_eq!(resident(level, 56 * tenth, 52 * tenth, 28 * tenth), Resident::Short { experts: 56 * tenth - RESIDENT_MARGIN }, "level {level}");
        }
        // Room for every expert beside both planes is All at every level.
        for level in 5..10 {
            assert_eq!(resident(level, 58 * tenth + 4 * tenth / 10, 52 * tenth, 28 * tenth), Resident::All { margin: 6 * tenth + 4 * tenth / 10 }, "level {level}");
        }
    }

    #[test]
    fn a_cache_with_its_low_planes_dropped_reads_the_high_plane_and_holds_half_the_plane_bytes() {
        let (n, nkv, hd, nh) = (200usize, 2usize, 32usize, 4usize);
        let (k, v) = document(n, nkv, hd, 21);
        let mut p = planes_of(&k, &v, nkv, hd, n + 4, Gears::default());
        let (both, hash) = (p.plane_bytes(), p.hash());
        let mut f = rnd(2);
        let q: Vec<f32> = (0..nh * hd).map(|_| f() * 0.6).collect();
        let (mut full, mut got) = (vec![0.0f32; nh * hd], vec![0.0f32; nh * hd]);
        p.attend(&q, n, nh, 0.2, &mut full);
        p.drop_low();
        assert_eq!(p.plane_bytes() * 2, both);
        assert_ne!(p.hash(), hash);
        let (mut row, mut coarse_row) = (vec![0i8; hd], vec![0i8; hd]);
        p.k_row(1, 7, &mut row);
        p.k_coarse_row(1, 7, &mut coarse_row);
        assert_eq!(row, coarse_row);
        p.attend(&q, n, nh, 0.2, &mut got);
        let top = full.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let err = got.iter().zip(&full).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(err > 0.0 && err <= 0.25 * top, "the high plane alone is {err} of a largest output {top} from both");
        // A decoded position still goes in, into the high planes.
        p.put(n, &k[..nkv * hd], &v[..nkv * hd]);
        assert_eq!(p.len(), n + 1);
    }

    #[test]
    fn high_and_low_give_back_every_int8_and_the_high_nibble_alone_is_within_eight() {
        for v in i8::MIN..=i8::MAX {
            let (hi, lo) = split(v);
            assert!(hi < 16 && lo < 16);
            assert_eq!(join(hi, lo), v);
            assert!((coarse(hi) as i16 - v as i16).abs() <= 8, "{v}: coarse {}", coarse(hi));
        }
    }

    #[test]
    fn a_code_rounds_to_nearest_and_saturates_at_127_saying_so() {
        assert_eq!(round_code(3.4, 0.0), (3, false));
        assert_eq!(round_code(-3.6, 0.0), (-4, false));
        assert_eq!(round_code(3.4, 0.2), (4, false), "the dither is added before rounding");
        assert_eq!(round_code(127.4, 0.0), (127, false));
        assert_eq!(round_code(300.0, 0.0), (127, true));
        assert_eq!(round_code(-128.0, 0.0), (-127, true));
    }

    #[test]
    fn the_rotation_keeps_inner_products_and_undoes_itself() {
        let mut f = rnd(1);
        let (a, b): (Vec<f32>, Vec<f32>) = ((0..128).map(|_| f()).collect(), (0..128).map(|_| f()).collect());
        let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>();
        let (mut ra, mut rb) = (a.clone(), b.clone());
        hadamard(&mut ra);
        hadamard(&mut rb);
        assert!((dot(&a, &b) - dot(&ra, &rb)).abs() < 1e-4);
        hadamard(&mut ra);
        assert!(a.iter().zip(&ra).all(|(x, y)| (x - y).abs() < 1e-5));
    }

    #[test]
    fn the_dither_is_fixed_by_its_key_spans_half_a_step_either_way_and_averages_to_nothing() {
        assert_eq!(dither(3, 1, 1000, 7, 0), dither(3, 1, 1000, 7, 0));
        let d: Vec<f32> = (0..20_000).map(|t| dither(3, 1, t, 7, 0)).collect();
        assert!(d.iter().all(|x| (-0.5..0.5).contains(x)));
        assert!((d.iter().sum::<f32>() / d.len() as f32).abs() < 0.01);
        assert!(d.iter().any(|&x| x > 0.45) && d.iter().any(|&x| x < -0.45));
        for other in [dither(4, 1, 1000, 7, 0), dither(3, 2, 1000, 7, 0), dither(3, 1, 1001, 7, 0), dither(3, 1, 1000, 8, 0), dither(3, 1, 1000, 7, 1)] {
            assert_ne!(other, dither(3, 1, 1000, 7, 0));
        }
    }

    #[test]
    fn a_stored_key_and_value_read_back_within_a_step_and_no_key_of_the_fitted_document_clips() {
        let (n, nkv, hd) = (70, 2, 16);
        let (k, v) = document(n, nkv, hd, 2);
        for gears in [Gears::default(), Gears { rotate: false, dither: true }] {
            let p = planes_of(&k, &v, nkv, hd, 96, gears);
            assert_eq!(p.len(), n);
            assert_eq!(p.clipped(), (0, (n * nkv * hd) as u64));
            let steps = if gears.dither { 1.0 } else { 0.5 };
            let (mut kr, mut vr) = (vec![0i8; hd], vec![0i8; hd]);
            for t in [0, 17, 69] {
                for kvh in 0..nkv {
                    p.k_row(kvh, t, &mut kr);
                    p.v_row(kvh, t, &mut vr);
                    for c in 0..hd {
                        let i = t * nkv * hd + kvh * hd + c;
                        let (ks, kc) = (p.k_scales().scale[kvh * hd + c], p.k_scales().centre[kvh * hd + c]);
                        assert!((kr[c] as f32 * ks + kc - k[i]).abs() <= ks * steps * 1.001, "{gears:?} key {t} {kvh} {c}");
                        assert!((vr[c] as f32 * p.v_scale(kvh, t) - v[i]).abs() <= p.v_scale(kvh, t) * steps * 1.001, "{gears:?} value {t} {kvh} {c}");
                    }
                }
            }
        }
    }

    #[test]
    fn attention_from_the_planes_is_within_two_percent_of_f32_attention_under_every_gear() {
        let (n, nkv, nh, hd) = (300, 2, 4, 128);
        let (k, v) = document(n, nkv, hd, 5);
        let mut f = rnd(6);
        let q: Vec<f32> = (0..nh * hd).map(|_| f() * 0.6).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let want = attend_f32(&q, &k, &v, n, nh, nkv, hd, scale);
        let top = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        for gears in ALL_GEARS {
            let p = planes_of(&k, &v, nkv, hd, n, gears);
            let mut att = vec![0.0f32; nh * hd];
            p.attend(&q, n, nh, scale, &mut att);
            let err = att.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(err <= 0.02 * top, "{gears:?}: off by {err} of a largest output {top}");
        }
    }

    #[test]
    fn attention_reads_only_the_positions_asked_for() {
        let (n, nkv, nh, hd) = (64, 1, 2, 16);
        let (k, v) = document(n, nkv, hd, 8);
        let mut f = rnd(9);
        let q: Vec<f32> = (0..nh * hd).map(|_| f()).collect();
        let p = planes_of(&k, &v, nkv, hd, n, Gears::default());
        let want = attend_f32(&q, &k, &v, 20, nh, nkv, hd, 0.25);
        let mut att = vec![0.0f32; nh * hd];
        p.attend(&q, 20, nh, 0.25, &mut att);
        let top = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(att.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 0.03 * top), "{att:?}\n{want:?}");
    }

    #[test]
    fn the_same_document_gives_the_same_bytes_twice_and_another_layer_dithers_otherwise() {
        let (k, v) = document(40, 2, 16, 11);
        let g = Gears { rotate: true, dither: true };
        assert_eq!(planes_of(&k, &v, 2, 16, 48, g).hash(), planes_of(&k, &v, 2, 16, 48, g).hash());
        assert_ne!(planes_of(&k, &v, 2, 16, 48, g).hash(), planes_of(&k, &v, 2, 16, 48, Gears { rotate: true, dither: false }).hash());
    }

    #[test]
    fn a_key_past_the_fitted_range_saturates_and_is_counted() {
        let (nkv, hd) = (1, 16);
        let (k, v) = document(32, nkv, hd, 12);
        let mut p = planes_of(&k, &v, nkv, hd, 64, Gears::default());
        let far: Vec<f32> = (0..hd).map(|c| p.k_scales().centre[c] + 400.0 * p.k_scales().scale[c]).collect();
        p.put(32, &far, &v[..hd]);
        let mut kr = vec![0i8; hd];
        p.k_row(0, 32, &mut kr);
        assert!(kr.iter().all(|&c| c == 127));
        assert_eq!(p.clipped(), (hd as u64, 33 * hd as u64));
    }

    #[test]
    fn a_page_keeps_the_mean_of_its_keys_and_of_its_values() {
        let (nkv, hd, n) = (1, 16, 40);
        let (k, mut v) = document(n, nkv, hd, 13);
        for t in 16..32 {
            for c in 0..hd {
                v[t * hd + c] = if t % 2 == 0 { 1.0 } else { 3.0 } * (c as f32 - 7.5);
            }
        }
        let p = planes_of(&k, &v, nkv, hd, 48, Gears::default());
        let (pk, pv, s) = p.page_row(0, 1);
        let mut kr = vec![0i8; hd];
        for c in 0..hd {
            let mean = (16..32).map(|t| { p.k_row(0, t, &mut kr); kr[c] as f32 }).sum::<f32>() / 16.0;
            assert!((pk[c] as f32 - mean).abs() <= 0.5001, "key channel {c}: {} against {mean}", pk[c]);
            assert!((pv[c] as f32 * s - 2.0 * (c as f32 - 7.5)).abs() < 0.2, "value channel {c}: {}", pv[c] as f32 * s);
        }
        // The last page holds 8 positions and means those alone.
        let (pk, _, _) = p.page_row(0, 2);
        let mean = (32..40).map(|t| { p.k_row(0, t, &mut kr); kr[0] as f32 }).sum::<f32>() / 8.0;
        assert!((pk[0] as f32 - mean).abs() <= 0.5001);
    }

    /// A tiny dense model reads `prompt` and decodes `steps` more tokens, each fed its own pick:
    /// every step's logits, and the bytes of cache the session held at the end. `planar` makes the
    /// session planar once the prompt is read.
    fn tiny_run(planar: Option<Gears>, kv: crate::qwen3::KvType, steps: usize) -> (Vec<Vec<f32>>, usize, Option<Made>) {
        let mut s = 7u64;
        let mut r = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s >> 33
        };
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut r, &[false, false], 2, 64, 96);
        let prompt: Vec<u32> = (0..40).map(|i| (i * 7 % 50) as u32).collect();
        let mut sess = net.session(prompt.len() + steps, kv);
        let first = net.prefill(&file, &mut sess, &prompt, 16).unwrap();
        let made = planar.map(|g| net.make_planar(&mut sess, g));
        let mut next = crate::qwen3::argmax(&first);
        let mut all = Vec::new();
        for _ in 0..steps {
            let mut logits = Vec::new();
            next = net.next_token_logits(&file, None, &mut sess, next, None, Some(&mut logits)).unwrap();
            all.push(logits);
        }
        (all, sess.cache_bytes(), made)
    }

    /// A three-layer tiny model reads 1,300 tokens, goes planar, and decodes `steps` tokens with warp
    /// `level`'s read gears, audited: (each step's logits, layers and tally of the gears' reads).
    fn tiny_long(level: u8, steps: usize) -> (Vec<Vec<f32>>, Option<(usize, crate::planar_read::Tally)>) {
        let mut s = 11u64;
        let mut r = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s >> 33
        };
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut r, &[false, false, false], 2, 64, 96);
        let prompt: Vec<u32> = (0..1300).map(|i| (i * 7 % 50) as u32).collect();
        let mut sess = net.session(prompt.len() + steps, crate::qwen3::KvType::F16);
        let first = net.prefill(&file, &mut sess, &prompt, 256).unwrap();
        net.make_planar(&mut sess, Gears::default());
        sess.read_gears(level, true);
        let mut next = crate::qwen3::argmax(&first);
        let mut all = Vec::new();
        for _ in 0..steps {
            let mut logits = Vec::new();
            next = net.next_token_logits(&file, None, &mut sess, next, None, Some(&mut logits)).unwrap();
            all.push(logits);
        }
        (all, sess.read_tally().map(|r| (r.layers, r.tally)))
    }

    /// The largest distance between two runs' logits, over the first's span.
    fn apart(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        let span = a.iter().flatten().fold(f32::NEG_INFINITY, |m, &x| m.max(x)) - a.iter().flatten().fold(f32::INFINITY, |m, &x| m.min(x));
        a.iter().flatten().zip(b.iter().flatten()).fold(0.0f32, |m, (x, y)| m.max((x - y).abs())) / span
    }

    #[test]
    fn a_planar_session_at_level_4_reads_near_and_far_and_stays_by_level_3_s_logits() {
        let (three, none) = tiny_long(3, 4);
        assert!(none.is_none(), "level 3 reads both planes for every key");
        let (four, tally) = tiny_long(4, 4);
        let (layers, tally) = tally.expect("level 4 runs the near/far read");
        assert_eq!((layers, tally.heads, tally.audited), (3, 4 * 3 * 4, 4 * 3 * 4), "{tally:?}");
        assert_eq!((tally.near_mass_low, tally.out_err_over), (0, 0), "{tally:?}");
        assert!(tally.far_err.is_empty() && tally.reranks == 0, "level 4 runs WB06 alone: {tally:?}");
        let d = apart(&three, &four);
        assert!(d <= 0.02, "level 4's logits are {d} of level 3's span from them");
    }

    #[test]
    fn a_planar_session_at_level_6_reads_far_pages_as_one_term_each() {
        let (three, _) = tiny_long(3, 4);
        let (six, tally) = tiny_long(6, 4);
        let tally = tally.expect("level 6 runs the read's gears").1;
        assert_eq!(tally.far_err.len() as u64, tally.audited, "every audited read holds its far term to its keys' values");
        assert_eq!(tally.reranks, 0, "level 6 ranks nothing: {tally:?}");
        let (median, p99) = tally.far_err_at().unwrap();
        let d = apart(&three, &six);
        println!("level 6 on the tiny model: far term off by {median} median and {p99} at the 99th percentile; logits {d} of level 3's span away");
        assert!(median <= 0.02 && p99 <= 0.10, "far term off by {median} median, {p99} at the 99th percentile");
        assert!(d <= 0.05, "level 6's logits are {d} of level 3's span from them");
    }

    #[test]
    fn a_session_made_planar_after_its_prompt_decodes_near_the_f16_cache_s_logits_from_half_the_bytes() {
        let (want, f16_bytes, _) = tiny_run(None, crate::qwen3::KvType::F16, 6);
        let (got, bytes, made) = tiny_run(Some(Gears::default()), crate::qwen3::KvType::F16, 6);
        let made = made.unwrap();
        assert_eq!((made.layers, made.positions), (2, 40));
        assert_eq!(made.clipped, 0, "no key of the prompt clips at scales fitted to the prompt");
        assert!(bytes * 10 < f16_bytes * 6, "planar {bytes} B against f16 {f16_bytes} B");
        // Token 0 after the prompt is fed f16's own first pick on both sides, so its logits compare.
        let (w, g) = (&want[0], &got[0]);
        let span = w.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x)) - w.iter().fold(f32::INFINITY, |m, &x| m.min(x));
        let err = w.iter().zip(g).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(err <= 0.05 * span, "logits off by {err} over a span of {span}");
        assert!(err > 0.0, "an int8 cache is not the f16 cache's bits");
    }

    #[test]
    fn a_session_never_made_planar_keeps_its_bits_and_one_made_planar_twice_gives_the_same_logits() {
        let (a, _, _) = tiny_run(None, crate::qwen3::KvType::F16, 3);
        let (b, _, _) = tiny_run(None, crate::qwen3::KvType::F16, 3);
        assert_eq!(a, b);
        let g = Gears { rotate: true, dither: true };
        let (c, _, m1) = tiny_run(Some(g), crate::qwen3::KvType::F32, 3);
        let (d, _, m2) = tiny_run(Some(g), crate::qwen3::KvType::F32, 3);
        assert_eq!(c, d);
        assert_eq!(m1.unwrap().hash, m2.unwrap().hash, "two runs of one prompt write the same cache");
    }

    #[test]
    fn a_planar_session_refuses_another_prompt_chunk_in_one_line() {
        let mut s = 9u64;
        let mut r = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s >> 33
        };
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut r, &[false], 2, 64, 96);
        let mut sess = net.session(64, crate::qwen3::KvType::F16);
        net.prefill(&file, &mut sess, &[1, 2, 3, 4], 16).unwrap();
        net.make_planar(&mut sess, Gears::default());
        let e = net.prefill(&file, &mut sess, &[5, 6], 16).unwrap_err();
        assert!(e.contains("planar"), "{e}");
    }

    #[test]
    fn the_planes_take_half_an_f16_cache_and_the_page_table_a_sixteenth_of_that() {
        let (nkv, hd, cap) = (4, 128, 1600);
        let (k, v) = document(1, nkv, hd, 14);
        let p = planes_of(&k, &v, nkv, hd, cap, Gears::default());
        let f16 = 2 * cap * nkv * hd * 2;
        assert_eq!(p.plane_bytes() * 2, f16);
        assert_eq!(p.bytes() - p.plane_bytes(), p.plane_bytes() / 16 + 4 * nkv * cap + 4 * nkv * cap / PAGE);
    }
}
