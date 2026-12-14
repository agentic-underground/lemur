//! WB10 and WB11 on the card (docs/part-b/design-warp.md §4c): a long prompt's int8 attention scores
//! read keys that were rounded once. The prompt's positions are cut into segments of `KEY_SEGMENT`;
//! each segment's keys are centred on that segment's own mean and rounded when a chunk writes them,
//! and only the segment a chunk is still filling is rounded again. Level 3's kernel then scores every
//! key from those bytes, adding back each query head's score of the key's segment centre, which
//! differs from segment to segment and so does not cancel in the softmax.
//!
//! WB11, where `planar_prefill::gamma` names a share: a chunk reads key by key only the first block
//! of `BLOCK` keys, the band before its first row, and the far blocks that hold that share of the
//! mass a few of its rows give each block; every page of `PAGE` keys of another block is read as one
//! key, its mean key and mean value kept beside the bytes.

use super::{e, prep_columns};
use crate::planar::PAGE;
use crate::planar_prefill::{dense_blocks, StoredKeys, BAND, BLOCK, KEY_SEGMENT};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, CudaView, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits};
use std::sync::Arc;

// The kernels walk 8 pages to a block and whole pages and blocks to a segment.
const _: () = assert!(BLOCK == 8 * PAGE && KEY_SEGMENT.is_multiple_of(BLOCK));

/// The rows of a chunk that share one choice of blocks: a whole number of the attention kernel's
/// blocks of rows, whatever the query heads to a KV head.
pub(super) const GROUP_ROWS: usize = 1024;
/// The most rows of a group whose query heads estimate where the group's mass lies.
const SAMPLE_ROWS: usize = 8;

/// WB11's kernels.
pub(super) struct SparseFns {
    pub page_keys: CudaFunction,
    pub page_vals: CudaFunction,
    pub page_scores: CudaFunction,
    pub blk_weights: CudaFunction,
    pub est_sum: CudaFunction,
    pub attn: CudaFunction,
    pub rows_off: CudaFunction,
}

/// The kernels the store launches: key_centre, keys_q8, seg_bias, and WB11's where the card has them.
pub(super) struct Fns<'a> {
    pub centre: &'a CudaFunction,
    pub keys: &'a CudaFunction,
    pub bias: &'a CudaFunction,
    pub sparse: Option<&'a SparseFns>,
}

/// WB11's side of the store: every whole page as one key, and the room its selection takes.
struct Pages {
    /// A layer's page keys, laid out as the cache is with a page for a position, one scale per
    /// (page, KV head), and the pages' mean values in f16.
    kq: Vec<CudaSlice<i8>>,
    ks: Vec<CudaSlice<f32>>,
    v: Vec<CudaSlice<u16>>,
    /// The sample heads' scores of every page, their weights a block, and each block's sum of those.
    ps: CudaSlice<f32>,
    bw: CudaSlice<f32>,
    est: CudaSlice<f32>,
    /// A chunk's blocks read key by key, one byte a (KV head, block).
    dm: CudaSlice<u8>,
    /// Each group's sample rows and the pages each sees, `SAMPLE_ROWS` a group.
    rows: CudaSlice<i32>,
    vis: CudaSlice<i32>,
    /// Audited rows, and those further than the bar from the read of every key.
    cnt: CudaSlice<u64>,
    blocks: u64,
    dense: u64,
}

/// What a chunk of `rows_q` rows from position `first`, `nh` query heads to a row and its WB11 rows
/// taken `group` at a time, takes of the store's working buffers, in elements: the one sizing, for
/// `Store::ready` and for the layers that fill them.
struct ChunkRoom {
    sb: usize,
    ps: usize,
    bw: usize,
    est: usize,
    sample: usize,
    whole: usize,
}

impl ChunkRoom {
    fn of(nkv: usize, rows_q: usize, first: usize, nh: usize, group: usize) -> ChunkRoom {
        let top = first + rows_q;
        let (g, nblk, ns, groups) = (nh / nkv, top.div_ceil(BLOCK), top.div_ceil(KEY_SEGMENT), rows_q.div_ceil(group));
        let s_max = group.min(SAMPLE_ROWS) * g;
        ChunkRoom {
            sb: rows_q * nh * ns,
            ps: nkv * s_max * (top / PAGE),
            bw: nkv * s_max * nblk,
            est: groups * nkv * nblk,
            sample: groups * SAMPLE_ROWS,
            whole: rows_q * nh * 128,
        }
    }
}

/// A prompt's keys as the int8 scores read them, a layer at a time.
pub(super) struct Store {
    /// A layer's keys, laid out as the cache is, and one scale per (position, KV head).
    kq: Vec<CudaSlice<i8>>,
    ks: Vec<CudaSlice<f32>>,
    /// A layer's centres, `kvd` floats a segment.
    centre: Vec<CudaSlice<f32>>,
    /// The chunk at hand's query heads' scores of each segment's centre.
    sb: CudaSlice<f32>,
    /// Attention outputs that were not finite, counted where the run audits.
    bad: CudaSlice<u64>,
    pub(super) audit: bool,
    nkv: usize,
    /// The position each layer's bytes are written to.
    written: Vec<usize>,
    chunks: u64,
    positions: usize,
    audited: u64,
    pages: Option<Pages>,
    /// WB11's audit: the chunk's rows with every key read, beside the rows WB11 read.
    whole: Option<CudaSlice<f32>>,
}

/// `buf` with room for `n`.
fn room<T: DeviceRepr + ValidAsZeroBits>(stream: &Arc<CudaStream>, buf: &mut CudaSlice<T>, n: usize) -> Result<(), String> {
    if buf.len() < n {
        *buf = stream.alloc_zeros::<T>(n).map_err(e("alloc stored keys"))?;
    }
    Ok(())
}

/// A layer's pages for the score kernel: their int8 keys, each key's scale, their f16 mean values,
/// and the mask of blocks read key by key.
pub(super) type PageRoom<'a> = (&'a CudaSlice<i8>, &'a CudaSlice<f32>, &'a CudaSlice<u16>, &'a CudaSlice<u8>);

impl Store {
    /// The card bytes `alloc` takes for `cap` positions of `layers` layers.
    pub(super) fn bytes(layers: usize, cap: usize, nkv: usize, sparse: bool) -> u64 {
        let (kvd, pages) = (nkv * 128, if sparse { cap / PAGE } else { 0 });
        (layers * (cap * kvd + 4 * cap * nkv + 4 * cap.div_ceil(KEY_SEGMENT) * kvd + 3 * pages * kvd + 4 * pages * nkv)) as u64
    }

    /// Room for `cap` positions of `layers` layers; with `sparse`, for WB11's pages too.
    pub(super) fn alloc(stream: &Arc<CudaStream>, layers: usize, cap: usize, nkv: usize, audit: bool, sparse: bool) -> Result<Store, String> {
        let kvd = nkv * 128;
        let a = e("alloc stored keys");
        let f = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(e("alloc stored keys"));
        let b = |n: usize| stream.alloc_zeros::<i8>(n.max(1)).map_err(e("alloc stored keys"));
        let pages = match sparse {
            true => {
                let n = cap / PAGE;
                Some(Pages {
                    kq: (0..layers).map(|_| b(n * kvd)).collect::<Result<_, _>>()?,
                    ks: (0..layers).map(|_| f(n * nkv)).collect::<Result<_, _>>()?,
                    v: (0..layers).map(|_| stream.alloc_zeros::<u16>((n * kvd).max(1)).map_err(e("alloc stored keys"))).collect::<Result<_, _>>()?,
                    ps: f(1)?,
                    bw: f(1)?,
                    est: f(1)?,
                    dm: stream.alloc_zeros::<u8>(1).map_err(e("alloc stored keys"))?,
                    rows: stream.alloc_zeros::<i32>(1).map_err(e("alloc stored keys"))?,
                    vis: stream.alloc_zeros::<i32>(1).map_err(e("alloc stored keys"))?,
                    cnt: stream.alloc_zeros::<u64>(2).map_err(e("alloc stored keys"))?,
                    blocks: 0,
                    dense: 0,
                })
            }
            false => None,
        };
        Ok(Store {
            kq: (0..layers).map(|_| b(cap * kvd)).collect::<Result<_, _>>()?,
            ks: (0..layers).map(|_| f(cap * nkv)).collect::<Result<_, _>>()?,
            centre: (0..layers).map(|_| f(cap.div_ceil(KEY_SEGMENT) * kvd)).collect::<Result<_, _>>()?,
            sb: f(1)?,
            bad: stream.alloc_zeros::<u64>(1).map_err(a)?,
            audit,
            nkv,
            written: vec![0; layers],
            chunks: 0,
            positions: 0,
            audited: 0,
            pages,
            whole: None,
        })
    }

    /// Room in the store's working buffers for a chunk of `rows_q` rows from position `first`, `nh`
    /// query heads to a row, its WB11 rows taken `group` at a time: taken once, before the chunk's
    /// layers run, because their expert copies may fill the card to its last byte between layers.
    pub(super) fn ready(&mut self, stream: &Arc<CudaStream>, rows_q: usize, first: usize, nh: usize, group: usize) -> Result<(), String> {
        let r = ChunkRoom::of(self.nkv, rows_q, first, nh, group);
        room(stream, &mut self.sb, r.sb)?;
        let Some(p) = self.pages.as_mut() else { return Ok(()) };
        room(stream, &mut p.ps, r.ps)?;
        room(stream, &mut p.bw, r.bw)?;
        room(stream, &mut p.est, r.est)?;
        room(stream, &mut p.dm, r.est)?;
        room(stream, &mut p.rows, r.sample)?;
        room(stream, &mut p.vis, r.sample)?;
        if self.audit && self.whole.as_ref().is_none_or(|w| w.len() < r.whole) {
            self.whole = Some(stream.alloc_zeros::<f32>(r.whole).map_err(e("alloc audit rows"))?);
        }
        Ok(())
    }

    /// WB11's audit: the room `ready` made for `n` floats of the chunk's rows with every key read;
    /// `off` gives it back.
    pub(super) fn audit_rows(&mut self, n: usize) -> Result<CudaSlice<f32>, String> {
        match self.whole.take() {
            Some(w) if w.len() >= n => Ok(w),
            _ => Err(format!("GPU: no room made ready for {n} floats of audit rows")),
        }
    }

    /// Queue the centre of segment `sg` of layer `li`'s keys below `top`, into the layer's room for
    /// it, and return how many positions it is of. The one place a segment's centre comes from: the
    /// mean of its own keys so far.
    fn fit(&mut self, stream: &Arc<CudaStream>, centre_f: &CudaFunction, kc: &CudaSlice<u16>, li: usize, sg: usize, top: usize) -> Result<usize, String> {
        let (kvd, a) = (self.nkv * 128, sg * KEY_SEGMENT);
        let n = top.min(a + KEY_SEGMENT) - a;
        let (keys, mut centre) = (kc.slice(a * kvd..), self.centre[li].slice_mut(sg * kvd..(sg + 1) * kvd));
        let (ni, kvdi) = (n as i32, kvd as i32);
        let mut l = stream.launch_builder(centre_f);
        l.arg(&keys).arg(&mut centre).arg(&ni).arg(&kvdi);
        // SAFETY: the cache holds positions a..a+n of kvd halves each; the segment's centre kvd floats.
        unsafe { l.launch(prep_columns(kvd)) }.map_err(e("key_centre"))?;
        Ok(n)
    }

    /// Queue the rounding of layer `li`'s keys for a chunk that wrote positions `pos0..top`: every
    /// segment the chunk touched is centred again on its keys so far and its bytes rewritten; the
    /// segments before it stand as they were written. With WB11's pages, every whole page of those
    /// segments is written with them, its values from `vc`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write(&mut self, stream: &Arc<CudaStream>, f: &Fns, kc: &CudaSlice<u16>, vc: &CudaSlice<u16>, li: usize, pos0: usize, top: usize) -> Result<(), String> {
        let (nkv, kvd) = (self.nkv, self.nkv * 128);
        let (nkvi, kvdi) = (nkv as i32, kvd as i32);
        let hs = 1.0f32 / (crate::q4h::HAD as f32).sqrt();
        for sg in pos0.min(self.written[li]) / KEY_SEGMENT..top.div_ceil(KEY_SEGMENT) {
            let a = sg * KEY_SEGMENT;
            let n = self.fit(stream, f.centre, kc, li, sg, top)?;
            let keys = kc.slice(a * kvd..);
            let centre = self.centre[li].slice(sg * kvd..(sg + 1) * kvd);
            let (mut kq, mut ks) = (self.kq[li].slice_mut(a * kvd..), self.ks[li].slice_mut(a * nkv..));
            let mut l = stream.launch_builder(f.keys);
            l.arg(&keys).arg(&centre).arg(&mut kq).arg(&mut ks).arg(&nkvi).arg(&hs);
            // SAFETY: one warp a (position, KV head) of the segment's n positions, each read from the
            // cache and written to the layer's bytes and scales from position a on.
            unsafe { l.launch(LaunchConfig { grid_dim: (n as u32, nkv as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("keys_q8"))?;
            let (Some(p), Some(sf), true) = (self.pages.as_mut(), f.sparse, n >= PAGE) else { continue };
            let (pa, pages) = (a / PAGE, n / PAGE);
            let (mut kq, mut ks, mut pv) = (p.kq[li].slice_mut(pa * kvd..), p.ks[li].slice_mut(pa * nkv..), p.v[li].slice_mut(pa * kvd..));
            let mut l = stream.launch_builder(&sf.page_keys);
            l.arg(&keys).arg(&centre).arg(&mut kq).arg(&mut ks).arg(&nkvi).arg(&hs);
            // SAFETY: one warp a (page, KV head) of the segment's whole pages, each read from the
            // cache's 16 positions and written to the layer's page bytes and scales from page pa on.
            unsafe { l.launch(LaunchConfig { grid_dim: (pages as u32, nkv as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("page_keys_q8"))?;
            let (vals, pi) = (vc.slice(a * kvd..), pages as i32);
            let mut l = stream.launch_builder(&sf.page_vals);
            l.arg(&vals).arg(&mut pv).arg(&pi).arg(&kvdi);
            // SAFETY: one thread a value of the segment's whole pages, read from the cache's 16
            // positions of it and written to the layer's page values from page pa on.
            unsafe { l.launch(LaunchConfig { grid_dim: (((pages * kvd) as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("page_vals"))?;
        }
        self.written[li] = top;
        if li == 0 {
            self.chunks += 1;
            self.positions = self.positions.max(top);
        }
        Ok(())
    }

    /// Queue each of `heads` query heads' (`q`, `nh` to a row) scores of every segment centre below
    /// `top` of layer `li`: the segments to a head.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bias(&mut self, stream: &Arc<CudaStream>, f: &Fns, li: usize, q: &CudaView<f32>, heads: usize, nh: usize, top: usize, scale: f32) -> Result<i32, String> {
        let ns = top.div_ceil(KEY_SEGMENT);
        room(stream, &mut self.sb, ChunkRoom::of(self.nkv, heads / nh, top - heads / nh, nh, 1).sb)?;
        let (n, nsi, nhi, nkvi) = (heads as i32, ns as i32, nh as i32, self.nkv as i32);
        let mut l = stream.launch_builder(f.bias);
        l.arg(&mut self.sb).arg(q).arg(&self.centre[li]).arg(&n).arg(&nsi).arg(&nhi).arg(&nkvi).arg(&scale);
        // SAFETY: q holds heads heads of 128 floats; the layer's centres ns segments of kvd; sb heads*ns.
        unsafe { l.launch(LaunchConfig { grid_dim: (heads as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("seg_bias"))?;
        Ok(nsi)
    }

    /// WB11: choose the blocks a chunk of `rows_q` rows from position `first` reads key by key in
    /// layer `li`, its rows taken `group` at a time (a whole number of the attention kernel's blocks
    /// of rows): for each group, from the mass a few of its rows (`qq` and `qd`, the chunk's rounded
    /// query heads, `nh` to a row; `bias` already queued for them) give each block when every page
    /// is one key. Returns the blocks a (group, KV head) of the mask the attention reads; None where
    /// no block is far of any group's first row.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select(&mut self, stream: &Arc<CudaStream>, sf: &SparseFns, li: usize, qq: &CudaView<i8>, qd: &CudaView<f32>, rows_q: usize, first: usize, nh: usize, scale: f32, gamma: f32, group: usize) -> Result<Option<i32>, String> {
        let nkv = self.nkv;
        let Some(p) = self.pages.as_mut() else { return Ok(None) };
        let (top, groups) = (first + rows_q, rows_q.div_ceil(group));
        let band = |gi: usize| (first + gi * group).saturating_sub(BAND) / BLOCK;
        if band(groups - 1) < 2 {
            return Ok(None);
        }
        let (g, nblk, ns) = (nh / nkv, top.div_ceil(BLOCK), top.div_ceil(KEY_SEGMENT));
        // No-ops where `ready` made the chunk's room, as every chunk of a prompt does.
        let r = ChunkRoom::of(nkv, rows_q, first, nh, group);
        room(stream, &mut p.ps, r.ps)?;
        room(stream, &mut p.bw, r.bw)?;
        room(stream, &mut p.est, r.est)?;
        room(stream, &mut p.dm, r.est)?;
        room(stream, &mut p.rows, r.sample)?;
        room(stream, &mut p.vis, r.sample)?;
        // Rows spread over each group, each seeing the whole pages at or before it, SAMPLE_ROWS a group.
        let span = |gi: usize| (gi * group, group.min(rows_q - gi * group));
        let (mut rows, mut vis) = (vec![0i32; r.sample], vec![0i32; r.sample]);
        for gi in 0..groups {
            let (r0, n) = span(gi);
            let nrows = n.min(SAMPLE_ROWS);
            for j in 0..nrows {
                let row = r0 + (j + 1) * n / nrows - 1;
                (rows[gi * SAMPLE_ROWS + j], vis[gi * SAMPLE_ROWS + j]) = (row as i32, ((first + row + 1) / PAGE) as i32);
            }
        }
        stream.memcpy_htod(&rows, &mut p.rows.slice_mut(..r.sample)).map_err(e("upload sample rows"))?;
        stream.memcpy_htod(&vis, &mut p.vis.slice_mut(..r.sample)).map_err(e("upload sample rows"))?;
        let (nhi, nkvi, segp, nsi, gi32, ebi) = (nh as i32, nkv as i32, (KEY_SEGMENT / PAGE) as i32, ns as i32, g as i32, nblk as i32);
        for gi in (0..groups).filter(|&gi| band(gi) >= 2) {
            let (r0, n) = span(gi);
            let nrows = n.min(SAMPLE_ROWS);
            let pages = (first + r0 + n) / PAGE;
            let (rows_d, vis_d) = (p.rows.slice(gi * SAMPLE_ROWS..), p.vis.slice(gi * SAMPLE_ROWS..));
            let (nri, pi, si) = (nrows as i32, pages as i32, (nrows * g) as i32);
            let mut l = stream.launch_builder(&sf.page_scores);
            l.arg(&mut p.ps).arg(qq).arg(qd).arg(&p.kq[li]).arg(&p.ks[li]).arg(&self.sb).arg(&rows_d).arg(&nri).arg(&nhi).arg(&nkvi).arg(&pi).arg(&segp).arg(&nsi).arg(&scale);
            // SAFETY: one thread a (sample head, page): the sample rows' heads are within qq, qd and
            // sb, the pages within the layer's page bytes and scales, ps holds nkv*s*pages scores.
            unsafe { l.launch(LaunchConfig { grid_dim: ((pages as u32).div_ceil(128), (nkv * nrows * g) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("page_scores"))?;
            let mut l = stream.launch_builder(&sf.blk_weights);
            l.arg(&mut p.bw).arg(&p.ps).arg(&vis_d).arg(&nri).arg(&gi32).arg(&pi).arg(&ebi);
            // SAFETY: one block a sample head, over its pages' scores; bw holds nblk weights each.
            unsafe { l.launch(LaunchConfig { grid_dim: ((nkv * nrows * g) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("blk_weights"))?;
            let mut est = p.est.slice_mut(gi * nkv * nblk..(gi + 1) * nkv * nblk);
            let mut l = stream.launch_builder(&sf.est_sum);
            l.arg(&mut est).arg(&p.bw).arg(&si).arg(&nkvi).arg(&ebi);
            // SAFETY: one thread a (KV head, block): the group's nkv*nblk sums of bw's s weights each.
            unsafe { l.launch(LaunchConfig { grid_dim: (((nkv * nblk) as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("est_sum"))?;
        }
        let mut est = vec![0f32; groups * nkv * nblk];
        stream.memcpy_dtoh(&p.est.slice(..est.len()), &mut est).map_err(e("download block estimates"))?;
        stream.synchronize().map_err(e("sync"))?;
        // A group with no far block reads every block key by key.
        let mut mask = vec![1u8; groups * nkv * nblk];
        for (gi, kvh) in (0..groups).filter(|&gi| band(gi) >= 2).flat_map(|gi| (0..nkv).map(move |kvh| (gi, kvh))) {
            let at = (gi * nkv + kvh) * nblk;
            let dense = dense_blocks(&est[at..at + nblk], nblk, band(gi), gamma);
            mask[at..at + nblk].iter_mut().zip(&dense).for_each(|(m, &d)| *m = d as u8);
        }
        // The tally is of the blocks a group's rows reach.
        for (gi, kvh) in (0..groups).flat_map(|gi| (0..nkv).map(move |kvh| (gi, kvh))) {
            let (at, reach) = ((gi * nkv + kvh) * nblk, (first + rows_q.min((gi + 1) * group)).div_ceil(BLOCK));
            p.blocks += reach as u64;
            p.dense += mask[at..at + reach].iter().filter(|&&m| m != 0).count() as u64;
        }
        stream.memcpy_htod(&mask, &mut p.dm.slice_mut(..mask.len())).map_err(e("upload dense blocks"))?;
        Ok(Some(nblk as i32))
    }

    /// WB11's audit: queue the count of the `heads` rows of `att` further than `planar_read::OUT_ERR`
    /// of `whole`'s largest value from `whole`, the same rows with every key read (`audit_rows`,
    /// whose room the store keeps for the next).
    pub(super) fn off(&mut self, stream: &Arc<CudaStream>, sf: &SparseFns, att: &CudaSlice<f32>, whole: CudaSlice<f32>, heads: usize) -> Result<(), String> {
        let ran = match self.pages.as_mut() {
            Some(p) => {
                let (n, bar) = (heads as i32, crate::planar_read::OUT_ERR);
                let mut l = stream.launch_builder(&sf.rows_off);
                l.arg(att).arg(&whole).arg(&n).arg(&bar).arg(&mut p.cnt);
                // SAFETY: att and whole hold heads rows of 128 floats; cnt two counts.
                unsafe { l.launch(LaunchConfig { grid_dim: ((heads as u32).div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.map(|_| ()).map_err(e("rows_off"))
            }
            None => Ok(()),
        };
        self.whole = Some(whole);
        ran
    }

    pub(super) fn kq(&self, li: usize) -> &CudaSlice<i8> {
        &self.kq[li]
    }

    pub(super) fn ks(&self, li: usize) -> &CudaSlice<f32> {
        &self.ks[li]
    }

    pub(super) fn sb(&self) -> &CudaSlice<f32> {
        &self.sb
    }

    /// Layer `li`'s page keys, scales and values, and the chunk at hand's dense blocks.
    pub(super) fn pages(&self, li: usize) -> Option<PageRoom<'_>> {
        self.pages.as_ref().map(|p| (&p.kq[li], &p.ks[li], &p.v[li], &p.dm))
    }

    /// Where the audit's count of outputs that were not finite is kept, and one more chunk-layer audited.
    pub(super) fn bad(&mut self) -> &mut CudaSlice<u64> {
        self.audited += 1;
        &mut self.bad
    }

    /// What the store did for the prompt, for the run's lines.
    pub(super) fn ran(&self, stream: &Arc<CudaStream>) -> Result<StoredKeys, String> {
        let (mut bad, mut cnt) = ([0u64; 1], [0u64; 2]);
        stream.memcpy_dtoh(&self.bad, &mut bad).map_err(e("download stored keys"))?;
        if let Some(p) = &self.pages {
            stream.memcpy_dtoh(&p.cnt, &mut cnt).map_err(e("download stored keys"))?;
        }
        stream.synchronize().map_err(e("sync"))?;
        let (blocks, dense) = self.pages.as_ref().map_or((0, 0), |p| (p.blocks, p.dense));
        Ok(StoredKeys {
            layers: self.kq.len(),
            chunks: self.chunks,
            positions: self.positions,
            segments: self.positions.div_ceil(KEY_SEGMENT),
            audited: self.audited,
            nonfinite: bad[0],
            blocks,
            dense,
            sparse_audited: cnt[0],
            sparse_over: cnt[1],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    const HD: usize = 128;
    const NH: usize = 4;
    const NKV: usize = 2;
    const B: usize = 48;
    const P0: usize = 2 * KEY_SEGMENT + 100;
    /// Rows to a group in WB11's test: the second group's band starts a block after the first's.
    const GROUP: usize = 32;
    const TOP: usize = P0 + B;
    const KVD: usize = HD * NKV;
    const G: usize = NH / NKV;

    /// A prompt of three segments whose keys sit at different offsets, written to a store as chunks
    /// wrote it, and the last chunk's 24 rows of query heads rounded.
    struct Doc {
        stream: Arc<CudaStream>,
        m: Arc<cudarc::driver::CudaModule>,
        kh: Vec<half::f16>,
        vh: Vec<half::f16>,
        q: Vec<f32>,
        vc: CudaSlice<u16>,
        qg: CudaSlice<f32>,
        qq: CudaSlice<i8>,
        qd: CudaSlice<f32>,
        store: Store,
        scale: f32,
    }

    impl Doc {
        fn f(&self, name: &str) -> CudaFunction {
            self.m.load_function(name).unwrap()
        }

        fn sparse_fns(&self) -> SparseFns {
            SparseFns {
                page_keys: self.f("page_keys_q8"),
                page_vals: self.f("page_vals"),
                page_scores: self.f("page_scores"),
                blk_weights: self.f("blk_weights"),
                est_sum: self.f("est_sum"),
                attn: self.f("attn_mma_q8xf"),
                rows_off: self.f("rows_off"),
            }
        }

        /// None where no card here has the int8 tensor cores.
        fn make(sparse: bool) -> Option<Doc> {
            let Ok(ctx) = super::super::Gpu::open_card() else {
                println!("SKIPPED — no GPU");
                return None;
            };
            if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
                println!("SKIPPED — the card has no mma over s8");
                return None;
            }
            let mut seed = 0x9e37_79b9_6015_c4d0u64;
            let mut rnd = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % 2001) as f32 * 1e-3 - 1.0
            };
            // A segment's keys share an offset of their own, as a long document's keys drift; a
            // block's values share one too, so a block read wrongly shows in the output.
            let offset = |t: usize, e: usize| [0.9f32, -0.7, 0.4][t / KEY_SEGMENT] * if e.is_multiple_of(3) { 1.0 } else { -0.5 };
            let kh: Vec<half::f16> = (0..TOP * KVD).map(|i| half::f16::from_f32(rnd() + offset(i / KVD, i % KVD))).collect();
            let vh: Vec<half::f16> = (0..TOP * KVD).map(|i| half::f16::from_f32(rnd() + if sparse { ((i / KVD / BLOCK) % 5) as f32 - 2.0 } else { 0.0 })).collect();
            let q: Vec<f32> = (0..B * NH * HD).map(|_| rnd() * 4.0).collect();
            let scale = 1.0f32 / (HD as f32).sqrt();
            let stream = ctx.new_stream().unwrap();
            let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
            let m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::super::KERNELS_MMA, opts).unwrap()).unwrap();
            let bits = |v: &[half::f16]| v.iter().map(|x| x.to_bits()).collect::<Vec<u16>>();
            let (kc, vc, qg) = (stream.clone_htod(&bits(&kh)).unwrap(), stream.clone_htod(&bits(&vh)).unwrap(), stream.clone_htod(&q).unwrap());
            let (qq, qd) = (stream.alloc_zeros::<i8>(B * NH * HD).unwrap(), stream.alloc_zeros::<f32>(B * NH).unwrap());
            let store = Store::alloc(&stream, 1, TOP, NKV, true, sparse).unwrap();
            let mut doc = Doc { stream, m, kh, vh, q, vc, qg, qq, qd, store, scale };
            let (nq, hs) = ((B * NH) as i32, 1.0f32 / (crate::q4h::HAD as f32).sqrt());
            let queries_f = doc.f("queries_q8");
            let mut l = doc.stream.launch_builder(&queries_f);
            l.arg(&doc.qg).arg(&mut doc.qq).arg(&mut doc.qd).arg(&nq).arg(&hs);
            // SAFETY: q holds b*nh heads of 128 floats, qq as many bytes, qd one float each.
            unsafe { l.launch(LaunchConfig { grid_dim: (((B * NH) as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            // Two whole segments, then the chunk at hand into the third.
            let (centre_f, keys_f, bias_f, sf) = (doc.f("key_centre"), doc.f("keys_q8"), doc.f("seg_bias"), sparse.then(|| doc.sparse_fns()));
            let fns = Fns { centre: &centre_f, keys: &keys_f, bias: &bias_f, sparse: sf.as_ref() };
            for (from, to) in [(0, KEY_SEGMENT), (KEY_SEGMENT, 2 * KEY_SEGMENT), (2 * KEY_SEGMENT, P0), (P0, TOP)] {
                doc.store.write(&doc.stream, &fns, &kc, &doc.vc, 0, from, to).unwrap();
            }
            let ns = doc.store.bias(&doc.stream, &fns, 0, &doc.qg.slice(..), B * NH, NH, TOP, scale).unwrap();
            assert_eq!(ns, 3, "segments below the chunk's top");
            Some(doc)
        }

        /// The attention of `kernel` (attn_mma_q8s's arguments, then WB11's `far`: page keys, scales
        /// and values, the dense blocks and the blocks a KV head) over `values`.
        fn attend(&self, kernel: &str, values: &CudaSlice<u16>, far: Option<(PageRoom<'_>, i32)>) -> Vec<f32> {
            let posp = self.stream.clone_htod(&[P0 as i32]).unwrap();
            let cfg = LaunchConfig { grid_dim: (NKV as u32, ((B * G) as u32).div_ceil(64), 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let (f, mut att) = (self.f(kernel), self.stream.alloc_zeros::<f32>(B * NH * HD).unwrap());
            let (nhi, nkvi, bi, seg, ns) = (NH as i32, NKV as i32, B as i32, KEY_SEGMENT as i32, 3i32);
            let (group, band) = (GROUP as i32, BAND as i32);
            let mut l = self.stream.launch_builder(&f);
            l.arg(&mut att).arg(&self.qq).arg(&self.qd).arg(self.store.kq(0)).arg(self.store.ks(0)).arg(values).arg(&nhi).arg(&nkvi).arg(&posp).arg(&self.scale).arg(&bi);
            l.arg(self.store.sb()).arg(&seg).arg(&ns);
            if let Some(((pk, pks, pv, dm), nblk)) = far.as_ref() {
                l.arg(*pk).arg(*pks).arg(*pv).arg(*dm).arg(nblk).arg(&group).arg(&band);
            }
            // SAFETY: as attn_mma_q8's launch, with a score of each segment's centre for every query
            // head, and for WB11 the store's pages and a byte a (KV head, block).
            unsafe { l.launch(cfg) }.unwrap();
            self.stream.clone_dtoh(&att).unwrap()
        }
    }

    /// What the card holds of a `Doc`, on the host.
    struct Host {
        kq: Vec<i8>,
        ks: Vec<f32>,
        qq: Vec<i8>,
        qd: Vec<f32>,
        sb: Vec<f32>,
        centre: Vec<f32>,
    }

    impl Host {
        fn of(doc: &Doc) -> Host {
            let s = &doc.stream;
            Host {
                kq: s.clone_dtoh(doc.store.kq(0)).unwrap(),
                ks: s.clone_dtoh(doc.store.ks(0)).unwrap(),
                qq: s.clone_dtoh(&doc.qq).unwrap(),
                qd: s.clone_dtoh(&doc.qd).unwrap(),
                sb: s.clone_dtoh(doc.store.sb()).unwrap(),
                centre: s.clone_dtoh(&doc.store.centre[0]).unwrap(),
            }
        }

        /// Query head `i`'s score of the key at `t` of `kq` and `ks` (the store's keys, or its
        /// pages with `seg` pages a segment), as the kernel makes it.
        fn score_of(&self, kq: &[i8], ks: &[f32], seg: usize, scale: f32, i: usize, t: usize) -> f32 {
            let kvh = (i % NH) / G;
            let dot: i32 = (0..HD).map(|d| self.qq[i * HD + d] as i32 * kq[t * KVD + kvh * HD + d] as i32).sum();
            dot as f32 * ((self.qd[i] * scale) * ks[t * NKV + kvh]) + self.sb[i * 3 + t / seg]
        }

        fn score(&self, scale: f32, i: usize, t: usize) -> f32 {
            self.score_of(&self.kq, &self.ks, KEY_SEGMENT, scale, i, t)
        }
    }

    /// Level 3's scores from keys rounded a segment at a time, each segment about its own centre,
    /// on a prompt of three segments whose keys sit at different offsets: every score within the
    /// int8 rounding of the exact one, the attention the one those scores give, weights that sum to
    /// one, and nothing that is not finite.
    #[test]
    fn the_card_scores_a_prompt_from_keys_rounded_once_a_segment() {
        let _card = super::super::card_shared();
        let Some(doc) = Doc::make(false) else { return };
        let (h, scale) = (Host::of(&doc), doc.scale);
        let (kh, vh, q) = (&doc.kh, &doc.vh, &doc.q);

        // The centres are each segment's own mean, by crate::planar_prefill::segment_centre.
        for sg in 0..3 {
            let (a, z) = (sg * KEY_SEGMENT, TOP.min((sg + 1) * KEY_SEGMENT));
            let keys: Vec<f32> = kh[a * KVD..z * KVD].iter().map(|x| x.to_f32()).collect();
            let want = crate::planar_prefill::segment_centre(&keys, KVD);
            let worst = want.iter().zip(&h.centre[sg * KVD..(sg + 1) * KVD]).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(worst <= 1e-4, "segment {sg}'s centre is {worst} from its keys' mean");
        }
        // Every score within the int8 rounding of the exact one: half a step on each of 128
        // dimensions of the query against the centred key's length, and of the key against the query's.
        let norm = |x: &mut dyn Iterator<Item = f32>| x.map(|v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let mut over = 0usize;
        for i in 0..B * NH {
            let (kvh, pos) = ((i % NH) / G, P0 + i / NH);
            let qn = norm(&mut q[i * HD..(i + 1) * HD].iter().copied());
            for t in (0..=pos).step_by(7) {
                let k = |d: usize| kh[t * KVD + kvh * HD + d].to_f32();
                let exact = (0..HD).map(|d| q[i * HD + d] as f64 * k(d) as f64).sum::<f64>() * scale as f64;
                let kn = norm(&mut (0..HD).map(|d| k(d) - h.centre[(t / KEY_SEGMENT) * KVD + kvh * HD + d]));
                let (dq, dk) = (h.qd[i] as f64, h.ks[t * NKV + kvh] as f64);
                let bound = scale as f64 * ((HD as f64).sqrt() / 2.0 * (dq * kn + dk * qn) + HD as f64 * dq * dk / 4.0) + 1e-3;
                over += ((h.score(scale, i, t) as f64 - exact).abs() > bound) as usize;
            }
        }
        assert_eq!(over, 0, "scores further from the exact ones than int8 rounding allows");

        // The attention those scores give, and weights that sum to one.
        let got = doc.attend("attn_mma_q8s", &doc.vc, None);
        let mut worst = 0f32;
        for i in 0..B * NH {
            let (kvh, pos) = ((i % NH) / G, P0 + i / NH);
            let s: Vec<f64> = (0..=pos).map(|t| h.score(scale, i, t) as f64).collect();
            let mx = s.iter().cloned().fold(f64::MIN, f64::max);
            let w: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
            let sum: f64 = w.iter().sum();
            for d in 0..HD {
                let want = (0..=pos).map(|t| w[t] * vh[t * KVD + kvh * HD + d].to_f32() as f64).sum::<f64>() / sum;
                worst = worst.max((got[i * HD + d] as f64 - want).abs() as f32);
            }
        }
        assert!(worst < 2e-3, "the attention is {worst} from the one its scores give");
        let ones = doc.stream.clone_htod(&vec![half::f16::from_f32(1.0).to_bits(); TOP * KVD]).unwrap();
        let sums = doc.attend("attn_mma_q8s", &ones, None);
        let off = sums.iter().fold(0f32, |m, x| m.max((x - 1.0).abs()));
        assert!(off <= 1e-3 && got.iter().chain(&sums).all(|x| x.is_finite()), "a row's weights sum {off} from 1");
        let ran = doc.store.ran(&doc.stream).unwrap();
        assert_eq!((ran.chunks, ran.positions, ran.segments, ran.nonfinite), (4, TOP, 3, 0));
    }

    /// WB11: each group of the chunk's rows reads key by key the first block, the band before the
    /// group and the far blocks its sample rows put half their mass in, and every page of another
    /// block as one key. The output is the one that rule gives of the card's own bytes, near the CPU
    /// reference's read of the same blocks, its weights sum to one, and it is not the read of every key.
    #[test]
    fn the_card_reads_far_blocks_a_page_at_a_time_as_the_cpu_reference_does() {
        let _card = super::super::card_shared();
        let Some(mut doc) = Doc::make(true) else { return };
        let (scale, gamma) = (doc.scale, 0.5f32);
        let sf = doc.sparse_fns();
        let nblk = doc.store.select(&doc.stream, &sf, 0, &doc.qq.slice(..), &doc.qd.slice(..), B, P0, NH, scale, gamma, GROUP).unwrap().expect("blocks far of the chunk");
        let nblk = nblk as usize;
        assert_eq!(nblk, TOP.div_ceil(BLOCK));
        let band = |grp: usize| (P0 + grp * GROUP - BAND) / BLOCK;
        assert_eq!(band(1), band(0) + 1, "the second group's band starts a block on");
        let (pk, pks, pv, dm) = doc.store.pages(0).unwrap();
        let (pk_h, pks_h, pv_h, dm_h) = (doc.stream.clone_dtoh(pk).unwrap(), doc.stream.clone_dtoh(pks).unwrap(), doc.stream.clone_dtoh(pv).unwrap(), doc.stream.clone_dtoh(dm).unwrap());
        let dense = |grp: usize, kvh: usize, blk: usize| dm_h[(grp * NKV + kvh) * nblk + blk] != 0;
        for (grp, kvh) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            assert!(dense(grp, kvh, 0) && (band(grp)..nblk).all(|blk| dense(grp, kvh, blk)), "group {grp}, KV head {kvh}: the first block and the band are read key by key");
            let n = (0..nblk).filter(|&blk| dense(grp, kvh, blk)).count();
            assert!(n > nblk - band(grp) + 1 && n < nblk, "group {grp}, KV head {kvh}: {n} of {nblk} blocks read key by key");
        }

        let got = doc.attend("attn_mma_q8xf", &doc.vc, Some(((pk, pks, pv, dm), nblk as i32)));
        let h = Host::of(&doc);
        // The rule over the card's own bytes, walked as the kernel walks it: tiles of 64 keys of the
        // dense blocks, then tiles of 64 pages, each page of a block not dense one key whose score
        // carries ln 16; level 6's weights (attn8::exp_q) against the running maximum.
        let ex = |x: f32| crate::attn8::exp_q(crate::attn8::exp_q_in(x)) as f64;
        let f16 = |v: &[half::f16], t: usize, kvh: usize, d: usize| v[t * KVD + kvh * HD + d].to_f32() as f64;
        let page_v = |pg: usize, kvh: usize, d: usize| half::f16::from_bits(pv_h[pg * KVD + kvh * HD + d]).to_f32() as f64;
        let (mut worst, mut top_out) = (0f64, 0f64);
        for i in 0..B * NH {
            let (kvh, pos, grp) = ((i % NH) / G, P0 + i / NH, i / NH / GROUP);
            let pages = band(grp) * 8;
            let (mut m, mut sum, mut acc) = (-3.0e38f32, 0f64, vec![0f64; HD]);
            let mut tile = |keys: Vec<(f32, bool, usize)>| {
                let x = keys.iter().fold(m, |a, k| a.max(k.0));
                let a = ex(m - x);
                sum *= a;
                acc.iter_mut().for_each(|o| *o *= a);
                for &(s, page, t) in &keys {
                    let w = ex(s - x);
                    sum += w;
                    acc.iter_mut().enumerate().for_each(|(d, o)| *o += w * if page { page_v(t, kvh, d) } else { f16(&doc.vh, t, kvh, d) });
                }
                m = x;
            };
            for t0 in (0..=pos).step_by(64).filter(|t0| dense(grp, kvh, t0 / BLOCK)) {
                tile((t0..(t0 + 64).min(pos + 1)).map(|t| (h.score(scale, i, t), false, t)).collect());
            }
            for p0 in (0..pages).step_by(64) {
                let far: Vec<(f32, bool, usize)> = (p0..(p0 + 64).min(pages))
                    .filter(|pg| !dense(grp, kvh, pg / 8))
                    .map(|pg| (h.score_of(&pk_h, &pks_h, KEY_SEGMENT / PAGE, scale, i, pg) + (PAGE as f32).ln(), true, pg))
                    .collect();
                if !far.is_empty() {
                    tile(far);
                }
            }
            for d in 0..HD {
                worst = worst.max((got[i * HD + d] as f64 - acc[d] / sum).abs());
                top_out = top_out.max((acc[d] / sum).abs());
            }
        }
        assert!(worst < 2e-3, "the attention is {worst} from the one the rule gives of the card's bytes");

        // The CPU reference's read of the same blocks, from planes of the same keys and values.
        let kf: Vec<f32> = doc.kh.iter().map(|x| x.to_f32()).collect();
        let vf: Vec<f32> = doc.vh.iter().map(|x| x.to_f32()).collect();
        let planes = crate::planar::tests::planes_of(&kf, &vf, NKV, HD, TOP, crate::planar::Gears::default());
        let vbits: Vec<u16> = doc.vh.iter().map(|x| x.to_bits()).collect();
        let (mut want, mut tally, mut far_ref) = (vec![0f32; HD], crate::planar_prefill::Sparse::default(), 0f32);
        for i in 0..B * NH {
            let (kvh, n, grp) = ((i % NH) / G, P0 + i / NH + 1, i / NH / GROUP);
            let blocks: Vec<bool> = (0..n.div_ceil(BLOCK)).map(|blk| dense(grp, kvh, blk)).collect();
            planes.prefill_row_sparse(kvh, &doc.q[i * HD..(i + 1) * HD], n, scale, &vbits, &blocks, gamma, false, &mut want, &mut tally);
            far_ref = want.iter().zip(&got[i * HD..(i + 1) * HD]).fold(far_ref, |m, (a, b)| m.max((a - b).abs()));
        }
        println!("WB11 on the card: {far_ref:e} from the CPU reference of a largest output {top_out:e}; density {}", tally.density());
        assert!(far_ref as f64 <= 5e-2 * top_out, "the card is {far_ref} from the CPU reference's read of the same blocks, of a largest output {top_out}");

        // Weights that sum to one: every key's and every page's value 1.
        let ones = doc.stream.clone_htod(&vec![half::f16::from_f32(1.0).to_bits(); TOP * KVD]).unwrap();
        let sums = doc.attend("attn_mma_q8xf", &ones, Some(((pk, pks, &ones, dm), nblk as i32)));
        let off = sums.iter().fold(0f32, |m, x| m.max((x - 1.0).abs()));
        assert!(off <= 1e-3 && got.iter().chain(&sums).all(|x| x.is_finite()), "a row's weights sum {off} from 1");
        // Not the read of every key, and the audit counts the rows that are far from it.
        let whole = doc.attend("attn_mma_q8xs", &doc.vc, None);
        assert!(got.iter().zip(&whole).any(|(a, b)| a.to_bits() != b.to_bits()), "every key was read");
        let over = (0..B * NH)
            .filter(|i| {
                let (a, b) = (&got[i * HD..(i + 1) * HD], &whole[i * HD..(i + 1) * HD]);
                let (err, top) = a.iter().zip(b).fold((0f32, 0f32), |(e, t), (x, y)| (e.max((x - y).abs()), t.max(y.abs())));
                err > crate::planar_read::OUT_ERR * top
            })
            .count() as u64;
        let (a, w) = (doc.stream.clone_htod(&got).unwrap(), doc.stream.clone_htod(&whole).unwrap());
        doc.store.off(&doc.stream, &sf, &a, w, B * NH).unwrap();
        let ran = doc.store.ran(&doc.stream).unwrap();
        assert_eq!((ran.sparse_audited, ran.sparse_over), ((B * NH) as u64, over), "the audit's count of rows far from the read of every key");
        assert!(ran.dense > 0 && ran.dense < ran.blocks, "{ran:?}");
    }

    /// Every byte the card has free, and every byte the stream's pool holds, taken until dropped.
    struct Ballast {
        held: Vec<cudarc::driver::sys::CUdeviceptr>,
        _pooled: Vec<CudaSlice<u8>>,
    }

    impl Ballast {
        fn fill(stream: &Arc<CudaStream>) -> Ballast {
            let mut held = Vec::new();
            let mut size = cudarc::driver::result::mem_get_info().unwrap().0;
            while size >= 1 << 16 {
                // SAFETY: freed on drop, and nothing reads it.
                match unsafe { cudarc::driver::result::malloc_sync(size) } {
                    Ok(p) => held.push(p),
                    Err(_) => size /= 2,
                }
            }
            let (mut pooled, mut size) = (Vec::new(), 1usize << 30);
            while size >= 256 {
                match stream.alloc_zeros::<u8>(size) {
                    Ok(b) => pooled.push(b),
                    Err(_) => size /= 2,
                }
            }
            Ballast { held, _pooled: pooled }
        }
    }

    impl Drop for Ballast {
        fn drop(&mut self) {
            for p in self.held.drain(..) {
                // SAFETY: allocated by fill, and nothing queued reads it.
                unsafe { cudarc::driver::result::free_sync(p) }.unwrap();
            }
        }
    }

    /// A chunk made ready before its layers run takes no more card memory for WB11 and its audit:
    /// on a card with nothing free, as the expert copies leave a 121k prompt's card at level 6,
    /// the chunk's blocks are chosen and its rows audited.
    #[test]
    fn a_chunk_made_ready_reads_far_blocks_and_audits_them_on_a_full_card() {
        let _card = super::super::card_alone();
        let Some(mut doc) = Doc::make(true) else { return };
        let sf = doc.sparse_fns();
        doc.store.ready(&doc.stream, B, P0, NH, GROUP).unwrap();
        let att = doc.stream.alloc_zeros::<f32>(B * NH * HD).unwrap();
        doc.stream.synchronize().unwrap();
        let ballast = Ballast::fill(&doc.stream);
        let full = doc.stream.alloc_zeros::<f32>(B * NH * HD).is_err();
        let chosen = doc.store.select(&doc.stream, &sf, 0, &doc.qq.slice(..), &doc.qd.slice(..), B, P0, NH, doc.scale, 0.5, GROUP);
        let audited = doc.store.audit_rows(B * NH * HD).and_then(|w| doc.store.off(&doc.stream, &sf, &att, w, B * NH));
        let synced = doc.stream.synchronize();
        drop(ballast);
        assert!(full, "the ballast left room for a chunk's audit rows");
        assert_eq!(chosen.unwrap_or_else(|why| panic!("choosing the chunk's blocks on a full card: {why}")), Some(TOP.div_ceil(BLOCK) as i32));
        audited.unwrap_or_else(|why| panic!("auditing the chunk's rows on a full card: {why}"));
        synced.unwrap();
        assert_eq!(doc.store.ran(&doc.stream).unwrap().sparse_audited, (B * NH) as u64);
    }
}
