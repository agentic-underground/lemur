//! The `.warp` sidecar: data derived once from a model for the gears of `--warp-speed` that need
//! more than the GGUF holds (4-bit experts, LDA vectors, clip scales, head sketch, keep-lists),
//! written beside the model as `<model>.warp` by `lemur warp-pack` and mapped at run time.
//!
//! Layout: section payloads from byte 0, each starting on a [`ALIGN`] boundary so a section (or a
//! record inside one) can be mapped, pinned and copied as it lies; then a JSON index; then a fixed
//! 24-byte tail: the index's offset (u64 LE), its length (u64 LE) and [`MAGIC`]. The index names
//! the model the sidecar was packed from ([`Fingerprint`]), and each section's offset, length,
//! checksum and gear-specific `meta`. Writing goes to `<path>.tmp`, renamed over `path` only once
//! the tail is on disk, so a pack that dies leaves no `.warp` a run could read half of.

use crate::gguf::Gguf;
use crate::qwen3::{Qwen3, Seen};
use memmap2::Mmap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// The last 8 bytes of every sidecar.
pub const MAGIC: &[u8; 8] = b"LEMURWRP";
/// The format this code writes and reads; any other is refused by name.
pub const VERSION: u64 = 1;
/// Every section starts on a multiple of this, from the start of the file.
pub const ALIGN: u64 = 4096;
/// Bytes of each tensor's data the fingerprint reads.
const TENSOR_SAMPLE: usize = 4096;

/// What identifies the model a sidecar was packed from: the GGUF's length, and a hash of its
/// header and tables plus the first [`TENSOR_SAMPLE`] bytes of every tensor. Two files with the
/// same tables but different weights differ in the samples; reading them costs a page a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fingerprint {
    pub bytes: u64,
    pub hash: u64,
}

impl Fingerprint {
    pub fn of(file: &[u8], gguf: &Gguf) -> Fingerprint {
        let mut h = Hash64::new();
        h.update(&file[..gguf.data_offset.min(file.len())]);
        for t in &gguf.tensors {
            let s = gguf.data_offset + t.offset;
            let e = (s + t.bytes.min(TENSOR_SAMPLE)).min(file.len());
            h.update(&file[s.min(e)..e]);
        }
        Fingerprint { bytes: file.len() as u64, hash: h.finish() }
    }

    fn to_json(self) -> serde_json::Value {
        serde_json::json!({ "bytes": self.bytes, "hash": format!("{:016x}", self.hash) })
    }

    fn from_json(v: &serde_json::Value) -> Option<Fingerprint> {
        Some(Fingerprint { bytes: v.get("bytes")?.as_u64()?, hash: u64::from_str_radix(v.get("hash")?.as_str()?, 16).ok()? })
    }
}

/// A 64-bit FNV-1a over 8-byte words (the tail byte by byte): a checksum against a torn or
/// mixed-up file, not against tampering.
#[derive(Clone)]
pub struct Hash64 {
    h: u64,
    tail: Vec<u8>,
}

impl Hash64 {
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    pub fn new() -> Hash64 {
        Hash64 { h: 0xcbf2_9ce4_8422_2325, tail: Vec::with_capacity(8) }
    }

    pub fn update(&mut self, mut b: &[u8]) {
        if !self.tail.is_empty() {
            let take = (8 - self.tail.len()).min(b.len());
            self.tail.extend_from_slice(&b[..take]);
            b = &b[take..];
            if self.tail.len() < 8 {
                return;
            }
            let w = u64::from_le_bytes(self.tail[..].try_into().unwrap());
            self.h = (self.h ^ w).wrapping_mul(Self::PRIME);
            self.tail.clear();
        }
        let mut words = b.chunks_exact(8);
        for w in &mut words {
            self.h = (self.h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(Self::PRIME);
        }
        self.tail.extend_from_slice(words.remainder());
    }

    pub fn finish(&self) -> u64 {
        let mut h = self.h;
        for &b in &self.tail {
            h = (h ^ b as u64).wrapping_mul(Self::PRIME);
        }
        (h ^ self.tail.len() as u64).wrapping_mul(Self::PRIME)
    }
}

impl Default for Hash64 {
    fn default() -> Self {
        Self::new()
    }
}

/// `<model>.warp` beside the model: `qwen3-30b.gguf` → `qwen3-30b.warp`.
pub fn path_for(model: &Path) -> PathBuf {
    model.with_extension("warp")
}

/// What a producer may read besides the model: the calibration text's tokens (`--calib`), which a
/// gear fitted to the model's own activations needs. Disjoint from the rail's texts.
#[derive(Clone, Copy, Debug, Default)]
pub struct Inputs<'a> {
    pub calib: Option<&'a [u32]>,
    /// The projections `proj.q4h` leaves at int8 by name (`--int8`, `q4h::fill_keeping`).
    pub int8: &'a [String],
}

/// One section `lemur warp-pack` can make: `skip` says why this model gets none (None when it
/// applies), `fill` writes it and returns its `meta`. A gear that reads the sidecar adds its entry
/// to [`PRODUCERS`]. A section fitted to the calibration text also has a `collect`: then
/// [`pack_with`] reads the text once for every such section, not once each.
#[derive(Clone, Copy)]
pub struct Producer {
    pub name: &'static str,
    pub skip: fn(&crate::Model, &Inputs) -> Option<String>,
    pub fill: fn(&crate::Model, &Inputs, &mut Section) -> Result<serde_json::Value, String>,
    pub(crate) collect: Option<Collector>,
}

/// The chunk every calibrated section reads the calibration text in, so one read serves them all.
pub(crate) const CALIB_CHUNK: usize = 256;

/// A calibrated section while the calibration text is read: `see` keeps what it needs of what each
/// layer shows (`Seen`), and `write` writes the section once the text is done.
pub(crate) trait Collect {
    fn see(&mut self, li: usize, seen: Seen<'_>);
    fn write(self: Box<Self>, s: &mut Section) -> Result<serde_json::Value, String>;
}

/// Makes a calibrated section's [`Collect`] for a calibration text of `tokens` tokens.
pub(crate) type Collector = for<'m> fn(&'m Qwen3, &'m [u8], usize) -> Box<dyn Collect + 'm>;

/// Read `tokens` through the model once, every one of `all` seeing every layer, in turn.
pub(crate) fn calibrate_all(net: &Qwen3, file: &[u8], tokens: &[u32], all: &mut [Box<dyn Collect + '_>]) -> Result<(), String> {
    net.calibrate(file, tokens, CALIB_CHUNK, &mut |li: usize, seen: Seen<'_>| {
        for c in all.iter_mut() {
            c.see(li, seen);
        }
    })
}

/// One calibrated section on its own: the text read for `c` alone, then its bytes.
pub(crate) fn fill_alone(net: &Qwen3, file: &[u8], tokens: &[u32], c: Box<dyn Collect + '_>, s: &mut Section) -> Result<serde_json::Value, String> {
    let mut all = [c];
    calibrate_all(net, file, tokens, &mut all)?;
    let [c] = all;
    c.write(s)
}

/// Every section `lemur warp-pack` knows how to make, in the order it writes them.
pub const PRODUCERS: &[Producer] = &[
    Producer { name: crate::q4::SECTION, skip: q4_skip, fill: q4_fill, collect: Some(crate::q4::collector) },
    Producer { name: crate::q4h::SECTION, skip: q4h_skip, fill: q4h_fill, collect: None },
    Producer { name: crate::q4h::EXPERT_SECTION, skip: expert_q4h_skip, fill: expert_q4h_fill, collect: None },
    Producer { name: crate::lda::SECTION, skip: lda_skip, fill: lda_fill, collect: Some(crate::lda::collector) },
    Producer { name: crate::reap::SECTION, skip: reap_skip, fill: reap_fill, collect: Some(crate::reap::collector) },
    Producer { name: crate::teal::SECTION, skip: teal_skip, fill: teal_fill, collect: Some(crate::teal::collector) },
    Producer { name: crate::layer_drop::SECTION, skip: drop_skip, fill: drop_fill, collect: Some(crate::layer_drop::collector) },
    Producer { name: crate::clip::SECTION, skip: clip_skip, fill: clip_fill, collect: Some(crate::clip::collector) },
];

fn clip_skip(m: &crate::Model, i: &Inputs) -> Option<String> {
    crate::clip::skip(&m.net, i)
}

fn clip_fill(m: &crate::Model, i: &Inputs, s: &mut Section) -> Result<serde_json::Value, String> {
    crate::clip::fill(&m.net, &m.map, i.calib.unwrap_or_default(), s)
}

fn q4h_skip(m: &crate::Model, _: &Inputs) -> Option<String> {
    crate::q4h::skip(&m.net)
}

fn q4h_fill(m: &crate::Model, i: &Inputs, s: &mut Section) -> Result<serde_json::Value, String> {
    crate::q4h::fill_keeping(&m.net, &m.map, i.int8, s)
}

fn expert_q4h_skip(m: &crate::Model, _: &Inputs) -> Option<String> {
    crate::q4h::expert_skip(&m.net)
}

fn expert_q4h_fill(m: &crate::Model, _: &Inputs, s: &mut Section) -> Result<serde_json::Value, String> {
    crate::q4h::expert_fill(&m.net, &m.map, s)
}

fn teal_skip(m: &crate::Model, i: &Inputs) -> Option<String> {
    crate::teal::skip(&m.net, i)
}

fn teal_fill(m: &crate::Model, i: &Inputs, s: &mut Section) -> Result<serde_json::Value, String> {
    crate::teal::fill(&m.net, &m.map, i.calib.unwrap_or_default(), s)
}

fn drop_skip(m: &crate::Model, i: &Inputs) -> Option<String> {
    crate::layer_drop::skip(&m.net, i)
}

fn drop_fill(m: &crate::Model, i: &Inputs, s: &mut Section) -> Result<serde_json::Value, String> {
    crate::layer_drop::fill(&m.net, &m.map, i.calib.unwrap_or_default(), s)
}

fn reap_skip(m: &crate::Model, i: &Inputs) -> Option<String> {
    crate::reap::skip(&m.net, i)
}

fn reap_fill(m: &crate::Model, i: &Inputs, s: &mut Section) -> Result<serde_json::Value, String> {
    crate::reap::fill(&m.net, &m.map, i.calib.unwrap_or_default(), s)
}

fn lda_skip(m: &crate::Model, i: &Inputs) -> Option<String> {
    crate::lda::skip(&m.net, i)
}

fn lda_fill(m: &crate::Model, i: &Inputs, s: &mut Section) -> Result<serde_json::Value, String> {
    crate::lda::fill(&m.net, &m.map, i.calib.unwrap_or_default(), s)
}

fn q4_skip(m: &crate::Model, _: &Inputs) -> Option<String> {
    crate::q4::skip(&m.net)
}

fn q4_fill(m: &crate::Model, _: &Inputs, s: &mut Section) -> Result<serde_json::Value, String> {
    crate::q4::fill(&m.net, &m.map, s)
}

/// What `pack` did: the file written (None where nothing applied), each section made with its
/// size, and each skipped with its reason.
#[derive(Debug, Default)]
pub struct Report {
    pub written: Option<PathBuf>,
    pub made: Vec<(String, u64)>,
    pub skipped: Vec<(String, String)>,
}

/// How `pack_with` makes `p` for a calibration text of `tokens`: its collector, or None for its
/// `fill`. With no text, `fill`: a section that needs the text is skipped before this, and the 4-bit
/// experts, which take it only to round better, are rounded plain.
pub(crate) fn collector_for(p: &Producer, tokens: &[u32]) -> Option<Collector> {
    p.collect.filter(|_| !tokens.is_empty())
}

/// Run `producers` over `model` into a sidecar at `out`.
pub fn pack_with(model: &crate::Model, out: &Path, producers: &[Producer], inputs: &Inputs) -> Result<Report, String> {
    let mut report = Report::default();
    let todo: Vec<&Producer> = producers
        .iter()
        .filter(|p| match (p.skip)(model, inputs) {
            Some(why) => {
                report.skipped.push((p.name.to_string(), why));
                false
            }
            None => true,
        })
        .collect();
    if todo.is_empty() {
        return Ok(report);
    }
    // Every calibrated section from one read of the text, before the file is begun.
    let tokens = inputs.calib.unwrap_or_default();
    let mut collected: Vec<Box<dyn Collect + '_>> = Vec::new();
    let slots: Vec<Option<usize>> = todo
        .iter()
        .map(|p| {
            collector_for(p, tokens).map(|make| {
                collected.push(make(&model.net, &model.map, tokens.len()));
                collected.len() - 1
            })
        })
        .collect();
    if !collected.is_empty() {
        calibrate_all(&model.net, &model.map, tokens, &mut collected).map_err(|e| format!("warp-pack: {e}"))?;
    }
    let mut collected: Vec<Option<Box<dyn Collect + '_>>> = collected.into_iter().map(Some).collect();
    let mut w = Writer::create(out, model.fingerprint())?;
    for (p, slot) in todo.into_iter().zip(slots) {
        let written = match slot {
            Some(i) => {
                let c = collected[i].take().expect("each collector is written once");
                w.section(p.name, |s| c.write(s))
            }
            None => w.section(p.name, |s| (p.fill)(model, inputs, s)),
        };
        if let Err(e) = written {
            w.abandon();
            return Err(format!("warp-pack: {}: {e}", p.name));
        }
        let e = w.entries.last().expect("the section just written");
        report.made.push((e.name.clone(), e.bytes));
    }
    report.written = Some(w.finish()?);
    Ok(report)
}

/// `producers` without those named in `leave_out` (`warp-pack --leave-out`), in their order: for a
/// diagnosis that needs a sidecar lacking one section. A name no producer makes is refused.
pub fn leaving_out(producers: &[Producer], leave_out: &[String]) -> Result<Vec<Producer>, String> {
    if let Some(n) = leave_out.iter().find(|n| !producers.iter().any(|p| p.name == n.as_str())) {
        let known: Vec<&str> = producers.iter().map(|p| p.name).collect();
        return Err(format!("warp-pack: --leave-out {n}: no such section (the sections: {})", known.join(", ")));
    }
    Ok(producers.iter().filter(|p| !leave_out.iter().any(|n| n == p.name)).copied().collect())
}

/// [`pack_with`] every entry of [`PRODUCERS`].
pub fn pack(model: &crate::Model, out: &Path, inputs: &Inputs) -> Result<Report, String> {
    pack_with(model, out, PRODUCERS, inputs)
}

/// One section as the index records it.
#[derive(Clone, Debug)]
struct Entry {
    name: String,
    offset: u64,
    bytes: u64,
    hash: u64,
    meta: serde_json::Value,
}

/// Writes a sidecar section by section; nothing is at `path` until [`Writer::finish`].
pub struct Writer {
    out: BufWriter<File>,
    tmp: PathBuf,
    path: PathBuf,
    model: Fingerprint,
    entries: Vec<Entry>,
    pos: u64,
}

/// Where one section's bytes go: its offsets are from the section's start, which is [`ALIGN`]ed in
/// the file, so [`Section::align`] lines a record up in the file too.
pub struct Section<'a> {
    w: &'a mut Writer,
    start: u64,
    hash: Hash64,
}

impl Section<'_> {
    /// Bytes written to this section so far.
    pub fn position(&self) -> u64 {
        self.w.pos - self.start
    }

    pub fn write(&mut self, b: &[u8]) -> Result<(), String> {
        self.hash.update(b);
        self.w.out.write_all(b).map_err(|e| format!("{}: {e}", self.w.tmp.display()))?;
        self.w.pos += b.len() as u64;
        Ok(())
    }

    /// Pad with zeros to the next multiple of `to` (a power of two, at most [`ALIGN`]) from the
    /// section's start, which is the same boundary in the file.
    pub fn align(&mut self, to: u64) -> Result<(), String> {
        debug_assert!(to.is_power_of_two() && to <= ALIGN);
        let pad = self.position().next_multiple_of(to) - self.position();
        self.write(&vec![0; pad as usize])
    }
}

impl Writer {
    /// Start a sidecar for the model `model` identifies, to be renamed to `path` on finish.
    pub fn create(path: &Path, model: Fingerprint) -> Result<Writer, String> {
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        let f = File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
        Ok(Writer { out: BufWriter::with_capacity(1 << 20, f), tmp, path: path.to_path_buf(), model, entries: Vec::new(), pos: 0 })
    }

    /// Write one section: `fill` writes its bytes and returns its `meta`, which the index keeps
    /// beside its offset for the gear that reads it. A name may be used once.
    pub fn section(&mut self, name: &str, fill: impl FnOnce(&mut Section) -> Result<serde_json::Value, String>) -> Result<(), String> {
        if self.entries.iter().any(|e| e.name == name) {
            return Err(format!("warp-pack: section {name} written twice"));
        }
        let pad = self.pos.next_multiple_of(ALIGN) - self.pos;
        self.out.write_all(&vec![0; pad as usize]).map_err(|e| format!("{}: {e}", self.tmp.display()))?;
        self.pos += pad;
        let start = self.pos;
        let mut s = Section { w: self, start, hash: Hash64::new() };
        let meta = fill(&mut s)?;
        let hash = s.hash.finish();
        let bytes = self.pos - start;
        self.entries.push(Entry { name: name.to_string(), offset: start, bytes, hash, meta });
        Ok(())
    }

    /// Write the index and tail, flush to disk, and rename over `path`.
    pub fn finish(mut self) -> Result<PathBuf, String> {
        let io = |e: std::io::Error| format!("{}: {e}", self.tmp.display());
        let sections: Vec<serde_json::Value> = self
            .entries
            .iter()
            .map(|e| serde_json::json!({ "name": e.name, "offset": e.offset, "bytes": e.bytes, "hash": format!("{:016x}", e.hash), "meta": e.meta }))
            .collect();
        let index = serde_json::to_vec(&serde_json::json!({ "version": VERSION, "model": self.model.to_json(), "sections": sections })).map_err(|e| e.to_string())?;
        let at = self.pos;
        self.out.write_all(&index).map_err(io)?;
        self.out.write_all(&at.to_le_bytes()).map_err(io)?;
        self.out.write_all(&(index.len() as u64).to_le_bytes()).map_err(io)?;
        self.out.write_all(MAGIC).map_err(io)?;
        let f = self.out.into_inner().map_err(|e| format!("{}: {e}", self.tmp.display()))?;
        f.sync_all().map_err(|e| format!("{}: {e}", self.tmp.display()))?;
        std::fs::rename(&self.tmp, &self.path).map_err(|e| format!("{} → {}: {e}", self.tmp.display(), self.path.display()))?;
        Ok(self.path)
    }

    /// Abandon the sidecar: the temporary file goes, and `path` is left as it was.
    pub fn abandon(self) {
        let tmp = self.tmp.clone();
        drop(self);
        let _ = std::fs::remove_file(tmp);
    }
}

/// A sidecar mapped for reading, checked to belong to the model it was opened for.
pub struct Sidecar {
    path: PathBuf,
    map: Mmap,
    entries: Vec<Entry>,
}

impl Sidecar {
    /// Map `path` and read its index. A file of another format version, packed from another model,
    /// or cut short is refused with the reason: a gear never reads data derived from other weights.
    pub fn open(path: &Path, model: Fingerprint) -> Result<Sidecar, String> {
        let bad = |why: String| format!("{}: {why}", path.display());
        let f = File::open(path).map_err(|e| bad(e.to_string()))?;
        // SAFETY: the file is opened read-only and the map is never written through. A sidecar is
        // replaced by rename, never rewritten in place, so a mapped one does not change under us.
        let map = unsafe { Mmap::map(&f) }.map_err(|e| bad(format!("mmap: {e}")))?;
        let n = map.len() as u64;
        if n < 24 || &map[map.len() - 8..] != MAGIC {
            return Err(bad("not a lemur .warp sidecar (no LEMURWRP tail): cut short, or another file".into()));
        }
        let at = u64::from_le_bytes(map[map.len() - 24..map.len() - 16].try_into().unwrap());
        let len = u64::from_le_bytes(map[map.len() - 16..map.len() - 8].try_into().unwrap());
        if at.checked_add(len) != Some(n - 24) {
            return Err(bad(format!("index at {at}, {len} bytes, does not end where the tail starts ({})", n - 24)));
        }
        let index: serde_json::Value = serde_json::from_slice(&map[at as usize..(at + len) as usize]).map_err(|e| bad(format!("index: {e}")))?;
        let version = index.get("version").and_then(|v| v.as_u64());
        if version != Some(VERSION) {
            return Err(bad(format!("format version {version:?}; this lemur reads {VERSION}: run lemur warp-pack again")));
        }
        let packed = index.get("model").and_then(Fingerprint::from_json).ok_or_else(|| bad("index names no model".into()))?;
        if packed != model {
            return Err(bad(format!(
                "packed from another model ({} bytes, {:016x}), not this one ({} bytes, {:016x}): run lemur warp-pack again",
                packed.bytes, packed.hash, model.bytes, model.hash
            )));
        }
        let mut entries = Vec::new();
        for s in index.get("sections").and_then(|s| s.as_array()).ok_or_else(|| bad("index lists no sections".into()))? {
            let field = |k: &str| s.get(k).ok_or_else(|| bad(format!("a section without {k}")));
            let e = Entry {
                name: field("name")?.as_str().ok_or_else(|| bad("a section name is not text".into()))?.to_string(),
                offset: field("offset")?.as_u64().ok_or_else(|| bad("a section offset is not a number".into()))?,
                bytes: field("bytes")?.as_u64().ok_or_else(|| bad("a section length is not a number".into()))?,
                hash: field("hash")?.as_str().and_then(|h| u64::from_str_radix(h, 16).ok()).ok_or_else(|| bad("a section hash is not hex".into()))?,
                meta: s.get("meta").cloned().unwrap_or(serde_json::Value::Null),
            };
            if e.offset % ALIGN != 0 || e.offset.checked_add(e.bytes).is_none_or(|end| end > at) {
                return Err(bad(format!("section {} at {}+{} is misaligned or runs past the data", e.name, e.offset, e.bytes)));
            }
            entries.push(e);
        }
        Ok(Sidecar { path: path.to_path_buf(), map, entries })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The names of the sections, in the order they were written.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|e| e.name.as_str())
    }

    /// A section's bytes, starting on an [`ALIGN`] boundary of the file, and its `meta`.
    pub fn section(&self, name: &str) -> Option<(&[u8], &serde_json::Value)> {
        let e = self.entries.iter().find(|e| e.name == name)?;
        Some((&self.map[e.offset as usize..(e.offset + e.bytes) as usize], &e.meta))
    }

    /// A section's offset in the file, for a reader that maps or copies by file position.
    pub fn section_offset(&self, name: &str) -> Option<u64> {
        self.entries.iter().find(|e| e.name == name).map(|e| e.offset)
    }

    /// Re-read every section and check it against its recorded hash: every page of the file is
    /// read, so this is for `warp-pack --verify` and tests, not for a run.
    pub fn verify(&self) -> Result<(), String> {
        for e in &self.entries {
            let mut h = Hash64::new();
            h.update(&self.map[e.offset as usize..(e.offset + e.bytes) as usize]);
            if h.finish() != e.hash {
                return Err(format!("{}: section {} does not match its hash: the file is damaged", self.path.display(), e.name));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir() -> PathBuf {
        let d = std::env::temp_dir().join(format!("lemur-warp-pack-{}-{:?}", std::process::id(), std::thread::current().id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    const MODEL: Fingerprint = Fingerprint { bytes: 1234, hash: 0xfeed_beef };

    fn pack(path: &Path) {
        let mut w = Writer::create(path, MODEL).unwrap();
        w.section("a", |s| {
            s.write(b"hello")?;
            Ok(serde_json::json!({ "n": 5 }))
        })
        .unwrap();
        w.section("b", |s| {
            s.write(&[7; 10])?;
            s.align(64)?;
            assert_eq!(s.position(), 64);
            s.write(&[9; 3])?;
            Ok(serde_json::Value::Null)
        })
        .unwrap();
        w.finish().unwrap();
    }

    #[test]
    fn leave_out_drops_exactly_the_named_sections_and_refuses_an_unknown_name() {
        let names = |ps: &[Producer]| ps.iter().map(|p| p.name).collect::<Vec<_>>();
        let all = names(PRODUCERS);
        for gone in [crate::q4h::SECTION, crate::clip::SECTION] {
            let kept = names(&leaving_out(PRODUCERS, &[gone.to_string()]).unwrap());
            let want: Vec<&str> = all.iter().copied().filter(|n| *n != gone).collect();
            assert_eq!(kept, want, "leaving out {gone}");
        }
        let both = names(&leaving_out(PRODUCERS, &[crate::q4h::SECTION.to_string(), crate::clip::SECTION.to_string()]).unwrap());
        assert_eq!(both.len(), all.len() - 2);
        assert_eq!(names(&leaving_out(PRODUCERS, &[]).unwrap()), all, "nothing named, nothing left out");
        let err = leaving_out(PRODUCERS, &["proj.q4".to_string()]).err().expect("an unknown section is refused");
        assert!(err.contains("proj.q4") && err.contains(crate::q4h::SECTION), "{err}");
    }

    #[test]
    fn a_sidecar_reads_back_every_section_aligned_with_its_meta() {
        let p = dir().join("m.warp");
        pack(&p);
        let s = Sidecar::open(&p, MODEL).unwrap();
        assert_eq!(s.names().collect::<Vec<_>>(), ["a", "b"]);
        let (a, meta) = s.section("a").unwrap();
        assert_eq!((a, meta["n"].as_u64()), (&b"hello"[..], Some(5)));
        let (b, _) = s.section("b").unwrap();
        assert_eq!(b.len(), 67);
        assert_eq!((&b[..10], &b[64..]), (&[7u8; 10][..], &[9u8; 3][..]));
        for n in ["a", "b"] {
            assert_eq!(s.section_offset(n).unwrap() % ALIGN, 0, "section {n} starts on a page");
        }
        s.verify().unwrap();
        assert!(s.section("c").is_none());
        assert!(!p.with_extension("warp.tmp").exists(), "the temporary file is renamed away");
    }

    #[test]
    fn a_sidecar_from_another_model_is_refused_by_name() {
        let p = dir().join("other.warp");
        pack(&p);
        let e = Sidecar::open(&p, Fingerprint { bytes: 1234, hash: 1 }).err().expect("refused");
        assert!(e.contains("packed from another model"), "{e}");
    }

    #[test]
    fn a_cut_short_or_damaged_sidecar_is_refused() {
        let p = dir().join("cut.warp");
        pack(&p);
        let full = std::fs::read(&p).unwrap();
        std::fs::write(&p, &full[..full.len() - 5]).unwrap();
        assert!(Sidecar::open(&p, MODEL).err().expect("refused").contains("not a lemur .warp"));
        let mut bent = full.clone();
        bent[1] ^= 1; // inside section "a"
        std::fs::write(&p, &bent).unwrap();
        let s = Sidecar::open(&p, MODEL).expect("the index is intact");
        assert!(s.verify().err().expect("damage found").contains("section a"));
    }

    #[test]
    fn an_abandoned_pack_leaves_no_file_and_the_old_one_stands() {
        let p = dir().join("keep.warp");
        pack(&p);
        let before = std::fs::read(&p).unwrap();
        let mut w = Writer::create(&p, Fingerprint { bytes: 9, hash: 9 }).unwrap();
        w.section("x", |s| {
            s.write(b"partial")?;
            Ok(serde_json::Value::Null)
        })
        .unwrap();
        w.abandon();
        assert_eq!(std::fs::read(&p).unwrap(), before);
        assert!(!p.with_extension("warp.tmp").exists());
    }

    /// Every calibrated section, each made on its own and then all made together, into two sidecars.
    fn calibrated_alone_and_together() -> (Sidecar, Sidecar, usize, usize) {
        let mut s = 0x0f05_ed0c_a11b_0001u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false, true, true], 8, 64, 96);
        // More than one chunk, the last one short.
        let tokens: Vec<u32> = (0..CALIB_CHUNK + 40).map(|_| (rnd() % net.cfg.vocab as u64) as u32).collect();
        let calibrated: Vec<&Producer> = PRODUCERS.iter().filter(|p| p.collect.is_some()).collect();
        assert_eq!(calibrated.len(), 6, "4-bit experts, lda, reap, teal, layer drop and clip");
        let d = dir();
        let before = crate::qwen3::calibrations();
        let alone = d.join("alone.warp");
        let mut w = Writer::create(&alone, MODEL).unwrap();
        for p in &calibrated {
            let c = (p.collect.unwrap())(&net, &file, tokens.len());
            w.section(p.name, |s| fill_alone(&net, &file, &tokens, c, s)).unwrap();
        }
        w.finish().unwrap();
        let reads_alone = crate::qwen3::calibrations() - before;
        let before = crate::qwen3::calibrations();
        let together = d.join("together.warp");
        let mut all: Vec<Box<dyn Collect + '_>> = calibrated.iter().map(|p| (p.collect.unwrap())(&net, &file, tokens.len())).collect();
        calibrate_all(&net, &file, &tokens, &mut all).unwrap();
        let mut w = Writer::create(&together, MODEL).unwrap();
        for (p, c) in calibrated.iter().zip(all) {
            w.section(p.name, |s| c.write(s)).unwrap();
        }
        w.finish().unwrap();
        let reads_together = crate::qwen3::calibrations() - before;
        (Sidecar::open(&alone, MODEL).unwrap(), Sidecar::open(&together, MODEL).unwrap(), reads_alone, reads_together)
    }

    /// The 4-bit experts take the calibration text when there is one (weighted rounding, `q4`'s
    /// collector) and are `fill`'s plain rounding when there is none, so a pack without `--calib`
    /// writes what it always wrote.
    #[test]
    fn the_4_bit_experts_are_calibrated_only_when_there_is_a_calibration_text() {
        let q4 = PRODUCERS.iter().find(|p| p.name == crate::q4::SECTION).unwrap();
        assert!(collector_for(q4, &[]).is_none(), "no --calib: fill's plain rounding");
        assert!(collector_for(q4, &[1, 2, 3]).is_some(), "--calib: the weighted collector");
        let teal = PRODUCERS.iter().find(|p| p.name == crate::teal::SECTION).unwrap();
        assert!(collector_for(teal, &[1, 2, 3]).is_some(), "a calibrated section keeps its collector");
    }

    #[test]
    fn every_calibrated_section_comes_from_one_read_of_the_calibration_text() {
        let (_, _, alone, together) = calibrated_alone_and_together();
        assert_eq!(alone, 6, "made one at a time, each section reads the text itself");
        assert_eq!(together, 1, "made together, the six sections share one read of the text");
    }

    #[test]
    fn a_calibrated_section_made_with_the_others_is_the_bytes_it_is_alone() {
        let (alone, together, _, _) = calibrated_alone_and_together();
        let names: Vec<&str> = alone.names().collect();
        assert_eq!(names, together.names().collect::<Vec<_>>());
        for n in names {
            let (a, am) = alone.section(n).unwrap();
            let (t, tm) = together.section(n).unwrap();
            assert!(!a.is_empty(), "{n} wrote something");
            assert_eq!(a, t, "{n}: the same bytes");
            assert_eq!(am, tm, "{n}: the same meta");
        }
    }

    #[test]
    fn the_hash_does_not_depend_on_how_the_bytes_were_split() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 31 % 251) as u8).collect();
        let mut whole = Hash64::new();
        whole.update(&data);
        for cut in [1, 3, 7, 8, 9, 500, 999] {
            let mut h = Hash64::new();
            h.update(&data[..cut]);
            h.update(&data[cut..]);
            assert_eq!(h.finish(), whole.finish(), "split at {cut}");
        }
        let mut short = Hash64::new();
        short.update(&data[..999]);
        assert_ne!(short.finish(), whole.finish());
    }
}
