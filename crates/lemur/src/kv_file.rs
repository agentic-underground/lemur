//! A document's KV cache on disk (WB02): what a finished prompt left in every layer's K and V, its
//! tokens and the token it picked next, so a later run of the same model, build, level and
//! placement starts from it instead of reading the document again.
//!
//! The file: `MAGIC`, a little-endian u32 length and that many bytes of JSON (`Identity`, the tokens
//! and the next token), then for each layer its K and then its V for every saved position,
//! position-major (`kvd` elements a position), each element in the cache type's little-endian bytes,
//! and last an FNV-64 (`warp_pack::Hash64`) of every byte before it. It is written beside its path
//! and renamed into place, so a file of that name is always whole; a torn or altered one is refused
//! as damaged.

use crate::warp_pack::Hash64;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

pub const MAGIC: &[u8; 8] = b"LEMURKV2";

/// What a load says of a file whose checksum does not match its contents.
pub const DAMAGED: &str = "the file is damaged: its checksum does not match its contents";

/// Everything a saved cache's bits depend on besides the tokens. A load refuses any difference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    /// `fingerprint` of the model file.
    pub model: String,
    /// The warp level in force; 0 is STRICT.
    pub level: u8,
    /// Bytes an element: 2 for the f16 cache, 4 for f32.
    pub elem: usize,
    /// Layers whose cache the card computed; the rest ran on the CPU.
    pub card_layers: usize,
    pub n_layer: usize,
    /// K or V elements a position in one layer: kv heads × head dim.
    pub kvd: usize,
    /// What the caller adds, by name: the build, the flags and switches that shape the arithmetic
    /// or the placement. A name one side lacks reads "unset" there.
    pub named: Vec<(String, String)>,
}

impl Identity {
    /// Every entry by name, the fixed ones first.
    fn entries(&self) -> Vec<(String, String)> {
        let mut e = vec![
            ("model".to_string(), self.model.clone()),
            ("warp level".to_string(), self.level.to_string()),
            ("cache element bytes".to_string(), self.elem.to_string()),
            ("layers on the card".to_string(), self.card_layers.to_string()),
            ("layers".to_string(), self.n_layer.to_string()),
            ("kv width".to_string(), self.kvd.to_string()),
        ];
        e.extend(self.named.iter().cloned());
        e
    }
}

/// What a load gives a prompt: the saved positions it keeps, and whether the prompt is exactly the
/// saved one, so the saved next token stands and nothing needs computing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reuse {
    pub positions: usize,
    pub whole: bool,
}

/// How much of a saved cache a prompt can use. Positions hold what their tokens and every earlier
/// one made, so the common prefix is exact. Where the prompt is the saved one, all of it, and the
/// saved next token, unless the caller wants the last position's logits (which are not saved): then
/// the last token is read again. Otherwise at least one prompt token is left to read.
pub fn reuse(saved: &[u32], prompt: &[u32], want_logits: bool) -> Reuse {
    if !prompt.is_empty() && prompt == saved && !want_logits {
        return Reuse { positions: saved.len(), whole: true };
    }
    let common = saved.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    Reuse { positions: common.min(prompt.len().saturating_sub(1)), whole: false }
}

/// A fingerprint of a GGUF file without reading its weights: its length and an FNV-1a hash of its
/// first `head` bytes (its metadata and tensor table), as hex.
pub fn fingerprint(file: &[u8], head: usize) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &file[..head.min(file.len())] {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    format!("{}:{h:016x}", file.len())
}

fn header_json(id: &Identity, tokens: &[u32], next: u32) -> serde_json::Value {
    serde_json::json!({
        "model": id.model, "level": id.level, "elem": id.elem,
        "card_layers": id.card_layers, "n_layer": id.n_layer, "kvd": id.kvd,
        "named": id.named.iter().map(|(k, v)| serde_json::json!([k, v])).collect::<Vec<_>>(),
        "tokens": tokens, "next": next,
    })
}

/// Write `id`'s cache: `tokens` (every saved position's token), `next`, and each layer's (K, V)
/// bytes from `layer`, for `tokens.len()` positions. Returns the file's bytes.
pub fn write(path: &Path, id: &Identity, tokens: &[u32], next: u32, mut layer: impl FnMut(usize) -> Result<(Vec<u8>, Vec<u8>), String>) -> Result<u64, String> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let at = |e: std::io::Error| format!("{}: {e}", tmp.display());
    let head = serde_json::to_vec(&header_json(id, tokens, next)).map_err(|e| e.to_string())?;
    let mut w = BufWriter::with_capacity(1 << 22, std::fs::File::create(&tmp).map_err(at)?);
    let (mut hash, mut bytes) = (Hash64::new(), 0u64);
    let mut put = |w: &mut BufWriter<std::fs::File>, b: &[u8]| -> Result<(), String> {
        hash.update(b);
        bytes += b.len() as u64;
        w.write_all(b).map_err(at)
    };
    put(&mut w, MAGIC)?;
    put(&mut w, &(head.len() as u32).to_le_bytes())?;
    put(&mut w, &head)?;
    let want = tokens.len() * id.kvd * id.elem;
    for li in 0..id.n_layer {
        let (k, v) = layer(li)?;
        if k.len() != want || v.len() != want {
            return Err(format!("layer {li}'s cache is {} and {} bytes, {} positions are {want}", k.len(), v.len(), tokens.len()));
        }
        put(&mut w, &k)?;
        put(&mut w, &v)?;
    }
    w.write_all(&hash.finish().to_le_bytes()).map_err(at)?;
    let f = w.into_inner().map_err(|e| format!("{}: {e}", tmp.display()))?;
    f.sync_all().map_err(at)?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(bytes + 8)
}

/// An open saved cache, its header read.
pub struct Reader {
    inp: BufReader<std::fs::File>,
    hash: Hash64,
    pub id: Identity,
    pub tokens: Vec<u32>,
    pub next: u32,
}

impl Reader {
    pub fn open(path: &Path) -> Result<Reader, String> {
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let have = file.metadata().map_err(|e| e.to_string())?.len();
        let mut r = Reader { inp: BufReader::with_capacity(1 << 22, file), hash: Hash64::new(), id: Identity { model: String::new(), level: 0, elem: 0, card_layers: 0, n_layer: 0, kvd: 0, named: Vec::new() }, tokens: Vec::new(), next: 0 };
        let foreign = || format!("not a saved cache (no {} at its start)", String::from_utf8_lossy(MAGIC));
        let mut magic = [0u8; 12];
        r.get(&mut magic).map_err(|_| foreign())?;
        if &magic[..8] != MAGIC {
            return Err(foreign());
        }
        let len = u32::from_le_bytes(magic[8..].try_into().unwrap()) as u64;
        if 12 + len > have {
            return Err(DAMAGED.into());
        }
        let mut head = vec![0u8; len as usize];
        r.get(&mut head)?;
        let j: serde_json::Value = serde_json::from_slice(&head).map_err(|_| DAMAGED.to_string())?;
        let u = |k: &str| j[k].as_u64().map(|x| x as usize).ok_or(DAMAGED.to_string());
        let named = j["named"]
            .as_array()
            .ok_or(DAMAGED)?
            .iter()
            .map(|p| Some((p.get(0)?.as_str()?.to_string(), p.get(1)?.as_str()?.to_string())))
            .collect::<Option<Vec<_>>>()
            .ok_or(DAMAGED)?;
        r.id = Identity { model: j["model"].as_str().ok_or(DAMAGED)?.to_string(), level: u("level")? as u8, elem: u("elem")?, card_layers: u("card_layers")?, n_layer: u("n_layer")?, kvd: u("kvd")?, named };
        r.tokens = j["tokens"].as_array().ok_or(DAMAGED)?.iter().map(|t| t.as_u64().map(|t| t as u32)).collect::<Option<Vec<_>>>().ok_or(DAMAGED)?;
        r.next = u("next")? as u32;
        let want = 12 + len + 2 * (r.id.n_layer * r.tokens.len() * r.id.kvd * r.id.elem) as u64 + 8;
        if have != want {
            return Err(format!("{DAMAGED} ({have} bytes, its header says {want})"));
        }
        Ok(r)
    }

    fn get(&mut self, b: &mut [u8]) -> Result<(), String> {
        self.inp.read_exact(b).map_err(|_| DAMAGED.to_string())?;
        self.hash.update(b);
        Ok(())
    }

    /// Err naming every entry of `want` the file was not saved under.
    pub fn check(&self, want: &Identity) -> Result<(), String> {
        let (have, want) = (self.id.entries(), want.entries());
        let value = |id: &[(String, String)], k: &str| id.iter().find(|(n, _)| n == k).map_or_else(|| "unset".to_string(), |(_, v)| v.clone());
        let keys = want.iter().map(|(k, _)| k).chain(have.iter().map(|(k, _)| k).filter(|k| !want.iter().any(|(w, _)| w == *k)));
        let off: Vec<String> = keys
            .filter_map(|k| {
                let (h, w) = (value(&have, k), value(&want, k));
                (h != w).then(|| format!("{k} {h} (this run's is {w})"))
            })
            .collect();
        if off.is_empty() {
            Ok(())
        } else {
            Err(format!("the saved cache was computed under another {}: the same is needed for the same answer", off.join(", ")))
        }
    }

    /// Every layer in order: `put(li, K, V)` with the first `n` saved positions of each, then the
    /// checksum over every byte of the file. A file that fails it is refused as damaged, after
    /// `put` has seen its layers: the caller drops what it put.
    pub fn layers(mut self, n: usize, mut put: impl FnMut(usize, &[u8], &[u8]) -> Result<(), String>) -> Result<(), String> {
        if n > self.tokens.len() {
            return Err(format!("the saved cache has {} positions, not {n}", self.tokens.len()));
        }
        let plane = self.tokens.len() * self.id.kvd * self.id.elem;
        let take = n * self.id.kvd * self.id.elem;
        let (mut k, mut v) = (vec![0u8; plane], vec![0u8; plane]);
        for li in 0..self.id.n_layer {
            self.get(&mut k)?;
            self.get(&mut v)?;
            put(li, &k[..take], &v[..take])?;
        }
        let want = self.hash.finish();
        let mut h = [0u8; 8];
        self.inp.read_exact(&mut h).map_err(|_| DAMAGED.to_string())?;
        if u64::from_le_bytes(h) != want {
            return Err(DAMAGED.into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id() -> Identity {
        Identity { model: "m".into(), level: 0, elem: 2, card_layers: 1, n_layer: 3, kvd: 4, named: vec![("build".into(), "b".into()), ("--vram".into(), "14".into())] }
    }

    fn tmp(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("lemur-kvfile-{}-{tag}", std::process::id()))
    }

    /// Layer li's K and V for n positions: distinct bytes everywhere, so a misplaced copy shows.
    fn bytes(li: usize, n: usize, kvd: usize, elem: usize) -> (Vec<u8>, Vec<u8>) {
        let len = n * kvd * elem;
        let k = (0..len).map(|i| (i * 7 + li * 31) as u8).collect();
        let v = (0..len).map(|i| (i * 13 + li * 17 + 1) as u8).collect();
        (k, v)
    }

    fn read_all(p: &Path, n: usize) -> Result<Vec<(Vec<u8>, Vec<u8>)>, String> {
        let mut got = Vec::new();
        Reader::open(p)?.layers(n, |_, k, v| {
            got.push((k.to_vec(), v.to_vec()));
            Ok(())
        })?;
        Ok(got)
    }

    #[test]
    fn a_saved_cache_reads_back_every_layer_and_any_prefix_of_its_positions() {
        let (p, id) = (tmp("round"), id());
        let tokens = [5u32, 9, 2, 7, 11];
        let bytes_out = write(&p, &id, &tokens, 42, |li| Ok(bytes(li, tokens.len(), id.kvd, id.elem))).unwrap();
        assert_eq!(bytes_out, std::fs::metadata(&p).unwrap().len());
        assert!(!PathBuf::from(format!("{}.tmp", p.display())).exists(), "the file is renamed into place");
        let r = Reader::open(&p).unwrap();
        assert_eq!((r.id.clone(), r.tokens.clone(), r.next), (id.clone(), tokens.to_vec(), 42));
        r.check(&id).unwrap();
        for n in [5, 3, 0] {
            let got = read_all(&p, n).unwrap();
            assert_eq!(got.len(), id.n_layer);
            for (li, (k, v)) in got.iter().enumerate() {
                let (wk, wv) = bytes(li, 5, id.kvd, id.elem);
                let take = n * id.kvd * id.elem;
                assert_eq!((k.as_slice(), v.as_slice()), (&wk[..take], &wv[..take]), "layer {li}, {n} positions");
            }
        }
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn a_load_names_every_entry_the_cache_was_not_saved_under() {
        let (p, id) = (tmp("refuse"), id());
        write(&p, &id, &[1, 2], 3, |li| Ok(bytes(li, 2, id.kvd, id.elem))).unwrap();
        let r = Reader::open(&p).unwrap();
        let mut other = Identity { level: 3, ..id.clone() };
        other.named[0].1 = "c".into();
        other.named.push(("--kv-f32".into(), "set".into()));
        let err = r.check(&other).unwrap_err();
        assert!(err.contains("build b (this run's is c)") && err.contains("warp level 0 (this run's is 3)") && err.contains("--kv-f32 unset (this run's is set)"), "{err}");
        assert!(!err.contains("model") && !err.contains("--vram"), "{err}");
        let _ = std::fs::remove_file(&p);
    }

    /// Every byte counts: one bit flipped anywhere, or a byte cut off or added, is refused.
    #[test]
    fn a_damaged_or_foreign_file_is_refused() {
        let (p, id) = (tmp("damaged"), id());
        write(&p, &id, &[1, 2, 3], 3, |li| Ok(bytes(li, 3, id.kvd, id.elem))).unwrap();
        let good = std::fs::read(&p).unwrap();
        let try_bytes = |b: &[u8]| {
            std::fs::write(&p, b).unwrap();
            read_all(&p, 3).map(|_| ())
        };
        assert_eq!(try_bytes(&good), Ok(()));
        for at in [good.len() / 2, good.len() - 3, 20, good.len() - 10] {
            let mut bad = good.clone();
            bad[at] ^= 0x10;
            let e = try_bytes(&bad).expect_err(&format!("a bit flipped at byte {at} of {} was not refused", good.len()));
            assert!(e.contains("damaged"), "byte {at}: {e}");
        }
        assert!(try_bytes(&good[..good.len() - 1]).is_err_and(|e| e.contains("damaged")));
        assert!(try_bytes(&[&good[..], &[0u8]].concat()).is_err_and(|e| e.contains("damaged")));
        assert!(try_bytes(b"GGUF\0\0\0\0 not a cache").is_err_and(|e| e.contains("not a saved cache")));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn a_prompt_keeps_the_positions_it_shares_and_reads_at_least_one_token_unless_it_is_the_saved_one() {
        let saved = [1u32, 2, 3, 4];
        assert_eq!(reuse(&saved, &[1, 2, 3, 4], false), Reuse { positions: 4, whole: true });
        // The same prompt, logits wanted: the last token is read again.
        assert_eq!(reuse(&saved, &[1, 2, 3, 4], true), Reuse { positions: 3, whole: false });
        // A second question after the document: the shared prefix.
        assert_eq!(reuse(&saved, &[1, 2, 9, 9, 9], false), Reuse { positions: 2, whole: false });
        // A prompt inside the saved one: all but its last token.
        assert_eq!(reuse(&saved, &[1, 2, 3], false), Reuse { positions: 2, whole: false });
        // Nothing shared.
        assert_eq!(reuse(&saved, &[7], false), Reuse { positions: 0, whole: false });
        assert_eq!(reuse(&saved, &[], false), Reuse { positions: 0, whole: false });
    }

    #[test]
    fn a_fingerprint_follows_the_head_and_the_length_and_not_the_weights() {
        let mut a = vec![0u8; 1000];
        a[..4].copy_from_slice(b"GGUF");
        let mut b = a.clone();
        b[900] = 1;
        assert_eq!(fingerprint(&a, 100), fingerprint(&b, 100), "a weight byte moved the fingerprint");
        b[50] = 1;
        assert_ne!(fingerprint(&a, 100), fingerprint(&b, 100), "a header byte did not");
        assert_ne!(fingerprint(&a, 100), fingerprint(&a[..999], 100), "the length did not");
    }
}
