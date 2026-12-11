//! Compiled kernels kept between runs, so a launch loads the card's machine code instead of compiling
//! every kernel from source and having the driver translate it.
//!
//! An entry is one module's cubin, named `<module>-<32 hex>.cubin`: the hex is a hash of the KEY, and
//! the file starts with the key itself, checked on every read. The key names everything that decides the
//! machine code (the kernel source, its compile options, NVRTC's version, the card's capability and the
//! driver's version), so a hit is only ever the code this run would have built. A missing, unreadable or
//! foreign entry is compiled again; a cache directory that cannot be made or written is a note, never an
//! error. Each module keeps its `KEEP` most recently used entries.

use std::path::{Path, PathBuf};

/// Entries kept per module, the most recently used: enough for builds alternated in an A/B.
pub const KEEP: usize = 4;

const MAGIC: &[u8] = b"lemur-kernel\n";

/// Where entries live: `LEMUR_KERNEL_CACHE` (`none` keeps no cache), else `$XDG_CACHE_HOME/lemur/kernels`,
/// else `$HOME/.cache/lemur/kernels`. None when there is nowhere to keep them.
pub fn dir(env: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    let set = |k: &str| env(k).filter(|v| !v.is_empty());
    match set("LEMUR_KERNEL_CACHE") {
        Some(v) if v == "none" => None,
        Some(v) => Some(PathBuf::from(v)),
        None => set("XDG_CACHE_HOME")
            .map(|x| PathBuf::from(x).join("lemur").join("kernels"))
            .or_else(|| set("HOME").map(|h| PathBuf::from(h).join(".cache").join("lemur").join("kernels"))),
    }
}

/// FNV-1a over 128 bits: stable across builds and platforms, which a file name has to be.
pub fn hash128(bytes: &[u8]) -> u128 {
    let mut h: u128 = 0x6c62272e07bb014262b821756295c58d;
    for &b in bytes {
        h ^= b as u128;
        h = h.wrapping_mul(0x0000000001000000000000000000013B);
    }
    h
}

/// Where a module's code came from this run.
#[derive(Debug, PartialEq, Eq)]
pub enum From {
    /// Read from the cache.
    Cached,
    /// Compiled; the note says why it could not be kept or read, when that happened.
    Compiled(Option<String>),
}

/// The cubin for `module` under `key`: read from `dir` when an entry for exactly this key is there,
/// else made by `make` and kept for the next run.
pub fn get(dir: Option<&Path>, module: &str, key: &str, make: impl FnOnce() -> Result<Vec<u8>, String>) -> Result<(Vec<u8>, From), String> {
    let Some(dir) = dir else { return Ok((make()?, From::Compiled(None))) };
    let name = format!("{module}-{:032x}.cubin", hash128(key.as_bytes()));
    let path = dir.join(&name);
    let mut note = None;
    match std::fs::read(&path) {
        Ok(bytes) => match entry_code(&bytes, key) {
            Some(code) => {
                // Used now: the newest of this module's entries, whatever pruning comes next.
                let _ = std::fs::File::options().write(true).open(&path).and_then(|f| f.set_modified(std::time::SystemTime::now()));
                return Ok((code.to_vec(), From::Cached));
            }
            None => note = Some(format!("{name} is not this build's code; compiled again")),
        },
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => note = Some(format!("{name} could not be read ({err}); compiled again")),
    }
    let code = make()?;
    if let Err(err) = keep(dir, module, &name, key, &code) {
        note = Some(format!("not kept in {} ({err})", dir.display()));
    }
    Ok((code, From::Compiled(note)))
}

/// The cubin in an entry's bytes, when they start with the magic and exactly `key`, and hold an ELF.
fn entry_code<'a>(bytes: &'a [u8], key: &str) -> Option<&'a [u8]> {
    let rest = bytes.strip_prefix(MAGIC)?.strip_prefix(key.as_bytes())?.strip_prefix(b"\n")?;
    rest.starts_with(b"\x7fELF").then_some(rest)
}

/// Writes the entry beside its name and renames it into place, so a reader sees all of it or none;
/// then drops this module's entries past the `KEEP` most recently used.
fn keep(dir: &Path, module: &str, name: &str, key: &str, code: &[u8]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
    let mut bytes = Vec::with_capacity(MAGIC.len() + key.len() + 1 + code.len());
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(key.as_bytes());
    bytes.push(b'\n');
    bytes.extend_from_slice(code);
    if let Err(err) = std::fs::write(&tmp, &bytes).and_then(|_| std::fs::rename(&tmp, dir.join(name))) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    let prefix = format!("{module}-");
    let mut mine: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .filter(|e| {
            let n = e.file_name();
            let n = n.to_string_lossy();
            n.strip_prefix(&prefix).and_then(|r| r.strip_suffix(".cubin")).is_some_and(|h| h.len() == 32 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        })
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    mine.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, p) in mine.into_iter().skip(KEEP) {
        let _ = std::fs::remove_file(p);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn fresh(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("lemur-kcache-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn cubin(n: u8) -> Vec<u8> {
        let mut v = b"\x7fELF".to_vec();
        v.extend(std::iter::repeat(n).take(64));
        v
    }

    #[test]
    fn a_second_get_of_the_same_key_compiles_nothing() {
        let d = fresh("again");
        let made = Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Ok(cubin(7))
        };
        let (a, fa) = get(Some(&d), "strict", "key one", make).unwrap();
        let (b, fb) = get(Some(&d), "strict", "key one", make).unwrap();
        assert_eq!(made.get(), 1, "the second launch compiled again");
        assert_eq!((a, fa), (cubin(7), From::Compiled(None)));
        assert_eq!((b, fb), (cubin(7), From::Cached));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn another_key_or_module_is_compiled_not_served() {
        let d = fresh("miss");
        get(Some(&d), "strict", "key one", || Ok(cubin(1))).unwrap();
        let (b, fb) = get(Some(&d), "strict", "key two", || Ok(cubin(2))).unwrap();
        assert_eq!((b, fb), (cubin(2), From::Compiled(None)), "another key");
        let (c, fc) = get(Some(&d), "fast", "key one", || Ok(cubin(3))).unwrap();
        assert_eq!((c, fc), (cubin(3), From::Compiled(None)), "another module");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn an_entry_whose_header_names_another_key_is_compiled_again() {
        // The name is a hash of the key; a file at that name holding another key's code (a collision,
        // or a file written by hand) is never served.
        let d = fresh("foreign");
        get(Some(&d), "strict", "key one", || Ok(cubin(1))).unwrap();
        let entry = std::fs::read_dir(&d).unwrap().next().unwrap().unwrap().path();
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(b"key zero\n");
        bytes.extend(cubin(9));
        std::fs::write(&entry, bytes).unwrap();
        let (b, fb) = get(Some(&d), "strict", "key one", || Ok(cubin(1))).unwrap();
        assert_eq!(b, cubin(1));
        assert!(matches!(fb, From::Compiled(Some(_))), "{fb:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_truncated_or_garbage_entry_is_compiled_again_with_a_note_and_replaced() {
        let d = fresh("corrupt");
        get(Some(&d), "strict", "key one", || Ok(cubin(1))).unwrap();
        let entry = std::fs::read_dir(&d).unwrap().next().unwrap().unwrap().path();
        for junk in [&b""[..], b"lemur-kernel\nkey one\n", b"garbage"] {
            std::fs::write(&entry, junk).unwrap();
            let (b, fb) = get(Some(&d), "strict", "key one", || Ok(cubin(1))).unwrap();
            assert_eq!(b, cubin(1));
            assert!(matches!(fb, From::Compiled(Some(_))), "{junk:?}: {fb:?}");
            let (_, again) = get(Some(&d), "strict", "key one", || Ok(cubin(1))).unwrap();
            assert_eq!(again, From::Cached, "{junk:?}: the entry was not replaced");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_cache_that_cannot_be_written_compiles_with_a_note() {
        // A path under a regular file cannot be made a directory: read-only and unmakeable alike.
        let d = fresh("blocked");
        std::fs::create_dir_all(&d).unwrap();
        let file = d.join("a-file");
        std::fs::write(&file, b"x").unwrap();
        let under = file.join("kernels");
        for _ in 0..2 {
            let (b, fb) = get(Some(&under), "strict", "key one", || Ok(cubin(1))).unwrap();
            assert_eq!(b, cubin(1));
            assert!(matches!(fb, From::Compiled(Some(_))), "{fb:?}");
        }
        let (_, none) = get(None, "strict", "key one", || Ok(cubin(1))).unwrap();
        assert_eq!(none, From::Compiled(None), "no cache asked for: nothing to note");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_module_keeps_its_most_recently_used_entries_and_no_more() {
        let d = fresh("prune");
        get(Some(&d), "mma.strict", "other module", || Ok(cubin(0))).unwrap();
        for k in 0..KEEP + 2 {
            get(Some(&d), "strict", &format!("build {k}"), || Ok(cubin(k as u8))).unwrap();
            // mtimes one second apart, whatever the filesystem's resolution.
            for e in std::fs::read_dir(&d).unwrap() {
                let p = e.unwrap().path();
                let t = std::fs::metadata(&p).unwrap().modified().unwrap() - std::time::Duration::from_secs(1);
                std::fs::File::options().write(true).open(&p).unwrap().set_modified(t).unwrap();
            }
        }
        let names: Vec<String> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        assert_eq!(names.iter().filter(|n| n.starts_with("strict-")).count(), KEEP, "{names:?}");
        assert_eq!(names.iter().filter(|n| n.starts_with("mma.strict-")).count(), 1, "another module pruned: {names:?}");
        for k in 2..KEEP + 2 {
            let (_, f) = get(Some(&d), "strict", &format!("build {k}"), || Ok(cubin(k as u8))).unwrap();
            assert_eq!(f, From::Cached, "build {k}, one of the newest {KEEP}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_cache_is_where_lemur_kernel_cache_says_else_the_user_cache() {
        let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|p| p.0 == k).map(|p| p.1.to_string());
        assert_eq!(dir(env(&[("LEMUR_KERNEL_CACHE", "/k"), ("HOME", "/h")])), Some(PathBuf::from("/k")));
        assert_eq!(dir(env(&[("LEMUR_KERNEL_CACHE", "none"), ("HOME", "/h")])), None);
        assert_eq!(dir(env(&[("XDG_CACHE_HOME", "/x"), ("HOME", "/h")])), Some(PathBuf::from("/x/lemur/kernels")));
        assert_eq!(dir(env(&[("HOME", "/h")])), Some(PathBuf::from("/h/.cache/lemur/kernels")));
        assert_eq!(dir(env(&[("LEMUR_KERNEL_CACHE", ""), ("XDG_CACHE_HOME", ""), ("HOME", "/h")])), Some(PathBuf::from("/h/.cache/lemur/kernels")));
        assert_eq!(dir(env(&[])), None);
    }
}
