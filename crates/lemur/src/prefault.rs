//! Map a run's expert pages ahead of the run on a helper thread, so the thread that reads them does
//! not take a page fault per 64 KiB. Measured on the 3090's host: a fresh process touching the 20.9 GB
//! a 236-token prompt's experts span took 319–332k minor faults costing 0.57–1.67 s, on the one thread
//! that lays every expert out for its copy to the card.
//!
//! Nothing is read into the page cache that a run would not read, and no byte changes: the helper
//! asks the kernel to fill page-table entries (MADV_POPULATE_READ) for pages of the mapping only.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

/// How much of a range one madvise call covers, so a stop is seen between calls.
const STEP: usize = 8 << 20;

/// A helper populating page tables for byte ranges of a mapping, in the order given. Dropping it
/// stops the helper and waits for it, so it must be dropped before the mapping is.
pub struct Prefault {
    stop: Arc<AtomicBool>,
    done: Option<JoinHandle<Result<(), i32>>>,
}

impl Prefault {
    /// Start populating `ranges` — (offset, length) in bytes into `map` — in order.
    ///
    /// # Safety
    /// `map` must stay mapped until the returned Prefault is dropped.
    pub unsafe fn start(map: &[u8], ranges: Vec<(usize, usize)>) -> Prefault {
        let stop = Arc::new(AtomicBool::new(false));
        let base = map.as_ptr() as usize;
        let len = map.len();
        let page = crate::page_size();
        let flag = stop.clone();
        let done = std::thread::Builder::new()
            .name("lemur-prefault".into())
            .spawn(move || {
                for (off, n) in ranges {
                    let start = off / page * page;
                    let end = (off + n).min(len);
                    let mut at = start;
                    while at < end {
                        if flag.load(Ordering::Relaxed) {
                            return Ok(());
                        }
                        let step = STEP.min(end - at);
                        // SAFETY: [base + at, base + at + step) lies inside the read-only mapping,
                        // which the caller keeps mapped until this thread is joined. POPULATE_READ
                        // only fills page-table entries; a kernel without it returns EINVAL, which
                        // ends the helper and changes nothing: the run faults its pages in as before.
                        if unsafe { libc::madvise((base + at) as *mut libc::c_void, step, libc::MADV_POPULATE_READ) } != 0 {
                            return Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0));
                        }
                        at += step;
                    }
                }
                Ok(())
            })
            .ok();
        Prefault { stop, done }
    }

    /// Wait for the helper to finish every range. Err is the errno of the madvise the kernel
    /// refused, after which the helper mapped nothing more.
    pub fn join(mut self) -> Result<(), i32> {
        match self.done.take() {
            Some(h) => h.join().unwrap_or(Ok(())),
            None => Ok(()),
        }
    }
}

impl Drop for Prefault {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.done.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Prefault;
    use memmap2::Mmap;
    use std::io::Write;

    /// Resident pages of this process backed by a file: RssFile, plus RssShmem, which is where a
    /// file on tmpfs (a /tmp that lives in memory) is counted.
    fn rss_file_kib() -> u64 {
        let s = std::fs::read_to_string("/proc/self/status").unwrap();
        let kib = |key: &str| -> u64 {
            s.lines().find_map(|l| l.strip_prefix(key)).and_then(|v| v.split_whitespace().next()).unwrap().parse().unwrap()
        };
        kib("RssFile:") + kib("RssShmem:")
    }

    #[test]
    fn the_helper_maps_the_pages_it_is_given_and_only_those() {
        let mut f = tempfile_in_target();
        let mib = 64usize;
        f.write_all(&vec![7u8; mib << 20]).unwrap();
        f.flush().unwrap();
        // SAFETY: the file is ours and read-only from here.
        let map = unsafe { Mmap::map(&f) }.unwrap();
        let before = rss_file_kib();
        // The first half only.
        // SAFETY: `map` outlives the helper, which is joined below.
        if let Err(errno) = unsafe { Prefault::start(&map, vec![(0, (mib / 2) << 20)]) }.join() {
            // The kernel cannot populate page tables on request (before Linux 5.14: EINVAL); a run
            // there faults its pages in as it always did, and there is nothing here to measure.
            eprintln!("skipped: the kernel refused MADV_POPULATE_READ with errno {errno}");
            return;
        }
        let grew = rss_file_kib() - before;
        assert!(grew >= ((mib as u64 / 2) << 10) * 9 / 10, "the helper mapped {grew} KiB of the {} KiB it was given", (mib / 2) << 10);
        assert!(grew <= ((mib as u64 / 2) << 10) * 11 / 10 + 1024, "the helper mapped {grew} KiB, past the {} KiB it was given", (mib / 2) << 10);
    }

    fn tempfile_in_target() -> std::fs::File {
        let p = std::env::temp_dir().join(format!("lemur-prefault-test-{}", std::process::id()));
        let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        f
    }
}
