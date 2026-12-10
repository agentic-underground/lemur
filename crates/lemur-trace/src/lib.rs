//! lemur-trace — the witness. It reads what the KERNEL says a run did, never what the runtime says:
//!
//! * timing from the arrival of frames on the child's stdout, stamped here;
//! * process memory from `/proc/<pid>/status`, and the model file's residency inside the process
//!   from `/proc/<pid>/smaps` (the mapping's own `Rss`);
//! * bytes the process pulled from the block device from `/proc/<pid>/io`;
//! * the model file's page-cache residency after the run from `mincore(2)`.
//!
//! The runtime's only part is the framing: under `--frames` it writes [`TOKEN`] after each token
//! and [`READY`] once its weights are mapped. Counting and timing those bytes is done here.

use serde::Serialize;
use std::io::{Read, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Written by the runtime after each generated token.
pub const TOKEN: u8 = 0x1e;
/// Written by the runtime once, when the model is mapped and placed and generation is about to start.
pub const READY: u8 = 0x1d;

#[derive(Debug, Serialize, Default, Clone, PartialEq)]
pub struct Timing {
    /// spawn → READY
    pub load_s: f64,
    /// spawn → first token
    pub first_token_s: f64,
    /// spawn → exit
    pub total_s: f64,
}

#[derive(Debug, Serialize, Default, Clone, PartialEq)]
pub struct Tokens {
    pub generated: usize,
    /// (generated − 1) / (last − first): the steady decode rate, prompt excluded.
    pub decode_tokens_per_s: f64,
    /// The prompt's length in tokens as the child was fed it, when the caller counted it
    /// ([`Options::prompt_tokens`]): the context a learned row was measured at, on the record.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<usize>,
    /// The prompt's tokens over the time from READY to the first token: how fast it was read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_per_s: Option<f64>,
}

/// The rate the prompt was read at: `prompt` tokens from READY to the first token. None without a
/// counted prompt or a first token after READY.
pub fn prompt_rate(t: &Timing, prompt: Option<usize>) -> Option<f64> {
    let secs = t.first_token_s - t.load_s;
    prompt.filter(|_| t.first_token_s > 0.0 && secs > 0.0).map(|p| p as f64 / secs)
}

/// From the frame arrival times (seconds since spawn).
pub fn timing(ready: Option<f64>, tokens: &[f64], total: f64) -> (Timing, Tokens) {
    let first = tokens.first().copied().unwrap_or(0.0);
    let rate = match tokens {
        [a, .., b] if b > a => (tokens.len() - 1) as f64 / (b - a),
        _ => 0.0,
    };
    (
        Timing { load_s: ready.unwrap_or(0.0), first_token_s: first, total_s: total },
        Tokens { generated: tokens.len(), decode_tokens_per_s: rate, prompt: None, prompt_tokens_per_s: None },
    )
}

#[derive(Debug, Serialize, Default, Clone)]
pub struct Weights {
    pub file: PathBuf,
    pub file_bytes: u64,
    /// mincore over the whole file just before the run started — after the eviction, if cold.
    pub page_cache_before_bytes: Option<u64>,
    /// The witness asked the kernel to drop the file from the page cache before the run.
    pub cold_start: bool,
    /// The mapping's Rss in the process at its last reading: weights in RAM, in lemur.
    pub resident_in_process_bytes: u64,
    /// mincore over the whole file after the run: weights the kernel still holds in RAM.
    pub page_cache_bytes: u64,
    /// file − page cache: weights that live only on the SSD right now.
    pub ssd_only_bytes: u64,
}

#[derive(Debug, Serialize, Default, Clone)]
pub struct Process {
    pub peak_rss_bytes: u64,
    pub rss_anon_bytes: u64,
    pub rss_file_bytes: u64,
    /// /proc/<pid>/io read_bytes: what the process caused to be fetched from the block device.
    pub block_read_bytes: u64,
    /// read_bytes between the first and the last token frame, over the tokens between them: what
    /// one steady decode step costs in SSD reads. None with fewer than two tokens.
    pub ssd_read_per_token_bytes: Option<f64>,
    /// RssAnon between the first and last token frame, per token: what a token of context costs
    /// in RAM — the KV cache, when it lives there.
    pub anon_growth_per_token_bytes: Option<f64>,
    /// AnonHugePages at the last of those readings. A buffer the kernel backs with a 2 MiB page is
    /// faulted whole at its first touch, so its growth lands before the slope's first reading.
    pub anon_huge_bytes: Option<u64>,
}

/// From two (read_bytes, tokens seen) readings: the bytes read per token between them.
pub fn per_token(first: Option<(u64, usize)>, last: Option<(u64, usize)>) -> Option<f64> {
    match (first, last) {
        (Some((a, i)), Some((b, j))) if j > i && b >= a => Some((b - a) as f64 / (j - i) as f64),
        _ => None,
    }
}

/// Like `per_token`, for a quantity that may also shrink: the signed change per token.
pub fn slope(first: Option<(u64, usize)>, last: Option<(u64, usize)>) -> Option<f64> {
    match (first, last) {
        (Some((a, i)), Some((b, j))) if j > i => Some((b as f64 - a as f64) / (j - i) as f64),
        _ => None,
    }
}

fn io_now(pid: u32) -> Option<u64> {
    io_read_bytes(&std::fs::read_to_string(format!("/proc/{pid}/io")).ok()?)
}

/// (anonymous, of which in transparent huge pages) from a page-table walk: exact, a few ms.
fn anon_now(pid: u32) -> Option<(u64, u64)> {
    let rollup = std::fs::read_to_string(format!("/proc/{pid}/smaps_rollup")).ok()?;
    Some((status_field(&rollup, "Anonymous")?, status_field(&rollup, "AnonHugePages").unwrap_or(0)))
}

/// A reading taken at the first, and at the latest, stream chunk carrying a token frame.
#[derive(Default)]
struct FirstLast {
    first: Option<(u64, usize)>,
    last: Option<(u64, usize)>,
}

impl FirstLast {
    fn note(&mut self, value: Option<u64>, tokens: usize) {
        if let Some(v) = value {
            self.first = self.first.or(Some((v, tokens)));
            self.last = Some((v, tokens));
        }
    }
}

#[derive(Debug, Serialize, Default, Clone)]
pub struct Report {
    pub exit_code: Option<i32>,
    pub timing: Timing,
    pub tokens: Tokens,
    pub weights: Option<Weights>,
    pub process: Process,
    /// None when NVML cannot be reached: VRAM was not witnessed, which is not the same as zero.
    pub vram: Option<Vram>,
    /// A mixture-of-experts model run cold: which experts it read. None otherwise.
    pub experts: Option<Experts>,
    /// CPU time over the decode, per thread. None when fewer than two readings were taken.
    pub cpu: Option<Cpu>,
}

/// How the run's threads used the CPU between two readings taken during the decode.
#[derive(Debug, Serialize, Default, Clone, PartialEq)]
pub struct Cpu {
    /// Threads that each used at least `BUSY` of a core.
    pub busy_threads: usize,
    /// CPU seconds of the whole process per wall second.
    pub cores: f64,
}

/// The share of a core a thread must use to count as busy.
pub const BUSY: f64 = 0.10;

/// utime + stime, in clock ticks, from a `/proc/<pid>/task/<tid>/stat` line.
pub fn stat_ticks(stat: &str) -> Option<u64> {
    // After "pid (comm) " the fields are numbered from 3 (state); utime is 14 and stime 15. The
    // comm may hold spaces and parentheses, so split after its last ')'.
    let fields: Vec<&str> = stat.get(stat.rfind(')')? + 1..)?.split_whitespace().collect();
    Some(fields.get(11)?.parse::<u64>().ok()? + fields.get(12)?.parse::<u64>().ok()?)
}

/// `(tid, ticks)` for every thread of `pid` that could be read.
fn thread_ticks(pid: u32) -> Vec<(u32, u64)> {
    let Ok(dir) = std::fs::read_dir(format!("/proc/{pid}/task")) else { return Vec::new() };
    dir.flatten()
        .filter_map(|e| {
            let tid = e.file_name().to_str()?.parse().ok()?;
            Some((tid, stat_ticks(&std::fs::read_to_string(e.path().join("stat")).ok()?)?))
        })
        .collect()
}

/// From per-thread ticks read `wall_s` apart, with `hz` ticks a second. A thread missing from
/// `first` started after it, and all of its time counts.
pub fn cpu_use(first: &[(u32, u64)], last: &[(u32, u64)], wall_s: f64, hz: f64) -> Cpu {
    let used: Vec<f64> = last
        .iter()
        .map(|&(tid, t)| {
            let before = first.iter().find(|&&(f, _)| f == tid).map_or(0, |&(_, b)| b);
            t.saturating_sub(before) as f64 / hz
        })
        .collect();
    Cpu { busy_threads: used.iter().filter(|&&s| s >= BUSY * wall_s).count(), cores: used.iter().sum::<f64>() / wall_s }
}

#[derive(Debug, Serialize, Default, Clone)]
pub struct Vram {
    /// The most VRAM NVML reported for the process, over every GPU, at any reading.
    pub peak_process_bytes: u64,
    /// The GPUs, by NVML index (the driver's PCI order, as nvidia-smi numbers them), on which NVML
    /// saw the process hold memory at any reading. Empty for a run that never touched a GPU.
    pub devices: Vec<u32>,
    pub readings: usize,
    /// NVML's figure between the first and last token frame, per token: what a token of context
    /// costs in VRAM, at the allocator's granularity.
    pub growth_per_token_bytes: Option<f64>,
}

/// NVML's per-process VRAM, summed over every device. The driver's account, not the runtime's.
struct NvmlProbe {
    nvml: nvml_wrapper::Nvml,
}

impl NvmlProbe {
    fn open() -> Option<NvmlProbe> {
        nvml_wrapper::Nvml::init().ok().map(|nvml| NvmlProbe { nvml })
    }

    fn process_bytes(&self, pid: u32) -> u64 {
        self.process_devices(pid).iter().map(|(_, b)| b).sum()
    }

    /// Per device the process appears on: (NVML index, bytes held).
    fn process_devices(&self, pid: u32) -> Vec<(u32, u64)> {
        use nvml_wrapper::enums::device::UsedGpuMemory;
        let n = self.nvml.device_count().unwrap_or(0);
        (0..n)
            .filter_map(|i| Some((i, self.nvml.device_by_index(i).ok()?.running_compute_processes().ok()?)))
            .filter_map(|(i, ps)| {
                let mine: Vec<_> = ps.into_iter().filter(|p| p.pid == pid).collect();
                (!mine.is_empty()).then(|| {
                    let b = mine
                        .iter()
                        .map(|p| match p.used_gpu_memory {
                            UsedGpuMemory::Used(b) => b,
                            UsedGpuMemory::Unavailable => 0,
                        })
                        .sum();
                    (i, b)
                })
            })
            .collect()
    }
}

/// `kB` lines of /proc/<pid>/status, in bytes.
pub fn status_field(status: &str, key: &str) -> Option<u64> {
    status.lines().find_map(|l| {
        let rest = l.strip_prefix(key)?.strip_prefix(':')?;
        Some(rest.trim().trim_end_matches("kB").trim().parse::<u64>().ok()? * 1024)
    })
}

/// The `.gguf` mappings in /proc/<pid>/smaps: (path, summed Rss bytes).
pub fn gguf_rss(smaps: &str) -> Option<(PathBuf, u64)> {
    let mut found: Option<(PathBuf, u64)> = None;
    let mut in_gguf = false;
    for l in smaps.lines() {
        let first = l.split_whitespace().next().unwrap_or("");
        if first.contains('-') && first.chars().all(|c| c.is_ascii_hexdigit() || c == '-') {
            let path = l.split_whitespace().nth(5).unwrap_or("");
            in_gguf = path.ends_with(".gguf");
            if in_gguf && found.is_none() {
                found = Some((PathBuf::from(path), 0));
            }
        } else if in_gguf {
            if let (Some(v), Some(f)) = (status_field(l, "Rss"), found.as_mut()) {
                f.1 += v;
            }
        }
    }
    found
}

fn io_read_bytes(io: &str) -> Option<u64> {
    io.lines().find_map(|l| l.strip_prefix("read_bytes:")?.trim().parse().ok())
}

/// Bytes of `path` resident in the page cache, from mincore over a fresh read-only map.
pub fn page_cache_bytes(path: &Path) -> std::io::Result<u64> {
    let (vec, page, len) = resident_pages(path)?;
    let pages = vec.iter().filter(|&&b| b & 1 == 1).count() as u64;
    Ok((pages * page).min(len))
}

/// mincore(2) over the whole file: one byte per page, bit 0 set where the page is in the page
/// cache. Returns (that vector, the page size, the file length).
pub fn resident_pages(path: &Path) -> std::io::Result<(Vec<u8>, u64, u64)> {
    use std::os::fd::AsRawFd;
    let f = std::fs::File::open(path)?;
    let len = f.metadata()?.len() as usize;
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    if len == 0 {
        return Ok((Vec::new(), page as u64, 0));
    }
    // SAFETY: a private read-only map that is never dereferenced, only queried, then unmapped.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0) };
    if p == libc::MAP_FAILED {
        return Err(std::io::Error::last_os_error());
    }
    let mut vec = vec![0u8; len.div_ceil(page)];
    let rc = unsafe { libc::mincore(p, len, vec.as_mut_ptr()) };
    let err = std::io::Error::last_os_error();
    unsafe { libc::munmap(p, len) };
    if rc != 0 {
        return Err(err);
    }
    Ok((vec, page as u64, len as u64))
}

#[derive(Default)]
struct Sample {
    status: String,
    smaps: String,
    io: String,
    peak_rss: u64,
    /// A token frame has arrived: the prompt is done.
    decoding: bool,
    /// When smaps was last walked.
    walked: Option<Instant>,
}

/// The least time between two walks of /proc/<pid>/smaps by the sampler thread.
pub const SMAPS_EVERY: Duration = Duration::from_secs(1);

/// Whether the sampler thread walks /proc/<pid>/smaps now. Reading smaps walks the page tables of
/// every mapping, the whole model file included, and on a 30B at 1,008 prompt tokens that walk,
/// every 50 ms, put 1.6 s on the first token while the prompt faulted the same pages in. So no
/// walk until the first token has arrived, and then at most one every `SMAPS_EVERY`.
pub fn smaps_due(decoding: bool, last: Option<Instant>, now: Instant) -> bool {
    decoding && last.is_none_or(|t| now.duration_since(t) >= SMAPS_EVERY)
}

/// status and io always — the kernel keeps them as counters; smaps when `smaps_due`, or when
/// `force` asks for it: once as the model reports ready, before the prompt faults the weights in,
/// so a run that ends at its first token (and tears down as that token arrives) still has a
/// reading of where its weights lived; and once as the run ends.
fn take_sample(pid: u32, s: &mut Sample, force: bool) {
    let now = Instant::now();
    let walk = force || smaps_due(s.decoding, s.walked, now);
    let rd = |f: &str| std::fs::read_to_string(format!("/proc/{pid}/{f}")).unwrap_or_default();
    let status = rd("status");
    if status_field(&status, "VmRSS").is_none() {
        return; // gone, or a zombie with no memory left to read: keep the last live reading
    }
    s.peak_rss = s.peak_rss.max(status_field(&status, "VmHWM").unwrap_or(0));
    let io = rd("io");
    if !io.is_empty() {
        s.io = io;
    }
    // status and smaps are kept as ONE reading, taken while the weights were mapped, so the
    // process figures and the weight residency describe the same instant.
    if !walk {
        if s.smaps.is_empty() {
            s.status = status;
        }
        return;
    }
    s.walked = Some(now);
    let smaps = rd("smaps");
    if gguf_rss(&smaps).is_some() {
        s.smaps = smaps;
        s.status = status;
    } else if s.smaps.is_empty() {
        s.status = status;
    }
}

/// After the eviction, is the file cold enough for a cold start? Under 1% still cached is; more means
/// another process holds it mapped, and a run then would measure the cache, not the SSD.
pub fn cold_enough(cached: u64, file_bytes: u64) -> Result<(), String> {
    if cached * 100 < file_bytes {
        return Ok(());
    }
    Err(format!(
        "cold start FAILED: {} of the model file is still in the page cache after eviction — another process maps it. Stop it, or run without --cold",
        pct(cached, file_bytes)
    ))
}

/// Ask the kernel to drop `path` from the page cache. Pages another process holds mapped, or dirty
/// ones, may stay — which is why the caller reads the page cache afterwards rather than assuming.
pub fn evict_from_page_cache(path: &Path) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    let f = std::fs::File::open(path)?;
    // SAFETY: advice on a file descriptor we own; it changes no memory of ours.
    let rc = unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    if rc != 0 {
        return Err(std::io::Error::from_raw_os_error(rc));
    }
    Ok(())
}

/// What the witness does before the run, besides watching it.
#[derive(Debug, Default, Clone)]
pub struct Options {
    /// The model file, if the caller knows it: its page cache is read before the run.
    pub model_file: Option<PathBuf>,
    /// Evict `model_file` from the page cache before the run — a start from the SSD.
    pub cold: bool,
    /// For a mixture-of-experts model: where each expert lives in `model_file`, from its tensor
    /// table. After a cold run the page cache says which of them were read.
    pub experts: Option<ExpertMap>,
    /// The prompt's length in tokens, if the caller tokenized it: recorded as `tokens.prompt`.
    pub prompt_tokens: Option<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct ExpertMap {
    pub used_per_token: usize,
    /// Per layer, per expert, the byte ranges of its matrices in the file.
    pub layers: Vec<Vec<Vec<(u64, u64)>>>,
}

#[derive(Debug, Serialize, Default, Clone)]
pub struct Experts {
    pub experts_per_layer: usize,
    pub used_per_token: usize,
    /// Per layer, the experts at least half of whose pages are in the page cache after a cold run:
    /// the ones the run read off the SSD.
    pub touched_per_layer: Vec<u64>,
    /// The bytes of those experts, and of every expert.
    pub touched_bytes: u64,
    pub expert_bytes: u64,
}

/// Which experts a cold run read: page-cache residency per expert, from mincore(2).
pub fn experts_read(map: &ExpertMap, resident: &[u8], page: u64) -> Experts {
    let mut ex = Experts { used_per_token: map.used_per_token, experts_per_layer: map.layers.first().map_or(0, Vec::len), ..Default::default() };
    for layer in &map.layers {
        let mut touched = 0;
        for ranges in layer {
            let (mut pages, mut hit, mut bytes) = (0u64, 0u64, 0u64);
            for &(a, b) in ranges {
                bytes += b - a;
                for p in a / page..b.div_ceil(page) {
                    pages += 1;
                    hit += resident.get(p as usize).map_or(0, |v| (v & 1) as u64);
                }
            }
            ex.expert_bytes += bytes;
            if 2 * hit >= pages && pages > 0 {
                touched += 1;
                ex.touched_bytes += bytes;
            }
        }
        ex.touched_per_layer.push(touched);
    }
    ex
}

/// Run `cmd`, pass its text through to `out`, and witness it.
pub fn witness(cmd: &mut Command, out: &mut dyn Write, opts: &Options) -> std::io::Result<Report> {
    if opts.cold {
        let p = opts.model_file.as_ref().ok_or_else(|| std::io::Error::other("--cold needs the model file"))?;
        evict_from_page_cache(p)?;
    }
    let cache_before = opts.model_file.as_ref().and_then(|p| page_cache_bytes(p).ok());
    if let (true, Some(p), Some(c)) = (opts.cold, &opts.model_file, cache_before) {
        cold_enough(c, std::fs::metadata(p)?.len()).map_err(std::io::Error::other)?;
    }
    // Opened before the clock starts: NVML's own start-up is not the run's.
    let nvml = Arc::new(NvmlProbe::open());
    let t0 = Instant::now();
    let mut child = cmd.stdout(Stdio::piped()).process_group(0).spawn()?;
    let pid = child.id();
    let mut stdout = child.stdout.take().unwrap();

    let sample = Arc::new(Mutex::new(Sample::default()));
    let vram = Arc::new(Mutex::new(nvml.as_ref().as_ref().map(|_| Vram::default())));
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sampler = {
        let (sample, vram, done, nvml) = (sample.clone(), vram.clone(), done.clone(), nvml.clone());
        std::thread::spawn(move || {
            while !done.load(std::sync::atomic::Ordering::Relaxed) {
                take_sample(pid, &mut sample.lock().unwrap(), false);
                if let Some(probe) = nvml.as_ref() {
                    let on = probe.process_devices(pid);
                    if let Some(v) = vram.lock().unwrap().as_mut() {
                        v.peak_process_bytes = v.peak_process_bytes.max(on.iter().map(|(_, b)| b).sum());
                        for (i, _) in on {
                            if !v.devices.contains(&i) {
                                v.devices.push(i);
                                v.devices.sort_unstable();
                            }
                        }
                        v.readings += 1;
                    }
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        })
    };

    let mut ready = None;
    let mut tokens = Vec::new();
    // (reading, tokens seen) at the first and the latest chunk that carried a token frame
    let (mut io, mut anon, mut vram_tok) = (FirstLast::default(), FirstLast::default(), FirstLast::default());
    let mut anon_huge = None;
    // (seconds since spawn, per-thread ticks) at the first and the latest reading in the decode
    let (mut cpu_first, mut cpu_last): (Option<(f64, Vec<(u32, u64)>)>, Option<(f64, Vec<(u32, u64)>)>) = (None, None);
    // NVML costs about a millisecond a call; at most one per 20 ms keeps the reader ahead of the pipe.
    let mut nvml_at = Instant::now() - Duration::from_secs(1);
    let mut buf = [0u8; 4096];
    loop {
        let n = stdout.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let at = t0.elapsed().as_secs_f64();
        let mut text = Vec::with_capacity(n);
        let had = tokens.len();
        let was_ready = ready.is_some();
        for &b in &buf[..n] {
            match b {
                TOKEN => tokens.push(at),
                READY => ready = Some(at),
                _ => text.push(b),
            }
        }
        if !was_ready && ready.is_some() {
            take_sample(pid, &mut sample.lock().unwrap(), true);
        }
        if tokens.len() > had {
            sample.lock().unwrap().decoding = true;
            io.note(io_now(pid), tokens.len());
            if tokens.len() % 8 == 1 {
                let now = anon_now(pid);
                anon.note(now.map(|(a, _)| a), tokens.len());
                if let Some((_, h)) = now {
                    anon_huge = Some(h);
                }
                let reading = (t0.elapsed().as_secs_f64(), thread_ticks(pid));
                if cpu_first.is_none() {
                    cpu_first = Some(reading);
                } else {
                    cpu_last = Some(reading);
                }
            }
            if let Some(probe) = nvml.as_ref() {
                if nvml_at.elapsed() >= Duration::from_millis(20) {
                    vram_tok.note(Some(probe.process_bytes(pid)), tokens.len());
                    nvml_at = Instant::now();
                }
            }
        }
        if tokens.len() % 8 == 1 {
            take_sample(pid, &mut sample.lock().unwrap(), false);
        }
        out.write_all(&text)?;
        out.flush()?;
    }
    // The stream closed: the process is about to exit. One last reading while its maps exist.
    take_sample(pid, &mut sample.lock().unwrap(), true);
    let status = child.wait()?;
    let total = t0.elapsed().as_secs_f64();
    done.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = sampler.join();

    let vram_reading = vram.lock().unwrap().clone();
    let s = sample.lock().unwrap();
    let (timing, mut toks) = timing(ready, &tokens, total);
    toks.prompt = opts.prompt_tokens;
    toks.prompt_tokens_per_s = prompt_rate(&timing, opts.prompt_tokens);
    let weights = gguf_rss(&s.smaps).map(|(file, rss)| {
        let file_bytes = std::fs::metadata(&file).map(|m| m.len()).unwrap_or(0);
        let cached = page_cache_bytes(&file).unwrap_or(0);
        Weights {
            file,
            file_bytes,
            page_cache_before_bytes: cache_before,
            cold_start: opts.cold,
            // smaps counts whole pages; the file's last page is only partly the file
            resident_in_process_bytes: rss.min(file_bytes),
            page_cache_bytes: cached,
            ssd_only_bytes: file_bytes - cached,
        }
    });
    Ok(Report {
        exit_code: status.code(),
        timing,
        tokens: toks,
        weights,
        process: Process {
            peak_rss_bytes: s.peak_rss,
            rss_anon_bytes: status_field(&s.status, "RssAnon").unwrap_or(0),
            rss_file_bytes: status_field(&s.status, "RssFile").unwrap_or(0),
            block_read_bytes: io_read_bytes(&s.io).unwrap_or(0),
            ssd_read_per_token_bytes: per_token(io.first, io.last),
            anon_growth_per_token_bytes: slope(anon.first, anon.last),
            anon_huge_bytes: anon_huge,
        },
        vram: vram_reading.map(|v| Vram { growth_per_token_bytes: slope(vram_tok.first, vram_tok.last), ..v }),
        // Only a cold start can tell: with the file already cached, residency says nothing about the run.
        experts: match (&opts.experts, &opts.model_file) {
            (Some(map), Some(p)) if opts.cold && cache_before.is_some_and(|c| cold_enough(c, std::fs::metadata(p).map_or(0, |m| m.len())).is_ok()) => {
                resident_pages(p).ok().map(|(v, page, _)| experts_read(map, &v, page))
            }
            _ => None,
        },
        cpu: match (cpu_first, cpu_last) {
            (Some((a, first)), Some((b, last))) if b > a => {
                // SAFETY: sysconf reads a constant of the running system.
                let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) } as f64;
                Some(cpu_use(&first, &last, b - a, hz))
            }
            _ => None,
        },
    })
}

pub fn to_json(r: &Report) -> String {
    serde_json::to_string_pretty(r).expect("a report always serialises")
}

fn mib(b: u64) -> String {
    format!("{:.1} MiB", b as f64 / (1u64 << 20) as f64)
}

fn pct(a: u64, b: u64) -> String {
    if b == 0 {
        return "—".into();
    }
    format!("{:.1}%", 100.0 * a as f64 / b as f64)
}

/// The report a person reads.
pub fn render(r: &Report) -> String {
    let mut s = String::new();
    s += "── lemur-trace ── what the kernel saw ─────────────────────────\n";
    s += &format!(
        " tokens   {} generated · decode {:.1} tok/s\n",
        r.tokens.generated, r.tokens.decode_tokens_per_s
    );
    if let (Some(p), Some(rate)) = (r.tokens.prompt, r.tokens.prompt_tokens_per_s) {
        s += &format!(" prompt   {p} tokens read at {rate:.1} tok/s\n");
    }
    s += &format!(
        " timing   model ready (mapped, placed) {:.2} s · first token {:.2} s · total {:.2} s\n",
        r.timing.load_s, r.timing.first_token_s, r.timing.total_s
    );
    if let Some(c) = &r.cpu {
        s += &format!(" cpu      {} threads busy (≥ {:.0}% of a core) · {:.1} cores in all, over the decode\n", c.busy_threads, BUSY * 100.0, c.cores);
    }
    match &r.weights {
        Some(w) => {
            let name = w.file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            s += &format!(" weights  {name} · {}\n", mib(w.file_bytes));
            if let Some(b) = w.page_cache_before_bytes {
                s += &format!(
                    "   in page cache before        {:>12}  {:>6}{}\n",
                    mib(b),
                    pct(b, w.file_bytes),
                    if w.cold_start { "  (cold start: evicted by the witness)" } else { "" }
                );
            }
            s += &format!(
                "   in RAM, mapped into lemur   {:>12}  {:>6}\n",
                mib(w.resident_in_process_bytes),
                pct(w.resident_in_process_bytes, w.file_bytes)
            );
            s += &format!(
                "   in page cache after the run {:>12}  {:>6}\n",
                mib(w.page_cache_bytes),
                pct(w.page_cache_bytes, w.file_bytes)
            );
            s += &format!(
                "   on the SSD only             {:>12}  {:>6}\n",
                mib(w.ssd_only_bytes),
                pct(w.ssd_only_bytes, w.file_bytes)
            );
        }
        None => s += " weights  no .gguf mapping was seen in the process\n",
    }
    s += &format!(
        " process  peak RSS {} · last reading with weights mapped: anon {} + file {} · read from disk {}\n",
        mib(r.process.peak_rss_bytes),
        mib(r.process.rss_anon_bytes),
        mib(r.process.rss_file_bytes),
        mib(r.process.block_read_bytes)
    );
    s += &match r.process.ssd_read_per_token_bytes {
        Some(b) => format!(" ssd      {} read from disk per token while decoding\n", mib(b as u64)),
        None => " ssd      per token: not measured (fewer than two token frames)\n".to_string(),
    };
    let kib = |b: f64| format!("{:.1} KiB", b / 1024.0);
    let vram_growth = r.vram.as_ref().and_then(|v| v.growth_per_token_bytes);
    s += &match (r.process.anon_growth_per_token_bytes, vram_growth) {
        (None, None) => " memory   per token of context: not measured (fewer than two token frames)\n".to_string(),
        (a, v) => format!(
            " memory   per token of context: RAM {} · VRAM {}\n",
            a.map_or("—".into(), kib),
            v.map_or("not witnessed".into(), kib)
        ),
    };
    s += &match &r.vram {
        Some(v) => format!(" vram     peak {} held by lemur, by NVML's account ({} readings)\n", mib(v.peak_process_bytes), v.readings),
        None => " vram     not witnessed — NVML could not be reached\n".to_string(),
    };
    if let Some(e) = &r.experts {
        let n = e.touched_per_layer.len().max(1) as f64;
        let sum: u64 = e.touched_per_layer.iter().sum();
        s += &format!(
            " experts  read off the SSD: {:.1} of {} per layer (min {}, max {}), {} used per token · {} of {} expert weights\n",
            sum as f64 / n,
            e.experts_per_layer,
            e.touched_per_layer.iter().min().unwrap_or(&0),
            e.touched_per_layer.iter().max().unwrap_or(&0),
            e.used_per_token,
            mib(e.touched_bytes),
            mib(e.expert_bytes)
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_weights_page_walk_waits_for_the_first_token_then_runs_once_a_second() {
        let t0 = Instant::now();
        let at = |ms| t0 + Duration::from_millis(ms);
        assert!(!smaps_due(false, None, at(0)), "never during the prompt: the walk races its page faults");
        assert!(!smaps_due(false, None, at(60_000)), "however long the prompt takes");
        assert!(smaps_due(true, None, at(0)), "at the first token");
        assert!(!smaps_due(true, Some(at(1_000)), at(1_999)), "not twice within a second");
        assert!(smaps_due(true, Some(at(1_000)), at(2_000)), "again a second later");
    }

    #[test]
    fn a_cold_start_that_left_the_file_cached_is_refused_and_says_why() {
        let file = 30_960_000_000;
        assert!(cold_enough(file / 1000, file).is_ok(), "0.1% cached is cold");
        let e = cold_enough(file * 669 / 1000, file).expect_err("66.9% cached is not a cold start");
        assert!(e.contains("66.9%") && e.contains("another process"), "{e}");
    }

    #[test]
    fn decode_rate_excludes_the_first_token() {
        let (t, k) = timing(Some(0.1), &[1.0, 1.5, 2.0, 2.5, 3.0], 3.2);
        assert_eq!(k.generated, 5);
        assert_eq!(k.decode_tokens_per_s, 2.0);
        assert_eq!(t.first_token_s, 1.0);
        assert_eq!(t.load_s, 0.1);
        let (_, one) = timing(None, &[1.0], 1.0);
        assert_eq!(one.decode_tokens_per_s, 0.0);
    }

    #[test]
    fn the_prompt_rate_is_its_tokens_from_ready_to_the_first_token() {
        let (t, _) = timing(Some(0.5), &[2.5, 3.0], 3.2);
        assert_eq!(prompt_rate(&t, Some(400)), Some(200.0));
        assert_eq!(prompt_rate(&t, None), None, "no counted prompt, no rate");
        let (never, _) = timing(Some(0.5), &[], 3.2);
        assert_eq!(prompt_rate(&never, Some(400)), None, "no first token, no rate");
    }

    #[test]
    fn per_token_reads_divide_by_tokens_between_the_readings() {
        assert_eq!(per_token(Some((100, 1)), Some((700, 4))), Some(200.0));
        assert_eq!(per_token(Some((100, 3)), Some((100, 3))), None);
        assert_eq!(per_token(None, Some((1, 2))), None);
    }

    #[test]
    fn an_expert_counts_as_read_when_half_its_pages_are_cached() {
        // page 4096; expert 0 spans pages 0-1 and 4, expert 1 pages 2-3
        let map = ExpertMap { used_per_token: 1, layers: vec![vec![vec![(0, 8192), (16384, 20480)], vec![(8192, 16384)]]] };
        let e = experts_read(&map, &[1, 1, 0, 1, 0], 4096);
        assert_eq!(e.touched_per_layer, vec![2]);
        let e = experts_read(&map, &[1, 0, 0, 0, 0], 4096);
        assert_eq!(e.touched_per_layer, vec![0]);
        assert_eq!(e.expert_bytes, 20480);
        let e = experts_read(&map, &[0, 0, 1, 1, 0], 4096);
        assert_eq!((e.touched_per_layer[0], e.touched_bytes), (1, 8192));
    }

    #[test]
    fn slope_is_signed_and_per_token() {
        assert_eq!(slope(Some((1000, 2)), Some((400, 5))), Some(-200.0));
        assert_eq!(slope(Some((0, 1)), Some((900, 4))), Some(300.0));
        assert_eq!(slope(Some((5, 3)), Some((9, 3))), None);
    }

    #[test]
    fn smaps_rss_is_summed_over_the_gguf_mapping_only() {
        let smaps = "\
55d0-55d1 r-xp 00000000 08:01 1 /usr/bin/lemur
Rss:                 100 kB
7f00-7f10 r--s 00000000 08:11 2 /m/Qwen3-0.6B-Q8_0.gguf
Size:             624460 kB
Rss:              600000 kB
7f10-7f20 r--s 00000000 08:11 2 /m/Qwen3-0.6B-Q8_0.gguf
Rss:                  24 kB
7f20-7f30 rw-p 00000000 00:00 0
Rss:                 999 kB
";
        let (p, rss) = gguf_rss(smaps).unwrap();
        assert_eq!(p, PathBuf::from("/m/Qwen3-0.6B-Q8_0.gguf"));
        assert_eq!(rss, 600_024 * 1024);
    }

    #[test]
    fn status_fields_are_bytes() {
        let st = "Name:\tlemur\nVmHWM:\t  2048 kB\nRssAnon:\t 1 kB\n";
        assert_eq!(status_field(st, "VmHWM"), Some(2048 * 1024));
        assert_eq!(status_field(st, "RssAnon"), Some(1024));
        assert_eq!(status_field(st, "RssFile"), None);
    }
}
