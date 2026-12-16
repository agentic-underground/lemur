//! How many threads the CPU path runs on: the CPUs this process may use on its performance cores,
//! less one core's pair when there are eight or more.
//!
//! On a hybrid chip a matvec's chunks are shared evenly, so a pool that includes the efficiency
//! cores waits on them. Measured on a desktop CPU whose CPUs 0-11 are six P-cores and 12-15 four E-cores,
//! Qwen3-0.6B decoding on the CPU: 12 threads 67.1 tok/s, 16 threads 61.0. Restricted to CPUs 0-3,
//! both threads of each core beat one: 4 threads 38.6, 2 threads 27.4.

/// Threads for a process allowed `allowed` CPUs, where `performance` lists the performance cores'
/// CPUs (None on a chip with one kind of core): the allowed performance CPUs (less two when there
/// are eight or more), or every allowed CPU when none of them is one — capped at `parallelism`, and
/// at least one.
pub fn pool_size(allowed: &[usize], performance: Option<&[usize]>, parallelism: usize) -> usize {
    let fast = performance.map_or(0, |p| allowed.iter().filter(|c| p.contains(c)).count());
    // On a hybrid chip with eight or more performance threads, one core's pair is left to the
    // rest of the machine: a desktop carrying a session decoded 1.037x faster on 10 of 12, and a
    // quiet server was no slower on 14 of 16.
    let n = match fast {
        0 => allowed.len(),
        f if f >= 8 => f - 2,
        f => f,
    };
    n.min(parallelism).max(1)
}

/// Threads for a prompt's read, which is compute-bound where decode waits on memory: on a hybrid
/// chip whose allowed CPUs include eight or more efficiency CPUs, one thread per allowed core
/// (`core_of` names each CPU's core), performance and efficiency cores alike; elsewhere decode's
/// `pool_size`. Capped at `parallelism`, and at least one.
///
/// Measured on a server CPU of eight P-cores (CPUs 0-15) and sixteen E-cores (16-31), Qwen3-0.6B
/// wholly on the CPU, quiet, ratio of medians at n=11 against decode's 14 threads: 24 threads read
/// a 259-token prompt 1.089x as fast and a 535-token one 1.046x, while decoding 0.989x and 0.972x
/// (after a 64-token and a 903-token prompt), which is why decode keeps its pool. A desktop CPU of
/// six P-cores and four E-cores was swamped at 16 threads, so a chip with fewer keeps decode's pool.
pub fn prompt_pool_size(allowed: &[usize], performance: Option<&[usize]>, core_of: impl Fn(usize) -> usize, parallelism: usize) -> usize {
    let Some(p) = performance else { return pool_size(allowed, performance, parallelism) };
    if allowed.iter().filter(|c| !p.contains(c)).count() < 8 {
        return pool_size(allowed, performance, parallelism);
    }
    let mut cores: Vec<usize> = allowed.iter().map(|&c| core_of(c)).collect();
    cores.sort_unstable();
    cores.dedup();
    cores.len().min(parallelism).max(1)
}

/// The kernel's core for `cpu`: its package and core ids, one number. None where it does not say.
fn core_of(cpu: usize) -> Option<usize> {
    let read = |f: &str| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{f}")).ok()?.trim().parse::<usize>().ok();
    Some(read("physical_package_id")? << 20 | read("core_id")?)
}

/// The prompt pool's size for this process on this machine; decode's where the kernel does not
/// name every allowed CPU's core.
pub fn default_prompt_threads() -> usize {
    let parallelism = std::thread::available_parallelism().map_or(1, |n| n.get());
    let performance = std::fs::read_to_string("/sys/devices/cpu_core/cpus").ok().and_then(|s| parse_cpu_list(&s));
    match allowed_cpus() {
        Some(cpus) if !cpus.is_empty() && cpus.iter().all(|&c| core_of(c).is_some()) => {
            prompt_pool_size(&cpus, performance.as_deref(), |c| core_of(c).unwrap_or(usize::MAX - c), parallelism)
        }
        _ => default_threads(),
    }
}

/// A kernel CPU list — "0-11", "0,2,4-7" — as the CPUs it names.
pub fn parse_cpu_list(s: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => cpus.extend(a.parse::<usize>().ok()?..=b.parse::<usize>().ok()?),
            None => cpus.push(part.parse().ok()?),
        }
    }
    Some(cpus)
}

/// The CPUs this process may run on — its affinity mask, so `taskset` and cgroup limits count.
fn allowed_cpus() -> Option<Vec<usize>> {
    // SAFETY: cpu_set_t is plain data; sched_getaffinity writes at most size_of::<cpu_set_t>() bytes.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return None;
        }
        Some((0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect())
    }
}

/// The pool size for this process on this machine. The kernel lists a hybrid Intel chip's
/// performance cores in /sys/devices/cpu_core/cpus; a chip with one kind of core has no such list.
pub fn default_threads() -> usize {
    let parallelism = std::thread::available_parallelism().map_or(1, |n| n.get());
    let performance = std::fs::read_to_string("/sys/devices/cpu_core/cpus").ok().and_then(|s| parse_cpu_list(&s));
    match allowed_cpus() {
        Some(cpus) if !cpus.is_empty() => pool_size(&cpus, performance.as_deref(), parallelism),
        _ => parallelism,
    }
}

/// The CPUs a pool's threads are kept on: the allowed performance CPUs, which `pool_size` counted.
/// None on a chip with one kind of core, or where no allowed CPU is a performance one (the pool is
/// then sized from every allowed CPU and runs on all of them).
pub fn pin_cpus(allowed: &[usize], performance: Option<&[usize]>) -> Option<Vec<usize>> {
    let p = performance?;
    let fast: Vec<usize> = allowed.iter().copied().filter(|c| p.contains(c)).collect();
    (!fast.is_empty()).then_some(fast)
}

/// The global pool's builder: `threads` threads, each kept on `pin` when it is Some.
fn pool_builder(threads: usize, pin: Option<Vec<usize>>) -> rayon::ThreadPoolBuilder {
    let b = rayon::ThreadPoolBuilder::new().num_threads(threads);
    match pin {
        None => b,
        Some(cpus) => b.start_handler(move |_| keep_on(&cpus)),
    }
}

/// Keep the calling thread on `cpus`. A kernel that refuses leaves it where it was.
fn keep_on(cpus: &[usize]) {
    // SAFETY: cpu_set_t is plain data; CPU_SET writes inside it for any cpu below CPU_SETSIZE, and
    // sched_setaffinity(0, ..) changes only the calling thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus.iter().filter(|&&c| c < libc::CPU_SETSIZE as usize) {
            libc::CPU_SET(c, &mut set);
        }
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

/// Size the global pool the CPU path runs on, once, and keep its threads on the performance CPUs
/// it was sized from. `RAYON_NUM_THREADS` still decides when set, and then nothing is pinned.
pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("RAYON_NUM_THREADS").is_some() {
            return;
        }
        let performance = std::fs::read_to_string("/sys/devices/cpu_core/cpus").ok().and_then(|s| parse_cpu_list(&s));
        let pin = allowed_cpus().and_then(|cpus| pin_cpus(&cpus, performance.as_deref()));
        // Fails only if the pool already exists, which leaves it as it was.
        let _ = pool_builder(default_threads(), pin).build_global();
    });
}

/// While held, the thread that took it runs only on its allowed performance CPUs; dropped, it runs
/// on the CPUs it had before. Threads started meanwhile inherit the performance CPUs.
pub struct OnPerformanceCpus {
    before: Option<Vec<usize>>,
    recorded: bool,
}

/// The CPUs the outermost held `OnPerformanceCpus` took away from its thread; None while none is held.
static DECODE_TOOK: Mutex<Option<Vec<usize>>> = Mutex::new(None);

impl Drop for OnPerformanceCpus {
    fn drop(&mut self) {
        if let Some(cpus) = &self.before {
            keep_on(cpus);
        }
        if self.recorded {
            *DECODE_TOOK.lock().unwrap_or_else(|p| p.into_inner()) = None;
        }
    }
}

/// Called first by a long-lived helper thread — the warm copier, the prefaulter — so one started
/// during a decode runs on the CPUs the decode's thread had before, not on the performance CPUs it
/// inherited. Does nothing while no decode holds `on_performance_cpus`.
pub fn off_the_decode_pin() {
    let took = DECODE_TOOK.lock().unwrap_or_else(|p| p.into_inner()).clone();
    if let Some(cpus) = took {
        keep_on(&cpus);
    }
}

/// Keep the calling thread on its allowed performance CPUs until the guard drops: what decode takes,
/// so the threads started while loading the model and reading the prompt keep every CPU. Nothing
/// changes on a chip with one kind of core, where no allowed CPU is a performance one, or with
/// `RAYON_NUM_THREADS` set.
pub fn on_performance_cpus() -> OnPerformanceCpus {
    let none = OnPerformanceCpus { before: None, recorded: false };
    if std::env::var_os("RAYON_NUM_THREADS").is_some() {
        return none;
    }
    let performance = std::fs::read_to_string("/sys/devices/cpu_core/cpus").ok().and_then(|s| parse_cpu_list(&s));
    let before = allowed_cpus();
    let Some(pin) = before.as_deref().and_then(|cpus| pin_cpus(cpus, performance.as_deref())) else { return none };
    let mut took = DECODE_TOOK.lock().unwrap_or_else(|p| p.into_inner());
    let recorded = took.is_none();
    if recorded {
        *took = before.clone();
    }
    drop(took);
    keep_on(&pin);
    OnPerformanceCpus { before, recorded }
}

/// How many threads the CPU path's parallel work uses: `RAYON_NUM_THREADS` when set, else
/// `default_threads()`.
pub fn threads() -> usize {
    std::env::var("RAYON_NUM_THREADS").ok().and_then(|s| s.parse().ok()).filter(|&n| n > 0).unwrap_or_else(default_threads)
}

type Task<'a> = dyn Fn(usize) + Sync + 'a;

struct Job {
    f: Option<&'static Task<'static>>,
    tasks: usize,
}

struct Shared {
    generation: AtomicU64,
    job: UnsafeCell<Job>,
    next: AtomicUsize,
    done: AtomicUsize,
    panicked: AtomicBool,
    parked: AtomicUsize,
    lock: Mutex<()>,
    wake: Condvar,
    park_after: Duration,
}

// SAFETY: the dispatcher writes `job` only while every worker waits for the next generation, and a
// worker reads it only between seeing a new generation and counting itself done.
unsafe impl Sync for Shared {}

/// Threads that wait for work by spinning, so a parallel region starts in the time it takes a
/// worker to see an atomic change rather than to be woken. A worker idle for `park_after` sleeps
/// until the next dispatch, so a process with no CPU work holds no core.
pub struct Team {
    shared: Arc<Shared>,
    workers: usize,
    busy: Mutex<()>,
}

use std::cell::UnsafeCell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, OnceLock, TryLockError};
use std::time::{Duration, Instant};

/// A worker idle this long stops spinning and sleeps. A CPU decode's gaps between regions are tens
/// of µs; on the desktop, Qwen3-0.6B wholly on the CPU decoded as fast with 100 µs as with 500 µs.
pub const PARK_AFTER: Duration = Duration::from_micros(100);

static TEAM_ON: AtomicBool = AtomicBool::new(false);

/// Run the CPU path's parallel work on the team (`true`) or on the rayon pool. `Model::generate`
/// turns it on exactly when no GPU is in the run: a split run's CPU work sits between GPU work, and
/// workers spinning there slowed the 30B at 12 GiB to 0.94x.
pub fn use_team(on: bool) {
    TEAM_ON.store(on, SeqCst);
}

/// The team, when `use_team` turned it on; `None` means the rayon pool. The team's threads start
/// at its first use, so a run that never turns it on has none.
pub fn active_team() -> Option<&'static Team> {
    TEAM_ON.load(SeqCst).then(team)
}

/// The team the CPU path's matvecs run on, sized like the rest of the CPU path.
pub fn team() -> &'static Team {
    static TEAM: OnceLock<Team> = OnceLock::new();
    TEAM.get_or_init(|| Team::new(threads(), PARK_AFTER))
}

/// How many threads a prompt's read uses: `RAYON_NUM_THREADS` when set (so `--threads` and a
/// placement file size both phases alike), else `default_prompt_threads()`.
pub fn prompt_threads() -> usize {
    std::env::var("RAYON_NUM_THREADS").ok().and_then(|s| s.parse().ok()).filter(|&n| n > 0).unwrap_or_else(default_prompt_threads)
}

/// The team a prompt's read runs on: `team()` itself where the two sizes agree, so most machines
/// start no second team; else a team of its own, which parks once the prompt is read.
pub fn prompt_team() -> &'static Team {
    static TEAM: OnceLock<Option<Team>> = OnceLock::new();
    TEAM.get_or_init(|| Some(prompt_threads()).filter(|&n| n != threads()).map(|n| Team::new(n, PARK_AFTER))).as_ref().unwrap_or_else(team)
}

/// The prompt's team, when `use_team` turned the team on; `None` means the rayon pool.
pub fn active_prompt_team() -> Option<&'static Team> {
    TEAM_ON.load(SeqCst).then(prompt_team)
}

fn claim(next: &AtomicUsize, tasks: usize, f: &Task<'_>) {
    loop {
        let i = next.fetch_add(1, SeqCst);
        if i >= tasks {
            break;
        }
        f(i);
    }
}

fn worker(sh: Arc<Shared>) {
    let mut seen = 0u64;
    loop {
        let since = Instant::now();
        let mut spins = 0u32;
        loop {
            let g = sh.generation.load(SeqCst);
            if g != seen {
                seen = g;
                break;
            }
            spins = spins.wrapping_add(1);
            if spins % 64 == 0 && since.elapsed() > sh.park_after {
                let mut guard = sh.lock.lock().unwrap_or_else(|p| p.into_inner());
                sh.parked.fetch_add(1, SeqCst);
                while sh.generation.load(SeqCst) == seen {
                    guard = sh.wake.wait(guard).unwrap_or_else(|p| p.into_inner());
                }
                sh.parked.fetch_sub(1, SeqCst);
            } else {
                std::hint::spin_loop();
            }
        }
        // SAFETY: see `Shared`.
        let job = unsafe { &*sh.job.get() };
        let (f, tasks) = (job.f.expect("a dispatched job"), job.tasks);
        // A panic stays here, so the worker lives on and still counts itself done.
        if catch_unwind(AssertUnwindSafe(|| claim(&sh.next, tasks, f))).is_err() {
            sh.panicked.store(true, SeqCst);
        }
        sh.done.fetch_add(1, SeqCst);
    }
}

impl Team {
    /// `threads` in all: the dispatching thread and `threads - 1` workers.
    pub fn new(threads: usize, park_after: Duration) -> Team {
        let shared = Arc::new(Shared {
            generation: AtomicU64::new(0),
            job: UnsafeCell::new(Job { f: None, tasks: 0 }),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            parked: AtomicUsize::new(0),
            lock: Mutex::new(()),
            wake: Condvar::new(),
            park_after,
        });
        let workers = threads.max(1) - 1;
        for i in 0..workers {
            let sh = shared.clone();
            std::thread::Builder::new().name(format!("lemur-team-{i}")).spawn(move || worker(sh)).expect("spawn a team worker");
        }
        Team { shared, workers, busy: Mutex::new(()) }
    }

    /// `f(i, chunk)` for every `chunk`-sized piece of `data` (the last may be shorter), one task each.
    pub fn for_each_chunk(&self, data: &mut [f32], chunk: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
        struct Base(*mut f32);
        // SAFETY: each task makes a slice of its own disjoint chunk of `data`, borrowed for the dispatch.
        unsafe impl Sync for Base {}
        impl Base {
            fn at(&self, i: usize) -> *mut f32 {
                self.0.wrapping_add(i)
            }
        }
        let (base, len) = (Base(data.as_mut_ptr()), data.len());
        self.run(len.div_ceil(chunk), &|i| {
            let (s, e) = (i * chunk, ((i + 1) * chunk).min(len));
            // SAFETY: as above; chunk `i` is `data[s..e]`, written by task `i` alone.
            f(i, unsafe { std::slice::from_raw_parts_mut(base.at(s), e - s) });
        });
    }

    /// Run `f(0)` … `f(tasks - 1)`, each exactly once, spread over the team; return when all have.
    /// A dispatch made while the team is busy (from inside a task, or from another thread) runs
    /// its tasks inline on its own thread. A task that panics re-panics here, after every worker
    /// has finished with `f`.
    pub fn run<'a>(&self, tasks: usize, f: &'a Task<'a>) {
        if tasks <= 1 || self.workers == 0 {
            return (0..tasks).for_each(f);
        }
        let _busy = match self.busy.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return (0..tasks).for_each(f),
        };
        let sh = &*self.shared;
        // SAFETY: every worker waits for the next generation (the last dispatch waited for all of
        // them to count themselves done), and this one waits again before `f` goes out of scope.
        unsafe {
            *sh.job.get() = Job { f: Some(std::mem::transmute::<&'a Task<'a>, &'static Task<'static>>(f)), tasks };
        }
        sh.next.store(0, SeqCst);
        sh.done.store(0, SeqCst);
        sh.panicked.store(false, SeqCst);
        sh.generation.fetch_add(1, SeqCst);
        // A worker counts itself parked before its last look at the generation, so either it sees
        // the new one or this sees it parked: no wake is lost.
        if sh.parked.load(SeqCst) > 0 {
            let _l = sh.lock.lock().unwrap_or_else(|p| p.into_inner());
            sh.wake.notify_all();
        }
        let mine = catch_unwind(AssertUnwindSafe(|| claim(&sh.next, tasks, f)));
        while sh.done.load(SeqCst) < self.workers {
            std::hint::spin_loop();
        }
        // SAFETY: as above; no worker reads `job` until the next generation.
        unsafe { (*sh.job.get()).f = None };
        if let Err(p) = mine {
            resume_unwind(p);
        }
        if sh.panicked.load(SeqCst) {
            panic!("a task panicked on a team worker");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    /// Run `body` on a thread of its own and fail, rather than hang, if it takes longer than `secs`.
    fn within(secs: u64, what: &str, body: impl FnOnce() + Send + 'static) {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let r = catch_unwind(AssertUnwindSafe(body));
            let _ = tx.send(r.is_ok());
        });
        match rx.recv_timeout(Duration::from_secs(secs)) {
            Ok(true) => {}
            Ok(false) => panic!("{what}: panicked"),
            Err(_) => panic!("{what}: still running after {secs} s"),
        }
    }

    #[test]
    fn every_task_runs_exactly_once_even_after_the_workers_have_parked() {
        within(20, "dispatching", || {
            let team = Team::new(4, Duration::from_millis(2));
            let counts: Vec<AtomicU32> = (0..1000).map(|_| AtomicU32::new(0)).collect();
            for round in 0..300 {
                if round % 50 == 0 {
                    std::thread::sleep(Duration::from_millis(10)); // long enough for every worker to park
                }
                let tasks = [0, 1, 15, 16, 17, 1000][round % 6];
                counts.iter().for_each(|c| c.store(0, SeqCst));
                team.run(tasks, &|i| {
                    counts[i].fetch_add(1, SeqCst);
                });
                let wrong = counts.iter().enumerate().filter(|(i, c)| c.load(SeqCst) != u32::from(*i < tasks)).count();
                assert_eq!(wrong, 0, "round {round}, {tasks} tasks: {wrong} indices ran other than once");
            }
        });
    }

    #[test]
    fn a_dispatch_inside_a_task_or_beside_one_runs_inline_and_completes() {
        within(20, "dispatching inside and beside", || {
            let team = Arc::new(Team::new(4, Duration::from_millis(2)));
            let inner: Vec<AtomicU32> = (0..64).map(|_| AtomicU32::new(0)).collect();
            team.run(16, &|i| {
                if i == 3 {
                    team.run(64, &|j| {
                        inner[j].fetch_add(1, SeqCst);
                    });
                }
            });
            assert!(inner.iter().all(|c| c.load(SeqCst) == 1), "the nested dispatch ran each task once");

            let beside: Arc<Vec<AtomicU32>> = Arc::new((0..64).map(|_| AtomicU32::new(0)).collect());
            let (t2, b2) = (team.clone(), beside.clone());
            team.run(16, &|i| {
                if i == 0 {
                    let (t, b) = (t2.clone(), b2.clone());
                    std::thread::spawn(move || {
                        t.run(64, &|j| {
                            b[j].fetch_add(1, SeqCst);
                        })
                    })
                    .join()
                    .unwrap();
                }
            });
            assert!(beside.iter().all(|c| c.load(SeqCst) == 1), "the dispatch beside ran each task once");
        });
    }

    #[test]
    fn a_task_that_panics_panics_in_the_caller_and_the_team_still_works() {
        within(20, "a panicking task", || {
            let team = Team::new(4, Duration::from_millis(2));
            for victim in [0usize, 37, 99] {
                let r = catch_unwind(AssertUnwindSafe(|| {
                    team.run(100, &|i| {
                        if i == victim {
                            panic!("task {i}");
                        }
                    })
                }));
                assert!(r.is_err(), "task {victim}'s panic reached the caller");
            }
            let counts: Vec<AtomicU32> = (0..100).map(|_| AtomicU32::new(0)).collect();
            team.run(100, &|i| {
                counts[i].fetch_add(1, SeqCst);
            });
            assert!(counts.iter().all(|c| c.load(SeqCst) == 1), "the team works after the panics");
        });
    }

    // A hybrid desktop CPU: CPUs 0-11 are the two threads of six P-cores, 12-15 four E-cores.
    const P_CORES: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

    #[test]
    fn a_hybrid_chip_runs_on_its_performance_cores_but_one() {
        // Six P-cores: five of them, both threads, and one core's pair left to the rest of the machine.
        let all: Vec<usize> = (0..16).collect();
        assert_eq!(pool_size(&all, Some(P_CORES), 16), 10);
        // Eight P-cores of 32 CPUs (CPUs 0-15): seven of them.
        let all: Vec<usize> = (0..32).collect();
        let p: Vec<usize> = (0..16).collect();
        assert_eq!(pool_size(&all, Some(&p), 32), 14);
    }

    #[test]
    fn only_the_cpus_in_the_affinity_mask_count() {
        // taskset -c 0-3: both threads of two P-cores.
        assert_eq!(pool_size(&[0, 1, 2, 3], Some(P_CORES), 4), 4);
        // taskset -c 0,12,13: one P-core thread; the E-cores are left out.
        assert_eq!(pool_size(&[0, 12, 13], Some(P_CORES), 3), 1);
        // taskset -c 12-15: no performance core allowed, so every allowed CPU.
        assert_eq!(pool_size(&[12, 13, 14, 15], Some(P_CORES), 4), 4);
    }

    #[test]
    fn a_chip_with_one_kind_of_core_runs_on_every_allowed_cpu() {
        let all: Vec<usize> = (0..32).collect();
        assert_eq!(pool_size(&all, None, 32), 32);
    }

    #[test]
    fn never_more_than_the_parallelism_the_process_is_given() {
        let all: Vec<usize> = (0..16).collect();
        assert_eq!(pool_size(&all, Some(P_CORES), 6), 6);
    }

    /// Each CPU's core on a chip whose performance CPUs come in pairs, `2k` and `2k + 1`, and whose
    /// other CPUs are a core each.
    fn paired_below(p: usize) -> impl Fn(usize) -> usize {
        move |c| if c < p { c / 2 } else { c }
    }

    #[test]
    fn a_prompt_on_a_chip_with_eight_or_more_efficiency_cpus_reads_on_one_thread_per_core() {
        // Eight P-cores (CPUs 0-15, two threads each) and sixteen E-cores (CPUs 16-31): 8 + 16.
        let all: Vec<usize> = (0..32).collect();
        let p: Vec<usize> = (0..16).collect();
        assert_eq!(prompt_pool_size(&all, Some(&p), paired_below(16), 32), 24);
        // The same chip with hyper-threading off: P-cores CPUs 0-7, E-cores 8-23.
        let all: Vec<usize> = (0..24).collect();
        let p: Vec<usize> = (0..8).collect();
        assert_eq!(prompt_pool_size(&all, Some(&p), |c| c, 24), 24);
        // Capped at the parallelism the process is given.
        let all: Vec<usize> = (0..32).collect();
        let p: Vec<usize> = (0..16).collect();
        assert_eq!(prompt_pool_size(&all, Some(&p), paired_below(16), 20), 20);
    }

    #[test]
    fn a_prompt_with_fewer_than_eight_efficiency_cpus_reads_on_decodes_pool() {
        // The desktop: six P-cores and four E-cores. Sixteen threads swamped it, so it keeps 10.
        let all: Vec<usize> = (0..16).collect();
        assert_eq!(prompt_pool_size(&all, Some(P_CORES), paired_below(12), 16), pool_size(&all, Some(P_CORES), 16));
        // taskset -c 0-15 on the server: no E-core allowed, so decode's pool.
        let all: Vec<usize> = (0..16).collect();
        let p: Vec<usize> = (0..16).collect();
        assert_eq!(prompt_pool_size(&all, Some(&p), paired_below(16), 16), 14);
        // One kind of core: decode's pool, every allowed CPU.
        let all: Vec<usize> = (0..32).collect();
        assert_eq!(prompt_pool_size(&all, None, |c| c, 32), 32);
    }

    #[test]
    fn a_pool_is_kept_on_the_performance_cpus_it_counted_and_nowhere_on_a_chip_with_one_kind() {
        let all: Vec<usize> = (0..16).collect();
        assert_eq!(pin_cpus(&all, Some(P_CORES)), Some(P_CORES.to_vec()));
        // taskset -c 0,12,13: the one allowed P-core CPU.
        assert_eq!(pin_cpus(&[0, 12, 13], Some(P_CORES)), Some(vec![0]));
        // taskset -c 12-15: no performance CPU allowed, so nothing pinned.
        assert_eq!(pin_cpus(&[12, 13, 14, 15], Some(P_CORES)), None);
        // One kind of core: nothing pinned.
        assert_eq!(pin_cpus(&all, None), None);
    }

    #[test]
    fn on_a_hybrid_chip_every_thread_of_the_decode_pool_runs_only_on_performance_cpus() {
        let Some(p) = std::fs::read_to_string("/sys/devices/cpu_core/cpus").ok().and_then(|s| parse_cpu_list(&s)) else {
            return println!("SKIPPED — no /sys/devices/cpu_core/cpus: not a hybrid chip");
        };
        let allowed = allowed_cpus().expect("this process's affinity");
        let Some(pin) = pin_cpus(&allowed, Some(&p)) else { return println!("SKIPPED — no performance CPU allowed") };
        assert!(allowed.len() > pin.len(), "the test needs an allowed CPU that is not a performance one: allowed {allowed:?}");
        let n = pool_size(&allowed, Some(&p), allowed.len());
        let pool = pool_builder(n, Some(pin.clone())).build().expect("a pool");
        let seen: Vec<Vec<usize>> = pool.broadcast(|_| allowed_cpus().expect("a thread's affinity"));
        assert_eq!(seen.len(), n, "every thread answered");
        for (i, cpus) in seen.iter().enumerate() {
            assert!(cpus.iter().all(|c| pin.contains(c)), "pool thread {i} may run on {cpus:?}, outside the performance CPUs {pin:?}");
        }
    }

    #[test]
    fn on_a_hybrid_chip_a_decode_runs_on_performance_cpus_and_gives_back_every_cpu_when_it_ends() {
        let Some(p) = std::fs::read_to_string("/sys/devices/cpu_core/cpus").ok().and_then(|s| parse_cpu_list(&s)) else {
            return println!("SKIPPED — no /sys/devices/cpu_core/cpus: not a hybrid chip");
        };
        // A thread of its own, so the test thread keeps the CPUs it was given.
        let (before, during, child, after) = std::thread::spawn(|| {
            let before = allowed_cpus().expect("this thread's affinity");
            let (during, child) = {
                let _on = on_performance_cpus();
                (allowed_cpus().expect("this thread's affinity"), std::thread::spawn(|| allowed_cpus().expect("a child's affinity")).join().expect("the child"))
            };
            (before, during, child, allowed_cpus().expect("this thread's affinity"))
        })
        .join()
        .expect("the decoding thread");
        assert!(before.iter().any(|c| !p.contains(c)), "the test needs an allowed CPU that is not a performance one: allowed {before:?}");
        assert!(during.iter().all(|c| p.contains(c)), "during the decode the thread may run on {during:?}, outside the performance CPUs {p:?}");
        assert!(child.iter().all(|c| p.contains(c)), "a thread started during the decode may run on {child:?}, outside {p:?}");
        assert_eq!(after, before, "after the decode the thread runs on {after:?}, not the {before:?} it had");
    }

    #[test]
    fn on_a_hybrid_chip_a_helper_started_during_a_decode_runs_on_every_cpu_the_decoding_thread_had() {
        let Some(p) = std::fs::read_to_string("/sys/devices/cpu_core/cpus").ok().and_then(|s| parse_cpu_list(&s)) else {
            return println!("SKIPPED — no /sys/devices/cpu_core/cpus: not a hybrid chip");
        };
        let (before, helper) = std::thread::spawn(|| {
            let before = allowed_cpus().expect("this thread's affinity");
            let _on = on_performance_cpus();
            let helper = std::thread::spawn(|| {
                off_the_decode_pin();
                allowed_cpus().expect("a helper's affinity")
            });
            (before, helper.join().expect("the helper"))
        })
        .join()
        .expect("the decoding thread");
        assert!(before.iter().any(|c| !p.contains(c)), "the test needs an allowed CPU that is not a performance one: allowed {before:?}");
        assert_eq!(helper, before, "a helper started during the decode runs on {helper:?}, not the {before:?} the decoding thread had");
    }

    #[test]
    fn a_kernel_cpu_list_reads_as_the_cpus_it_names() {
        assert_eq!(parse_cpu_list("0-11\n"), Some((0..12).collect()));
        assert_eq!(parse_cpu_list("0,2,4-7"), Some(vec![0, 2, 4, 5, 6, 7]));
        assert_eq!(parse_cpu_list("x"), None);
    }
}
