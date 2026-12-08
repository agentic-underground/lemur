//! How many threads the CPU path runs on: every CPU this process may use on its performance cores.
//!
//! On a hybrid chip a matvec's chunks are shared evenly, so a pool that includes the efficiency
//! cores waits on them. Measured on a desktop CPU whose CPUs 0-11 are six P-cores and 12-15 four E-cores,
//! Qwen3-0.6B decoding on the CPU: 12 threads 67.1 tok/s, 16 threads 61.0. Restricted to CPUs 0-3,
//! both threads of each core beat one: 4 threads 38.6, 2 threads 27.4.

/// Threads for a process allowed `allowed` CPUs, where `performance` lists the performance cores'
/// CPUs (None on a chip with one kind of core): the allowed performance CPUs, or every allowed CPU
/// when none of them is one — capped at `parallelism`, and at least one.
pub fn pool_size(allowed: &[usize], performance: Option<&[usize]>, parallelism: usize) -> usize {
    let fast = performance.map_or(0, |p| allowed.iter().filter(|c| p.contains(c)).count());
    let n = if fast > 0 { fast } else { allowed.len() };
    n.min(parallelism).max(1)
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

/// Size the global pool the CPU path runs on, once. `RAYON_NUM_THREADS` still decides when set.
pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("RAYON_NUM_THREADS").is_some() {
            return;
        }
        // Fails only if the pool already exists, which leaves it as it was.
        let _ = rayon::ThreadPoolBuilder::new().num_threads(default_threads()).build_global();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    // A hybrid desktop CPU: CPUs 0-11 are the two threads of six P-cores, 12-15 four E-cores.
    const P_CORES: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

    #[test]
    fn a_hybrid_chip_runs_on_every_thread_of_its_performance_cores() {
        let all: Vec<usize> = (0..16).collect();
        assert_eq!(pool_size(&all, Some(P_CORES), 16), 12);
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

    #[test]
    fn a_kernel_cpu_list_reads_as_the_cpus_it_names() {
        assert_eq!(parse_cpu_list("0-11\n"), Some((0..12).collect()));
        assert_eq!(parse_cpu_list("0,2,4-7"), Some(vec![0, 2, 4, 5, 6, 7]));
        assert_eq!(parse_cpu_list("x"), None);
    }
}
