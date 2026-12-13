//! The story harness: find the real `lemur` binary and a real model, run it in its own process
//! group, and kill that group on drop — docs/APPARATUS.md §4.

use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};

/// The release binary `just story` builds. `LEMUR_BIN` overrides it.
pub fn lemur_bin() -> PathBuf {
    if let Some(p) = std::env::var_os("LEMUR_BIN") {
        return PathBuf::from(p);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/release/lemur")
}

/// A model file in `LEMUR_MODELS`, or `None` with the reason — the caller prints SKIPPED.
pub fn model(file: &str) -> Result<PathBuf, String> {
    let dir = std::env::var_os("LEMUR_MODELS")
        .ok_or_else(|| format!("SKIPPED — LEMUR_MODELS is not set; fetch {file} into it"))?;
    let p = PathBuf::from(dir).join(file);
    if p.is_file() {
        Ok(p)
    } else {
        Err(format!("SKIPPED — {} is missing; fetch {file}", p.display()))
    }
}

/// Hold the machine-wide lock on a model file for as long as the returned file lives: an exclusive
/// flock(2) on `<temp dir>/lemur-story-<file>.lock`, so stories that need a model file to themselves
/// wait for each other — in this binary, or in a gate running in another checkout.
pub fn model_lock(file: &str) -> std::fs::File {
    use std::os::fd::AsRawFd;
    let path = std::env::temp_dir().join(format!("lemur-story-{file}.lock"));
    let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&path).expect("open the model lock file");
    // SAFETY: flock on a descriptor we own; the lock is released when it is closed.
    let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) };
    assert_eq!(rc, 0, "flock {}: {}", path.display(), std::io::Error::last_os_error());
    f
}

/// The 1-minute loadavg under which a rate is worth taking. It is checked once, before timing, and
/// never waited for: a story runs under the server lock, and a waiter holding it stalls every lane.
pub const QUIET_LOAD: f64 = 2.0;

/// The 1-minute loadavg now: `LEMUR_LOADAVG` when set, else /proc/loadavg; infinite if unreadable.
pub fn loadavg() -> f64 {
    let read = std::env::var("LEMUR_LOADAVG").ok().or_else(|| std::fs::read_to_string("/proc/loadavg").ok());
    read.and_then(|s| s.split_whitespace().next()?.parse().ok()).unwrap_or(f64::INFINITY)
}

/// The SKIPPED line for a rate `story` will not take at `load`; None when the box is quiet.
pub fn busy(story: &str, load: f64) -> Option<String> {
    // An unreadable loadavg is infinite; NaN is not under the bar either.
    (load.partial_cmp(&QUIET_LOAD) != Some(std::cmp::Ordering::Less)).then(|| format!("SKIPPED — {story}: loadavg {load}, not under {QUIET_LOAD}; no rate taken on a busy box"))
}

/// Whether `story` may assert a rate: call once BEFORE timing, since its own runs raise the load.
/// A busy box prints the SKIPPED line and answers false; the story's correctness asserts still run.
pub fn quiet(story: &str) -> bool {
    let skip = busy(story, loadavg());
    if let Some(line) = &skip {
        println!("{line}");
    }
    skip.is_none()
}

/// A child in its own process group, killed with the group when dropped.
pub struct Run {
    child: Option<Child>,
}

impl Run {
    pub fn spawn(cmd: &mut Command) -> Run {
        Run::fed(cmd, Stdio::null())
    }

    /// [`Run::spawn`], reading `stdin` instead of nothing.
    pub fn fed(cmd: &mut Command, stdin: Stdio) -> Run {
        let child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .stdin(stdin)
            .process_group(0)
            .spawn()
            .unwrap_or_else(|e| panic!("cannot start {:?}: {e}", cmd.get_program()));
        Run { child: Some(child) }
    }

    /// The child's process id, while it has not been waited for.
    pub fn id(&self) -> u32 {
        self.child.as_ref().expect("a running child").id()
    }

    /// The child's stdout, to read while it runs; [`Run::wait`] then returns none of it.
    pub fn take_stdout(&mut self) -> std::process::ChildStdout {
        self.child.as_mut().expect("a running child").stdout.take().expect("stdout not yet taken")
    }

    /// The child's stdin, when it was fed [`Stdio::piped`], to write while it runs.
    pub fn take_stdin(&mut self) -> std::process::ChildStdin {
        self.child.as_mut().expect("a running child").stdin.take().expect("a piped stdin not yet taken")
    }

    /// Whether the child has exited, without waiting.
    pub fn exited(&mut self) -> bool {
        self.child.as_mut().expect("a running child").try_wait().map(|s| s.is_some()).unwrap_or(true)
    }

    pub fn wait(mut self) -> Output {
        self.child.take().unwrap().wait_with_output().expect("wait")
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        if let Some(c) = &mut self.child {
            // SAFETY: killpg on the group this harness created; failure only means it is gone.
            unsafe { libc::killpg(c.id() as i32, libc::SIGKILL) };
            // Exited, and so given back what it held, before the next step reads what is free.
            let _ = c.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_rate_is_not_taken_on_a_busy_box_and_is_on_a_quiet_one() {
        assert_eq!(super::busy("head", 13.9).as_deref(), Some("SKIPPED — head: loadavg 13.9, not under 2; no rate taken on a busy box"));
        assert_eq!(super::busy("head", 1.2), None);
        assert!(super::busy("head", f64::INFINITY).is_some(), "an unreadable loadavg is not a quiet box");
    }

    #[test]
    fn a_dropped_run_has_exited_before_the_next_step_starts() {
        // A run killed on drop gives its memory back (a card's, too) only once it has exited: the
        // next step's reading of free memory must not see it still held.
        let run = super::Run::spawn(std::process::Command::new("sleep").arg("30"));
        let pid = run.id();
        assert!(std::path::Path::new(&format!("/proc/{pid}")).exists(), "the run started");
        drop(run);
        assert!(!std::path::Path::new(&format!("/proc/{pid}")).exists(), "the dropped run {pid} is still in the process table");
    }
}
