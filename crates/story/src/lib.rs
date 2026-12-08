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

/// A child in its own process group, killed with the group when dropped.
pub struct Run {
    child: Option<Child>,
}

impl Run {
    pub fn spawn(cmd: &mut Command) -> Run {
        let child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .stdin(Stdio::null())
            .process_group(0)
            .spawn()
            .unwrap_or_else(|e| panic!("cannot start {:?}: {e}", cmd.get_program()));
        Run { child: Some(child) }
    }

    /// The child's process id, while it has not been waited for.
    pub fn id(&self) -> u32 {
        self.child.as_ref().expect("a running child").id()
    }

    pub fn wait(mut self) -> Output {
        self.child.take().unwrap().wait_with_output().expect("wait")
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        if let Some(c) = &self.child {
            // SAFETY: killpg on the group this harness created; failure only means it is gone.
            unsafe { libc::killpg(c.id() as i32, libc::SIGKILL) };
        }
    }
}
