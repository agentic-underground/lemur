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
