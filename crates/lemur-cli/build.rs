//! Bake the commit into the binary, so a placement file says which lemur measured it: HEAD's short
//! sha, with `-dirty` when the tracked tree differs from HEAD. A build outside a git checkout says
//! `unknown`.

fn git(args: &[&str]) -> Option<String> {
    std::process::Command::new("git")
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn main() {
    let sha = match git(&["rev-parse", "--short", "HEAD"]) {
        Some(s) => {
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            format!("{s}{}", if dirty { "-dirty" } else { "" })
        }
        None => "unknown".into(),
    };
    println!("cargo:rustc-env=LEMUR_SHA={sha}");
    // HEAD moving, the index changing, or any source in the workspace changing re-runs this.
    for p in ["../../.git/HEAD", "../../.git/refs/heads", "../../.git/index", "../../crates", "../../Cargo.toml"] {
        println!("cargo:rerun-if-changed={p}");
    }
}
