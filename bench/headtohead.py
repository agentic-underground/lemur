"""Head to head: lemur, llama.cpp (llama-server) and Ollama on one GGUF, timed by one stopwatch.

Every runtime gets the same prompt text (Qwen3's chat template, thinking off, applied here so all
three see identical bytes), greedy sampling, and is asked for --tokens tokens. The clock is this
script's: it timestamps the first and last chunk each runtime streams back, so no runtime's own
account of its speed is used. Peak VRAM is the rise in the card's used memory over the run, from
nvidia-smi polled every 50 ms; it is only meaningful with nothing else starting on the GPU.

Each runtime gets one untimed run before the timed ones: llama.cpp and Ollama load the model into
their server, and lemur, which starts a process per run, warms the page cache and, with
--vram-experts, writes the expert use counts that the timed runs preload. --lemur-args and
--llama-args replace the placement --where picks, for a model larger than the card:

    python3 -I bench/headtohead.py --model Qwen3-30B-A3B-Q8_0.gguf --lemur target/release/lemur \
        --lemur-args '--vram 48 --vram-experts 8' --llama-server llama-server --llama-args '-ngl 999 --n-cpu-moe 34'

    python3 -I bench/headtohead.py --model Qwen3-0.6B-Q8_0.gguf --lemur target/release/lemur \
        --llama-server llama.cpp/build/bin/llama-server --ollama-model qwen3-0.6b-q8 --where gpu

Standard library only. Prints a markdown table and writes the raw runs as JSON with --out.
"""
import argparse, fcntl, json, os, shlex, statistics, subprocess, tempfile, threading, time, urllib.request
from pathlib import Path

USER = "Write a long story about a lemur who learns to run a language model on an old computer."
PROMPT = f"<|im_start|>user\n{USER}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
CTX = 1024  # the servers' context, unless --ctx; it must hold the prompt and every token asked for


def model_lock(model):
    """The lock story::model_lock takes (a flock on <temp>/lemur-story-<file>.lock), held for the whole
    bench so no story test runs this model between the timed runs. Repeated from tools/ab.py."""
    f = open(Path(tempfile.gettempdir()) / f"lemur-story-{Path(model).name}.lock", "a")
    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
    return f


def gpu_used_mib():
    """The used memory of the card the runtimes see: nvidia-smi ignores CUDA_VISIBLE_DEVICES, so name it."""
    cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    dev = os.environ.get("CUDA_VISIBLE_DEVICES")
    if dev:
        cmd += ["-i", dev.split(",")[0]]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


class VramPeak:
    def __enter__(self):
        self.base, self.peak, self.stop = gpu_used_mib(), 0, False
        self.t = threading.Thread(target=self._poll, daemon=True)
        self.t.start()
        return self

    def _poll(self):
        while not self.stop:
            self.peak = max(self.peak, gpu_used_mib())
            time.sleep(0.05)

    def __exit__(self, *exc):
        self.stop = True
        self.t.join()
        self.rise = max(0, self.peak - self.base)


def rate(n, t_first, t_last):
    return (n - 1) / (t_last - t_first) if n > 1 and t_last > t_first else 0.0


def post_stream(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)


def lemur_placement(a):
    if a.lemur_args is not None:
        return shlex.split(a.lemur_args)
    return ["--vram", str(a.layers) if a.where == "gpu" else "0"]


def llama_placement(a):
    if a.llama_args is not None:
        return shlex.split(a.llama_args)
    return ["-ngl", "999" if a.where == "gpu" else "0"]


def rival_env(where):
    """The environment lemur and llama-server start in. A CPU race hides every card: llama.cpp's CUDA build
    offloads large prompt batches to a visible card even at -ngl 0."""
    env = dict(os.environ)
    if where == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def check_off_the_card(where, runs):
    """The witness for rival_env: in a CPU race no rival may hold GPU memory, as read while its model was
    loaded. Ollama runs as a service started elsewhere, so its environment is not ours to set and this
    check is all a CPU race has for it."""
    held = {k: runs[k] for k in ("llama.cpp_vram_mib", "ollama_vram_mib") if runs.get(k)}
    if where == "cpu" and held:
        raise SystemExit(f"a rival held GPU memory during a CPU race: {held}")


def run_lemur(a, tokens):
    cmd = [a.lemur, "run", "--model", a.model, "--raw", "--prompt", PROMPT, "--max-tokens", str(tokens),
           "--ignore-eos", *lemur_placement(a)]
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=rival_env(a.where))
    first = last = None
    text = b""
    while chunk := p.stdout.read1(4096):
        now = time.monotonic()
        first = first or now
        last = now
        text += chunk
    err = p.stderr.read().decode(errors="replace")
    if p.wait() != 0:
        raise SystemExit(f"lemur failed: {err}")
    return dict(tokens=tokens, first_s=first - t0, decode=rate(tokens, first, last), text=text.decode(errors="replace"))


def run_llama(port, tokens):
    body = dict(prompt=PROMPT, n_predict=tokens, ignore_eos=True, temperature=0, top_k=1, stream=True,
                cache_prompt=False)
    t0 = time.monotonic()
    first = last = None
    n, text = 0, ""
    with post_stream(f"http://127.0.0.1:{port}/completion", body) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            ev = json.loads(line[6:])
            if ev.get("content"):
                now = time.monotonic()
                first = first or now
                last = now
                text += ev["content"]
            if ev.get("stop"):
                n = ev.get("tokens_predicted", n)
    return dict(tokens=n, first_s=first - t0, decode=rate(n, first, last), text=text)


def run_ollama(a, tokens):
    num_gpu = 999 if a.where == "gpu" else 0
    body = dict(model=a.ollama_model, prompt=PROMPT, raw=True, stream=True,
                options=dict(temperature=0, top_k=1, num_predict=tokens, num_ctx=a.ctx, num_gpu=num_gpu))
    t0 = time.monotonic()
    first = last = None
    n, text = 0, ""
    with post_stream(f"{a.ollama}/api/generate", body) as r:
        for line in r:
            ev = json.loads(line)
            if ev.get("response"):
                now = time.monotonic()
                first = first or now
                last = now
                text += ev["response"]
            if ev.get("done"):
                n = ev.get("eval_count", n)
    return dict(tokens=n, first_s=first - t0, decode=rate(n, first, last), text=text)


def ollama_unload(a):
    body = dict(model=a.ollama_model, keep_alive=0)
    with post_stream(f"{a.ollama}/api/generate", body) as r:
        r.read()


def start_llama_server(a, port):
    log = open(Path(a.out).with_suffix(".llama-server.log") if a.out else "/dev/null", "w")
    p = subprocess.Popen([a.llama_server, "-m", a.model, *llama_placement(a), "-c", str(a.ctx), "--port", str(port),
                          "--host", "127.0.0.1", "-np", "1"], stdout=log, stderr=subprocess.STDOUT,
                         env=rival_env(a.where))
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if p.poll() is not None:
            raise SystemExit(f"llama-server exited with {p.returncode} while loading (out of VRAM?)")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return p
        except OSError:
            time.sleep(0.5)
    p.kill()
    raise SystemExit("llama-server did not become healthy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lemur")
    ap.add_argument("--llama-server")
    ap.add_argument("--ollama-model")
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    ap.add_argument("--where", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--layers", type=int, default=28, help="the model's layer count: lemur's --vram for 'gpu'")
    ap.add_argument("--lemur-args", help="lemur's placement flags, replacing the --vram that --where picks")
    ap.add_argument("--llama-args", help="llama-server's placement flags, replacing the -ngl that --where picks")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=CTX, help="llama-server's -c and Ollama's num_ctx")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.ctx < a.tokens + 64:
        raise SystemExit(f"--ctx {a.ctx} cannot hold the prompt and {a.tokens} tokens; give at least {a.tokens + 64}")
    lock = model_lock(a.model)  # noqa: F841 — held until the process exits

    runs = {}

    def measure(name, fn, warm=None):
        if warm:
            warm()
        rs = []
        for _ in range(a.reps):
            with VramPeak() as v:
                r = fn()
            r["vram_rise_mib"] = v.rise
            rs.append(r)
        runs[name] = rs

    if a.lemur:
        measure("lemur", lambda: run_lemur(a, a.tokens), warm=lambda: run_lemur(a, a.tokens))
    if a.llama_server:
        port = 18080
        p = start_llama_server(a, port)
        try:
            measure("llama.cpp", lambda: run_llama(port, a.tokens), warm=lambda: run_llama(port, 8))
            for r in runs["llama.cpp"]:
                r["vram_rise_mib"] = None  # the server held its memory before the clock started
            runs["llama.cpp_vram_mib"] = vram_of_pid(p.pid)
        finally:
            p.terminate()
            p.wait(timeout=30)
    if a.ollama_model:
        try:
            measure("ollama", lambda: run_ollama(a, a.tokens), warm=lambda: run_ollama(a, 8))
            runs["ollama_vram_mib"] = vram_of_ollama()
        finally:
            ollama_unload(a)
    runs["rival_cuda_visible_devices"] = rival_env(a.where).get("CUDA_VISIBLE_DEVICES")

    print(f"\nwhere={a.where}  tokens={a.tokens}  reps={a.reps}  ctx={a.ctx}")
    print(f"lemur: {' '.join(lemur_placement(a))}  ·  llama-server: {' '.join(llama_placement(a))}\n")
    print("| runtime | decode tok/s (median) | runs | tokens |")
    print("|---|---|---|---|")
    for name in ("lemur", "llama.cpp", "ollama"):
        if name in runs:
            d = [r["decode"] for r in runs[name]]
            print(f"| {name} | {statistics.median(d):.1f} | {' · '.join(f'{x:.1f}' for x in d)} | "
                  f"{runs[name][0]['tokens']} |")
    for k in ("llama.cpp_vram_mib", "ollama_vram_mib"):
        if k in runs:
            print(f"{k}: {runs[k]}")
    if "lemur" in runs:
        print(f"lemur vram rise: {[r['vram_rise_mib'] for r in runs['lemur']]}")
    if a.out:
        Path(a.out).write_text(json.dumps(dict(args=vars(a), prompt=PROMPT, runs=runs), indent=1))
    check_off_the_card(a.where, runs)  # after the write, so a refused race still leaves its evidence


def compute_apps():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def vram_of_pid(pid):
    return sum(int(m) for p, _, m in compute_apps() if int(p) == pid)


def vram_of_ollama():
    return [(name, int(m)) for _, name, m in compute_apps() if "ollama" in name]


if __name__ == "__main__":
    main()
