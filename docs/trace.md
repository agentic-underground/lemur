# lemur-trace — the witness

[README](../README.md) · [placement](placement.md) · **trace** · [tune](tune.md) · [bench](bench.md) · [models](models.md) · [status](status.md)

**The thing that makes a placement is never the thing that reports what it did.** `lemur run
--trace` starts lemur as a child process and watches it from outside. It reads the GPU driver, the
kernel's accounts of memory and I/O, and the stream of tokens as it arrives. It never reads lemur's own
bookkeeping, so a placement that claims VRAM it did not get, or reads from the SSD it says it
skipped, cannot pass.

```sh
lemur run --model qwen3-0.6b --prompt "..." --trace                    # a report on stderr
lemur run --model qwen3-0.6b --prompt "..." --trace --trace-out t.json # and as JSON
lemur run --model qwen3-0.6b --prompt "..." --trace --cold             # start from the SSD
```

## What it reads, and from where

| question | source |
|---|---|
| how fast did it decode? | timestamps taken by the witness as each token arrives on the child's stream: first token, last token, and the count between them |
| how much VRAM did lemur hold, and on which GPUs? | NVML's per-process accounting, the same one `nvidia-smi` reads, polled through the run; the peak, the number of readings, and the cards it saw the process on |
| how much did VRAM grow per token? | the NVML reading at the first token and at the last |
| which weights were in RAM? | the model file's mapping in `/proc/<pid>/smaps` (its own `Rss`), the process's memory from `/proc/<pid>/status`, and `mincore(2)` over the model file before and after the run |
| what came off the SSD? | `/proc/<pid>/io` (bytes the process caused to be read from block devices), at the first and the last token |
| what does a token of context cost in RAM? | anonymous RSS from `/proc/<pid>/status`, at the first and the last token |
| which experts did a MoE run touch? | after a `--cold` start, `mincore(2)` over the file, laid over the GGUF's own tensor table: an expert whose pages are at least half cached was read |
| how many threads did the decode's CPU work, and how many cores did it use? | every thread's `utime` + `stime` from `/proc/<pid>/task/<tid>/stat`, read at the first decode reading and at the last. A thread that used at least 10% of a core over that window counts as busy; the process's CPU seconds over the window, divided by its wall seconds, is its cores |

The CPU reading is a count the kernel kept, not lemur's thread setting, so a run that asks for twelve
threads and gets fewer cannot report twelve. On the desktop at `f1eb212`, when lemur's pool was 12, Qwen3-0.6B, 128 tokens:

```text
--vram 0     cpu      12 threads busy (≥ 10% of a core) · 11.7 cores in all, over the decode
--vram 14    cpu      13 threads busy (≥ 10% of a core) · 9.8 cores in all, over the decode
```

The split run is the CPU pool plus the thread that drives the GPU.

`--cold` has the witness drop the model file from the page cache (`posix_fadvise(DONTNEED)`) before
the child starts, and confirm with `mincore(2)` that it is gone. That makes "read off the SSD" a
measurement rather than a guess.

## The JSON

`--trace-out` writes one object. Its sections, with the fields a real run on `f1eb212`'s code wrote:

| section | fields |
|---|---|
| `tokens` | `generated`, `decode_tokens_per_s` |
| `timing` | `load_s`, `first_token_s`, `total_s` |
| `vram` | `peak_process_bytes`, `growth_per_token_bytes`, `readings`, `devices` (NVML indices) |
| `process` | `peak_rss_bytes`, `rss_file_bytes`, `rss_anon_bytes`, `anon_growth_per_token_bytes`, `anon_huge_bytes` (memory the kernel backs with 2 MiB pages), `block_read_bytes`, `ssd_read_per_token_bytes` |
| `weights` | `file`, `file_bytes`, `cold_start`, `page_cache_before_bytes`, `page_cache_bytes`, `resident_in_process_bytes`, `ssd_only_bytes` |
| `experts` | for a MoE run: experts read per layer, and the bytes of expert weights read; `null` otherwise |
| `cpu` | `busy_threads`, `cores`; `null` when the decode was too short for two readings |
| `exit_code` | the child's |

[`lemur tune`](tune.md) scores every candidate from these reports, and the story tests assert on
them. So the numbers in [bench](bench.md) come from the same instrument a user runs.
