# lemur

**Where does a language model live while it runs — and where could it live instead?**

lemur is an LLM runtime written in Rust that decides, tensor by tensor, whether a model's weights
and cache sit in GPU memory, in system RAM or on the SSD — and `lemur-trace`, an analyser that
measures what each placement actually did:

- tokens per second, timed from the output stream
- where each layer really is, read from the GPU driver and the operating system rather than from
  the runtime's own account
- expert residency and eviction in Mixture-of-Experts models
- KV-cache size and placement as the context grows

The aim is a measured answer to a practical question: **what must stay in VRAM, what can be
offloaded to RAM, and what can stay on disk** — and what each choice costs.

Qwen models first.

## Status

Early. A small Qwen3 model generates text on the CPU, or with any number of its layers in VRAM, and
`lemur-trace` reports its speed and where its weights were: in RAM, in the page cache, on the SSD,
and — by the NVIDIA driver's own per-process account — in VRAM.

```sh
export LEMUR_MODELS=/path/to/your/models     # holding e.g. Qwen3-0.6B-Q8_0.gguf
cargo run --release -p lemur-cli -- run --model qwen3-0.6b \
    --prompt "What is the capital of France? Answer in one short sentence." \
    --vram 28 --trace --trace-out trace.json
```

```
The capital of France is Paris.
── lemur-trace ── what the kernel saw ─────────────────────────
 tokens   7 generated · decode 56.3 tok/s
 weights  Qwen3-0.6B-Q8_0.gguf · 609.8 MiB
   in RAM, mapped into lemur      609.8 MiB  100.0%
   in page cache after the run    609.8 MiB  100.0%
   on the SSD only                  0.0 MiB    0.0%
 vram     peak 712.0 MiB held by lemur, by NVML's account (24 readings)
```

One model, three placements, same prompt (decode tokens/s, timed from the stream):

| placement | decode tok/s |
|---|---|
| CPU only (`--vram 0`) | 20.5 |
| 14 of 28 layers in VRAM | 25.0 |
| all 28 layers and the output head in VRAM | 55.3 |

Measured on a 16-thread desktop CPU and an RTX 3060 12 GB, with the model file already in the page
cache.

**Starting from the SSD.** `--cold` has `lemur-trace` drop the model file from the page cache
(`posix_fadvise(DONTNEED)`) before the run, and confirm with `mincore(2)` that it is gone:

| start | page cache before | read off the SSD | first token |
|---|---|---|---|
| cold (`--cold`) | 0% | 610 MiB — the whole file | 3.17 s |
| warm, straight after | 100% | ~0 | 1.31 s |

The bytes read come from the process's own `/proc/<pid>/io`, so they include every page fault on
the memory-mapped weights.

**Leaving layers on the SSD.** `--ssd N` keeps the last N layers out of RAM: after every token
lemur unmaps their pages (`madvise(DONTNEED)`) and drops them from the page cache
(`posix_fadvise(DONTNEED)`), so the next token reads them from the SSD again. `lemur-trace` reports
the bytes read per token while decoding, from `/proc/<pid>/io` at the first and last token:

| placement | decode tok/s | read off the SSD per token |
|---|---|---|
| all 28 layers in RAM | 21.6 | ~0 |
| last 14 layers on the SSD | 1.4 | 222 MiB — the 14 layers' weights |

On this SATA SSD a layer left on disk costs about 16 MiB of reads per token, and decoding drops
fifteenfold — about 310 MB/s of weights read on demand, through page faults. On the GPU path only the weight matrix–vector products run on the device; norms, RoPE,
attention and the KV cache are still on the CPU, so each GPU layer pays a small copy each way.

| crate | what it is |
|---|---|
| `lemur` | GGUF reader (F32, F16, BF16, Q8_0), byte-level BPE tokenizer, Qwen3 forward pass on the CPU; a Q8_0 matvec on the GPU through `cudarc` (CUDA loaded at run time) |
| `lemur-trace` | the witness: timing stamped as tokens arrive on the stream; residency from `/proc/<pid>/smaps`, `/proc/<pid>/io` and `mincore(2)`; VRAM from NVML per process |
| `lemur-cli` | the `lemur` binary — `lemur run --model … --prompt … [--vram N] [--ssd N] [--trace [--cold] [--trace-out FILE]]` |
| `story` | the end-to-end tests: the real binary on a real model; skipped when the model or GPU is absent |

The weights are memory-mapped and read in place, so "where they live" is the kernel's answer, and
`lemur-trace` asks the kernel rather than the runtime.

## Acknowledgements

lemur draws on ideas from two MIT-licensed projects:
[llm.asm](https://github.com/alesha-pro/llm.asm) and
[Strata](https://github.com/Niko1221/Strata). Any code adapted from them keeps its original notice.

## Licence

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
