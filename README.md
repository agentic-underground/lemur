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

Early. A small Qwen3 model generates text on the CPU, or with any number of its layers in VRAM; a
30B mixture-of-experts Qwen3 runs on the CPU, and the trace says which experts it read. For every
run `lemur-trace` reports the speed and where the weights were: in RAM, in the page cache, on the SSD,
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
 tokens   7 generated · decode 67.5 tok/s
 vram     peak 746.0 MiB held by lemur, by NVML's account (16 readings)
```

(Seven tokens is too few to time decoding fairly; the table below is the story test's run.)

One model, three placements, same prompt, same answer word for word (decode tokens/s, timed from
the stream):

| placement | decode tok/s |
|---|---|
| CPU only (`--vram 0`) | 20.7 |
| first 14 of 28 layers in VRAM | 31.1 |
| all 28 layers and the output head in VRAM | 203.5 |

A VRAM layer runs whole on the GPU — RMSNorm, QK-norm and RoPE, attention over a KV cache held in
VRAM, SwiGLU and the residuals — so the hidden state crosses the bus once on the way in and once on
the way out; with every layer and the head placed, only the logits come back. With half the
layers on the GPU the CPU half sets the pace.

Attention is split-K: one block per KV head and run of 64 positions serves every query head sharing
that KV head, so each cache row is read once per token, and a second kernel combines the runs'
softmaxes. Long contexts keep pace — all in VRAM, generating exactly N tokens with `--ignore-eos`:

| tokens generated | decode tok/s |
|---|---|
| 64 | 198.6 |
| 1100 | 185.5 |

Over 500 generated tokens the CPU and all-in-VRAM outputs are byte-identical.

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
fifteenfold — about 310 MB/s of weights read on demand, through page faults.

**What a token of context costs.** The KV cache is the tensor that grows while the model runs. For
Qwen3-0.6B it is 2 · 28 layers · 8 KV heads · 128 dims · 4 bytes = **224 KiB per token**, in
whichever tier holds the layers. `lemur-trace` reads the growth per token between the first and
last token: anonymous RSS from `/proc/<pid>/status`, and VRAM from NVML. `--ignore-eos` keeps a run
going for exactly `--max-tokens`:

| placement | tokens | RAM per token | VRAM per token |
|---|---|---|---|
| CPU only | 500 | 213.0 KiB | — |
| all 28 layers in VRAM | 1100 | 0.0 KiB | 119.4 KiB |

On the CPU the cache fills a page per layer per token as it is written. In VRAM it grows 512
positions at a time (2 MiB per layer for K, the same for V), so over 1100 tokens the cache went
from 512 positions to 1105: 593 × 224 KiB ÷ 1099 tokens = 121 KiB.

**A mixture of experts: which weights did the answer need?** Qwen3-30B-A3B is 31 GB at Q8_0 —
48 layers, each with 128 experts of which every token uses 8. It runs on the CPU, read in place from
the mapped file. After a `--cold` run, `lemur-trace` asks the kernel (`mincore(2)`) which pages of
the file are in the page cache and lays the answer over the file's own tensor table: an expert whose
pages are at least half cached is one the run read off the SSD.

```
$ lemur run --model qwen3-30b-a3b --prompt "What is the capital of France? Answer in one short sentence." --trace --cold
The capital of France is Paris.
 experts  read off the SSD: 66.1 of 128 per layer (min 49, max 89), 8 used per token · 15161.3 MiB of 29376.0 MiB expert weights
```

| start | first token | decode tok/s | read off the SSD |
|---|---|---|---|
| cold | 38.99 s | 1.5 | 17.0 GiB — 188 MiB per token while decoding |
| warm | 7.07 s | 3.6 | ~0 |

The prompt and a seven-token answer, about 27 tokens in all, used half of the experts in a typical
layer; 44% of the file was never read. Which half, and how stable it is from one prompt to the next,
is what a placement of experts across VRAM, RAM and the SSD will be built on.

| crate | what it is |
|---|---|
| `lemur` | GGUF reader (F32, F16, BF16, Q8_0), byte-level BPE tokenizer, Qwen3 and Qwen3-MoE forward passes on the CPU, and the dense the same pass layer by layer on the GPU through `cudarc` — kernels compiled at run time by NVRTC, CUDA loaded dynamically |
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
