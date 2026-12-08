# Placement — where each part of the model lives

[README](../README.md) · **placement** · [trace](trace.md) · [tune](tune.md) · [bench](bench.md) · [models](models.md) · [status](status.md)

lemur puts each part of a model in one of three tiers, and every tier is a choice you can make and
measure.

| tier | what lives there | how it gets there | what it costs |
|---|---|---|---|
| **VRAM** | whole layers, the output head, the KV cache of those layers, and for a MoE, the experts runs use most | `--vram N`, `--vram-experts GIB` | VRAM, which is the scarce thing |
| **RAM** | every layer not in VRAM or on the SSD, memory-mapped from the GGUF file and read in place | the default | the page cache; nothing is copied |
| **SSD** | the last N layers, read again for every token | `--ssd N` | bytes read per token, which `lemur-trace` counts |

<p align="center">
  <img src="placement.svg" alt="lemur's placement across VRAM, RAM and the SSD" width="100%">
</p>

## The flags

All of these belong to `lemur run`. With none of `--vram`, `--ssd` or `--placement`, a run uses the
placement file beside the model if [`lemur tune`](tune.md) wrote one, and runs on the CPU if not.

| flag | what it does |
|---|---|
| `--vram N` | The first N layers' weights in VRAM. N equal to the layer count also moves the output head. `0` means CPU only. |
| `--ssd N` | The last N layers' weights stay on the SSD: after every token lemur unmaps their pages (`madvise(DONTNEED)`) and drops them from the page cache (`posix_fadvise(DONTNEED)`), so the next token reads them again. |
| `--vram-experts GIB` | For a mixture-of-experts model with its layers in VRAM: up to GIB of experts copied to the card. The experts earlier runs used most go first, before the first token; experts the run chooses for the first time join them until the budget is spent. |
| `--experts-file PATH\|none` | Where the experts' use counts are read before the run and saved after it. Default: `<model>.experts.json` beside the model. `none` keeps no counts. |
| `--placement FILE` | Run at the winner of a placement file written by `lemur tune`. Default: `<model>.placement.json` beside the model, when it exists. It cannot be combined with `--vram` or `--ssd`. |

## What a VRAM layer is

A layer in VRAM runs whole on the GPU: RMSNorm, QK-norm and RoPE, attention over a KV cache held in
VRAM, SwiGLU and the residuals. The hidden state crosses PCIe to the GPU once on the way in and once
on the way out. With every layer and the head placed, only the logits come back. The kernels are
CUDA C compiled at run time by NVRTC, and CUDA is loaded dynamically, so the same binary runs with no
GPU at all.

For a mixture of experts, `--vram N` places attention, the router and the head, and the experts stay
in RAM, computed on the CPU, unless `--vram-experts` gives them room on the card.

## What each tier costs, measured

Each figure is from lemur's own story tests unless it says otherwise. [bench](bench.md) has every
table with its conditions.

| placement | model | decode tok/s | commit · hardware · date |
|---|---|---|---|
| CPU only | Qwen3-0.6B Q8_0 | 54.0 | `962bae4` · RTX 3060 12 GB, 16-thread desktop · 2026-12-08 |
| 14 of 28 layers in VRAM | Qwen3-0.6B Q8_0 | 72.1 | same |
| all 28 layers and the head in VRAM | Qwen3-0.6B Q8_0 | 181.3 | same |
| last 14 layers on the SSD | Qwen3-0.6B Q8_0 | 1.3 (222 MiB read per token) | same, SATA SSD |
| split: attention, router, head in VRAM | Qwen3-30B-A3B Q8_0 | 12.7 | same |
| split + 8 GiB of experts, preloaded by use | Qwen3-30B-A3B Q8_0 | 28.3 | `a26d5ce` · same · 2026-12-08 |
| split + 20 GiB of experts, preloaded by use | Qwen3-30B-A3B Q8_0 | 40.7 | `a26d5ce` · one RTX 3090 24 GB, 32 threads · 2026-12-08 |

**The SSD tier is for a model that does not otherwise fit.** A layer left on a SATA SSD costs about
16 MiB of reads per token. Decoding is then bound by the disk, at about 300 MB/s of weights read
on demand through page faults.
