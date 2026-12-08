# Models — what runs, and what does not yet

[README](../README.md) · [placement](placement.md) · [trace](trace.md) · [tune](tune.md) · [bench](bench.md) · **models** · [status](status.md)

lemur reads GGUF files directly. A file it cannot run is refused when it loads, and the message names
what is supported, so nothing half-runs.

| | supported | refused, for now |
|---|---|---|
| file format | GGUF versions 2 and 3 | other versions |
| architecture | `qwen3` (dense), `qwen3moe` (mixture of experts) | every other `general.architecture` |
| weight types | F32, F16, BF16, Q8_0 | the K-quants (Q4_K, Q6_K, …) and the other ggml types |
| tokenizer | GPT-2-style byte-level BPE, from the file's own vocabulary | other tokenizer models |
| GPU attention | head dimension a multiple of 32, at most 256; at most 8 query heads per KV head | other shapes are refused for VRAM layers; `--vram 0` runs them on the CPU |
| GPU | NVIDIA, through CUDA loaded at run time, with kernels compiled by NVRTC | others; the CPU path runs without a GPU |

## Models measured

| model | file | layers | measured on |
|---|---|---|---|
| Qwen3-0.6B | `Qwen3-0.6B-Q8_0.gguf`, 610 MiB | 28 | RTX 3060 12 GB; RTX 3090 24 GB |
| Qwen3-30B-A3B | `Qwen3-30B-A3B-Q8_0.gguf`, 31 GB | 48, 128 experts each, 8 used per token | RTX 3060 12 GB; RTX 3090 24 GB |

`--model` takes a path, or a name looked up in `$LEMUR_MODELS`: `qwen3-0.6b` finds
`Qwen3-0.6B-Q8_0.gguf` there.

## Chat template

A prompt is wrapped in the model's chat template unless `--raw` is given, in which case the bytes
are fed as they are. `--ignore-eos` keeps generating through end-of-turn tokens, so that exactly
`--max-tokens` come out, which is what a fair speed measurement needs.
