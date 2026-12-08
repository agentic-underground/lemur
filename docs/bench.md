# Bench — every number, and where it came from

[README](../README.md) · [placement](placement.md) · [trace](trace.md) · [tune](tune.md) · **bench** · [models](models.md) · [status](status.md)

Every table here names its commit, its hardware and its date. A number with none of those is not a
measurement. Two machines appear:

- **the desktop**: an RTX 3060 12 GB, a 16-thread desktop CPU and a SATA SSD;
- **the server**: two RTX 3090 24 GB with 32 CPU threads, of which these runs used one card.

There are two clocks. `bench/headtohead.py` timestamps the first and last chunk each runtime streams
back, and so can time any runtime. lemur's story tests and `lemur tune` use
[`lemur-trace`](trace.md)'s clock, on a shorter prompt. The two agree closely but not exactly, so
compare numbers only within a table.

## Head to head — `bench/headtohead.py`

Qwen3-0.6B Q8_0, the same prompt bytes with the chat template applied once, greedy decoding,
256 tokens, decode tok/s as the median of five runs. On the desktop, all three runtimes in the
same window, with load average about 10. Each runtime's spread was under 5%. 2026-12-08.

| | all layers on the GPU | CPU only |
|---|---|---|
| llama.cpp (`llama-server`, build `aa16847`) | **282.4** | 60.5 |
| Ollama 0.18.2 | 256.1 | **69.4** |
| lemur (`407fed4`) | 178.2 | 50.4 |

```sh
python3 bench/headtohead.py --model Qwen3-0.6B-Q8_0.gguf --lemur target/release/lemur \
    --llama-server path/to/llama-server --ollama-model <an Ollama model made from the same GGUF> \
    --where gpu --reps 5 --tokens 256      # --where cpu for the other column
```

`bench/compare_text.py` shows where each runtime's text first diverges from lemur's.

## Qwen3-0.6B placements — story tests, `962bae4`, the desktop, 2026-12-08

| placement | decode tok/s |
|---|---|
| CPU only (`--vram 0`) | 54.0 |
| first 14 of 28 layers in VRAM | 72.1 |
| all 28 layers and the output head in VRAM | 181.3 |

| all in VRAM, tokens generated | decode tok/s |
|---|---|
| 64 | 198.6 |
| 1100 | 185.5 |

| start | page cache before | read off the SSD | first token |
|---|---|---|---|
| cold (`--cold`) | 0% | 610 MiB, the whole file | 3.17 s |
| warm, straight after | 100% | ~0 | 1.31 s |

| placement | decode tok/s | read off the SSD per token |
|---|---|---|
| all 28 layers in RAM | 60.8 | ~0 |
| last 14 layers on the SSD | 1.3 | 222 MiB |

| placement | tokens | RAM per token | VRAM per token |
|---|---|---|---|
| CPU only | 500 | 213.0 KiB | — |
| all 28 layers in VRAM | 1100 | 0.0 KiB | 119.4 KiB |

## Qwen3-0.6B, `lemur tune` — `d0627f2`, the server (one 3090), 2026-12-08

128 tokens × 3 runs per placement, median decode tok/s. Every placement gave the CPU's answer.

| placement | decode tok/s | peak VRAM | SSD per token |
|---|---|---|---|
| **all 28 layers in VRAM (kept)** | **258.0** | 898 MiB | — |
| 21 layers in VRAM | 92.6 | 642 MiB | — |
| 14 layers in VRAM | 70.0 | 514 MiB | — |
| 7 layers in VRAM | 54.6 | 386 MiB | — |
| CPU only | 52.5 | — | — |
| 14 in VRAM, last 7 on the SSD | 18.7 | 514 MiB | 111 MiB |
| last 7 on the SSD | 16.5 | — | 111 MiB |

## Qwen3-30B-A3B, a 31 GB MoE — story tests, `962bae4`, the desktop, 2026-12-08

| placement | tokens | decode tok/s | VRAM (NVML) |
|---|---|---|---|
| cold, from the SSD, CPU only | a short answer | 1.4 | — |
| CPU only | 32 | 9.7 | — |
| split: attention, router and head in VRAM (`--vram 48`) | 32 | 12.7 | 1418 MiB |
| split, and 8 GiB of experts in VRAM, filled as first chosen | 128 | 20.8 | 9610 MiB |

At `a26d5ce` (2026-12-08), with experts preloaded from the previous run's use counts, the last row
goes from 22.6 on a first run to 28.3 tok/s on the next.

## Qwen3-30B-A3B, experts placed by use — `a26d5ce`, the server (one 3090), 2026-12-08

`--vram 48 --vram-experts GIB`, decode tok/s. The same text in all 24 runs.

| `--vram-experts` | first run, no counts yet | next run, preloaded from the counts |
|---|---|---|
| 0 | 10.9 | 10.4 |
| 4 GiB | 18.4 | 21.0 |
| 8 GiB | 24.9 | 31.3 |
| 12 GiB | 26.1 | 37.5 |
| 16 GiB | 25.0 | 39.8 |
| 20 GiB | 24.9 | 40.7 |
