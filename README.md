<p align="center">
  <img src="LEMUR.svg" alt="lemur: a ring-tailed lemur in ANSI block characters on a CRT, before a striped sun" width="360">
</p>

<h1 align="center">lemur</h1>

<p align="center"><b>Where does a language model live while it runs, and where should it live instead?</b></p>

Your model is bigger than your graphics card. Every local runtime has to decide which parts of it go
in VRAM, which in system RAM, and which stay on the disk. Usually that decision is a single number
you guess (`-ngl 20`?) or an estimate of what will *fit*, and you never find out what it cost.

<p align="center">
  <img src="docs/throughput-bars.svg" alt="Inference throughput of lemur compared with llama.cpp, vLLM, Ollama and OpenVINO GenAI, as grouped bars. Generation: lemur is faster in 9 of 13 benchmarks, from 1.06× to 1.91×; it is at parity with llama.cpp after a 3840-token prompt, OpenVINO GenAI is 1.05× and 1.10× faster on the Core i9-13900F CPU, and llama.cpp is 1.32× faster after a 16128-token prompt. Prompt processing: lemur is fastest in 1 of 7 benchmarks, reading Qwen3-0.6B's 264-token prompt on the RTX 3090 1.19× faster than vLLM; in the other 6 the fastest runtime is 1.09× to 7.57× faster than lemur: vLLM on the 528-token prompt, OpenVINO GenAI on the CPU, and llama.cpp on Qwen3-30B-A3B. Every number is a median from docs/bench.md." width="100%">
</p>

<p align="center">
  <img src="docs/throughput-table.svg" alt="The same inference throughput results as a table: benchmark, hardware, tokens per second for each runtime with an inline bar, and lemur against the fastest other runtime. Every number is a median from docs/bench.md." width="100%">
</p>

**lemur makes that decision on purpose, across all three tiers (layer by layer, and for a
mixture of experts, expert by expert), and shows you what each choice actually did.** It is an LLM runtime written in Rust. With it comes `lemur-trace`,
an analyser that measures each placement from outside the runtime. It reads the GPU driver, the
kernel's page tables and the block-I/O counters, never lemur's own bookkeeping.

- **Three tiers, on purpose.** `--vram N` puts the first N layers whole on the GPU. `--ssd N` leaves
  the last N layers on the SSD and reads them back every token. Everything else is memory-mapped
  in RAM and read in place.
- **It shows its working.** Every run can report its decode rate, the VRAM the NVIDIA driver says
  this process holds, which weight pages were in RAM, the bytes read off the SSD for each token,
  the cost in KV cache of each token of context, and which experts a mixture-of-experts model
  actually touched.
- **It is learning to choose for you.** `lemur tune` tries placements on *your*
  machine, measures each one with `lemur-trace`, and keeps the smallest one that is as fast as the
  fastest, fits in your VRAM and gives the same answer. For a mixture of experts it already learns: every run saves
  which experts its tokens used, and the next run starts with the most-used ones in VRAM.
- **It is small enough to read.** About 4,200 lines of Rust, tests included: a GGUF reader, a tokenizer, the Qwen3
  forward passes on the CPU and the GPU, and the witness.

**Docs:** [placement](docs/placement.md) — the tiers and every flag · [trace](docs/trace.md) — what the witness reads · [tune](docs/tune.md) — how a placement is chosen · [bench](docs/bench.md) — every number, with its commit, hardware and date · [models](docs/models.md) — what runs · [status](docs/status.md) — works, being built, next

## The moving parts

<p align="center">
  <img src="docs/placement.svg" alt="lemur's placement: early layers, the head and the KV cache in VRAM; middle layers and MoE experts in RAM; late layers on the SSD, paged in every token; lemur-trace watching every tier" width="100%">
</p>

A token's hidden state crosses PCIe to the CPU once and comes back once. Layers left on the SSD
are paged into RAM for that token and dropped after it. In a mixture-of-experts model the router
picks 8 of 128 experts per layer for every token, and the trace records which ones it picked. The
next placement decisions are built on that record: hot experts into VRAM, cold ones left on the
SSD.

## lemur next to llama.cpp, Ollama and LM Studio

**On the GPU, lemur now decodes faster than llama.cpp and Ollama on a model that fits the card, and
faster than llama.cpp on one three times bigger than it. On the CPU alone, with llama.cpp and Ollama
each at the fastest thread count we measured for it on the same machine, lemur is ahead of both.**
llama.cpp is the engine that Ollama is
built on (ggml), and LM Studio runs it on Windows and Linux. It has had years of kernel work, and
it shows. Where lemur differs is in what it decides and what it tells you:

| | lemur | llama.cpp (and the apps built on it) |
|---|---|---|
| how much goes on the GPU | `--vram N` layers, or `lemur tune`, which **measures** candidates on your machine and keeps the smallest that is as fast as the fastest, fits and gives the same answer | `-ngl N`, or `--fit` (on by default), which sizes unset parameters from an **estimate** of what fits in free device memory |
| finer placement | per layer, and `--vram-experts GIB`: the experts earlier runs used most are on the card from the first token, from use counts each run saves (`<model>.experts.json`), and newly chosen ones join them up to that many GiB | per tensor by regex (`-ot`), experts to CPU (`--cpu-moe`, `--n-cpu-moe`; LM Studio's "Force Model Expert Weights onto CPU"), and a GPU cache for hot experts (`--moe-cache-mib`) |
| the SSD | a tier you choose: `--ssd N` layers are dropped from RAM after every token and read again, and the bytes are counted | memory-mapped, so the kernel decides what stays in RAM |
| what a run tells you | `--trace`: tok/s from the stream, VRAM per process from NVML, RAM residency (`/proc`, `mincore(2)`), SSD bytes per token, KV cache per token, experts read | timings and its own memory estimates |

**Head to head.** Same GGUF file (Qwen3-0.6B, Q8_0), the same prompt bytes with the chat template
applied once, greedy decoding, 256 tokens, five runs each. The clock belongs to the harness, which
timestamps the first and last chunk each runtime streams back. No runtime's own speed report is
used. All three wrote the same opening sentence before their kernels' rounding sent them apart.

| decode tok/s, median of 5 | all layers on the GPU, lemur at `3e9d9f6` | CPU only, GPU hidden, lemur at `cc08633`, each rival at its fastest thread count |
|---|---|---|
| lemur | **372.2** | **82.2** (no flags: its default 10 threads) |
| llama.cpp (`llama-server`, build `aa16847`) | 291.7 | 65.4 (`-t 8`) |
| Ollama 0.18.2 | 265.6 | 77.6 (`num_thread 10`) |

An RTX 3060 12 GB and a 16-thread desktop CPU, and each runtime's five texts byte-identical. Each
column was measured in one session. The GPU column, on 2026-12-08, ran each runtime's five runs
together, each on its own default thread count, with load average under 2 before it.

The CPU column, on 2026-12-09, hides the card from every runtime: lemur and llama-server start with
`CUDA_VISIBLE_DEVICES` empty, because llama.cpp's CUDA build can use a visible card even at `-ngl 0`,
and the harness refuses a result in which any rival held GPU memory. The thread counts come from a
sweep on the same machine, three runs of 128 tokens at each, and each rival raced at its fastest:
llama.cpp at `-t 8` (65.1, against 63.4 at 6, 64.6 at 10 and 62.4 at 12), and Ollama at
`num_thread 10` (77.9, against 72.9 at its default, 75.8 at 8 and 38.9 at 12). lemur ran with no
flags. The race was five rounds, each running all three once in a rotated order, at a load average
of 4 to 7. There lemur is 1.26× llama.cpp and 1.06× Ollama. Four of lemur's rounds (82.1 to 82.6)
beat Ollama's fastest (78.6), and one, 72.6, was below all of Ollama's. llama-server logged the 8
threads it ran with in every round. [bench](docs/bench.md) has every round, and what changed when
the card was hidden: llama.cpp's text, from its 261st character, and not its decode rate.

**At 2048 tokens the lead holds.** The same race at 2048 tokens, the card hidden, lemur at
`cc08633`: lemur **60.9** tok/s and llama.cpp 48.1, 1.27× (against 1.26× at 256 tokens). To reach
2048, both are told to ignore the end-of-turn token, so they keep decoding after the story ends:
lemur goes on into new turns of its own, and llama.cpp repeats an emoji. The rate is a cost per
token, which does not depend on which token it is, so it still measures attention over a
2048-token context. Ollama's API has no ignore-eos, so with greedy decoding it ends its turn at 740
tokens every run, and it is not in this row.
Every runtime gets one untimed run before each timed one. All three held under 0.9 GiB of VRAM with
every layer on the GPU, and in the CPU column llama.cpp and Ollama held none. `bench/headtohead.py` reproduces the table. The
tables further down come from lemur's own story tests, which use a shorter prompt and
`lemur-trace`'s clock, so their numbers differ a little from these.

**Bigger than the card.** Qwen3-30B-A3B at Q8_0 is 31 GB; the card has 12. The same harness, prompt,
256 tokens and five runs each, with each runtime at the best placement measured for it on this card:

| runtime | placement | VRAM | decode tok/s, median of 5 |
|---|---|---|---|
| lemur (`3e9d9f6`) | `--vram 48 --vram-experts 8` | 9672 MiB | **50.9** |
| llama.cpp (`llama-server`, build `aa16847`) | `-ngl 999 --n-cpu-moe 34` | 10380 MiB | 26.7 |

lemur's VRAM is the rise in the card's used memory during a run; llama.cpp's is its server
process's own, from the driver, since it holds its memory before the clock starts.

llama.cpp's placement is the fastest of those we tried: the experts of 40, 36, 35 or 34 of the
48 layers on the CPU gave 23.8, 25.1, 25.5 and 26.4 tok/s on shorter runs, 33 does not fit, and its
default `--fit` gave 25.5. lemur's 8 GiB of experts is the most that fits, and it is what
`lemur tune` picks on this card by itself: at `5f56213`, on tune's own 20-token prompt and 256
tokens, it ranked nine placements and kept this one, at 47.0 tok/s in 9642 MiB, over 4 GiB of
experts at 36.3, 2 GiB at 30.6, every layer on the card with the experts in RAM at 21.6, and the
CPU alone at 11.2. One CPU-only row ran while other processes used 1.9 cores, and tune marked it
disturbed. Those rates are tune's clock and prompt, so compare them with each other, not with the
race. One untimed run before
the five, for each runtime, loads llama.cpp's server and gives lemur the expert use counts it
preloads. The two texts are the same for their first 630 characters, and each runtime's five runs
are identical. Same machine, 2026-12-08; `bench/headtohead.py --lemur-args … --llama-args …`
reproduces it. Earlier the same day, at `f621b16`, lemur made 31.6 here against llama.cpp's 26.5;
[bench](docs/bench.md) has both races.

**On a 24 GB card.** The same model, harness, prompt, 256 tokens and five runs, on one RTX 3090 of a
server with two, at `e0a1f59`. lemur ran at two expert budgets; llama.cpp ran at its fastest
placement on this card in each race:

| runtime | placement | VRAM | decode tok/s, median of 5 |
|---|---|---|---|
| lemur (`e0a1f59`) | `--vram 48 --vram-experts 20` | 20997 MiB | **83.8** |
| lemur (`e0a1f59`) | `--vram 48 --vram-experts 16` | 17989 MiB | **80.9** |
| llama.cpp (build `aa16847`) | no placement flags (its own `--fit`) | 22772 MiB | 54.6 · 54.2 |
| lemur (`c32f267`), counts learned from other prompts | `--vram 48 --vram-experts 20` | 22085 MiB | **67.2** |
| llama.cpp (build `aa16847`), same race | `-ngl 999 --n-cpu-moe 13` | 23398 MiB | 55.4 |

In the first three rows, llama.cpp's two figures are its medians in the race beside each lemur row. Its no-flags placement
and `-ngl 999 --n-cpu-moe 14` tied on shorter runs (53.9 each); 16, 17, 18 and 20 gave 49.6, 49.1,
46.0 and 41.7, and 12 does not fit. Each runtime's five runs are identical, and the two texts
are the same for their first 615 characters.

The first two lemur rows preloaded expert counts that included the race prompt's own, lemur's best
case. The last two rows are a later race, on 2026-12-09, in which lemur's counts came from other
prompts: that is what a new kind of request gets, and it was no faster than a first run (68.8).
[bench](docs/bench.md) has that race, and also has lemur falling behind llama.cpp after longer
prompts.

20 GiB of experts is also what `lemur tune` picks on this card by itself. At `ed1d3b1`, with the
whole card free, on tune's own 20-token prompt and 256 tokens, three scored rounds, it ranked
twelve placements and kept this one: 81.8 tok/s (82.1 · 81.8 · 79.6) in 22082 MiB, over 16 GiB of
experts at 74.8, 12 GiB at 70.5 and 8 GiB at 54.9. Every run at 20 GiB beat every run at 16.
Every layer on the card with the experts in RAM made 20.8 to 21.4, and the CPU alone 14.3, at
every thread count tried. Those rates are tune's clock and prompt, so compare them with each
other, not with the race.

On the GPU, lemur went from 178.2 tok/s (`407fed4`) to 372.2 in this table. It got there through a
faster Q8_0 matvec whose every load is contiguous across the warp, the whole forward pass replayed
every token as one CUDA graph, and attention split into shorter runs of the context. Fewer launches
helped too: Q, K and V share one, as do gate and up; each residual add runs inside the norm after it.
And the next token is picked on the card, so four bytes come back instead of the logits. On the CPU
it went from 50.4 to 69.6 at `db87b73`, past llama.cpp's 63.6. There it ran one thread per CPU of
the performance cores; Q, K and V share one parallel region, as do gate and up; and when no GPU is
in the run, decode's parallel regions run on a team of threads that spins between them instead of
sleeping.
That last step, measured lemur against lemur on the server (`e0a1f59` → `db87b73`, five runs each,
the same text), took the 0.6B on the CPU from 56.2 to 64.5 tok/s (1.14×) and the 30B from 12.0 to
13.2 (1.09×). Since `941d874`, on a hybrid chip with eight or more performance threads, the pool
leaves one performance core to the machine: 10 threads of the desktop's 12. Measured with lemur's
thread count set by hand, interleaved on the desktop while it carried its user's session, five runs
each, 10 threads ran the 0.6B on the CPU at 70.9 tok/s against 68.4 at 12. By `78d67a8`, attention ran one task per shared key/value head, one table of rotary angles
per token served every head of every layer, the activation and the greedy pick of the next token ran
across the pool, and attention's score pass read keys stored eight positions to a block. A placement that is
measured is only as good as the kernels it chooses
between, so kernel variants are part of what `lemur tune` will search.

## lemur tune: measured, not estimated

```
$ lemur tune --model qwen3-0.6b              # add --vram-budget MIB to cap the card
$ lemur run --model qwen3-0.6b --prompt "..." # no placement flags: it runs the winner
```

`lemur tune` runs the model under each candidate placement through the real CLI with
`lemur-trace` watching: once to warm up, unscored, then three scored rounds, each in a rotated order
so no placement always runs first. The first candidate, CPU only, is the reference, and a
placement whose answer differs from it is disqualified, as is one over the VRAM budget or one
measured while other processes kept the machine busy. Of the
rest, the winner is the placement holding the least VRAM whose best run reaches the slowest run of
the fastest: as fast, within the noise between runs, but leaving more of the card free. It is
written to `<model>.placement.json` beside the model, and the picture below is drawn from that file
by `bench/placement_svg.py`:

<p align="center">
  <img src="docs/tune-qwen3-0.6b.svg" alt="lemur tune on Qwen3-0.6B: seven placements ranked by decode speed; all 28 layers in VRAM kept at 258.0 tok/s" width="100%">
</p>

Qwen3-0.6B Q8_0 on one RTX 3090, 128 tokens per run, at `d0627f2`. Every candidate gave the CPU's
answer. Putting the last seven layers on the SSD costs 111 MiB of reads per token and drops decode
from 52.5 to 16.5 tok/s, which is why the SSD tier is for models that do not otherwise fit.

On a mixture of experts, `lemur tune` also measures the expert budget: every layer on the card,
with 0, 2, 4, then every 4 GiB of experts cached by use, each scored on runs that fill the cache
as tokens choose experts. `lemur run` then takes the winner's budget with no flags. On one
RTX 3090 at `e0a1f59`, tune put every layer and 20 GiB of Qwen3-30B-A3B's (31 GB) experts on the card,
at 81.9 tok/s against 12.8 on the CPU alone; 16 GiB was slower, at 78.0. [tune](docs/tune.md) has
its picture and the details.

## What it measures today

Early. A small Qwen3 model generates text on the CPU, or with any number of its layers in VRAM.
Qwen3-30B-A3B (a 31 GB MoE) runs on a 12 GB card by splitting: attention, router and output head in
VRAM, experts in RAM on the CPU; with `--vram-experts` the card's spare memory holds the experts
tokens choose first. 9.7 tok/s on the CPU alone, 12.7 split, 20.8 with 8 GiB of experts in VRAM. For every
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
the stream; story runs at `962bae4`):

| placement | decode tok/s |
|---|---|
| CPU only (`--vram 0`) | 54.0 |
| first 14 of 28 layers in VRAM | 72.1 |
| all 28 layers and the output head in VRAM | 181.3 |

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
| all 28 layers in RAM | 60.8 | ~0 |
| last 14 layers on the SSD | 1.3 | 222 MiB — the 14 layers' weights |

On this SATA SSD a layer left on disk costs about 16 MiB of reads per token, and decoding drops
about forty-sevenfold — about 300 MB/s of weights read on demand, through page faults (story runs
at `962bae4`).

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
48 layers, each with 128 experts of which every token uses 8. Its experts are read in place from
the mapped file. After a `--cold` run, `lemur-trace` asks the kernel (`mincore(2)`) which pages of
the file are in the page cache and lays the answer over the file's own tensor table: an expert whose
pages are at least half cached is one the run read off the SSD.

```
$ lemur run --model qwen3-30b-a3b --prompt "What is the capital of France? Answer in one short sentence." --trace --cold
The capital of France is Paris.
 experts  read off the SSD: 66.1 of 128 per layer (min 49, max 89), 8 used per token · 15161.3 MiB of 29376.0 MiB expert weights
```

In the run above, the prompt and a seven-token answer, about 27 tokens in all, used half of the
experts in a typical layer; 44% of the file was never read. The same story at `962bae4` read 67.2 of
128 experts per layer (min 49, max 128): 15.06 of 28.7 GiB of expert weights.

Where the weights live sets the speed (story runs at `962bae4`, page cache warm unless noted):

| placement | tokens | decode tok/s | VRAM (NVML) |
|---|---|---|---|
| cold, from the SSD, CPU only | a short answer | 1.4 | — |
| CPU only | 32 | 9.7 | — |
| split: attention, router and head in VRAM (`--vram 48`) | 32 | 12.7 | 1418 MiB |
| split, and 8 GiB of experts in VRAM (`--vram 48 --vram-experts 8`) | 128 | 20.8 | 9610 MiB |

The last row is from two quiet runs of the same code just before it landed; the others are from
the landing's own gate. That cache filled in the order tokens first chose experts.

**Experts placed by use.** Every run saves how often each expert was chosen, and fills its expert
budget in VRAM with the experts its own tokens choose. Loading the most-used ones before the first
token, as `a26d5ce` did, made a run on a new prompt slower: on one RTX 3090 its last token came
0.4–1.6 s later, and on one RTX 3060 (PCIe gen 1) up to 9.9 s later. The trade is a short prompt
asked again: at `61ab103` on one RTX 3090, a 6-token prompt's second run decodes at 36.4 tok/s for
128 tokens and 38.2 for 256, where preloading gave 64.3 and 82.3, so its 256th token comes at 8.03 s
instead of 5.57 s. A 240- or 949-token prompt asked again is within 0.1 s either way, because the
prompt fills the cache itself. At `a26d5ce`, on one RTX 3090
(24 GB), the same 30B model repeating one prompt decoded the same text at:

| `--vram-experts` | first run, no counts yet | next run, preloaded from the counts |
|---|---|---|
| 0 | 10.9 | 10.4 |
| 4 GiB | 18.4 | 21.0 |
| 8 GiB | 24.9 | 31.3 |
| 12 GiB | 26.1 | 37.5 |
| 16 GiB | 25.0 | 39.8 |
| 20 GiB | 24.9 | 40.7 |

Decode tok/s, measured at `a26d5ce` on a server with two 3090s, using one of them; the same text in
all 24 runs. Without counts the cache stops paying beyond about 8 GiB; with them, every extra GiB
holds experts the model actually uses. On the 12 GB card above, at 8 GiB, the same step is 22.6 →
28.3 tok/s.

| crate | what it is |
|---|---|
| `lemur` | GGUF reader (F32, F16, BF16, Q8_0), byte-level BPE tokenizer, Qwen3 and Qwen3-MoE forward passes on the CPU, and the dense pass layer by layer on the GPU through `cudarc` — kernels compiled at run time by NVRTC, CUDA loaded dynamically |
| `lemur-trace` | the witness: timing stamped as tokens arrive on the stream; residency from `/proc/<pid>/smaps`, `/proc/<pid>/io` and `mincore(2)`; VRAM from NVML per process |
| `lemur-cli` | the `lemur` binary — `lemur run --model … --prompt … [--vram N] [--ssd N] [--trace [--cold] [--trace-out FILE]]` |
| `story` | the end-to-end tests: the real binary on a real model; skipped when the model or GPU is absent |

The weights are memory-mapped and read in place, so "where they live" is the kernel's answer, and
`lemur-trace` asks the kernel rather than the runtime.

## Where it is going

1. **Experts as the unit of placement.** Hot experts in VRAM, warm ones in RAM, cold ones on the
   SSD, seeded from the trace of which experts real prompts used. Then the tuner learns from
   every traced run, so the placement improves while the model is in use.
2. **Kernels as candidates.** Matvec tile shapes and attention run lengths, compiled at run time by
   NVRTC and timed on your card. The fastest variant is saved alongside the placement.
3. **Widening the lead on the CPU.** A faster CPU matvec and attention, measured against the same
   harness.

## Acknowledgements

lemur draws on ideas from two MIT-licensed projects:
[llm.asm](https://github.com/alesha-pro/llm.asm) and
[Strata](https://github.com/Niko1221/Strata). Any code adapted from them keeps its original notice.

## Licence

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
