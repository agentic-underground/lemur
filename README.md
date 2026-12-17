<p align="center">
  <img src="LEMUR.svg" alt="lemur: a ring-tailed lemur in ANSI block characters on a CRT, before a striped sun" width="320">
</p>

<h1 align="center">lemur</h1>

<p align="center"><b>A local LLM runtime in Rust, built to be the fastest. It never changes your text to get there, unless you ask it to.</b></p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#where-lemur-leads">Where it leads</a> ·
  <a href="docs/how-it-is-fast.md">How it is fast</a> ·
  <a href="#two-modes-strict-and-warp_speed">STRICT and WARP_SPEED</a> ·
  <a href="docs/bench.md">Every number</a>
</p>

---

lemur runs Qwen3 models from a GGUF file, on your CPU, your graphics card, or both at once.

It runs a 31 GB model on a 12 GB card. It decodes that model about twice as fast as llama.cpp on the same card.

It is small enough to read. Every speed claim below comes from a benchmark run recorded in [bench](docs/bench.md), with the losses left in.

## Where lemur leads

<p align="center">
  <img src="docs/scoreboard.svg" alt="lemur against llama.cpp, vLLM and OpenVINO GenAI on committed benchmarks. STRICT is lemur's default; a WARP bar is an opt-in level in beta. Writing the answer, tokens per second: Qwen3-0.6B, RTX 3090, after a 528-token prompt, WARP L1: lemur STRICT (default) 592.0, lemur WARP L1 (beta, opt-in) 603.8, llama.cpp 427.4, vLLM 386.6; Qwen3-0.6B, Core i9-13900F, CPU only, after 264 tokens: lemur STRICT (default) 71.2, lemur WARP L1 (beta, opt-in) 67.6, llama.cpp 63.0, OpenVINO GenAI 70.1; Qwen3-30B-A3B, RTX 3090, after 240 tokens, STRICT own fit, --vram 48 · L9, llama.cpp: 10 GB on card: lemur STRICT (default) 105.0, lemur L9 · misses 2 bars · traced, older build 153.2, llama.cpp 29.8; Qwen3-30B-A3B, RTX 3090, after 1,008 tokens, STRICT own fit, --vram 48 · L9, llama.cpp: 10 GB on card: lemur STRICT (default) 98.4, lemur L9 · misses 2 bars · traced, older build 132.7, llama.cpp 29.6; Qwen3-30B-A3B, RTX 3090, after 3,840 tokens, board placement, 10 GB on the card: lemur STRICT (default) 31.9, lemur WARP L9 (beta, opt-in) · misses 2 bars 123.3, llama.cpp 29.4; Qwen3-30B-A3B, RTX 3090, after 121,808 tokens, STRICT own fit · median of 2 · L1, 1 run: lemur STRICT (default) 28.9, lemur WARP L1 (beta, opt-in) · n04 loops · traced, older build 10.2, llama.cpp read 121,700 tokens 19.5; Qwen3-30B-A3B (31 GB), RTX 3060 12 GB: lemur STRICT (default) 50.9, llama.cpp 26.7. Reading the prompt: Qwen3-0.6B, RTX 3090, 264-token prompt: lemur 1.23× ahead; Qwen3-0.6B, RTX 3090, 528-token prompt: lemur behind by 5% to vLLM; Qwen3-0.6B, Core i9-13900F, CPU only, 264 tokens: lemur 1.19× ahead; Qwen3-0.6B, Core i9-13900F, CPU only, 528 tokens: lemur behind by 1.11× to OpenVINO GenAI. Seconds to the 30B's first token: from launch · 240-token prompt: lemur is 1.15× ahead; from launch · 3,840-token prompt: lemur is 1.24× ahead; from a ready model · 240-token prompt: lemur behind by 1.33×; from a ready model · 1,008-token prompt: lemur is 1.20× ahead; from a ready model · 3,840-token prompt: lemur is 1.04× ahead. Long documents on the 30B, seconds until 16 tokens are done, one run each unless marked: 65,486-token document: lemur STRICT (default) · median of 2 88.5 s, lemur WARP L1 (beta, opt-in) · n04 loops · traced, older build 53.6 s, llama.cpp 130.8 s (lemur STRICT 1.48× ahead); 121,808-token document: lemur STRICT (default) · median of 2 219.2 s, lemur WARP L1 (beta, opt-in) · n04 loops · traced, older build 137.1 s, llama.cpp read 121,700 tokens 271.2 s (lemur STRICT 1.24× ahead). llama.cpp's run read a copy of this document 108 tokens shorter (121,700); lemur's figures are for the full 121,808." width="100%">
</p>

On one 24 GB card, Qwen3-30B-A3B writes 105.0 tokens a second after a 240-token prompt, 3.52× llama.cpp's speed on the same card. Every row below is STRICT, the default mode, which is built to change speed and never the text; its exceptions are listed under [Known issues](#strict-the-guarantee).

> [!NOTE]
> Writing the answer, tokens per second; higher is faster. One RTX 3090 (24 GB) unless the row says otherwise.

| model | prompt | lemur | rival | rival's speed | lemur's lead |
|---|---:|---:|---|---:|---:|
| Qwen3-30B-A3B (31 GB), on an RTX 3060 (12 GB) | | 50.9 | llama.cpp | 26.7 | **1.9×** |
| Qwen3-30B-A3B[^fit] | 240 tokens | 105.0 | llama.cpp | 29.8 | **3.52×** |
| Qwen3-30B-A3B[^fit] | 1,008 tokens | 98.4 | llama.cpp | 29.6 | **3.32×** |
| Qwen3-30B-A3B | 121,808 tokens[^short] | 28.9 | llama.cpp's server | 19.5 (read 121,700) | **1.48×** |
| Qwen3-0.6B | 528 tokens | 592.0 | llama.cpp | 427.4 | **1.38×** |
| Qwen3-0.6B | 528 tokens | 592.0 | vLLM | 386.6 | **1.53×** |
| Qwen3-0.6B, CPU only, Core i9-13900F | 264 tokens | 71.2 | llama.cpp | 63.0 | **1.13×** |

[^short]: llama.cpp's run read a copy of this document 108 tokens shorter (121,700); lemur's figures are for the full 121,808.

[^fit]: lemur fits its own experts to the card (`--vram 48`). These rows time lemur's decode without its tracer, as llama.cpp's decode is timed. The tracer cost 14.6% of decode at 240 tokens, so the method raised these rows' lead, not the code.

**On a long document, STRICT finishes a 16-token answer first.** On a 65,486-token document it is done in about 88.5 s against llama.cpp's server's 130.8 s, 1.48× sooner, and it decodes 1.88× faster. That compares the median of 2 lemur runs with one llama.cpp run, and the two used different placements. On a 121,808-token document its first token comes 218.7 s after ready, against llama.cpp's 270.5 s on a copy 108 tokens shorter, and its 16-token answer is done 1.24× sooner.[^short]

Reading a 264-token prompt on Qwen3-0.6B, lemur leads the scoreboard's rivals on the card (1.23×) and on the CPU (1.19×).

### Where it is behind

- In decode on the card, lemur is behind llama.cpp in one place only. On the 121,808-token document, WARP level 4 writes 16.7 tokens a second against llama.cpp's 19.5 on 121,700 tokens.[^short] Level 5 ties at 19.5, levels 6 and 7 lead by 0.3, and STRICT leads at 28.8. Indicative, one run: a sweep of lemur's main on 2026-12-17.
- In that sweep, WARP levels 4 to 7 decode slower than STRICT on long documents, though they read fewer bytes: 23.4 to 28.9 tokens a second against STRICT's 42.0 at 65,486 tokens, and 16.7 to 19.8 against 28.8 at 121,808. Why is under investigation.
- On the CPU, OpenVINO GenAI decodes 1.03× faster after a 528-token prompt (lemur is 1.02× ahead after 264), and reads that prompt 1.11× faster.
- On the card, vLLM W8A8 reads a 528-token prompt 5% faster than STRICT: lemur is 0.95× its pace, about 0.5 ms behind. That is the price of STRICT's exact Q8_0 arithmetic: lemur's matrix multiplications over that prompt take 7.66 ms, against about 4.93 ms in vLLM. WARP level 1 takes 4.76 ms and is ahead, at 1.19×.
- From a model that is already loaded, llama.cpp's server reaches the 30B's first token sooner at 240 tokens: 1.55 s against STRICT's 2.05 s with lemur's own fit. At 1,008 tokens STRICT is the sooner, 2.47 s against 2.96 s.

Those rows are the work list. [bench](docs/bench.md) has every run behind every bar, with its commit, hardware and date, and [the saturation pages](docs/saturation/README.md) show how close each one runs to the hardware's limit. On one RTX 3090, the 30B's STRICT decode reaches 49.4% of the card's read ceiling on the 121,808-token document and 38.3% after 240 tokens (indicative, one run).

**Faster, if you accept different wording.** WARP_SPEED, opt-in and in beta, decodes the 30B at 4.06× llama.cpp at level 6 and 5.14× at level 9, after a 240-token prompt on a 24 GB card. Each level's quality verdict, and why it is beta, is on [the warp levels page](docs/warp-levels.md).

<details>
<summary>The full board, every benchmark</summary>
<p align="center">
  <img src="docs/throughput-bars.svg" alt="Inference throughput of lemur compared with llama.cpp, vLLM, Ollama and OpenVINO GenAI, as grouped bars. Every number is a median from docs/bench.md." width="100%">
</p>
</details>

## Features

- **Runs models bigger than your card.**

  Layers, the output head and the hottest experts go in VRAM. The rest stays in RAM, or on the SSD. You choose, or lemur measures and chooses.

- **STRICT by default.**

  Every optimisation in the default mode leaves the text identical. Not close. Identical.

- **WARP_SPEED when you want it.**

  One opt-in switch, ten levels, for more speed and slightly different wording. A sense rail checks each level before it ships. [What each level does to an answer](docs/warp/README.md) shows the wording change prompt by prompt and token by token on the 30B, against STRICT.

- **It shows its working.**

  `--trace` reports speed, VRAM, RAM residency and SSD reads, taken from the driver and the kernel rather than from lemur's own bookkeeping.

- **It tunes itself.**

  `lemur tune` times real placements on your machine and keeps the best.

- **It scores text.**

  `lemur score` gives the log-probability of any text, token by token, and how far the model's first choice leads its second at each position.

- **It reads long documents.**

  Prompts come from a file, with contexts up to 131,072 tokens. Qwen3-30B-A3B read a 121,808-token document on one 24 GB card and found a fact planted in its first sentence.

How lemur gets its speed (streaming experts to the card, joined launches, one-pass CPU attention) is on [its own page](docs/how-it-is-fast.md).

## Quick start

```sh
export LEMUR_MODELS=/path/to/your/models     # holding e.g. Qwen3-0.6B-Q8_0.gguf
cargo build --release -p lemur-cli
```

**Ask a question.** Put every layer on the card and watch where things lived:

```sh
lemur run --model qwen3-0.6b \
    --prompt "What is the capital of France? Answer in one short sentence." \
    --vram 28 --trace
```

```
The capital of France is Paris.
── lemur-trace ── what the kernel saw ─────────────────────────
 tokens   7 generated · decode 67.5 tok/s
 vram     peak 746.0 MiB held by lemur, by NVML's account (16 readings)
```

**Let lemur find the fastest placement on your machine**, then run it with no flags:

```sh
lemur tune --model qwen3-0.6b              # add --vram-budget MIB to cap the card
lemur run  --model qwen3-0.6b --prompt "Explain how a CPU cache works."
```

**Run a model bigger than your card:**

```sh
lemur run --model qwen3-30b-a3b --vram 48 --prompt-file question.txt
```

lemur fits as many experts on the card as it holds beside the layers and the KV cache, and prints how many. `--vram-experts GIB` asks for another budget.

On a context of 65,536 tokens or more whose experts do not all fit on the card, lemur prints one more line at load when there is RAM to spare. It names `--pin-experts`, which locks the experts in RAM (about 29 GiB for the 30B) so that copying them to the card is a pure transfer. That measured about 1.4% faster decode at 121,808 tokens on one RTX 3090, and it stays a flag you choose.

**Go faster, and accept different wording:**

```sh
lemur run --model qwen3-0.6b --vram 28 --prompt-file document.txt --warp-speed      # level 1
lemur run --model qwen3-0.6b --vram 28 --prompt-file document.txt --warp-speed=1    # the same
```

**Score a text.** One JSON object: each position's token, log-probability and greedy pick, then agreement and perplexity over the whole text:

```sh
lemur score --model qwen3-0.6b \
    --prompt "What is the capital of France?" --text-file answer.txt
```

`lemur score` takes every flag `lemur run` takes, so you can score under any placement or warp level.

## Placement, in one paragraph

<p align="center">
  <img src="docs/placement.svg" alt="lemur's placement: early layers, the head and the KV cache in VRAM; middle layers and MoE experts in RAM; late layers on the SSD, paged in every token; lemur-trace watching every tier" width="100%">
</p>

`--vram N` puts the first N layers on the card. `--vram-experts GIB` gives a mixture of experts room there too, filled with the experts your prompts actually use. `--ssd N` leaves the last N layers on disk. Everything else is memory-mapped in RAM. `lemur tune` measures candidates and keeps the smallest placement that is as fast as the fastest and gives the same answer. [placement](docs/placement.md) has every flag.

**A run whose cache the card cannot hold is refused before anything loads.** lemur reserves the KV cache for the prompt and `--max-tokens` at once. The refusal is one line naming the largest `--max-tokens` that fits, and with `--kv-f32`, what the default cache fits. Asking Qwen3-0.6B on an RTX 3090 for more than its card holds:

```
lemur: --kv-f32 and --max-tokens 119000 need 26.8 GiB on [the card] for 119003 positions of KV cache beside this placement's 28 layers and a 0.25 GiB margin, and it has 23.7 GiB free: it fits --max-tokens 99072, or drop --kv-f32: the default cache fits --max-tokens 119000
```

On that card the refusal took 0.14 to 0.17 s, and the length it names was answering after 0.41 s. Without the check, the same request fails with a CUDA out-of-memory error after 1.13 s. The length it names keeps 5% of the card's free memory spare (at least 256 MiB) and rounds down to a step of 256 tokens. It still fits when the card's free memory moves.

## Two modes: STRICT and WARP_SPEED

<p align="center">
  <img src="docs/strict-warp.svg" alt="lemur's two modes. STRICT, the default, is faster with identical text, witnessed by 0 of 29 prompts changing. WARP_SPEED is opt-in with levels 1 to 10; levels 1 to 6 ship, and levels 7 to 10 run with the two looping gears off unless asked. A sense rail of four checks decides whether a level ships." width="100%">
</p>

### STRICT: the guarantee

The default changes speed. It never changes the text.

A change ships in STRICT only if 29 test prompts come out word for word the same. Zero may differ. A shortcut that changes one token is not in the default.

**Known issues:**

- On Qwen3-30B-A3B, STRICT's prompt attention is held to an accuracy bound rather than to the bytes: a kernel enters when its error against f64 arithmetic is at or below the previous kernel's on every measured shape. The tensor-core prompt attention that entered this way moved the 30B's text, and its reference texts were taken again on it once. The 30B's decode attention is held to f32-class accuracy: its error against f64 stays within 2× the previous decode kernel's on every measured shape. Its reference texts were taken again once, on this build. Every other kernel, and every dense model, Qwen3-0.6B included, stays byte for byte the same.
- On Qwen3-30B-A3B, a prompt read in chunks can answer slightly differently from the same prompt read one token at a time: a chunk's sums run in a different order, so at a near-tie the next word can differ. This is by design.
- On Qwen3-30B-A3B, drafting a few tokens ahead and checking them in one pass changed the text on some prompts from what one token at a time would say. **Fixed:** the check now attends exactly as decode does, and a drafting run's text matches `--no-speculate` on all 31 text-check prompts.
- On Qwen3-30B-A3B with a large `--vram-experts` budget and a very long prompt (about 18,000 tokens), a prompt chunk could run out of card memory, and the run stopped with `CUDA_ERROR_OUT_OF_MEMORY`. **Fixed:** a card that runs out of expert room now frees 256 MiB for the chunk's own buffers, so the run goes on.
- On Qwen3-30B-A3B on one RTX 3090 at the default fit, WARP levels 1 to 4 could run out of GPU memory at about 65k tokens, and levels 5 to 7 at about 121,808. **Fixed:** the default mode and WARP levels 1 to 7 now finish a prompt and decode 16 tokens at 16k, 65k and 121,808 tokens at the default fit (one run each), so `--vram-experts 12` is no longer needed there. Levels 8 to 10 were not checked.

### WARP_SPEED: the gearbox

`--warp-speed` trades exact wording for speed. Levels run from 1 to 10. Each level is the one below plus a few more shortcuts: level 1 rounds the numbers flowing through the model to 8 bits, and later levels skip experts, use 4-bit weights and approximate attention. Levels 1 to 6 ship as code for every model. Three gears stay off until you ask for them: two can make answers loop, and the third is not yet checked for it.

> **Every WARP level judged on Qwen3-30B-A3B ships as beta, and level 10's rail has not run there.**

What each level adds, what it buys in speed, and every verdict on every model, are on [the warp levels page](docs/warp-levels.md). [The warp examples](docs/warp/README.md) show what each level does to real answers.

### The sense rail

A lossy mode is only useful if someone checks it still makes sense. The sense rail is that check. Four tests, each against STRICT on the same machine:

| check | what it asks |
|---|---|
| **AGREE** | Given STRICT's own answer, does this level pick the same next word at each position? |
| **PPL** | How much more surprised is this level by ordinary text? |
| **EXACT** | Does it still get arithmetic, facts and needle-in-a-document questions right? |
| **DEGENERATE** | Does it ever loop, garble or run on? One failure is too many. |

A level that misses its threshold does not ship. The fix is to remove a shortcut, never to lower the bar. `lemur score` is the first piece of the rail.

## Go deeper

| page | what it covers |
|---|---|
| [placement](docs/placement.md) | every placement flag, and how lemur splits a model across VRAM, RAM and the SSD |
| [trace](docs/trace.md) | what `--trace` reads, and from where |
| [tune](docs/tune.md) | how `lemur tune` picks a placement |
| [how it is fast](docs/how-it-is-fast.md) | the techniques behind the speed, each with its measurement |
| [bench](docs/bench.md) | every run behind every number, with its commit, hardware and date |
| [long documents](docs/long-documents.md) | STRICT and every WARP level from 16,272 to 121,808 tokens |
| [saturation](docs/saturation/README.md) | how close lemur runs to each machine's memory, link and tensor-core limits |
| [warp levels](docs/warp-levels.md) | what each WARP level adds, and its verdict on each model |
| [warp examples](docs/warp/README.md) | what each level does to real answers, against STRICT |
| [part B](docs/WARP_PART_B.md) | the design for taking warp further on long documents |
| [models](docs/models.md) | what runs today, and what is refused |
| [status](docs/status.md) | what works, what is being built, what is next |

## Acknowledgements

lemur draws on ideas from two MIT-licensed projects:
[llm.asm](https://github.com/alesha-pro/llm.asm) and
[Strata](https://github.com/Niko1221/Strata). Any code adapted from them keeps its original notice.

## Licence

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
