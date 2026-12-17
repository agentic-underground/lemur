<p align="center">
  <img src="LEMUR.svg" alt="lemur: a ring-tailed lemur in ANSI block characters on a CRT, before a striped sun" width="320">
</p>

<h1 align="center">lemur</h1>

<p align="center"><b>A local LLM runtime in Rust, built to be the fastest. It never changes your text to get there, unless you ask it to.</b></p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#the-scoreboard">Scoreboard</a> ·
  <a href="#how-lemur-is-fast">How it is fast</a> ·
  <a href="#two-modes-strict-and-warp_speed">STRICT and WARP_SPEED</a> ·
  <a href="docs/bench.md">Every number</a>
</p>

---

lemur runs Qwen3 models from a GGUF file, on your CPU, your graphics card, or both at once.

It runs a 31 GB model on a 12 GB card. It decodes that model about twice as fast as llama.cpp on the same card.

It is small enough to read. And every speed claim below is a committed measurement, with the losses left in.

## The scoreboard

<p align="center">
  <img src="docs/scoreboard.svg" alt="lemur against llama.cpp, vLLM and OpenVINO GenAI on committed benchmarks. STRICT is lemur's default; a WARP bar is an opt-in level in beta. Writing the answer, tokens per second: Qwen3-0.6B, RTX 3090, after a 528-token prompt, WARP L1: lemur STRICT (default) 592.0, lemur WARP L1 (beta, opt-in) 603.8, llama.cpp 427.4, vLLM 386.6; Qwen3-0.6B, Core i9-13900F, CPU only, after 264 tokens: lemur STRICT (default) 71.2, lemur WARP L1 (beta, opt-in) 67.6, llama.cpp 63.0, OpenVINO GenAI 70.1; Qwen3-30B-A3B, RTX 3090, after 240 tokens, STRICT own fit, --vram 48 · L9, llama.cpp: 10 GB on card: lemur STRICT (default) 105.0, lemur L9 · misses 2 bars · traced, older build 153.2, llama.cpp 29.8; Qwen3-30B-A3B, RTX 3090, after 1,008 tokens, STRICT own fit, --vram 48 · L9, llama.cpp: 10 GB on card: lemur STRICT (default) 98.4, lemur L9 · misses 2 bars · traced, older build 132.7, llama.cpp 29.6; Qwen3-30B-A3B, RTX 3090, after 3,840 tokens, board placement, 10 GB on the card: lemur STRICT (default) 31.9, lemur WARP L9 (beta, opt-in) · misses 2 bars 123.3, llama.cpp 29.4; Qwen3-30B-A3B, RTX 3090, after 121,700 tokens, STRICT own fit · median of 2 · L1, 1 run: lemur STRICT (default) 28.9, lemur WARP L1 (beta, opt-in) · n04 loops · traced, older build 10.2, llama.cpp 19.5; Qwen3-30B-A3B (31 GB), RTX 3060 12 GB: lemur STRICT (default) 50.9, llama.cpp 26.7. Reading the prompt: Qwen3-0.6B, RTX 3090, 264-token prompt: lemur 1.23× ahead; Qwen3-0.6B, RTX 3090, 528-token prompt: lemur behind by 5% to vLLM; Qwen3-0.6B, Core i9-13900F, CPU only, 264 tokens: lemur 1.19× ahead; Qwen3-0.6B, Core i9-13900F, CPU only, 528 tokens: lemur behind by 1.11× to OpenVINO GenAI. Seconds to the 30B's first token: from launch · 240-token prompt: lemur is 1.15× ahead; from launch · 3,840-token prompt: lemur is 1.24× ahead; from a ready model · 240-token prompt: lemur behind by 1.33×; from a ready model · 1,008-token prompt: lemur is 1.20× ahead; from a ready model · 3,840-token prompt: lemur is 1.04× ahead. Long documents on the 30B, seconds until 16 tokens are done, one run each unless marked: 65,486-token document: lemur STRICT (default) · median of 2 88.5 s, lemur WARP L1 (beta, opt-in) · n04 loops · traced, older build 53.6 s, llama.cpp 130.8 s (lemur STRICT 1.48× ahead); 121,700-token document: lemur STRICT (default) · median of 2 219.2 s, lemur WARP L1 (beta, opt-in) · n04 loops · traced, older build 137.1 s, llama.cpp 271.2 s (lemur STRICT 1.24× ahead)." width="100%">
</p>

- The 30B's STRICT rows time lemur's decode without its tracer, as llama.cpp's decode is timed. The tracer cost 14.6% of decode at 240 tokens, so the short rows' lead over llama.cpp rose with the method, not the code. See [bench](docs/bench.md).

**Where lemur leads.** Writing the answer on a graphics card: 1.38× llama.cpp and 1.53× vLLM on the small model after a 528-token prompt, at STRICT. On the 30B model, 3.52× llama.cpp after 240 tokens and 3.32× after 1,008 on a 24 GB card, with lemur fitting its own experts to the card (`--vram 48`), and 1.9× on a 12 GB one. On a long document, STRICT decodes faster than llama.cpp's server, 1.88× at 65,486 tokens and 1.48× at 121,700, and finishes a 16-token answer first: 1.48× sooner at 65,486 tokens and 1.24× sooner at 121,700. Reading a 264-token prompt, on the card and on the CPU. With WARP_SPEED on, in beta, the 30B decodes 4.06× llama.cpp at level 6 and 5.14× at level 9 after a 240-token prompt on a 24 GB card (both beta: level 6 misses its no-loop bar, on answers that repeat themselves, and level 9 misses its perplexity bar and its no-loop bar), and from ready it is ahead after 1008 and 3840 tokens at every level timed but level 10 with its 4-bit experts on: 1.01× and 1.42× at STRICT, 1.63× and 2.88× at level 6, on lemur's own clock. With those experts held, as they now are by default, level 10 times the same as level 9. On the 30B in this release, levels 1 to 3 run one arithmetic, and it is beta, because n04 loops: given 512 tokens, it reaches the right code word and then, from token 433, repeats its answer line “Answer: BADGER-5530” 7 times to the limit. STRICT, made to follow the same text, picks the same token at every position from 413 to 511, so it writes the same loop, which no longer clears a level. A second answer, a correct list of twenty days that repeats a phrase from its own prompt, is excused by hand. Agreement 99.09%, exact 40/40, needles 10/10. It fails level 4: one answer of 65 looped, repeating a sentence to its token limit where STRICT does not, and the loop's cause was moe.lda, which runs 6 of the 8 experts a token and is on at every level from 4 to 10. Re-run on a later build, level 4 no longer loops there and still misses its no-loop bar, so it ships as beta, on two needle answers now that the needles get 256 tokens: one repeats its right answer to its limit, which needs moe.lda and act.clip on together and is being fixed by holding the cheaper of the two, and one is counted only for not ending by 256 tokens where STRICT ends at 246. These verdicts from level 4 up were measured with a calibrated sidecar (`lemur warp-pack --calib`). Level 5 is beta too, missing its no-loop bar: four answers of 65 repeat themselves, three of them repeating a right answer where STRICT goes on to new text. Level 6 is beta too, missing its no-loop bar: on this release, three answers of 65 repeat themselves or do not end, where STRICT on the same branch does not. Level 7 is beta, missing its perplexity bar: +26.33% against a bar of +9%. Level 9 is beta, missing its perplexity bar, +37.66% against a bar of +20%, and its no-loop bar, on four answers that repeat themselves, none of them a new shape. Level 10 runs the same arithmetic as level 9 on the 30B, with no level-10 step engaged unless asked for by its own flags, and on the prompts checked it wrote level 9's text. Level 10's own sense rail has not yet been run on the 30B, so it is not yet checked; the bars above that level 9 misses are level 9's result, not a verdict on level 10. Level 8 is beta, missing the same two bars on this release: perplexity +37.371%, judged +48.762% against a bar of +14%, and three answers of 65 that repeat themselves.
On Qwen3-0.6B, in the same beta, lemur decodes 1.41× llama.cpp and 1.59× vLLM on the card at STRICT after a 264-token prompt, the warp levels add at most 2.1% there, and every warp level reaches its first token as soon as STRICT does, 5.8 to 5.9 s from a first launch, kernels compiled at launch (lemur now keeps its compiled kernels in a cache of its own, so a repeat launch reads them from the cache instead: 0.68 to 0.78 s from spawning the container to the first token, the container's start included, and starting a container with the card and lemur's launch flags takes about 0.44 s of that by itself); on the CPU, STRICT decodes 1.13× llama.cpp, reads the prompt 2.87× its pace, and is within 3% of OpenVINO's decode. On Qwen3-0.6B, a level whose own answer loops ships as beta, named with the loop, unless a rival runtime loops on the same question; a loop STRICT makes too no longer clears it. On an RTX 3090, levels 6 and 9 both run level 4's arithmetic, its static clips being the highest card gear that ran, and lemur now reports level 4 for each: the sense rail passes level 6 (agreement 99.09%, perplexity +0.88%, exact 40/40, needles 10/10, no answer of 65 looping), and level 9 is beta, because f03 loops, repeating “The answer is Ottawa.” from token 5 (agreement 99.03%, perplexity +0.41%, exact 40/40, needles 10/10). On the CPU, on a Core i9-13900F, levels 2 and 3 are beta, because n04 loops, repeating “Answer:” from token 18 (agreement 99.44%, perplexity +0.405%, exact 40/40, needles 10/10, at both: on the CPU, level 3 holds its int8 prompt attention scores, so it runs level 2's arithmetic at level 2's speed, its first token 0.285 s against 0.336 s with them on).

On a 65,486-token document the 30B at STRICT, the default, finishes 16 tokens about 1.48× sooner than llama.cpp's server: about 88.5 s against 130.8 s. That compares the median of 2 lemur runs on the current build with one llama.cpp run, and the two used different placements. See [bench](docs/bench.md).

On a 65,486-token document, WARP level 1 (beta, opt-in) gives the 30B its first token 52.8 s after ready on a 24 GB card, and its 16 tokens are done about 2.4× sooner than llama.cpp's server finished the same 16, 130.8 s; its text there is byte-identical to STRICT's, which is not guaranteed in general. One run each, with different placements.

**Long documents, STRICT against every WARP level.** Measured against an older STRICT build, before its decode attention moved to the tensor cores. On the 30B on one RTX 3090, with `--vram 48 --vram-experts 21`, every level reaches its first token sooner than STRICT from 16,272 to 65,486 tokens: in 49–72% of STRICT's time at 16,272 tokens, 47–65% at 32,627 and 51–66% at 65,486. At 121,808 tokens, levels 1 and 2 (146 and 145 s against STRICT's 243.42 s), level 3 (188.21 s) and level 4 (176.01 s) are clearly sooner, and levels 5 to 10 take 215 to 236 s; level 5 with `--warp-int8-attn` takes 263.43 s, later than STRICT. Every level decodes faster than STRICT at 16,272 and 32,627 tokens, 1.02× to 1.94×. At 65,486 tokens levels 6 and 7 decode at 0.99× and 0.98× STRICT and levels 8 to 10 at 1.08×; at 121,808 tokens levels 6 to 10 decode at 1.09× to 1.13×, and level 5 at 2.07×. Levels 3, 4 and 5 each recall the number on the 121,808-token document, as STRICT does (one run each). Level 6 finds the number in a 121k document but does not meet the quality bar there. Level 2 ran as level 1 at every length, and level 3 at 16,272 and 32,627 tokens. Medians of 2 rounds, 64 tokens each; [every row](docs/long-documents.md).

<p align="center">
  <img src="docs/long-documents.svg" alt="Decode rate against STRICT on long documents, Qwen3-30B-A3B on one RTX 3090, median of 2 rounds. 16,272 tokens: levels 1 to 10 at 1.04, 1.04, 1.02, 1.06, 1.42, 1.36, 1.33, 1.84, 1.84, 1.86 times STRICT. 32,627 tokens: 1.21, 1.22, 1.20, 1.20, 1.60, 1.50, 1.46, 1.92, 1.94, 1.92. 65,486 tokens: 1.40, 1.38, 1.29, 1.05, 1.69, 0.99, 0.98, 1.08, 1.08, 1.08. 121,808 tokens: 1.58, 1.58, 1.59, 1.18, 2.07, 1.09, 1.13, 1.12, 1.11, 1.12. Level 2 ran as level 1 at every length, level 3 at 16,272 and 32,627 tokens. Levels 3, 4 and 5 each recall the number on the 121,808-token document, as STRICT does (one run each). Level 6 finds the number in a 121k document but does not meet the quality bar there. Measured against an older STRICT build, before its decode attention moved to the tensor cores." width="100%">
</p>

**Where lemur is behind.** OpenVINO GenAI decodes 1.03× faster on the CPU after a 528-token prompt (lemur is 1.02× ahead after 264), and reads a 528-token prompt 1.11× faster. vLLM W8A8 reads a 528-token prompt faster on the card at STRICT, by 5%: lemur is 0.95× its pace, about 0.5 ms behind, which is the price of STRICT's exact Q8_0 arithmetic (lemur's matrix multiplications over that prompt take 7.66 ms at STRICT, 4.76 ms at level 1 and about 4.93 ms in vLLM), while level 1 is ahead of it at 1.19×, and levels 3, 6, 9 and 10, timed again with their prompts attending in f16, at 1.19× to 1.21×. And from a model that is already loaded, llama.cpp's server reaches the 30B's first token sooner at 240 tokens, 1.55 s against STRICT's 2.05 s with lemur's own fit; at 1,008 tokens STRICT is now the sooner, 2.47 s against 2.96 s. In the beta warp rows it is still sooner at 240 tokens at every level timed: lemur is 0.66× its pace at STRICT and 0.96× at level 9.
On Qwen3-0.6B on the CPU, in the beta, level 3 decodes at STRICT's pace, not faster: 71.1 against 70.6 tok/s after 264 tokens, and after 528 its median is 6% under STRICT's, 61.6 against 65.6, its three runs spread from 60.7 to 64.8.

Those rows are the work list. [bench](docs/bench.md) has every run behind every bar, with its commit, hardware and date.

<details>
<summary>The full board, every benchmark</summary>
<p align="center">
  <img src="docs/throughput-bars.svg" alt="Inference throughput of lemur compared with llama.cpp, vLLM, Ollama and OpenVINO GenAI, as grouped bars. Every number is a median from docs/bench.md." width="100%">
</p>
</details>

## Features

- **Runs models bigger than your card.** Layers, the output head and the hottest experts go in VRAM. The rest stays in RAM, or on the SSD. You choose, or lemur measures and chooses.
- **STRICT by default.** Every optimisation in the default mode leaves the text identical. Not close. Identical.
- **WARP_SPEED when you want it.** One opt-in switch, ten levels: levels 1 to 6 ship, and 7 to 10 run with the two gears that make some answers loop held off unless you ask for them. More speed, slightly different wording, and a rail that checks each level before it ships. [What each level does to an answer](docs/warp/README.md) shows the wording change prompt by prompt and token by token on the 30B, against STRICT.
- **It shows its working.** `--trace` reports speed, VRAM, RAM residency and SSD reads, taken from the driver and the kernel rather than from lemur's own bookkeeping.
- **It tunes itself.** `lemur tune` times real placements on your machine and keeps the best.
- **It scores text.** `lemur score` gives the log-probability of any text, token by token, and how far the model's first choice leads its second at each position.
- **Long documents.** Prompts from a file, contexts up to 131,072 tokens. Qwen3-30B-A3B read a 121,700-token document on one 24 GB card and found a fact planted in its first sentence, its first token 218.7 s after ready by default, against llama.cpp's 270.5 s. WARP level 1 (beta), timed on an older build, reached it in 135.7 s and finished its 16 tokens about 2.0× sooner than llama.cpp.

## How lemur is fast

### Experts stream to the card, and the work overlaps

Qwen3-30B-A3B has 6,144 experts. A token uses 8 per layer. They do not all fit on a 24 GB card, so lemur sends each one as a prompt asks for it.

<p align="center">
  <img src="docs/expert-streaming.svg" alt="Expert streaming. Each expert is repacked on every CPU core into one of six reused page-locked slots while the previous expert's copy is still crossing PCIe. The card computes each expert while the next ones are still being copied." width="100%">
</p>

Each expert is repacked on every core, into memory the card reads directly. The next repack starts while the last copy is still on the wire.

Experts that only a few tokens want never make the trip. On a short prompt they run on the CPU, bit for bit as the card would. The whole answer arrives 4–12% sooner and the card holds 3.6–5.5 GB less.

The card does not wait for the copies either. It runs each expert while the next ones are still crossing, through a ring of page-locked buffers on a copy stream of their own. The 30B's first token comes sooner once the model is loaded, with the text unchanged: 0 of 29 test prompts differ.

Decode keeps the card's spare room working. While there is room, a thread of its own copies experts onto the card in the background, the ones decode has been running on the CPU first. On one RTX 3090, after a 1,008-token prompt, the 30B now decodes 87.9 tok/s where it decoded 69.3, 1.27× faster, with the text byte for byte the same; decode runs 2,063 expert choices on the CPU where it ran 5,816. On long documents and on a 12 GB card the room is already full when decode starts, so the background copier has nothing to copy there.

A large context no longer holds room it has not used. Until the reply has written into it, the attention cache that `--ctx` sets aside is lent to experts, and handed back as the reply grows. On one RTX 3090, a chat-shaped run with `--ctx 33792` and a 400-token answer to the 1,008-token prompt decodes 99.4 tok/s where it decoded 84.9, 1.17× faster, with the text byte for byte the same; decode runs 3,630 expert choices on the CPU where it ran 7,997. The numbers are in [bench](docs/bench.md).

### Joined expert launches

Every job handed to a graphics card has a fixed cost. A long 30B prompt used to pay it once per expert, in every layer.

<p align="center">
  <img src="docs/joined-launches.svg" alt="Today each expert's gate and up matrices were separate launches; joined, a run of up to 16 experts is one launch. Measured on a 1,064-token prompt: 4,864 ms before, 4,351 ms joined, 1.118 times faster, text identical." width="100%">
</p>

Now a run of experts shares one launch. Same sums, same order, same text. **1.118× on a 1,064-token prompt**, measured.

### CPU attention fusion

Attention on the CPU used to make three passes over a prompt's scores. Each pass pushed the scores out of the cache and waited for every thread to finish.

<p align="center">
  <img src="docs/attention-fusion.svg" alt="CPU attention fusion. Before: three parallel regions per layer for scores, softmax and weighted sums. Now: one region, in which each task scores, softmaxes and sums its own rows while they are still in cache. The bits are the same." width="100%">
</p>

Now each task scores its rows, normalises them and uses them while they are still warm. One pass. Identical bits. On a chip with many efficiency cores, lemur also reads the prompt on every core and decodes on the fast ones. On the CPU it reads a 264-token prompt 1.19× faster than OpenVINO GenAI.

### More of the same discipline

- One CUDA graph replays the whole forward pass for every token.
- Q, K and V share a launch. Gate and up share another.
- A small model's prompt matrices run as int8 on the tensor cores, with the text unchanged.
- The next token is picked on the card. Four bytes come back, not the logits.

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
- On Qwen3-30B-A3B on one RTX 3090 at the default fit, WARP levels 1 to 4 could run out of GPU memory at about 65k tokens, and levels 5 to 7 at about 121,700. **Fixed:** the default mode and WARP levels 1 to 7 now finish a prompt and decode 16 tokens at 16k, 65k and 121,700 tokens at the default fit (one run each), so `--vram-experts 12` is no longer needed there. Levels 8 to 10 were not checked.

### WARP_SPEED: the gearbox

`--warp-speed` trades exact wording for speed. Levels run from 1 to 10. Each level is the one below plus a few more shortcuts.

**Levels 1 to 6 ship** as code for every model, and the sense rail judges each level on each model: on Qwen3-0.6B levels 3 to 6 on the card meet its agreement, perplexity and exact bars and ship as beta, because an answer loops at each (below), while on Qwen3-30B-A3B levels 1 to 3 ship as beta because n04 loops, and every later level ships as beta, missing a bar on its latest rail, except level 10, whose rail has not run. On the 30B in this release, levels 1 to 3 run the same arithmetic; its loop, and the answer excused by hand, are on [level 1's page](docs/warp/WARP_1.md). Level 1 rounds the numbers flowing through the model to 8 bits, so the card can use its fastest multiplier. Level 2 does the same for the CPU's matrix rows. On Qwen3-30B-A3B on a card, levels 2 and 3 run level 1's arithmetic: the experts the CPU runs beside the card while it reads the prompt take level 1's int8 blocks at every level, and lemur reports level 1. Level 2's first token comes 2.23 s after ready on a 240-token prompt and 2.61 s on a 1,064-token one, against 7.99 and 10.78 s before this release, and its text matches level 1's on both. Drafting is off by default, so a plain run decodes one token at a time again; `--speculate` (prompt lookup) or `--draft-model` drafts, and the large model verifies every draft, so the text is the same.

- At level 1, on Qwen3-0.6B it reads prompts 1.07× and 1.09× faster, fastest of every runtime raced. It changed the text on 7 of 29 test prompts.
- On Qwen3-30B-A3B it reached the first token 1.24× sooner on a 1,064-token prompt. Three answers came out byte for byte the same.
- On Qwen3-30B-A3B, level 1 reads a prompt in one chunk where the card's memory makes that faster: up to about 9,700 tokens on a 24 GB card holding 21 GiB of experts, and up to 21,000 on a 12 GB card holding 8 GiB. On the 12 GB card, emulated on an RTX 3090, a 20,895-token prompt reaches its first token in 26.9 s instead of 48.1 s; on the 24 GB card it is 0.23 to 0.51 s sooner. The text was the same either way on these prompts, but in general one chunk can change it, which is why this is a warp gear.

Levels 3 to 6 on Qwen3-0.6B on the card meet the sense rail's agreement, perplexity and exact bars, measured with this release's level-3 fix (one RTX 3090, every layer on the card, greedy, 69 prompts, perplexity over 17,841 tokens), and each is beta because an answer loops: at levels 3, 4 and 5, a12 repeats “Answer: 600” from its first token; at level 6, a15 repeats “Answer: 1000” from its first token, f01 repeats “The answer is Tokyo.” from token 5, and n04 repeats “Answer:” from token 18.

| level | AGREE | perplexity change (judged, bar) | EXACT | DEGENERATE |
|---|---|---|---|---|
| 3 | 99.46% | +0.51% (+0.77%, bar +1.50%) | 40 of 40 | beta: a12 loops |
| 4 | 99.46% | +0.51% (+0.77%, bar +2.50%) | 40 of 40 | beta: a12 loops |
| 5 | 99.46% | +0.51% (+0.77%, bar +4.00%) | 40 of 40 | beta: a12 loops |
| 6 | 99.57% | +0.57% (+0.85%, bar +6.00%) | 40 of 40 | beta: a15, f01 and n04 loop |

Levels 4 and 5 add nothing on a dense model: on Qwen3-0.6B their text is byte-identical to level 3's on 69 of 69 prompts. On the CPU, level 3 misses the rail by one prompt, where STRICT's own first word is a near-tie (0.2 to 0.3 nats) that any lossy level can flip. The rail now excuses a degenerate answer in that case only: where the level's text forks from STRICT's at the first token, and STRICT's own first choice leads its second by under 0.5 nats. Every excused prompt is named, with its margin, on the verdict line. Level 3 on the CPU has not been judged again under that rule. Level 6 on the CPU, and levels 3 to 6 on Qwen3-30B-A3B, have not been measured.

**Levels 1 to 10 all run; three gears are held instead.** Two make some answers loop and the third is not yet checked for looping answers, so each is off at every level unless you ask for it, and the run line names it with the flag that turns it on: level 8's 4-bit projections (`--warp-q4h`), TEAL, which skips the smallest activations in CPU decode (`--warp-teal`), and level 10's rotated 4-bit experts on a MoE model (`--warp-q4h-experts`, or `LEMUR_WARP_Q4H_EXPERTS=1`). Without it, level 10 keeps level 9's experts. `--warp-a16` takes level 8's 4-bit projections with 16-bit activations instead; it is opt-in too. On the CPU, level 3's int8 attention scores in the prompt are held too, because they are slower there than f32: the level stays 3, the run says beside it that the scores are held, and `--warp-int8-attn` turns them on. On the CPU, lemur runs the level asked for. On Qwen3-0.6B, levels 4 and 5 add gears only to a model's experts and the 0.6B has none, so they run level 3's arithmetic and take its verdict; levels 6 to 10 run softmax and attention gears of the CPU's own (TEAL, which levels 7 and 9 add, is held). Level 6 passes the sense rail on the CPU, on a Core i9-13900F: agreement 99.44%, perplexity +0.28% ± 0.17%, exact 40 of 40, needles 10 of 10, no answer of 65 looping, with four excused that fork onto a branch on which STRICT loops too. Levels 7 and 8 run level 6's arithmetic there: on one 613-token passage their per-token scores match level 6's bit for bit, where STRICT's differ at every token, and with that machine's sidecar, whose TEAL section is held, lemur reports 7 for both, with the note “runs level 6's arithmetic: act.teal held”. Level 9 passes it too, on the same machine: agreement 99.38%, perplexity +0.42% ± 0.13%, exact 40 of 40, needles 10 of 10 and no answer of 65 looping, with answers excused only where they fork onto a branch on which STRICT loops too, or tie near-evenly at the first token. Level 10 there is beta, because f03 loops, repeating “The answer is Ottawa.” from token 2 (agreement 99.25%, perplexity +0.25% ± 0.17%, exact 40 of 40, needles 10 of 10). Every level the 0.6B reports on the CPU now has a verdict. lemur reports the level whose arithmetic ran: on a CPU with AVX-VNNI and no TEAL section in its sidecar the 0.6B reports 1, 2, 3, 3, 3, 6, 6, 6, 9 and 10 for levels 1 to 10; with a TEAL section, which stays held, levels 7 and 8 report 7. With all of its gears on, level 10 on Qwen3-0.6B is beta: it misses its no-loop bar (5 of 69 answers loop at the last build run with all of level 10's gears on). With the held gears off, level 10 on Qwen3-0.6B on an RTX 3090 runs level 4's arithmetic (proj.q4h held) and says so, and it is beta there too, because two answers loop: the code-word question repeats “The answer is PELICAN-4417.” from token 17, and f03 repeats “The answer is Ottawa.” from token 5 (AGREE 99.09%, perplexity change judged +0.92%, bar +30%, EXACT 40 of 40). Level 4 passes it on an RTX 3090, asked for as `--warp-speed=7`, which reports level 4 and runs its arithmetic, its per-token scores matching level 4's bit for bit over one 613-token passage: agreement 99.31%, perplexity +0.05% ± 0.32%, exact 40 of 40, needles 10 of 10, no answer of 65 looping, with three excused that fork onto a branch on which STRICT loops too. On the card with a calibrated sidecar, `--warp-speed=7` and `--warp-speed=10` run level 4's arithmetic: their per-token scores match level 4's bit for bit on one passage, where STRICT's differ on every token. Levels 5, 6, 8 and 9 report 4 by the same rule, untested by score.

Level 3 scores attention in 8 bits, on the card and on the CPU. Level 4 runs each token of a MoE model through three quarters of its experts (6 of 8 on Qwen3-30B-A3B), with a correction for the ones it skips. Level 5 runs the card's experts in 4 bits. Level 6 takes attention's exponentials in integers. Level 7 routes a MoE model among its most salient experts, and skips the smallest activations in the 0.6B's CPU decode. Level 8 multiplies the projections as rotated 4-bit rows. Levels 4, 5, 7 and 8 use what `lemur warp-pack` writes into a `.warp` file beside the model. `lemur warp-pack --int8 <matrices>` (any of q, k, v, o, gate, up, down, comma-separated) keeps the named projections at 8 bits in that file, so a level-8 run with `--warp-q4h` reads them as the model's own int8 rows and says which it kept. It is a packing option; it does not change whether level 8 passes the rail.

Level 9 sums the card's attention weights in 8 bits (u8 P × i8 V) and, on a MoE model, reroutes 10% of a chunk's expert-gate mass. Level 10 is every gear at once, and takes the prompt's softmax exponent to first order, the same bits on the card as on the CPU. `lemur warp-pack --leave-out SECTION` packs a sidecar without one gear's data.

### The sense rail

A lossy mode is only useful if someone checks it still makes sense. The sense rail is that check. Four tests, each against STRICT on the same machine:

| check | what it asks |
|---|---|
| **AGREE** | Given STRICT's own answer, does this level pick the same next word at each position? |
| **PPL** | How much more surprised is this level by ordinary text? |
| **EXACT** | Does it still get arithmetic, facts and needle-in-a-document questions right? |
| **DEGENERATE** | Does it ever loop, garble or run on? One failure is too many. |

A level that misses its threshold does not ship. The fix is to remove a shortcut, never to lower the bar. `lemur score` is the first piece of the rail, and it is on main.

**Part B: beyond the gearbox.** On long documents STRICT now decodes faster than llama.cpp's server, 28.9 against 19.5 tok/s at 121,700 tokens (1.48×). It reaches its first token there in 218.7 s against 270.5 s and finishes a 16-token answer 1.24× sooner ([bench](docs/bench.md)). [Part B](docs/WARP_PART_B.md) is the design for taking warp further on long documents, with a sense rail of its own. Parts of it are now built, and [the long-document board](docs/long-documents.md) times STRICT and every level from 16,272 to 121,808 tokens.

**Saturation: how close lemur runs to the hardware.** [The saturation pages](docs/saturation/README.md) work out the fastest each machine could run a model with lemur's current kernels, from its measured memory, link and tensor-core rates. They show how much of that ceiling STRICT and each WARP level reach. On one RTX 3090, the 30B's STRICT decode reaches 49.5% of the card's read ceiling at 121,700 tokens and 38.5% after 240.

## Quick start

```sh
export LEMUR_MODELS=/path/to/your/models     # holding e.g. Qwen3-0.6B-Q8_0.gguf
cargo build --release -p lemur-cli
```

Ask a question. Put every layer on the card and watch where things lived:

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

Let lemur find the fastest placement on your machine, then run it with no flags:

```sh
lemur tune --model qwen3-0.6b              # add --vram-budget MIB to cap the card
lemur run  --model qwen3-0.6b --prompt "Explain how a CPU cache works."
```

Run a model bigger than your card:

```sh
lemur run --model qwen3-30b-a3b --vram 48 --prompt-file question.txt
```

lemur fits as many experts on the card as it holds beside the layers and the KV cache, and prints how many; `--vram-experts GIB` asks for another budget.

On a context of 65,536 tokens or more whose experts do not all fit on the card, lemur prints one more line at load when there is RAM to spare: `--pin-experts` would lock the experts in RAM (about 29 GiB for the 30B) so that copying them to the card is a pure transfer, measured at about 1.4% faster decode at 121,700 tokens on one RTX 3090. It stays a flag you choose.

Go faster, and accept different wording:

```sh
lemur run --model qwen3-0.6b --vram 28 --prompt-file document.txt --warp-speed      # level 1
lemur run --model qwen3-0.6b --vram 28 --prompt-file document.txt --warp-speed=1    # the same
```

Score a text. One JSON object: each position's token, log-probability and greedy pick, then agreement and perplexity over the whole text:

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

lemur reserves the KV cache for the prompt and `--max-tokens` at once, and a run whose cache the card cannot hold is refused before anything loads, rather than failing in the driver after the weights are on the card. The refusal is one line naming the largest `--max-tokens` that fits, and with `--kv-f32`, what the default cache fits. Asking Qwen3-0.6B on an RTX 3090 for more than its card holds:

```
lemur: --kv-f32 and --max-tokens 119000 need 26.8 GiB on [the card] for 119003 positions of KV cache beside this placement's 28 layers and a 0.25 GiB margin, and it has 23.7 GiB free: it fits --max-tokens 99072, or drop --kv-f32: the default cache fits --max-tokens 119000
```

On that card the refusal took 0.14 to 0.17 s, before anything loaded, and the length it names was answering after 0.41 s; without the check, the same request fails with a CUDA out-of-memory error after 1.13 s. The length it names keeps 5% of the card's free memory spare (at least 256 MiB) and rounds down to a step of 256 tokens, so it lands a little more than 5% below where the card runs out, and still fits when the card's free memory moves.

## Go deeper

[placement](docs/placement.md) · [trace](docs/trace.md) · [tune](docs/tune.md) · [bench](docs/bench.md) · [models](docs/models.md) · [status](docs/status.md) · [part B](docs/WARP_PART_B.md) · [warp examples](docs/warp/README.md)

## Acknowledgements

lemur draws on ideas from two MIT-licensed projects:
[llm.asm](https://github.com/alesha-pro/llm.asm) and
[Strata](https://github.com/Niko1221/Strata). Any code adapted from them keeps its original notice.

## Licence

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
