# WARP_SPEED levels: what each one does, and its verdict

[README](../README.md) · [warp examples](warp/README.md) · [long documents](long-documents.md) · [bench](bench.md) · **warp levels**

WARP_SPEED is lemur's opt-in mode: `--warp-speed=N` trades exact wording for speed, at levels 1 to
10. This page says what each level changes, what it buys in speed, and what the sense rail decided
about it on each model. STRICT, the default, never changes the text; the
[README](../README.md#strict-the-guarantee) explains that guarantee and the rail's four checks.

> **Every WARP level judged on Qwen3-30B-A3B ships as beta, and level 10's rail has not run there.**

To see what a level does to real answers, prompt by prompt and token by token against STRICT, read
[the warp examples](warp/README.md).

## What each level adds

Each level is the one below plus a few more shortcuts.

| level | adds |
|---:|---|
| 1 | rounds the numbers flowing through the model to 8 bits, so the card can use its fastest multiplier |
| 2 | the same for the CPU's matrix rows |
| 3 | scores attention in 8 bits, on the card and on the CPU |
| 4 | runs each token of a MoE model through three quarters of its experts (6 of 8 on Qwen3-30B-A3B), with a correction for the ones it skips |
| 5 | runs the card's experts in 4 bits |
| 6 | takes attention's exponentials in integers |
| 7 | routes a MoE model among its most salient experts, and skips the smallest activations in the 0.6B's CPU decode |
| 8 | multiplies the projections as rotated 4-bit rows |
| 9 | sums the card's attention weights in 8 bits (u8 P × i8 V) and, on a MoE model, reroutes 10% of a chunk's expert-gate mass |
| 10 | every gear at once, and takes the prompt's softmax exponent to first order, the same bits on the card as on the CPU |

Levels 4, 5, 7 and 8 use what `lemur warp-pack` writes into a `.warp` file beside the model.
`lemur warp-pack --int8 <matrices>` (any of q, k, v, o, gate, up, down, comma-separated) keeps the
named projections at 8 bits in that file. A level-8 run with `--warp-q4h` then reads them as the
model's own int8 rows and says which it kept. It is a packing option; it does not change whether
level 8 passes the rail. `lemur warp-pack --leave-out SECTION` packs a sidecar without one gear's
data.

Levels 1 to 6 ship as code for every model, and the sense rail judges each level on each model.
Drafting is off by default, so a plain run decodes one token at a time. `--speculate` (prompt
lookup) or `--draft-model` drafts, and the large model verifies every draft, so the text is the
same.

## Three gears stay off until you ask for them

Levels 1 to 10 all run, with three gears held. Two make some answers loop, and the third is not yet
checked for looping answers. Each is off at every level unless you ask for it, and the run line
names it with the flag that turns it on:

| held gear | flag |
|---|---|
| level 8's 4-bit projections | `--warp-q4h` |
| TEAL, which skips the smallest activations in CPU decode | `--warp-teal` |
| level 10's rotated 4-bit experts on a MoE model | `--warp-q4h-experts`, or `LEMUR_WARP_Q4H_EXPERTS=1` |

Without its rotated experts, level 10 keeps level 9's experts. `--warp-a16` takes level 8's 4-bit
projections with 16-bit activations instead; it is opt-in too.

On the CPU, level 3's int8 attention scores in the prompt are held too, because they are slower
there than f32. The level stays 3, the run says beside it that the scores are held, and
`--warp-int8-attn` turns them on. On the CPU, lemur runs the level asked for.

## Speed on Qwen3-30B-A3B

After a 240-token prompt on a 24 GB card, the 30B decodes 4.06× llama.cpp at level 6 and 5.14× at
level 9. Both are beta: level 6 misses its no-loop bar, on answers that repeat themselves, and level
9 misses its perplexity bar and its no-loop bar.

The first-token ratios in this paragraph come from the WARP sweep of 2026-12-11
([bench](bench.md#warp_speed-on-the-30b-beta--qwen3-30b-a3b-on-one-rtx-3090-24-gb-lemur-at-f62fa45-2026-12-11)),
an older build than the [README](../README.md)'s STRICT figures. From a ready model, lemur reached the
first token before llama.cpp after 1,008 and 3,840 tokens on that build. That held at every level
timed but level 10 with its 4-bit experts on: 1.01× and 1.42× at STRICT, 1.63×
and 2.88× at level 6, on lemur's own clock. With those experts held, as they are by default, level 10 times
the same as level 9. After 240 tokens from a ready model, llama.cpp's server was sooner at every
level timed: lemur was 0.66× its pace at STRICT and 0.96× at level 9.

On Qwen3-30B-A3B on a card, levels 2 and 3 run level 1's arithmetic. The experts the CPU runs beside
the card while it reads the prompt take level 1's int8 blocks at every level, and lemur reports
level 1. Level 2's first token comes 2.23 s after ready on a 240-token prompt and 2.61 s on a
1,064-token one, against 7.99 and 10.78 s on the build before this release, and its text matches
level 1's on both.

Level 1 reached the 30B's first token 1.24× sooner on a 1,064-token prompt. Three answers came out
byte for byte the same.

Level 1 reads a 30B prompt in one chunk where the card's memory makes that faster. That is up to
about 9,700 tokens on a 24 GB card holding 21 GiB of experts, and up to 21,000 on a 12 GB card
holding 8 GiB. On
the 12 GB card, emulated on an RTX 3090, a 20,895-token prompt reaches its first token in 26.9 s
instead of 48.1 s. On the 24 GB card it is 0.23 to 0.51 s sooner. The text was the same either way
on these prompts, but in general one chunk can change it, which is why this is a warp gear.

On a 65,486-token document, level 1 gives the 30B its first token 52.8 s after ready on a 24 GB
card. Its 16 tokens are done about 2.4× sooner than llama.cpp's server finished the same 16, in
130.8 s. Its text there is byte-identical to STRICT's, which is not guaranteed in general. That is
one run each, with different placements. On a 121,808-token document, level 1, timed on an older
build, reached its first token in 135.7 s and finished its 16 tokens about 2.0× sooner than
llama.cpp.

## Every level on lemur's main today

> **On the card, every level decodes faster than llama.cpp at every length timed.**

Two sweeps of lemur's main timed STRICT and levels 1 to 7 on the 30B, on one RTX 3090 at lemur's
default fit. The 240, 1,008 and 16k columns are from 2026-12-17, and the two long documents from
2026-12-18. On the 121,808-token document, level 1 writes 27.8 tokens a second and level 7 writes
41.0, against llama.cpp's 19.5 on 121,700 tokens.

On the long documents, levels 4 to 7 decode faster than STRICT: 45.2 to 57.8 tokens a second
against STRICT's 40.6 at 65,486 tokens, and 30.7 to 41.0 against 28.0 at 121,808. Levels 1 to 3
decode at STRICT's pace there. Every level reaches its first token sooner than STRICT at 16k tokens
and beyond.

On this card the f16 cache fits beside every layer and the experts at both long documents, so lemur
writes no planar int8 cache. Level 3 runs level 1's arithmetic there, and levels 4 to 7 decode
without their planar decode: these figures do not include it.

> [!NOTE]
> Indicative, one run: one untraced run a cell, 256 tokens. Each column's STRICT and level figures
> come from one sweep. The short prompts arrive already formatted; lemur applies its chat template
> to the long documents. The second 1,008-token column is the sweep's chat row, a second run at that
> length. Where levels 2 and 3 run level 1's arithmetic, lemur reports level 1, which it does at
> every length here. Levels 4 to 7's figures of 2026-12-17 ran on a sidecar without the routing
> calibration. llama.cpp's figures are the [README](../README.md)'s; it has none recorded for the
> second 1,008-token run or at 16k. llama.cpp's run read a copy of this document 108 tokens shorter
> (121,700); lemur's figures are for the full 121,808.

Decode, tokens a second, higher is faster:

| | 240 | 1,008 | 1,008, second run | 16k | 65,486 | 121,808 |
|---|---:|---:|---:|---:|---:|---:|
| STRICT | 104.2 | 97.7 | 97.9 | 88.8 | 40.6 | 28.0 |
| level 1 | 104.5 | 90.7 | 84.3 | 87.4 | 40.5 | 27.8 |
| level 2 | 103.5 | 90.8 | 84.2 | 87.5 | 40.5 | 27.8 |
| level 3 | 104.3 | 90.7 | 84.1 | 87.5 | 40.5 | 27.9 |
| level 4 | 112.6 | 92.1 | 89.7 | 90.6 | 45.2 | 30.7 |
| level 5 | **131.9** | **120.8** | **121.8** | **95.0** | **57.8** | 40.4 |
| level 6 | 120.4 | 113.2 | 113.1 | 91.9 | 57.3 | 39.3 |
| level 7 | 113.3 | 106.2 | 109.1 | 90.3 | 55.4 | **41.0** |
| llama.cpp | 29.8 | 29.6 | none recorded | none recorded | 22.2 | 19.5 (read 121,700) |

Seconds to the first token from a ready model, lower is sooner:

| | 240 | 1,008 | 1,008, second run | 16k | 65,486 | 121,808 |
|---|---:|---:|---:|---:|---:|---:|
| STRICT | 2.144 | 2.501 | 2.498 | 16.087 | 82.307 | 204.281 |
| level 1 | 2.052 | 2.251 | 2.219 | 11.626 | 54.029 | 141.218 |
| level 2 | 2.024 | 2.271 | 2.249 | 11.484 | 54.131 | 140.796 |
| level 3 | 2.016 | 2.272 | 2.218 | 11.513 | 54.362 | 141.282 |
| level 4 | 1.737 | 2.022 | 2.122 | 12.062 | 54.474 | 140.89 |
| level 5 | 1.809 | 1.959 | 2.013 | 9.015 | 45.629 | 121.468 |
| level 6 | 1.639 | 1.793 | 1.896 | 8.681 | 44.702 | 119.613 |
| level 7 | 1.554 | **1.785** | **1.72** | **8.457** | **43.074** | **116.889** |
| llama.cpp | **1.55** | 2.96 | none recorded | none recorded | 130.0 | 270.5 (read 121,700) |

## Long documents, every level against STRICT

> **From 16,272 tokens to 65,486, every level reaches its first token sooner than STRICT.**

These rows were measured against an older STRICT build, before its decode attention moved to the
tensor cores, on the 30B on one RTX 3090 with `--vram 48 --vram-experts 21`. Each level takes 49–72%
of STRICT's time to its first token at 16,272 tokens, 47–65% at 32,627 and 51–66% at 65,486.

At 121,808 tokens, levels 1 and 2 (146 and 145 s against STRICT's 243.42 s), level 3 (188.21 s) and
level 4 (176.01 s) are clearly sooner. Levels 5 to 10 take 215 to 236 s. Level 5 with
`--warp-int8-attn` takes 263.43 s, later than STRICT.

Every level decodes faster than STRICT at 16,272 and 32,627 tokens, 1.02× to 1.94×. At 65,486 tokens
levels 6 and 7 decode at 0.99× and 0.98× STRICT, and levels 8 to 10 at 1.08×. At 121,808 tokens
levels 6 to 10 decode at 1.09× to 1.13×, and level 5 at 2.07×.

Levels 3, 4 and 5 each recall the number on the 121,808-token document, as STRICT does (one run
each). Level 6 finds the number in the 121,808-token document but does not meet the quality bar there. Level 2
ran as level 1 at every length, and level 3 at 16,272 and 32,627 tokens. These are medians of 2
rounds, 64 tokens each; [every row](long-documents.md) is on the long-document board.

<p align="center">
  <img src="long-documents.svg" alt="Decode rate against STRICT on long documents, Qwen3-30B-A3B on one RTX 3090, median of 2 rounds. 16,272 tokens: levels 1 to 10 at 1.04, 1.04, 1.02, 1.06, 1.42, 1.36, 1.33, 1.84, 1.84, 1.86 times STRICT. 32,627 tokens: 1.21, 1.22, 1.20, 1.20, 1.60, 1.50, 1.46, 1.92, 1.94, 1.92. 65,486 tokens: 1.40, 1.38, 1.29, 1.05, 1.69, 0.99, 0.98, 1.08, 1.08, 1.08. 121,808 tokens: 1.58, 1.58, 1.59, 1.18, 2.07, 1.09, 1.13, 1.12, 1.11, 1.12. Level 2 ran as level 1 at every length, level 3 at 16,272 and 32,627 tokens. Levels 3, 4 and 5 each recall the number on the 121,808-token document, as STRICT does (one run each). Level 6 finds the number in the 121,808-token document but does not meet the quality bar there. Every ratio here is against an older STRICT build than the one lemur ships." width="100%">
</p>

## Verdicts on Qwen3-30B-A3B

These verdicts, from level 4 up, were measured with a calibrated sidecar (`lemur warp-pack --calib`).

**Levels 1 to 3 run one arithmetic on the 30B, and it is beta, because n04 loops.** Given 512
tokens, n04 reaches the right code word. Then, from token 433, it repeats its answer line “Answer:
BADGER-5530” 7 times to the limit. STRICT, made to follow the same text, picks the same token at
every position from 413 to 511, so it writes the same loop, which does not clear a level. A second
answer, a correct list of twenty days that repeats a phrase from its own prompt, is excused by hand.
Agreement 99.09%, exact 40/40, needles 10/10. The loop and the excused answer are on
[level 1's page](warp/WARP_1.md).

**Level 4 is beta, missing its no-loop bar.** It first failed on one answer of 65, which repeated a
sentence to its token limit where STRICT does not. The cause was moe.lda, which runs 6 of the 8
experts a token and is on at every level from 4 to 10.

Re-run on a later build, level 4 does not loop there, and it still misses its no-loop bar on two
needle answers, now that the needles get 256 tokens. One repeats its right answer to its limit, which needs moe.lda and act.clip on together and
is being fixed by holding the cheaper of the two. The other is counted only for not ending by 256
tokens, where STRICT ends at 246.

| level | verdict | why |
|---:|---|---|
| 5 | beta | misses its no-loop bar: four answers of 65 repeat themselves, three of them repeating a right answer where STRICT goes on to new text |
| 6 | beta | misses its no-loop bar: on this release, three answers of 65 repeat themselves or do not end, where STRICT on the same branch does not |
| 7 | beta | misses its short-prompt perplexity bar: +26.33% against a bar of +9%. Its long-document bar is +13.5%, and it passes that one |
| 8 | beta | misses the same two bars on this release: perplexity +37.371%, judged +48.762% against a bar of +14%, and three answers of 65 that repeat themselves |
| 9 | beta | misses its perplexity bar, +37.66% against a bar of +20%, and its no-loop bar, on four answers that repeat themselves, none of them a new shape |
| 10 | not yet checked | its own sense rail has not been run on the 30B |

Level 10 runs the same arithmetic as level 9 on the 30B, with no level-10 step engaged unless asked
for by its own flags. On the prompts checked it wrote level 9's text. The bars that level 9 misses
are level 9's result, not a verdict on level 10.

## Qwen3-0.6B on the card

On Qwen3-0.6B, lemur decodes 1.41× llama.cpp and 1.59× vLLM on the card at STRICT after a
264-token prompt, and the warp levels add at most 2.1% there. Every warp level reaches its first
token as soon as STRICT does, 5.8 to 5.9 s from a first launch with kernels compiled at launch.

At level 1, lemur reads 0.6B prompts 1.07× and 1.09× faster, fastest of every runtime raced. It
changed the text on 7 of 29 test prompts. Reading a 528-token prompt on the card, vLLM W8A8 is 5%
faster than STRICT, and level 1 is ahead of it at 1.19×. Levels 3, 6, 9 and 10, timed again with
their prompts attending in f16, are ahead of it at 1.19× to 1.21×.

On Qwen3-0.6B, a level whose own answer loops ships as beta, named with the loop, unless a rival runtime loops on the same question; a loop STRICT makes too no longer clears it.

On one RTX 3090, with every layer on the card, the sense rail on lemur's main of 2026-12-17 gives this verdict. Level 3 passes: 99.31% of tokens agree (bar 95%), perplexity +0.71% judged (bar +1.5%), exact answers 40/40 with none lost, needles 10/10, no degenerate output. Levels 4–7 currently fall back to level 1 on this model and card, so they have no verdict.

## Qwen3-0.6B on the CPU

On the CPU, STRICT decodes 1.13× llama.cpp, reads the prompt 2.87× its pace, and is within 3% of
OpenVINO's decode.

On Qwen3-0.6B, levels 4 and 5 add gears only to a model's experts, and the 0.6B has none, so they run
level 3's arithmetic and take its verdict. Levels 6 to 10 run softmax and attention gears of the
CPU's own (TEAL, which levels 7 and 9 add, is held).

lemur reports the level whose arithmetic ran. On a CPU with AVX-VNNI and no TEAL section in its
sidecar, the 0.6B reports 1, 2, 3, 3, 3, 6, 6, 6, 9 and 10 for levels 1 to 10. With a TEAL section,
which stays held, levels 7 and 8 report 7.

**Levels 2 and 3 are beta on a Core i9-13900F, because n04 loops,** repeating “Answer:” from token 18
(agreement 99.44%, perplexity +0.405%, exact 40/40, needles 10/10, at both). On the CPU, level 3
holds its int8 prompt attention scores, so it runs level 2's arithmetic at level 2's speed: its first
token in 0.285 s, against 0.336 s with them on.

Level 3 decodes at STRICT's pace, not faster: 71.1 against 70.6 tok/s after 264 tokens. After 528
its median is 6% under STRICT's, 61.6 against 65.6, its three runs spread from 60.7 to 64.8.

On the CPU, level 3 missed the rail by one prompt, where STRICT's own first word is a near-tie (0.2
to 0.3 nats) that any lossy level can flip. The rail excuses a degenerate answer in that case only:
where the level's text forks from STRICT's at the first token, and STRICT's own first choice leads
its second by under 0.5 nats. Every excused prompt is named, with its margin, on the verdict line.
Level 3 on the CPU has not been judged again under that rule.

**Level 6 passes the sense rail on the CPU,** on a Core i9-13900F. Agreement 99.44%, perplexity
+0.28% ± 0.17%, exact 40 of 40, needles 10 of 10, no answer of 65 looping. Four answers are excused
that fork onto a branch on which STRICT loops too.

Levels 7 and 8 run level 6's arithmetic there. On one 613-token passage their per-token scores match
level 6's bit for bit, where STRICT's differ at every token. With that machine's sidecar, whose TEAL
section is held, lemur reports 7 for both, with the note “runs level 6's arithmetic: act.teal held”.

**Level 9 passes it too, on the same machine:** agreement 99.38%, perplexity +0.42% ± 0.13%, exact 40
of 40, needles 10 of 10 and no answer of 65 looping. Answers are excused only where they fork onto a
branch on which STRICT loops too, or tie near-evenly at the first token.

Level 10 there is beta, because f03 loops, repeating “The answer is Ottawa.” from token 2 (agreement
99.25%, perplexity +0.25% ± 0.17%, exact 40 of 40, needles 10 of 10). Every level the 0.6B reports on
the CPU has a verdict.
