[lemur](../README.md) / **part B**

# lemur — part B: beyond the gearbox

Part A, [the WARP_SPEED gearbox](../README.md#warp_speed-the-gearbox), built ten opt-in warp
levels. Part B is about long documents, 16k to 121,808 tokens.

On lemur's main, STRICT leads llama.cpp on both long rows, one run each in a sweep of 2026-12-18
([bench](bench.md#a-sweep-of-main-on-long-documents-strict-and-warp-levels-1-to-7--qwen3-30b-a3b-on-one-rtx-3090-24-gb-lemur-at-9dc1439f-2026-12-18)):

| document | first token, STRICT | first token, llama.cpp | decode, STRICT | decode, llama.cpp |
|---|---:|---:|---:|---:|
| 65,486 tokens | 82.31 s | 130.0 s | 40.6 tok/s | 22.2 tok/s |
| 121,808 tokens | 204.28 s | 270.5 s (read 121,700) | 28.0 tok/s | 19.5 tok/s (read 121,700) |

llama.cpp's run read a copy of this document 108 tokens shorter (121,700); lemur's figures are for the full 121,808.

Part B is the design for widening that lead and for taking warp further on long documents. It has
two halves, each with its own design note:

| half | design note | items |
|---|---|---|
| **STRICT on large prompts**: the text is identical to the reference | [design-strict.md](part-b/design-strict.md) | BS-01 … BS-15 |
| **WARP beyond the gearbox**: opt-in, and sense is the red line | [design-warp.md](part-b/design-warp.md) | WB01 … WB13 |

Each figure in the notes is tagged as measured, from a source, arithmetic, or UNVERIFIED. This
page keeps those tags.

**Built so far.** BS-05 is on lemur's main and runs in STRICT for models with experts, such as the 30B: its prompt attention runs on the tensor cores in two f16 halves. On the 3090 one 1,024-row chunk takes 6.6 ms instead of 20.8 ms at 16,384 positions, 26.7 instead of 83.1 at 64,512, and 52.2 instead of 154.7 at 120,676, measured.

BS-05 changes STRICT's text on the 30B. There, STRICT's prompt attention is held to accuracy rather than to identical text: its worst error against f64 is 0.40 to 1.06 times the kernel it replaced, on the 30B's heads up to 16k positions, measured. Every other kernel, and every dense model, keeps its text byte for byte.

BS-06 was built and is not used. Its sliced int8 products ran at 1.64× the speed of STRICT's f32 products at 64 tokens, but 0.85× at 512 and 0.54× at 1,008. It had to reach 1.5× at all three, measured. BS-12 is parked by the line written before it was measured: a verify of about 9 rows costs 6.69× a plain decode step, and 1.29× of that is outside attention, against a line of 0.6×. Nothing else in Part B is built yet. The charts below are designs priced by arithmetic, apart from the bars marked measured, and their first-token figures predate BS-05.

## Where the long rows stand

Qwen3-30B-A3B on an RTX 3090 with the server's CPU. Every figure here is measured. These are the
figures the two design notes start from; the current STRICT figures are in the table at the top of
this page.

| row | llama.cpp | lemur STRICT | lemur warp 1 |
|---|---|---|---|
| 65,486 first token | 130.0 s | 90.45–91.46 s (two runs), **ahead** | 52.8 s |
| 121,808 first token | 270.5 s (read 121,700) | 500–504 s, **1.86× behind** | 135.7 s |
| 65,486 decode | 22.2 tok/s | 22.9–23.1 tok/s (two runs), **ahead** | 30.9 tok/s (one run) |
| 121,808 decode | 19.5 tok/s (read 121,700) | 10.8–10.9 tok/s, **behind** | 20.0 tok/s, a near-tie |

The warp 1 decode figures were measured on a build carrying the stream decode kernel, which is not
yet lemur's default (BS-01 makes it the default). At 121,808 tokens the warp 1 text equals STRICT
for 16 tokens and drifts after about 40. The two notes record the rival's first token from
different runs (130.0 s and 130.8 s at 65,486; 270.5 s and 271.2 s on the 121,700-token copy); this table uses the
STRICT note's figures. STRICT's 65,486 rows are lemur's main, which carries BS-05, timed on
2026-12-15: it finishes 16 tokens about 1.43× sooner than llama.cpp's server, with the same text as
before ([bench](bench.md#a-65k-document-at-strict-against-llamacpp--qwen3-30b-a3b-on-one-rtx-3090-24-gb-lemur-at-cfb0e71-2026-12-15)). Sources: [STRICT §2](part-b/design-strict.md#2-the-rows),
[WARP §1](part-b/design-warp.md#1-where-the-long-rows-stand-measured-and-the-two-models-used-below).

## STRICT: the first-token and decode stacks

**Before BS-05, STRICT lost the long first token in one kernel, attention.** At 65k, attention is 116.4 s of
168.3 s (measured). Everything else is 0.79 ms a token, already 1.6–2.2× better than the rival's
linear term (arithmetic). The SM runs at 1,410–1,500 MHz under load (measured), which puts the FP32
peak below what a tie at 121,808 needs. So STRICT attention has to move to the tensor cores at fp32
accuracy. Source: [STRICT §1](part-b/design-strict.md#1-five-findings-that-set-the-order).

<img src="part-b-first-token.svg" alt="STRICT first token at 65,486 and 121,808 tokens, step by step. Today 168.3 s and 502.6 s, measured. With BS-05 93–111 s and 244–304 s; with BS-06 72–90 and 205–265; with BS-07 60–78 and 183–243; with BS-08 50–62 and 146–189, all arithmetic, the last on an UNVERIFIED fraction. llama.cpp 130.0 s and 270.5 s, measured, the second on a copy of the document 108 tokens shorter." width="100%">

| step | 65,486 | 121,808 | tag | item |
|---|---|---|---|---|
| today | 168.3 s | 502.6 s | measured | — |
| + double-f16 attention, every tile fine | 93–111 | 244–304 | arithmetic | [BS-05](part-b/design-strict.md#bs-05--fp32-faithful-attention-on-the-tensor-cores-double-f16) |
| + sliced int8 matrix products | 72–90 | 205–265 | arithmetic | [BS-06](part-b/design-strict.md#bs-06--strict-gemms-on-the-int8-tensor-cores-four-exact-slices) |
| + wavefront prefill, which hides the card's idle time | 60–78 | 183–243 | arithmetic | [BS-07](part-b/design-strict.md#bs-07--wavefront-prefill-attention-for-the-next-chunk-while-the-cpu-finishes-this-one) |
| + precision tiers at a fine fraction of 0.2 | 50–62 | 146–189 | arithmetic on an UNVERIFIED fraction | [BS-08](part-b/design-strict.md#bs-08--tiered-precision-attention) |
| llama.cpp | 130.0 | 270.5 (read 121,700) | measured | — |

The ranges carry the unmeasured rate of lemur's own f16 tensor kernel, 43–61 TFLOP/s (INV-27). Source:
[STRICT §2](part-b/design-strict.md#2-the-rows); how each kernel works is
[STRICT §3](part-b/design-strict.md#3-the-kernel-shapes).

**STRICT decode at long context is bound by attention today.** At 121,808 tokens, attention is
about 72 ms of a 92.6 ms token.

<img src="part-b-decode.svg" alt="STRICT decode at 121,808 tokens, step by step, in milliseconds a token. Today 92.6 ms (10.8 tok/s), measured. With BS-01 50.0 ms (20.0 tok/s), measured at warp 1. With BS-03 39.5 ms, BS-09 33.9 ms, BS-11 and BS-14 30.3 ms, BS-10 26.8 ms (37.3 tok/s), all arithmetic. llama.cpp 19.5 tok/s, 51.3 ms, measured on a copy of the document 108 tokens shorter." width="100%">

| step | ms a token | tok/s | tag | item |
|---|---|---|---|---|
| today | 92.6 | 10.8 | measured | — |
| + stream decode attention as the default | 50.0 | 20.0 | measured at warp 1 | [BS-01](part-b/design-strict.md#bs-01--stream-decode-attention-becomes-the-default-g25-under-the-text-rule) |
| + the 10.5 ms a token spends where no bench looks | 39.5 | 25.3 | arithmetic | [BS-03](part-b/design-strict.md#bs-03--the-10-ms-a-decode-token-spends-where-no-bench-looks) |
| + reading at 850 GB/s | 33.9 | 29.5 | arithmetic; the 850 GB/s ceiling is unprobed (INV-1) | [BS-09](part-b/design-strict.md#bs-09--decode-attention-to-the-cards-bandwidth) |
| + memory given back to the experts | 30.3 | 33.0 | arithmetic | [BS-11](part-b/design-strict.md#bs-11--give-the-long-context-vram-back-to-the-experts), [BS-14](part-b/design-strict.md#bs-14--lossless-kv-packing) |
| + skipping half of V | 26.8 | 37.3 | arithmetic; the skip share is unprobed | [BS-10](part-b/design-strict.md#bs-10--live-v-decode) |
| llama.cpp | 51.3 | 19.5 | measured, read 121,700 | — |

Verified drafting ([BS-12](part-b/design-strict.md#bs-12--verified-drafting-that-pays-at-long-context))
multiplies whatever is left by the accepted run length, and keeps the text identical by
construction.

The other STRICT items are measurements and enabling work.
[BS-02](part-b/design-strict.md#bs-02--the-text-budget-and-the-three-way-split-probes) measures the
text budget that every item depends on,
[BS-04](part-b/design-strict.md#bs-04--one-dump-five-censuses) the attention censuses,
[BS-13](part-b/design-strict.md#bs-13--cpu-experts-keep-their-own-swiglu) the CPU experts' own
SwiGLU, and [BS-15](part-b/design-strict.md#bs-15--the-16k-and-32k-rows-measured-on-current-main)
the 16k and 32k rows, which have no figure on current main.

## Beyond the gearbox: phenomenon → operation → level

**At warp, the long decode token is bound by experts, not attention.** At 121,808 tokens, attention
is 19.7 ms of warp 1's 50 ms token (measured). Most of the rest is experts that no longer fit beside
an 11.14 GiB f16 cache: 54% of expert choices ran on the CPU (measured). An int8 cache written once
takes 5.57 GiB, which on paper leaves room for every 4-bit expert with 0.64 GiB to spare
(arithmetic). Stored as two 4-bit planes, the same bytes can be read coarse first. Source:
[WARP §0](part-b/design-warp.md#0-bottom-line).

Part B adds **no new levels**. Each long-document gear joins an existing level, ordered by loss
class, and turns on only above a context length where it has been measured to pay. Below that length
a level computes exactly what it does today. The banner says when a gear is on. Source:
[WARP §5](part-b/design-warp.md#5-placement-no-new-levels-context-gated-gears).

| phenomenon | operation | level | hazard | rail and falsifier | item |
|---|---|---|---|---|---|
| **Successive approximation**: resolve the top bits first, the rest only where the answer depends on them | K and V stored once as int8 in two 4-bit planes; both planes read | 3 | score noise of 0.01–0.05 logit; V to 1/254 of the row maximum | needles at depth must stay 12 of 12 at level 3 | [WB04](part-b/design-warp.md#wb04--the-planar-int8-cache-written-once) |
| **Dither**: noise that decorrelates the error from the signal | position-keyed dither when rounding the cache, one K scale per channel | 3, a sub-gear | the softmax of a noisy score is biased | dropped unless it at least halves the attention output's mean error | [WB04](part-b/design-warp.md#wb04--the-planar-int8-cache-written-once) |
| **Rotation**: spread an outlier over all axes | Hadamard-rotate K, V and q before rounding | 3, a sub-gear, off by default | no evidence yet on this model's K | kept only if the census shows 1.5× less score noise | [WB04](part-b/design-warp.md#wb04--the-planar-int8-cache-written-once) |
| int8 scores from the stored planes | the long prefill scores in int8 above a context length | 3 | score noise in the prompt's attention | under 1.5× the f16 kernel, or under 3% on the first token, and it is dropped; LONG rail row 3 with STRICT decode | [WB10](part-b/design-warp.md#wb10--int8-scores-in-the-long-prefill-from-the-stored-planes) |
| Successive approximation, read selectively | score every key from the high plane; read the low plane only for pages holding 1 − 10⁻³ of the mass | 4 | a key misranked by more than the guard band | needles 12 of 12; the near set must stay under 50% of pages | [WB06](part-b/design-warp.md#wb06--nearfar-decode-attention-refine-on-demand) |
| Room, not arithmetic | all 4-bit experts stay on the card beside the planar cache | 5 | the prefill workspace may not fit in the 0.64 GiB margin | peak memory at three chunk sizes; the decode rest must drop under 15 ms | [WB05](part-b/design-warp.md#wb05--resident-long-document-mode) |
| **Near field and far field**: near bodies exactly, far bodies as one term per cluster | a far 16-token page contributes its summed coarse weight times its mean V | 6 | the value spread within a page, on at most 1% of the mass | the page-mean error must stay under 5%; LONG rail row 6, PPL-long reported on its own | [WB07](part-b/design-warp.md#wb07--far-pages-as-one-term) |
| **Debye screening**: felt nearby and through a few unscreened channels | the prefill computes a local band and the sink columns densely, and only chosen far blocks | 6, 8, 10 | far mass moved to page means | density above 35% at γ = 0.95 drops it; LONG rail rows 6, 8, 10 | [WB11](part-b/design-warp.md#wb11--nearfar-prefill-attention) |
| **Boltzmann tail**: a state far above the ground state is unoccupied | rank the pages first; the coarse pass reads only the top 25%, then 12.5% | 7, 8 | a page the ranker misses is seen only through its mean | a ranker must reach 97% recall at 25% of pages; LONG rail rows 7 and 8 | [WB08](part-b/design-warp.md#wb08--page-ranking-before-the-coarse-pass) |
| **Persistence**: the next glance lands near the last one | reuse the page ranking for four tokens | 9 | a stale ranking | the near set must overlap 80% from token to token; dropped if it buys under 3% | [WB09](part-b/design-warp.md#wb09--reuse-the-ranking-across-tokens) |

Also in the design: [WB01](part-b/design-warp.md#wb01--time-the-levels-that-are-already-built-on-the-long-rows)
times the levels already built on the long rows, and level 5 may already beat the rival's decode at
121,808 tokens; nobody has timed it.
[WB02](part-b/design-warp.md#wb02--save-and-load-a-documents-cache) saves and loads a document's
cache, so a second question about a long document does not read it again.
[WB03](part-b/design-warp.md#wb03--the-attention-census-at-121808-offline-on-the-cpu) is the
offline attention census the selectors are chosen by.
[WB13](part-b/design-warp.md#wb13--what-the-cards-small-pipes-can-do-at-the-loaded-clock) measures
the card's small pipes at the loaded clock. Ideas parked or rejected, with the measurement that
would revive each, are
[WARP §8](part-b/design-warp.md#8-parked-and-rejected-with-the-measurement-that-would-revive-each).
How the reading rule works is [WARP §4](part-b/design-warp.md#4-the-design-a-planar-cache-and-a-nearfar-attention).

### The long-document sense rail

Short checks cannot clear a long-document gear, so long documents get a rail of their own
([WB12](part-b/design-warp.md#wb12--the-long-section-of-the-sense-rail)). It has:
- 12 needles at depth (65k and 121,808 tokens × depths of 10%, 50% and 90%);
- 6 long exact questions;
- AGREE and PPL over long documents;
- DEGENERATE under the narrow reading.

Each level must clear a threshold row. A decode gear is judged on a cache saved from a STRICT
prefill, so a failure belongs to the gear that caused it. The thresholds are design choices, to be
calibrated by the first long run at level 1 and frozen before level 3's gears are built. Source:
[WARP §6](part-b/design-warp.md#6-the-integrity-rail-for-long-documents).

## The assumption ledger

These are assumptions the designs rest on. **None of the probes has reported yet.** So
a verdict below comes from a source, an existing log or arithmetic, and "unprobed" means no probe has
measured it.

**STRICT** ([§4](part-b/design-strict.md#4-invariant-ledger-extended)):

| id | assumption | verdict |
|---|---|---|
| INV-9 | no clock or power throttling | **answered in part** (measured): 1,410–1,500 MHz under load, 86% of the rated boost clock |
| INV-11 | the tensor-core rates | **closed by source**: 142 / 71 / 284 TFLOPS for f16 accumulate, f32 accumulate and int8 |
| INV-15 | prefill attention's share of the first token | **measured at 65k**: 69%. Unprobed at 121,808 and 16k |
| INV-21 | STRICT's text survives only bit-equal sums | bracketed, unprobed: 1.17e-6 kept the text, 4.9e-4 did not |
| INV-22 | a chained `mma` accumulator rounds like an FMA chain | unprobed; read from the code only |
| INV-23 | the f16 inputs caused an earlier text change | unprobed: never split three ways |
| INV-24 | the rival's first token is bound by attention | **refuted** by its own scaling: 58–77% of it is linear |
| INV-25 | a verify of k rows reads the cache once | UNVERIFIED, unprobed |
| INV-26 | attention at 121,808 is concentrated enough for tiers and live V | unprobed |
| INV-27 | lemur's f16 tensor kernel runs at 43–61 TFLOP/s | bounded below at 42.9, unprobed |
| INV-28 | lemur's 16k and 32k rows | no figure on current main (BS-15) |
| INV-29 | CPU experts at long decode cost 0.117 ms each, adding up | **cannot be**: the sum, 23.0 ms, exceeds the whole 19.8 ms non-attention token |
| INV-30 | a coarse P·V always moves the text | one counter-sample in the rival's kernel; unprobed |
| INV-31 | the decode partial buffers stay allocated | UNVERIFIED, unprobed |

**Checked and closed** ([§5](part-b/design-strict.md#5-checked-and-closed-with-the-number-that-closed-each)):
- A CUDA-core STRICT rewrite is closed: the FP32 peak at the loaded clock, 30.6 TFLOP/s, is below
  the 34.3 needed to tie at 121,808.
- Layer-major prefill is closed: link copies are 2.3 s of 168.3 s at 65k (measured).

**WARP** ([§9](part-b/design-warp.md#9-invariant-ledger-additions)). All thirteen are unprobed:

| id | assumption |
|---|---|
| W1 | expert room, not attention, is the ~30 ms rest of the long decode token |
| W2 | the stream kernel keeps ~603 GB/s when it unpacks int8 or nibbles |
| W3 | the prefill workspace at 121,808 fits in 0.64 GiB beside all 4-bit experts and an int8 cache |
| W4 | attention at 121,808 is concentrated: a 5% near set holds 1 − 10⁻³ of the mass |
| W5 | one K scale per channel holds along a whole document |
| W6 | Hadamard rotation lowers 4-bit score noise on this model's K |
| W7 | 16-token pages are uniform enough for a mean to stand in for them |
| W8 | the near set moves slowly from token to token |
| W9 | the special-function unit runs 16 ops per SM per clock on sm_86 |
| W10 | the warp-1 attention kernel is near its peak |
| W11 | STRICT's answers on the long rail are not hidden behind reasoning text |
| W12 | the linear 54 s of the warp-1 first token is mostly CPU experts and host idle time |
| W13 | the rival's long rows would not change with its own quantised cache types |

What would change the designs, cheapest first:
[STRICT §6](part-b/design-strict.md#6-what-a-probe-result-changes),
[WARP §10](part-b/design-warp.md#10-what-would-change-this-document-cheapest-first).

## Goal

**Every open Part B item, STRICT and WARP, is built and merged into lemur first; together they are the
Part B beta. Then one speed campaign measures the whole beta, and its analysis decides what is kept.**
An item lands when it builds and lemur's checks pass; no item gets a speed run of its own. A design whose
own census or probe rules it out is still dropped, with the number, rather than built. Out of the build:
BS-05, which is built (above); BS-06, built and not used, which the analysis re-scopes or drops; and
BS-12, parked by its own measurement.

## Order

1. **The build.** An item that a census can rule out waits for that census. BS-08, BS-10 and BS-14
   wait on BS-04; WB06 to WB09 and WB11 on WB03; every long-document gear above level 1 on WB12, the long
   sense rail; WB10 on WB04. WB02, which saves a read document's cache and loads it again so that a
   second question needs no second read, comes early, because it is useful on its own and WB03 and WB12
   build on it.
2. **The campaign, once the last item merges.** It times every long row (16,245, 32,640, 65,486 and
   121,808 tokens), first token and decode, at STRICT and at every level. Runs alternate, and each
   level's sense-rail verdict sits beside its row. Then comes one profiler session on STRICT's
   attention. Then, item by item, the measured gain is set against the expected one, and the item
   is kept, sharpened or pared back.
3. **Rival re-races** come after the campaign, one model size at a time, and only where STRICT already
   leads.

## Loops

**On these pages a loop is a repeating ending:** the end of an answer repeats itself. A phrase that
recurs a few times is not a loop on its own. Loops are a problem to fix, not to excuse, including loops
STRICT itself writes on the same text. Whether a loop STRICT shares should still be excused in a
published verdict is not yet decided, so no verdict on these pages has changed because of this section.
