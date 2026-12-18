# PART B · F-WARP · WARP beyond the gearbox: the long-document design

Role F-WARP. Scope: lossy (WARP_SPEED) techniques for the long-document rows (65k and 121,808
tokens) of Qwen3-30B-A3B on the RTX 3090 plus server CPU, placed on the existing levels 1..10, each
with its integrity rail. Nothing here was run on a card. No code was built or run.

Conventions, as in `docs/WARP_GEARBOX.md`: **measured** = a line of the run's DECISIONS log
(`runs/gearbox/DECISIONS.md`, cited as D-n) or a lemur commit. **arith** = my arithmetic, all of it
in `part-b/tools/warp_long.py` (output in `part-b/tools/warp_long.out`; run with `python3 -I -B`).
**ASSUMED** = a rate or share borrowed from elsewhere; it carries a falsifier. **UNVERIFIED** = not
traced to a source. Paper numbers are the paper's, on the paper's hardware, never lemur's.

**Inputs that were missing.** `part-b/analysis-warp.md` did not exist when this was written, and
`part-b/probes/` did not exist either, so no TUNE probe result is used. I worked from
`scope-warp.md`, `scope-strict.md`, the three acquisition card sets (`acquire-1/2/3/cards.md`, cited
as A1-Cnn, A2-nn, A3-nn), the gearbox document, and the DECISIONS log. The gearbox document in this
checkout is behind `origin/main` (main has `WARP_BUILT = 10`); where they differ I used main.

---

## 0. Bottom line

1. **The row lemur does not lead is DECODE, and its limit is not attention any more.** At 121,808
   tokens warp level 1 decodes 20.0 tok/s against llama.cpp's 19.5 on its 121,700-token copy (D-188), and only 19.7 ms of that
   50 ms token is attention (D-173). The other ~30 ms is experts that no longer fit beside an 11.14 GiB
   f16 cache: 54% of expert choices ran on the CPU (D-155). The first token is already 2.0x ahead of
   the rival at warp 1 (135.7 s against 271.2 s on the 121,700-token copy, D-155, D-156).
2. **One stored format fixes both halves of the decode token.** An int8 cache written once at prefill
   (5.57 GiB) leaves room for every 4-bit expert on the card with +0.64 GiB to spare (arith, from
   D-187 and D-196), and halves the attention bytes. Stored as two 4-bit planes, the same bytes can be
   read coarse-first, so later levels read a quarter, then a tenth, of the cache.
3. **The target is stated as a convergence, not a multiplier:** a 121,808-token document should decode
   at the speed of a 240-token prompt at the same level. Short-prompt decode with experts resident is
   11.12 ms a token (measured, G12 on main). The byte model gives 48 tok/s at level 3 with experts
   resident, 61 at level 4, 70 at level 6, ~80 at levels 7 to 9 (arith; rival 19.5).
4. **Prefill has two factors left and kernel tuning is not one of them.** A two-point fit of the
   measured warp-1 first tokens puts attention at ~81 s and everything linear at ~54 s of the 135.7 s,
   and the attention kernel at ~72 TFLOP/s, which is at or near what the card can do in f16 (arith,
   crude: one run at each length). What is left is int8 scores (about 135.7 → 115 s) and not computing
   far blocks (→ ~40 to 50 s at an ASSUMED density of 10 to 25%).
5. **Three measurements need no build and come first** (WB01): the levels already on main timed at
   65k and 121,808, `--warp-int8-attn` timed at those lengths, and the CPU-expert share per level.
   Level 5 may already beat the rival's decode at 121,808 today; nothing in my inputs says.

---

## 1. Where the long rows stand (measured), and the two models used below

llama.cpp's run read a copy of this document 108 tokens shorter (121,700); lemur's figures are for the full 121,808.

| 30B on the 3090 | llama.cpp aa16847 | lemur STRICT | lemur warp 1 | source |
|---|---|---|---|---|
| 121,808 first token | 271.2 s (16 tokens, read 121,700) | 502.6 s | **135.7 s** | D-155, D-156 |
| 121,808 decode | 19.5 tok/s (read 121,700) | 10.8 | **20.0** (near-tie, text equal at 16 tokens, drifts after ~40) | D-188 |
| 65,486 first token | 130.8 s | 167.3 s | **52.8 s** | D-152 |
| 65,536 decode | 22.2 tok/s | 18.7 | 30.9 (single run) | D-186 |

**Decode model.** token = rest + KV bytes / rate. Rate = 603 GB/s, what the G25 stream kernel
reaches at 121.7k (D-173); ASSUMED to carry to int8 and nibble streams. Rest = 11.1 ms when every
expert a token needs is on the card (G12 on main: 11.12 ms, short context), and ~30 ms today at
121,808 (50.0 − 19.7; about 10 ms of it is unexplained, `scope-strict.md` B2).

**First-token model.** t(P) = a·P + b·P², fitted to D-152 and D-155: a = 4.47e-4 s/token,
b = 5.49e-9 s/token². At 121,808: linear 54.4 s, attention 81.3 s. Implied attention rate 71.6
TFLOP/s. The whitepaper peaks are 71 (f16 inputs, f32 accumulate) and 142 (f16 accumulate) at 1,695
MHz (A1-C07), and the SM runs 1,410 to 1,500 MHz under load (D-153). So the kernel is either
accumulating in f16 at ~59% of its clock-adjusted peak, or the fit is off. Both readings say the
same thing for the plan: **there is under 1.7x left in a dense f16 kernel.**

---

## 2. Six corrections to the scope's premises

1. **The card is 24 GiB, not 24 GB.** `scope-warp.md` §1c mixes the two and concludes that 8-bit KV
   "does NOT fit" and that 4-bit KV is "the enabling step". In GiB (arith): base 2.5 (D-196) + all
   4-bit experts 15.20 (16,320,875,724 B, D-187) + int8 KV 5.57 + V scales 0.09 = 23.36 of 24.00.
   **It fits on paper with 0.64 GiB to spare.** Whether a prefill's workspace fits in that margin is
   unmeasured (ledger W3). 4-bit-only KV (margin 3.43 GiB) becomes the fallback, not the plan.
2. **Bandwidth is saved by READING fewer bits, not by storing fewer.** Once the int8 cache fits,
   dropping its low nibble from storage buys no speed. Reading only the high nibble for most keys
   buys the same bytes and keeps the low nibble for the keys that matter.
3. **"Bytes are not the limit" (D-157) was true at 155 to 170 GB/s and is no longer true at 603.**
   The 8-bit KV cache was shelved on that reading. With G25 landed, attention bytes are 40% of the
   token and expert room is most of the rest. The shelved item is now the first build.
4. **Warp speculation does not pay.** A self-draft over a cheaper KV view is simply a higher warp
   level. Verifying it at a lower level pays the 11 ms rest twice: draft 4 × 16.3 ms + verify
   (9.9 + 5 × ~5 ms batched, ASSUMED) over 4.1 accepted tokens = ~24 ms a token against 21.0 ms for
   level 3 run directly (arith). Speculation is how STRICT borrows warp's speed (A3-05, A3-06,
   A3-07); it belongs to the STRICT design and is not a lane item here.
5. **"Crystal packing" buys at most a quarter of a bit.** The gain of any lattice over a scalar grid
   at equal rate is bounded by 1.53 dB, 0.25 bit a dimension, and E8 reaches 0.65 dB (standard
   rate-distortion results, quoted from memory, UNVERIFIED here). What Coupled Quantization measures
   (A1-C19) is correlation between channels, which needs a codebook learned from data. So the
   geometry dream is rejected and the correlation result is parked behind a sidecar (§8).
6. **The reference itself drops tails and accumulates in f16.** llama.cpp's sm_86 kernel zeroes
   `exp` below −20 and sums P·V in f16 with a 2^3 range offset (A1-C01, finding F2). Those two
   approximations are inside the text STRICT is defined against. A warp gear that copies them is
   not a new loss against the rival; it must copy the offset as well.

---

## 3. From phenomena to computations

Each row is a phenomenon worked back to a computation on a lemur operation, then judged on
evidence. "Carried" rows are lane items in §7; the rest are parked or rejected in §8 with the reason.

| phenomenon | computation | lemur operation | evidence | verdict |
|---|---|---|---|---|
| **Successive approximation** (a converter resolves the top bits first and the rest only where the answer depends on them) | store K and V as a high and a low 4-bit plane; score every key from the high plane; read the low plane only for keys that hold the mass | KV store, decode attention | QuantSpec's upper/lower nibble split, 4-bit drafts over 90% accepted (A3-07 Sec 4.2, Table 4); SpAtten's MSB-first refetch (A2-18, abstract only) | **carried**: WB04, WB06 |
| **Near field and far field** (fast multipole: near bodies exactly, far bodies as one term per cluster) | near set at int8; every far 16-token page contributes its coarse mass times its mean value | decode attention, prefill attention | Multipole Attention 2.4x at batch 1 on an A6000, the same die family (A1-C17 Table 6); the abstract's 4.5x was not found in the tables | **carried**: WB07, WB11 |
| **Boltzmann tail** (a state 20 kT above the ground state is unoccupied) | a page whose bound sits far below the running maximum is not read | decode page ranking | Quest 7.03x on attention at 32K (A1-C12); but RULER at 96K 74.9 against 83.0 full (A1-C16 Table 3), and the box bound is loose in 128 dimensions (A3-01) | **carried as one of four selectors**, chosen by measurement: WB03, WB08 |
| **Debye screening** (a charge is felt nearby and through a few unscreened channels) | prefill computes a local band and sink columns densely and only chosen far blocks | prefill attention | FlexPrefill RULER 128k 79.09 against 78.13 full (A2-15 Table 1); XAttention 72.31 against 76.89 at ~7% density (A2-13 Tables 1, 5) | **carried**: WB11 |
| **Persistence** (the next glance lands near the last one) | reuse the page ranking for several decode tokens | decode selection | TriForce "contextual locality", retrieval drafts 0.92 to 0.99 accepted at 120k (A3-06 Table 1); TidalDecode's reuse is across layers and its own recall is under 40% (A1-C18) | **carried at level 9 only**: WB09 |
| **Dither** (noise that decorrelates the error from the signal) | round the cache with a fixed position-keyed dither; give K one scale per channel so every key carries the same score noise | KV quantiser | stochastic rounding makes an inner product unbiased (A3-13 Theorem 6.4); the softmax of a noisy score is biased, and an equal variance on every key cancels in the normaliser (my derivation) | **carried as a sub-gear** of WB04, with its own falsifier |
| **Rotation** (spread an outlier over all axes) | Hadamard-rotate K, V and q per head before rounding | KV quantiser | QuaRot-class results in Part A (scout-2); nothing on Qwen3's K | **carried as a sub-gear** of WB04, off unless WB03 shows 1.5x less score noise |
| **Spin signs** (keep only the sign of each rotated axis) | the top bit plane of rotated K is a 128-bit sign code; rank pages by popcount or by signed sums of q | decode and prefill selection | QJL: unbiased with an unquantised query (A1-C14 Lemma 3.2); random signs need 256 bits to do what 32 learned bits do (A1-C13 Table 8); b1 `mma` only 5.9x int8 on a 3090 at large sizes (A2-19) | **a selector candidate** in WB03; b1 rate probed in WB13 |
| Foveation by prefill saliency (ZipCache) | more bits for tokens that mattered during prefill | KV store | 4k-context results only; the answer token is exactly the low-saliency token (A1-C21) | **replaced** by query-driven refinement (WB06), which decides at question time |
| Functional specialisation (DuoAttention) | half the kv heads see only sinks and a window | both | GQA 1.50x decode, 1.63x prefill; needs a trained gate; lemur has 192 coarse units (A3-08) | parked; WB03 measures its falsifier for free |
| Lattice packing (E8, Leech) | joint coding of channels on a lattice | KV store | bounded at 0.25 bit a dimension (§2.5) | rejected |
| Channel correlation (Coupled Quantization, CommVQ) | 2 bits a channel from a learned codebook, scored by table lookups | KV store | CQ on Llama-7B PPL only (A1-C19); CommVQ +1.37 PPL at 2 bits and needs EM training (A1-C20) | parked: fit fallback only |
| Importance sampling (MagicPIG) | sample keys on the CPU by LSH | decode | 54 ms a token at 96K with the cache in host memory (A1-C16) | rejected: the cache fits on the card |
| Principal components (Palu) | store a low-rank latent of K | KV store | full reconstruction is 21 to 43 ms a token on this card (A3-11, arith) | rejected |
| Area-law tensor networks, shared bases (CompactifAI, MoBE) | factor the experts | expert bytes | both need training; MoBE's rows are the 2507 model, 78.6 → 75.8 average (A3-09, A3-10) | parked: no training compute, wrong model variant |
| Anchored blocks (Star Attention) | block-local prefill with the first block prepended | prefill | every speedup is multi-GPU against Ring Attention (A2-16) | rejected: WB11's band plus sinks is its single-card form |
| Temporal smoothness (Gorilla XOR) | XOR neighbouring values | KV store | adjacent tokens are not equal; expands (A2-10) | rejected |

---

## 4. The design: a planar cache and a near/far attention

The gearbox is a set of independent gears. This is one data structure and one reading rule, and
the levels are how coarsely the rule reads.

### 4a. The planar cache (WB04)

- Per kv head, K and V are optionally Hadamard-rotated (128-point fast Walsh-Hadamard: K and q
  rotate together so q·k is unchanged; V's rotation is undone once on the output).
- K is centred by a per-head constant vector (the gearbox's exact identity: softmax cancels q·c) and
  rounded to int8 with **one scale per channel per head**, taken from the sidecar. One scale for
  every token means every key carries the same score-noise variance, so the upward bias of
  `exp(noise)` is the same factor on every key and the normaliser removes it. A per-token K scale
  (what level 3 does today, re-rounded every chunk) does not have this property.
- V is rounded to int8 with one scale per token per head (QuantSpec's choice, A3-07 Sec 4.3.1).
- Rounding uses a fixed dither keyed by (layer, head, position, channel). The same prompt gives the
  same bytes twice.
- Each int8 value is stored as two nibbles in **two separate arrays**, high plane and low plane,
  with high + low reproducing the int8 exactly. Per 16-token page and kv head the writer also stores
  one int8 mean of K and one of V (the page table, 1/16 of a plane's rows).
- Written once, in the prefill kernel's epilogue, and never re-rounded. Today's int8 attention
  re-rounds every key in every chunk because "the centre moves every chunk" (gearbox on main).

Sizes at 121,808 (arith): f16 11.14 GiB; planar int8 5.57; one plane of K or V 1.39; page table
0.17 for K and 0.17 for V.

### 4b. Decode attention, read coarsely first

1. **Coarse pass.** Score every key from K's high plane (1.50 GB read). This gives an estimated
   weight for every key, not a bound.
2. **Near set.** The smallest set of 16-token pages holding estimated mass 1 − ε, widened by a guard
   band of 3 sigma of the coarse score noise, plus always the sinks (first page) and the last 1,024
   tokens. For these pages read K's low plane and both V planes: full int8 attention.
3. **Far field.** Nothing is dropped. At level 4 every far key contributes its coarse weight times
   its high-plane V. From level 6 a far page contributes its summed coarse weight times its mean V
   from the page table.
4. **Page ranking** (levels 7 up). The coarse pass itself is restricted to the top pages by a
   cheaper ranker. Four candidates, chosen by WB03's offline bake-off on recall per byte: the page
   mean of K, Quest's box bound, the sign plane, and a strided sample.
5. **Persistence** (level 9). The ranking is recomputed every fourth token; the recent window is
   always read.

### 4c. Prefill attention

- **Level 3:** int8 Q × stored planar K on the int8 tensor cores (no per-chunk re-rounding), P·V in
  f16 with f16 accumulate, the 2^3 range offset and the −20 flush, as the rival's kernel does
  (A1-C01). Switched on by context length, not by a flag (§5).
- **Level 6 up:** a dense local band and the sink columns, plus far blocks chosen until their
  estimated share of the row's mass reaches γ; an unchosen block contributes its estimated mass times
  its page-mean V. Hyperparameters start from FlexPrefill's: 128-key blocks, at least 1,024 keys a
  head, first and last blocks always kept (A2-15).
- The softmax `exp` matters once scores are int8: 1.14e13 exps at the loaded clock is ~6 s on the
  special-function unit, ~3 s with the paired f16 form (arith; the throughput table was unreachable,
  A2-21, so both rates are from memory). Level 6's integer `exp_q` already exists on main.

### 4d. How loss grows, level by level

| level | long-document gear added | loss class | size of the new loss, and its anchor |
|---|---|---|---|
| 1 | (built) stream decode attention, f16 tensor-core prefill | reorder | 1.17e-6 of the largest output (D-173); text equals STRICT for 16 tokens, drifts after ~40 (D-188) |
| 3 | planar int8 cache, both planes read; int8 scores in prefill above a context length | N | score noise 0.01 to 0.05 logit (gearbox arith); V to 1/254 of the row maximum |
| 4 | near/far decode, ε = 1e-3, far keys at 4 bits | N + S | 4-bit precision on at most 0.1% of the mass; S only if a key is misranked by more than the guard band |
| 5 | (gearbox) 4-bit experts, now ALL resident beside the cache | N | the gearbox's 8% weight noise, which hides levels 3 and 4 beneath it |
| 6 | far pages as one term, ε = 1e-2; prefill far blocks to γ = 0.99 | B | within-page value spread on at most 1% of the mass; at most 1% of estimated mass moved to page means |
| 7 | coarse pass on the top 25% of pages | S | a page the ranker misses is seen only through its mean |
| 8 | top 12.5% of pages; prefill γ = 0.95 | S + B | FlexPrefill's own setting (A2-15) |
| 9 | ranking reused for 4 tokens | S, stale | acceptance-style evidence only (A3-06) |
| 10 | ε = 3e-2; prefill γ = 0.90 | B | the largest that still finds the needles; defined by the rail, not by this row |

N before S before B, as the gearbox orders it. Level 2 gains nothing at long context.

---

## 5. Placement: no new levels, context-gated gears

**I propose no new levels.** The CLI contract is one switch and ten levels, and each long-document
gear has a natural place by loss class in the table above. What changes is one rule:

> **A long-document gear turns on at its level only above a context length where it has been
> measured to pay**, and the banner says so. Below that length the level computes exactly what it
> does today, so no short board row or rail record moves.

This is the gearbox's own rule ("a gear the hardware or model lacks is skipped and the CLI says so")
applied to context. It is also what the measurements ask for: int8 prompt attention was parked on
the card because it bought 2.71% at 5.3k tokens against a 3% bar (D-133). At 121,808 attention is
~60% of the first token (§1), so the same gear is worth ~15%. The crossover is a number TUNE
measures once (WB01) and the placement code reads, never a description of the prompt.

At most two long-document gears are added per level, so "level N against N−1 on a long document"
stays the A/B.

**Expected rows at 121,808 (arith, `warp_long.out`; near set ASSUMED 5% of tokens, far-block
density ASSUMED; every figure is replaced by its first measurement. `warp_long` ran at 121,700 tokens, so the
KV column of levels 3 to 9 is 0.1% low for the 121,820 the cache holds):**

| level | KV read a token | decode | first token |
|---|---|---|---|
| llama.cpp | — | 19.5 tok/s (read 121,700) | 271.2 s (read 121,700) |
| 1 (decode and first token measured) | 11.98 GB (computed: 96 KiB × 121,820 tokens held) | 20.0 tok/s | 135.7 s |
| 3 | 5.98 GB | 25 to 48 tok/s (experts 55% resident at Q8; share on the CPU unknown) | ~115 s |
| 4 | 3.14 GB | 28 to 61 | ~115 s |
| 5 | 3.14 GB | ~61 (all experts resident) | ~94 s (linear part × 0.6, ASSUMED) |
| 6 | 1.91 GB | ~70 | ~52 s (density 25%) |
| 7 to 8 | 0.97 GB | ~79 | ~42 s (density 10%) |
| 9 | 0.55 GB | ~83 | ~39 s |

The decode column converges on the short-prompt figure (90 tok/s at 11.1 ms), which is the point.
Past level 6 the long-document decode is bound by the same things as a short prompt, and further
speed there is the gearbox's work, not this document's.

---

## 6. The integrity rail for long documents

The gearbox rail cannot police these gears as it stands: its needles sit in 1k to 4k tokens of
filler, and its needle section is blind on the 30B because the model opens with reasoning and the
answer never arrives in 32 tokens (D-147). WB12 adds a LONG section. Every item below is judged
against STRICT on the same build, with `/no_think` in the user turn and enough answer tokens to
reach the answer (the WARP_EXAMPLES convention, D-197).

**The LONG set.**
- **Needles at depth, 12 prompts:** 65k and 121,808 tokens × depth 10%, 50%, 90% × {one code word,
  two facts that must both be used}. The question comes after the document. STRICT must score 12.
- **Long EXACT, 6 questions** over two redistributable documents, one correct string each, chosen so
  STRICT scores 6.
- **AGREE-long:** teacher-forced top-1 agreement over STRICT's 128-token continuation of 4 long
  documents (512 positions, resolution 0.2%), through `lemur score`.
- **PPL-long:** perplexity of the last 1,000 tokens of 2 long documents given everything before
  them. This is the oracle that sees a lost far field.
- **DEGENERATE, NARROW reading** (D-194): zero trips, and a question that loops after giving its
  answer counts as a trip.

**Thresholds.** AGREE and PPL reuse the gearbox's row for the level, so there is one ladder.

| level | needles at depth (of 12) | long EXACT (of 6) | AGREE-long ≥ | PPL-long ≤ | DEGENERATE |
|---|---|---|---|---|---|
| 1, 2 | 12 | 6 | 97%, 96% | +0.5%, +1.0% | 0 |
| 3 | 12 | 6 | 95% | +1.5% | 0 |
| 4 | 12 | 6 | 93% | +2.5% | 0 |
| 5 | 12 | 5 | 90% | +4% | 0 |
| 6 | 11 | 5 | 88% | +6% | 0 |
| 7 | 11 | 5 | 85% | +13.5% | 0 |
| 8 | 10 | 4 | 80% | +14% | 0 |
| 9 | 10 | 4 | 75% | +20% | 0 |
| 10 | 9 | 4 | 70% | +30% | 0 |

These are design choices, as the gearbox's were. The first LONG run at level 1 calibrates them and
they are frozen before level 3's long gears are built. Level 7's PPL bar is the user's ruling from its
own measurement at a 15 GiB expert budget (judged +12.78% to +12.96%), the widest step between any two
levels.

**Attribution.** A decode gear is judged on a cache saved from a STRICT prefill (WB02), so a
failure belongs to the decode gear and not to the prefill gears of the same level. A prefill gear
is judged with STRICT decode. The level ships only on the combined run.

**Cost.** A STRICT reference at 121,808 costs ~500 s of prefill. References are computed once per
build and stored with their hashes; with WB02 the reference cache is loaded, not recomputed.

**Each gear also carries a check aimed at its own hazard**, with a threshold, listed in its lane
item. They share one mechanism: an audit mode that, for a sample of (layer, head, step),
recomputes the full int8 attention beside the gear's and reports the difference.

---

## 7. Lane items

Owner lanes: LONG (memory movement, long context, uploads), QUANTIZER (CPU math, quantisation,
sense rails), LM_RUNTIME (CLI and card kernels), TUNE (scheduling, offload, timing). Gains are for
the 30B at 121,808 on the 3090 unless said. Items with no user-facing feature say so and are
declared as unblocking, with what they unblock.

### WB01 · Time the levels that are already built on the long rows
- **owner:** TUNE
- **operation:** none built. Levels 1 to 10 as on main, at 65,486 and 121,808 tokens: first token,
  decode tok/s, expert choices on the CPU, 4-bit experts held. The same with `--warp-int8-attn`.
  Then the context length at which int8 attention clears the 3% bar.
- **FEATURE:** none new. Unblocking: it prices WB04, WB05 and WB10 before they are built.
- **STORY:** a person choosing a warp level for a long document can read what each level does to
  the wait and to the reading speed, from the board.
- **VALUE:** possibly a board lead today. At level 5, 68% of the 4-bit experts fit beside the f16
  cache (arith) against 36% at Q8, and nobody has timed it.
- **expected gain:** UNVERIFIED. Bounds: decode between 20.0 (level 1, measured) and ~32 tok/s
  (19.7 ms attention + 11.1 ms rest, if residency were complete). `--warp-int8-attn`: 135.7 → ~115 s
  if the int8 score kernel is 2x the f16 one on the QK half (ASSUMED).
- **falsifier:** every level from 5 up decodes within 10% of level 1 at 121,808. Then expert room
  is not what binds the rest of the token, and WB05's gain is wrong.
- **proof required:** A/B/A/B at 121,808, 64 tokens, `--no-speculate`, text recorded, the rail
  verdict of each level beside its row. A published row carries a like-for-like opponent (llama.cpp
  with 4-bit weights and its quantised cache types) under the standing re-race ruling.

### WB02 · Save and load a document's cache
- **owner:** LONG
- **operation:** write the KV cache of a finished prefill to a file and load it into a later run of
  the same model, build and level. Exact: the loaded run computes what the saving run would have.
- **FEATURE:** a document that has been read once does not have to be read again.
- **STORY:** a person asks a second question about a 121,808-token document and gets the first
  word after a file load instead of after 136 to 500 seconds.
- **VALUE:** the largest long-document wait disappears for every question after the first. Not a
  board row: the board's rows are cold.
- **expected gain:** second question, first token: 11.14 GiB from disk plus one upload. The 30B's
  cold start reads ~22 GiB before its first token in about 5 s (D-169), so ~3 s plus ~1 s on the
  link (arith), against 135.7 s (warp 1) or 502.6 s (STRICT).
- **falsifier:** a loaded run's first 64 tokens differ from the saving run's on any of the long
  documents. Then it is not exact and does not ship as STRICT-safe.
- **proof required:** story test born red: save, exit, load, same text. It is also the apparatus
  WB03 and WB12 stand on, which is why it is second.

### WB03 · The attention census at 121,808 (offline, on the CPU)
- **owner:** TUNE, with QUANTIZER for the arithmetic
- **operation:** from one saved STRICT cache (WB02) and the q vectors of 256 decode steps and 2,048
  sampled prefill rows per layer, compute on the server CPU: (a) pages needed for mass 1 − 1e-3,
  1 − 1e-2 and 1 − 3e-2, per layer and head; (b) coarse score noise from the high plane, rotated and
  not, dithered and not; (c) recall per byte of the four page rankers; (d) overlap of the near set
  between consecutive tokens and between layers; (e) far-field error of the page-mean term; (f)
  far-block density at γ = 0.99, 0.95, 0.90 for prefill rows; (g) mass beyond sinks and window per
  kv head; (h) spread of K's per-channel scale along the document.
- **FEATURE:** none. Unblocking: one dump prices or kills WB04's two sub-gears and WB06 to WB11.
- **STORY:** none for a user. For the lanes: each later item starts from a measured number on this
  model instead of a paper's number on another.
- **VALUE:** no kernel is written for a gear this census kills.
- **expected gain:** 0 s. It replaces the two ASSUMED inputs of §5 (near set 5%, density 10 to 25%).
- **falsifier (of the whole design):** the near set for mass 1 − 1e-2 exceeds 25% of pages in most
  layers. Ordinary softmax flattens with length (A1-C06), and nobody has measured this model past
  its native 32,768. Then WB06 to WB09 yield under 2x on attention and stop at WB04 + WB05.
- **proof required:** the tables, committed with the document hash and the script. No GPU.

### WB04 · The planar int8 cache, written once
- **owner:** QUANTIZER (format, quantiser, CPU reference, sidecar scales) with LM_RUNTIME (the
  prefill epilogue that writes it, the stream kernel that reads it)
- **operation:** §4a. Level 3, above the context length WB01 finds. Both planes are read, so the
  arithmetic is int8 KV, the gearbox's W-L3b; what is new is the plane-separable layout, the
  per-channel K scale, the single write, and the page table.
- **FEATURE:** at warp 3 and up, a long document's cache takes half the card memory.
- **STORY:** a person reading a 121,808-token document at warp 3 gets each word sooner, because
  more of the model fits on the card next to the document.
- **VALUE:** expert room at 121,808 goes from 10.36 to 15.84 GiB (arith); attention bytes halve.
- **expected gain:** attention 19.7 → 9.9 ms a token (arith at 603 GB/s). Decode 25 to 48 tok/s
  depending on how many expert choices still fall to the CPU (55% of Q8 experts fit; the share of
  choices is UNVERIFIED). Prefill: removes the per-chunk re-rounding of every cached key.
- **integrity hazard and check:** (1) a clipped outlier channel late in the document: clip rate
  ≤ 1e-4 of values, reported per run. (2) score-noise bias if scales differ along the document:
  per-channel scale spread ≤ 1.25x across 4,096-token segments in WB03(h), else the static sidecar
  scale is refused for that model. (3) determinism: two runs, byte-identical cache and text.
  (4) high + low equals the int8 value, checked bit for bit at load.
- **falsifier:** needles at depth under 12 of 12 at level 3. Sub-gears: rotation is dropped unless
  WB03(b) shows ≥ 1.5x lower coarse score noise; dither is dropped unless it at least halves the
  mean error of the attention OUTPUT against round-to-nearest (A3-13's own kill line).
- **proof required:** unit bound on the attention output against the f16 cache on fixed inputs;
  LONG rail row 3; the stream kernel's GB/s on int8 planes (if under 450 GB/s the unpack binds and
  the rate assumption of §1 is wrong).

### WB05 · Resident long-document mode
- **owner:** TUNE (the budget and the placement) with LM_RUNTIME (the banner)
- **operation:** the expert budget reads the cache format. At level 5 and up with the planar cache,
  all 15.20 GiB of 4-bit experts are admitted beside 5.57 GiB of cache when the ledger shows at
  least 512 MiB of margin; otherwise the low plane is not kept (fallback, level 8 loss) and the
  banner says which. With no expert on the CPU, no decode layer needs the host.
- **FEATURE:** at warp 5 and up, a 121,808-token document and the whole model sit on one 24 GiB card.
- **STORY:** a person gets answers from a 120k document at about the speed of a short chat.
- **VALUE:** the ~30 ms of the long decode token that is not attention falls toward the 11 ms a
  short prompt pays.
- **expected gain:** rest 30 → ~11 ms (measured anchors: 50.0 − 19.7 today; 11.12 ms resident, G12).
  With WB04: 21.0 ms a token, 48 tok/s; with WB06: 16.3 ms, 61 tok/s (arith; rival 19.5).
- **integrity hazard and check:** running out of card memory mid-prefill. It must refuse before the
  run with the length that fits, never crash (the edge rule of D-137): no false refusal more than
  2% below the real edge.
- **falsifier:** peak VRAM at 121,808 with all 4-bit experts and the planar cache exceeds the card
  at chunk sizes 512, 1,312 and one more; or the decode rest at 121,808 stays above 15 ms with zero
  CPU expert choices. The second means something other than experts holds the 10 unexplained ms.
- **proof required:** the VRAM ledger at three chunk sizes; an nsys trace of one decode token at
  121,808 showing zero host cuts; the board row A/B/A/B.

### WB06 · Near/far decode attention (refine on demand)
- **owner:** LM_RUNTIME
- **operation:** §4b steps 1 to 3 at level 4: coarse scores from K's high plane for every key; the
  low planes only for the near set (mass 1 − 1e-3 with a 3-sigma guard band, sinks, last 1,024
  tokens); far keys contribute at 4 bits.
- **FEATURE:** at warp 4 and up, decode reads the fine half of the cache only where the model is
  looking.
- **STORY:** a person gets each word of an answer from a long document in about three quarters of
  the time warp 3 takes, and every token of the document still contributes.
- **VALUE:** KV read 5.98 → 3.14 GB a token; no token is dropped, so needles stay visible.
- **expected gain:** attention 9.9 → 5.2 ms (arith, near set ASSUMED 5%). Decode 61 tok/s resident.
- **integrity hazard and check:** a key whose coarse score is wrong by more than the guard band is
  read at 4 bits when it mattered. Audit: on sampled (layer, head, step) the true int8 mass of the
  near set must be ≥ 1 − eps (the level's own, printed beside the count) in 99.9% of samples, and the output within 2e-2 of the largest
  component of the full int8 output.
- **falsifier:** WB03(a) puts the near set for 1 − 1e-3 above 50% of pages (then the read is not
  smaller than level 3's), or needles at depth under 12 of 12.
- **proof required:** the audit figures; LONG rail row 4 on a saved STRICT cache; GB read a token
  from a counter, against 3.14.

### WB07 · Far pages as one term
- **owner:** LM_RUNTIME, with QUANTIZER for the page table
- **operation:** §4b step 3 at level 6: a far page contributes (sum of its coarse weights) × (its
  mean V), read from the page table; ε = 1e-2. V's planes are read for the near set only.
- **FEATURE:** at warp 6 and up, the far part of a long document is read as page summaries.
- **STORY:** a person at warp 6 gets about 70 words a second from a 120k document instead of 20.
- **VALUE:** KV read 3.14 → 1.91 GB a token, and the far field is summarised, never cut.
- **expected gain:** attention 5.2 → 3.2 ms; 14.3 ms a token, 70 tok/s (arith). Paper anchor: 2.4x
  attention at batch 1 on an A6000 at 90% sparsity (A1-C17 Table 6).
- **integrity hazard and check:** a far page holding one distinct value among fifteen ordinary ones
  is smoothed. Audit: far-field relative error against per-key far values ≤ 2% median and ≤ 10% at
  the 99th percentile of the output norm. Needles at depth ≥ 11.
- **falsifier:** WB03(e) shows the page-mean term's error above 5% of the output for the top far
  pages (A1-C17's own kill line).
- **proof required:** the audit; LONG rail row 6, with PPL-long reported separately since it is the
  oracle that sees a lost far field.

### WB08 · Page ranking before the coarse pass
- **owner:** LM_RUNTIME (kernel) with TUNE (the budget per level)
- **operation:** §4b step 4: rank pages with the ranker WB03(c) selects, then run the coarse pass
  on the top 25% (level 7) or 12.5% (level 8); unranked pages go straight to the page-mean term.
  The first two layers stay dense (Quest and TriForce both exempt them, A1-C12, A3-06).
- **FEATURE:** at warp 7 and up, decode looks at a page index before it opens the pages.
- **STORY:** a person at warp 7 or 8 reads a long document's answers at nearly the speed of a short
  prompt at the same level.
- **VALUE:** KV read 1.91 → 0.97 GB a token.
- **expected gain:** attention 3.2 → 1.6 ms; 12.7 ms a token, 79 tok/s (arith).
- **integrity hazard and check:** a page the ranker misses is seen only as its mean; a needle in
  such a page is lost. Audit: recall of the true near set by the ranked pages ≥ 99% at level 7 and
  ≥ 97% at level 8. Needles at depth ≥ 11 and ≥ 10.
- **falsifier:** no ranker in WB03(c) reaches 97% recall at 25% of pages. Quest's own figure at 96K
  is 74.9 against 83.0 full (A1-C16 Table 3), so this is a live risk.
- **proof required:** the recall figures on this model; LONG rail rows 7 and 8.

### WB09 · Reuse the ranking across tokens
- **owner:** TUNE
- **operation:** §4b step 5 at level 9: recompute the page ranking every fourth token and when the
  coarse mass captured by the reused set falls below 1 − 3e-2; always read the recent window.
- **FEATURE:** at warp 9 and up, decode does not re-rank the document for every word.
- **STORY:** none a person can tell apart from WB08 by eye; it is the last ~0.7 ms of attention.
- **VALUE:** small. It is listed so its place and its falsifier are on record.
- **expected gain:** attention 1.6 → 0.9 ms; 83 tok/s (arith).
- **integrity hazard and check:** a stale set when the answer turns to another part of the
  document. The captured-mass trigger is the check; needles with two facts in different places must
  stay ≥ 10 of 12.
- **falsifier:** WB03(d) shows under 80% overlap of the near set between consecutive tokens.
- **proof required:** the trigger rate per token on the long EXACT questions; LONG rail row 9. If
  the gain is under 3% of the token it is dropped: loss with nothing bought.

### WB10 · int8 scores in the long prefill, from the stored planes
- **owner:** LM_RUNTIME
- **operation:** §4c level 3: above the context length from WB01, prompt attention scores are int8
  Q × stored planar K on the int8 tensor cores; P·V stays f16 with f16 accumulate, the 2^3 offset
  and the −20 flush. If WB13 shows the special-function unit binding, the `exp` moves to the paired
  f16 form or to a degree-4 polynomial on the FMA units for part of each row (A2-22 Sec 3.1.3).
- **FEATURE:** at warp 3 and up, a long document is read faster without a flag.
- **STORY:** a person waits ~115 s instead of ~136 s for the first word on a 121,808-token document.
- **VALUE:** the first-token lead over llama.cpp goes from 2.0x to ~2.4x.
- **expected gain:** QK is half the attention FLOP and int8 is twice the f16 peak (A1-C07 Table 9):
  81.3 → 61.0 s of attention, 135.7 → ~115 s (arith, same kernel efficiency ASSUMED).
- **integrity hazard and check:** f16 accumulate of P·V over 121,808 keys can overflow or lose low
  bits without the offset (A1-C01). Check: each row's sum of P within 1e-3 of 1, and no inf or NaN
  in any attention output, counted per run. Needles at depth 12 of 12.
- **falsifier:** the int8 score kernel under 1.5x the f16 kernel on the QK half at 121,808 keys
  (the gearbox's stage rule), or first token improving under 3%.
- **proof required:** nsys split of one late chunk; LONG rail row 3 with STRICT decode.

### WB11 · Near/far prefill attention
- **owner:** LM_RUNTIME (kernel) with TUNE (the density per level)
- **operation:** §4c: dense local band and sink columns; far blocks chosen to estimated mass γ
  (0.99 at level 6, 0.95 at level 8, 0.90 at level 10) by the selector WB03(f) picks; unchosen
  blocks contribute through page means. First two layers dense.
- **FEATURE:** at warp 6 and up, lemur reads a long document without comparing every word with
  every other word.
- **STORY:** a person waits under a minute for the first word on a 121,808-token document, against
  four and a half minutes with llama.cpp.
- **VALUE:** the largest remaining first-token factor; the row becomes bound by the linear part.
- **expected gain:** attention × (d + 0.06): 61.0 → 18.9 s at d = 25%, → 9.8 s at d = 10% (arith;
  d ASSUMED). Paper anchors: density ~7% at 128k (A2-13 Table 5); "up to 13.5x" at 256K (A2-13).
- **integrity hazard and check:** a dropped block held the needle. Paper size of the risk: RULER at
  128k 72.31 against 76.89 (A2-13), 79.09 against 78.13 (A2-15), and MInference 54.12 (A2-13).
  Audit: true mass kept ≥ γ − 0.02 on sampled rows. Needles at depth ≥ 11, 10, 9 at levels 6, 8, 10.
- **falsifier:** WB03(f) shows density above 35% at γ = 0.95 (A2-15's kill line: under 3x), or the
  cache it writes fails the DECODE rail at the same level with STRICT-quality decode gears off.
- **proof required:** density measured on this model; LONG rail rows 6, 8, 10; first token A/B.

### WB12 · The LONG section of the sense rail
- **owner:** QUANTIZER
- **operation:** §6: the 12 needles at depth, 6 long EXACT questions, AGREE-long, PPL-long,
  DEGENERATE under the NARROW reading, `/no_think`, stored STRICT references, and the audit mode
  the gears report through.
- **FEATURE:** none for a user of `run`. Insurance: it prevents a named loss.
- **STORY:** a person who turns on a warp level for a long document is not handed an answer that
  missed the one fact they asked about.
- **VALUE:** no long-document gear above level 1 ships without it; today's needle section cannot
  see the 30B at all (D-147).
- **expected gain:** 0 s.
- **falsifier:** STRICT scores under 12 of 12 or 6 of 6 on the set. Then the set is wrong, not the
  gear, and it is rebuilt before any level is judged on it.
- **proof required:** the set and its hashes committed; STRICT's scores; level 1's first LONG run,
  which calibrates the table of §6 before it is frozen.

### WB13 · What the card's small pipes can do at the loaded clock
- **owner:** TUNE
- **operation:** one microbenchmark set on the 3090 at its loaded clock: `ex2.approx` f32 and
  paired f16, `popc`, `dp4a`, the int4 and b1 `mma` shapes, and the stream kernel on int8 and
  nibble planes. It also confirms the PTX shapes compile for sm_86 (A2-20 reached the section
  numbers only).
- **FEATURE:** none. Unblocking: it prices WB10's `exp` choice and tells WB08 whether a sign-plane
  ranker is worth a kernel.
- **STORY:** none for a user.
- **VALUE:** two rates this design quotes from memory (16 special-function ops per SM per clock;
  b1 at 5.9x int8) become measurements.
- **expected gain:** 0 s.
- **falsifier:** the special-function unit under 50% busy in the int8 attention kernel (A2-22's
  kill line): then no `exp` work is needed and that part of WB10 is deleted.
- **proof required:** the table, with the SM clock logged beside each figure.

**Order.** WB01, WB12 and WB13 can start at once and need no new kernel. WB02 → WB03 decide what is
built. WB04 → WB05 is the decode spine and is not gated by the census. WB10 follows WB04 (it reads
the stored planes). WB06 → WB07 → WB08 → WB09 and WB11 each wait on their census line.

**Top five by expected effect on the long rows:** WB05 with WB04 (decode 20 → ~48 tok/s), WB06
(→ ~61), WB11 (first token → ~40 to 50 s), WB07 (→ ~70 tok/s), WB01 (may move a board row with no
build).

---

## 8. Parked and rejected, with the measurement that would revive each

| idea | status | reason | revive if |
|---|---|---|---|
| Self-speculation at warp (QuantSpec, MagicDec, TriForce) | not a WARP item | §2.4: the draft is a higher level; verifying pays the rest twice | it is the STRICT design's item; nothing to revive here |
| 4-bit-only cache | fallback inside WB05 | §2.1 and §2.2: fits without it; buys no speed once reads are selective. QuantSpec's 4-bit drafts are ~90% accepted, i.e. ~10% of tokens differ (A3-07) | the VRAM ledger fails at 121,808 |
| Head specialisation (DuoAttention) | parked | needs a trained gate; 192 coarse units | WB03(g) shows ≥ 25% of kv-head units with under 1e-2 of their mass beyond sinks and window |
| 2 bits a channel by learned codebook (CQ, CommVQ) | parked | calibration or training per model; PPL-only evidence | a context past ~250k tokens is asked for, where even int8 does not fit |
| Sign-plane ranking on b1 tensor cores | candidate in WB03 | random signs are weak at 128 bits (A1-C13 Table 8) | WB03(c) ranks it first per byte and WB13 shows b1 ≥ 4x int8 |
| MoBE, CompactifAI | parked | training; MoBE's rows are another model variant | converted weights for this exact model exist |
| Star Attention, MagicPIG, Palu, Gorilla, lattices | rejected | §3 | — |
| int4 scores in prefill | not carded | the `exp` pipe is already the same size as the int4 floor (`scope-warp.md` §1b); the built W4A4 kernel measured 1.27 to 1.49x, not 2x (gearbox G23 on main) | WB13 shows the `exp` under 20% of an int8 attention tile |

---

## 9. Invariant ledger: additions

The brief's INV-1 to INV-10 stand. `scope-strict.md` and `scope-warp.md` both continue from INV-11 with
different meanings, so these are numbered W1 up to avoid a third collision.

| id | assumed, never probed | probe | item |
|---|---|---|---|
| W1 | expert room, not attention, is the ~30 ms rest of the long decode token | levels 5+ timed at 121,808 as built | WB01 |
| W2 | the stream kernel keeps ~603 GB/s when it unpacks int8 or nibbles | GB/s on planes | WB04, WB13 |
| W3 | prefill workspace at 121,808 fits in 0.64 GiB beside all 4-bit experts and an int8 cache | VRAM ledger at three chunk sizes | WB05 |
| W4 | this model's attention at 121,808 is concentrated: a 5% near set holds 1 − 1e-3 of the mass. Ordinary softmax flattens with length (A1-C06), and 121,808 is past the native 32,768 on YaRN | census (a) | WB03 |
| W5 | a per-channel K scale holds along a whole document, so score noise is equal on every key | census (h) | WB04 |
| W6 | Hadamard rotation lowers 4-bit score noise on this model's K | census (b) | WB04 |
| W7 | 16-token pages are homogeneous enough for a mean to stand in for them | census (e) | WB07 |
| W8 | the near set moves slowly from token to token | census (d) | WB09 |
| W9 | the special-function unit runs 16 ops per SM per clock on sm_86 (two cards quote it from memory; the table was unreachable) | microbench | WB13 |
| W10 | the warp-1 attention kernel is near its peak (72 TFLOP/s from a two-point fit of single runs) | nsys split at 65k and 121,808 | WB01 |
| W11 | the rail's STRICT answers exist at 121,808 without reasoning text hiding them | STRICT on the LONG set | WB12 |
| W12 | the linear 54 s of the warp-1 first token is mostly CPU experts and host idle, which residency removes (STRICT at 65k: 22.0 s expert matmuls, 11.8 s idle, 10.8 s dense, 2.3 s link, D-148) | nsys split at warp 1 and at level 5 | WB01 |
| W13 | the rival's long rows would not change with its own quantised cache types | one llama.cpp run per published WARP row | WB01 |

---

## 10. What would change this document (cheapest first)

1. WB01's three timings. If level 5 already decodes well above 20 tok/s at 121,808, WB05 shrinks to
   the budget rule; if it does not, W1 is false and the decode spine is re-planned around the 10
   unexplained ms.
2. The census line (a). A flat attention at 121,808 ends the design at WB04 + WB05 + WB10.
3. The VRAM ledger. A failed margin swaps the plan to the 4-bit-only fallback at level 8 loss.
4. The stream kernel's rate on planes. Under 450 GB/s, every decode figure in §5 scales down.
5. Any TUNE probe result for INV-1, INV-9 or INV-10: none had landed when this was written.
