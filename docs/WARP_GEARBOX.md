# WARP GEARBOX — the STRICT track, ten lossy levels, and the rail that polices them

Built on the warp-research census, STRICT digest, WARP digest and scout cards in the materials
directory (`warp-research/`), and on lemur's own server measurements there (`prompt-split-3090.txt`,
`split2-table.txt`, `rowsprobe-hist.txt`, `cpuexp-price.txt`, `bw-warm-3090.txt`,
`preload-ab-summary.txt`). `waterfill.txt` is the output of `warp-research/gearbox/tools/waterfill.py`.

Conventions. **measured** = a figure in lemur's commits or materials. **arith** = my arithmetic from
measured figures. **ASSUMED** = a rate borrowed from another kernel; every such number is a design
estimate and carries a falsifier. **UNVERIFIED** = not traced to a source. All 30B seconds are
*prompt side, from ready* unless marked; the board's TTFT rows are 2.73–2.75 s (240), 4.26–4.34 s
(1008), 7.69 s (3840) against llama.cpp 1.55 / 2.96 / 8.01.

---

## 0. Five facts that reshape the two digests

1. **The 3090's PCIe link is gen 4 at width 8 of 16, and the copy already runs at 79% of it.**
   `bw-warm-3090.txt`: "link (gen cur/max, width cur/max): 1, NVIDIA GeForce RTX 3090, 4, 4, 8, 16",
   pinned 12.52 GB/s. Gen 4 x8 carries 8 x 16 GT/s x 128/130 / 8 = 15.75 GB/s. The STRICT digest's
   "first measurement" is therefore already answered: **there is no 22 GB/s to find; 11.6–12.5 GB/s
   is the floor on this board.** Every remaining 30B prompt second comes from moving FEWER BYTES,
   not from moving them faster. (A slot change to x16 would double it; that is hardware, the user's.)
2. **Residency is a clock shift, not a saving, on the from-launch clock.** `preload-ab-summary.txt`:
   preloading every counted expert took the prompt side from 2.16 to 1.25 s and the load from 2.62
   to 3.73 s; first token "wash". So the WARP digest's #1 ("4-bit resident, −1.44 s") is true from
   ready and near zero from launch. What survives on both clocks: fewer bytes per expert (4-bit:
   x0.529), fewer experts moved (CPU split, rerouting), and overlap.
3. **A prompt does not touch all experts.** `split2-table.txt`: "experts used/layer 92.9" at 949
   tokens (4,460 of 6,144), 86.7 at 236 (4,160). And the tail is long and light
   (`rowsprobe-hist.txt`): at 949 tokens the experts chosen by <= 31 rows are **47.9% of the copies
   and 5.7% of the expert-rows**; at 236 tokens, <= 16 rows are 58.8% of copies and 16.9% of rows.
   The copy bill is dominated by experts that do almost no work.
4. **The "unexplained residue" of the WARP digest is the host repack.** At 949 tokens the card
   window is H2D 1,880 ms + idle 1,731 ms + GPU compute 1,013 ms (`prompt-split-3090.txt`), and the
   idle is `split_q8_0` (2,251 ms of host, `split2-table.txt`). Nothing is unexplained.
5. **Elementwise kernels cost a pass, not a function.** The 0.6B card prompt spends norm 0.973 ms
   and swiglu 0.574 ms of 10.51 (census §4a) on 57 + 28 launches over buffers of 2–6.5 MB. A cheaper
   `exp` or `rsqrt` cannot move that; removing the pass (epilogue fusion) can. The same holds for the
   CPU softmax exp (<2% of a prompt). **Bit-trick functions only pay inside a kernel whose other
   costs have already been removed** — which is exactly what the int8 attention kernel of levels 3–9
   does, and is why Schraudolph-class exp appears there and nowhere else.

---

## 1. What each operation's numbers actually need

| operation | what the consumer needs | cheapest computation that still does it | where it lands |
|---|---|---|---|
| expert weights reaching the card | the GGUF bytes (STRICT); any unbiased 4–8 bit code (WARP) | do not move an expert that runs <= ~20 rows: its 5.01 MB costs 0.42 ms on the link and its matmul costs less on the CPU. Move the rest once, in the card's layout | S03, W-L2c, W-L5a |
| expert GEMM | int8 x int8 exact int32 over K, one scale per weight row and per token; f32 only for the router | int8 tensor cores, one launch a layer; int4 x int4 only after a Hadamard turns activation outliers into noise | S04, W-L1b, L10 |
| router | exact top-8 by logit, weights to ~1e-3 | selection on the 128 logits (no exp), softmax over the 8 survivors, on the card, no host round trip | S10 / W-L1c |
| prompt, last layer | K and V for every row; everything after attention for the LAST row only | q for one row, attention for one query, o/FFN/experts for one row | S05 (exact) |
| attention scores | softmax is invariant to a per-query constant, so K can be centred for free; weights are needed to the accuracy of the score noise | f16 K today (2^-11); int8 Q x centred int8 K gives ~1–5% weight noise, after which a 0.3% exp is free | W-L3a, W-L6a |
| softmax exp | relative error below the score noise; the normaliser removes any common factor | with int32 scores and one K scale per head, `2^(n*M)` is a fixed-point multiply, a shift into the exponent field and a 2-term mantissa correction — no float conversion, no MUFU | W-L6a |
| attention x V | P in [0,1], V to ~8 bits | u8 P x i8 V is `vpdpbusd`'s native signedness (32 MAC an instruction against 8 for FMA) and `mma` s32.u8.s8 on the card; truncating small P is a BIAS, so P is rounded with a fixed ordered dither, which keeps the sum unbiased and the run repeatable | W-L9a |
| RMSNorm, SwiGLU, rounding | one scale per row to ~1e-3 (the output is rounded to 1/254 of amax next) | no separate pass: compute them in the epilogue of the GEMM that produced the tile; a static clip scale removes the amax pass that blocks fusion | S06 (exact, swiglu), W-L4c |
| head (decode) | the argmax, not the logits | a 2–4 bit sketch of the head read first, exact rescoring of every row within 6 sigma of the sketch's maximum | W-L2d |
| decode matvecs | bytes; the kernels are bandwidth-bound | fewer bytes (4-bit), fewer experts (k), no misses (everything resident) | W-L5a, W-L8a |
| 30B decode step | nothing on the host | route on the card, capture the step as a graph | S10 / W-L1c |

---

## 2. THE STRICT TRACK — exact speedups, ranked by seconds

Text stays token-identical; the witness is `tools/wide_text.py` "0 of 29 prompts differ" plus the
existing bit tests. K-numbers are the STRICT digest's cards; **S03, S05, S06 are new in this
document.** Model: prompt side = max(link time, card compute) + host residue.

| # | item | targets (census op) | 30B 240 | 30B 1008 | 30B 3840 | 0.6B GPU 528 | 0.6B CPU 528 | effort |
|---|---|---|---|---|---|---|---|---|
| S01 | K1 pinned pre-split expert arena | #1 repack | −1.1 s | −1.6 s | −2.4 s | — | — | M |
| S02 | K2 copy stream + per-expert events (de29a0f, unmeasured) | #1 ∥ #2 | −0.38 s | −0.82 s | −1.9 s | — | — | S–M |
| S03 | **water-filled CPU / link split** (replaces K3's fixed <= 4 rows) | #1, #3 | **−0.89 s** | **−0.81 s** | est. −1.3 s | — | — | M |
| S04 | K4 grouped expert GEMM, one launch a layer | #2 | hidden | −0.1 s (card-bound after S03) | −1.3…−1.6 s | — | — | M |
| S05 | **last-layer trim**: after K/V, the last layer runs one row | all prompt ops | −0.03 s | −0.08 s | −0.2 s | **−0.32 ms** (gap 0.17) | **−10.5 ms** (gap 34) | S–M |
| S06 | **SwiGLU in the gate+up GEMM epilogue** | #9 | — | small | small | −0.2…−0.38 ms | — | M |
| S07 | K6 next-layer prefetch | #1 | −0.06 s | −0.19 s | — | — | — | M |
| S08 | K5 parallel exact route | #4 | −0.04 s | −0.12 s | −0.4 s | — | — | S |
| S09 | K8 exact int→float + K9 RoPE table | #8 | — | — | — | 0…−1.0 ms, −0.1 ms | — | S |
| S10 | K7 route on the card → 30B decode graph | #4 decode | decode: −3…−7% a token (arith, UNVERIFIED) | | | | | M |
| S11 | K11 greedy speculation, the 0.6B drafting **at any warp level** | decode loop | decode: 1.5–1.9x class (MoE-Spec Table 1, EAGLE-3 on this model); a lossy drafter costs acceptance, never text | | | | | M |
| S12 | K10 exact AVX2 SiLU, K12 cached norm weights | #9 CPU | — | — | — | — | −3 ms, <1 ms | S |
| S13 | int8 mma kernel session (the GEMMs run at 26% of int8 peak) | #8 | — | — | — | up to −3 ms | — | L |
| S14 | VNNI tile session (no sourced technique) | #5 | — | — | — | — | the last ~20 ms | L |

### S03 — water-filled CPU / link split (exact)
K3 sends experts chosen by <= 4 rows to the CPU. The right threshold is not 4: it is wherever the
CPU's finishing time meets the link's. `tools/waterfill.py` prices every threshold from lemur's own
figures — copy 0.4216 ms an expert (1,880.4 ms / 4,460), card-order CPU 0.119 / 0.166 / 0.287 /
0.488 / 1.000 ms at 1 / 2 / 4 / 8 / 16 rows (`cpuexp-price.txt`, cd56ed3), run over the measured
histogram:

| prompt | all on the link | K3 (<= 4 rows) | water-filled, card order (exact) | threshold |
|---|---|---|---|---|
| 236 tokens | 1,754 ms | 1,268 ms | **860 ms** (CPU 719 ms alongside) | <= 12 rows |
| 949 tokens | 1,880 ms | 1,509 ms | **1,072 ms** (CPU 969 ms alongside) | <= 24 rows |

Exact because `quant::matmul_card_order` is a bit copy of the kernel the card runs below GEMM_MIN;
above GEMM_MIN = 32 rows the card switches kernels, so the exact split is capped at 31 rows (it never
wants more: the optimum is 12–24). The threshold is computed per chunk from the routed histogram and
the two measured prices, not fixed. Depends on S01 (the CPU is busy repacking until the arena
exists). Caveat: the CPU price was measured with the pool to itself; under a 12 GB/s DMA stream the
memory bus is shared (66 GB/s ceiling on the desktop).
**Falsifier:** at 949 tokens, on top of S01+S02, the prompt side must fall >= 0.5 s against K3's
fixed rule; if the CPU phase appears on the critical path the bus is contended and the threshold
must be re-priced under load.

### S05 — last-layer trim (exact)
A prefill's only outputs are the KV cache and the last row's logits. In the LAST layer, K and V need
every row's k and v projections; q, attention, o_proj, the FFN or experts, and the final add+norm
are consumed by nothing except the last row of the last chunk. `Gpu::prefill` runs the whole layer
for all rows and then copies row b−1 (`gpu.rs` ~2948–2956; no last-layer branch found by grep in
`qwen3.rs` either — confirm before building).
- 0.6B: the last layer keeps k+v = 2.10 M of 15.73 M MAC a token, so 86.7% of 1/28 of the matmuls
  and 1/28 of attention go: 3.1% of the prompt. 10.51 ms x 3.1% = **−0.32 ms** on the card (the gap
  to vLLM is 0.17 ms); 347 ms x 3.1% = **−10.7 ms** on the CPU.
- 30B: the last layer's ~93 expert copies become 8: 1/48 of H2D (−39 ms at 949) and of expert GEMM
  (−16 ms), plus its share of the repack idle today.
Exact if the one row runs through the same chunk kernels (same tile code, same rounding), not
through decode's path: "a tile's bits do not depend on which launch it was in" (lemur's tile
comment, via the STRICT digest). Side effect to accept or handle: the expert cache learns 8 experts
instead of ~93 for the last layer, which changes what decode finds resident, never a value.
**Falsifier:** `wide_text` 0 of 29, and the 528-token card window must fall >= 0.2 ms.

### S06 — SwiGLU fused into the gate+up epilogue (exact)
`q8_mma_gemm3` already produces gate and up in one launch; both tiles are in registers when
`swiglu_q8` later re-reads them. Computing `a/(1+expf(-a))*u` in the epilogue with the same
expression writes one f32 instead of two and removes 28 launches and 8 B of the 17 B an element the
two kernels move (45.4 M elements x 8 B = 363 MB = 0.39 ms at 936 GB/s: the upper bound; the
buffers are 6.5 MB, near the 3090's L2, so part of today's 0.574 ms is launch latency instead —
UNVERIFIED which). The int8 rounding needs the row amax, so it stays a second small pass.
**Falsifier:** nsys at 528 tokens: gate+up GEMM plus swiglu must fall >= 0.15 ms; SASS must show
the same `expf` call and divide.

### What the STRICT stack buys (arith; model max(link, card) + host)
- **30B 240 row:** 860 ms link (S03) against 434 ms of card compute, + ~0.1 s host = **~0.96 s**
  (today 2.73; llama.cpp 1.55).
- **30B 1008 row:** link 1,072 ms against card 1,013 ms (f32), + 0.15 s = **~1.2 s** (today 4.26;
  llama.cpp 2.96). Link and card are now level, so S04 and S07 start to matter here too.
- **30B 3840 row:** card 4,043 ms → ~2.6 s with S04; link 3,545 ms → est. 2.2 s with S03 (no
  histogram at this length: UNVERIFIED) = **~3.1 s** (today 7.69; llama.cpp 8.01).
- **0.6B GPU 528:** 10.51 − 0.32 (S05) − 0.2…0.38 (S06) = **~9.8–10.0 ms** against vLLM 10.34,
  before S09.
- **0.6B CPU 528:** 347 − 10.7 − 3 − 1 = **~332 ms** against OpenVINO 313. STRICT still loses this
  row by ~19 ms without S14; WARP level 1 closes it.

### Promotion rule
**A rounding gear that keeps the text goes into the default, not behind warp.** Any level-1
ROUNDING gear below (f16 attention, fast intrinsics, FMA, CPU-native order, card routing with
`__expf`) that leaves `wide_text` at 0 of 29 changed on a model and placement turns on by default
there, with no flag. Where it changes text, it stays a level-1 warp gear. Bit-equal internals are
not the bar; identical text is.

---

## 3. THE WARP GEARBOX — levels 1..10

Rules of the box:
- **Cumulative.** Level N is level N−1 plus the gears listed. Each level adds at most three gears a
  model, so "N against N−1" is the A/B and no per-gear flag is needed.
- **Three loss classes** (WARP digest): **N** unbiased noise (adds in quadrature), **S** a changed
  discrete selection, **B** bias or structure (adds linearly, compounds with depth). The ladder
  spends N first, corrected S next, B last.
- **Tags:** [D] data-lossy, [A] algorithmically lossy. Op numbers are the census's top-10 (§6).
- **Deterministic.** No float atomics, no timing-dependent order, fixed dither: the same level on the
  same machine gives the same text twice.
- **Never lossy at any level:** router scores and selection arithmetic stay f32 (S-class choke
  point); the tokenizer; greedy verification of a speculative draft.
- **A gear the hardware or model lacks is skipped and the CLI says so**; a level with no new gear
  for the loaded model behaves as the level below and says that too.
- **Sidecar.** Gears that need derived data (4-bit experts, LDA vectors, clip scales, K centres,
  head sketch, keep-lists, rotations) read `<model>.warp`, written once by `lemur warp-pack` (or on
  first use). Its calibration text must be disjoint from the rail's texts.

Expected-loss columns are DESIGN ESTIMATES anchored to the sources named; the rail (§4) replaces
them with measurements, and a level ships only on the measurement.

### Level 1 — `int8` (built for the dense card prompt; the bare switch)
On: int8 where the card multiplies, plus everything that only changes rounding.
- [D] #2/#8 **per-row x per-token int8 prompt GEMMs, int32 over K** — built (`Gpu::warp`, level 1).
- [D] #2 **W-L1b: the same int8 for experts that arrive by copy** (today warp needs the model wholly
  in VRAM): a card-side `q8_rows` per upload, 5 MB at ~900 GB/s = ~6 µs (WARP digest W02).
- [D] #6 **f16 tensor-core attention for the 30B** (`attn_mma_h`; 2.0e-4 worst error measured on the
  0.6B, f101113).
- [A] #4 **W-L1c: route on the card** — top-8 by logit, softmax over the 8 with `__expf` — which
  removes 48 syncs a chunk and a token and lets the 30B decode step be captured as a graph. This is
  S10 without the double-precision glibc `expf` port, so effort drops from M to S.
- [A] #3 **CPU experts in CPU-native summation order** (cd56ed3: 0.108 / 0.148 / 0.537 ms at
  1 / 4 / 16 rows against 0.135 / 0.226 / 1.000), so the split of S03 moves further.
- [A] #7 **FMA in CPU attention scores and sums**; poly-5 `exp` (2 ulp, S1 C09) in CPU softmax.
- [A] #9 `rsqrtf`, `__expf`, `__fdividef`, `ex2.approx` with log2(e) folded into the scale, in the
  card's norm, swiglu and attention kernels.

Speed (arith):
- 30B 949: card compute 1,013 → expert GEMM 782 x 7.3/18.7 = 305, dense 138 → 54, attention
  52 → ~17 (f16 at 3x, ASSUMED), plumbing + norms 41 = **~0.42 s**; link with native-order split
  **980 ms** (`waterfill.txt`) → prompt side **~1.08 s** (STRICT 1.22). The link now binds; level 1
  mostly un-hides nothing at this length. 3,785: card 4,043 → ~1.6 s, the larger win.
- 30B 236: link 722 ms + 0.08 = **~0.80 s** (STRICT 0.96).
- 0.6B GPU 528: 9.67 ms measured at level 1 today; − 0.30 (S05) − 0.1…0.3 (intrinsics, WARP digest)
  = **~9.2 ms** (vLLM 10.34–10.40).
- 0.6B CPU 528: 332 − 14…25 (FMA) − 0.6 (exp) = **~310 ms**: level with OpenVINO's 313.
- 30B decode: graph + no host routing; gain unmeasured (S10's −3…−7% is the floor of the estimate).

Loss: N. int8 per-token activations ~2% rms on outlier rows, 4x the Q8_0 weight floor of 0.5%
(WARP digest §0); every other gear here is <= 2.4e-4. Lemur's own tiny-model witness: last logits
2.1e-2 of the largest (89fb4b8). Expect most short prompts identical and long ones to diverge late.

### Level 2 — `int8-cpu`
On: the same int8 arithmetic wherever the CPU multiplies, and the first near-exact shortcut.
- [D] #5 **W-L2a: per-row x per-token int8 in the VNNI tile, int32 over K** (0.6B CPU prompt):
  removes the per-32-block convert + FMA, ~2 of ~10 ops a block (WARP digest W04).
- [D] #3 **W-L2c: an int8 GEMM for CPU experts** (weights streamed once an expert, activations
  per-token int8, the 0.6B tile reused) — the task brief's "CPU expert matmul is slow", attacked at
  the root: card-order f32 costs 61 µs an expert-row at 8 rows; an int8 tile at the 0.6B prompt's
  ~2 TFLOP/s would cost 4.7 µs (ASSUMED). The water-fill then gives the CPU **67% of the experts and
  18% of the rows at 949 tokens** (threshold <= 80 rows).
- [A] #10 **W-L2d: head sketch + rescoring** in decode: read a 4-bit sketch of the head (78 MB
  instead of 165.3), then rescore exactly every row within 6 sigma of the sketch's maximum. Sketch
  error is step/√12 = 0.036 amax ≈ 0.08 logit-sigma, so the 6-sigma band is 0.5 logit-sigma wide: a
  handful of rows (arith). Not certified — a Hölder bound is ±3.5 logit-sigma and useless — hence
  WARP, not STRICT.

Speed (arith):
- 30B: link + CPU makespan **489 ms at 236, 619 ms at 949** (`waterfill.txt`, int8 column) against
  card compute 0.18 / 0.42 s → prompt side **~0.57 s / ~0.72 s**.
- 0.6B CPU 528: 310 − 43…56 = **~260 ms**, ~2,030 tok/s (OpenVINO 1,685).
- 0.6B CPU decode: bytes 633.5 → 547 MB (−13.6%): 15.0 → **~13.0 ms, 77 tok/s** if byte-bound
  (OpenVINO 70.1). 0.6B GPU decode: head 26% of bytes, but the token is not byte-bound (43% of
  bandwidth): small.

Loss: N, same class as level 1 on more operations; S for the head sketch at a designed miss rate
below 1e-4 a token.

### Level 3 — `int8-attn`
- [D] #6/#7 **W-L3a: int8 Q x centred int8 K scores** — VNNI on the CPU, `mma` s8 on the card.
  Centring K by a per-head constant vector is free: it adds q·c to every score of a query and
  softmax cancels it (the SageAttention smoothing, S2 16, as an exact identity).
  **HELD on the CPU prompt** (LEAD ruling 2026-12-11, as on the card): only the card's own switch,
  `--warp-int8-attn` or `LEMUR_WARP_INT8_ATTN=1`, turns it on. The 0.6B's first token on the server CPU was 0.353 s with it, against level 1's 0.306 s
  and STRICT's 0.321 s (5 rounds, `b751ce0`): the centre moves every chunk, so every key re-rounds.
  The CPU's decode never took int8 scores, so held, the CPU at level 3 runs level 2's arithmetic;
  it still reports level 3, with the held scores named beside it.
- [D] **W-L3b: int8 KV cache** (per head, per token scale): halves KV bytes; at 16k context the 30B
  reads 1.55 GB of f16 KV a token.
- [A] #9 **SmoothQuant fold** of activation outliers into the weight rows (sidecar): a loss REDUCER
  for the int8 gears below, taken here because it needs the sidecar's calibration pass.

Speed (arith; int8-attention rates ASSUMED 2–3x): 0.6B CPU 528: scores 38 → ~15 ms: **~240 ms**.
0.6B GPU 528: attention is ~1.5 ms of the window (UNVERIFIED) → **~8.6 ms**. 30B 3,785: attention
686 ms (f32) → ~230 (f16, L1) → **~120 ms**. 30B decode at 16k: <= −1.5 ms a token; 0.75 GB of VRAM
freed ≈ 150 more resident experts.

Loss: N. int8 scores put ~1–5% noise on attention weights (score noise 0.01–0.05 in logit units,
arith). Community reports of q8 KV: perplexity <0.1%, tokens change (S2 14, unreviewed).

### Level 4 — `route6`
- [A] #1 **W-L4a: tail-expert rerouting** (the mirror of Opportunistic Expert Activation, S5 B4).
  In a prompt chunk, the least-used experts are dropped until the dropped (row, expert) pairs reach
  a budget of **1% of the chunk's gate mass**; each affected row takes its best-scoring expert among
  those the chunk already uses, and renormalises. A pair whose own gate exceeds 0.2 is never
  dropped. At 949 tokens ~1.1% of expert-rows is the experts chosen by <= 8 rows: **27.6% of all
  experts vanish — neither copied nor computed**. Anchor: OEA on this model keeps only 3 of 8 slots
  per token and piggybacks the other 5: AIME24 80.0 vs 80.4, GPQA 58.6 vs 60.2 (arXiv 2511.02237);
  this gear changes ~1% of slots.
- [A] #4 **W-L4b: top-k 8 → 6 with LDA** (per-layer, per-dimension affine correction; sidecar):
  MMLU 77.87 → 77.34, MBPP 72.60 → 70.80, TPOT 33.22 → 30.14 ms (arXiv 2609.09241, checked by the
  WARP digest).
- [A] #9 **W-L4c: static clip scales + full epilogue fusion** on the card: with a calibrated
  per-layer activation scale, the amax pass disappears and add + norm + rounding ride the GEMM
  epilogue (norm 0.973 + quant 0.25 ms at 528 are mostly launches).

Speed (arith): 30B 949: makespan 619 x ~0.8 ≈ 0.50 s; card rows −25% → 0.33 s; **~0.60 s**.
30B decode 1.10x. 0.6B GPU 528: up to −0.8 ms (UNVERIFIED) → **~7.8 ms**; 0.6B CPU: rounding pass
18.2 ms at 535 tokens (914228b) loses its amax scan, ~−5 ms → **~235 ms**.

Loss: S+B, corrected. MMLU −0.5, MBPP −1.8 from k=6+LDA; rerouting at 1% of gate mass expected well
inside that; clipping at a calibrated scale adds ~1% N.

### Level 5 — `int4`
- [D] #1/#2/#3 **W-L5a: 4-bit experts** (4.5 bits a weight, 32-weight blocks, scale chosen per block
  to minimise the error against the Q8_0 integers, in the sidecar). 6,144 x 4.72 M x 0.5625 B =
  16.3 GB: **every expert fits on the one 3090** beside ~1.7 GB of dense weights. Policy: stream the
  experts a prompt touches (x0.529 bytes), and KEEP them — nothing is ever evicted, so the second
  prompt and all of decode see no copy and no miss. On the card they unpack to int8 in registers
  (W4A8 on the int8 `mma`); on the CPU, nibble unpack into `vpdpbusd` (S2 18).
- ~~[A] #10 head sketch at 2 bits (39 MB) with the same 6-sigma rescoring.~~ **DROPPED (G18 at 2
  bits, 2026-12-11):** built and measured, then not landed. Four levels a weight, each row's scale
  fitted to its least squared error and its measured rounding error as σ: 40.1 MB for the 0.6B.
  On the 0.6B, "The lemur", 4 tokens on the CPU, it rescored **6,551 rows a token**, against
  G18's kill at 1,000. The 4-bit sketch rescored 25 on the same run, and both runs wrote the
  same text. That is one short sample, not the 20k positions, but it is 6.5 times over the bar.
  The build is on lane/LONG-g18 b980e2c if a tighter 2-bit design is tried again.

Speed (arith): 30B link + CPU makespan **281 ms at 236, 388 ms at 949** (`waterfill.txt`, last
column), x~0.8 with level 4's rerouting → the prompt is now card-bound: **~0.31 s / ~0.43 s**
(949 tokens: ~2,200 tok/s; llama.cpp Q8_0 339.6). 3,785: at most 16.3 GB crosses once, 1.3 s,
overlapped → **~1.5 s**. 30B decode: zero misses and zero cache copies — the "+14.4 ms a token with
the cache" at 3,840-token prompts (LONG) is gone, bytes a token 3.2 → 2.3 GB. 0.6B CPU decode:
bytes 508 MB → **~12.0 ms, 83 tok/s**.

Loss: N, large: 4-bit rounding ~8% of weight spread against 0.5% (WARP digest §0), which makes every
N gear of levels 1–3 free underneath it (√(8² + 2²) = 8.2%). Anchor on this model: W4A16 MMLU-Pro
0.6815 vs 0.692 (vLLM PR 30906). Risk: that figure is NVFP4 with calibration; a round-to-nearest
4-bit on the 0.6B costs PPL 20.9 → 37.5 where GPTQ costs 25.3 (arXiv 2505.02214), so the sidecar's
quantiser matters. If the rail fails, the same gear at 5.5 bits is 19.9 GB and still fits.

### Level 6 — `intexp`
- [A] #6/#7 **W-L6a: integer base-2 softmax inside the int8 attention kernel.** With one K scale per
  head (sidecar) the int32 score n maps to `2^(n*M)` by a fixed-point multiply, a shift into the
  exponent field, and the QuAKE2 two-term mantissa correction (max deviation 0.34%, 0.17% tuned;
  arXiv 2412.00408 via S1 C13). The maximum is taken on integers. 0.3% is 3–15x below the int8
  score noise of level 3, so it is free here and would not have been at level 1.
- [A] #1 rerouting budget 1% → **3% of gate mass** (949 tokens: experts with <= ~16–20 rows, ~37–40%
  of experts).
- [A] decode: MoE-Spec's expert budget in the speculative verify pass ("~95% quality at 2.0x",
  arXiv 2602.16052) — only if S11 is built.

Speed (arith): 0.6B CPU 528: softmax 21 → ~7 ms: **~220 ms**. 30B 949: card-bound, **~0.40 s**;
236: ~0.28 s. Loss: N (0.3%) + B (rerouting, small).

### Level 7 — `prune`
- [A] #1 **REAP-style 25% expert pruning** (keep-list in the sidecar; "mean decrease 1.9%" on coding,
  repo note, compression ratio UNVERIFIED): 25% fewer experts to hold and move, 4 GB of VRAM back
  for context.
- [A] #1 rerouting budget → **6%** (949 tokens: experts with <= 31 rows, 47.9%).
- [A] #10 **TEAL 25% activation sparsity in 0.6B decode** (Llama-3-8B PPL 5.87 → 5.94 at 25%; 1.22x
  on an A6000; 0.6B UNVERIFIED) — needs a column-major Q8_0 matvec.

Speed (arith): 30B 949 **~0.38 s**; 0.6B CPU decode ~12.0 → **~10.2 ms** (TEAL's 1.22x on the
body). Loss: B. This is the first level that removes mass on purpose; it is where the exact-answer
set is expected to start dropping.

### Level 8 — `route4`
- [A] #4 **top-k 8 → 4 with LDA**: MMLU 75.56, GSM8K 87.49, MBPP 68.00 against 77.87 / 88.02 /
  72.60; TPOT 26.00 ms, 1.28x (arXiv 2609.09241). **Never without LDA**: plain k=4 takes MBPP to
  34.80, which is the red line.
- [D] **4-bit attention projections for the 30B** (q/k/v/o: 962 → 510 MB a token). Router, head
  and embeddings stay Q8_0.

Speed (arith): 30B 949: card rows x0.5 of level 1's → **~0.30 s**. 30B decode bytes 2.3 → ~1.35 GB
a token; at the 43% of peak bandwidth the 0.6B's graph decode reaches (census §4b) that is a ceiling
of ~3.4 ms a token against 25.6 ms today — a ceiling, since the 30B has no decode graph yet.
Loss: S+B: MMLU −2.3, MBPP −4.6 with LDA, compounding additively with level 5 (WARP digest §2).

### Level 9 — `int8-pv`
- [D] #6/#7 **W-L9a: u8 P x i8 V** — `vpdpbusd` on the CPU (unsigned x signed is its native form),
  `mma` m16n8k32 with a u8 and an s8 operand on the card (the PTX ISA lists both operand types for
  the int8 shapes; from memory — confirm in the ISA before building); P rounded with a fixed ordered dither by position so the tail's mass
  is kept in expectation (plain truncation is the SAS e^-6 cut that cost 0.67 points on AQuA,
  arXiv 2412.08585).
- [A] #10 TEAL 40% in 0.6B decode (PPL 6.21 on Llama-3-8B).
- [A] #1 rerouting budget → 10%.

Speed (arith; ASSUMED 2–3x on the sums): 0.6B CPU 528: sums 33 → ~13 ms: **~200 ms**
(2,640 tok/s). 30B 3,785: attention ~120 → ~60 ms. Loss: N at 1/255 of the row maximum per weight,
unbiased by construction; B from sparsity and rerouting.

### Level 10 — `max`
Everything safe, stacked.
- [D] #2 **W4A4 on the int4 tensor cores after a Hadamard rotation** (30B experts and projections;
  rotation in the sidecar, a fast Walsh–Hadamard of 2048 a token at run time). INT4 dense peak 568
  against INT8 284 (GA102 whitepaper Table 9). Anchor: this model, NVFP4 W4A4 MMLU-Pro 0.6499 vs
  0.692 (−6.1%); QuaRot +0.47 PPL on a 70B.
- [D] **4-bit body for the 0.6B in decode** (PPL +21% with GPTQ g128, arXiv 2505.02214; bytes
  468 → 248 MB). Kept out of the 0.6B PROMPT, which is compute-bound and gains nothing.
- [A] **first-order Schraudolph exponent in softmax only** (1.77% rms, 3.94% max; normalised
  positions only — never SiLU, where the error is not divided out).
- [A] **one calibrated layer dropped** (0.6B 1 of 28: −3.6%; 30B 1–2 of 48), keep-list in the
  sidecar.

Speed (arith): 30B 949: expert + dense GEMM x0.5 → **~0.22 s** prompt side, ~4,300 tok/s; 0.6B CPU
528 **~193 ms**; 0.6B GPU 528 **~7.5 ms**; 0.6B CPU decode 288 MB a token → **~6.8 ms** if
byte-bound (UNVERIFIED). Loss: the largest that still reads as an answer. If the rail's red-line
detectors fire, a gear is removed from level 10 — the level is defined by the rail, not by this
list.

### The ladder in one table (design estimates; arith from the paragraphs above)

| level | alias | 30B prompt 949 (s) | 30B prompt 236 (s) | 0.6B CPU 528 (ms) | 0.6B GPU 528 (ms) | 0.6B CPU decode (ms/token) | dominant new loss |
|---|---|---|---|---|---|---|---|
| STRICT today | — | 4.0–4.6 | 2.7–3.4 | 347 | 10.51 | 15.0 | — |
| STRICT track done | — | ~1.2 | ~0.96 | ~332 | ~9.8 | 15.0 | none |
| 1 | `int8` | ~1.08 | ~0.80 | ~310 | ~9.2 | 15.0 | N 2% |
| 2 | `int8-cpu` | ~0.72 | ~0.57 | ~260 | ~9.2 | ~13.0 | N 2%, head S < 1e-4 |
| 3 | `int8-attn` | ~0.71 | ~0.57 | ~240 | ~8.6 | ~13.0 | N scores 1–5% |
| 4 | `route6` | ~0.60 | ~0.50 | ~235 | ~7.8 | ~13.0 | S+B: k=6, 1% rerouted |
| 5 | `int4` | ~0.43 | ~0.31 | ~235 | ~7.8 | ~12.0 | N 8% (4-bit experts) |
| 6 | `intexp` | ~0.40 | ~0.28 | ~220 | ~7.8 | ~12.0 | N 0.3%, 3% rerouted |
| 7 | `prune` | ~0.38 | ~0.27 | ~220 | ~7.8 | ~10.2 | B: 25% pruned, 6% rerouted |
| 8 | `route4` | ~0.30 | ~0.22 | ~220 | ~7.8 | ~10.2 | S+B: k=4 |
| 9 | `int8-pv` | ~0.29 | ~0.22 | ~200 | ~7.6 | ~9.0 | N u8 P, B 40% sparse |
| 10 | `max` | ~0.22 | ~0.15 | ~193 | ~7.5 | ~6.8 | N W4A4, B layer drop |

Reading it honestly: the 30B prompt gets its large steps at levels 2 and 5 and is card- and
host-bound from level 5 on; the 0.6B's GPU prompt has no new gear between levels 4 and 9; levels 7–10
are mostly a DECODE and long-prompt ladder. Opponents ran Q8_0 or BF16, so every WARP row on the
board needs a like-for-like opponent (llama.cpp Q4_K_M, vLLM AWQ/W8A8) beside it.

---

## 4. THE SENSE RAIL — a level that misses its threshold does not ship

One command, `tools/wide_text.py --sense <level>`, four oracles, all against STRICT on the same
build, machine and placement. It runs per model and per placement (0.6B CPU, 0.6B card, 30B fit),
and a level ships for the configurations that pass.

**The four oracles.**
1. **AGREE — teacher-forced top-1 agreement.** The 25 `wide_text` prompts (29 names before four
   race prompts were found to be "days 1-k" texts again; records before that weigh those four twice);
   STRICT's own 128-token continuation is fed to the candidate and the candidate's argmax is compared
   at each of the 25 x 128 = 3,200 positions (resolution 0.031%). Teacher forcing stops one early flip from
   charging every later token. Needs `lemur score` (logits or log-probabilities at every position
   of a given text) — a user-facing capability, also what oracle 2 runs on. Until it exists, the
   free-running stand-in is the mean matched-prefix fraction `wide_text` can already report.
2. **PPL — perplexity delta.** A fixed set of 8 passages of ~1,000 tokens (2 prose, 2 code, 2
   dialogue, 1 technical, 1 non-English), committed with their hash; relative change of perplexity
   against STRICT. Disjoint from the sidecar's calibration text.
3. **EXACT — 40 questions with one correct string**, greedy, chosen so STRICT scores 40 of 40:
   16 arithmetic (multi-digit, carries), 14 facts, 10 needle-in-context (a code word or number
   placed in 1k–4k tokens of filler; `wide_text`'s remember-a-number and code-word prompts are the
   seed). The needles police the attention and rerouting gears specifically.
4. **DEGENERATE — the red line, the same at every level: zero prompts may trip it.** Over the 25
   continuations plus the 40 answers, each text counted once: any 4-gram repeated more than 3 times in 128 tokens where
   STRICT's does not; distinct-2 ratio under half of STRICT's; zlib compression ratio over 1.5x
   STRICT's; any U+FFFD, control token or special token mid-text; script switch absent from the
   prompt; an answer with no end where STRICT's ends.

**Thresholds.** A level must meet all five columns on every configuration it claims.

| level | AGREE >= | PPL <= | EXACT >= (of 40) | needles >= (of 10) | DEGENERATE |
|---|---|---|---|---|---|
| 1 | 97.0% | +0.5% | 39 | 10 | 0 |
| 2 | 96.0% | +1.0% | 39 | 10 | 0 |
| 3 | 95.0% | +1.5% | 38 | 10 | 0 |
| 4 | 93.0% | +2.5% | 38 | 9 | 0 |
| 5 | 90.0% | +4% | 37 | 9 | 0 |
| 6 | 88.0% | +6% | 37 | 9 | 0 |
| 7 | 85.0% | +9% | 36 | 9 | 0 |
| 8 | 80.0% | +14% | 35 | 8 | 0 |
| 9 | 75.0% | +20% | 34 | 8 | 0 |
| 10 | 70.0% | +30% | 32 | 8 | 0 |

Where the numbers come from: they are a design choice, set so each level has room for its anchor
and no more — level 5's +4% sits above a calibrated 4-bit on a large model and far below
round-to-nearest on a small one (+79% on the 0.6B, arXiv 2505.02214), so a careless sidecar
quantiser fails; level 10's +30% admits the 0.6B's GPTQ 4-bit body (+21%) and nothing much worse.
The AGREE column has no committed lemur figure behind it (no first-divergence number exists for
level 1); **the first rail run at level 1 calibrates the column, and the thresholds are then
frozen before level 2 is built.**

**Rules.**
- **Monotone or it does not ship.** A level that measures below its own row does not ship. A level
  that is not faster than the level below on any board row is dropped, whatever it scores: it is
  loss with nothing bought.
- **A failing level loses a gear, not a threshold.** Gears are removed latest-first until the row
  is met; a level left with no gear for a model reports "behaves as level N−1".
- **Each gear has its own bound in a unit test** (relative error of the kernel against the STRICT
  kernel on fixed inputs), so a rail failure points at a gear. Lemur's existing form is the model:
  "last logits 2.1e-2 of the largest value (dense int8 tolerance 0.072)".
- **The rail is rerun when the sidecar, a gear or a kernel under a gear changes**, and its result
  is stored beside the level's board row.

---

## 5. CLI SHAPE

Unchanged from what is built (959f149, cd28ed8), extended only by names:

    --warp-speed            today's int8 = level 1
    --warp-speed=N          N in 1..10          --warp-speed N      the same (bare number only)
    --warp-speed=<alias>    int8=1  int8-cpu=2  int8-attn=3  route6=4  int4=5
                            intexp=6  prune=7  route4=8  int8-pv=9  max=10
    --warp, --fast-prompt   the same switch, as today

- Bare `--warp-speed` stays level 1 and `int8` stays its alias: that is what the CLI test asserts
  ("today's int8 is level 1") and nothing here moves it. Level 1 gains only gears whose loss is
  below int8's own, so its meaning does not change.
- A level above `lemur::WARP_BUILT` is refused by name, as now. `WARP_BUILT` rises one level at a
  time, each rise carrying its rail result.
- One switch, no per-gear flags (the user's ruling: one opt-in lossy mode). The A/B for a gear is
  level N against N−1.
- On start the CLI prints the level and the gears that took effect for this model and hardware, and
  says so when the level behaves as a lower one: "level 7 behaves as level 4 here: a dense model has
  no experts to prune".
- A gear that needs the sidecar and finds none builds it (with a one-line notice of the one-time
  cost) or is skipped with the reason; `lemur warp-pack <model>` builds it ahead of time.
- The traced child keeps receiving `--warp-speed=N`.

Level 1 stays int8, and the bare switch stays level 1. Rounding gears that keep the text leave the
ladder for the default (§2, promotion rule), so level 1 holds only what changes words.

---

## 6. LANE ITEMS — highest expected seconds first

Seconds are prompt side from ready on the 30B unless said; "after" names what must land first.
Lanes: QUANTIZER (CPU math, quantisation), LONG (memory movement, uploads), LM_RUNTIME (CLI, GPU
kernels), TUNE (scheduling, offload), COMPARISONS (re-racing rows).

| id | title | mode | lane | target op | expected gain (arithmetic) | falsifier | after |
|---|---|---|---|---|---|---|---|
| G01 | Pinned pre-split expert arena (K1) | STRICT | LONG | #1 repack | idle 1,731 ms at 949 and 1,227 at 213 less ~0.1 s of host = **−1.6 s / −1.1 s**; −2.4 s at 3,785 | nsys idle at 949 must fall under 0.6 s; from-launch clock re-raced (build moves ~2 s into load) | — |
| G02 | Copy stream + per-expert events (K2, de29a0f) | STRICT | LONG | #1 ∥ #2 | min(link, card): **−0.82 s** at 949 (card 1,013 hidden under 1,880), −0.38 s at 213, −1.9 s at 3,785 | H2D must overlap expert GEMM for >= 80% of GEMM time; the 16 GB memset test of 244960f on two streams | G01 |
| G03 | Water-filled CPU / link expert split | STRICT | TUNE (+QUANTIZER kernel) | #1, #3 | link 1,880 → **1,072 ms at 949, 1,754 → 860 ms at 236** (`waterfill.txt`): −0.81 / −0.89 s, of which K3's fixed rule had −0.37 / −0.49 | prompt side at 949 must fall >= 0.5 s beyond K3's rule; CPU phase off the critical path | G01, G02 |
| G04 | int8 CPU expert GEMM + int8 water-fill | WARP 2 | QUANTIZER (+TUNE) | #3, #1 | makespan 1,072 → **619 ms at 949, 860 → 489 at 236** (ASSUMED 2 TFLOP/s, 50 GB/s) | microbench one expert at 8 and 64 rows: under 3x the card-order price kills it | G03, G10 |
| G05 | 4-bit experts: sidecar, streamed, kept resident | WARP 5 | QUANTIZER (pack) + LONG (stream) | #1, #2, #3 | bytes x0.529: makespan **388 ms at 949, 281 at 236**; 3,785 copies capped at 16.3 GB = 1.3 s; decode misses and cache copies → 0 | rail row 5 (PPL <= +4%, AGREE >= 90%); if it fails at 4.5 bits, retry at 5.5 (19.9 GB) | G04, G16, G17 |
| G06 | int8 GEMMs for experts that arrive by copy | WARP 1 | LM_RUNTIME | #2 | expert GEMM 782 → 305 ms, dense 138 → 54 at 949: **−0.56 s of card time** (hidden until the link is under ~0.5 s); −1.75 s at 3,785 | effective TFLOP/s of the int8 expert GEMM at ~63 rows an expert: under 1.5x the f32 kernel kills it | G02 |
| G07 | Grouped expert GEMM, one launch a layer (K4) | STRICT | LM_RUNTIME | #2 | 13,380 launches, 782 ms at 949; 2,646 → ~1,200 ms at 3,785: **−1.3…−1.6 s** there, −0.1 s at 949 once G03 lands | one layer grouped must be <= 50% of the per-expert sum in nsys | G02 |
| G08 | Tail-expert rerouting at a gate-mass budget | WARP 4 (1%), 6 (3%), 7 (6%) | TUNE | #1, #4 | 949 tokens: 27.6% / ~38% / 47.9% of experts neither copied nor computed; makespan x~0.8 at 1% | needles >= 9 of 10 and AGREE row 4; rerouted-row logit error against STRICT > 5% of max kills the budget | G04 |
| G09 | Top-k 6 then 4, with LDA from the sidecar | WARP 4, 8 | QUANTIZER (LDA) + LM_RUNTIME (router) | #4, #2, decode | decode 1.10x / 1.28x (paper TPOT); card rows −25% / −50% | rail rows 4 and 8; k=4+LDA not clearly better than plain k=6 on AGREE kills level 8's gear | G16, G17 |
| G10 | VNNI tile: per-row x per-token int8, int32 over K | WARP 2 | QUANTIZER | #5 | 20–26% of 214 ms of matmul: **−43…−56 ms** at 528 (347 → ~260 with level 1): ahead of OpenVINO's 313 | int32-over-K tile against today's tile on 1024x3072 at 64 rows: under 1.15x kills it | G17 |
| G11 | Last-layer trim | STRICT | LM_RUNTIME (card) + QUANTIZER (CPU) | all prompt ops | 3.1% of a 0.6B prompt: **−0.32 ms** card (gap 0.17), **−10.7 ms** CPU (gap 34); 30B −0.08 s at 949 | `wide_text` 0 of 29; card window at 528 must fall >= 0.2 ms | — |
| G12 | Route on the card, then graph the 30B decode step — **ON THE LIST**: at the warm default most of a token's layers need no host, and the host gaps between them pass the bar | WARP 1 (`__expf`); STRICT with the glibc port (K7) | LM_RUNTIME | #4 | **Warm default** (saved experts file, copied per run), default fit (48 of 48 layers + 21 GiB of experts on the 3090), the board's 528-token prompt, nsys at 64 and at 256 tokens differenced so only 192 decode tokens remain: **11.12 ms a token, 9.13 on the GPU, 1.99 off it**. 2.5% of decode expert choices ran on the CPU (1,834 of 73,728), ~9.6 a token at ~0.125 ms (~1.2 ms), so at most ~10 of 48 layers a token need the host; the other ~0.8 ms is the per-layer choice readback (97 device-to-host copies a token) and launch gaps, which routing on the card and a graph remove. The CPU experts' ~1.2 ms is TUNE's "decode CPU-expert overlap", queued after G03. Cold cache, for contrast: 21.4 ms a token, 23% of choices on the CPU | nsys on the warm default: the off-GPU time a token sums over 1 ms (1.99 — passes) and the layers needing the host are few enough for a graph to hold most of the step (≤ ~10 of 48 — passes); the build must then cut the off-GPU time by at least the ~0.8 ms not spent on CPU experts. **Design measured** (`an_expert_read_from_page_locked_host_memory_costs_this_against_vram`, 3090, quiet card, 3 runs): one 30B expert (4.78 MiB) read by the kernel from the pinned arena costs **0.425 ms** (11.8 GB/s), against **0.028 ms** from VRAM and a bar of ~0.125 ms per CPU miss, so an in-kernel arena miss loses 3.4×: **design (B)**, per-layer graph segments with misses kept on the host | — |
| G13 | Next-layer prefetch (K6) + parallel exact route (K5) | STRICT | TUNE (K6), LM_RUNTIME (K5) | #1, #4 | −0.19 s and −0.12 s at 949 | predicted ∩ real experts under 70% kills K6; `routes` alone under 30 ms kills K5 | G02 |
| G14 | f16 tensor-core attention for the 30B | WARP 1 (STRICT if 29 of 29 identical) | LM_RUNTIME | #6 | 686 → ~230 ms at 3,785; 52 → 17 at 949 (3x ASSUMED) | 30B text on ~4k-token documents (the open witness of f101113) | — |
| G15 | int8 attention kernel: scores, integer exp2, u8 P. *Built sidecar-free, against level 6's text:* level 3's K scale is per call and per position, so level 6 takes the row max on the f32 scores (not on integers) and raises `score - max` through `attn8::exp_q` (Q16, 0.269% worst), the CPU's and the card's one definition | WARP 3 (scores + int8 KV), 6 (exp2), 9 (u8 P x i8 V) | QUANTIZER (VNNI) + LM_RUNTIME (mma) | #6, #7 | 0.6B CPU 528: scores 38 → 15, softmax 21 → 7, sums 33 → 13 ms: **−57 ms** across the three levels; 30B 3,785: 230 → ~60 ms | needles >= 9 of 10 at level 3; each stage under 1.5x its predecessor kernel kills that stage | G10, G14 |
| G16 | `lemur warp-pack` and the `.warp` sidecar | WARP 3+ | QUANTIZER | all sidecar gears | 0 s itself; unblocks G05, G08, G09, G15, G19 | a sidecar gear whose rail result does not beat its no-sidecar form (SmoothQuant fold, clip scales) is dropped | G17 |
| G17 | The sense rail: `lemur score` + `wide_text --sense` + the two fixed sets | WARP all | COMPARISONS (+LM_RUNTIME for `score`) | — | 0 s; nothing past level 1 ships without it | level 1 measured first; if AGREE at level 1 is under 97% the column is re-derived before level 2 | — |
| G18 | Head sketch + 6-sigma rescoring | WARP 2 (4-bit) **HELD on the CPU** (LEMUR_WARP_G18=1 runs it); 5 (2-bit) **DROPPED** | QUANTIZER | #10 | 0.6B CPU decode bytes 633.5 → 547 MB: 15.0 → **~13.0 ms** (77 tok/s; OpenVINO 70.1). 2-bit (→ 508 MB, ~12.0 ms) dropped: 6,551 rows rescored a token on a 4-token 0.6B sample (4-bit: 25). **Held 2026-12-11:** on the server CPU the scalar sweep over every head row made 0.6B decode slower, not faster: level 2 45.5 tok/s with it, 63.1 without (STRICT 63.8), the same tokens, ~1 row rescored a token | top-1 equal to the full head on 20k decode positions under 99.99%, or rescored rows over 1,000 a token | G17 |
| G19 | SwiGLU in the GEMM epilogue; static-scale full fusion | STRICT (swiglu); WARP 4 (add + norm + rounding) | LM_RUNTIME | #9 | −0.2…−0.38 ms exact; up to −0.8 ms more at level 4, of 10.51 at 528 | nsys at 528: under 0.15 ms kills the exact half | G16 for the lossy half |
| G20 | Rounding-class gears on CPU and card | WARP 1 | QUANTIZER (FMA, poly exp, native order) + LM_RUNTIME (intrinsics, ex2) | #7, #9, #3 | 0.6B CPU −14…−25 ms; card −0.1…−0.3 ms; native order moves the 949 split 1,072 → 980 ms | each gear: its A/B under 0.5% of the row drops it | G17 |
| G21 | Greedy speculation: prompt lookup, then a warp-level 0.6B draft | STRICT (text exact) | LM_RUNTIME (+TUNE for the verify's experts) | decode loop | 1.5–1.9x class on this model (EAGLE-3, MoE-Spec Table 1); a 0.6B draft lagged a 1.7B by 25–35% (secondhand) | mean accepted tokens a verify under 1.8, or a 4-token verify over 1.6x a 1-token pass | G05 helps (no misses in verify) |
| G22 | K8 exact int→float, K9 RoPE table, K10 SiLU, K12 caches | STRICT | LM_RUNTIME (K8, K9), QUANTIZER (K10, K12) | #8, #9 | 0…−1.0 ms and −0.1 ms on the card; −3 ms and <1 ms on the CPU | each as in the STRICT digest | — |
| G23 | W4A4 + Hadamard on int4 tensor cores; 4-bit projections; 0.6B 4-bit decode body | WARP 8 (projections), 10 | QUANTIZER (pack) + LM_RUNTIME (kernel) | #2, #10 | GEMM x0.5 at level 10 (INT4 568 vs INT8 284 peak); 30B decode bytes 2.3 → 1.35 GB; 0.6B decode 468 → 248 MB | rail row 10; int4 `mma` under 1.4x the int8 kernel on a 64-row expert kills the W4A4 gear, its activations' rounding counted. Measured (`w4a4_bench`, 3090, 30B expert, 64 tokens): gate 768x2048 1.60x kernel, **1.49x** with rounding, kept for gate/up and q/k/v/o; down 2048x768 1.40x kernel, **1.27x** with rounding, stays int8 until swiglu emits int4 and a re-bench clears 1.4x | G05, G15 |
| G24 | Pruning, sparsity, layer drop (REAP 25%, TEAL 25/40%, one layer) | WARP 7, 9, 10 | QUANTIZER | #1, #10 | copies x0.75; 0.6B decode 1.22x at 25% (TEAL, A6000); −3.6% a dropped layer | rail rows 7, 9, 10; the DEGENERATE oracle at any level | G16 |
| G25 | Kernel sessions: int8 `mma` at 26% of peak; the VNNI tile | STRICT | LM_RUNTIME; QUANTIZER | #8, #5 | card: 451 GFLOP in 6.10 ms = 74 TFLOP/s of 284; at 50% the GEMMs take 3.2 ms: **up to −3 ms** of 10.5. CPU: the last ~20 ms to OpenVINO | a profile showing the tile already bound by something no kernel change moves | — |
| G26 | Re-race every row, with like-for-like opponents | both | COMPARISONS | — | 0 s; makes the board honest: llama.cpp Q4_K_M and vLLM W8A8/AWQ beside each WARP row, both clocks, rail result attached | a WARP row without its rail row and its opponent's format is not published | each level |

**Dependency order.** G17 (rail) and G11, G12, G22 (independent, small) can start at once.
G01 → G02 → G03 → {G07, G13} is the STRICT 30B spine. G06 and G14 complete level 1. G10 → G04
opens level 2; G16 (sidecar) → {G15 level 3, G08 + G09 level 4, G05 level 5}; G15's later stages,
G24 and G23 fill levels 6–10. G26 follows every level.

**Top ten by expected seconds:** G01, G02, G03, G04, G05, G06, G07, G08, G09, G10.

---

## 7. What would change this document (cheapest first)

1. A microbenchmark of an int8 VNNI expert GEMM at 8 and 64 rows (G04's ASSUMED 2 TFLOP/s carries
   levels 2–5 of the 30B prompt).
2. The level-1 rail run (no agreement number exists for any warp level today).
3. Card-order CPU experts priced while a 12 GB/s DMA stream runs (S03's exact gain).
4. A rows-per-expert histogram at 3,785 tokens (every 3,840 estimate of the split is UNVERIFIED).
5. The int8 expert GEMM's effective rate at ~63 rows an expert (G06 borrows the 0.6B's).
6. Whether `forward_chunk` and `Gpu::prefill` really run the full last layer (G11; grep says yes).
