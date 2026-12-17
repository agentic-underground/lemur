# PART B · F-STRICT · where STRICT wins on large prompts

Design note, then 15 lane items. Scope: Qwen3-30B-A3B on the RTX 3090 plus the server CPU, STRICT
(the output TEXT equals the reference text; bits may differ).

Inputs read: `part-b/scope-strict.md`, the three acquisition card sets (`part-b/acquire-{1,2,3}/cards.md`),
`docs/WARP_GEARBOX.md`, the Part A census and cards, `runs/gearbox/DECISIONS.md`, `docs/LANES/LONG.md`,
and `gpu.rs` / `main.rs` at `origin/main` `dbb59d8`.
**Not available when this was written:** `part-b/analysis-strict.md` and `part-b/probes/` did not
exist. Nothing here rests on them; section 6 says which numbers a probe result replaces.

Conventions. **measured** = a lemur commit, DECISIONS line or LANES figure. **arith** = arithmetic in
`part-b/tools/design_strict_arith.py` (output beside it, `.out`). **UNVERIFIED** = no source and no
measurement. Nothing was run on a card.

---

## 1. Five findings that set the order

1. **The rival is not attention-bound; lemur is.** llama.cpp's first token grows almost linearly:
   25.5 s at 16,245 tokens, 50.2 s at 32,640, 130.0 s at 65,486, 270.5 s at 121,700, a copy of the long document 108 tokens shorter (measured,
   LONG GROUND and DECISIONS). A two-point fit `T = aP + bP^2` puts **58-77% of its 270.5 s in the
   linear term** (1.29-1.71 ms a token), i.e. in expert work with 34 layers' experts on the CPU
   (`--n-cpu-moe 34`), and only 63-114 s in attention (arith; three fits, they disagree, so this is a
   bracket). lemur STRICT is the opposite: at 65k, attention is 116.4 s of 168.3 s and everything
   else is 51.9 s = **0.79 ms a token** (measured, LONG nsys). **lemur already beats the rival's
   linear term by 1.6-2.2x. Every long first-token row is lost in one kernel.**
2. **That kernel cannot be saved on the CUDA cores.** The SM runs at 1,410-1,500 MHz under load
   (measured, LONG flash2), 86% of the 1,695 MHz the whitepaper rates are quoted at. The FP32 peak is
   then 30.6 TFLOP/s, so 5.82 PFLOP at 121,808 takes **190 s at 100% efficiency**, and tying the rival
   needs attention at 34.3 TFLOP/s (arith). STRICT prefill attention must move to the tensor cores
   with fp32-level accuracy. A SIMT rewrite (scope SB8) is closed.
3. **The existing f16 tensor kernel has an unprobed long-row hazard that is not the f16 inputs.**
   `attn_mma_body` chains one f32 accumulator through every key tile of a row
   (`mma16816(o[j], pf, b0, b1)` in the key loop, `gpu.rs` ~2440): **7,606 chained in-`mma`
   additions per row at 121,808** (arith). On V100, T4 and A100 the `mma` accumulate rounds toward
   zero and does not normalise between products (Fasi et al., acquire-2 card 3); sm_86 is untested.
   If it truncates, same-sign terms lose up to 7,606 x 2^-24 = **4.5e-4 relative, as a bias**. The
   fix costs 1/128 of the kernel's work: a zeroed accumulator per key tile, folded into an f32
   register on the CUDA cores with round-to-nearest (Ootomo and Yokota section 3.2).
4. **STRICT has an error budget, and nobody has measured it.** Two brackets exist: a reordered sum
   with worst error 1.17e-6 of the largest output kept the text at 65k and 121,808 (G25, measured);
   f16 inputs at 2^-11 = 4.9e-4 changed 10 of 31 texts (G14, measured). The threshold lies between
   and decides every item below. One probe prices them all before anything is built (BS-02).
5. **Attention precision can follow attention mass.** A key tile that holds 1e-6 of a row's softmax
   mass needs neither a correction term nor, below f32 resolution, a read. Coarse scores from the
   plain f16 kernel are tight (error <= 2^-11 x |q||k|), unlike a 128-dimension bounding box, so they
   can certify which tiles need the fine path. That is BS-08, and its decode form is BS-10.

---

## 2. The rows

Rates: tensor f16 with f32 accumulate 71 nominal / 60.9 at the measured clock; f16 accumulate
142 / 121.9; int8 284 / 243.8; FP32 SIMT 35.6 / 30.6 (whitepaper Table 9 via acquire-1 C07, times
0.858). Memory 936 GB/s spec, 850 GB/s assumed reachable (INV-1, unprobed), G25 measured 603.

| row | rival | lemur STRICT | bottleneck | floor (arith) | gap | ordered items |
|---|---|---|---|---|---|---|
| 16,245 first token | 25.5 s (seed 0, n=4) | 45.15 s at `3687fe4`, `--vram-experts 8`; **no figure on current main** | not attention (7.2 s at 14.5 TF); the linear part, ~2.3 ms a token at that placement | attention 1.7 s + GEMMs 1.5 s + one pass of experts over the link 2.5 s = **~6-8 s** | 1.8x behind on the old figure | BS-15 (measure), BS-06, BS-07, BS-05, Part A G01-G07 |
| 32,640 first token | 50.2 s (n=1) | none since chunked prefill | attention 28.9 s at 14.5 TF + linear ~26 s (0.79 ms a token) | 6.9 + 2.9 + ~5 = **~15 s** | unknown; arith says ~55 s, level | BS-15, BS-05, BS-06, BS-07 |
| 65,486 first token | 130.0 s | 167.3-168.3 s | attention 116.4 s (69%), expert GEMMs 22.0, card idle 11.8, dense GEMMs 10.8, copies 2.3 (measured) | 27.6 + 5.9 + ~5 = **~39 s** | 1.29x behind | BS-05 alone wins it (93-111 s); then BS-06, BS-07, BS-08 |
| 121,808 first token | 270.5 s (read 121,700) | 500-504 s | attention ~402 s (arith at 14.5 TF), remainder ~101 s | 95.5 + 10.9 + ~10 = **~117 s** (warp 1 today: 135.7 s) | 1.86x behind | BS-05 + BS-06 together (205-265 s); then BS-07, BS-08 |
| 65,486 decode | 22.2 tok/s | 18.7 (single run) | decode attention at ~200 GB/s | 7.6 ms KV + 16.3 ms rest = **42 tok/s** | 0.84x | BS-01 wins it (30.9 measured at warp 1); BS-09 |
| 121,808 decode | 19.5 tok/s (read 121,700) | 10.8-10.9 | attention ~72 ms of 92.6 ms | 14.1 ms KV + 16.3 ms rest = **33 tok/s**; 37 with half of V skipped | 0.55x | BS-01 (20.0 measured), BS-03 (-10.5 ms), BS-09, BS-10, BS-11, BS-12 |
llama.cpp's run read a copy of this document 108 tokens shorter (121,700); lemur's figures are for the full 121,808.

| vLLM, OpenVINO, any long row | no 30B record; no long-document record on the 0.6B either | - | - | - | - | nothing to design against until a row is recorded |

**First-token stack (arith; ranges carry the unmeasured rate of lemur's own f16 kernel, 43-61 TFLOP/s, INV-27):**

| | 65,486 | 121,808 |
|---|---|---|
| today | 168.3 s | 502.6 s |
| + BS-05 double-f16 attention, every tile fine | 93-111 | 244-304 |
| + BS-06 sliced int8 GEMMs | 72-90 | 205-265 |
| + BS-07 wavefront (hides the card idle) | 60-78 | 183-243 |
| + BS-08 tiers at a fine fraction of 0.2 (UNVERIFIED fraction) | 50-62 | 146-189 |
| rival | 130.0 | 270.5 |

**Decode stack at 121,808 (arith on measured parts):** today 92.6 ms (10.8 tok/s); BS-01 50.0 ms
(20.0, measured at warp 1); BS-03 finds the 10.5 ms no bench shows: 39.5 ms (25.3); BS-09 at
850 GB/s: 33.9 ms (29.5); BS-11/BS-14 give expert room back: toward 30.3 ms (33.0); BS-10 at a V skip
of one half: 26.8 ms (37.3). BS-12 (verified drafting) multiplies whatever is left by the accepted
run length.

---

## 3. The kernel shapes

### 3.1 Double-f16 attention (BS-05): two short numbers for one long one, only where the long one is
K and V are f16 in the cache, so they are exact tensor-core operands. The only values the f16 kernel
rounds are Q (f32 after q_norm and RoPE) and P (f32 weights in [0,1]). Write `Q = Qh + 2^-11 Ql` and
`P = Ph + 2^-11 Pl`, every half an f16 (the 2^11 scale keeps the low half out of the subnormals,
Ootomo and Yokota section 3.3). Then

    S = Qh.K + 2^-11 (Ql.K)        O = Ph.V + 2^-11 (Pl.V)

Each f16 x f16 product is exact in f32 (11 + 11 bits). Because K and V need no split, there is no
dropped cross term and the cost is two products a GEMM, not Ootomo's three or Markidis's four. The
low products carry 2^-11 of the result, so they run with **f16 accumulate**, the 2x rate: 1.5 units
of work a GEMM against 1 for the plain f16 kernel (arith). Each key tile accumulates from zero and
is folded into the row's f32 registers on the CUDA cores (finding 3).
Phenomenon: double-length arithmetic (Dekker 1971; acquire-3 card 4): the rounding error of a number
is itself a number, so carry it.

### 3.2 Tiered precision (BS-08): refine where the mass is
The kernel already has the coarse scores `Qh.K` of a 64 x 64 tile in registers before it does
anything else. Their error is bounded by `2^-11 |q| |k|`, with `|q|` known per row and `max |k|` a
single float per key tile written beside the cache. Three tiers per (query tile, key tile):

- **SKIP**: `64 exp(Smax + err - M) < 2^-25 l`. The tile cannot change an f32 output. No `Ql.K`, no PV.
- **COARSE**: the tile's mass fits in what is left of the row's coarse budget `B` (a running sum
  `c`, kept `<= B l`; `l` only grows, so the bound holds at the end). Use `Qh.K` and `Ph.V` as they are.
- **FINE**: everything else gets both low terms.

Output error from the coarse tier is at most `B x 2^-10 x max|v|` (arith). `B` comes from BS-02's
measured budget; with a budget of 1e-6 it is 1e-3 of a row's mass. Visit order per query tile:
the diagonal tile, the sink tile, then the rest, so `M` and `l` are near final after two tiles
(acquire-3 card 2). A tile's tier is decided per block (any row asking for FINE makes it FINE), so
warps diverge at tile granularity only. Work is `2 + g` units against 3 for all-fine, `g` the fine
fraction: 2.2 units at g = 0.2 (arith).
Phenomenon: successive approximation (an ADC reads the coarse bits and spends fine conversion only
where the coarse reading leaves doubt) and adaptive mesh refinement. Softmax is a Boltzmann
distribution; states many kT above the ground state are not populated at f32 resolution.
Counter-phenomenon: softmax dilutes as the support grows (Scalable-Softmax, acquire-1 C06), so `g`
may be near 1 at 121,808. Then BS-08 costs nothing and gains nothing; BS-04 measures `g` first.

### 3.3 Sliced int8 GEMMs (BS-06): the weights are already one exact digit
A Q8_0 weight is one int8 times a per-32-block f16 scale. Write each 32-block of the f32 activation
row as `s (x1 2^21 + x2 2^14 + x3 2^7 + x4)`, four balanced 7-bit digits. Each `sum q.xi` over a
32-block is exact in int32, and the block result is recombined in f32 in the epilogue lemur's
`q8_mma_tile` already has. Because only one operand is sliced, the product count is the slice
count, **4, not the 6-10 of the Ozaki scheme** with two sliced operands (acquire-2 cards 4, 5, 23).
Four slices carry 28 bits against f32's 24, so a block with one massive activation still gives its
small entries f32-class resolution (three slices do not: 21 bits). 243.8 / 4 = 61 TOPS-equivalent
at the clock; at half of that, 30 TFLOP/s against the measured 10.9 (arith).
The router stays f32: top-8 is discontinuous.
Phenomenon: positional notation.

### 3.4 Wavefront prefill (BS-07): the card never waits for the CPU
Chunk `c+1` at layer `L` needs only layer `L`'s K and V for chunks `<= c`, which exist as soon as
chunk `c` has passed layer `L`'s projections. So (chunk c, layer L+1) and (chunk c+1, layer L) are
independent, and the card can attend for one while the CPU runs the other's CPU experts. Rows are
chunk-invariant to the bit (`qwen3.rs` test at ~4950), so this is bit-exact. It hides the measured
11.8 s of card idle at 65k (22 s at 121,808 by proportion, arith) under attention.
Phenomenon: the hyperplane (wavefront) method for loop nests with dependences on two axes.

### 3.5 Decode: one stream, live values only (BS-09, BS-10)
- **To bandwidth.** G25 reads at 603 GB/s. Remaining shape changes: K and V of a position
  co-located (one stream and one TLB walk instead of two); 32-byte loads; 164 equal-work CTAs
  (two an SM) with the merge done by the last CTA instead of a combine launch (Lean Attention,
  acquire-1 C04; Stream-K, C23). 19.8 -> 14.1 ms a token at 121,808 (arith, if INV-1 gives 850).
- **Live V.** A decode token must read every K (124.6 MB a layer) to know the scores, but it need
  not read a V block whose total weight, for all 8 query heads that share the KV head, is below
  f32 resolution. A first tiny pass over the sink and the last 1,024 positions gives a lower bound
  on each head's max; a block's test against a lower bound is conservative. Bytes a layer:
  124.6 + (1 - f) 124.6 MB. Exact within f32 rounding; f is a census number (BS-04).
  Phenomenon: Boltzmann occupancy again; the kernel shape is SpAtten's "fetch the rest only if the
  coarse read says so" (acquire-2 card 18), made certified instead of heuristic.

### 3.6 Lossy science, made exact by a verifier (BS-12)
Greedy-verified drafting keeps text identical by construction, and at 121,808 the regime favours it:
a verify of several rows can read the 11.98 GB of KV (computed: 96 KiB × 121,820 tokens held) **once**, so attention per accepted token is
14.1 / (accepted run) ms (arith). lemur ships prompt-lookup drafting, off by default "because on the
30B it decodes at half the speed of one token at a time" (`main.rs:86`); that is a short-context
judgement. Stage two makes every lossy long-context idea the acquirers carded STRICT-legal **as a
draft**: a 30B pass over a retrieved 4k-token slice of the KV (TriForce: acceptance 0.92-0.99 at
120k against 0.05 for a window draft on needles; acquire-3 card 6), chosen by chunk-mean keys
(1.6% of the KV bytes, arith in that card).
Phenomenon: Amdahl's law with a moving bottleneck (MagicDec, acquire-3 card 5).

---

## 4. Invariant ledger, extended

INV-1-INV-20 are in `scope-strict.md` section 2. Changes and additions:

| id | assumption | status | probe |
|---|---|---|---|
| INV-9 | no clock or power throttling | **answered in part**: 1,410-1,500 MHz under load (measured), 86% of the rated boost clock. Every compute floor in the brief is 14% optimistic | clocks and power sampled through a 121,808 prefill (BS-02) |
| INV-11 | tensor rates | **closed by source**: 142 / 71 / 284 for f16-acc / f32-acc / int8 (whitepaper Table 9, acquire-1 C07). The brief's 82 s is the f32-accumulate floor, 95.5 s at the clock | the microbench confirms the 2:1 ratio on the card (BS-02) |
| INV-15 | prefill attention share | **measured at 65k**: 69%. Copies are 2.3 s of 168.3, so scope SB5 (layer-major prefill) is falsified by its own falsifier | same breakdown at 121,808 and 16k (BS-15) |
| INV-21 | STRICT's text survives only bit-equal sums | bracketed, never measured: 1.17e-6 kept text, 4.9e-4 did not | flip rate against injected relative error (BS-02) |
| INV-22 | a chained `mma` accumulator rounds like an FMA chain | code-read: 7,606 chained steps a row at 121,808; rounding mode on sm_86 unknown | Fasi's tests on `m16n8k16`; chained against per-tile fold (BS-02) |
| INV-23 | G14's text change came from the f16 inputs | never split three ways: Q to f16, P to f16, the chain | three builds on wide_text (BS-02) |
| INV-24 | the rival's first token is attention-bound, so the attention floor is the comparison | **refuted by its own scaling**: 58-77% linear | none needed |
| INV-25 | a verify of k rows reads the KV once | UNVERIFIED; the verify keeps decode's bits, which suggests decode's kernel per row | count KV bytes read per verify at 121,808 (BS-12's first step) |
| INV-26 | attention at 121,808 is concentrated enough for tiers and live V | unprobed; C06 predicts flattening | BS-04 |
| INV-27 | lemur's f16 tensor kernel runs at 43-61 TFLOP/s | only bounded: warp 1's 135.7 s at 121,808 gives >= 42.9 if all of it were attention | nsys of the warp-1 65k prefill (BS-02) |
| INV-28 | lemur's 16k and 32k rows | no figure on current main | BS-15 |
| INV-29 | CPU experts at long decode cost 0.117 ms each, additively | cannot be: 197 uses x 0.117 = 23.0 ms exceeds the whole 19.8 ms non-attention token (arith on measured parts) | the timeline of BS-03 |
| INV-30 | coarse PV is always text-moving | one counter-sample: the rival's PV accumulates in f16 and flushes exp below -20 (acquire-1 C01), and its 16 tokens on the 121,700-token copy equal lemur STRICT's (measured) | BS-02's split says whether P needs the low term at all |
| INV-31 | the decode partial buffers stay allocated under G25 | UNVERIFIED; they are 1.52 GB = 303 experts at 121,808 (arith) | read the allocation after BS-01 (BS-11) |

---

## 5. Checked and closed (with the number that closed each)

- **SB8, f32 SIMT attention at SGEMM-class efficiency.** 30.6 TFLOP/s is the FP32 peak at the
  measured clock; 121,808 needs 34.3. LONG's prefetch prototype moved 2.2% against a 15% bar (measured).
- **SB5, layer-major prefill.** Link copies are 2.3 s of 168.3 s at 65k (measured).
- **Box-bound block skipping as the main skip test (SB3 as scoped).** A 128-channel min/max box sums
  128 worst cases; acquire-3 card 1 expects it to prune nothing at a 2^-25 line. BS-08's coarse
  scores replace it; the box survives only as an optional pre-filter if BS-04 shows it fires.
- **Strassen on the QK tile.** One level saves 12.5% of the products, but its operands are sums of
  K tiles, which are no longer f16-exact: it forfeits the property 3.1 is built on.
- **Ozaki II (CRT) for the GEMMs.** 6-8 int8 products for fp32 (acquire-2 card 23) against 4 slices here.
- **3xTF32.** TF32 is 35.6 dense on GA102: 11.9 effective, below the FP32 pipe (acquire-1 C11).
- **Gorilla, ndzip, nvCOMP for the KV.** Stream codecs at 1-20 GB/s against an 850 GB/s need
  (acquire-2 cards 9-11, 25).
- **Palu, ShadowKV, DuoAttention, MagicPIG, CommVQ as STRICT kernels.** Lossy; they enter STRICT only
  as drafts (3.6).

---

## 6. What a probe result changes

- BS-02 budget above ~1e-4: the low terms of BS-05 are unnecessary for P or for Q; attention drops
  to 2.0-2.5 units and the 121,808 row is won by BS-05 alone.
- BS-02 budget below ~1e-6: tiers (BS-08) have no coarse tier; only SKIP remains. G25 at STRICT
  (BS-01) needs its full witness more than ever.
- Chain shown to be the mover (INV-22): the per-tile fold alone may make the existing f16 kernel
  STRICT at long length. That would be the cheapest possible outcome: STRICT's 121,808 first token
  falls under ~237 s (warp 1's 135.7 s plus STRICT's own 101 s of non-attention, an upper bound).
- BS-04 fine fraction near 1 and V skip near 0: BS-08 and BS-10 are dropped unbuilt.
- INV-1 read ceiling under 700 GB/s: BS-09 is dropped; G25 is already at the card's rate.

---

## 7. LANE ITEMS

Proof for every STRICT item unless it says otherwise: **One RTX 3090 run from ready against previous main,
wide_text 0/25 changed plus the long needle set identical.** Order is the order to take them.

### BS-01 · Stream decode attention becomes the default (G25 under the text rule)
- **Lane**: LONG.
- **Operation**: STRICT decode attention, `attn_partial_t` + `attn_combine` replaced by the stream
  kernel at level 0; the verify path with it.
- **FEATURE** · A long-document answer in the default mode streams at about twice today's speed.
- **STORY** · A person asks a question about a 120,000-token document without any speed flag and
  reads the answer at 20 tokens a second instead of 11.
- **VALUE** · The default mode stops being the slow one on long documents: the 65k decode row is won
  and the 121,808 row is level.
- **Expected gain**: 10.8 -> 20.0 tok/s at 121,808 and 18.7 -> 30.9 at 65k (measured at warp 1,
  DECISIONS, where decode differs only in this kernel; the STRICT figure itself is unmeasured).
- **Falsifier**: one differing token on wide_text or on the long needle set at 256 tokens.
- **Proof**: the standard proof, with decode A/B/A/B at 65k and 121,808.

### BS-02 · The text budget and the three-way split (probes)
- **Lane**: TUNE.
- **Operation**: four short card runs. (a) Flip rate on wide_text and the long needles against a
  relative error injected into the attention output at 1e-7 ... 1e-3, on a probe branch that does
  not land. (b) The f16 tensor kernel split three ways: Q to f16 only; P to f16 only; chained
  accumulator against per-tile fold. (c) `mma` microbench (f16 to f32, f16 to f16, s8 to s32) and
  Fasi's rounding tests on `m16n8k16`. (d) nsys of the warp-1 65k prefill, with clocks and power
  sampled each second.
- **FEATURE** · None. Unblocking for BS-05, BS-06, BS-08.
- **STORY** · Once it lands, LM_RUNTIME can size the STRICT attention kernel (which operands need a
  low term, and whether the fold alone is enough) before writing it.
- **VALUE** · Avoids building a 3-unit kernel where a 2-unit one keeps the text, or a 2-unit one
  that cannot.
- **Expected gain**: none itself. It selects, for the 121,808 first token, between 244-304 s (every tile
  fine) and under ~237 s if the fold alone keeps the text (upper bound: warp 1's whole 135.7 s,
  measured, plus STRICT's 101 s of non-attention, arith).
- **Falsifier**: the flip rate is not monotone in the injected error; then the budget is not a
  number and every item keeps its own full witness.
- **Proof**: four records with their commands; no text proof (nothing lands).

### BS-03 · The 10 ms a decode token spends where no bench looks
- **Lane**: TUNE.
- **Operation**: one traced decode token at 121,808 with the stream kernel on and off; then the fix
  the timeline names (serial CPU experts, a per-layer synchronize, or the kernel in place).
- **FEATURE** · The long-document answer streams at what its kernels can do.
- **STORY** · A person reading a 120,000-token answer gets ~25 tokens a second instead of 20.
- **VALUE** · Takes the 121,808 decode row from level with the rival to clearly ahead.
- **Expected gain**: 50.0 -> 39.5 ms a token (arith: 0.41 ms x 48 measured + 19.8 ms measured at
  the 120k expert room, against 50.0 measured).
- **Falsifier**: the timeline accounts for the 50 ms with no idle and no duplicated work.
- **Proof**: the timeline before and after; the standard proof if code changes.

### BS-04 · One dump, five censuses
- **Lane**: QUANTIZER (CPU arithmetic), on a KV and query dump LONG takes at 65k and 121,808.
- **Operation**: offline, per layer and KV head, for sampled query tiles: (1) fine fraction `g` of
  key tiles at coarse budgets 1e-4, 1e-3, 1e-2 of the row mass; (2) SKIP fraction at 2^-25;
  (3) decode V-block skip fraction with the 8 query heads united; (4) where the row max lies (sink,
  last 1,024, elsewhere); (5) f16 exponent histogram of K and V per column.
- **FEATURE** · None. Unblocking for BS-08, BS-10, BS-14.
- **STORY** · Once it lands, three kernels are built or dropped on a number instead of a paper's
  model.
- **VALUE** · Prevents building tiers for a model whose long-context attention is flat.
- **Expected gain**: none itself.
- **Falsifier** (of the items it gates): g > 0.7 kills BS-08's coarse tier; V skip < 0.2 kills
  BS-10; more than 2% of values outside a 3-bit exponent window kills BS-14.
- **Proof**: the five tables; no text proof.

### BS-05 · fp32-faithful attention on the tensor cores (double-f16)
- **Lane**: LM_RUNTIME.
- **Operation**: 30B STRICT prefill attention: `attn_flash_h` replaced by `attn_mma_body` with the
  Q and P low terms of 3.1 (f16 accumulate for the low products), and a per-key-tile fold.
- **FEATURE** · The default mode reads a long document on the tensor cores.
- **STORY** · A person hands lemur a 65,000-token document with no flag and gets the first token in
  about 100 s instead of 168 s, with the same answer.
- **VALUE** · The 65k first-token row is won in STRICT; the 121,808 row moves from 1.86x behind to
  about level.
- **Expected gain**: attention 116.4 -> 41-59 s at 65k and ~402 -> 143-203 s at 121,808 (arith:
  3 units of work at a single-term kernel rate of 43-61 TFLOP/s, INV-27).
- **Falsifier**: wide_text moves with both low terms on and the fold in; or the kernel measures
  under 24 TFLOP/s on a late 65k chunk.
- **Proof**: the standard proof, plus first-token A/B at 65k and 121,808.

### BS-06 · STRICT GEMMs on the int8 tensor cores, four exact slices
- **Lane**: LM_RUNTIME (card kernel); QUANTIZER for the VNNI form used by CPU experts.
- **Operation**: `gemm_tile` and the expert GEMMs in STRICT prefill, as in 3.3. Router untouched.
- **FEATURE** · The default mode's matrix work runs on the integer tensor cores without rounding
  the activations to 8 bits.
- **STORY** · A person's long prompt, and their 4,000-token prompt, reach the first token sooner
  with identical text.
- **VALUE** · Removes the second-largest block of every long first token, and the largest block of
  the short rows' card time.
- **Expected gain**: GEMMs 32.8 -> 11.9 s at 65k (measured base), 61 -> 22 s at 121,808 (arith),
  at 30 TFLOP/s = half of 243.8 / 4.
- **Falsifier**: wide_text moves at four slices; or the sliced tile runs under 1.5x the f32 tile at
  64 rows.
- **Proof**: the standard proof, plus the 1,008 and 3,840 rows re-timed.

### BS-07 · Wavefront prefill: attention for the next chunk while the CPU finishes this one
- **Lane**: TUNE.
- **Operation**: the prefill loop over (chunk, layer), reordered along anti-diagonals so a chunk's
  CPU experts overlap the next chunk's card work (3.4).
- **FEATURE** · The card does not idle during a long prompt.
- **STORY** · A person's 65,000-token prompt reaches its first token about 12 s sooner, bit for bit
  the same.
- **VALUE** · Hides the CPU-expert time that the long-context expert room makes unavoidable.
- **Expected gain**: up to -11.8 s at 65k (the measured idle), -22 s at 121,808 (arith by proportion).
- **Falsifier**: the idle at 65k stays above 6 s; or two chunks' temporaries do not fit beside the
  KV at 121,808.
- **Proof**: bit-equal logits against previous main on the chunk-invariance shapes, then the
  standard proof.

### BS-08 · Tiered-precision attention
- **Lane**: LM_RUNTIME.
- **Operation**: BS-05's kernel with SKIP / COARSE / FINE per key tile under an online mass budget (3.2).
- **FEATURE** · The default mode spends fine arithmetic only on the part of a document a row
  actually attends to.
- **STORY** · A person's 120,000-token document reaches its first token in about 150-190 s, with
  the same answer, against the rival's 270 s.
- **VALUE** · STRICT's long first token approaches the lossy level's.
- **Expected gain**: attention work 3 -> 2 + g units; at g = 0.2, 143-203 -> 105-149 s at 121,808
  (arith). **UNVERIFIED** until BS-04 gives g.
- **Falsifier**: BS-04's g above 0.7 at the budget BS-02 allows; or any text change.
- **Proof**: the standard proof; an audit mode recomputes a sample of COARSE and SKIP tiles finely
  and counts bound violations (must be 0).

### BS-09 · Decode attention to the card's bandwidth
- **Lane**: LONG.
- **Operation**: the stream kernel's stage two (3.5): co-located K|V, 32-byte loads, equal-work
  CTAs, in-kernel merge.
- **FEATURE** · Long-document decode reads the cache as fast as the memory allows.
- **STORY** · A person's 120,000-token answer streams at about 30 tokens a second.
- **VALUE** · A clear lead on both long decode rows in the default mode.
- **Expected gain**: 19.8 -> 14.1 ms of attention a token at 121,808; 10.7 -> 7.6 ms at 65k
  (arith, 603 -> 850 GB/s).
- **Falsifier**: a pure 32-byte read kernel over the same cache measures under 700 GB/s (INV-1).
- **Proof**: the standard proof, decode A/B/A/B.

### BS-10 · Live-V decode
- **Lane**: LONG.
- **Operation**: stream kernel in two phases a CTA: all K, then V only for blocks above f32
  resolution for at least one of the 8 query heads (3.5).
- **FEATURE** · A decode token does not read values it would multiply by zero.
- **STORY** · A person's long-document answer streams faster the more focused the model's attention is.
- **VALUE** · Pushes long decode under the "read everything" floor without changing a bit that matters.
- **Expected gain**: KV bytes x (1 - f/2); at f = 0.5, -3.5 ms a token at 121,808 (arith).
  **UNVERIFIED** until BS-04.
- **Falsifier**: BS-04's V skip under 0.2.
- **Proof**: the standard proof; the audit mode of BS-08 on skipped blocks.

### BS-11 · Give the long-context VRAM back to the experts
- **Lane**: TUNE.
- **Operation**: after BS-01, free the decode partial buffers (1.52 GB at 121,808 if still
  allocated, INV-31) and any prefill temporaries before the expert cache is sized for decode.
- **FEATURE** · More experts stay on the card during a long-document answer.
- **STORY** · A person's 120,000-token answer runs fewer experts on the CPU.
- **VALUE** · Narrows the 3.5 ms a token that the smaller expert room costs (measured: 50.5 against
  61.5 tok/s at short context).
- **Expected gain**: ~0.5 ms a token (arith: 1.5 of the ~11 GiB lost, linear in room). Small.
- **Falsifier**: the buffers are already freed; or CPU expert choices at 121,808 do not fall.
- **Proof**: CPU-expert counts before and after; the standard proof.

### BS-12 · Verified drafting that pays at long context
- **Lane**: LM_RUNTIME (kernel and loop); TUNE for the verify's experts.
- **Operation**: (1) a verify of k rows reads the KV once (stream kernel with k query rows);
  (2) prompt-lookup drafting on by default above a context length where it measures faster;
  (3) a 30B draft over a retrieved 4k-token KV slice, verified in full.
- **FEATURE** · On long documents the default mode drafts and checks several tokens for one read of
  the cache.
- **STORY** · A person asking for a quote or a summary of a 120,000-token document gets it at a
  multiple of the plain decode speed, with exactly the plain decode's text.
- **VALUE** · The one route past the bandwidth floor that is exact by construction.
- **Expected gain**: attention per accepted token 14.1 -> 5.6 ms at 2.5 accepted a verify (arith).
  Total gain **UNVERIFIED**: the expert union of a k-row verify at 52% CPU experts is unmeasured.
- **Falsifier**: under 1.5 accepted tokens a verify on the long needle and summary set; or a 4-row
  verify over 1.6x a 1-row step at 121,808.
- **Proof**: the standard proof with drafting on against drafting off; acceptance printed beside
  every speed.

### BS-13 · CPU experts keep their own SwiGLU
- **Lane**: QUANTIZER.
- **Operation**: `decode_cpu_experts`: SwiGLU on the CPU, removing two uploads, a download and a
  synchronize per MoE layer (scope SB7).
- **FEATURE** · A CPU expert no longer makes a round trip to the card mid-computation.
- **STORY** · A person's long-document answer loses a few milliseconds a token of waiting.
- **VALUE** · Matters only where half the experts run on the CPU, which is exactly the 121,808 row.
- **Expected gain**: 1.5-3 ms a token (arith on assumed latencies, UNVERIFIED; BS-03's timeline prices it).
- **Falsifier**: the round trip is under 0.5 ms a token in BS-03's timeline.
- **Proof**: the standard proof.

### BS-14 · Lossless KV packing
- **Lane**: LONG.
- **Operation**: fixed-rate exponent-window packing of the f16 cache with an escape list (scope SB6),
  unpacked inside the stream kernel.
- **FEATURE** · The cache holds the same f16 values in fewer bytes.
- **STORY** · A person's long-document answer reads less memory per token and keeps more experts on
  the card.
- **VALUE** · A few percent on the row lemur is furthest behind on, bit-exact.
- **Expected gain**: f16 has 5 exponent bits, so 1-2 bits of 16: 6-12%, **not the 19% scoped**
  (acquire-2 card 24: published ratios are bf16). 0.9-1.7 ms a token and 0.7-1.3 GiB at 121,808 (arith).
- **Falsifier**: BS-04's exponent census (over 2% escapes at a 3-bit window).
- **Proof**: every value of a real 121,808 cache round-trips; the standard proof.

### BS-15 · The 16k and 32k rows, measured on current main
- **Lane**: LONG.
- **Operation**: lemur only (the rival's figures are recorded): first token and its breakdown on
  the 16,245 and 32,640 needles, and the same breakdown at 121,808.
- **FEATURE** · None. Unblocking for the 16k and 32k board rows.
- **STORY** · Once it lands, the lead can say which of BS-05, BS-06, BS-07 or Part A's G01-G07 the
  16k row is waiting for; today the last figure is two prefill generations old.
- **VALUE** · Stops the two shorter long rows being planned from a stale number.
- **Expected gain**: none itself. Arith says attention is only 7.2 s at 16k, so that row is a
  linear-term row and belongs to BS-06, BS-07 and Part A.
- **Falsifier**: n/a (a measurement).
- **Proof**: records with their sha and placement.

**Dependency order.** BS-01, BS-02, BS-03, BS-15 start at once. BS-04 needs one dump. BS-05 follows
BS-02; BS-08 follows BS-05 and BS-04. BS-06 and BS-07 are independent of the attention work.
BS-09 follows BS-01; BS-10 follows BS-09 and BS-04. BS-11 follows BS-01. BS-12 follows BS-01.
BS-13 follows BS-03. BS-14 follows BS-04 and BS-09.

**Top five by expected gain:** BS-01, BS-05, BS-06, BS-08, BS-09.
