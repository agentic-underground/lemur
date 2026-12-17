# How lemur is fast

[README](../README.md) · [placement](placement.md) · [bench](bench.md) · **how it is fast**

This page explains how lemur gets its speed: how it moves a model's experts to the graphics card,
how it cuts the fixed cost of each job it hands the card, and how it keeps the CPU's caches warm.
Every technique here runs in STRICT, lemur's default mode, and leaves the text unchanged. The
measurements behind each one are in [bench](bench.md).

## Experts stream to the card, and the work overlaps

Qwen3-30B-A3B has 6,144 experts. A token uses 8 per layer. They do not all fit on a 24 GB card, so
lemur sends each one as a prompt asks for it.

<p align="center">
  <img src="expert-streaming.svg" alt="Expert streaming. Each expert is repacked on every CPU core into one of six reused page-locked slots while the previous expert's copy is still crossing PCIe. The card computes each expert while the next ones are still being copied." width="100%">
</p>

Each expert is repacked on every core, into memory the card reads directly. The next repack starts
while the last copy is still on the wire.

Experts that only a few tokens want never make the trip. On a short prompt they run on the CPU, bit
for bit as the card would. The whole answer arrives 4–12% sooner and the card holds 3.6–5.5 GB less.

The card does not wait for the copies either. It runs each expert while the next ones are still
crossing, through a ring of page-locked buffers on a copy stream of their own. The 30B's first token
comes sooner once the model is loaded, with the text unchanged: 0 of 29 test prompts differ.

## Decode keeps the card's spare room working

While there is room on the card, a thread of its own copies experts there in the background, the
ones decode has been running on the CPU first. On one RTX 3090, after a 1,008-token prompt, the 30B
decodes 87.9 tok/s with this copier, against 69.3 on the build before it: 1.27× faster, with the
text byte for byte the same. Decode runs 2,063 expert choices on the CPU, against 5,816.

On long documents and on a 12 GB card the room is already full when decode starts, so the copier
has nothing to copy there.

## A large context lends its unused room to experts

Until the reply has written into it, the attention cache that `--ctx` sets aside is lent to experts,
and handed back as the reply grows. On one RTX 3090, a chat-shaped run with `--ctx 33792` and a
400-token answer to the 1,008-token prompt decodes 99.4 tok/s with the loan, against 84.9 on the
build before it: 1.17× faster, with the text byte for byte the same. Decode runs 3,630 expert
choices on the CPU, against 7,997.

## A run of experts shares one launch

Every job handed to a graphics card has a fixed cost. Launched one expert at a time, a long 30B
prompt pays it once per expert, in every layer.

<p align="center">
  <img src="joined-launches.svg" alt="Today each expert's gate and up matrices were separate launches; joined, a run of up to 16 experts is one launch. Measured on a 1,064-token prompt: 4,864 ms before, 4,351 ms joined, 1.118 times faster, text identical." width="100%">
</p>

lemur launches a run of up to 16 experts as one job. Same sums, same order, same text. On a
1,064-token prompt that is **1.118× faster** than one launch per expert: 4,351 ms against 4,864.

## CPU attention takes one pass over the scores

Three separate passes over a prompt's scores (scoring, normalising, then using them) push the scores
out of the cache each time, and wait for every thread to finish.

<p align="center">
  <img src="attention-fusion.svg" alt="CPU attention fusion. Before: three parallel regions per layer for scores, softmax and weighted sums. Now: one region, in which each task scores, softmaxes and sums its own rows while they are still in cache. The bits are the same." width="100%">
</p>

lemur has each task score its rows, normalise them and use them while they are still warm. One
pass, identical bits. On a chip with many efficiency cores, lemur also reads the prompt on every core
and decodes on the fast ones. On the CPU it reads a 264-token prompt 1.19× faster than OpenVINO
GenAI.

## Compiled kernels are kept between launches

lemur compiles its card kernels at its first launch and keeps them in a cache of its own. On
Qwen3-0.6B a first launch reaches its first token in 5.8 to 5.9 s, kernels compiled at launch. A
repeat launch reads them from the cache: 0.68 to 0.78 s from spawning the container to the first
token. That includes the container's start, and starting a container with the card and lemur's
launch flags takes about 0.44 s of it by itself.

## More of the same discipline

- One CUDA graph replays the whole forward pass for every token.
- Q, K and V share a launch. Gate and up share another.
- A small model's prompt matrices run as int8 on the tensor cores, with the text unchanged.
- The next token is picked on the card. Four bytes come back, not the logits.
