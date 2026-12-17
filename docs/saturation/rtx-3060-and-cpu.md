[Saturation](README.md) / **RTX 3060 + Core i5-12600K**

# RTX 3060 + Core i5-12600K: the 12 GB card and the CPU together

On an RTX 3060 with a Core i5-12600K, STRICT reached 38.0% of the 30B's split ceiling of
134.1 tok/s. That run is from an older build, and **every limit here is SPEC until it is measured.**

One RTX 3060 (12 GB) with a Core i5-12600K and 64 GB of RAM. As on the RTX 3090, the card holds the
experts that fit and the CPU runs the rest from RAM, both reading at once.

## 1. The limits

| limit | figure | how it is known |
|---|---|---|
| the card's memory read | 360 GB/s | SPEC; see [RTX 3060](rtx-3060.md) |
| system RAM read | **76.8 GB/s** | SPEC: Intel's rated maximum for the Core i5-12600K. The installed memory's own rate is not yet measured |
| the CPU's multiply rate | not yet known | to be measured |

## 2. Decode: the best split

The method is the one on [RTX 3090 + Core i9-13900F](rtx-3090-and-cpu.md#2-the-best-split):
the share of expert bytes on the card at which the card and the CPU finish together.

> [!NOTE]
> Achieved: the [bench](../bench.md) race on this card of 2026-12-08, with 8 GiB of experts on the
> card (27.9% of all experts), median of 5. It is the latest timed run on this card, from an older
> build, so the share on current main is not yet known. The best split's 70.2% is a share of the
> expert bytes a token chooses; the 27.9% is a share of all 6,144 experts.

| | best split: expert bytes on the card | ceiling, ms | ceiling, tok/s | achieved, tok/s | achieved, ms | share | unused, ms a token | unused, tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B, a short prompt | 70.2% | 7.46 | 134.1 | 50.9 | 19.65 | **38.0%** | 12.19 | 83.2 |

## 3. The leads

| where | the gap | what it implies |
|---|---|---|
| 30B decode | 38.0% of the split ceiling, 12.19 ms a token unused | the oldest figure on these pages: a run on current main comes first |
| every limit | SPEC | measuring the card, its link and the RAM sets the real ceiling |
