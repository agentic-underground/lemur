[Saturation](README.md) / **RTX 3090 + Core i9-13900F**

# RTX 3090 + Core i9-13900F: the card and the CPU together

One RTX 3090 (24 GB) with a Core i9-13900F and 128 GB of RAM. This is how lemur runs the 30B by
default. The card holds as many experts as fit beside the cache, and the CPU runs the experts it
does not hold, reading them from RAM. The two read at the same time, so the ceiling is the slower of
the two, not their sum.

## 1. The limits

| limit | figure | how it is known |
|---|---|---|
| the card's memory read | 886.8 GB/s | MEASURED; see [one RTX 3090](rtx-3090.md) |
| PCIe, host to card | 12.40 GB/s pinned | MEASURED; see [one RTX 3090](rtx-3090.md) |
| system RAM read | **89.6 GB/s** | SPEC: Intel's rated maximum for the Core i9-13900F. The installed memory's own rate is not yet measured, and may be lower |
| the CPU's multiply rate | not yet known | to be measured; until then this page gives no CPU prompt floor |

## 2. The best split

Put a share of each token's expert bytes on the card and the rest on the CPU. The card reads the
weights it holds and the whole cache; the CPU reads the rest from RAM. The best split is the share at
which both finish together, and that time is the ceiling. Because the cache lives on the card, the
best split moves toward the CPU as the context grows.

| context | best split: expert bytes on the card | ceiling | the card alone, every expert resident | achieved, STRICT | share | unused |
|---|---|---|---|---|---|---|
| 240 tokens | 84.5% | 3.33 ms, **299.9 tok/s** | 272.4 tok/s | 105.0 tok/s | **35.0%** | 6.19 ms a token, 194.9 tok/s |
| 1,008 tokens | 84.1% | 3.41 ms, 293.1 tok/s | 266.2 tok/s | 98.4 tok/s | 33.6% | 6.75 ms, 194.7 tok/s |
| 65,498 tokens | 53.9% | 9.90 ms, 101.0 tok/s | 91.7 tok/s | 41.8 tok/s | 41.4% | 14.02 ms, 59.2 tok/s |
| 121,820 tokens | 27.5% | 15.57 ms, **64.2 tok/s** | 58.3 tok/s | 28.85 tok/s | **44.9%** | 19.09 ms, 35.4 tok/s |

**The CPU raises the ceiling at every length**, by 10% after 240 tokens and 10% at 121,700. The split
assumes the card can hold its share of the experts a token chooses. RAM bandwidth is SPEC, so these
ceilings may be high.

Achieved: the [bench](../bench.md) STRICT tables of 2026-12-16 (240 and 1,008) and 2026-12-17 (65k
and 121,700), at lemur's own fit.

## 3. At lemur's measured placement

The 2026-12-17 run records where each expert choice went. Each term below is that share of the
bytes, read at its own rate.

| context | the card's reads | copies over the link | the CPU's reads from RAM | ceiling, overlapped | if they ran one after another | achieved |
|---|---|---|---|---|---|---|
| 65,498 tokens | 10.61 ms | 3.4 experts: 1.37 ms | 49.0 experts: 2.74 ms | 94.3 tok/s | 67.9 tok/s | 41.8 tok/s, 44.3% |
| 121,820 tokens | 16.62 ms | 4.5 experts: 1.82 ms | 89.2 experts: 4.99 ms | 60.2 tok/s | 42.7 tok/s | 28.85 tok/s, 47.9% |

At lemur's placement the card's own reads are the longest term. The CPU's share costs it under a
third of that.

## 4. The first token

The card's floors are on [one RTX 3090](rtx-3090.md): at 121,700 tokens, 86.9 s of compute and
138.5 s of expert copies over the link, against 218.7 s achieved. The CPU also ran 103,467 expert
choices of that prompt. Its floor needs the CPU's multiply rate, which is not yet measured.

## 5. The leads

| where | the gap | what it implies |
|---|---|---|
| 30B decode after 240 | 35.0% of the split ceiling, 6.19 ms a token unused | short decode is far from both bandwidths: the time is not reading |
| 30B decode at 121,700 | 44.9% of the split ceiling | the cache read on the card is the longest term, so long decode is cache-read bound |
| the split itself | 27.5% of expert bytes on the card is best at 121,700, against 75.6% of choices lemur kept there | moving experts to the CPU shortens the card's term, but only from 16.62 to 15.57 ms at best |
| system RAM | SPEC, unmeasured | measuring it moves every ceiling on this page |
