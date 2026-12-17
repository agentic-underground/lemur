[Saturation](README.md) / **RTX 3090 + Core i9-13900F**

# RTX 3090 + Core i9-13900F: the card and the CPU together

With the CPU running the experts the card does not hold, the 30B's ceiling rises by about 10%, to
299.9 tok/s after 240 tokens and 64.2 at 121,808. STRICT reaches 33.4% to 44.9% of it (indicative,
one run, a sweep of lemur's main on 2026-12-17). The gap is not in the split: at lemur's placement
the card's own reads are the longest term.

One RTX 3090 (24 GB) with a Core i9-13900F and 128 GB of RAM. This is how lemur runs the 30B by
default. The card holds as many experts as fit beside the cache, and the CPU runs the experts it
does not hold, reading them from RAM. The two read at the same time, so the ceiling is the slower of
the two, not their sum.

## 1. The limits

The card's rates are measured; the RAM rate is the datasheet's, so every ceiling here may be high.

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

**The CPU raises the ceiling at every length**, by 10% at 240 tokens and 10% at 121,808. The split
assumes the card can hold its share of the experts a token chooses.

> [!NOTE]
> Tokens a second, higher is faster. RAM bandwidth is SPEC, so these ceilings may be high. Achieved:
> indicative, one run, the sweep of lemur's main on 2026-12-17 at lemur's default fit; the 1,008-token
> row is the chat-formatted prompt.

| context | best split: expert bytes on the card | ceiling, ms | ceiling, tok/s | the card alone, every expert resident | achieved, STRICT | share | unused, ms a token | unused, tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 240 tokens | 84.5% | 3.33 | 299.9 | 272.4 tok/s | 104.2 tok/s | **34.7%** | 6.27 | 195.7 |
| 1,008 tokens | 84.1% | 3.41 | 293.1 | 266.2 tok/s | 97.9 tok/s | 33.4% | 6.80 | 195.2 |
| 65,498 tokens | 53.9% | 9.90 | 101.0 | 91.7 tok/s | 42.0 tok/s | 41.6% | 13.91 | 59.0 |
| 121,820 tokens | 27.5% | 15.57 | 64.2 | 58.3 tok/s | 28.8 tok/s | **44.9%** | 19.15 | 35.4 |

## 3. At lemur's measured placement

At lemur's placement the card's own reads are the longest term, and the CPU's share costs it under a
third of that. §2 asks what the best possible split allows; this section asks what lemur's own split
allows. Each gives a share for the same run, 44.9% and 47.8% at 121,808.

The sweep's run records where each expert choice went: lemur kept 75.6% of a token's choices on
the card at 121,808 tokens. Each term below is that share of the bytes, read at its own rate.

| context | the card's reads | copies over the link | the CPU's reads from RAM | ceiling, overlapped | if they ran one after another | achieved |
|---|---:|---|---|---:|---:|---|
| 65,498 tokens | 10.61 ms | 3.4 experts: 1.37 ms | 49.0 experts: 2.74 ms | 94.3 tok/s | 67.9 tok/s | 42.0 tok/s, 44.5% |
| 121,820 tokens | 16.62 ms | 4.5 experts: 1.82 ms | 89.2 experts: 4.99 ms | 60.2 tok/s | 42.7 tok/s | 28.8 tok/s, 47.8% |

## 4. The first token

The card's floors are on [one RTX 3090](rtx-3090.md): at 121,808 tokens, 86.9 s of compute and
138.5 s of expert copies over the link, against 219.4 s achieved. Over that run, prompt and 255
decoded tokens together, the CPU ran 103,470 expert choices, 22,757 of them in decode. Its floor needs the CPU's multiply rate, which is not yet measured.

## 5. The leads

Long decode is bound by the cache read on the card; short decode is far from both bandwidths.

| where | the gap | what it implies |
|---|---|---|
| 30B decode after 240 | 34.7% of the split ceiling, 6.27 ms a token unused | short decode is far from both bandwidths: the time goes somewhere other than reading bytes |
| 30B decode at 121,808 | 44.9% of the split ceiling | the cache read on the card is the longest term, so long decode is cache-read bound |
| the split itself | 27.5% of expert bytes on the card is best at 121,808, against 75.6% of choices lemur kept there | moving experts to the CPU shortens the card's term, but only from 16.62 to 15.57 ms at best |
| system RAM | SPEC, unmeasured | measuring it moves every ceiling on this page |
