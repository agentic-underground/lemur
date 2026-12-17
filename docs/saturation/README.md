# Saturation: how close lemur runs to each machine's limits

On the latest run of each configuration, lemur reaches between 15.6% and 52.7% of what each machine allows. The highest share is Qwen3-0.6B
decoding on a Core i9-13900F alone, against a RAM rate taken from the datasheet. The lowest are WARP
levels 4 to 10 on one RTX 3090 at 121,700 tokens: they reach 15.6–18.0% of their own ceilings. The 3090
figures for STRICT and levels 1 to 7 are indicative, one run, from a sweep of lemur's main on 2026-12-17.

Every machine has hard limits: how fast its graphics memory reads, how fast its PCIe link copies, how
fast its system RAM reads and how fast its cores multiply. With lemur's current algorithms, data
types and kernels, those limits set the fastest a model could possibly run there. These pages work
out that ceiling for each configuration. Then they show how much of it STRICT, lemur's default mode,
and each opt-in [WARP level](../warp/README.md) reach.

**The gap between the two is the unused capacity: the places a faster lemur would come from.** The
goal is to run at the ceiling.

## The configurations

| page | hardware | status |
|---|---|---|
| [One RTX 3090](rtx-3090.md) | RTX 3090 (24 GB), the card alone | card ceilings measured; achieved figures from the latest main builds |
| [RTX 3090 + Core i9-13900F](rtx-3090-and-cpu.md) | the card, with the CPU running the experts the card does not hold (128 GB RAM) | the RAM rate is SPEC |
| [Core i9-13900F](cpu-only.md) | CPU only, 128 GB RAM | the RAM rate is SPEC; the multiply rate is to be measured |
| [RTX 3060](rtx-3060.md) | RTX 3060 (12 GB), the card alone | every limit SPEC until the card is measured |
| [RTX 3060 + Core i5-12600K](rtx-3060-and-cpu.md) | the card, with the CPU (64 GB RAM) | every limit SPEC; the achieved figure is from an older build |
| [2× RTX 3090](2x-rtx-3090.md) | two cards | the arithmetic only, as lemur does not yet split a model across cards |

## How a ceiling is worked out

**Every limit is marked.** MEASURED means a probe timed it on the machine, and the page names the
probe. SPEC means a datasheet figure that has not been measured there yet. A SPEC figure is an upper
bound, so a ceiling built on it is never too low.

**Decode: bytes divided by bandwidth.** Each token reads every weight it uses and the whole attention
cache. The bytes a token reads, divided by the bandwidth of wherever those bytes live, give the
shortest possible time a token. Its inverse is the ceiling in tokens a second.

**The first token: work divided by the multiply rate.** Reading a prompt is matrix multiplication
and attention. Each phase's operations, divided by the rate of the units that run them, give the
shortest possible time to the first token. Bytes that must cross the PCIe link add a floor of their
own.

**A WARP level reads fewer bytes, so it has its own ceiling.** Routing to fewer experts, 4-bit
experts and an int8 attention cache each shrink what a token reads. A WARP level's share is measured
against its own ceiling, not against STRICT's.

The tables use two more words:

| word | means |
|---|---|
| share | the ceiling's time a token divided by the achieved time a token: how much of the ceiling a run reaches |
| unused | the achieved time a token minus the ceiling's, and the same gap in tokens a second |

The long rows carry two lengths. The tables count the prompt tokens lemur read with its chat
template applied: 65,498 for the 65,486-token document (65,486 is that document read raw), and
121,820 for the row named 121,700. That row reads the same file as the 121,808-token document on
the [long-documents page](../long-documents.md). The text names the row.

The 30B's attention cost, its cache size and the bytes a token reads are the figures in
[the STRICT design](../part-b/design-strict.md) and [the gearbox](../WARP_GEARBOX.md), which
[Part B](../WARP_PART_B.md) also uses. Where these pages use a newer measurement, they say which.

## What the achieved figures are

Each achieved figure is a timed run of lemur's main branch: the decode rate and the first-token time
from a ready model, decode timed untraced, 256 tokens. Each page names where its figures come from:
a sweep of lemur's main (one run a cell, so indicative), the [bench](../bench.md) tables or a
[WARP level's page](../warp/README.md).

## The biggest leads

| configuration | its largest gap |
|---|---|
| [One RTX 3090](rtx-3090.md#5-the-leads) | WARP levels 4 to 10 at 121,700 tokens reach 15.6–18.0% of their own ceilings |
| [RTX 3090 + Core i9-13900F](rtx-3090-and-cpu.md) | the CPU raises the ceiling by about 10%; STRICT reaches 34.7% of it after 240 tokens |
| [One RTX 3090, first token](rtx-3090.md#4-the-first-token-the-floor-against-the-achieved) | a 121,700-token prompt waits on expert copies over the link: a 138.5 s floor, against 86.9 s of compute |

These pages are refreshed when a new sweep of STRICT and every WARP level lands.
