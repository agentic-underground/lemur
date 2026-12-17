# Saturation: how close lemur runs to each machine's limits

Every machine has hard limits: how fast its graphics memory reads, how fast its PCIe link copies, how
fast its system RAM reads and how fast its cores multiply. Given lemur's current algorithms, data
types and kernels, those limits set the fastest a model could possibly run there. These pages work
out that ceiling for each configuration, and show how much of it STRICT and each WARP level reach.

**The gap between the two is the unused capacity, and it is lemur's list of leads.** The goal is to
run at the ceiling.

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

**The arithmetic is shared with Part B.** The 30B's attention cost, its cache size and the bytes a
token reads are the figures in [the STRICT design](../part-b/design-strict.md) and
[the gearbox](../WARP_GEARBOX.md). Where these pages use a newer measurement, they say which.

## What the achieved figures are

Each achieved figure is a timed run of lemur's main branch: the decode rate and the first-token time
from a ready model, decode timed untraced, 256 tokens. Each page names where its figures come from:
the [bench](../bench.md) tables or a [WARP level's page](../warp/README.md). They are refreshed when
a new sweep of STRICT and every WARP level lands.
