[Saturation](README.md) / **Core i9-13900F**

# Core i9-13900F: the CPU alone

A Core i9-13900F (32 threads) with 128 GB of RAM and no graphics card. Every byte a token reads comes
from RAM.

## 1. The limits

| limit | figure | how it is known |
|---|---|---|
| system RAM read | **89.6 GB/s** | SPEC: Intel's rated maximum for the Core i9-13900F. The installed memory's own rate is not yet measured, and may be lower |
| the CPU's multiply rate | not yet known | to be measured; until then this page gives no compute floor |

## 2. Decode: achieved against the ceiling

The bytes a token reads are on [one RTX 3090](rtx-3090.md#2-the-bytes-a-token-reads): 633.2 MB of
weights for Qwen3-0.6B, plus 112 KiB a token of context.

| | ceiling | achieved | share | unused |
|---|---|---|---|---|
| Qwen3-0.6B STRICT, after 264 tokens | 7.40 ms, **135.0 tok/s** | 71.2 tok/s, 14.04 ms | **52.7%** | 6.64 ms a token, 63.8 tok/s |
| Qwen3-0.6B WARP level 1, after 264 tokens | 7.40 ms, 135.0 tok/s | 67.6 tok/s, 14.79 ms | 50.1% | 7.39 ms, 67.4 tok/s |
| Qwen3-30B-A3B STRICT, after 240 tokens | 36.3 ms, 27.5 tok/s | no timed run | — | — |

Achieved: the [bench](../bench.md) table of WARP on Qwen3-0.6B on the CPU, 2026-12-11. RAM
bandwidth is SPEC, so the ceilings may be high and the shares low.

## 3. The first token

Reading a 264-token prompt reads the 0.6B's weights at least once: 7.07 ms at the rated RAM rate,
against 145.8 ms achieved (1,811 tok/s). The prompt is bound by the multiply rate, not by bytes. Its
floor waits for that rate to be measured.

## 4. The leads

| where | the gap | what it implies |
|---|---|---|
| 0.6B decode | 52.7% of the rated RAM ceiling, 6.64 ms a token unused | the largest share on any machine so far; measuring the RAM rate says how much of the gap is real |
| 0.6B prompt | 145.8 ms against 7.07 ms of reading | compute-bound: the CPU's multiply rate is the next limit to measure |
| the 30B | no timed run on the CPU alone | a run would give this page its first 30B share |
