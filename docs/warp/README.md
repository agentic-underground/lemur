# What each warp level does to an answer

One page per WARP_SPEED level for Qwen3-30B-A3B on an RTX 3090: how far each level's answers move from STRICT, prompt by prompt and token by token, beside what the level buys in speed. WARP_SPEED is opt-in and in beta; STRICT is lemur's default.

| level | sense rail | prompts in | top-1 agreement | identical to STRICT | page |
|---|---|---|---|---|---|
| 1 `int8` | beta: n04 loops (a repeating ending from token 433) at build `4bc2834` | 15 of 25: tiny, short, medium | 98.7% | 7 of 15 | [WARP_1](WARP_1.md) |
| 2 `int8-cpu` | beta: runs level 1's arithmetic, in which n04 loops (a repeating ending from token 433) at build `4bc2834` | 15 of 25: tiny, short, medium | 98.5% | 5 of 15 | [WARP_2](WARP_2.md) |
| 3 `int8-attn` | beta: runs level 1's arithmetic, in which n04 loops (a repeating ending from token 433) at build `4bc2834` | 10 of 25: tiny, short | 98.9% | 4 of 10 | [WARP_3](WARP_3.md) |
| 4 `route6` | beta: misses its no-loop bar at build `58a8fc9` | 10 of 25: tiny, short | 97.1% | 1 of 10 | [WARP_4](WARP_4.md) |
| 5 `int4` | beta: misses its no-loop bar at build `0afac1b` | 10 of 25: tiny, short | 97.2% | 0 of 10 | [WARP_5](WARP_5.md) |
| 6 `intexp` | beta: misses its no-loop bar at build `4bc2834` | 10 of 25: tiny, short | 97.1% | 1 of 10 | [WARP_6](WARP_6.md) |
| 7 `prune` | beta: misses its perplexity bar at build `0afac1b` | 10 of 25: tiny, short | 85.6% | 1 of 10 | [WARP_7](WARP_7.md) |
| 8 `route4` | beta: misses its perplexity bar and its no-loop bar at build `4bc2834` | 10 of 25: tiny, short | 86.5% | 0 of 10 | [WARP_8](WARP_8.md) |
| 9 `int8-pv` | beta: misses its perplexity bar and its no-loop bar at build `0afac1b` | 10 of 25: tiny, short | 86.5% | 0 of 10 | [WARP_9](WARP_9.md) |
| 10 `max` | quality check not yet run | 10 of 25: tiny, short | 86.5% | 0 of 10 | [WARP_10](WARP_10.md) |

## Sources and licences

Every prompt is named in its example, with its source and licence. The prompts are unmodified; the answers are lemur's own.

- Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · **CC BY-SA 4.0**
- Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Victoria_(Australia)&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · **CC BY-SA 4.0**
- written for this page · **CC0**
- lemur public repo, github.com/agentic-underground/lemur@2a8cb088ea40ead926672bc3228f425d8f0c2afd, qwen3.rs · **MIT OR Apache-2.0** · [crates/lemur/src/qwen3.rs at `2a8cb088ea40`](https://github.com/agentic-underground/lemur/blob/2a8cb088ea40ead926672bc3228f425d8f0c2afd/crates/lemur/src/qwen3.rs)

Pages carrying a Wikipedia prompt are, for those examples, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
