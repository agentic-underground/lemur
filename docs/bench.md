# Bench — every number, and where it came from

[README](../README.md) · [placement](placement.md) · [trace](trace.md) · [tune](tune.md) · **bench** · [models](models.md) · [status](status.md)

Every table here names its commit, its hardware and its date. A number with none of those is not a
measurement. Two machines appear:

- **the desktop**: an RTX 3060 12 GB, a 16-thread desktop CPU and a SATA SSD;
- **the server**: two RTX 3090 24 GB with 32 CPU threads, of which these runs used one card.

There are two clocks. `bench/headtohead.py` timestamps the first and last chunk each runtime streams
back, and so can time any runtime. lemur's story tests and `lemur tune` use
[`lemur-trace`](trace.md)'s clock, on a shorter prompt. The two agree closely but not exactly, so
compare numbers only within a table.

## Short prompts, every runtime in a sealed container — Qwen3-0.6B, lemur at `ffd9621`, the server, 2026-12-09

Every runtime here ran inside its own Docker container with no network, the model mounted
read-only, timed by [bench-press](https://github.com/agentic-underground/bench-press). The prompt is
a RULER needle-in-a-haystack document of 264 or 528 tokens; each run generates 256 tokens with the
end of text ignored, greedy, and every answer was checked correct. Medians of 3 timed runs after a
warm-up, all runs listed. Each runtime's rates are its own account where it gives one (vLLM's
metrics, llama-server's timings, OpenVINO GenAI's perf metrics, lemur's trace).

The weights are matched at 8 bits but are not all one file. lemur and llama.cpp read the same
`Qwen3-0.6B-Q8_0.gguf`. vLLM 0.25.1 reads a W8A8 INT8 checkpoint (8-bit weights *and*
activations), since it refuses the GGUF; OpenVINO GenAI 2026.5 reads an INT8 weight-only IR.

**On one RTX 3090 (24 GB)**; vLLM with `--kv-cache-memory-bytes 2147483648`,
CUDA graphs on. A process outside the race shares the card and was not paused.

| prompt tokens | runtime | prompt tok/s, median of 3 | runs | decode tok/s, median of 3 | runs |
|---|---|---|---|---|---|
| 264 | lemur (`ffd9621`) | 3546.3 | 3546.3 · 3520.7 · 3554.4 | **625.4** | 625.6 · 621.4 · 625.4 |
| 264 | llama.cpp (`aa16847`) | 20125 | 20333 · 20052 · 20125 | 447.4 | 447.6 · 447.4 · 446.5 |
| 264 | vLLM (0.25.1, W8A8 INT8) | **32825** | 31819 · 33290 · 32825 | 391.4 | 390.6 · 391.4 · 392.2 |
| 528 | lemur (`ffd9621`) | 3246.2 | 3246.2 · 3241.2 · 3256.3 | **584.8** | 586.7 · 584.8 · 584.4 |
| 528 | llama.cpp (`aa16847`) | 25369 | 23720 · 25369 · 25506 | 427.1 | 427.1 · 427.1 · 427.2 |
| 528 | vLLM (0.25.1, W8A8 INT8) | **51231** | 51287 · 51231 · 50899 | 386.6 | 386.4 · 386.6 · 386.6 |

**lemur decodes fastest on the card: 1.40× llama.cpp and 1.60× vLLM after 264 tokens, 1.37× and
1.51× after 528. It reads the prompt slowest: vLLM reads 9.3× and 15.8× faster, llama.cpp 5.7× and
7.8×.** Prompt reading is lemur's to fix.

**Re-raced at lemur `75e84bd`**, 2026-12-09, against the same llama.cpp `aa16847`: the same card,
containers, prompts and 256 tokens; lemur and llama.cpp alternated in one hold, the card's idle
process stepped aside so the card was empty, and the machine's 1-minute load average under 2 when
the hold began. vLLM was not re-raced: its numbers are the table's above.

| prompt tokens | runtime | prompt tok/s, median of 3 | runs | decode tok/s, median of 3 | runs |
|---|---|---|---|---|---|
| 264 | lemur (`75e84bd`) | 26590.2 | 26239.3 · 26973.0 · 26590.2 | **629.6** | 629.9 · 629.4 · 629.6 |
| 264 | llama.cpp (`aa16847`) | 20264.0 | 20376.7 · 20264.0 · 19894.5 | 442.9 | 446.7 · 442.9 · 441.2 |
| 528 | lemur (`75e84bd`) | 36179.8 | 36194.2 · 36179.8 · 36021.1 | **596.8** | 598.9 · 596.8 · 595.3 |
| 528 | llama.cpp (`aa16847`) | 23925.0 | 23925.0 · 23929.3 · 23535.7 | 427.4 | 427.4 · 423.3 · 427.9 |

**lemur at `75e84bd` reads the prompt faster than llama.cpp: 1.31× at 264 tokens and 1.51× at 528,
7.5× and 11.1× its own `ffd9621` rate. vLLM's earlier figures are still faster, by 1.23× and 1.42×.**
lemur decodes 1.42× and 1.40× faster than llama.cpp.

**Re-raced three ways at lemur `c82bdc9`**, 2026-12-09, against the same llama.cpp `aa16847` and
vLLM 0.25.1 (W8A8 INT8): the same card, containers, prompts and 256 tokens; the three alternated in
one hold, the card's idle process stepped aside so the card was empty, and the machine's 1-minute
load average under 2 when the hold began. vLLM's first 528-token run read 35652.1 tok/s against
about 51000 in its other two; the median is unaffected.

| prompt tokens | runtime | prompt tok/s, median of 3 | runs | decode tok/s, median of 3 | runs |
|---|---|---|---|---|---|
| 264 | lemur (`c82bdc9`) | **39411.5** | 39891.4 · 39411.5 · 39310.0 | **628.3** | 628.7 · 627.6 · 628.3 |
| 264 | llama.cpp (`aa16847`) | 20564.0 | 20565.6 · 20082.2 · 20564.0 | 444.6 | 445.4 · 444.6 · 442.9 |
| 264 | vLLM (0.25.1, W8A8) | 32981.2 | 33417.4 · 32981.2 · 32443.3 | 392.8 | 392.4 · 392.9 · 392.8 |
| 528 | lemur (`c82bdc9`) | 47008.8 | 47008.8 · 47124.9 · 46828.0 | **596.2** | 594.4 · 596.2 · 597.0 |
| 528 | llama.cpp (`aa16847`) | 23776.3 | 24130.5 · 23776.3 · 23637.9 | 427.6 | 425.9 · 428.8 · 427.6 |
| 528 | vLLM (0.25.1, W8A8) | **51040.2** | 35652.1 · 51040.2 · 52406.2 | 387.1 | 387.2 · 387.1 · 387.0 |

**lemur at `c82bdc9` reads the 264-token prompt fastest of the three: 1.19× vLLM and 1.92×
llama.cpp. vLLM reads the 528-token prompt 1.09× faster than lemur, which reads it 1.98× faster
than llama.cpp.** lemur decodes 1.41× and 1.39× faster than llama.cpp and 1.60× and 1.54× faster
than vLLM.

**Re-raced four ways at lemur `3cc6c36`, with `--fast-prompt` as its own row**, 2026-12-10. The
`--fast-prompt` flag is **opt-in**: lemur is exact without it. With it, lemur reads the prompt
faster but does not always write the same text: on lemur's own test prompts it changes the text on
7 of 29, and 2 of 24 scored answers break. Without it, 0 of 29 change. The two lemur rows are one
binary, run with and without the flag. Same rivals as above, llama.cpp `aa16847` and vLLM 0.25.1
(W8A8 INT8), and the same card, containers, prompts and 256 tokens. The four alternated in one
hold, and the card's idle process stepped aside so the card was empty. The machine's 1-minute load
average was 1.38 when the hold began and rose to as much as 4.9 within it.

| prompt tokens | runtime | prompt tok/s, median of 3 | runs | decode tok/s, median of 3 | runs |
|---|---|---|---|---|---|
| 264 | lemur (`3cc6c36`) | 42074.0 | 42056.3 · 42074.0 · 42260.7 | **627.7** | 629.8 · 627.7 · 622.6 |
| 264 | lemur (`3cc6c36`) `--fast-prompt`, opt-in | **45036.2** | 45036.2 · 45185.5 · 44902.6 | 629.8 | 629.8 · 630.0 · 624.1 |
| 264 | llama.cpp (`aa16847`) | 20313.9 | 20313.9 · 20368.8 · 20053.2 | 444.8 | 445.9 · 444.8 · 441.6 |
| 264 | vLLM (0.25.1, W8A8) | 32492.6 | 32247.7 · 33528.5 · 32492.6 | 392.9 | 392.9 · 392.5 · 392.9 |
| 528 | lemur (`3cc6c36`) | 50028.7 | 50372.1 · 50028.7 · 49843.0 | **596.8** | 598.2 · 595.5 · 596.8 |
| 528 | lemur (`3cc6c36`) `--fast-prompt`, opt-in | **54617.4** | 54617.4 · 54710.5 · 54393.4 | 598.5 | 598.5 · 598.3 · 600.5 |
| 528 | llama.cpp (`aa16847`) | 23445.8 | 23520.0 · 23445.8 · 23442.7 | 426.5 | 427.6 · 426.5 · 425.8 |
| 528 | vLLM (0.25.1, W8A8) | 50766.2 | 51559.9 · 50395.4 · 50766.2 | 386.5 | 386.5 · 387.1 · 386.3 |

**Exact, lemur at `3cc6c36` reads the 264-token prompt 1.29× faster than vLLM and 2.07× faster than
llama.cpp. vLLM reads the 528-token prompt 1.015× faster than exact lemur, which reads it 2.13×
faster than llama.cpp. With the opt-in `--fast-prompt`, lemur reads both prompts fastest: 1.07× and
1.09× its exact rate, 1.39× and 1.08× vLLM, 2.22× and 2.33× llama.cpp.** Each ratio is that of the
two medians in the table. Exact lemur decodes 1.41× and 1.40× faster than llama.cpp and 1.60× and
1.54× faster than vLLM; with the flag, decode is within 0.4% of that. All four runtimes answered every prompt in
this race correctly. With `--fast-prompt`, lemur's text after the answer differed from the exact
run's at both lengths.

**`--warp-speed` on Qwen3-30B-A3B (Q8_0), lemur at `5d87f64`** (on main as `89fb4b8`, after two
other commits), 2026-12-10. `--warp-speed` is the
name of the switch `--fast-prompt` was; the two, and `--warp`, are one opt-in flag, and it now takes
any model whose layers are on the card, the 30B's experts included. One binary, with and without
the flag, on the RTX 3090 at the board's 30B placement (`--vram 48 --vram-experts 8 --experts-file
none`), four rounds each, alternated, the card otherwise empty. The prompts are repeated sentences
sized near the board's two lengths, not the RULER rows. Time is from ready to the first token, as
lemur's `--trace` reports it, with `--trace` on in both arms.

| prompt tokens | default, median of 4 | runs (ms) | `--warp-speed`, median of 4 | runs (ms) | speed-up |
|---|---|---|---|---|---|
| 236 | 4255 ms | 5099 · 4099 · 3904 · 4411 | **3833 ms** | 4122 · 3678 · 3774 · 3892 | 1.11× |
| 1064 | 5008 ms | 5017 · 5040 · 5000 · 4980 | **4045 ms** | 4050 · 4041 · 4019 · 4259 | 1.24× |

The 236-token runs scatter by more than their difference, so read that row as a smaller gain, not a
firm 11%. Three answers, 96 tokens each, came out byte-identical with and without the flag: a
number placed inside a 1,064-token text was found, why the sky is blue, and 17 × 23 = 391. The two
short prompts may be too short for the flag's int8 path, so the long one is the one that tested it.

**On the CPU only** (the server's 32 threads, no GPU in the container), each runtime on its own default
thread count. Other services kept the machine's load average near 3.9 and were not paused, so the
CPU runs scatter more than the card's.

| prompt tokens | runtime | prompt tok/s, median of 3 | runs | decode tok/s, median of 3 | runs |
|---|---|---|---|---|---|
| 264 | lemur (`ffd9621`) | 417.3 | 484.7 · 380.7 · 417.3 | 66.6 | 70.3 · 66.4 · 66.6 |
| 264 | llama.cpp (`aa16847`) | 672.6 | 672.6 · 554.7 · 905.3 | 63.0 | 63.0 · 64.9 · 62.9 |
| 264 | OpenVINO GenAI (2026.5, INT8 IR) | **1436.3** | 1534.8 · 1386.3 · 1436.3 | **70.1** | 70.7 · 70.0 · 70.1 |
| 528 | lemur (`ffd9621`) | 347.0 | 402.0 · 333.1 · 347.0 | 60.6 | 60.6 · 62.0 · 60.6 |
| 528 | llama.cpp (`aa16847`) | 568.9 | 667.7 · 568.9 · 537.9 | 56.4 | 59.7 · 54.4 · 56.4 |
| 528 | OpenVINO GenAI (2026.5, INT8 IR) | **1696.2** | 1571.0 · 1737.1 · 1696.2 | **66.4** | 67.8 · 66.4 · 65.8 |

**On the CPU, OpenVINO GenAI is fastest at both: it decodes 1.05× and 1.10× faster than lemur and
reads the prompt 3.4× and 4.9× faster. lemur decodes 1.06× and 1.07× faster than llama.cpp, which
reads the prompt 1.6× faster than lemur.**

**Re-raced on the CPU at lemur `13c2ee3`**, 2026-12-09, against the same llama.cpp `aa16847` and
OpenVINO GenAI 2026.5: the same containers with no GPU, prompts and 256 tokens, the three alternated
in one hold, and the machine's 1-minute load average under 2 when the hold began. Each runtime ran on
its fastest thread count for reading the 528-token prompt, chosen in the same hold from one run each
at 8, 16, 24 and 32 threads: lemur 24, llama.cpp 32, OpenVINO GenAI 8. Only prompt reading is shown:
the counts were chosen for it, and at 32 threads llama.cpp decodes at less than half its default
rate, so the decode figures above stand.

| prompt tokens | runtime | threads | prompt tok/s, median of 3 | runs |
|---|---|---|---|---|
| 264 | lemur (`13c2ee3`) | 24 | 1089.7 | 1089.7 · 1098.1 · 1052.9 |
| 264 | llama.cpp (`aa16847`) | 32 | 806.1 | 834.8 · 710.9 · 806.1 |
| 264 | OpenVINO GenAI (2026.5, INT8 IR) | 8 | **1532.0** | 1437.6 · 1532.0 · 1601.8 |
| 528 | lemur (`13c2ee3`) | 24 | 763.0 | 763.0 · 784.7 · 696.8 |
| 528 | llama.cpp (`aa16847`) | 32 | 832.3 | 739.9 · 863.9 · 832.3 |
| 528 | OpenVINO GenAI (2026.5, INT8 IR) | 8 | **1749.5** | 1598.6 · 1805.5 · 1749.5 |

**On the CPU, OpenVINO GenAI still reads the prompt fastest: 1.41× lemur at 264 tokens and 2.29× at
528. lemur at `13c2ee3` reads the 264-token prompt 1.35× faster than llama.cpp, but llama.cpp reads
the 528-token one 1.09× faster than lemur.**

**Re-raced on the CPU at lemur `7250d25`**, 2026-12-10, whose prompt attention widens the cache once
per chunk: the same rivals, containers, prompts, 256 tokens and load condition as above. This time
each runtime's thread count was chosen by the median of three runs at each of 8, 16, 24 and 32
threads, the three rounds alternated in the same hold; the medians, in prompt tok/s at 528 tokens,
were lemur 1169.7 / 1076.0 / 1188.8 / 713.1, llama.cpp 691.8 / 547.3 / 677.0 / 881.6 and OpenVINO
GenAI 1742.0 / 902.5 / 1023.2 / 1090.6, so the counts are again lemur 24, llama.cpp 32 and OpenVINO
GenAI 8. Only prompt reading is shown, for the reason given above.

| prompt tokens | runtime | threads | prompt tok/s, median of 3 | runs |
|---|---|---|---|---|
| 264 | lemur (`7250d25`) | 24 | 1272.5 | 991.2 · 1388.0 · 1272.5 |
| 264 | llama.cpp (`aa16847`) | 32 | 718.6 | 632.1 · 897.4 · 718.6 |
| 264 | OpenVINO GenAI (2026.5, INT8 IR) | 8 | **1523.5** | 1565.4 · 1450.6 · 1523.5 |
| 528 | lemur (`7250d25`) | 24 | 1035.0 | 1035.0 · 1092.5 · 1027.9 |
| 528 | llama.cpp (`aa16847`) | 32 | 789.8 | 815.8 · 789.8 · 733.8 |
| 528 | OpenVINO GenAI (2026.5, INT8 IR) | 8 | **1728.2** | 1728.2 · 1690.2 · 1760.6 |

**lemur at `7250d25` reads both prompts faster than llama.cpp: 1.77× at 264 tokens and 1.31× at 528.
OpenVINO GenAI still reads them fastest, 1.20× and 1.67× lemur.** Each ratio is that of the two
medians in the table. lemur's medians are 1.17× and 1.36× its own at `13c2ee3`.

**Re-raced on the CPU at lemur `2dde7b5`, lemur at its own default thread count**, 2026-12-10. From
`2dde7b5`, on a chip with eight or more efficiency cores, lemur reads a prompt on one thread per core
and decodes on its performance cores. On the server's 8 performance and 16 efficiency cores, that
is 24 threads for the prompt and 14 for decode. lemur was given no thread count, so this is what it
does as installed. The container sees the same core lists as the machine. The rivals are as above,
each at its fastest count, chosen again in the same hold by the median of three runs at each of 8,
16, 24 and 32 threads. In prompt tok/s at 528 tokens, those medians were llama.cpp 625.2 / 556.3 /
670.2 / 767.0 and OpenVINO GenAI 1645.9 / 912.7 / 1123.9 / 1070.7, so the counts are again
llama.cpp 32 and OpenVINO GenAI 8. Same containers, prompts and 256 tokens; the three alternated
in one hold. The machine's 1-minute load average was 1.85 when the hold began and 8.0–13.7 during
the runs, which themselves keep up to 32 threads busy, so the runs scatter. Only prompt reading is
shown, for the reason given above.

| prompt tokens | runtime | threads | prompt tok/s, median of 3 | runs |
|---|---|---|---|---|
| 264 | lemur (`2dde7b5`) | its default: 24 prompt, 14 decode | **1811.3** | 1822.1 · 1811.3 · 1587.4 |
| 264 | llama.cpp (`aa16847`) | 32 | 851.0 | 769.9 · 861.3 · 851.0 |
| 264 | OpenVINO GenAI (2026.5, INT8 IR) | 8 | 1517.4 | 1430.0 · 1519.8 · 1517.4 |
| 528 | lemur (`2dde7b5`) | its default: 24 prompt, 14 decode | 1523.1 | 1767.9 · 1523.1 · 1478.0 |
| 528 | llama.cpp (`aa16847`) | 32 | 812.1 | 661.0 · 812.1 · 981.1 |
| 528 | OpenVINO GenAI (2026.5, INT8 IR) | 8 | **1685.2** | 1685.2 · 1789.8 · 1643.6 |

**At its own default, lemur at `2dde7b5` reads the 264-token prompt fastest of the three on the CPU:
1.19× OpenVINO GenAI and 2.13× llama.cpp. OpenVINO GenAI still reads the 528-token prompt fastest,
1.11× lemur, and lemur reads it 1.88× faster than llama.cpp.** Each ratio is that of the two medians
in the table. lemur's medians are 1.42× and 1.47× its own at `7250d25` with 24 threads, a different
hold.

Not raced, and why:

- **SGLang** and **ExLlamaV3**: not raced, no disk for their images on the server.
- **Ollama**: not raced; it cannot be made to ignore the end of text, so it cannot be held to a
  256-token answer.
- **mistral.rs** 0.9.5: loaded and served, but not timed: its streamed answers report no token
  counts, and bench-press does not guess them.

```sh
bench-press one --runtime lemur --bin target/release/lemur --image debian --lib path/to/lemur-libs \
    --model Qwen3-0.6B-Q8_0.gguf --machine-class 3090 --where gpu --card 0 \
    --len 528 --max-tokens 256 --ignore-eos --out runs.jsonl
# the opt-in row: the same, with --extra "--fast-prompt"
bench-press one --runtime vllm --bin vllm/vllm-openai --model Qwen3-0.6B-W8A8-INT8 \
    --machine-class 3090 --where gpu --card 0 --extra "--kv-cache-memory-bytes 2147483648" \
    --len 528 --max-tokens 256 --ignore-eos --out runs.jsonl
bench-press one --runtime openvino --bin openvino-genai-image --model Qwen3-0.6B-OV-INT8 \
    --machine-class cpu --where cpu --len 528 --max-tokens 256 --ignore-eos --out runs.jsonl
```

`--len 528` gives the 264-token prompt and `--len 784` the 528-token one.

## Head to head — `bench/headtohead.py`

Qwen3-0.6B Q8_0, the same prompt bytes with the chat template applied once, greedy decoding,
256 tokens, decode tok/s as the median of five runs, each runtime on its own default thread count
unless the section says otherwise.

### CPU only, GPU hidden, each rival at its fastest thread count — lemur at `cc08633`, the desktop, 2026-12-09

llama.cpp is `llama-server` build `aa16847`, Ollama 0.18.2, the same versions as every table below.
lemur ran with no flags, on its default pool: 10 threads of the desktop's 12 performance threads.
lemur at `43bc0f9`, which reads a long prompt in chunks, decodes at the same rate as `cc08633`:
`just ab` ran the two alternately, five runs each on the CPU with the card hidden, 256 tokens on
lemur's own clock and prompt, and measured 1.01× (1.00 to 1.02) with byte-identical text.

**The GPU is hidden.** llama.cpp's CUDA build can send large prompt batches to a visible card even
at `-ngl 0`, so lemur and llama-server were started with `CUDA_VISIBLE_DEVICES` empty, and the
harness refuses a result in which any rival held GPU memory. In every round llama-server held 0 MiB
and Ollama none.

**The sweep.** The thread counts come from a sweep on 2026-12-08, with lemur at `78d67a8` and the
card still visible to llama.cpp: llama.cpp and Ollama ran at each thread count below, three rounds of
128 tokens, every setting once a round, in an order rotated every round:

| setting | three runs, tok/s | median |
|---|---|---|
| llama.cpp `-t 6` | 63.3 · 63.4 · 64.1 | 63.4 |
| llama.cpp `-t 8` | 65.5 · 63.9 · 65.1 | **65.1** |
| llama.cpp `-t 10` | 64.6 · 64.4 · 65.3 | 64.6 |
| llama.cpp `-t 12` | 57.8 · 62.4 · 63.0 | 62.4 |
| Ollama, its default | 73.6 · 72.2 · 72.9 | 72.9 |
| Ollama `num_thread 8` | 76.7 · 75.4 · 75.8 | 75.8 |
| Ollama `num_thread 10` | 75.7 · 78.0 · 77.9 | **77.9** |
| Ollama `num_thread 12` | 64.1 · 38.9 · 38.2 | 38.9 |

Ollama at 12 threads collapsed on this desktop in two of its three runs. Each runtime raced at its
fastest setting.

**The race.** Five rounds of 256 tokens, each running all three once, one untimed run and then one
timed run each, in an order rotated every round. The load column is the 1-minute load average at
the round's start; the last column is the disk's I/O pressure, the kernel's `/proc/pressure/io` full
avg60, at the round's start and end:

| round | order | lemur | llama.cpp `-t 8` | Ollama `num_thread 10` | load | I/O pressure |
|---|---|---|---|---|---|---|
| 1 | lemur → llama.cpp → Ollama | 82.1 | 65.4 | 78.6 | 4.0 | 26.4 → 22.4 |
| 2 | llama.cpp → Ollama → lemur | 82.6 | 63.8 | 77.6 | 4.9 | 22.4 → 19.0 |
| 3 | Ollama → lemur → llama.cpp | 72.6 | 66.2 | 77.2 | 5.7 | 19.0 → 16.0 |
| 4 | lemur → llama.cpp → Ollama | 82.2 | 65.0 | 78.4 | 6.4 | 16.0 → 14.2 |
| 5 | llama.cpp → Ollama → lemur | 82.4 | 65.5 | 76.3 | 6.9 | 14.2 → 12.9 |
| **median** | | **82.2** | 65.4 | 77.6 | | |

lemur is 1.26× llama.cpp and 1.06× Ollama. Four of lemur's rounds (82.1 to 82.6) beat Ollama's
fastest (78.6); its third round, 72.6, was below every Ollama round, and a sampler that saw lemur
busy on 10 threads and nothing else above 13% of a core does not explain it. llama.cpp's rounds
spread 3.8% and Ollama's 3.0%. Each runtime's five texts are byte-identical.

The desktop was carrying its user's session, more lightly than in the tables below: the load
average was 4.0 to 7.4, no other process used more than about a quarter of a core (the compositor
12 to 27%), and the disk's I/O pressure fell from 26 to 13 while every runtime ran under each part
of it.

What ran at what thread count: llama-server logged `n_threads = 8` in all five rounds, and a
sampler of each runtime's busy threads, every 5 s, saw lemur at 10 and llama-server at 8. Ollama's
thread count is set in its Modelfile and was not seen by the sampler, which caught its server
loading or idle; what shows the setting takes effect is the sweep, where it changes Ollama's rate.

The race this replaces, at `78d67a8`, left the card visible to llama.cpp; the next section says
what that changed. There llama.cpp made 63.2 and Ollama 76.2, and with the card hidden neither was
slower.

### CPU only, GPU hidden, 2048 tokens — lemur at `cc08633`, the desktop, 2026-12-09

The same race as above at 2048 tokens: the same Q8_0 file, prompt and versions, lemur with no flags,
llama.cpp at `-t 8` and Ollama at `num_thread 10` from the sweep above, the card hidden from every
runtime as above, and llama-server's and Ollama's context set to 4096 so it holds the prompt and
every token asked for. Five rounds, each running all three once, one untimed run and then one timed
run each, in an order rotated every round. The load is the 1-minute load average at the round's
start, and the I/O pressure is `/proc/pressure/io` full avg60 at the round's start and end:

| round | order | lemur | llama.cpp `-t 8` | load | I/O pressure |
|---|---|---|---|---|---|
| 1 | lemur → llama.cpp → Ollama | 60.6 | 48.3 | 4.1 | 29.1 → 10.5 |
| 2 | llama.cpp → Ollama → lemur | 60.9 | 46.7 | 8.6 | 10.5 → 6.9 |
| 3 | Ollama → lemur → llama.cpp | 61.1 | 48.1 | 10.3 | 6.9 → 8.0 |
| 4 | lemur → llama.cpp → Ollama | 60.7 | 48.2 | 10.0 | 8.0 → 8.1 |
| 5 | llama.cpp → Ollama → lemur | 61.2 | 47.7 | 8.9 | 8.1 → 6.4 |
| **median** | | **60.9** | 48.1 | | |

lemur is 1.27× llama.cpp, against 1.26× at 256 tokens. lemur's five rounds spread 1.0% and
llama.cpp's 3.4%. Each runtime's five texts are byte-identical; lemur's text and the others' agree
for their first 80 characters, and llama.cpp's and Ollama's for 261.

**What the tokens are.** To reach 2048, lemur and llama.cpp are told to ignore the end-of-turn
token, so they keep decoding after the story ends. lemur ends its first turn 28% of the way through
its text (in characters) and goes on into new turns of its own; llama.cpp ends its story, adds a
paragraph about it and an offer to expand it, and from 82% of the way through its text repeats one
emoji. The rate is a cost per token, which does not depend on which token it is, so it still
measures attention over a 2048-token context.

**Ollama.** Its API has no ignore-eos, so with greedy decoding it ends its turn at 740 tokens every
run, and it is not in the table.

Through the race the load average was 4.8 to 11.3 in the samples, most of it the race's own
threads: no other process used more than 36% of a core, the compositor at most. llama-server logged
`n_threads = 8` in all five rounds.

**The card and llama.cpp's text.** This section and the one above replace races at `df9eaa5` and
`78d67a8` in which the card was visible to llama.cpp, which held 186 to 194 MiB on it. Hiding it
changed llama.cpp's text from its 261st character, at both lengths, so with the card visible part
of its work ran on the GPU; lemur's and Ollama's texts were byte-identical either way. llama.cpp's
decode was not slower with the card hidden: 48.1 against 46.7 here, and 65.4 against 63.2 at 256
tokens. The CPU-only tables further down ran with the card visible to llama.cpp in the same way.

### CPU only, interleaved — lemur at `db87b73`, the desktop, 2026-12-08

Five rounds in one session. Each round ran all three runtimes once, one untimed run and then one
timed run each, in an order rotated every round, so no runtime always ran first or last:

| round | order | lemur | llama.cpp | Ollama |
|---|---|---|---|---|
| 1 | lemur → llama.cpp → Ollama | 68.9 | 63.5 | 72.3 |
| 2 | llama.cpp → Ollama → lemur | 70.0 | 64.3 | 72.2 |
| 3 | Ollama → lemur → llama.cpp | 69.7 | 64.8 | 71.2 |
| 4 | lemur → llama.cpp → Ollama | 69.6 | 63.6 | 71.7 |
| 5 | llama.cpp → Ollama → lemur | 65.2 | 63.2 | 72.3 |
| **median** | | **69.6** | 63.6 | **72.2** |

lemur is 1.09× llama.cpp and 96% of Ollama. llama.cpp is `llama-server` build `aa16847`, Ollama
0.18.2. The desktop was carrying its user's session, and the same conditions applied to all three:
sampled every 5 s through the rounds, a browser used 29 to 37% of a core and the compositor 21 to
38%, and nothing else outside the race went over 10% except in two samples. One caught a toolbox
app at 13% in round 5. The other caught a terminal and an agent session at 11% and 20% during
lemur's last run, which is its low, 65.2. Each runtime's five texts are byte-identical, and each is
byte-identical to the same runtime's text in the table below. lemur's and the others' agree for
their first 80 characters.

The step to `db87b73` is a team of threads that spins between decode's parallel regions, used only
when no GPU is in the run. Measured lemur against lemur on the server, `e0a1f59` → `db87b73`, five
runs each with the same text: Qwen3-0.6B on the CPU 56.2 → 64.5 tok/s (1.14×), Qwen3-30B-A3B on the
CPU 12.0 → 13.2 (1.09×). That is the change's own measurement, not a race.

### Both columns — lemur at `3e9d9f6`, the desktop, 2026-12-08

All three runtimes in one session, each runtime's five runs together, load average under 2 before
each column. The GPU column is the README's; its CPU column is the earlier one.

| | all layers on the GPU | CPU only |
|---|---|---|
| lemur (`3e9d9f6`) | **372.2** (372.2 · 378.2 · 353.3 · 377.1 · 352.2) | 61.0 (60.7 · 61.3 · 61.0 · 61.1 · 56.9) |
| llama.cpp (`llama-server`, build `aa16847`) | 291.7 (289.9 · 294.3 · 291.7 · 294.0 · 290.6) | 63.3 (60.0 · 63.3 · 64.0 · 61.7 · 64.3) |
| Ollama 0.18.2 | 265.6 (264.9 · 265.6 · 264.4 · 266.7 · 270.4) | **72.0** (72.3 · 72.0 · 72.0 · 72.2 · 72.0) |

Every runtime produced 256 tokens, each runtime's five texts were byte-identical, and every text is
byte-identical to the same runtime's text in the table below. VRAM with every layer on the GPU:
lemur's rise 786 to 840 MiB, llama.cpp 874 MiB, Ollama 912 MiB.

Between `fa3f7e4` and `3e9d9f6`, besides `lemur tune`, three things changed. lemur's CPU path went from one thread per CPU (16 here) to one per
CPU of the performance cores (12), and hands out matvec rows sixteen at a time instead of
sixty-four; on the GPU, a Q8_0 matvec block holds four warps instead of eight.

Earlier the same day, with lemur at `fa3f7e4` and load average between 4 and 9 from the desktop's
own apps:

| | all layers on the GPU | CPU only |
|---|---|---|
| lemur (`fa3f7e4`) | **363.6** (366.1 · 363.6 · 353.8 · 370.2 · 355.0) | 53.4 (53.3 · 53.4 · 53.5 · 54.4 · 50.9) |
| llama.cpp (`llama-server`, build `aa16847`) | 297.7 (302.4 · 292.3 · 298.2 · 297.7 · 297.2) | 62.9 (63.2 · 64.6 · 62.4 · 62.9 · 61.7) |
| Ollama 0.18.2 | 271.1 (269.4 · 263.9 · 273.0 · 271.1 · 271.4) | **69.9** (71.0 · 69.9 · 71.4 · 65.8 · 68.5) |

Every runtime produced 256 tokens, and each runtime's five texts were byte-identical. The three
agree for their first 80 characters. VRAM with every layer on the GPU: lemur's rise about 790 MiB,
llama.cpp 874 MiB, Ollama 912 MiB.

Between `baa56b8` and `fa3f7e4` only lemur's GPU code changed: Q, K and V in one matvec launch and
gate and up in another; each residual add inside the RMSNorm after it; q and k normed, rotated
and written to the KV cache in one launch; every load of the Q8_0 matvec contiguous across the
warp; and the greedy next token picked on the card. lemur's text on the GPU is byte-identical to
its text at `baa56b8`, and so are llama.cpp's and Ollama's to theirs.

Earlier the same day, with lemur at `baa56b8`:

| | all layers on the GPU | CPU only |
|---|---|---|
| lemur (`baa56b8`) | **320.5** (323.3 · 315.8 · 321.9 · 316.8 · 320.5) | 51.6 (51.0 · 51.6 · 51.5 · 52.8 · 53.1) |
| llama.cpp (`llama-server`, build `aa16847`) | 299.0 (299.0 · 299.0 · 294.6 · 292.7 · 299.5) | 64.0 (61.1 · 64.0 · 64.0 · 64.0 · 61.8) |
| Ollama 0.18.2 | 270.1 (270.1 · 271.8 · 269.6 · 270.4 · 264.7) | **71.1** (70.0 · 71.1 · 71.5 · 70.5 · 72.3) |

Earlier still, with lemur at `407fed4`:

| | all layers on the GPU | CPU only |
|---|---|---|
| llama.cpp (`aa16847`) | **282.4** | 60.5 |
| Ollama 0.18.2 | 256.1 | **69.4** |
| lemur (`407fed4`) | 178.2 | 50.4 |

Two things changed between the tables, besides lemur's GPU code (a faster Q8_0 matvec, the forward
pass as one CUDA graph, attention in runs of 16 positions). From `f64f7b9`, lemur gets one untimed
run before its five, as llama.cpp and Ollama always did. And llama.cpp, the same build on the same
card, read 299.0 on the GPU against 282.4 before, so the room's conditions moved too: compare
within a table, not across.

```sh
python3 bench/headtohead.py --model Qwen3-0.6B-Q8_0.gguf --lemur target/release/lemur \
    --llama-server path/to/llama-server --ollama-model <an Ollama model made from the same GGUF> \
    --where gpu --reps 5 --tokens 256      # --where cpu for the other column
```

`bench/compare_text.py` shows where each runtime's text first diverges from lemur's.

## Head to head, bigger than the card — Qwen3-30B-A3B, the desktop, 2026-12-08

Qwen3-30B-A3B Q8_0 (31 GB) on the 12 GB card. The same harness and prompt, 256 tokens, five runs
each after one untimed run. The untimed run loads llama.cpp's server, and gives lemur the expert
use counts it preloads.

| runtime | placement | VRAM | decode tok/s, median of 5 | runs |
|---|---|---|---|---|
| lemur (`3e9d9f6`) | `--vram 48 --vram-experts 8` | 9672 MiB | **50.9** | 51.3 · 50.6 · 50.5 · 50.9 · 51.5 |
| llama.cpp (`llama-server`, build `aa16847`) | `-ngl 999 --n-cpu-moe 34` | 10380 MiB | 26.7 | 26.5 · 26.7 · 27.0 · 26.7 · 26.8 |

lemur's VRAM is the rise in the card's used memory during a run. llama.cpp's is its server
process's own, from NVML.

Earlier the same day, with lemur at `f621b16`, the same placements gave lemur **31.6** (30.6 · 31.5
· 31.6 · 31.8 · 31.6) and llama.cpp 26.5 (26.4 · 26.1 · 26.5 · 27.1 · 26.7). Both runtimes' texts
are byte-identical between the two races, and llama.cpp's speed barely moved. Between the two,
lemur gained every GPU change in the 0.6B section above, and its CPU path, which computes the
experts left in RAM, came to run on the performance cores only and hand out matvec rows sixteen at
a time. This race does not separate how much each contributed.

Each runtime ran at the best placement measured for it here. llama.cpp, 128 tokens, two runs each:

| llama.cpp placement | decode tok/s |
|---|---|
| `-ngl 999 --n-cpu-moe 40` | 23.8 |
| `-ngl 999 --n-cpu-moe 36` | 25.1 |
| `-ngl 999 --n-cpu-moe 35` | 25.5 |
| `-ngl 999 --n-cpu-moe 34` | **26.4** |
| `-ngl 999 --n-cpu-moe 33` | does not fit (`cudaMalloc` out of memory) |
| no placement flags: its default `--fit` | 25.5 |

lemur with 9 or 10 GiB of experts does not fit. Each runtime's five texts are byte-identical, and
both generated 256 tokens. The two texts agree for their first 630 characters.

```sh
python3 bench/headtohead.py --model Qwen3-30B-A3B-Q8_0.gguf --lemur target/release/lemur \
    --lemur-args '--vram 48 --vram-experts 8' \
    --llama-server path/to/llama-server --llama-args '-ngl 999 --n-cpu-moe 34' --reps 5 --tokens 256
```

### The same race under a desktop session — lemur at `1140357`, 2026-12-08

Later the same day the race was run again, with the same harness, placements and 256 tokens, five
runs each, while the desktop carried its user's session. Before the race the load average was
4.8, and the desktop's own apps held 1390 MiB of the card. Sampled every 5 s through the race, the
load average ran 4.9 to 7.6, a browser used 25 to 46% of a core and the compositor 20 to 29%, and
nothing else outside the race went over 10%.

| runtime | placement | VRAM | decode tok/s, median of 5 | runs |
|---|---|---|---|---|
| lemur (`1140357`) | `--vram 48 --vram-experts 8` | 9642 to 9712 MiB | **44.1** | 40.9 · 44.2 · 44.1 · 44.0 · 45.5 |
| llama.cpp (`llama-server`, build `aa16847`) | `-ngl 999 --n-cpu-moe 34` | 10380 MiB | 26.7 | 26.9 · 26.7 · 26.5 · 26.7 · 26.8 |

lemur is 1.65× llama.cpp here. llama.cpp's sweep chose the same placement (`--n-cpu-moe` 34 gave
26.9 on 128 tokens, 36 gave 26.0, no flags 26.1; 30 and 32 did not load). Both runtimes' texts are
byte-identical to their texts in the race above.

**Under a desktop session, lemur loses about 13% and llama.cpp holds.** llama.cpp's 26.7 is the
same as in the quiet race, while lemur's 44.1 is 13% under its 50.9. The code has not slowed: a
separate measurement, lemur against lemur, interleaved on the same desktop that day
(`--vram 48 --vram-experts 8`, 256 tokens, five runs each), put `3e9d9f6` itself at 44.8,
`9e36399` at 45.6 and `e0a1f59` at 47.6. That measurement is not part of this race.
Competing CPU load alone, measured in the same CPU shape, costs under 3%: on the server's CPU
confined to the desktop's six performance and four efficiency cores, two busy programs pinned to
the performance cores cost lemur 2.7% at its default 10 threads and 1.1% at 8, against 56.1
tokens per second quiet, with identical texts. The rest of the 13% is not yet explained. This is
lemur's to fix.

## A sweep of main on long documents, STRICT and WARP levels 1 to 7 — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur at `9dc1439f`, 2026-12-18

**STRICT's first token comes 6.6% sooner on both long documents than at `70284fa`, with the same
text.** Both rows wrote the `70284fa` table's texts, `d13102c9e762` and `a6d2aa836f46`.

The method is the `70284fa` table's, except for the 65k placement: lemur's default fit with
`--experts-file none` and no `--vram` flag, so it fitted 14 GiB of experts where `--vram 48` fitted
15. The 121,808 row adds `--ctx 122880` and fitted 9 GiB. Greedy, 256 tokens with the end of text
ignored, decode timed without lemur's tracer, one hold, each run in a quiet window (other cores'
mean under 1). Each cell is one run. The sidecar for the WARP levels is sha256 `8f33dca3…`.

| row | prompt tokens | | STRICT | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 65k | 65,498 | decode tok/s | 40.6 | 40.5 | 40.5 | 40.5 | 45.2 | **57.8** | 57.3 | 55.4 |
| 65k | 65,498 | ready → first token | 82.307 s | 54.029 s | 54.131 s | 54.362 s | 54.474 s | 45.629 s | 44.702 s | **43.074 s** |
| 121,808 | 121,820 | decode tok/s | 28.0 | 27.8 | 27.8 | 27.9 | 30.7 | 40.4 | 39.3 | **41.0** |
| 121,808 | 121,820 | ready → first token | 204.281 s | 141.218 s | 140.796 s | 141.282 s | 140.89 s | 121.468 s | 119.613 s | **116.889 s** |

On this card the f16 cache fits beside every layer and the experts at both lengths, and lemur says
so on every level-3-to-7 run: it writes no planar int8 cache. Levels 2 and 3 report level 1 and run
its arithmetic. Levels 4 to 7 decode from the f16 cache, without their planar decode. One traced run
a row, as a witness for STRICT: 39.62 and 26.96 tok/s, first token 83.279 and 204.173 s.

Against `70284fa`, STRICT's first token comes 5.79 s sooner at 65k and 14.43 s sooner at 121,808.
Decode is 2.9% lower at both: 40.6 against 41.8 and 28.0 against 28.85 tok/s, one run against a
median of 2.

Against llama.cpp's server, whose figures are unchanged and not re-raced:

- **65k document:** lemur's first token comes at 82.3 s against llama.cpp's 130.0 s, 1.58×. It
  decodes 40.6 tok/s against 22.2, 1.83×. Its 16 tokens are done at about 82.7 s (first token plus
  15 at its decode rate), against llama.cpp's 130.8 s, 1.58×.
- **121,808-token document**, against llama.cpp on a copy 108 tokens shorter (121,700): lemur's
  first token comes at 204.3 s against llama.cpp's 270.5 s, 1.32×. It decodes 28.0 tok/s against
  19.5, 1.44×. Its 16 tokens are done at about 204.8 s against 271.2 s, 1.32×.

## STRICT's prompt attention launches a KV head's blocks together — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur at `70284fa`, 2026-12-17

**The 30B reaches its first token 21.54 s sooner at 121,808 tokens, with the same text.** STRICT's
prompt attention now orders its blocks so that the blocks on the card at once read one KV head's
keys and values. Its arithmetic is unchanged, and both rows wrote the texts of the `8d10745` table,
`d13102c9e762` and `a6d2aa836f46`.

The method is the `8d10745` table's, at lemur's own fit with `--experts-file none`: `--vram 48` for
the 65k row and `--ctx 122880` for the 121,808 row. Greedy, 256 tokens with the end of text ignored,
decode timed without lemur's tracer, one hold, each run in a quiet window (other cores' mean under
1). Each row is the median of 2 runs, where the `8d10745` rows were one run each.

| row | prompt tokens | experts fitted (lemur's budget · held) | decode tok/s | runs | ready → first token | runs |
|---|---|---|---|---|---|---|
| 65k | 65,498 | 15 GiB · 15,357 MiB | **41.8** | 41.9 · 41.7 | **88.093 s** | 88.177 · 88.008 |
| 121,808 | 121,820 (`--ctx 122880`) | 10 GiB · 10,236 MiB | **28.85** | 28.8 · 28.9 | **218.712 s** | 218.668 · 218.756 |

Against the `8d10745` table, the first token comes 1.77 s (2.0%) sooner at 65k and 21.54 s (9.0%)
sooner at 121,808. Decode is unchanged within a run's spread. One traced run a row, as a witness:
40.94 and 27.75 tok/s, first token 86.537 and 220.726 s.

Against llama.cpp's server, whose figures are unchanged and not re-raced:

- **65k document:** lemur's first token comes at 88.1 s against llama.cpp's 130.0 s, 1.48×. It
  decodes 41.8 tok/s against 22.2, 1.88×. Its 16 tokens are done at about 88.5 s (first token plus
  15 at its decode rate), against llama.cpp's 130.8 s, 1.48×.
- **121,808-token document**, against llama.cpp on a copy 108 tokens shorter (121,700): lemur's first token comes at 218.7 s against llama.cpp's 270.5 s,
  1.24×. It decodes 28.85 tok/s against 19.5, 1.48×. Its 16 tokens are done at about 219.2 s
  against 271.2 s, 1.24×.

## STRICT's decode attention on the tensor cores — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur at `8d10745`, 2026-12-16

**STRICT's 30B decode attention now runs on the tensor cores, held to f32-class accuracy.** Its
error against f64 stays within 2× the previous decode kernel's on every measured shape, so on long
documents its text can change. The texts of the 65k and 121,808 rows and of the chat run were taken
again once, on this build: `d13102c9e762`, `a6d2aa836f46` and `0dc3a84c2cf6`, which were
`8b92b646aabf`, `1cc9910ead80` and `9d18e4263fbe`. The 240 and 1,064 rows keep their texts,
`fefddb5841ba` and `693fd04dca82`.

The method is the `552b226` table's: `--vram 48`, `--experts-file none`, greedy, 256 tokens with the
end of text ignored, decode timed without lemur's tracer, one hold, each run in a quiet window (other
cores' mean under 1). The 240 and 1,064 rows are medians of 3; the 65k and 121,808 rows are one run
each. The experts lemur fitted, and where decode's expert choices ran, are the `552b226` table's: the
gain is the attention.

| row | prompt tokens | experts fitted (lemur's budget · held) | decode tok/s | runs | ready → first token | runs |
|---|---|---|---|---|---|---|
| 240 | 240 | 21 GiB · 21,501 MiB | **105.00** | 104.80 · 105.00 · 105.20 | **2.054 s** | 2.054 · 2.053 · 2.128 |
| 1,064 | 1,008 | 21 GiB · 21,501 MiB | **98.40** | 98.40 · 98.40 · 98.60 | **2.470 s** | 2.470 · 2.467 · 2.485 |
| 65k | 65,498 | 15 GiB · 15,357 MiB | **41.80** | one run | **89.86 s** | one run |
| 121,808 | 121,820 (`--ctx 122880`) | 10 GiB · 10,236 MiB | **28.90** | one run | **240.252 s** | one run |

Against the `552b226` table, decode is 45.1% faster at 65k (41.80 against 28.80 tok/s) and 63.3%
faster at 121,808 (28.90 against 17.70), and 2.3% and 3.5% faster at 240 and 1,064. One traced run a
row, as a witness: 92.84, 86.48, 40.83 and 28.22 tok/s. A chat run, twice, decoded 106.2 and 105.6
tok/s over 399 tokens, its first token 2.499 and 2.504 s after ready.

Against llama.cpp's server, whose figures are unchanged and not re-raced:

- **Decode after 240 and 1,008 tokens:** lemur 3.52× and 3.32× llama.cpp's 29.8 and 29.6 tok/s.
- **First token from a ready model:** at 240 tokens lemur is still behind, 2.054 s against 1.55 s
  (1.33×); at 1,008 it is ahead, 2.470 s against 2.96 s (1.20×).
- **65k document:** lemur decodes 41.80 tok/s against the 22.2 recorded for llama.cpp there, 1.88×,
  and its 16 tokens are done at about 90.2 s (first token plus 15 at its decode rate), against
  llama.cpp's 130.8 s, 1.45×.
- **121,808-token document**, against llama.cpp on a copy 108 tokens shorter (121,700): lemur decodes 28.90 tok/s against llama.cpp's 19.5, 1.48×, and its 16
  tokens are done at about 240.8 s against 271.2 s, 1.13×. 22,757 of lemur's 97,920 decode expert
  choices ran on the CPU, as at `552b226`.

## STRICT with lemur's own fit, timed without the tracer — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur at `552b226`, 2026-12-16

**The method changed: decode is now timed without lemur's tracer.** llama.cpp's server carries no
tracer, and lemur's costs its decode most on short prompts. Measured in this hold, the tracer took
14.6% of decode at 240 tokens (87.61 tok/s traced, median of 3, against 102.60 untraced), 12.4% at
1,064 (one traced run, 83.29 against 95.10) and 1.4% at 65k and 121,808 (28.4 against 28.80, and
17.46 against 17.70). So the short rows' ratios against llama.cpp rise because of the method, not
the code. The tables below this one were timed with the tracer on, and are marked traced.

Otherwise the method of the `e98d97b` table is unchanged: `--vram 48` and no `--vram-experts`,
`--experts-file none`, greedy, 256 tokens with the end of text ignored, one hold, each run in a quiet
window (other cores' mean under 1). Decode and the first token are lemur's own timing line, from a
ready model to the first token and decode from there. The 240 and 1,064 rows are medians of 3; the
65k and 121,808 rows are one run each. Every text, traced or not, is byte for byte the text of the
`e98d97b` table for its row.

| row | prompt tokens | experts fitted (lemur's budget · held) | decode tok/s | runs | ready → first token | runs |
|---|---|---|---|---|---|---|
| 240 | 240 | 21 GiB · 21,501 MiB | **102.60** | 102.70 · 102.50 · 102.60 | **2.066 s** | 2.099 · 2.066 · 2.049 |
| 1,064 | 1,008 | 21 GiB · 21,501 MiB | **95.10** | 96.50 · 95.10 · 94.10 | **2.470 s** | 2.539 · 2.470 · 2.458 |
| 65k | 65,498 | 15 GiB · 15,357 MiB | 28.80 | one run | 90.723 s | one run |
| 121,808 | 121,820 (`--ctx 122880`) | 10 GiB · 10,236 MiB | 17.70 | one run | 243.617 s | one run |

Traced, as the `e98d97b` table was, this build's long rows are the gain the code made: decode at 65k
9.1% faster (28.4 against 26.02 tok/s) and at 121,808 14.4% faster (17.46 against 15.26). The 240
and 1,064 rows traced are level within the spread of traced rounds: 87.61 against 89.76 and 83.29
against 83.57 tok/s. The rows moved with everything that landed on main since `e98d97b`: decode
attention scoring a position and head in one thread with no shuffles, its softmax running a warp a
head right after that head's scores, and the prompt's share of expert heat halving every 8 decode
tokens, so the experts decode keeps choosing win the card. First tokens are within 2% of the
`e98d97b` table. At 240 and 1,064 tokens decode's warm fill copied 1,085 and 1,011 experts (5,187
and 4,833 MiB) after the first token, none of them late; at 65k it copied 4 (19 MiB) and at 121,808
none.

Against llama.cpp's server, whose figures are unchanged and not re-raced:

- **Decode after 240 and 1,008 tokens:** lemur 3.44× and 3.21× llama.cpp's 29.8 and 29.6 tok/s.
- **First token from a ready model:** at 240 tokens lemur is still behind, 2.066 s against 1.55 s
  (1.33×); at 1,008 it is ahead, 2.470 s against 2.96 s (1.20×).
- **65k document:** lemur's 16 tokens are done at about 91.2 s (first token plus 15 at its decode
  rate), against llama.cpp's 130.8 s, 1.43×; it decodes 28.80 tok/s against the 22.2 recorded for
  llama.cpp there, 1.30×.
- **121,808-token document**, against llama.cpp on a copy 108 tokens shorter (121,700): lemur's 16 tokens are done first, at about 244.5 s against 271.2 s
  (1.11×), because its first token comes sooner; llama.cpp still decodes 1.10× faster, 19.5 against
  17.70 tok/s. 22,757 of lemur's 97,920 decode expert choices ran on the CPU, against 33,991 at
  `e98d97b`.

## STRICT with lemur's own fit, re-timed — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur at `e98d97b`, traced, 2026-12-15

The method of the `a81a283` table below, unchanged: `--vram 48` and no `--vram-experts`,
`--experts-file none`, greedy, 256 tokens with the end of text ignored, one hold, each run in a quiet
window (other cores' mean under 1). The 240 and 1,064 rows are medians of 3; the 65k and 121,808 rows
are one run each. Every text is byte for byte the text of the `a81a283` table for its row, the same in
every run.

| row | prompt tokens | experts fitted (lemur's budget · held) | decode tok/s | runs | ready → first token | runs |
|---|---|---|---|---|---|---|
| 240 | 240 | 21 GiB · 21,501 MiB | **89.76** | 88.43 · 89.76 · 90.43 | **2.038 s** | 2.004 · 2.050 · 2.038 |
| 1,064 | 1,008 | 21 GiB · 21,501 MiB | **83.57** | 82.13 · 83.76 · 83.57 | **2.442 s** | 2.417 · 2.442 · 2.473 |
| 65k | 65,498 | 15 GiB · 15,357 MiB | 26.02 | one run | 91.116 s | one run |
| 121,808 | 121,820 (`--ctx 122880`) | 10 GiB · 10,236 MiB | 15.26 | one run | 242.872 s | one run |

Decode is faster on every row: 240 from 86.57, 1,064 from 81.45, 65k from 23.96 and 121,808 from 14.05
tok/s. The rows moved with everything that landed on main since `a81a283`, which includes decode
attention's combine reading its runs a tile at a time, decode attention fitting more blocks on each
multiprocessor, and the coldest resident expert coming from an ordered index. First tokens are within
2% of the `a81a283` table either way. At 240 and 1,064 tokens decode's warm fill copied 1,085 and
1,011 experts (5,187 and 4,833 MiB) after the first token, 0 and 4 of them late; at 65k and 121,808 it
copied none.

Against llama.cpp's server, whose figures are unchanged and not re-raced:

- **Decode after 240 and 1,008 tokens:** lemur 3.01× and 2.82× llama.cpp's 29.8 and 29.6 tok/s.
- **First token from a ready model:** at 240 tokens lemur is still behind, 2.038 s against 1.55 s
  (1.31×); at 1,008 it is ahead, 2.442 s against 2.96 s (1.21×).
- **65k document:** lemur's 16 tokens are done at about 91.7 s (first token plus 15 at its decode
  rate), against llama.cpp's 130.8 s, 1.43×; it decodes 26.02 tok/s against the 22.2 recorded for
  llama.cpp there.
- **121,808-token document**, against llama.cpp on a copy 108 tokens shorter (121,700): lemur's 16 tokens are done first, at about 243.9 s against 271.2 s
  (1.11×), because its first token comes sooner; llama.cpp still decodes 1.28× faster, 19.5 against
  15.26 tok/s. 33,991 of lemur's 97,920 decode expert choices ran on the CPU.

## STRICT with lemur's own fit, re-timed — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur at `a81a283`, traced, 2026-12-15

The method of the `9a927c7` table below, unchanged: `--vram 48` and no `--vram-experts`,
`--experts-file none`, greedy, 256 tokens with the end of text ignored, one hold, each run in a quiet
window (other cores' mean under 1). The 240 and 1,064 rows are medians of 3; the 65k and 121,808
rows are one run each. Every text is STRICT's reference text for its row, the same in every run.

The 1,064 row's text differs from the one recorded at `9a927c7`, and the cause is known: from
`05f0383` (BS-05), the 30B's STRICT prompt attends on the tensor cores in two f16 halves. Under a
recorded ruling, STRICT on the 30B's prompt attention is bounded by accuracy rather than by bytes: a
kernel enters when its error against f64 is at or below the previous kernel's on every measured
shape, and the 30B's STRICT reference texts are taken again on that build. The 1,064 reference had
not been taken again until this hold. Its answer is unchanged byte for byte, through the
end-of-answer token: "The special magic number for recondite-diaper mentioned in the provided text is
**5193295**." What moved is the turn that `--ignore-eos` forces the model to go on writing after it,
from byte 208; a bisect between the two builds names `05f0383` as the first commit with the new
text, and the warm fill does not change it.

| row | prompt tokens | experts fitted (lemur's budget · held) | decode tok/s | runs | ready → first token | runs |
|---|---|---|---|---|---|---|
| 240 | 240 | 21 GiB · 21,501 MiB | **86.57** | 84.55 · 86.57 · 89.63 | **2.057 s** | 2.057 · 2.058 · 2.052 |
| 1,064 | 1,008 | 21 GiB · 21,501 MiB | **81.45** | 81.45 · 80.54 · 83.34 | **2.407 s** | 2.427 · 2.407 · 2.380 |
| 65k | 65,498 | 15 GiB · 15,357 MiB | 23.96 | one run | 90.923 s | one run |
| 121,808 | 121,820 (`--ctx 122880`) | 10 GiB · 10,236 MiB | 14.05 | one run | 243.745 s | one run |

At 240 and 1,064 tokens decode's warm fill copied 1,085 and 1,011 experts (5,187 and 4,833 MiB)
after the first token, 0 and 3 of them late, until the budget was full. At 65k and 121,808 it copied none: the budget is already full when
decode starts. Those two rows moved with everything that landed on main since `9a927c7`, not with the
warm fill.

Against llama.cpp's server, whose figures are unchanged and not re-raced:

- **Decode after 240 and 1,008 tokens:** lemur 2.91× and 2.75× llama.cpp's 29.8 and 29.6 tok/s.
- **First token from a ready model:** at 240 tokens lemur is still behind, 2.057 s against 1.55 s
  (1.33×); at 1,008 it is ahead, 2.407 s against 2.96 s (1.23×).
- **65k document:** lemur is ahead. Its 16 tokens are done at about 91.5 s (first token plus 15 at
  its decode rate), against llama.cpp's 130.8 s, 1.43×; it decodes 23.96 tok/s against the 22.2
  recorded for llama.cpp there.
- **121,808-token document**, against llama.cpp on a copy 108 tokens shorter (121,700): lemur's 16 tokens are done first, at about 244.8 s against 271.2 s
  (1.11×), because its first token comes sooner; llama.cpp still decodes 1.39× faster, 19.5 against
  14.05 tok/s. 33,991 of lemur's 97,920 decode expert choices ran on the CPU.

## STRICT with lemur's own fit — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur at `9a927c7`, traced, 2026-12-13

Qwen3-30B-A3B Q8_0 on one RTX 3090 (24 GB) of the server, run as the README
gives it: `--vram 48` and no `--vram-experts`, so lemur fits as many GiB of experts as fit beside all
48 layers and the prompt's attention cache, and says how many. `--experts-file none`, greedy, 256
tokens with the end of text ignored, the 65k and 121,808 rows with lemur applying the chat template.
Each row is one hold, each run in a quiet window (other cores' mean under 1).
The 240 and 1,064 rows are medians of 3; the 65k and 121,808 rows are one run each. Every text is
the same as STRICT's at `ea8b244` for its row. The only code between `9a927c7` and this release is
the WARP-only fix to the experts the CPU runs beside the card, which STRICT does not run.

| row | prompt tokens | experts fitted (lemur's budget · held) | decode tok/s | runs | ready → first token | runs |
|---|---|---|---|---|---|---|
| 240 | 240 | 21 GiB · 16,308 MiB | **64.72** | 61.60 · 64.72 · 66.47 | **2.185 s** | 2.134 · 2.185 · 2.198 |
| 1,064 | 1,008 | 21 GiB · 16,667 MiB | **59.32** | 55.41 · 60.31 · 59.32 | **2.548 s** | 2.556 · 2.548 · 2.490 |
| 65k | 65,498 | 15 GiB · 15,357 MiB | 18.84 | one run | 167.717 s | one run |
| 121,808 | 121,820 (`--ctx 122880`) | 10 GiB · 10,236 MiB | 11.27 | one run | 499.863 s | one run |

Against llama.cpp's server, whose figures are unchanged and not re-raced (`--n-cpu-moe 34`, about
10 GB of the model on the card, at 240 and 1,008 tokens; the long-document runs as recorded below):

- **Decode after 240 and 1,008 tokens:** lemur 2.17× and 2.00× llama.cpp's 29.8 and 29.6 tok/s.
- **First token from a ready model:** at 240 tokens lemur is behind, 2.185 s against llama.cpp's
  1.55 s (1.41×); at 1,008 it is ahead, 2.548 s against 2.96 s (1.16×).
- **65k document:** lemur is behind. Its first token comes at 167.7 s, after llama.cpp has finished
  its 16 tokens at 130.8 s, and its own 16 are done at 168.5 s (first token plus 15 at its decode
  rate), 1.29× llama.cpp's time.
- **121,808-token document**, against llama.cpp on a copy 108 tokens shorter (121,700): lemur is behind. llama.cpp decodes 1.73× faster, 19.5 against 11.27
  tok/s: lemur's fit leaves room for 10 GiB of experts beside the attention cache, and 35,104 of its
  decode's 97,920 expert choices run on the CPU. Its 16 tokens are done at 501.2 s, 1.85× llama.cpp's
  271.2 s.

```
lemur run --model Qwen3-30B-A3B-Q8_0.gguf --vram 48 --experts-file none --raw --max-tokens 256 \
  --ignore-eos --prompt-file <row's prompt>
```

## Head to head on one RTX 3090 (24 GB) — Qwen3-30B-A3B, lemur at `c32f267`, 2026-12-09

Qwen3-30B-A3B Q8_0 (`Qwen3-30B-A3B-Q8_0.gguf`, sha256 `4ad960d180b16f56…`) on an RTX 3090 (24 GB),
the same file for both runtimes and only that card visible to either. The same harness, prompt and
clock as above: 256 tokens, greedy, one untimed run and then five timed. **This is decode after a
short prompt**: the race prompt is a one-line request, so the context stays under 300 tokens.

lemur preloads the experts that earlier runs chose, from a counts file. So it raced three times, at
the same `--vram 48 --vram-experts 20`, each with a counts file of its own:

| runtime | counts | decode tok/s, median of 5 | runs | vs llama.cpp |
|---|---|---|---|---|
| lemur, learned from other prompts | three coding prompts, the file restored before every run | **67.2** | 68.3 · 66.1 · 69.3 · 65.0 · 67.2 | **1.21×** |
| lemur, first run | none (`--experts-file none`) | 68.8 | 67.9 · 68.8 · 68.8 · 68.3 · 68.9 | 1.24× |
| lemur, learned from this prompt | an empty file, learned by the untimed run | 82.9 | 82.3 · 82.9 · 83.0 · 82.9 · 82.9 | 1.50× |
| llama.cpp (`llama-server`, build `aa16847`) | `-ngl 999 --n-cpu-moe 13` | 55.4 | 55.4 · 55.8 · 54.1 · 54.8 · 55.5 | — |

**The headline is the first row**: a prompt unlike the ones lemur learned from, at 1.21× llama.cpp.
Learning from other prompts did not beat a first run: 0.98× of it, within the runs' spread. The
third row is lemur's best case, a person repeating the same kind of request.

On the card, lemur's used memory rose by 20997 MiB, and by 22085 MiB with the coding prompts'
experts preloaded; llama-server's own process held 23398 MiB. The model's 6144 experts take
28.69 GiB, more than the card, so neither runtime can hold the whole model: this prompt chose 4055
of them (18.93 GiB), which is why lemur at 21 and 22 GiB placed the same 20229 MiB as at 20 and ran
at the same speed (83.1 to 84.0 tok/s on 128 tokens).

**The text.** All 15 timed lemur runs gave one text, byte-identical to lemur's text in the race
below. llama.cpp's five texts are identical to each other and agree with lemur's for their first
615 characters, then diverge, as in the race below. Run again without ignoring the end of text,
each runtime gave its race text byte for byte, so the model had not ended inside the 256 tokens and
no run timed tokens forced past its end.

llama.cpp ran at the fastest one-card placement measured here, 128 tokens, two runs each:

| llama.cpp placement | decode tok/s |
|---|---|
| no placement flags: its default `--fit` | 53.7 · 54.1 |
| `-ngl 999 --n-cpu-moe 12` | does not fit (`cudaMalloc` out of memory) |
| `-ngl 999 --n-cpu-moe 13` | **56.0 · 56.2** |
| `-ngl 999 --n-cpu-moe 14` | 52.9 · 52.2 |
| `-ngl 999 --n-cpu-moe 16` | 49.3 · 46.6 |

**Longer prompts turn it round.** On an RTX 3090 (24 GB), lemur at `dc628a7` with `--vram 48
--vram-experts 8 --experts-file none` against llama.cpp `aa16847` with `-ngl 999 --n-cpu-moe 34`,
256 tokens with the end of text ignored: after 240 prompt tokens lemur decoded 41.0 tok/s against
29.9 (one run each), after 3 840 tokens 25.8 against 29.1, and after 16 128 tokens 21.1 against 27.8
(median of three each). Whether lemur's attention or its expert cache loses that time is not yet
measured.

A process outside the race uses the card in bursts; every run is logged against it, and a row
with a run it overlapped was run again whole.

## WARP_SPEED on the 30B, beta — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur at `f62fa45`, 2026-12-11

The first timed rows of the warp ladder on the 30B. Qwen3-30B-A3B Q8_0 on one RTX 3090 (24 GB) of the
server, with `--layers 48 --vram-experts 8 --experts-file none` and the
model's `.warp` file beside it. The prompt is the RULER needle-in-a-haystack document of the tables
below; each run generates 256 tokens with the end of text ignored, and the needle was found in every
run. Medians of 3, one process per run, a warm-up run excluded, all runs listed. **The warp rows are
beta: on the 30B the sense rail passes level 1 at `99b0737` (agreement 99.19%, perplexity −0.87%, exact 40/40, needles 10/10; one prompt's correct answer repeats a phrase four times while listing twenty days, and is excused by hand). At `4bc2834`, from which levels 2 and 3 run level 1's arithmetic on the 30B, so the verdicts below for those two levels describe earlier builds, level 1 is beta, because n04 loops: given 512 tokens, it reaches the right code word and then, from token 433, repeats its answer line “Answer: BADGER-5530” 7 times to that limit, where STRICT ends at 246. STRICT forced onto level 1's text picks level 1's token at every position from 413 to 511, so on that branch STRICT writes the same loop; the rail excused it for that, and a loop STRICT shares no longer clears a level (the rail's own check stopped at 256 tokens, before the loop began at 433). Race prompt_of(20) repeats a phrase from its own prompt four times while listing twenty days correctly, and is excused by hand. Agreement 99.09%, perplexity −0.883% ± 0.224%, exact 40/40, needles 10/10. That run used lemur's own fit on one 24 GB card (all 48 layers and 20 to 21 GiB of experts in VRAM, no placement file), and over its 65 prompts lemur reported 520,475 of 23,620,992 expert runs on the CPU, 2.20%, and 370,210 of 2,555,520 in decode, 14.49%. At `25c758d`, on the 30B on one 24 GB card with lemur's own fit (all 48 layers and 20 GiB of experts in VRAM, no placement file; on the n04 rerun, lemur reported 24,074 of 2,430,720 expert runs on the CPU over the whole run, and 16,929 of 196,224 in decode, 8.6%), it fails on looping answers alone: race prompt_of(20) loops on a four-word phrase, and n04, given 512 tokens, runs to that limit repeating a four-word phrase 18 times and ends on a wrong code word, where STRICT ends at 246 with the right one; agreement 99.16%, perplexity −0.874% ± 0.225%, exact 40/40, needles 10/10. At `0afac1b`, before levels 2 and 3 ran level 1's arithmetic, the rail passed them; that verdict is superseded by level 1's at `4bc2834` (agreement 99.25%, perplexity −0.90% ± 0.23%, exact 40/40, needles 10/10, no answer of 65 looping, one excused where STRICT's own fork writes the same pattern). At `ea8b244`, the build the WARP examples were captured with, level 2 fails it on one answer: n04, given 512 tokens, runs to that limit with no answer and a four-word phrase repeated 16 times, where STRICT ends at 246 with the right code word; agreement 99.25%, perplexity −1.041% ± 0.211%, exact 40/40, needles 10/10. Level 3's text is level 2's on all 65 items: no int8 prompt-attention row covers the 30B's heads, so level 3 is no verdict on int8. The 30B's level 4 to 9 verdicts here were all measured with a calibrated sidecar, packed by `lemur warp-pack --calib`; a sidecar packed without `--calib`, such as the one beside the weights on the server, has no moe.lda correction and no act.clip clips, so a run with it is not the run railed here. Level 4 fails it at `0afac1b` on one looping answer: asked to continue the days 1 to 48, it writes one sentence and then repeats “The lemur is learning the manual.” to its 128-token limit, where STRICT continues the days, and STRICT forced onto level 4's first token does not loop. The rest holds: agreement 97.72%, perplexity +0.022% ± 0.309%, exact 39/40, needles 10/10, with 7 answers excused, 5 where STRICT forced onto level 4's branch trips the same check (france; days 1–32; remember 90210 over 10 days and over 30 days; race prompt_of(20)) and 2 near-ties at the first token (n08, n10). The cause is the gear level 4 adds, moe.lda, which runs 6 of the 8 experts a token and is on at every level from 4 to 10. Re-run at `58a8fc9` with the same sidecar and command, level 4 still fails, now on two needles, and days 1 to 48 is no longer flagged. With the needles given 256 tokens, n03 answers HERON-7781 and then repeats \boxed{HERON-7781} to its limit; it repeats only with moe.lda and act.clip on together, and with either one held it does not, so holding the cheaper of the two is the fix in progress. n04 is counted for length only: it reasons to the right code word, repeats nothing STRICT does not, and has not ended by 256 tokens, where STRICT ended at 246. The rest holds: agreement 97.56%, perplexity −0.37% ± 0.35%, exact 39/40 where STRICT is right on all 40, needles 10/10, with 9 answers excused, 5 where STRICT forced onto level 4's branch trips the same check (france; days 1–24; days 1–32; remember 90210 over 30 days; n02) and 4 near-ties at the first token (n07, n08, n09, n10). Level 5 fails it too at `0afac1b`, on four answers that repeat themselves, none of them level 4's loop, which is gone at level 5. Three repeat after a right answer where STRICT goes on to new text: f12 answers that the currency of Japan is the yen and then repeats the question and the answer; n03 repeats “The secret code word is HERON-7781.”; n06 repeats \boxed{90210}. In the fourth, days 1–40, a four-word phrase from the problem's own wording recurs four times. The rest holds: agreement 97.22%, perplexity +0.561% ± 0.316%, exact 40/40, needles 10/10, with 10 answers excused, 6 where STRICT forced onto level 5's branch trips the same check (france; days 1–32; remember 90210 over 10 days and over 30 days; race prompt_of(30); f02) and 4 near-ties at the first token (n07, n08, n09, n10). Level 5 adds 4-bit experts (experts.q4_0) to level 4's moe.lda. Level 6 fails it too at `0afac1b`, on three answers that repeat themselves: n03 again, which answers HERON-7781 and then repeats \boxed{HERON-7781}; days 200–230, where a four-word phrase from the problem's own wording recurs four times, as in level 5's days 1–40; and a new one, colours, which takes STRICT's own branch, writes a right paragraph, and then cycles two sentences about colours 30 degrees apart to its 128-token limit, where STRICT on that branch moves on to the sum. Level 5's f12 and n06 do not repeat at level 6. At `4bc2834`, with the calibrated sidecar, level 6 fails it again on three answers: colours forks at token 2 and repeats a four-word phrase 4 times; race prompt_of(30) forks at token 43 and repeats one 9 times; and n04 gives the right code word but runs to the 256-token limit, where STRICT ends at 246. STRICT forced onto level 6's branch trips none of the three. The rest holds: agreement 96.91%, perplexity +0.494% ± 0.370%, exact 40/40, needles 10/10, with 7 answers excused where STRICT on level 6's branch trips the same check (france; days 1–3; days 1–32; remember 90210 over 10 days and over 30 days; race prompt_of(20); f02) and 4 near-ties at the first token (n07 to n10). The rest holds: agreement 96.94%, perplexity +0.543% ± 0.389%, exact 40/40, needles 10/10, with 13 answers excused, 9 where STRICT forced onto level 6's branch trips the same check (france; days 1–3, days 1–32 and days 1–40; remember 90210 over 10 days and over 30 days; race prompt_of(20) and prompt_of(30); f02) and 4 near-ties at the first token (n07, n08, n09, n10). Level 7 fails it at `0afac1b` on perplexity, the first 30B level to: +26.33% ± 6.20% over 17,841 tokens, judged +36.53% against a bar of +9.00%, where level 6 was +0.54%. The rest holds: agreement 95.25%, exact 39/40, needles 10/10, and no answer of 65 looping, with 12 excused, 8 where STRICT forced onto level 7's branch trips the same check (days 1–3, days 1–32 and days 1–40; remember 90210 over 10 days and over 30 days; race prompt_of(20) and prompt_of(30); f02) and 4 near-ties at the first token (f03, n07, n09, n10). Level 7 adds moe.keep, which lets each of the 48 MoE layers route only among the 96 of its 128 experts that its keep-list keeps. Level 8 fails it at `4bc2834`, on perplexity and on answers that repeat themselves: perplexity +37.371% ± 6.925% over 17,841 tokens, judged +48.762% against its bar of +14.00%, and 3 answers of 65 repeating (race prompt_of(3), which lists days 1–3; remember 4417 over 10 days; f09). Agreement 93.53%, exact 38/40 (a07 and a10, both arithmetic, lost where STRICT is right), needles 10/10, with 11 excused: 1 near-tie at the first token (cache, 0.12 nats) and 10 where STRICT, run on from the level's first divergent token, trips the same degeneracy checks (days 1–32; days 1–40, race prompt_of(40); days 200–230; f02; n02; race prompt_of(20) and prompt_of(30); remember 4417 over 30 days; remember 90210 over 10 days and over 30 days), each listed with the checks it trips on [level 8's page](warp/WARP_8.md). It replaces the verdict at `5c86a86`, where lemur also reported level 8 and the rail failed it on the same two counts: perplexity judged +49.42%, 2 answers repeating, agreement 93.41%. Level 8 runs each token on 4 of its experts with the LDA correction and level 7's keep-lists. Level 9 fails it at `0afac1b` on perplexity and on answers that repeat themselves: perplexity +37.66% ± 7.15% over 17,841 tokens, judged +49.42% against its bar of +20.00%, and 4 answers of 65 repeating, none of them a new shape. Three are level 5's, repeating after an answer where STRICT goes on (a04, which answers 1000 and then repeats “Answer: 1000”; remember 4417 over 10 days; days 1–32, which repeats \boxed{32} and a sentence of the problem), and one is level 6's colours cycle. Agreement 93.41%, exact 37/40, needles 10/10, with 10 excused, 9 where STRICT forced onto level 9's branch trips the same check (days 1–24, days 1–40 and days 200–230; remember 90210 over 10 days and over 30 days; race prompt_of(20) and prompt_of(30); f01; f02) and 1 near-tie at the first token (cache). lemur reports level 9, and runs each token on 4 of its experts with the LDA correction and level 7's keep-lists. Level 10 runs the same arithmetic as level 9 on the 30B, so it shares level 9's FAIL: no level-10 step engages on this model without `--warp-int8-attn` or `--warp-q4h-experts`, and over 64 tokens on 2 prompts, at `a945a7f`'s arithmetic, level 10 wrote level 9's text on both, where level 7 against level 8 and level 9 with int8 attention forced on against level 8 differed on both; level 8 against level 9 differed on one**, and each warp level's text differs
from STRICT's, as the text column says.

**The needles, re-scored with room to answer.** The sense rail now gives each 30B needle question 256 tokens and reads the answer wherever it stands after the model's reasoning (`789b1c7`). At the old 32 tokens it measured whether the answer came first, and Qwen3 reasons first, so STRICT itself scored 1 of 10 and the needle column could not see a loss. Re-scored on one RTX 3090 with 21 GiB of experts on the card and `--experts-file none`: STRICT and every warp level from 1 to 10 find all 10 needles, none lost, and every level's text differs from STRICT's on all 10, so the comparison could have disagreed. STRICT, level 1 and level 2, run a second time, wrote the same text as the first time. No needles figure above changes; each now measures recall. The 30B rows above labelled levels 2 and 3 are level 2's arithmetic, and stand as measured: the experts the CPU runs beside the card take level 2's G04 rows (the row tile) where the CPU has AVX-VNNI, as the server's does, and level 3 adds nothing a card run of the 30B takes, so the two wrote the same text on all 10 needles, where level 2's differs from level 1's on all 10. lemur reports `warp_level=2` for both since `d25c5fb`; before it, it printed 1.

lemur was timed alone. The llama.cpp `aa16847` figures are the ones already on this board, not re-run:
prompt and decode from *Reading the prompt, and decode after it*, from ready from *The first token,
from launch and from ready*. A ratio above 1 means lemur is ahead.

| prompt tokens | lemur | decode tok/s | runs | × llama.cpp | from ready | runs | × llama.cpp | peak VRAM | text |
|---|---|---|---|---|---|---|---|---|---|
| 240 | STRICT | 43.4 | 44.5 · 43.4 · 42.3 | 1.46× | 2.34 s | 2.32 · 2.34 · 2.38 | 0.66× | 9,924 MiB | same text every run |
| 240 | level 1 | 41.6 | 42.8 · 41.6 · 41.6 | 1.40× | 2.29 s | 2.28 · 2.30 · 2.29 | 0.68× | 10,788 MiB | differs from STRICT from byte 653 |
| 240 | level 6 | 121.1 | 118.6 · 121.3 · 121.1 | 4.06× | 1.68 s | 1.71 · 1.68 · 1.67 | 0.92× | 13,292 MiB | differs from STRICT from the first byte |
| 240 | level 9 | 153.2 | 154.1 · 153.2 · 152.8 | 5.14× | 1.61 s | 1.61 · 1.70 · 1.60 | 0.96× | 11,308 MiB | differs from STRICT from the first byte |
| 240 | level 10, 4-bit experts on (see below) | 68.7 | 68.7 · 68.6 · 68.8 | 2.31× | 10.55 s | 10.55 · 10.57 · 10.54 | 0.15× | 11,340 MiB | differs from STRICT from the first byte |
| 1008 | STRICT | 34.2 | 34.8 · 34.0 · 34.2 | 1.16× | 2.93 s | 2.92 · 2.99 · 2.93 | 1.01× | 10,116 MiB | same text every run |
| 1008 | level 1 | 34.7 | 35.4 · 34.6 · 34.7 | 1.17× | 2.67 s | 2.63 · 2.67 · 2.68 | 1.11× | 10,980 MiB | differs from STRICT from byte 438 |
| 1008 | level 6 | 101.8 | 101.8 · 99.8 · 103.2 | 3.44× | 1.81 s | 1.81 · 1.96 · 1.81 | 1.63× | 13,516 MiB | differs from STRICT from the first byte |
| 1008 | level 9 | 132.7 | 133.2 · 132.7 · 132.6 | 4.48× | 1.91 s | 1.88 · 1.93 · 1.91 | 1.55× | 11,660 MiB | differs from STRICT from the first byte |
| 1008 | level 10, 4-bit experts on (see below) | 69.6 | 69.5 · 69.6 · 69.7 | 2.35× | 11.52 s | 11.51 · 11.52 · 11.55 | 0.26× | 11,788 MiB | differs from STRICT from the first byte |
| 3840 | STRICT | 31.9 | 31.9 · 31.9 · 31.7 | 1.09× | 5.62 s | 5.62 · 5.71 · 5.54 | 1.42× | 10,436 MiB | same text every run |
| 3840 | level 1 | 56.8† | 57.0 · 56.8 · 55.5 | not comparable† | 4.54 s | 4.54 · 4.70 · 4.46 | 1.76× | 11,300 MiB | differs from STRICT from byte 45; after the answer ends, a span repeats 6 or more times back to back† |
| 3840 | level 6 | 95.2 | 95.3 · 95.2 · 94.8 | 3.24× | 2.79 s | 2.78 · 2.81 · 2.79 | 2.88× | 13,836 MiB | differs from STRICT from the first byte |
| 3840 | level 9 | 123.3 | 123.3 · 123.5 · 123.3 | 4.19× | 2.85 s | 2.85 · 2.85 · 2.88 | 2.81× | 11,596 MiB | differs from STRICT from the first byte |
| 3840 | level 10, 4-bit experts on (see below) | 66.9 | 67.0 · 66.9 · 66.7 | 2.28× | 12.65 s | 12.70 · 12.64 · 12.65 | 0.63× | 12,204 MiB | differs from STRICT from byte 153 |

llama.cpp's figures: 240 tokens, decode 29.8 tok/s and from ready 1.55 s; 1008 tokens, decode 29.6 tok/s and from ready 2.96 s; 3840 tokens, decode 29.4 tok/s and from ready 8.01 s.

**After a 240-token prompt, lemur decodes 1.46× llama.cpp at STRICT, 4.06× at level 6 and 5.14× at level 9; after 1008 tokens, 1.16×, 3.44× and 4.48×; after 3840, 1.09×, 3.24× and 4.19×. From ready, lemur is behind at 240 tokens at every level, from 0.66× at STRICT to 0.96× at level 9, and ahead at 1008 and 3840 at STRICT and levels 1, 6 and 9, 1.01× to 2.88×. Level 10 with its 4-bit experts on is behind at every length. Both levels timed here fail the sense rail: level 6 on three answers that repeat themselves, and level 9 on perplexity and four answers that repeat themselves.**

† Level 1 at 3840 tokens: every run answers the question and ends its answer. The board times 256 generated tokens, so generation is forced on past that end (`--ignore-eos`), and from there the model copies the prompt's filler. The repeated span is in that copied tail, not in the answer. Decode over those copied tokens ran faster than STRICT's, so this row's decode is not comparable to STRICT's or llama.cpp's. Its time from ready is unaffected.

### Level 10 re-timed at `faffa39`, its 4-bit experts held

Level 10 at `f62fa45` above ran with its rotated 4-bit experts on. At `faffa39` they are held, off unless `--warp-q4h-experts` asks for them, and level 10 keeps level 9's experts. Timed the same way, beside level 9 at `f62fa45`:

| prompt tokens | lemur | decode tok/s | runs | × llama.cpp | from ready | runs | × llama.cpp | peak VRAM | text |
|---|---|---|---|---|---|---|---|---|---|
| 240 | level 9 | 153.2 | 154.1 · 153.2 · 152.8 | 5.14× | 1.61 s | 1.61 · 1.70 · 1.60 | 0.96× | 11,308 MiB | differs from STRICT from the first byte |
| 240 | level 10, 4-bit experts held, at `faffa39` (contains the hold `0523012`); runs level 9's arithmetic: expert.q4h held | 152.0 | 152.0 · 150.7 · 152.3 | 5.10× | 1.66 s | 1.66 · 1.68 · 1.66 | 0.93× | 11,340 MiB | differs from STRICT from the first byte |
| 1008 | level 9 | 132.7 | 133.2 · 132.7 · 132.6 | 4.48× | 1.91 s | 1.88 · 1.93 · 1.91 | 1.55× | 11,660 MiB | differs from STRICT from the first byte |
| 1008 | level 10, 4-bit experts held, at `faffa39` (contains the hold `0523012`); runs level 9's arithmetic: expert.q4h held | 132.4 | 132.7 · 132.1 · 132.4 | 4.47× | 1.81 s | 1.83 · 1.81 · 1.80 | 1.63× | 11,724 MiB | differs from STRICT from the first byte |
| 3840 | level 9 | 123.3 | 123.3 · 123.5 · 123.3 | 4.19× | 2.85 s | 2.85 · 2.85 · 2.88 | 2.81× | 11,596 MiB | differs from STRICT from the first byte |
| 3840 | level 10, 4-bit experts held, at `faffa39` (contains the hold `0523012`); runs level 9's arithmetic: expert.q4h held | 124.2 | 124.4 · 123.9 · 124.2 | 4.22× | 2.76 s | 2.75 · 2.77 · 2.76 | 2.90× | 11,660 MiB | differs from STRICT from byte 44 |

**With its 4-bit experts held, level 10 times the same as level 9 on the 30B, within 10% at every length: from ready 1.66 / 1.81 / 2.76 s against level 9's 1.61 / 1.91 / 2.85 s, decode 152.0 / 132.4 / 124.2 tok/s against 153.2 / 132.7 / 123.3, at 240, 1008, 3840 tokens. On the 30B, level 10 adds no speed over level 9 yet.**

Peak VRAM is the most memory lemur's processes held, sampled through the warm-up and the timed runs. **From ready here is lemur's own clock**: its timing line, from READY to the first token. It is not the clock of the lemur rows in *The first token, from launch and from ready*, so do not compare lemur's from-ready across the two tables; and llama.cpp's figure is that table's harness clock, so the from-ready ratio compares two instruments.
## WARP_SPEED on Qwen3-0.6B, beta — one RTX 3090 (24 GB), lemur at `0afac1b` (level 1 at `6eaf6ea`), 2026-12-11

The warp ladder timed on the small model. Qwen3-0.6B Q8_0 in a container on one RTX 3090 (24 GB) of
the server, with the model's `.warp` and placement files beside it. The prompt is the RULER
needle-in-a-haystack document; each run generates 256 tokens with the end of text ignored, and the
needle was found in every run. Medians of 3, one process per run, a warm-up run excluded, all runs
listed. **The warp rows are beta; on an RTX 3090 the sense rail passes level 6 at `f62fa45` (agreement 99.09%, perplexity +0.88% ± 0.25%, exact 40/40, needles 10/10, 0 of 65 answers looping)**, and level 9 at `99b0737` is beta, because f03 loops, repeating “The answer is Ottawa.” from token 5, which a loop STRICT makes on the same branch no longer clears (agreement 99.03%, perplexity +0.41% ± 0.24%, exact 40/40, needles 10/10). Both runs read the sidecar's static clips, the highest card gear that ran, so lemur now reports level 4 for each. **Level 4 itself passes at `011b9ad`, asked for as `--warp-speed=7`, which reports level 4 and runs its arithmetic (agreement 99.31%, perplexity +0.05% ± 0.32%, exact 40/40, needles 10/10, 0 of 65 answers looping, with 3 forks excused where STRICT loops on the same branch).** On one 613-token passage, the per-token scores of `--warp-speed=7` and `--warp-speed=10` match level 4's bit for bit, where STRICT's differ at all 613. Levels 5, 6, 8 and 9 report 4 on this card by the same rule, untested by score. Each warp level's text differs from STRICT's, as the text
column says.

lemur was timed alone. The llama.cpp `aa16847` and vLLM 0.25.1 (W8A8) figures are the ones already on
this board, not re-run. A ratio above 1 means lemur is faster. From launch is the bench's clock on the
pipe, from spawning lemur, the container's start included, to its first token. Every launch here is a
first launch, kernels compiled at launch: each run is a fresh container with no kernel cache mounted, so
the driver compiles every kernel each time, and a repeat launch on a warm cache would be sooner. From
ready is lemur's own timing line, to the microsecond, and the prompt rate is the prompt's tokens over it.

| prompt tokens | lemur | decode tok/s | runs | × llama.cpp | × vLLM | prompt tok/s | × llama.cpp | × vLLM | from first launch | runs | from ready | text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 264 | STRICT | 624.7 | 623.8 · 625.8 · 624.7 | 1.41× | 1.60× | 40,534 | 2.00× | 1.23× | 5.97 s | 5.97 · 5.85 · 6.00 | 6.513 ms | same text every run; repeats after the answer ends† |
| 264 | level 1 (`6eaf6ea`) | 634.0 | 633.1 · 634.2 · 634.0 | 1.43× | 1.62× | 47,009 | 2.32× | 1.43× | 5.83 s | 5.70 · 5.86 · 5.83 | 5.616 ms | differs from STRICT from byte 167; after the answer ends, a span repeats 6 or more times back to back† |
| 264 | level 3 | 635.1 | 636.6 · 635.1 · 635.1 | 1.43× | 1.62× | 46,471 | 2.29× | 1.42× | 5.93 s | 6.04 · 5.93 · 5.86 | 5.681 ms | differs from STRICT from byte 167; after the answer ends, a span repeats 6 or more times back to back† |
| 264 | level 6, reported as 4 (its static clips are the highest gear that ran) | 634.8 | 635.9 · 634.7 · 634.8 | 1.43× | 1.62× | 47,714 | 2.35× | 1.45× | 5.80 s | 5.98 · 5.80 · 5.77 | 5.533 ms | differs from STRICT from the first byte |
| 264 | level 9, reported as 4 (its static clips are the highest gear that ran) | 634.8 | 635.0 · 634.1 · 634.8 | 1.43× | 1.62× | 47,757 | 2.36× | 1.45× | 5.83 s | 5.84 · 5.83 · 5.82 | 5.528 ms | differs from STRICT from the first byte |
| 264 | level 10 (runs level 4's arithmetic: proj.q4h held) | 634.1 | 636.5 · 634.1 · 634.1 | 1.43× | 1.62× | 47,817 | 2.36× | 1.46× | 5.78 s | 5.78 · 5.84 · 5.78 | 5.521 ms | differs from STRICT from the first byte |
| 528 | STRICT | 592.0 | 592.0 · 592.2 · 591.7 | 1.39× | 1.53× | 48,650 | 2.03× | 0.95× | 5.95 s | 5.88 · 5.95 · 5.97 | 10.853 ms | same text every run; repeats after the answer ends† |
| 528 | level 1 (`6eaf6ea`) | 603.8 | 603.8 · 603.9 · 603.8 | 1.41× | 1.56× | 60,998 | 2.55× | 1.19× | 5.78 s | 5.78 · 5.88 · 5.76 | 8.656 ms | differs from STRICT from byte 287; after the answer ends, a span repeats 6 or more times back to back† |
| 528 | level 3 | 604.3 | 603.5 · 604.3 · 604.3 | 1.41× | 1.56× | 61,041 | 2.55× | 1.19× | 5.83 s | 5.83 · 5.68 · 5.83 | 8.650 ms | differs from STRICT from byte 287; after the answer ends, a span repeats 6 or more times back to back† |
| 528 | level 6, reported as 4 (its static clips are the highest gear that ran) | 605.3 | 605.3 · 605.8 · 603.6 | 1.42× | 1.57× | 62,030 | 2.59× | 1.21× | 5.77 s | 5.87 · 5.77 · 5.75 | 8.512 ms | differs from STRICT from the first byte |
| 528 | level 9, reported as 4 (its static clips are the highest gear that ran) | 604.4 | 606.0 · 604.4 · 602.9 | 1.41× | 1.56× | 62,052 | 2.59× | 1.21× | 5.83 s | 5.83 · 5.84 · 5.81 | 8.509 ms | differs from STRICT from the first byte |
| 528 | level 10 (runs level 4's arithmetic: proj.q4h held) | 605.5 | 605.5 · 602.8 · 605.9 | 1.42× | 1.57× | 61,805 | 2.58× | 1.21× | 5.78 s | 5.67 · 5.78 · 5.87 | 8.543 ms | differs from STRICT from the first byte |

Level 1's rows are from `6eaf6ea` and were not timed again at `0afac1b`: that build changes how levels 3
and up attend in the prompt (f16, as level 1 already did, except where int8 was measured to win), not level 1.

Answer quality checked on the RTX 3060: on the per-card prompt fallback (lemur `0afac1b`), the sense rail passes Qwen3-0.6B at levels 3, 6, 9 and 10, each the same: agreement 99.49%, perplexity +0.664% ± 0.141% over 17,841 tokens (tightest bar +1.50%, at level 3), exact 40/40 (STRICT right on 36), needles 10/10, no answer of 69 degenerate. That machine had no `.warp` sidecar for the 0.6B, so levels 6, 9 and 10 ran no card gear above level 1, and from `86cba9e` lemur reports level 1 for each of them there. On the RTX 3060, levels 6, 9 and 10 answer all 101 items byte-identically; level 3 differs from them only on the 6 longest needles (11k–24k characters), where int8 engages past 3,072 tokens, and answers all 6. It is not a verdict on the RTX 3090 rows above: there level 3 switches to int8 from 4,096 tokens, not 3,072.

The rivals: 264 tokens, decode llama.cpp 442.9 and vLLM 391.4 tok/s, prompt llama.cpp 20,264 and vLLM 32,825 tok/s; 528 tokens, decode llama.cpp 427.4 and vLLM 386.6 tok/s, prompt llama.cpp 23,925 and vLLM 51,231 tok/s.

**On the 0.6B, lemur's decode leads at STRICT: 624.7 tok/s after 264 tokens, 1.41× llama.cpp and 1.60× vLLM; 592.0 tok/s after 528 tokens, 1.39× llama.cpp and 1.53× vLLM. The warp levels add at most 2.3% to that on this model.**

**From a first launch, kernels compiled at launch, every warp level now reaches its first token as soon as STRICT does: 5.77 to 5.93 s at the warp levels and 5.95 to 5.97 s at STRICT.** At `f62fa45`, where warp compiled its kernels a second time, the warp levels took 10.37 to 10.51 s and STRICT 5.55 to 5.58 s, on the same machine and prompts.

**Reading the prompt, lemur leads llama.cpp at every level and length. After 264 tokens it also leads vLLM at every level: 40,534 tok/s at STRICT, 1.23× vLLM's 32,825. After 528 tokens lemur is behind vLLM W8A8 at STRICT, by 5%: 48,650 tok/s against vLLM's 51,231 (0.95× its pace).** Level 1 (1.19×), level 3 (1.19×), level 6 (1.21×), level 9 (1.21×) and level 10 (1.21×) read it faster than vLLM. STRICT's 0.5 ms behind vLLM there is the price of its exact Q8_0 arithmetic: measured separately on the same RTX 3090, lemur's matrix multiplications over a 528-token prompt take 7.66 ms at STRICT, 4.76 ms at level 1 and about 4.93 ms in vLLM.

† Every run answers and ends its answer. The board times 256 generated tokens, so generation is forced on past that end (`--ignore-eos`), STRICT included, and the repetition is in that tail, not in the answer. Decode counts those tokens, as it does for every runtime on this board.

### First launch and repeat launch — lemur at `9c33422`, 528 prompt tokens

The kernel cache, timed on the same RTX 3090. A first launch keeps no kernel cache, so a fresh container compiles every kernel; a repeat launch keeps the cache between runs, and every timed repeat run was checked to have read all of its kernels from the cache. From launch is bench-press's clock from spawning the container to lemur's first token, so the container's start is inside every figure. 2 rounds of 3 timed runs each, first and repeat in opposite order in each round; every timed run's answer was correct.

| lemur | first launch | runs | repeat launch | runs | from ready, first · repeat |
|---|---|---|---|---|---|
| STRICT | 6.00 s | 5.90 · 6.05 · 5.99 · 5.97 · 6.02 · 6.01 | 0.78 s | 0.78 · 0.69 · 0.76 · 0.83 · 0.77 · 0.81 | 10.874 · 10.923 ms |
| level 6 | 5.83 s | 5.84 · 5.80 · 5.89 · 5.88 · 5.82 · 5.80 | 0.68 s | 0.63 · 0.67 · 0.68 · 0.75 · 0.77 · 0.64 | 8.535 · 8.539 ms |

**With the kernel cache warm, lemur reaches its first token 0.68 to 0.78 s after the container is spawned, against 5.83 to 6.00 s on a first launch.** From ready to the first token is the same either way: the cache changes how lemur starts, not how fast it reads the prompt.

**How much of a repeat launch is the container.** Timed on its own on the same server and card, Docker 29.9.1 starts a container that runs nothing to its first process in a median 278 ms, 430 ms with the card attached and 440 ms with lemur's own launch flags, over 10 rounds taken in rotation, 1-minute load 2.2–2.5. That is about 57% of STRICT's 0.775 s repeat launch above, which leaves about 0.335 s for lemur itself. The two figures were taken in different sessions, so that remainder is good to about ±0.1 s. No other runtime was timed beside it.

Peak VRAM was not sampled: lemur ran in a container.

## WARP_SPEED on Qwen3-0.6B on the CPU, beta — lemur at `f62fa45`, level 3 at `b407a98`

The same model and prompt as the card section above, in a container on the server's CPU only, with
the model's `.warp` and placement files beside it. Each run generates 256 tokens with the end of
text ignored, and the needle was found in every run. Medians of 3, one process per run, a warm-up
run excluded, all runs listed. **The warp rows are beta.** **On the CPU, level 3 now holds its int8 attention scores in the prompt, so it runs level 2's arithmetic, and on a Core i9-13900F at `b407a98` it is beta, because n04 loops, repeating “Answer:” from token 18, a loop the rail excused where STRICT loops on the same branch and which that no longer clears: agreement 99.44%, perplexity +0.405% ± 0.131%, exact 40/40, needles 10/10.** Over 15 rounds on that machine its first token came in 0.285 s, against 0.336 s with the int8 scores on (paired, 0.830 of the time) and level 2's 0.284 s, and it decoded 65.7 tok/s against 64.6 and level 2's 65.1: on the CPU, level 3 runs at level 2's speed. `--warp-int8-attn` turns the scores back on. The level 3 rows below are timed at `b407a98`, with the hold; STRICT, timed again in the same session as a drift control, moved 2.2% or less from its `f62fa45` row on every figure. **On the CPU, lemur runs the level asked for, and from `b8876d3` it reports the level whose arithmetic ran: the 0.6B on a CPU with AVX-VNNI and no TEAL section in its sidecar reports 1, 2, 3, 3, 3, 6, 6, 6, 9 and 10 for levels 1 to 10; with a TEAL section, which stays held, levels 7 and 8 report 7.** Levels 4 and 5 add gears only to a model's experts, and the 0.6B is dense, with none, so they run level 3 and take its verdict. From level 6 the CPU prompt takes its own gears: level 6's integer exponentials in the softmax at levels 6 to 8, level 9's int8 P × V at level 9, and level 10's first-order exponentials at level 10. **Level 6 passes the sense rail on the CPU (Core i9-13900F) at `011b9ad`: agreement 99.44%, perplexity +0.28% ± 0.17%, exact 40/40, needles 10/10, 0 of 65 answers looping, with 4 forks excused where STRICT loops on the same branch.** Levels 7 and 8 run level 6's arithmetic there: on one 613-token passage their per-token scores match level 6's bit for bit, where STRICT's differ at all 613; with that machine's sidecar, whose TEAL section is held, lemur reports 7 for both, with the note “runs level 6's arithmetic: act.teal held”. **Level 9 passes it too, on the same machine and build, at agreement 99.38%, perplexity +0.42% ± 0.13%, exact 40/40, needles 10/10 and 0 of 65 answers looping**, with 3 forks excused where STRICT loops on the same branch and one near-tie at the first token. **Level 10 there is beta, because f03 loops, repeating “The answer is Ottawa.” from token 2** (agreement 99.25%, perplexity +0.25% ± 0.17%, exact 40/40, needles 10/10). Every level the 0.6B reports on the CPU now has a verdict. TEAL, which levels 7 and 9 add on the CPU, is held (`--warp-teal` turns it on): with it on, two answers of 65 loop, and on the server's CPU at `b407a98` it decodes slower, not faster: at its sparsest, all four sites at 25%, 37.1 tok/s against level 3's 65.1 over 64 tokens, slower in 15 of 15 paired rounds, its decode taking 1.78× as long. **Level 2 on the CPU (Core i9-13900F) at `21c09b8` is beta, because n04 loops, repeating “Answer:” from token 18:** agreement 99.44%, perplexity +0.405% ± 0.131%, exact 40/40, needles 10/10.

lemur was timed alone. The llama.cpp `aa16847` and OpenVINO 2026.5 (INT8) figures are the ones already
on this board, not re-run. A ratio above 1 means lemur is faster.

| prompt tokens | lemur | decode tok/s | runs | × llama.cpp | × OpenVINO | prompt tok/s | × llama.cpp | × OpenVINO | from ready | runs | text |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 264 | STRICT | 71.2 | 73.0 · 71.2 · 68.6 | 1.13× | 1.02× | 1,927 | 2.87× | 1.34× | 137 ms | 141 · 137 · 137 | same text every run; repeats after the answer ends† |
| 264 | level 1 | 67.6 | 71.7 · 64.0 · 67.6 | 1.07× | 0.96× | 1,941 | 2.89× | 1.35× | 136 ms | 133 · 136 · 138 | same text as STRICT; after the answer ends, a span repeats 6 or more times back to back† |
| 264 | level 3 (runs level 2's arithmetic: the CPU's int8 attention scores held) | 71.1 | 71.6 · 71.1 · 67.9 | 1.13× | 1.01× | 1,907 | 2.83× | 1.33× | 138 ms | 138 · 169 · 129 | differs from STRICT from byte 167; after the answer ends, a span repeats 6 or more times back to back† |
| 528 | STRICT | 64.7 | 65.8 · 64.7 · 60.3 | 1.15× | 0.97× | 1,802 | 3.17× | 1.06× | 293 ms | 293 · 283 · 305 | same text every run; repeats after the answer ends† |
| 528 | level 1 | 66.0 | 67.9 · 66.0 · 61.8 | 1.17× | 0.99× | 1,948 | 3.42× | 1.15× | 271 ms | 262 · 271 · 371 | differs from STRICT from byte 404; after the answer ends, a span repeats 6 or more times back to back† |
| 528 | level 3 (runs level 2's arithmetic: the CPU's int8 attention scores held) | 61.6 | 64.8 · 60.7 · 61.6 | 1.09× | 0.93× | 1,750 | 3.08× | 1.03× | 302 ms | 250 · 366 · 302 | differs from STRICT from byte 287; after the answer ends, a span repeats 6 or more times back to back† |

The rivals: 264 tokens, llama.cpp decode 63 tok/s and prompt 672.6 tok/s, OpenVINO decode 70.1 tok/s and prompt 1436.3 tok/s; 528 tokens, llama.cpp decode 56.4 tok/s and prompt 568.9 tok/s, OpenVINO decode 66.4 tok/s and prompt 1696.2 tok/s.

**On the CPU, STRICT beats llama.cpp: decode 1.13× and 1.15× and the prompt 2.87× and 3.17×, at 264 and 528 tokens. Against OpenVINO, STRICT's decode is within 3% (1.02× and 0.97×). With its int8 scores held, level 3 decodes at STRICT's pace on this CPU, not faster: against STRICT timed in the same session, 71.1 against 70.6 tok/s after 264 tokens, and after 528 its median is 6% under, 61.6 against 65.6, with its three runs spread from 60.7 to 64.8 tok/s.**

Levels 6, 9 and 10 are not timed on the CPU yet. Each runs CPU gears of its own there, so the level 3 row does not stand for them.

† Every run answers and ends its answer. The board times 256 generated tokens, so generation is forced on past that end (`--ignore-eos`), STRICT included, and the repetition is in that tail, not in the answer. Decode counts those tokens, as it does for every runtime on this board.

From ready here is lemur's own clock, from READY to the first token, shown in whole milliseconds; at 136 ms and more, one millisecond is under 1% of it.

## Reading the prompt, and decode after it — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur at `ffd9621`, 2026-12-09

Every race above times decode after a short prompt. This one also times how fast each runtime
**reads** the prompt, at three prompt lengths. Qwen3-30B-A3B Q8_0 (`Qwen3-30B-A3B-Q8_0.gguf`, sha256
`4ad960d180b16f56…`, the file of the race above) on one RTX 3090 (24 GB) of the server, the other
card hidden from both runtimes. lemur at `ffd9621` with `--vram 48 --vram-experts 8 --experts-file
none`; llama.cpp `llama-server` build `aa16847` with `-ngl 999 --n-cpu-moe 34`, temperature 0,
top-k 1, its prompt cache off. The prompt is a RULER needle-in-a-haystack document; each run
generates 256 tokens with the end of text ignored, and every answer was checked correct. Medians of
3, the runtimes alternating run by run, all runs listed.

| prompt tokens | runtime | prompt tok/s, median of 3 | runs | decode tok/s, median of 3 | runs |
|---|---|---|---|---|---|
| 240 | lemur (`ffd9621`) | 33.0 | 33.0 · 33.0 · 33.4 | **39.1** | 39.1 · 38.9 · 40.6 |
| 240 | llama.cpp (`aa16847`) | **153.5** | 154.5 · 151.6 · 153.5 | 29.8 | 29.9 · 29.8 · 29.6 |
| 1008 | lemur (`ffd9621`) | 53.7 | 53.7 · 54.4 · 53.6 | **33.6** | 34.3 · 33.6 · 33.0 |
| 1008 | llama.cpp (`aa16847`) | **339.6** | 340.8 · 339.6 · 337.6 | 29.6 | 29.6 · 29.9 · 29.2 |
| 3840 | lemur (`ffd9621`) | 63.0 | 61.1 · 63.0 · 63.6 | 29.4 | 27.5 · 29.4 · 29.7 |
| 3840 | llama.cpp (`aa16847`) | **477.1** | 473.0 · 477.1 · 477.8 | 29.4 | 28.4 · 29.4 · 29.9 |

**llama.cpp reads the prompt 4.65× faster at 240 tokens, 6.32× faster at 1008 and 7.57× faster at
3840; lemur decodes 1.31× and 1.14× faster after the first two, and the two tie at 29.4 after
3840.** lemur reads a 30B prompt through the same expert path as decode; that is lemur's to fix,
and the decode lead narrows as the prompt grows, as in the race above. A process outside the race uses the card in bursts and was not paused, as in the races
above.

```sh
bench-press one --runtime lemur --bin target/release/lemur --model Qwen3-30B-A3B-Q8_0.gguf \
    --machine-class 3090 --where gpu --layers 48 --extra "--vram-experts 8 --experts-file none" \
    --len 512 --max-tokens 256 --ignore-eos --out runs.jsonl
bench-press one --runtime llama-server --bin path/to/llama-server --model Qwen3-30B-A3B-Q8_0.gguf \
    --machine-class 3090 --where gpu --layers 48 --extra "--n-cpu-moe 34" \
    --len 512 --max-tokens 256 --ignore-eos --out runs.jsonl
```

`--len 512` gives the 240-token prompt, `--len 1280` the 1008-token one and `--len 4096` the
3840-token one: the prompt fills the
context less the 256 tokens to generate and the chat template. `bench-press` is the harness at
[agentic-underground/bench-press](https://github.com/agentic-underground/bench-press).

## `--trace` no longer slows the run it measures — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur `948ae49` against `0a943ea`, the server, 2026-12-10

`--trace` used to read the process's `/proc/<pid>/smaps` every 50 ms. That walks the page tables of
every mapping, the 32 GB model file's included, while the prompt is faulting those same pages in.
`948ae49` reads only the kernel's counters (`status`, `io`) until the first token. After that it
walks the mapping at most once a second, and once more as the run ends.

**On the 30B at a 1008-token prompt, `--trace` now costs about 0.5 s, against 3.9 s before, and the
traced first token fell from 6.60 s to 3.65 s.** Without `--trace` the two builds take the same
time, so only the instrument changed.

Qwen3-30B-A3B Q8_0 on one RTX 3090 (24 GB) of the server, lemur's own
placement (no placement flags), `--experts-file none`. The 1008-token prompt is a RULER
needle-in-a-haystack document, and each run generates one token. Four setups, each build with and
without `--trace`, run four rounds with the order reversed every other round, in one hold. The
server's load average was 3.94 at the start and 3.4–5.2 during the runs. All 16 runs wrote the same
text. Wall is spawn to exit. First token and from ready are `lemur-trace`'s own clock, so they exist
only for the traced runs.

| lemur | `--trace` | wall, median of 4 | runs | first token, median | from ready, median |
|---|---|---|---|---|---|
| `0a943ea` | off | 4.79 s | 4.79 · 4.79 · 4.79 · 4.81 | — | — |
| `948ae49` | off | 4.80 s | 4.78 · 4.83 · 4.90 · 4.75 | — | — |
| `0a943ea` | on | 8.73 s | 7.75 · 8.66 · 8.80 · 8.83 | 6.60 s | 6.10 s |
| `948ae49` | on | **5.34 s** | 5.33 · 5.35 · 5.39 · 5.25 | **3.65 s** | **3.16 s** |

**A traced first token is now within about 0.5 s of an untraced run's, not equal to it.** The
remaining 0.54 s of wall is not split here: an untraced run prints no first-token clock, so how
much of it falls before the first token and how much is the trace's own start and end (NVML, the
final walk) was not measured.

bench-press passes `--trace` to lemur, and only to lemur: every other runtime is timed by its own
account. So lemur's rows from before `948ae49`, the table below included, were measured with the
old sampler. How much it added at each of those commits was not measured; those rows will be raced
again.

```sh
lemur run --model Qwen3-30B-A3B-Q8_0.gguf --raw --max-tokens 1 --ctx 1280 --experts-file none \
    --prompt-file doc.txt
lemur run --model Qwen3-30B-A3B-Q8_0.gguf --raw --max-tokens 1 --ctx 1280 --experts-file none \
    --prompt-file doc.txt --trace --trace-out trace.json
```

## The first token, from launch and from ready — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur at `d74cdae`, 2026-12-10

The race above at lemur `d74cdae`, timed on two clocks. **Cold** is launch → first token: the
process is spawned and the clock stops at the first generated token, load included. It is what a
one-shot command waits. **Warm** is ready → first token: the model is loaded and the clock starts
when the prompt is sent. Cold is load time plus warm. The two clocks mean different things for the
two runtimes. llama.cpp's warm is what its running `llama-server` waits for each request. lemur has
no server mode: every lemur run is one command that loads the model and then answers. lemur's warm
is the part of that run after its load, not a wait a lemur user can have on its own.

lemur runs three ways, all at `d74cdae`:

- **board flags**: the placement of the race above, `--vram 48 --vram-experts 8 --experts-file none`.
- **a fresh install's first run**: `--fit` and no counts file. lemur places the model on the card
  itself, its default.
- **after learning on this prompt set**: `--fit` with a counts file that starts empty for each prompt
  length. lemur counts which experts each run chose and, on the next run, loads the most chosen
  onto the card before it reads the prompt. Run 1 writes the file and is a fresh install's first
  run again (cold 3.19, 4.92 and 7.91 s; warm 2.63, 4.36 and 7.35 s). Runs 2 and 3 are listed
  below. Every run at one length reads the same prompt, so this is learning on the very prompt that
  is then timed: a best case.

These are two points in one install's life, not two products. llama.cpp `llama-server` build
`aa16847` runs with `-ngl 999 --n-cpu-moe 34`, temperature 0, top-k 1, its prompt cache off.
Qwen3-30B-A3B Q8_0 (`Qwen3-30B-A3B-Q8_0.gguf`, sha256 `4ad960d180b16f56…`) on one RTX 3090 (24 GB)
of the server. The prompt is a RULER needle-in-a-haystack document; each run
generates 256 tokens with the end of text ignored, and every answer was checked correct. The four
setups alternate run by run, three rounds per length. A process outside the race that uses the
card stood aside for each hold. The server's load average was under 2 at the start of each hold
and rose to as much as 4.0 within it.

| prompt tokens | runtime | cold, median of 3 | warm, median of 3 | decode tok/s | runs: cold · warm | peak VRAM |
|---|---|---|---|---|---|---|
| 240 | lemur, board flags | 3.44 s | 2.89 s | 41.8 | 4.80 · 3.44 · 3.30 and 2.95 · 2.89 · 2.75 | 9,826 MiB |
| 240 | lemur, a fresh install's first run | **3.32 s** | 2.75 s | **74.6** | 3.26 · 3.34 · 3.32 and 2.69 · 2.75 · 2.76 | 18,050 MiB |
| 240 | lemur, after learning (runs 2 and 3) | 3.37 · 3.64 s | **0.82 · 1.03 s** | 92.6 · 84.0 | | 20,066 MiB |
| 240 | llama.cpp (`aa16847`) | 3.82 s | 1.55 s | 28.9 | 3.92 · 3.77 · 3.82 and 1.55 · 1.55 · 1.57 | 10,488 MiB |
| 1008 | lemur, board flags | 4.73 s | 4.16 s | 33.6 | 4.73 · 4.72 · 4.90 and 4.16 · 4.16 · 4.34 | 9,954 MiB |
| 1008 | lemur, a fresh install's first run | 4.90 s | 4.34 s | **76.5** | 4.79 · 5.12 · 4.90 and 4.23 · 4.56 · 4.34 | 23,266 MiB |
| 1008 | lemur, after learning (runs 2 and 3) | **4.43 · 4.51 s** | **1.64 · 1.68 s** | 84.0 · 84.4 | | 23,266 MiB |
| 1008 | llama.cpp (`aa16847`) | 5.22 s | 2.96 s | 29.5 | 5.22 · 5.21 · 5.22 and 2.95 · 2.96 · 2.96 | 10,562 MiB |
| 3840 | lemur, board flags | 10.50 s | 9.94 s | 30.2 | 10.47 · 10.50 · 10.56 and 9.89 · 9.94 · 9.99 | 10,210 MiB |
| 3840 | lemur, a fresh install's first run | 8.27 s | 7.69 s | **73.4** | 8.40 · 8.27 · 8.22 and 7.83 · 7.69 · 7.64 | 23,522 MiB |
| 3840 | lemur, after learning (runs 2 and 3) | **7.88 · 7.48 s** | **4.86 · 4.71 s** | 75.5 · 75.0 | | 23,522 MiB |
| 3840 | llama.cpp (`aa16847`) | 10.25 s | 8.01 s | 29.2 | 10.25 · 10.28 · 10.25 and 8.02 · 8.01 · 8.00 | 10,830 MiB |

**What a lemur user waits is the cold clock. From launch, a fresh install of lemur reaches the first
token sooner than llama.cpp at every length: 1.15× at 240 tokens, 1.07× at 1008 and 1.24× at
3840. lemur decodes 2.5–2.6× faster at every length.** Ratios are of the medians. From ready,
llama.cpp's running server is sooner than the prompt part of a fresh lemur run at 240 and 1008
tokens, 1.77× and 1.47×, and lemur is 1.04× sooner at 3840.

**After learning, lemur reads the prompt part of a one-shot run 1.5–1.9× sooner than llama.cpp's
running server, but the whole wait from launch is not shorter at 240 tokens: it is longer.** A
learned run loads its counted experts first, so its load takes 2.55–3.02 s against a fresh run's
0.55–0.58 s. At 240 tokens that costs more than the shorter prompt saves: cold 3.37 and 3.64 s
against a fresh install's 3.32. At 1008 and 3840 tokens it costs less, and the learned cold is the
soonest of all. These learned runs are a best case, learned on the very prompt they then read. A
separate sweep of the whole answer on the same card, 9 cases, found it finished soonest with no
preload in every case. That load at `d74cdae` is lemur's to fix; the learned rows will be raced
again once the fix lands.

With board flags, lemur keeps about 10 GB on the card, as llama.cpp does, and at 3840 tokens it is
behind llama.cpp on both clocks: 10.50 s against 10.25 from launch, 9.94 s against 8.01 from ready.
`--fit` fills the card instead, up to 23,522 MiB of its 24,576.

```sh
# board flags
bench-press one --runtime lemur --bin target/release/lemur --model Qwen3-30B-A3B-Q8_0.gguf \
    --machine-class 3090 --where gpu --layers 48 --extra "--vram-experts 8 --experts-file none" \
    --len 512 --max-tokens 256 --ignore-eos --out runs.jsonl
# a fresh install's first run
bench-press one --runtime lemur --bin target/release/lemur --model Qwen3-30B-A3B-Q8_0.gguf \
    --machine-class 3090 --where gpu --fit --extra "--experts-file none" \
    --len 512 --max-tokens 256 --ignore-eos --out runs.jsonl
# after learning: the same, three times, with a counts file that does not exist before the first
bench-press one --runtime lemur --bin target/release/lemur --model Qwen3-30B-A3B-Q8_0.gguf \
    --machine-class 3090 --where gpu --fit --extra "--experts-file counts.json" \
    --len 512 --max-tokens 256 --ignore-eos --out runs.jsonl
bench-press one --runtime llama-server --bin path/to/llama-server --model Qwen3-30B-A3B-Q8_0.gguf \
    --machine-class 3090 --where gpu --layers 48 --extra "--n-cpu-moe 34" \
    --len 512 --max-tokens 256 --ignore-eos --out runs.jsonl
```

`--len 1280` gives the 1008-token prompt and `--len 4096` the 3840-token one. Each record carries
both clocks: `timings.cold_ttft_s` and `timings.ttft_s`.

## Starting from the SSD, cold against warm — Qwen3-0.6B on the CPU and Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur at `58a8fc9`, the server, 2026-12-12

What a person waits when the model file is not yet in memory. A **cold** run starts with
`--cold`: [`lemur-trace`](trace.md) first evicts the model file from the page cache, so every
byte the run needs comes off the SSD, and refuses to start if another process holds the file. A
**warm** run follows straight after, with the file's pages left in memory by the cold run. Each
run held the card's lock, so no other benchmark ran on the card beside it;
the CPU was shared with other work. These are lemur's own times, with no other runtime
run beside them. The 1-minute load average of the server is given for each set; a run lasts
seconds, so that figure mostly shows the other work of the minute before.

**Qwen3-0.6B on the CPU** (`--vram 0`), the `ssd_cold_start` story, an answer of up to 24 tokens to "What is
the capital of France? Answer in one short sentence.", six rounds, load 3.9–4.8. Every run named
Paris.

| | first token, median of 6 | runs | read off the SSD |
|---|---|---|---|
| cold | **0.74 s** | 0.63 · 0.80 · 0.76 · 0.72 · 0.60 · 0.99 | 604 MiB |
| warm | 0.415 s | 0.41 · 0.44 · 0.43 · 0.37 · 0.37 · 0.42 | — |

**Qwen3-30B-A3B on the card**, lemur's default placement (all 48 layers and 21 GiB of experts on
the card), the same question with a 16-token limit, three rounds, load 2.3–4.2. Every run
answered "The capital of France is Paris." Ready is the trace's "model ready (mapped, placed)";
the first token is counted from launch.

| | ready, median of 3 | first token, median of 3 | first-token runs | read off the SSD |
|---|---|---|---|---|
| cold | 0.76 s | **7.24 s** | 7.24 · 7.51 · 7.03 | ~22,500 MiB |
| warm | 0.49 s | 2.18 s | 2.18 · 2.17 · 2.28 | ~1,380 MiB |

**From the SSD, the 30B's first answer comes about 5.1 s later than warm, and the 0.6B's about
0.33 s later.** The 30B is ready almost as soon either way, 0.76 s against 0.49 s, because lemur
maps the file rather than reading it at start: the SSD read lands between ready and the first
token. On the way to its first token the cold run reads about 22 GiB off the SSD, 20,583 MiB of
it expert weights, the experts this prompt chose among them. Its expert traffic to the card was
the same in all six runs. Decode speed is left out: 16 tokens is too short a run to read it.

```sh
lemur run --model qwen3-30b-a3b --max-tokens 16 --trace --cold \
    --prompt "What is the capital of France? Answer in one short sentence." --trace-out cold.json
```

## Packed CPU decode, and the file's pages let go — Qwen3-0.6B, lemur `b0cbea5` against `c8fbfa4`, the server, 2026-12-10

From `c8fbfa4`, decode on the CPU reads the same packed matrices the prompt reads, and lets go of the
file's pages for every packed matrix. Before, it kept both the packing and the file's rows resident.
It landed on main as `c599a41` and `6171499`.

Qwen3-0.6B Q8_0 (`Qwen3-0.6B-Q8_0.gguf`) on the server's CPU, the GPUs hidden, lemur's default
threads. Each run is a fresh process that generates 96 tokens after "The history of the printing
press begins", the end of text ignored. Peak RSS is [`lemur-trace`](trace.md)'s
`process.peak_rss_bytes` (the kernel's VmHWM). The two builds alternated, the order swapped every
round. Every run's text was the same.

| | `b0cbea5` | `c8fbfa4` | runs |
|---|---|---|---|
| peak RSS, median of 3 | 1,224 MiB | **725 MiB** | 1,224 · 1,224 · 1,224 and 725 · 725 · 725 |
| decode, median of 7 | 71.0 tok/s | **72.5 tok/s** | ratio of medians 1.02×, every round faster |

**lemur's peak memory on the CPU falls by 499 MiB, to 725 MiB, and decode is not slower.** The
desktop measured the same peaks (1,224 and 725 MiB, three runs each).

```sh
lemur run --model qwen3-0.6b --raw --ignore-eos --vram 0 --max-tokens 96 \
    --prompt "The history of the printing press begins" --trace --trace-out trace.json
```

## A CPU prompt in equal chunks — Qwen3-0.6B, lemur `b17ed0a` against `4006594`, the server, 2026-12-09

The CPU reads a prompt `--prompt-chunk` tokens at a time, 64 by default, and reads every layer's
weights once per chunk. Before `4006594`, 535 tokens were read as eight chunks of 64 and a 23-token
tail. A chunk under 32 tokens keeps decode's f32 sums, so that tail read the whole model again a few
columns at a time. From `4006594` a packed run splits the prompt into equal chunks, as the card
already did: nine of 59 or 60 tokens, all read in 8 bits. A run with nothing packed (a model with
experts, or a CPU without AVX-VNNI) keeps chunks of 64 and a remainder. It landed on main as
`0f3cf6f` and `b0cbea5`.

Qwen3-0.6B Q8_0 (`Qwen3-0.6B-Q8_0.gguf`) on the server's CPU, the GPUs hidden, lemur's default
threads. The prompt is one sentence, "On day N the lemur read page N of the manual and wrote down
what it learned.", repeated for N from 1 up, to 259 and 535 tokens. Each run is a fresh process that
generates 32 tokens; the rate is [`lemur-trace`](trace.md)'s prompt tokens per second. The two
builds ran alternately, 7 runs each, with the order swapped every round. The box was shared
(loadavg 5.6 to 8.4), so the claim is the ratio of the two medians, not either rate. Every run's
text was the same.

| prompt | `b17ed0a`, median of 7 | `4006594`, median of 7 | ratio of medians | rounds faster |
|---|---|---|---|---|
| 259 tokens | 1,032.7 tok/s | 1,038.9 tok/s | 1.01× | 5 of 7 |
| 535 tokens | 879.1 tok/s | **939.0 tok/s** | **1.07×** | 7 of 7 |

**535 tokens read 1.07× faster, and every round was faster.** At 259 tokens the tail was only
3 tokens, so the two builds are level.

```sh
just remote prompt-ab b17ed0a 4006594 --runs 7
```

## A short prompt's rarely chosen experts run on the CPU — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur `fe0c759` against `1897f92`, 2026-12-10

From `1897f92`, a prompt of 512 tokens or fewer runs on the CPU every expert that at most four of
its tokens choose, and at most one token in 32, when the card does not already hold it. The CPU
repeats the card's own 8-bit matrix product in the card's order, so the numbers are the card's to
the bit. Those experts are never copied to the card, and decode copies one only if it later earns
its room. Before, every expert a prompt chose was copied to the card first.

Qwen3-30B-A3B Q8_0 (`Qwen3-30B-A3B-Q8_0.gguf`) on one RTX 3090 (24 GB) of the server, the other
card hidden, lemur's default placement with `--experts-file none` unless the row says otherwise.
The race prompts repeat one sentence, "On day N the lemur read page N of the manual and wrote down
what it learned.", for N from 1 to 2, 11 (236 tokens) and 42. "Colours" is "The three primary
colours are". The held-out prompt asks for a review of a short Python function, and was not used
to choose either threshold. "Counts file" means each build first learned its own counts file from
160 other sentences. Each run is a fresh process with the end of text ignored, and the file's pages
were already in the page cache. The first token is [`lemur-trace`](trace.md)'s, from process start.
The last token is the first token plus the rest at the run's decode rate. Peak card memory is
`nvidia-smi`'s highest sample, every 50 ms. The builds alternated, the order swapped every pair, and
every run of a prompt generated the same text.

| prompt | pairs | first token, `fe0c759` → `1897f92` (medians) | last token (medians) | peak card memory |
|---|---|---|---|---|
| 2 sentences | 4 | 2.57 → **2.24 s** (0.87×) | 32nd: 3.01 → **2.82 s** (0.94×) | 17,327 → **13,679 MiB** |
| 11 sentences, 236 tokens | 6 | 3.46 → **3.01 s** (0.87×) | 32nd: 3.87 → **3.44 s** (0.89×) | 21,775 → **16,239 MiB** |
| 11 sentences, 128 tokens out | 4 | 3.43 → **3.04 s** (0.89×) | 128th: 4.91 → **4.49 s** (0.92×) | 21,775 → **16,271 MiB** |
| 11 sentences, counts file | 4 | 3.59 → **3.18 s** (0.89×) | 32nd: 4.03 → **3.65 s** (0.91×) | 22,287 → **17,775 MiB** |
| held-out code review | 4 | 4.00 → **3.51 s** (0.88×) | 32nd: 4.41 → **3.94 s** (0.89×) | 23,375 → **19,791 MiB** |
| colours, 6 tokens | 4 | 1.40 → 1.38 s (0.98×) | 32nd: 2.23 → 2.20 s (0.99×) | 8,335 both |
| 42 sentences, 949 tokens | 4 | 4.47 → 4.51 s (1.01×) | 32nd: 4.90 → 4.94 s (1.01×) | 23,311 both |

**Re-timed 2026-12-12**, with the same driver, prompts, pair counts and builds, rebuilt from those
commits, under an exclusive hold on the card; every run of a prompt again wrote the same text:

| prompt | pairs | first token (medians) | last token (medians) | peak card memory |
|---|---|---|---|---|
| 2 sentences | 4 | 0.90× (2.49 → 2.24 s) | 32nd: 0.96× | 17,327 → 13,679 MiB |
| 11 sentences, 236 tokens | 6 | 0.86× (3.48 → 3.00 s) | 32nd: 0.88× | 21,775 → 16,239 MiB |
| 11 sentences, 128 tokens out | 4 | 0.88× | 128th: 0.93× | 21,775 → 16,271 MiB |
| 11 sentences, counts file | 4 | 0.91× | 32nd: 0.94× | 22,287 → 17,775 MiB |
| held-out code review | 4 | 0.88× | 32nd: 0.90× | 23,375 → 19,791 MiB |
| colours, 6 tokens | 4 | 1.01× | 32nd: 1.04× | 8,335 both |
| 42 sentences, 949 tokens | 4 | 1.05× | 32nd: 1.01× | 23,311 → 23,279 MiB |

The 2-sentence row's first run of `fe0c759` loaded cold (3.38 s); it is kept, and the medians of
four carry it.

**On a short prompt the whole answer arrives 4–12% sooner, and the card's peak memory falls by
3.6–5.5 GB.** The 2026-12-10 runs read 6–11%; the re-timing does not hold that range, and the
memory figure holds exactly. A six-token prompt keeps the old path, because every expert it chooses
is chosen by a large share of it. A 949-token prompt is past the gate and runs as before, neutral to
slightly slower: 1.01× in three separate runs on 2026-12-10, and 1.05× to the first token in the
re-timing.

```sh
lemur run --model qwen3-30b-a3b --raw --ignore-eos --max-tokens 32 --experts-file none \
    --prompt-file prompt.txt --trace --trace-out trace.json
```

## A first-ever prompt with the experts' pages mapped ahead — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur `5c49cfd` against `cf84cb2`, 2026-12-10

A run with no counts file copies every expert its prompt chooses from the mapped file to the card,
and before `cf84cb2` the thread doing those copies also took every page fault on them: about 398,000
minor faults on the 240-token prompt. From `cf84cb2` a helper thread asks the kernel to map the
card's expert pages (`MADV_POPULATE_READ`), layer by layer and ahead of the prompt. Nothing read or
computed changes. It landed on main as `970c698`, the same helper with a test fix.

Qwen3-30B-A3B Q8_0 (`Qwen3-30B-A3B-Q8_0.gguf`, sha256 `4ad960d180b16f56…`) on one RTX 3090 (24 GB)
of the server, lemur's default placement with `--experts-file none`. The
prompt is one sentence, "On day N the lemur read page N of the manual and wrote down what it
learned.", for N from 1 to 11 (236 tokens) and from 1 to 42. Each run is a fresh process that
generates 32 tokens with the end of text ignored; the file's pages were already in the page cache
for both builds. The clock is [`lemur-trace`](trace.md)'s, from process start to the first token,
with load (start to ready) shown apart. Three pairs per prompt, the builds alternating, every run
listed. All 12 runs generated the same text.

| prompt | lemur | first token, median of 3 | runs | load, median of 3 | minor faults |
|---|---|---|---|---|---|
| 11 sentences, 236 tokens | `5c49cfd` | 4.04 s | 4.09 · 3.90 · 4.04 | 0.56 s | ~398,000 |
| 11 sentences, 236 tokens | `cf84cb2` | **3.48 s** | 3.25 · 3.48 · 3.67 | 0.54 s | ~540,000 |
| 42 sentences | `5c49cfd` | 5.10 s | 5.12 · 5.10 · 5.09 | 0.55 s | ~420,000 |
| 42 sentences | `cf84cb2` | **4.82 s** | 4.71 · 4.82 · 4.84 | 0.55 s | ~543,000 |

**Re-timed 2026-12-12**, with the same driver, prompts, pair counts and builds, rebuilt from those
commits, under an exclusive hold on the card:

| prompt | pairs | first token, `5c49cfd` → `cf84cb2` (medians of 3) | sooner |
|---|---|---|---|
| 11 sentences, 236 tokens | 3 | 3.82 → **3.51 s** | 0.31 s (0.92×) |
| 42 sentences | 3 | 5.04 → **4.66 s** | 0.38 s (0.92×) |

The 236-token prompt's first run of `5c49cfd` loaded cold (2.84 s); it is kept, and the medians
carry it.

**The first token comes 0.3–0.4 s sooner (8%).** The 2026-12-10 runs read 0.56 s on the 236-token
prompt; the re-timing does not hold it. Load does not change. The helper maps every
expert of the card's layers, including those the prompt never chooses, so the process takes more
faults in all; they are taken on the helper's thread instead.

```sh
lemur run --model qwen3-30b-a3b --raw --ignore-eos --max-tokens 32 --experts-file none \
    --prompt-file prompt.txt --trace --trace-out trace.json
```

## A long document's first token, same text — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur `45f5e49` against `37708b0`, 2026-12-10

From `37708b0`, the 30B's prompt attention reads its queries once per block instead of once per
64-position tile, and reads K and V from shared memory 16 bytes at a time. Every output keeps the
same summation order as before, so it reads the prompt to the same bits and writes the same text.
A unit test compares the new kernel's outputs with a frozen copy of the old one, bit for bit. It
covers 7 shapes: Qwen3-30B-A3B's and Qwen3-0.6B's heads, caches of 0 to 4,097 positions, prompt
chunks of 1 to 1,024 rows with ragged tails, and f16 and f32 caches. Run with the old kernel's
summation order reversed, it fails. When these runs were timed, **the test covered caches only up
to 4,097 positions**, and at 16k and 65k the evidence was that both builds wrote the same text,
byte for byte. The test now covers caches up to 65,000 positions: two more shapes check the 30B
after 16,383 and 65,000 cached positions, and it fails if the summation order is reversed only
from position 8,192 on, which none of the first 7 shapes reach. The change landed on
main as `920d00b`, rebased onto other work, so `920d00b` itself was not timed here. Between
`45f5e49` and `37708b0`, main also gained `7250d25`, a change to the CPU's prompt attention. The
30B's attention here runs on the card.

Qwen3-30B-A3B Q8_0 (`Qwen3-30B-A3B-Q8_0.gguf`, sha256 `4ad960d180b16f56…`) on one RTX 3090
(24 GB) of the server, lemur's default placement with `--experts-file none`. Past 40,960 tokens
lemur reads with YaRN. The document states one number, 48213, in its first sentence, then
repeats "On day N the lemur read page N of the manual and wrote down what it learned." Its last
line asks for the number. Each run generates 16 tokens. One run per build and length: the `45f5e49`
runs came first, and the `37708b0` runs about 90 minutes later the same night. The first-token
clock is lemur's own, from the model being ready to the first token; load is shown apart.

| prompt tokens | lemur | first token | prompt tok/s | load |
|---|---|---|---|---|
| 16,272 | `45f5e49` | 35.23 s | 484.6 | 1.66 s |
| 16,272 | `37708b0` | **29.97 s** | **598.7** | 2.79 s |
| 65,486 | `45f5e49` | 275.12 s | 238.6 | 0.68 s |
| 65,486 | `37708b0` | **204.40 s** | **321.4** | 0.64 s |

**The first token comes 1.18× sooner at 16k and 1.35× sooner at 65k, and both builds wrote the same
text at both lengths:** " 48213" at 16k and " 48213." at 65k, each followed by "Okay, let's see.
The user provided". Measured alone, the attention kernel reads one 1,024-row prompt chunk 1.59×
faster after 15,360 cached positions and 1.52× faster after 64,512. The rest of the run is
unchanged, so the whole first token gains less.

```sh
lemur run --model qwen3-30b-a3b --raw --max-tokens 16 --experts-file none \
    --prompt-file doc.txt --trace --trace-out trace.json
```

### The same document at 121,808 tokens — lemur `920d00b`, 2026-12-10, and `2eec5f7`

The same model, card, document and placement as above, with no placement flags. The document is
built the same way, with the fact still in its first sentence, and runs to 121,808 tokens, inside
the 131,072 that YaRN reaches. lemur's fit placed all 48 layers and 10 GiB of experts on the card
and sized it for 121,824 positions. One run of main at `920d00b`, which carries the attention above.
One later run of main at `2eec5f7`, STRICT, with the same run line and the default placement, held
2,141 experts on the card, with a co-resident service holding 258 MiB of it; its decode rate is over
the 15 tokens after the first.

| prompt tokens | lemur | first token | prompt tok/s | load | decode tok/s, 16 tokens |
|---|---|---|---|---|---|
| 121,808 | `920d00b` | 611.32 s | 199.6 | 1.08 s | 9.8 |
| 121,808 | `2eec5f7` | 241.66 s | — | — | 12.5 |
| 121,808 | `041b530` | 242.49 s | 502.3 | — | 7.9 |

**The 30B read 121,808 tokens on one 24 GB card and recalled the fact:** " 48213", then "Okay,
let's try to figure out what". **All three builds wrote that text, byte for byte.** These are the
only three builds run at this length. The bit test above does not reach this length. The `041b530`
row is one run of main, STRICT, with the same run line and the default placement; it fitted 9 GiB of
experts on the card, and its decode rate is over the 15 tokens after the first.

### lemur STRICT against llama.cpp at 121,808 tokens — lemur `041b530`, llama.cpp `aa16847`

The same document and card, 16 greedy tokens each, one run each. lemur is STRICT, the default with
no flags, the `041b530` row above. llama.cpp is its server at build `aa16847`, with `-ngl 999
--n-cpu-moe 34`, YaRN factor 4 over 32,768 and `-c 122880`. **Both found the fact and wrote the same
text:** " 48213", then "Okay, let's try to figure out what". lemur's 16 tokens are its first token
plus 15 at 7.9 tok/s; llama.cpp's are its server's own time for the whole answer.

| runtime | first token | prompt tok/s | decode tok/s | 16 tokens done |
|---|---|---|---|---|
| lemur STRICT (default) | **242.49 s** | 502.3 | 7.9 | **244.39 s** |
| llama.cpp server | 270.16 s | 450.9 | **20.27** | 270.9 s |

**lemur's exact default answers first:** its first token comes 27.7 s sooner, and its 16-token
answer 26.5 s sooner (1.11×). **llama.cpp writes 2.6× faster once started**, so on this run it is
ahead for answers longer than about 360 tokens. One run each. The placements differ: lemur fitted
9 GiB of experts beside a small resident service on the card, and llama.cpp keeps 34 layers'
experts on the CPU. lemur's clock runs from the model being ready; llama.cpp's is its server's whole
answer.

## WARP level 1 reads a 30B prompt in one chunk where that is faster, beta — Qwen3-30B-A3B on one RTX 3090 (24 GB), 2026-12-12

At WARP level 1, lemur reads a Qwen3-30B-A3B prompt in one chunk instead of its default chunks when
the card's memory makes that faster. How long a prompt it takes in one piece depends on how much of
the model's experts the card holds: up to 9,699 tokens with 21 GiB of experts on a 24 GB card, and up
to 21,000 with 8 GiB on a 12 GB card. Longer prompts, a card holding every expert or none, and
level 5's 4-bit experts keep the default chunks. It is a level-1 gear and not the default because an
expert's output depends on how many rows of its chunk chose it, which picks the multiplication
kernel and so the order of its sums: in an earlier sweep one longer prompt's text changed. The cap
landed in `e77e196`.

Both arms at `--warp-speed=1`, one forced to the default chunks (`--prompt-chunk 1312`) and one to a
single chunk, `--vram 48`, `--experts-file none`, 16 tokens. Two rounds, the order of the arms
swapped in the second, and each figure is the mean of the two; the clock runs from the model being
ready to the first token. Prompt lengths are counted on the 30B's tokenizer. The 24 GB rows are the
RTX 3090 as it is, with `--vram-experts 21`. **The 12 GB rows are emulated on the same RTX 3090**:
12,288 MiB of the card held by another process, and `--vram-experts 8`. At every length the two arms
wrote the same text.

| card | experts on the card | prompt tokens | default chunks | one chunk | change |
|---|---|---|---|---|---|
| 24 GB | 21 GiB | 3,203 | 4.26 s | **3.75 s** | 0.51 s sooner |
| 24 GB | 21 GiB | 6,965 | 7.04 s | **6.64 s** | 0.40 s sooner |
| 24 GB | 21 GiB | 9,665 | 9.75 s | **9.52 s** | 0.23 s sooner |
| 24 GB | 21 GiB | 13,930 | **13.96 s** | 14.14 s | 0.17 s later, so it keeps the default |
| 24 GB | 21 GiB | 20,895 | **21.96 s** | 24.00 s | 2.04 s later, so it keeps the default |
| 12 GB (emulated) | 8 GiB | 3,203 | 7.54 s | **5.70 s** | 1.84 s sooner |
| 12 GB (emulated) | 8 GiB | 6,965 | 15.73 s | **11.21 s** | 4.52 s sooner |
| 12 GB (emulated) | 8 GiB | 13,930 | 32.44 s | **20.54 s** | 11.90 s sooner |
| 12 GB (emulated) | 8 GiB | 20,895 | 48.07 s | **26.88 s** | 21.19 s sooner, 1.79× |

**On the 12 GB card, one chunk reads 20,895 tokens to the first token in 26.9 s instead of 48.1 s.**
With few experts on the card, the default chunks copy the same experts in again for each chunk; one
chunk copies each once (14,793 MiB copied in against 8,477 MiB at 3,203 tokens). On the 24 GB card
the gain is under 0.6 s and turns into a loss past about 10,000 tokens, which is where the cap
stops. Level 1's sense rail, run with this gear at its earlier, lower cap on both cards, matched
published level 1.

## A large context lends its unwritten cache to experts — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur `780a880` against `e84959a`, 2026-12-15

The attention cache `--ctx` sets aside is lent to the fitted experts until the reply writes into it, and
handed back as the reply grows. The board's 1,008-token prompt with a chat-shaped context: `--vram 48
--ctx 33792`, `--experts-file none`, greedy, 400 tokens with the end of text ignored, the two builds
alternated in one hold. Two runs each: the first round of both builds stopped before decoding, cleanly,
with 0.7 GiB free on the card at that moment, and is not counted.

| build | decode tok/s | runs | expert choices on the CPU (of 153,216) | experts copied by the background copier | text |
|---|---|---|---|---|---|
| `e84959a` | 84.9 | 85.1 · 84.7 | 7,997 | 643 (3,074 MiB) | `9d18e4263fbe` |
| `780a880` | **99.4** | 99.6 · 99.3 | 3,630 | 1,082 (5,173 MiB) | `9d18e4263fbe` |

Decode is 1.17× faster with the text byte for byte the same in all four runs. The board's rows do not set
`--ctx` and are not changed by this.

## Decode copies experts to the card while it has room — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur `a81a283` against `3329996`, 2026-12-15

From `a81a283`, decode copies experts onto the card on a thread of its own while the card has room
for them, the experts it has been running on the CPU first, up to 16 a token. Before, decode copied
an expert only once it had earned its room.

Qwen3-30B-A3B Q8_0 on one RTX 3090 (24 GB) of the server, lemur's default placement, the board's
1,008-token prompt, 144 tokens out, `--no-speculate --ignore-eos --experts-file none`. The two
builds alternated over 3 rounds under an exclusive hold on the card, with nothing else on it.

| build | decode tok/s, rounds 1 · 2 · 3 | median | expert choices run on the CPU in decode | experts copied to the card | text |
|---|---|---|---|---|---|
| `3329996` | 69.3 · 69.7 · 69.2 | 69.3 | 5,816 of 54,912 | 167 (798 MiB) | `590782cd401c` |
| `a81a283` | 87.0 · 88.8 · 87.9 | **87.9** | 2,063 of 54,912 | 1,022 (4,886 MiB) | the same, byte for byte |

**Decode is 1.27× faster after the board's 1,008-token prompt, with the text byte-identical in all
six runs.** At 65k and 121,808 tokens, and on the RTX 3060 12 GB, the room for experts is already
full when decode starts, so the background copier has nothing to copy there; those rows are not
re-timed here. The scoreboard's rows move after a timing hold of their own.

## A 65k document at STRICT, against llama.cpp — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur at `cfb0e71`, 2026-12-15

The run line of the 2026-12-12 race below, re-run at STRICT on lemur's main: Qwen3-30B-A3B Q8_0 on
one RTX 3090 (24 GB) of the server, the same 65,486-token document with the fact in its first
sentence, YaRN (factor 4 over 32,768), 16 tokens, `--vram 48 --vram-experts 21 --experts-file none
--raw --no-speculate`. Two runs, with nothing else on the card. 15,926 MiB of the 21 GiB of experts
asked for fitted beside the cache; the rest ran on the CPU. llama.cpp's row is the 2026-12-12 run,
its server at build `aa16847` with its own placement, timed over the whole 16-token answer.

| runtime | first token | 16 tokens done | decode tok/s | text |
|---|---|---|---|---|
| lemur STRICT (default), run 1 | 90.45 s | about 91.1 s | 23.1 | " 48213.", then "Okay, let's see. The user provided" |
| lemur STRICT (default), run 2 | 91.46 s | about 92.1 s | 22.9 | the same, byte for byte |
| lemur STRICT, 2026-12-12 at `a9fb321` | 167.3 s | about 168.2 s | 17.8 | the same, byte for byte |
| llama.cpp server, 2026-12-12 | — | 130.8 s | — | " 48213.", then "Okay, let's try to figure out what" |

**STRICT now finishes its 16 tokens about 1.43× sooner than llama.cpp's server**, where on
2026-12-12 it was 1.29× later. Its text is byte-identical to the STRICT text published then. The
gain is in reading the prompt: the first token comes in 54% of the earlier time. "16 tokens done"
for lemur is its first token plus 15 tokens at its decode rate.

## A 65k document at WARP level 1, beta, against llama.cpp — Qwen3-30B-A3B on one RTX 3090 (24 GB), 2026-12-12

Qwen3-30B-A3B Q8_0 on one RTX 3090 (24 GB) of the server, lemur at `a9fb321`, a branch build
whose every change is on main. The document is the one above, 65,486 tokens with the fact in its
first sentence, read with YaRN (factor 4 over 32,768) by both runtimes; each writes 16 tokens.
llama.cpp is its server at build `aa16847`, with the same YaRN settings and its own placement,
which keeps some expert tensors on the CPU. lemur asked for 21 GiB of experts on the card: 15,845
MiB of them fitted beside the 65k cache at STRICT and 14,974 MiB at level 1, and the rest ran on
the CPU. **One run each, and the placements differ.** lemur's clock runs from the model being
ready to the first token; llama.cpp's is its server's time for the whole 16-token answer.

| runtime | first token | 16 tokens done | decode tok/s | text |
|---|---|---|---|---|
| lemur STRICT (default) | 167.3 s | about 168.2 s | 17.8 | " 48213.", then "Okay, let's see. The user provided" |
| lemur WARP level 1 (beta, opt-in) | **52.8 s** | **about 53.6 s** | 17.8 | the same, byte for byte |
| llama.cpp server | — | 130.8 s | — | " 48213.", then "Okay, let's try to figure out what" |

"16 tokens done" for lemur is its first token plus 15 tokens at its decode rate. **Level 1
finished its 16 tokens about 2.4× sooner than llama.cpp's server; STRICT is still behind it here,
about 1.29× later.** Level 1's prompt attention runs on the card's tensor cores, and that is where
the time goes: its first token comes 3.2× sooner than STRICT's. On this document level 1's text is
byte-identical to STRICT's; that is not guaranteed in general, since level 1 is a lossy level. Both
runtimes find the fact; where their texts part, at the 12th token, the two choices are a near-tie
in llama.cpp's own scores (see [status](status.md)). Level 1 is `--warp-speed=1`.

## A 121,808-token document at STRICT and at WARP level 1, beta — Qwen3-30B-A3B on one RTX 3090 (24 GB), lemur `a9fb321`, 2026-12-12

Qwen3-30B-A3B Q8_0 on one RTX 3090 (24 GB) of the server. The document is built as for the 65,486-
and 121,808-token runs above, with the fact in its first sentence, and runs to 121,808 tokens. lemur is `a9fb321`, a branch build whose every change is on main. Past 40,960 tokens
lemur turns YaRN on by itself (factor 4 over 32,768), and 121,808 is inside the 131,072 positions
that reaches. Each run asked for 21 GiB of experts on the card and wrote 16 tokens; one run each.
The check that refuses a length the card cannot hold before anything loads let both runs through.

| arm | first token | decode tok/s, 16 tokens | experts that fitted on the card | decode's expert choices on the CPU |
|---|---|---|---|---|
| STRICT (default) | 502.6 s | 10.3 | 10,561 MiB | 3,127 of 5,760 |
| WARP level 1 (beta, opt-in) | **135.7 s** | 10.2 | 9,691 MiB | 3,346 of 5,760 |

**Both found the fact and wrote the same text, byte for byte:** " 48213", then "Okay, let's try to
figure out what". Level 1 reaches the first token 3.7× sooner. Decode is slow at this length because
the attention cache takes most of the card: only about 10 GiB of the 21 GiB of experts asked for
fitted beside it, so more than half of decode's expert choices ran on the CPU.

**llama.cpp on a copy of the document.** llama.cpp at build `aa16847`, offline, with `-ngl 999
--n-cpu-moe 34`, YaRN factor 4 over 32,768 and `-c 122880`, on the same card; one run. It read
a copy of the document 108 tokens shorter, 121,700 tokens by its own count, with the same fact and question. It found the fact, and its 16
tokens equal lemur's at STRICT and at level 1. It read the prompt in 270.5 s (449.9 tok/s) and
decoded at 19.5 tok/s, 271.2 s for the whole answer by its own timing. On the same basis lemur's 16
tokens took about 137.1 s at level 1 (the first token plus 15 at 10.2 tok/s) and about 504.1 s at
STRICT.

| runtime | 16 tokens done | against llama.cpp | decode tok/s |
|---|---|---|---|
| lemur WARP level 1 (beta, opt-in) | **about 137.1 s** | 2.0× sooner | 10.2 |
| llama.cpp | 271.2 s | — | **19.5** |
| lemur STRICT (default) | about 504.1 s | 1.9× later | 10.3 |

llama.cpp's run read a copy of this document 108 tokens shorter (121,700); lemur's figures are for the full 121,808.

**Level 1 finishes about 2.0× sooner than llama.cpp; STRICT is still behind it, and llama.cpp
decodes 1.9× faster at this length.** The placements differ: lemur asked for 21 GiB of experts and
fitted about 10 GiB beside its attention cache, while llama.cpp kept the experts of 34 layers on the
CPU. One run each; level 1 is in beta, and its text is not guaranteed to equal STRICT's in general.

**STRICT decodes 5.8% faster at this length from `7a8d261`.** From that build lemur combines the pieces of its decode attention faster, and STRICT's arithmetic is otherwise unchanged. Timed on the same document, card and request for experts, at STRICT, 64 tokens each, the build before it and the new one alternating, two runs each (measured as `bf4cb0a` against `17da01a`; it landed as `7a8d261`): decode 10.3 and 10.3 tok/s before, **10.9 and 10.9** after; ready to the first token 500.3 to 504.2 s on both; the same text, byte for byte, in all four runs (" 48213" again), and the same expert traffic (24,192 expert choices, 12,583 of them on the CPU). llama.cpp's 19.5 tok/s above, timed over its 16-token answer in one run, is 1.8× this.

## Head to head on a 24 GB card — Qwen3-30B-A3B, the server, 2026-12-08

Qwen3-30B-A3B Q8_0 (31 GB) on one RTX 3090 of the server, lemur at
`e0a1f59`. The same harness and prompt as above, 256 tokens, five runs each after one untimed run.
Two races in one session, one per lemur expert budget, each against llama.cpp at its fastest
placement here:

| race | runtime | placement | VRAM | decode tok/s, median of 5 | runs |
|---|---|---|---|---|---|
| 1 | lemur (`e0a1f59`) | `--vram 48 --vram-experts 16` | 17989 MiB | **80.9** | 81.0 · 79.7 · 79.2 · 80.9 · 80.9 |
| 1 | llama.cpp (build `aa16847`) | no placement flags | 22772 MiB | 54.2 | 54.8 · 54.2 · 53.4 · 55.8 · 54.0 |
| 2 | lemur (`e0a1f59`) | `--vram 48 --vram-experts 20` | 20997 MiB | **83.8** | 83.8 · 83.7 · 83.6 · 84.0 · 84.0 |
| 2 | llama.cpp (build `aa16847`) | no placement flags | 22772 MiB | 54.6 | 54.6 · 54.8 · 53.9 · 54.2 · 55.3 |

VRAM is measured as in the race above. llama.cpp, earlier in the same session, 128 tokens, two runs
each:

| llama.cpp placement | decode tok/s |
|---|---|
| `-ngl 999 --n-cpu-moe 20` | 41.7 |
| `-ngl 999 --n-cpu-moe 18` | 46.0 |
| `-ngl 999 --n-cpu-moe 17` | 49.1 |
| `-ngl 999 --n-cpu-moe 16` | 49.6 |
| `-ngl 999 --n-cpu-moe 14` | **53.9** |
| `-ngl 999 --n-cpu-moe 12` | does not fit |
| no placement flags: its default `--fit` | **53.9** |

The two tied; the race used no flags, whose better run was 0.1 tok/s faster. Each runtime's ten
texts across both races are byte-identical, and lemur's and llama.cpp's agree for their first 615
characters. `lemur tune`'s run on this card the same day picked 20 GiB too; see [tune](tune.md).

## `--kv-f16`, the attention cache in f16 — lemur at `7c7e52e`, the desktop, 2026-12-09

**Opt-in.** lemur's default cache is f32, and every race on this page ran with the default.
`--kv-f16` stores the CPU layers' attention cache in f16. That halves the memory each token of
context costs, and the output can differ from the f32 cache's.

**What it buys is memory.** The `kv_cache` story test runs lemur with each cache and reads how fast
its anonymous memory grows per token: the f16 run grew at **0.445** of the f32 run's rate.

**Speed changes little:** within noise to 5% faster. `just ab` ran lemur with and without the flag alternately, five runs each,
on the CPU with the card hidden, on lemur's own clock and prompt:

| tokens | f32 tok/s | f16 tok/s | f16 / f32 |
|---|---|---|---|
| 256 | 78.9 | 79.8 | 1.01× (0.99 to 1.02) |
| 2048 | 58.4 | 57.8 | 0.99× (0.98 to 1.00) |

The same comparison on the server, at `93bc3c2`, used `--vram 0` with a card visible to lemur, which
placed nothing on it. Only at 8192 tokens did f16 come out more than 2% ahead:

| tokens | f32 tok/s | f16 tok/s | f16 / f32 |
|---|---|---|---|
| 256 | 69.1 | 69.6 | 1.01× (0.99 to 1.03, 5 runs) |
| 2048 | 50.4 | 51.1 | 1.01× (1.01 to 1.02, 5 runs) |
| 8192 | 26.2 | 27.6 | 1.05× (1.05 to 1.05, 3 runs) |

**The text can differ.** On `just ab`'s prompt the f16 text matched the f32 text in every row above. On the
race prompt above, at 256 tokens, the two first differ at character 538, after *"…its screen
flickering with a soft glow. As he"*. The f32 cache goes on *"approached, he noticed something
strange"*, and the f16 cache goes on *"sat there, he felt a strange connection to the machine"*.
Both are coherent stories from there on.

## Qwen3-0.6B placements — story tests, `962bae4`, the desktop, 2026-12-08

| placement | decode tok/s |
|---|---|
| CPU only (`--vram 0`) | 54.0 |
| first 14 of 28 layers in VRAM | 72.1 |
| all 28 layers and the output head in VRAM | 181.3 |

| all in VRAM, tokens generated | decode tok/s |
|---|---|
| 64 | 198.6 |
| 1100 | 185.5 |

| start | page cache before | read off the SSD | first token |
|---|---|---|---|
| cold (`--cold`) | 0% | 610 MiB, the whole file | 3.17 s |
| warm, straight after | 100% | ~0 | 1.31 s |

| placement | decode tok/s | read off the SSD per token |
|---|---|---|
| all 28 layers in RAM | 60.8 | ~0 |
| last 14 layers on the SSD | 1.3 | 222 MiB |

| placement | tokens | RAM per token | VRAM per token |
|---|---|---|---|
| CPU only | 500 | 213.0 KiB | — |
| all 28 layers in VRAM | 1100 | 0.0 KiB | 119.4 KiB |

## Qwen3-0.6B, `lemur tune` — `d0627f2`, the server (one 3090), 2026-12-08

128 tokens × 3 runs per placement, median decode tok/s. Every placement gave the CPU's answer.

| placement | decode tok/s | peak VRAM | SSD per token |
|---|---|---|---|
| **all 28 layers in VRAM (kept)** | **258.0** | 898 MiB | — |
| 21 layers in VRAM | 92.6 | 642 MiB | — |
| 14 layers in VRAM | 70.0 | 514 MiB | — |
| 7 layers in VRAM | 54.6 | 386 MiB | — |
| CPU only | 52.5 | — | — |
| 14 in VRAM, last 7 on the SSD | 18.7 | 514 MiB | 111 MiB |
| last 7 on the SSD | 16.5 | — | 111 MiB |

## Qwen3-30B-A3B, a 31 GB MoE — story tests, `962bae4`, the desktop, 2026-12-08

| placement | tokens | decode tok/s | VRAM (NVML) |
|---|---|---|---|
| cold, from the SSD, CPU only | a short answer | 1.4 | — |
| CPU only | 32 | 9.7 | — |
| split: attention, router and head in VRAM (`--vram 48`) | 32 | 12.7 | 1418 MiB |
| split, and 8 GiB of experts in VRAM, filled as first chosen | 128 | 20.8 | 9610 MiB |

At `a26d5ce` (2026-12-08), with experts preloaded from the previous run's use counts, the last row
goes from 22.6 on a first run to 28.3 tok/s on the next.

## Qwen3-30B-A3B, experts placed by use — `a26d5ce`, the server (one 3090), 2026-12-08

`--vram 48 --vram-experts GIB`, decode tok/s. The same text in all 24 runs.

| `--vram-experts` | first run, no counts yet | next run, preloaded from the counts |
|---|---|---|
| 0 | 10.9 | 10.4 |
| 4 GiB | 18.4 | 21.0 |
| 8 GiB | 24.9 | 31.3 |
| 12 GiB | 26.1 | 37.5 |
| 16 GiB | 25.0 | 39.8 |
| 20 GiB | 24.9 | 40.7 |
