# lemur tune — measured, not estimated

[README](../README.md) · [placement](placement.md) · [trace](trace.md) · **tune** · [bench](bench.md) · [models](models.md) · [status](status.md)

```sh
lemur tune --model qwen3-0.6b                    # writes <model>.placement.json beside the model
lemur tune --model qwen3-0.6b --vram-budget 600  # only placements that hold at most 600 MiB
lemur run  --model qwen3-0.6b --prompt "..."     # no placement flags: it runs the winner
```

## The rule

> **The fastest median decode among the placements that give the CPU's answer and fit the budget.**

1. **The candidates.** CPU only first, as the reference; then the first ¼, ½, ¾ and all of the
   layers in VRAM; then the last quarter on the SSD, once with the rest on the CPU and once with
   half the layers in VRAM. For a 28-layer model that is seven placements.
2. **Each is run for real.** Through the real `lemur` binary with [`lemur-trace`](trace.md)
   watching: `--reps` times (default 3), `--max-tokens` tokens each (default 128), always the same
   prompt.
3. **Disqualified:** a placement whose text differs from the CPU reference's (`wrong_answer`), and
   one whose peak VRAM by NVML's account is over `--vram-budget` (`over_budget`).
4. **The winner** has the highest median decode rate of the rest, and `lemur run` uses it whenever
   no placement flag is given.

| flag | default | meaning |
|---|---|---|
| `--model` | — | a `.gguf` path, or a name looked up in `$LEMUR_MODELS` |
| `--vram-budget MIB` | no limit | the most VRAM, in MiB by NVML's account, a placement may hold |
| `--max-tokens` | 128 | tokens decoded per measurement; end-of-turn is ignored, so exactly this many |
| `--reps` | 3 | measurements per placement; the median ranks them |
| `--prompt` | "Explain how a CPU cache works." | the prompt every placement answers |
| `--out` | `<model>.placement.json` | where the file is written |

## The placement file

One JSON file holds everything needed to check the decision:

- `lemur_sha`: the commit that measured it, ending in `-dirty` if the tree differed from that commit.
- `machine`: CPU threads, RAM, and every GPU with its VRAM. No hostname.
- `workload`: prompt tokens, decode tokens, reps.
- `vram_budget_mib`.
- `winner`: an index into `candidates`.

Each candidate records:

- `flags`, and `layers` (one tier per layer), and `head`.
- `decode_tok_s` (the median and every run), `first_token_s` and `peak_vram_mib`.
- `ssd_mib_per_token`, `gpus_used` (from NVML), `answer_matches_reference` and `verdict`.

`bench/placement_svg.py` draws a placement file as a picture, and reads every value from the file:

<p align="center">
  <img src="tune-qwen3-0.6b.svg" alt="lemur tune on Qwen3-0.6B: seven placements ranked by decode speed" width="100%">
</p>

Qwen3-0.6B Q8_0, `d0627f2`, one RTX 3090 24 GB of a two-card machine with 32 CPU threads,
2026-12-08. All seven candidates gave the CPU's answer.

## Not yet

`lemur tune` does not yet sweep `--vram-experts`, so a mixture of experts is tuned for its layers
only, and its expert budget is still chosen by hand. That sweep is being built: see
[status](status.md).
