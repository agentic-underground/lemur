# lemur tune — measured, not estimated

[README](../README.md) · [placement](placement.md) · [trace](trace.md) · **tune** · [bench](bench.md) · [models](models.md) · [status](status.md)

```sh
lemur tune --model qwen3-0.6b                    # writes <model>.placement.json beside the model
lemur tune --model qwen3-0.6b --vram-budget 600  # only placements that hold at most 600 MiB
lemur run  --model qwen3-0.6b --prompt "..."     # no placement flags: it runs the winner
```

## The rule

> **The smallest placement that runs as fast as the fastest, among those that give the CPU's answer
> and fit the budget.**

1. **The candidates.** CPU only comes first, as the reference. Then the first ¼, ½, ¾ and all of
   the layers go in VRAM. Then the last quarter goes on the SSD, once with the rest on the CPU and
   once with half the layers in VRAM. For a 28-layer model that is seven placements.

   A placement whose decode is mostly CPU work is also measured with two threads either side of
   the runtime's default pool, through `RAYON_NUM_THREADS`: at 10 and 14 where the default is 12.
   That covers every layer off the card, or a mixture of experts split with no experts on it. A
   twin is never under one thread or over the CPUs the process may use, and one that would equal
   the default is dropped. For the 28-layer model, the CPU reference and the SSD-only placement
   each get two twins, which makes eleven candidates.

   A twin is a candidate like any other, so on the same VRAM the faster pool wins, and the default
   stands unless a neighbour beats it on this machine. Half the pool is not tried.
   On the Core i9-13900F, CPU only, five runs each, 16, 14, 12 and 8 threads ran the 0.6B at 66.3,
   66.7, 65.2 and 62.7 tok/s. They ran the 30B at 13.8, 14.0, 13.9 and 13.0, and half was the slowest on the
   Core i5-12600K too.
2. **Each is run for real.** Through the real `lemur` binary with [`lemur-trace`](trace.md)
   watching, `--max-tokens` tokens each (default 128), always the same prompt, in rounds. A warm-up
   round runs every placement once, the CPU reference first; it is kept as `warmup_tok_s` and never
   scored. Then `--reps` scored rounds (default 3), each starting one placement later than the last,
   so no placement is always the one that runs first.
3. **Some are disqualified.** A placement is out if it did not run (`failed`), if its text differs
   from the CPU reference's (`wrong_answer`), or if its peak VRAM by NVML's account is over
   `--vram-budget` (`over_budget`). So is one that reads more from the SSD per decoded token than
   `--ssd-budget` (`over_ssd_budget`), and one measured on a busy machine (`disturbed`).

   Around every run, tune reads the machine's busy CPU time from `/proc/stat` and subtracts the run's own, from `getrusage`.
   If, during the worst of its runs, other processes used more than 1.75 CPU cores, the placement's
   numbers are kept in the file, but it cannot win: its speed is partly the machine's load. Tune
   says so in words, and exits non-zero when no placement qualifies.
4. **The fastest** is the one with the highest median decode rate of the rest.
5. **The winner.** A placement whose best run reaches the fastest one's slowest run is the same
   speed, within the noise between runs. Of those, the winner holds the least VRAM, and the faster
   median breaks a tie. So when more VRAM buys no measurable speed, the card is left free.
   `lemur run` uses the winner whenever no placement flag is given, at the winner's pool size
   unless `RAYON_NUM_THREADS` is already set.

| flag | default | meaning |
|---|---|---|
| `--model` | — | a `.gguf` path, or a name looked up in `$LEMUR_MODELS` |
| `--vram-budget MIB` | no limit | the most VRAM, in MiB by NVML's account, a placement may hold |
| `--ssd-budget MIB` | no limit | the most a placement may read from the SSD per decoded token, in MiB: for a laptop on battery, or an SSD whose wear matters |
| `--max-tokens` | 128 | tokens decoded per measurement; end-of-turn is ignored, so exactly this many |
| `--reps` | 3 | measurements per placement; the median ranks them |
| `--prompt` | "Explain how a CPU cache works." | the prompt every placement answers |
| `--out` | `<model>.placement.json` | where the file is written |

## The placement file

One JSON file holds everything needed to check the decision:

- `lemur_sha`: the commit that measured it, ending in `-dirty` if the tree differed from that commit.
- `machine`: CPU threads, RAM, and every GPU with its VRAM. No hostname.
- `workload`: prompt tokens, decode tokens, reps.
- `vram_budget_mib` and `ssd_budget_mib_per_token`, null where unlimited.
- `winner` and `fastest`: indexes into `candidates`, or null when nothing qualified. The table
  `lemur tune` prints, and the picture below, mark the fastest when it is not the winner.

Each candidate records:

- `flags`, and `layers` (one tier per layer), and `head`.
- `decode_tok_s` (the median, every scored run, and `positions`: each run's slot in its round),
  `warmup_tok_s`, `first_token_s` and `peak_vram_mib`.
- `ssd_mib_per_token`, `gpus_used` (from NVML), `answer_matches_reference` and `verdict`.
- `threads`, the pool its runs were given, or null for the runtime's own; and `cpu_threads`, the
  threads that did work, as the trace counted them from the kernel (`/cpu/busy_threads`, see
  [trace](trace.md)). A twin's row reads `flags · N threads` in the table tune prints.
- `host`: `foreign_cpu_cores`, the most CPU cores other processes used during any of its runs.
- `card`, for a placement that used a GPU (null on the CPU): each card's SM clock and NVML's throttle
  reasons, sampled every 100 ms through its runs. It holds the sample count, how many of those found
  the card busy, the clock's ceiling (`sm_clock_max_mhz`), the clock's minimum, median and maximum
  over the busy samples, and the throttle reasons those samples gave. It is a record for now: no
  verdict reads it yet.
- `use_tok_s`: `runs`, the decode rates of traced runs that used this row (below). Absent until one
  does.

### The file learns from use

A run with `--trace` whose placement came from a placement file (`--placement FILE`, or
`<model>.placement.json` beside the model) adds what its witness measured to that file. Its decode
rate joins the row it ran as `use_tok_s`. Then every verdict, the winner and the fastest are judged
again by the rule above, on tune's scored runs and the use runs together. So a placement that keeps
running slower in use than it did under tune can lose the win to one that does not.

A run teaches the file nothing when:

- the file was measured by a different `lemur_sha` than the binary running, because its rows and
  this run did not run the same code;
- `--vram-experts` or `--vram-head` changed what runs, so it is not the row's placement;
- the file has no row with exactly this placement, thread count included;
- the run did not exit 0, or its witness reported no decode rate;
- the run's context was unlike tune's: its mean context, the prompt's tokens plus half the tokens it
  generated, is more than twice tune's (the file's `workload`, by the same sum) or less than half.
  The prompt is counted in the model's own tokens after the chat template, as tune counts its own
  (the raw prompt under `--raw`).

The last rule is there because decode slows as the context grows, and a rate behind a long prompt
measures the prompt as much as the placement. On one RTX 3090, Qwen3-0.6B decoded 128 tokens, three
runs each, at `78d67a8`. Fully on the card it made 680.6 tok/s behind tune's short prompt and 371.2
behind about 2,000 tokens; on the CPU alone, 72.2 and 24.8.

`lemur run` says `lemur: added this run to <file>` when a run joins its row. The file is written
whole to a sibling and renamed over the original, so a reader never sees half of one.

`bench/placement_svg.py` draws a placement file as a picture, and reads every value from the file:

<p align="center">
  <img src="tune-qwen3-0.6b.svg" alt="lemur tune on Qwen3-0.6B: seven placements ranked by decode speed" width="100%">
</p>

Qwen3-0.6B Q8_0, `d0627f2`, one RTX 3090 24 GB of a two-card machine with 32 CPU threads,
2026-12-08. All seven candidates gave the CPU's answer.

## A mixture of experts

On a model with experts, the candidates are different. After the CPU reference, every layer goes
on the card, with each expert budget in turn: 0, 2 and 4 GiB, then every 4 GiB. The budgets stop at
whichever is smallest of the VRAM budget, the card and the experts' own size. On one 24 GB card, the 30B's
budgets run from 0 to 20 GiB.

A budget that caches experts starts its warm-up run with no use counts, and that rate is also kept
as its `first_run_tok_s`. Its scored runs carry the counts the warm-up left, and fill the cache
as their own tokens choose experts. Tune keeps those counts in a file of its own for each placement and never
writes your `<model>.experts.json`.

Each candidate in the placement file then carries `experts`: `vram_gib` and `first_run_tok_s`. A
`lemur run` with no placement flags takes the winner's expert budget as well as its layers, and an
explicit `--vram-experts` still wins. `bench/placement_svg.py` marks each candidate's first run
beside its bar, hollow where the file records it as a warm-up:

<p align="center">
  <img src="tune-qwen3-30b-a3b.svg" alt="lemur tune on Qwen3-30B-A3B on one RTX 3090: eight placements; every layer and 20 GiB of experts on the card kept at 81.9 tok/s, the fastest, against 78.0 at 16 GiB and 12.8 on the CPU alone" width="100%">
</p>

Qwen3-30B-A3B Q8_0 (31 GB), `e0a1f59`, one RTX 3090 24 GB with 32 CPU threads, no
`--vram-budget`, a warm-up and then three scored rounds of 128 tokens per candidate, 2026-12-08.
All eight gave the CPU's answer, and other processes used at most 0.85 CPU cores beside any run, so
none was disturbed.

> **Every step of experts the card holds buys speed, up to 20 GiB at 81.9 tok/s in 20898 MiB.**

16 GiB's best run (78.9) did not reach 20 GiB's slowest (81.9), so the
smallest placement as fast as the fastest is the fastest itself, and tune keeps 20 GiB. That is six
times the CPU alone (12.8) and nearly four times every layer on the card with its experts left in
RAM (21.0). The warm-up at 20 GiB, before any use counts existed, made 46.8 tok/s.

Through every
GPU run the card's `card` record shows its SM clock steady at 1695 MHz of a 2130 MHz ceiling, with
no throttle reasons. This is one tuning run, and its numbers move a few percent from run to run.
