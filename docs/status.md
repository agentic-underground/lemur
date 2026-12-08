# Status — what works, what is being built, what is next

[README](../README.md) · [placement](placement.md) · [trace](trace.md) · [tune](tune.md) · [bench](bench.md) · [models](models.md) · **status**

**Something is listed under "works" only when its story test passes.** A story test runs the real
`lemur` binary on a real model and checks the result with [`lemur-trace`](trace.md), never with
lemur's own account. The tests live in `crates/story/tests/`. They skip, saying why, when the model
file or the GPU is absent.

## Works

| a person can… | story test |
|---|---|
| run Qwen3 on the CPU at RAM speed | `cpu_tier.rs` |
| run Qwen3 and read where every part of it lived | `run_and_trace.rs` |
| put Qwen3 layers in VRAM, with the NVIDIA driver agreeing | `gpu_layers.rs` |
| read what each token of context costs, and in which tier | `kv_cache.rs` |
| start Qwen3 from the SSD and read what that cost | `ssd_cold_start.rs` |
| leave Qwen3 layers on the SSD and read the price per token | `ssd_layers.rs` |
| run a mixture-of-experts Qwen and read which experts it needed | `moe.rs` |
| split a mixture of experts between VRAM and RAM | `moe.rs` |
| give the card to the experts a run uses | `moe.rs` |
| run a mixture of experts twice, and find the hot experts already on the card | `moe.rs` |
| keep the experts' use counts where they choose, or nowhere | `moe.rs` |
| tune Qwen3 under a VRAM budget, then run the winner without flags | `tune.rs` |

## Being built

- **`lemur tune` for a mixture of experts:** a sweep over `--vram-experts`, so the expert budget is
  measured and not chosen by hand.

## Next

1. **Experts as the unit of placement:** hot experts in VRAM, warm ones in RAM, cold ones on the
   SSD, seeded from the trace of which experts real prompts used.
2. **Kernels as candidates:** matvec tile shapes and attention run lengths, compiled by NVRTC and
   timed on your card, with the fastest saved alongside the placement.
3. **Closing the gap to llama.cpp:** faster CPU and GPU matvecs, measured with the same harness as
   the [head-to-head](bench.md#head-to-head--benchheadtoheadpy). On the GPU, lemur's matvec reads
   about a third of the card's bandwidth.

What runs today, and what is refused, is in [models](models.md).
