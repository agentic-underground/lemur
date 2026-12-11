# Status — what works, what is being built, what is next

[README](../README.md) · [placement](placement.md) · [trace](trace.md) · [tune](tune.md) · [bench](bench.md) · [models](models.md) · **status**

**Something is listed under "works" only when its story test passes.** A story test runs the real
`lemur` binary on a real model and checks the result with [`lemur-trace`](trace.md), never with
lemur's own account. The tests live in `crates/story/tests/`, and the 30B mixture-of-experts ones in
`crates/integration/tests/`, which run before a release rather than on every change. They skip,
saying why, when the model file or the GPU is absent.

## Works

| a person can… | story test |
|---|---|
| run Qwen3 on the CPU at RAM speed | `cpu_tier.rs` |
| run Qwen3 and read where every part of it lived | `run_and_trace.rs` |
| put Qwen3 layers in VRAM, with the NVIDIA driver agreeing | `gpu_layers.rs` |
| read what each token of context costs, and in which tier | `kv_cache.rs` |
| start Qwen3 from the SSD and read what that cost | `ssd_cold_start.rs` |
| leave Qwen3 layers on the SSD and read the price per token | `ssd_layers.rs` |
| run a mixture-of-experts Qwen and read which experts it needed | `integration/moe.rs` |
| split a mixture of experts between VRAM and RAM | `integration/moe.rs` |
| give the card to the experts a run uses | `integration/moe.rs` |
| run a mixture of experts twice, and find the hot experts already on the card | `integration/moe.rs` |
| keep the experts' use counts where they choose, or nowhere | `integration/moe.rs` |
| tune Qwen3 under a VRAM budget, then run the winner without flags | `tune.rs` |
| tune a mixture of experts and run it at the expert budget where it is fastest | `integration/tune_moe.rs` |
| tune while another run holds the model, and have tune wait its turn | `tune.rs` |
| put the output head in VRAM beside some of the layers (`--vram-head`) | `head.rs` |
| give a long prompt and get the same answer sooner: the prompt is read in chunks, on the CPU and with the model wholly in VRAM | `prefill.rs` |
| hand lemur a prompt too long for a command line as a file (`--prompt-file`), and be told in one line when a context is more than the model holds (`--ctx`) | `long_context.rs` |
| give Qwen3 a document past its 40 960-token context, up to 131 072, and get a fact from its first line: YaRN rope scaling, factor 4 over 32 768, as Qwen publishes for Qwen3-30B-A3B, on only when a run needs it. The story runs the 0.6B, whose card documents no YaRN: its answers match llama.cpp's YaRN token for token at 49k and 65k, but Qwen does not vouch for the 0.6B that long. The 30B itself was checked against llama.cpp under the same YaRN settings on a 65,486-token document with a fact planted in it: lemur's first 11 of 16 greedy tokens match llama.cpp's top choice, the 12th is a near-tie (0.511 against 0.460) where lemur took llama.cpp's second choice, and both runtimes find the fact. At WARP level 1 (beta, opt-in) the 30B reaches its first token on that document 52.8 s after ready, against 167.3 s at STRICT, with STRICT's text there. On a 121,700-token document the 30B also finds the fact, at STRICT and at level 1 with the same text; see [bench](bench.md) | `long_context.rs` |

## Being built

- **A picture of the 30B tune result**, drawn from its placement file, for the [tune](tune.md) page.

## Next

1. **Experts as the unit of placement:** hot experts in VRAM, warm ones in RAM, cold ones on the
   SSD, seeded from the trace of which experts real prompts used.
2. **Kernels as candidates:** matvec tile shapes and attention run lengths, compiled by NVRTC and
   timed on your card, with the fastest saved alongside the placement.
3. **Widening the lead on the CPU:** in the
   [head-to-head](bench.md#head-to-head--benchheadtoheadpy) lemur is ahead of llama.cpp and Ollama
   on the GPU, and on the CPU alone, with the card hidden and each rival at its fastest thread
   count, it is 1.26× llama.cpp and 1.06× Ollama; a faster CPU matvec and attention are measured with
   the same harness.

What runs today, and what is refused, is in [models](models.md).
