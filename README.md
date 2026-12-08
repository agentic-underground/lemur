# lemur

**Where does a language model live while it runs — and where could it live instead?**

lemur is an LLM runtime written in Rust that decides, tensor by tensor, whether a model's weights
and cache sit in GPU memory, in system RAM or on the SSD — and `lemur-trace`, an analyser that
measures what each placement actually did:

- tokens per second, timed from the output stream
- where each layer really is, read from the GPU driver and the operating system rather than from
  the runtime's own account
- expert residency and eviction in Mixture-of-Experts models
- KV-cache size and placement as the context grows

The aim is a measured answer to a practical question: **what must stay in VRAM, what can be
offloaded to RAM, and what can stay on disk** — and what each choice costs.

Qwen models first.

## Status

Early. A small Qwen3 model generates text on the CPU, and `lemur-trace` reports its speed and where
its weights were resident. GPU placement is next.

```sh
export LEMUR_MODELS=/path/to/your/models     # holding e.g. Qwen3-0.6B-Q8_0.gguf
cargo run --release -p lemur-cli -- run --model qwen3-0.6b \
    --prompt "Name three planets." --trace --trace-out trace.json
```

```
Three planets are Mercury, Venus, and Mars.
── lemur-trace ── what the kernel saw ─────────────────────────
 tokens   10 generated · decode 19.9 tok/s
 timing   weights mapped 0.07 s · first token 0.87 s · total 1.42 s
 weights  Qwen3-0.6B-Q8_0.gguf · 609.8 MiB
   in RAM, mapped into lemur      609.8 MiB  100.0%
   in page cache after the run    609.8 MiB  100.0%
   on the SSD only                  0.0 MiB    0.0%
```

That reading is from a 16-thread desktop CPU, with the model file already in the page cache.

| crate | what it is |
|---|---|
| `lemur` | GGUF reader (F32, F16, BF16, Q8_0), byte-level BPE tokenizer, Qwen3 forward pass on the CPU |
| `lemur-trace` | the witness: timing stamped as tokens arrive on the stream; residency from `/proc/<pid>/smaps`, `/proc/<pid>/io` and `mincore(2)` |
| `lemur-cli` | the `lemur` binary — `lemur run --model … --prompt … [--trace] [--trace-out FILE]` |
| `story` | the end-to-end test: the real binary on a real model; skipped when the model is absent |

The weights are memory-mapped and read in place, so "where they live" is the kernel's answer, and
`lemur-trace` asks the kernel rather than the runtime.

## Acknowledgements

lemur draws on ideas from two MIT-licensed projects:
[llm.asm](https://github.com/alesha-pro/llm.asm) and
[Strata](https://github.com/Niko1221/Strata). Any code adapted from them keeps its original notice.

## Licence

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
