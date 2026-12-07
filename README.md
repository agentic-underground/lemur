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

Early. The first milestone is a small Qwen model generating text on the CPU, with `lemur-trace`
reporting its speed and where its weights were resident.

## Acknowledgements

lemur draws on ideas from two MIT-licensed projects:
[llm.asm](https://github.com/alesha-pro/llm.asm) and
[Strata](https://github.com/Niko1221/Strata). Any code adapted from them keeps its original notice.

## Licence

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
