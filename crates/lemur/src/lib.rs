//! lemur — an LLM runtime that decides where every tensor of a model lives.
//!
//! The walking skeleton: a Qwen3 GGUF, mapped from the SSD, generating on the CPU.

pub mod gguf;
pub mod gpu;
pub mod quant;
pub mod qwen3;
pub mod tokenizer;

use memmap2::Mmap;
use std::path::{Path, PathBuf};

pub struct Model {
    pub path: PathBuf,
    map: Mmap,
    pub gguf: gguf::Gguf,
    pub net: qwen3::Qwen3,
    pub tok: tokenizer::Tokenizer,
    gpu: Option<gpu::Gpu>,
}

impl Model {
    /// Map the file and read its tables. The weights are not read: they page in as they are used.
    pub fn open(path: &Path) -> Result<Model, String> {
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        // SAFETY: the file is opened read-only and the map is never written through.
        let map = unsafe { Mmap::map(&f) }.map_err(|e| format!("{}: mmap: {e}", path.display()))?;
        let gguf = gguf::parse(&map).map_err(|e| format!("{}: {e}", path.display()))?;
        let net = qwen3::Qwen3::from_gguf(&gguf)?;
        let tok = tokenizer::Tokenizer::from_gguf(&gguf)?;
        Ok(Model { path: path.to_path_buf(), map, gguf, net, tok, gpu: None })
    }

    /// Put the first `n` layers' weight matrices in VRAM (and the output head, when `n` covers
    /// every layer). Returns the bytes copied. `n = 0` places nothing and touches no GPU.
    pub fn place_in_vram(&mut self, n: usize) -> Result<u64, String> {
        if n > self.net.cfg.n_layer {
            return Err(format!("--vram {n}: this model has {} layers", self.net.cfg.n_layer));
        }
        if n == 0 {
            self.gpu = None;
            return Ok(0);
        }
        let g = gpu::Gpu::place(&self.map, &self.net.vram_plan(n), self.net.max_vec_len())?;
        let b = g.placed_bytes;
        self.gpu = Some(g);
        Ok(b)
    }

    /// Greedy generation. `emit` is called once per generated token with its text (possibly empty
    /// while a UTF-8 character is incomplete); the end-of-turn token is not emitted.
    pub fn generate(&self, prompt_ids: &[u32], max_new: usize, mut emit: impl FnMut(&str)) -> Result<usize, String> {
        let mut s = self.net.session(prompt_ids.len() + max_new);
        let mut logits = Vec::new();
        for &t in prompt_ids {
            logits = self.net.forward(&self.map, self.gpu.as_ref(), &mut s, t)?;
        }
        let mut text = tokenizer::Utf8Stream::default();
        let mut n = 0;
        while n < max_new {
            let next = qwen3::argmax(&logits);
            if self.tok.eos.contains(&next) {
                break;
            }
            emit(&text.push(&self.tok.token_bytes(next)));
            n += 1;
            if n == max_new {
                break;
            }
            logits = self.net.forward(&self.map, self.gpu.as_ref(), &mut s, next)?;
        }
        Ok(n)
    }
}

/// Qwen3's chat template for a single user turn, thinking switched off.
pub fn chat_prompt(user: &str) -> String {
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}
