//! Byte-level BPE as GGUF stores it (`tokenizer.ggml.model = "gpt2"`), with the Qwen2 pre-tokenizer.

use crate::gguf::{Gguf, Value};
use fancy_regex::Regex;
use std::collections::HashMap;

/// The Qwen2 / Qwen3 pre-tokenizer split.
const QWEN2_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// GPT-2's reversible map from bytes to printable characters.
pub fn bytes_to_unicode() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        map[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    map
}

pub struct Tokenizer {
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    specials: Vec<(String, u32)>,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    split: Regex,
    pub eos: Vec<u32>,
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let model = g.get("tokenizer.ggml.model").and_then(Value::as_str).unwrap_or("");
        if model != "gpt2" {
            return Err(format!("tokenizer model {model:?} is not supported yet (gpt2 byte-level BPE is)"));
        }
        let strs = |k: &str| -> Result<Vec<String>, String> {
            let a = g.get(k).and_then(Value::as_array).ok_or_else(|| format!("GGUF has no {k}"))?;
            Ok(a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect())
        };
        let tokens = strs("tokenizer.ggml.tokens")?;
        let merges = strs("tokenizer.ggml.merges")?;
        let types: Vec<u64> = g
            .get("tokenizer.ggml.token_type")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(1)).collect())
            .unwrap_or_default();
        let ids: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let ranks = merges
            .iter()
            .enumerate()
            .filter_map(|(i, m)| m.split_once(' ').map(|(a, b)| ((a.to_string(), b.to_string()), i)))
            .collect();
        // control (3) and user-defined (4) tokens are matched whole, before BPE
        let mut specials: Vec<(String, u32)> = types
            .iter()
            .enumerate()
            .filter(|(_, &t)| t == 3 || t == 4)
            .map(|(i, _)| (tokens[i].clone(), i as u32))
            .collect();
        specials.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let mut eos = Vec::new();
        for k in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
            if let Some(id) = g.get(k).and_then(Value::as_u64) {
                eos.push(id as u32);
            }
        }
        for s in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(&id) = ids.get(s) {
                eos.push(id);
            }
        }
        let byte_enc = bytes_to_unicode();
        let byte_dec = byte_enc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Tokenizer {
            tokens,
            ids,
            ranks,
            specials,
            byte_enc,
            byte_dec,
            split: Regex::new(QWEN2_SPLIT).map_err(|e| e.to_string())?,
            eos,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // earliest special token occurrence
            let hit = self
                .specials
                .iter()
                .filter_map(|(s, id)| rest.find(s.as_str()).map(|p| (p, s.len(), *id)))
                .min_by_key(|&(p, len, _)| (p, std::cmp::Reverse(len)));
            match hit {
                Some((p, len, id)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + len..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for m in self.split.find_iter(text).flatten() {
            let word: Vec<String> = m.as_str().bytes().map(|b| self.byte_enc[b as usize].to_string()).collect();
            for piece in self.bpe(word) {
                match self.ids.get(&piece) {
                    Some(&id) => out.push(id),
                    None => {
                        // every single byte is in a byte-level vocabulary; fall back to them
                        for c in piece.chars() {
                            if let Some(&id) = self.ids.get(&c.to_string()) {
                                out.push(id);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Merge the lowest-ranked adjacent pair, the leftmost of equals, until no pair has a rank. Every
    /// adjacent pair waits in a heap by (rank, position of its left part), so each merge costs a
    /// log rather than a rescan of the word: a run of 64 Ki spaces is one word.
    fn bpe(&self, parts: Vec<String>) -> Vec<String> {
        use std::cmp::Reverse;
        let n = parts.len();
        let mut part: Vec<Option<String>> = parts.into_iter().map(Some).collect();
        // Neighbours among the parts still standing; n means none.
        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { n } else { i - 1 }).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        let rank = |a: &str, b: &str| self.ranks.get(&(a.to_string(), b.to_string())).copied();
        let mut heap = std::collections::BinaryHeap::new();
        let offer = |heap: &mut std::collections::BinaryHeap<_>, part: &[Option<String>], i: usize, j: usize| {
            if let (Some(a), Some(b)) = (&part[i], &part[j]) {
                if let Some(r) = rank(a, b) {
                    heap.push(Reverse((r, i, j)));
                }
            }
        };
        for i in 1..n {
            offer(&mut heap, &part, i - 1, i);
        }
        while let Some(Reverse((r, i, j))) = heap.pop() {
            // A pair offered before one of its parts changed is stale: it must still be adjacent and
            // still be the pair of that rank.
            let fresh = next[i] == j && matches!((&part[i], &part[j]), (Some(a), Some(b)) if rank(a, b) == Some(r));
            if !fresh {
                continue;
            }
            let right = part[j].take().expect("fresh");
            part[i].as_mut().expect("fresh").push_str(&right);
            next[i] = next[j];
            if next[j] < n {
                prev[next[j]] = i;
            }
            if prev[i] < n {
                offer(&mut heap, &part, prev[i], i);
            }
            if next[i] < n {
                offer(&mut heap, &part, i, next[i]);
            }
        }
        part.into_iter().flatten().collect()
    }

    /// The raw bytes a token stands for. Special tokens decode to their own text.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return Vec::new() };
        if self.specials.iter().any(|(_, s)| *s == id) {
            return t.as_bytes().to_vec();
        }
        t.chars()
            .map(|c| self.byte_dec.get(&c).copied().unwrap_or(b'?'))
            .collect()
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.ids.get(token).copied()
    }
}

/// Turns a stream of token bytes into whole UTF-8 text, holding back an incomplete character.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(e) => e.valid_up_to() + e.error_len().unwrap(),
        };
        let out = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
        self.pending.drain(..valid);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_map_is_a_bijection_and_matches_gpt2() {
        let m = bytes_to_unicode();
        let mut seen: Vec<char> = m.to_vec();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 256);
        assert_eq!(m[b' ' as usize], 'Ġ');
        assert_eq!(m[b'\n' as usize], 'Ċ');
        assert_eq!(m[b'A' as usize], 'A');
    }

    #[test]
    fn utf8_stream_holds_back_a_split_character() {
        let mut s = Utf8Stream::default();
        let e = "é".as_bytes();
        assert_eq!(s.push(&e[..1]), "");
        assert_eq!(s.push(&e[1..]), "é");
    }

    /// A byte-level tokenizer over every byte, with merges for runs of spaces and newlines and a few
    /// words: enough for BPE to merge a long run many ways.
    fn tiny() -> Tokenizer {
        let byte_enc = bytes_to_unicode();
        let mut tokens: Vec<String> = byte_enc.iter().map(|c| c.to_string()).collect();
        let merges = [
            ("Ġ", "Ġ"), ("ĠĠ", "ĠĠ"), ("ĠĠ", "Ġ"), ("ĠĠĠĠ", "ĠĠĠĠ"), ("Ċ", "Ċ"), ("ĉ", "ĉ"),
            ("Ġ", "t"), ("h", "e"), ("t", "he"), ("Ġt", "he"), ("a", "b"), ("ab", "a"), ("Ġ", "Ċ"),
        ];
        let mut ranks = HashMap::new();
        for (i, (a, b)) in merges.iter().enumerate() {
            ranks.insert((a.to_string(), b.to_string()), i);
            tokens.push(format!("{a}{b}"));
        }
        let ids = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let byte_dec = byte_enc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Tokenizer { tokens, ids, ranks, specials: Vec::new(), byte_enc, byte_dec, split: Regex::new(QWEN2_SPLIT).unwrap(), eos: Vec::new() }
    }

    /// BPE as the reference defines it, the plain way: merge the lowest-ranked adjacent pair, the
    /// leftmost of equals, until no pair has a rank.
    fn bpe_by_rescan(t: &Tokenizer, mut parts: Vec<String>) -> Vec<String> {
        loop {
            let best = (0..parts.len().saturating_sub(1))
                .filter_map(|i| t.ranks.get(&(parts[i].clone(), parts[i + 1].clone())).map(|&r| (r, i)))
                .min();
            let Some((_, i)) = best else { return parts };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts[i] = merged;
            parts.remove(i + 1);
        }
    }

    #[test]
    fn a_long_run_of_spaces_is_tokenized_in_well_under_a_second() {
        let t = std::sync::Arc::new(tiny());
        let text = " ".repeat(64 * 1024);
        let (tx, rx) = std::sync::mpsc::channel();
        let (t2, text2) = (t.clone(), text.clone());
        std::thread::spawn(move || {
            let _ = tx.send(t2.encode(&text2));
        });
        let ids = rx.recv_timeout(std::time::Duration::from_secs(1)).expect("64 KiB of spaces did not tokenize within 1 s");
        let back: Vec<u8> = ids.iter().flat_map(|&id| t.token_bytes(id)).collect();
        assert_eq!(back, text.as_bytes(), "the tokens do not spell the spaces back");
    }

    #[test]
    fn text_with_runs_of_whitespace_tokenizes_to_the_ids_of_the_plain_merge_order() {
        let t = tiny();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let alphabet: Vec<char> = "  \n\tabthe ".chars().collect();
        for case in 0..300 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let len = (seed % 400) as usize;
            let text: String = (0..len).map(|i| alphabet[((seed >> (i % 50)) as usize + i * 7) % alphabet.len()]).collect();
            let mut want = Vec::new();
            for m in t.split.find_iter(&text).flatten() {
                let word = m.as_str().bytes().map(|b| t.byte_enc[b as usize].to_string()).collect();
                want.extend(bpe_by_rescan(&t, word).iter().map(|p| t.ids[p]));
            }
            assert_eq!(t.encode(&text), want, "case {case}: {text:?}");
        }
    }

    #[test]
    fn qwen2_split_keeps_leading_space_on_words() {
        let r = Regex::new(QWEN2_SPLIT).unwrap();
        let parts: Vec<&str> = r.find_iter("Hello world, it's 42").map(|m| m.unwrap().as_str()).collect();
        assert_eq!(parts, vec!["Hello", " world", ",", " it", "'s", " ", "4", "2"]);
    }
}
