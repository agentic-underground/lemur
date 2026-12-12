//! BEHAVIOUR: the qwen3 module's stated contracts, on the CPU, over a tiny Qwen3 GGUF the test writes
//! itself (`tiny`). No model file, no card.

mod tiny;

use lemur::gguf;
use lemur::qwen3::{KvType, Qwen3};

const PROMPT: [u32; 8] = [3, 17, 42, 5, 88, 23, 60, 11];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_model_reads_its_shape_from_the_file() {
    let file = tiny::qwen3(None);
    let net = Qwen3::from_gguf(&gguf::parse(&file).unwrap()).unwrap();
    let c = &net.cfg;
    assert_eq!(
        (c.n_layer, c.d_model, c.d_ff, c.n_head, c.n_kv, c.head_dim, c.vocab, c.ctx_max),
        (tiny::N_LAYER, tiny::D_MODEL, tiny::D_FF, tiny::N_HEAD, tiny::N_KV, tiny::HEAD_DIM, tiny::VOCAB, tiny::CTX)
    );
}

#[test]
fn a_model_missing_a_tensor_is_refused_by_naming_it() {
    let file = tiny::qwen3(Some("blk.1.attn_q.weight"));
    let err = Qwen3::from_gguf(&gguf::parse(&file).unwrap()).err().expect("a model with no blk.1.attn_q loaded");
    assert!(err.contains("blk.1.attn_q.weight"), "the refusal does not name the missing tensor: {err}");
}

#[test]
fn a_prompt_read_in_any_chunk_size_leaves_the_same_bits() {
    // prefill: "The logits and the cache are the same bits whatever the chunk size." The cache is
    // read back through the next token each session then decodes.
    let file = tiny::qwen3(None);
    let net = Qwen3::from_gguf(&gguf::parse(&file).unwrap()).unwrap();
    let mut seen = Vec::new();
    for chunk in [1, 3, 8] {
        let mut s = net.session(32, KvType::F32);
        let logits = net.prefill(&file, &mut s, &PROMPT, chunk).unwrap();
        let next = net.next_token(&file, None, &mut s, 7).unwrap();
        seen.push((chunk, bits(&logits), next));
    }
    for (chunk, logits, next) in &seen[1..] {
        assert_eq!(logits, &seen[0].1, "chunk {chunk}: the prompt's logits differ from chunk 1's");
        assert_eq!(*next, seen[0].2, "chunk {chunk}: the token after the prompt differs from chunk 1's");
    }
}

#[test]
fn decode_reading_packed_matrices_leaves_the_bits_of_the_file_rows() {
    // pack_for_cpu: "The prompt and decode then read the packing in place of the matrices' rows" and
    // next_token_packed: "the same bits".
    let file = tiny::qwen3(None);
    let net = Qwen3::from_gguf(&gguf::parse(&file).unwrap()).unwrap();
    let packs = net.pack_for_cpu(&file).expect("this CPU packs a dense Q8_0 model: the packed path is under test");
    let run = |packed: bool| {
        let mut s = net.session(32, KvType::F32);
        let mut out = Vec::new();
        let mut t = PROMPT[0];
        for _ in 0..12 {
            let mut logits = Vec::new();
            t = net.next_token_logits(&file, None, &mut s, t, packed.then_some(&packs), Some(&mut logits)).unwrap();
            out.push((t, bits(&logits)));
        }
        out
    };
    assert_eq!(run(true), run(false), "decoding from the packing differs from decoding the file's rows");
}

#[test]
fn a_full_session_refuses_the_next_token_by_saying_so() {
    let file = tiny::qwen3(None);
    let net = Qwen3::from_gguf(&gguf::parse(&file).unwrap()).unwrap();
    let mut s = net.session(4, KvType::F32);
    for &t in &PROMPT[..4] {
        net.next_token(&file, None, &mut s, t).unwrap();
    }
    let err = net.next_token(&file, None, &mut s, PROMPT[4]).err().expect("a fifth token went into a session of four");
    assert!(err.contains("context full at 4 tokens"), "the refusal does not say the context is full: {err}");
}
