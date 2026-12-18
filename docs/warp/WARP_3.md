# WARP level 3 (`int8-attn`) — beta: runs level 1's arithmetic, in which n04 loops (a repeating ending from token 433) at build `4bc2834`; it ships as beta until a fix lands

On the 30B, level 3 adds nothing to level 2: its gear, int8 attention over the prompt, is switched on only where it was measured to win, and that was on the 0.6B. From lemur `4bc2834`, level 2 in turn runs level 1's arithmetic on this model, so level 3 does too: the experts the processor runs beside the card while it reads the prompt take level 1's int8 blocks, and lemur prints `warp_level=1` when asked for level 3. The examples below were captured at `ea8b244`, before that change, when lemur ran and reported level 2; they are level 2's. A re-capture follows.

Qwen3-30B-A3B on an RTX 3090 · lemur `ea8b2443dafd68082957537ab3a687376087e69a` · sidecar sha256 `8a49baa47ded…` · greedy, 256 response tokens, the chat template as a user sees it · STRICT is the reference. Generated from the capture records; regenerated, never edited.

Asked for level 3 on this card, lemur printed `warp_level=2`, so these examples are what it runs as level 2.

**10 of 25 prompts so far: tiny and short. Medium, long and very long are still to come.** This page is rebuilt as each tier lands.

## The science — level 3 (`int8-attn`)

Level 3 is where attention itself may be scored in whole numbers. Its gear has to earn its place:
lemur takes int8 attention scores only where they were measured to beat level 1's half-precision
attention, and for the 30B on the card they were not. **So on these pages the 30B at level 3 runs
level 2's arithmetic**, and the int8 scores run only when `--warp-int8-attn` asks for them. Level 3
also brings the sidecar that the higher levels read.

**G15 · int8 attention scores** — *data-lossy*, held unless `--warp-int8-attn`

Softmax does not change when every score of a query moves by the same amount, so each key head can
be centred by a constant before it is rounded, which shrinks what int8 has to cover:

```math
\operatorname{softmax}_j\big(q \cdot (k_j - c)\big)
= \operatorname{softmax}_j\big(q \cdot k_j - q \cdot c\big)
= \operatorname{softmax}_j\big(q \cdot k_j\big)
```

Every key and query head is also turned by a normalised Walsh–Hadamard transform before it rounds.
Where it runs, the card's scores are the CPU's to the bit. [gearbox · G15][g15]

**G16 · `lemur warp-pack` and the `.warp` sidecar** — *enabler, no arithmetic change*

```math
\mathcal{D}_{\text{sidecar}} = f\big(\theta_{\text{model}},\ \mathcal{X}_{\text{calib}}\big), \qquad
\mathcal{X}_{\text{calib}} \cap \mathcal{X}_{\text{rail}} = \varnothing
```

One offline pass writes the 4-bit experts, the fewer-expert corrections, the keep-lists, the
activation clips and the rotated projections. The calibration text is disjoint from every text the
rail scores. [gearbox · G16][g16]

Not built: the int8 KV cache and the SmoothQuant fold.

**Rail floor:** agreement ≥ 95%, perplexity ≤ +1.5%, exact answers ≥ 38 of 40, needles 10 of 10,
zero degenerate outputs. [gearbox · level 3][level]

[g15]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[g16]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[level]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#level-3--int8-attn

## Speed

![WARP level 3 against STRICT and the rivals](WARP_3-speed.svg)

Level 3 runs level 1's arithmetic at every row on this card, and lemur reports level 1. These bars are one run each, so they are indicative: the 240- and 1,064-token rows on lemur's main of 2026-12-17, the two long documents on main of 2026-12-18. At 240 and 1,064 prompt tokens level 3 decodes 104.3 and 90.7 tok/s against STRICT's 104.2 and 97.7, its first token 2.02 against 2.14 s and 2.27 against 2.50 s. At 65,486 tokens its first token comes 54.4 s after ready against STRICT's 82.3 s, and it decodes 40.5 against 40.6 tok/s. On the 121,808-token document its first token comes 141.3 s after ready against 204.3 s, and it decodes 27.9 against 28.0 tok/s.

On this card the f16 cache fits beside every layer and the experts at both long documents, so lemur writes no planar int8 cache and decodes from the f16 cache. Level 3's int8 decode does not run here. At long context a warp level buys the first token, not decode.

## Sense rail

`AGREE 99.09% (teacher-forced) · PPL -0.883% ± 0.224% SE over 17841 tokens, judged at 1.645 SE: -0.513% (bar +0.75%) · EXACT 40 of 40 (lost 0; STRICT right on 40) · needles 10 of 10 · DEGENERATE 2 of 65 · FAIL (failed: degenerate)`

The rail ran at lemur `4bc2834`, not at the build these examples were captured with.

The line above is level 1's rail verdict at lemur 4bc2834, quoted here because from that build level 3 runs level 1's arithmetic on the 30B (lemur prints warp_level=1); level 3 has no rail of its own at that build. The line says FAIL because the rail counts 2 degenerates. race prompt_of(20) is excused by hand, as at 99b0737: a correct, fluent answer listing 20 days, forking at token 24, whose repeated 4-gram ' the lemur reads' (x4) is the prompt's own phrase; the 4-gram rule is unchanged. n04 is not excused: in a 512-token rerun level 1 answers BADGER-5530 (right) and then repeats the answer line to the limit, a repeating ending from token 433 (period 10, 7 repeats; the rail's check stopped at 256 tokens, before it began). Under the user's ruling (d3842ef) a loop is no longer cleared by STRICT writing the same loop on the level's branch, so the level ships as beta, named with the loop (rail.loops). As a fact, not an excuse: STRICT, forced onto level 1's text, picks level 1's token at every position from 413 to 511.

The rail's placement: lemur's own placement, --experts-file none ("fitted 48 of 48 layers + 21 GiB experts … — no placement file" on 245 calls, and + 20 GiB on the 4 with 6,075 to 7,576 positions of context; no placement file on 249 of 249); the level reads its prompt at lemur's default chunk, STRICT at --prompt-chunk 16.

It replaces an earlier verdict, at build `0afac1b`: `AGREE 99.25% (teacher-forced) · PPL -0.899% ± 0.233% SE over 17841 tokens, judged at 1.645 SE: -0.515% (bar +1.50%) · EXACT 40 of 40 (lost 0; STRICT right on 31) · needles 10 of 10 · DEGENERATE 0 of 65 · PASS`

## What it switches on

lemur's banner from a later build than these examples, verbatim:

- lemur: --warp-speed is on, level 3: cheaper arithmetic (on the card, the prompt multiplies int8 per row and per token, and prompt and decode take the card&#x27;s fast exp, reciprocal root and divide in the norms, swiglu and attention), and the text can differ from the default&#x27;s

## Over these examples

| measure | value |
|---|---|
| examples | 10, 0 refused |
| teacher-forced top-1 agreement | 98.9% of 1,240 tokens |
| KL(STRICT‖level) a token, nats | mean 0.0058 · median 0.0000 · p95 0.0268 |
| free-running text identical to STRICT's | 4 of 10 |
| first fork, where they fork | median token 31 · earliest 4 · latest 129 |
| token-edit similarity to STRICT | mean 0.808 |
| length against STRICT | mean 0.95× |
| ended on EOS | 7 of 10 (STRICT: 7 of 10) |

A fork at token *k* means the first *k* tokens of the two free-running texts were the same.

## Examples

<details><summary><b>tiny · fact</b> — first fork at token 4 · mean KL 0.034 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (34 tokens, the chat template included):

<pre>What is the chemical symbol for the element tungsten? Answer with the symbol and one sentence.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 3 (ended on EOS)</th></tr>
<tr><td>The chemical symbol for<del> the element</del> tungsten is **W**. Tungsten is a metallic element known for its high melting point and <del>used in applications like light bulb filaments and alloys.</del></td><td>The chemical symbol for tungsten is **W**. Tungsten is a metallic element known for its high melting point and <ins>strength.</ins></td></tr></table>


<img src="WARP_3/tiny-fact.svg" alt="Token-level comparison of level 3 against STRICT for the tiny fact prompt">


</details>

<details><summary><b>tiny · arith</b> — first fork at token 83 · mean KL 0.002 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (73 tokens, the chat template included):

<pre>A train leaves at 09:40 and covers 237 km at 79 km/h. It waits 25 minutes, then returns the same 237 km at 90 km/h. At what time is it back? Show each step.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 3 (ended on the limit)</th></tr>
<tr><td>Let&#x27;s break this down step by step to find out **when the train is back**.<br><br>---<br><br>### **Step 1: Time taken to go 237 km at 79 km/h**<br><br>We use the formula:<br><br>$$<br>\text{Time} = \frac{\text{Distance}}{\text{Speed}}<br>$$<br><br>$$<br>\text{Time} = <del>\frac{237 \text{ km}}{79 \text{ km/h}}</del> = 3 \text{ hours}<br>$$<br><br>So, the train takes **3 hours** to travel the 237 km.<br><br>---<br><br>### **Step 2: Departure time and arrival time at destination**<br><br>- **Departure time**: 09:40<br>- **Travel time**: 3 hours<br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train **arrives at the destination at 12:40**.<br><br>---<br><br>### **Step 3: Waiting time**<br><br>The train **waits 25 minutes** at the destination.<br><br>$$<br>12:40 + 0:25 = 13:05<br>$$<br><br>So,</td><td>Let&#x27;s break this down step by step to find out **when the train is back**.<br><br>---<br><br>### **Step 1: Time taken to go 237 km at 79 km/h**<br><br>We use the formula:<br><br>$$<br>\text{Time} = \frac{\text{Distance}}{\text{Speed}}<br>$$<br><br>$$<br>\text{Time} = <ins>\frac{237}{79}</ins> = 3 \text{ hours}<br>$$<br><br>So, the train takes **3 hours** to travel the 237 km.<br><br>---<br><br>### **Step 2: Departure time and arrival time at destination**<br><br>- **Departure time**: 09:40<br>- **Travel time**: 3 hours<br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train **arrives at the destination at 12:40**.<br><br>---<br><br>### **Step 3: Waiting time**<br><br>The train **waits 25 minutes** at the destination.<br><br>$$<br>12:40 + 0:25 = 13:05<br>$$<br><br>So,<ins> the train **starts the return journey at 1</ins></td></tr></table>


<img src="WARP_3/tiny-arith.svg" alt="Token-level comparison of level 3 against STRICT for the tiny arith prompt">


</details>

<details><summary><b>tiny · code</b> — identical to STRICT · mean KL 0.001 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (41 tokens, the chat template included):

<pre>Write a Python function fib(n) that returns the n-th Fibonacci number iteratively, with a docstring and two example calls.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 3 (ended on the limit)</th></tr>
<tr><td>Here&#x27;s a Python function `fib(n)` that calculates the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    Calculate the n-th Fibonacci number iteratively.<br><br>    The Fibonacci sequence is defined as:<br>    fib(0) = 0<br>    fib(1) = 1<br>    fib(n) = fib(n-1) + fib(n-2) for n &gt;= 2<br><br>    Parameters:<br>    n (int): The position in the Fibonacci sequence (0-based index).<br><br>    Returns:<br>    int: The n-th Fibonacci number.<br><br>    Examples:<br>    &gt;&gt;&gt; fib(0)<br>    0<br>    &gt;&gt;&gt; fib(10)<br>    55<br>    &quot;&quot;&quot;<br>    if n == 0:<br>        return 0<br>    elif n == 1:<br>        return 1<br><br>    a, b = 0, 1<br>    for _ in range(2, n + 1):<br>        a, b = b, a + b<br>    return b<br><br># Example calls<br>print(fib(0))   # Output: 0<br>print(fib(10))  # Output: 55<br>```<br><br>### Explanation:<br>- The</td><td>Here&#x27;s a Python function `fib(n)` that calculates the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    Calculate the n-th Fibonacci number iteratively.<br><br>    The Fibonacci sequence is defined as:<br>    fib(0) = 0<br>    fib(1) = 1<br>    fib(n) = fib(n-1) + fib(n-2) for n &gt;= 2<br><br>    Parameters:<br>    n (int): The position in the Fibonacci sequence (0-based index).<br><br>    Returns:<br>    int: The n-th Fibonacci number.<br><br>    Examples:<br>    &gt;&gt;&gt; fib(0)<br>    0<br>    &gt;&gt;&gt; fib(10)<br>    55<br>    &quot;&quot;&quot;<br>    if n == 0:<br>        return 0<br>    elif n == 1:<br>        return 1<br><br>    a, b = 0, 1<br>    for _ in range(2, n + 1):<br>        a, b = b, a + b<br>    return b<br><br># Example calls<br>print(fib(0))   # Output: 0<br>print(fib(10))  # Output: 55<br>```<br><br>### Explanation:<br>- The</td></tr></table>


<img src="WARP_3/tiny-code.svg" alt="Token-level comparison of level 3 against STRICT for the tiny code prompt">


</details>

<details><summary><b>tiny · json</b> — identical to STRICT · mean KL 0.002 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (52 tokens, the chat template included):

<pre>Extract the name, age and city from this sentence as a JSON object with the keys name, age and city: &quot;Maria Lopez, 34, moved to Valencia last spring.&quot;

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 3 (ended on EOS)</th></tr>
<tr><td>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td><td>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td></tr></table>


<img src="WARP_3/tiny-json.svg" alt="Token-level comparison of level 3 against STRICT for the tiny json prompt">


</details>

<details><summary><b>tiny · explain</b> — identical to STRICT · mean KL 0.000 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (27 tokens, the chat template included):

<pre>In one paragraph, explain why the daytime sky looks blue.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 3 (ended on EOS)</th></tr>
<tr><td>The daytime sky appears blue due to a phenomenon called Rayleigh scattering, in which shorter wavelengths of light (such as blue and violet) are scattered more efficiently by the molecules and small particles in Earth&#x27;s atmosphere than longer wavelengths like red or yellow. Although violet light is scattered even more than blue, our eyes are more sensitive to blue light, and the sun emits more blue light than violet, which is why the sky appears predominantly blue during the day.</td><td>The daytime sky appears blue due to a phenomenon called Rayleigh scattering, in which shorter wavelengths of light (such as blue and violet) are scattered more efficiently by the molecules and small particles in Earth&#x27;s atmosphere than longer wavelengths like red or yellow. Although violet light is scattered even more than blue, our eyes are more sensitive to blue light, and the sun emits more blue light than violet, which is why the sky appears predominantly blue during the day.</td></tr></table>


<img src="WARP_3/tiny-explain.svg" alt="Token-level comparison of level 3 against STRICT for the tiny explain prompt">


</details>

<details><summary><b>short · fact</b> — identical to STRICT · mean KL 0.012 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (304 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: Other than surf, what other culture is southern California home to?

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 3 (ended on EOS)</th></tr>
<tr><td>Southern California is also home to a large home grown skateboard culture.</td><td>Southern California is also home to a large home grown skateboard culture.</td></tr></table>


<img src="WARP_3/short-fact.svg" alt="Token-level comparison of level 3 against STRICT for the short fact prompt">


</details>

<details><summary><b>short · arith</b> — first fork at token 17 · mean KL 0.010 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (313 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: using only the years the passage mentions, how many years separate the earliest from the latest? Show the subtraction.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 3 (ended on EOS)</th></tr>
<tr><td>The passage mentions the years 1988 and 1995.<br><br><del>To</del> <del>find</del> <del>the</del> number of years that separate the earliest from the <del>latest:<br><br>1995</del> <del>-</del> <del>1988 = 7 years</del></td><td>The passage mentions the years 1988 and 1995.<br><br><ins>Subtraction:  <br>1995</ins> <ins>-</ins> <ins>1988 = 7<br><br>The</ins> number of years that separate the earliest from the <ins>latest</ins> <ins>is</ins> <ins>7.</ins></td></tr></table>


<img src="WARP_3/short-arith.svg" alt="Token-level comparison of level 3 against STRICT for the short arith prompt">


</details>

<details><summary><b>short · code</b> — first fork at token 32 · mean KL 0.010 nats · ran to the limit</summary>

**Source:** lemur public repo, github.com/agentic-underground/lemur@2a8cb088ea40ead926672bc3228f425d8f0c2afd, qwen3.rs · licence MIT OR Apache-2.0 · [crates/lemur/src/qwen3.rs at `2a8cb088ea40`](https://github.com/agentic-underground/lemur/blob/2a8cb088ea40ead926672bc3228f425d8f0c2afd/crates/lemur/src/qwen3.rs)

**Prompt** (262 tokens, the chat template included):

<pre>Here is Rust code from the open-source lemur LLM runtime (github.com/agentic-underground/lemur@2a8cb088ea40ead926672bc3228f425d8f0c2afd, file qwen3.rs). Write an equivalent Python function for the first function shown, with a docstring and one example call, and say in one sentence what it is for.

```rust
/// Softmax over every expert&#x27;s score, keep the `k` best, renormalise their weights to sum to one.
pub fn route(score: &amp;mut [f32], k: usize) -&gt; Vec&lt;(usize, f32)&gt; {
    softmax(score);
    let mut idx: Vec&lt;usize&gt; = (0..score.len()).collect();
    idx.sort_by(|&amp;a, &amp;b| score[b].total_cmp(&amp;score[a]).then(a.cmp(&amp;b)));
    idx.truncate(k);
    let sum: f32 = idx.iter().map(|&amp;e| score[e]).sum();
    idx.into_iter().map(|e| (e, score[e] / sum)).collect()
}
```

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 3 (ended on the limit)</th></tr>
<tr><td>Here is the equivalent Python function for the provided Rust code, along with a docstring and an example call:<br><br>```python<br>import numpy as np<br><br>def <del>route(score:</del> np.ndarray, k: int) -&gt; list[tuple[int, float]]:<br>    &quot;&quot;&quot;<br>    Applies softmax to the input scores, selects the top `k` indices based on the scores,<br>    and renormalizes their weights to sum to 1.<br><br>    Args:<br>        <del>score</del> (np.ndarray): Array of scores for each expert.<br>        k (int): Number of top experts to select.<br><br>    Returns:<br>        <del>list[tuple[int, float]]: List</del> of <del>tuples</del> <del>containing</del> the index and normalized <del>weight<br>                                 of the top `k` experts.</del><br>    &quot;&quot;&quot;<br>    # Apply softmax<br>    exp_scores = <del>np.exp(score</del> - <del>np.max(score))</del><br>    softmax_scores = exp_scores / exp_scores.sum()<br><br>    # Get indices sorted by score <del>in</del> <del>descending</del> <del>order</del><br>    <del>idx</del> = np.argsort(-softmax_scores)# <del>Take</del> top k indices<br>    <del>top_k_idx</del> = <del>idx[:k]<br><br>    </del># <del>Renormalize</del> <del>the</del> scores <del>of</del> <del>the</del> <del>top</del> <del>k</del> <del>experts</del><br>    <del>top_k_scores</del> = <del>softmax_scores[top_k_idx]<br>    sum_top_k = top_k_scores.sum()</del><br>    normalized_scores = <del>top_k_scores</del> / <del>sum_top_k<br><br>   </del></td><td>Here is the equivalent Python function for the provided Rust code, along with a docstring and an example call:<br><br>```python<br>import numpy as np<br><br>def <ins>route(scores:</ins> np.ndarray, k: int) -&gt; list[tuple[int, float]]:<br>    &quot;&quot;&quot;<br>    Applies softmax to the input scores, selects the top `k` indices based on the scores,<br>    and renormalizes their weights to sum to 1.<br><br>    Args:<br>        <ins>scores</ins> (np.ndarray): Array of scores for each expert.<br>        k (int): Number of top experts to select.<br><br>    Returns:<br>        <ins>list</ins> of <ins>tuples:</ins> <ins>Each tuple contains</ins> the index <ins>of an expert </ins>and<ins> its</ins> normalized <ins>weight.</ins><br>    &quot;&quot;&quot;<br>    # Apply softmax<br>    exp_scores = <ins>np.exp(scores</ins> - <ins>np.max(scores))  # Numerically stable softmax</ins><br>    softmax_scores = exp_scores / exp_scores.sum()<br><br>    # Get indices sorted by score <ins>(descending),</ins> <ins>then</ins> <ins>by index (ascending)</ins><br>    <ins>indices</ins> = np.argsort(-softmax_scores)# <ins>Select</ins> top k indices<br>    <ins>top_k_indices</ins> = <ins>indices[:k]<br>    <br>    </ins># <ins>Get</ins> <ins>their softmax</ins> scores <ins>and</ins> <ins>normalize</ins> <ins>them</ins> <ins>to</ins> <ins>sum to 1</ins><br>    <ins>top_scores</ins> = <ins>softmax_scores[top_k_indices]</ins><br>    normalized_scores = <ins>top_scores</ins> / <ins>top_scores.sum()<br>    <br>    # Return list of (</ins></td></tr></table>


<img src="WARP_3/short-code.svg" alt="Token-level comparison of level 3 against STRICT for the short code prompt">


</details>

<details><summary><b>short · json</b> — first fork at token 129 · mean KL 0.003 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (323 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: list every person, place and year the passage names, as a JSON object with the keys &quot;people&quot;, &quot;places&quot; and &quot;years&quot;, each an array.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 3 (ended on EOS)</th></tr>
<tr><td>{<br>  &quot;people&quot;: [<br>    &quot;Tony Hawk&quot;,<br>    &quot;Rob Machado&quot;,<br>    &quot;Tim Curran&quot;,<br>    &quot;Bobby Martinez&quot;,<br>    &quot;Pat O&#x27;Connell&quot;,<br>    &quot;Dane Reynolds&quot;,<br>    &quot;Chris Ward&quot;,<br>    &quot;Shaun White&quot;<br>  ],<br>  &quot;places&quot;: [<br>    &quot;Southern California&quot;,<br>    &quot;Volcom&quot;,<br>    &quot;Quiksilver&quot;,<br>    &quot;No Fear&quot;,<br>    &quot;RVCA&quot;,<br>    &quot;Body Glove&quot;,<br>    &quot;Trestles&quot;,<br>    &quot;Rincon&quot;,<br>    &quot;The Wedge&quot;,<br>    &quot;Huntington Beach&quot;,<br>    &quot;Malibu&quot;,<br>    &quot;Oahu&quot;,<br>    <del>&quot;X Games&quot;,<br>    &quot;Boost Mobile Pro&quot;,<br>    &quot;U.S. Open of Surfing&quot;,<br>    </del>&quot;Transpacific Yacht Race&quot;,<br>    &quot;Los Angeles&quot;,<br>    &quot;Hawaii&quot;,<br>    &quot;San Diego Yacht Club&quot;,<br>    &quot;America&#x27;s Cup&quot;<br>  ],<br>  &quot;years&quot;: [<br>    &quot;1988&quot;,<br>    &quot;1995&quot;<br>  ]<br>}</td><td>{<br>  &quot;people&quot;: [<br>    &quot;Tony Hawk&quot;,<br>    &quot;Rob Machado&quot;,<br>    &quot;Tim Curran&quot;,<br>    &quot;Bobby Martinez&quot;,<br>    &quot;Pat O&#x27;Connell&quot;,<br>    &quot;Dane Reynolds&quot;,<br>    &quot;Chris Ward&quot;,<br>    &quot;Shaun White&quot;<br>  ],<br>  &quot;places&quot;: [<br>    &quot;Southern California&quot;,<br>    &quot;Volcom&quot;,<br>    &quot;Quiksilver&quot;,<br>    &quot;No Fear&quot;,<br>    &quot;RVCA&quot;,<br>    &quot;Body Glove&quot;,<br>    &quot;Trestles&quot;,<br>    &quot;Rincon&quot;,<br>    &quot;The Wedge&quot;,<br>    &quot;Huntington Beach&quot;,<br>    &quot;Malibu&quot;,<br>    &quot;Oahu&quot;,<br>    &quot;Transpacific Yacht Race&quot;,<br>    &quot;Los Angeles&quot;,<br>    &quot;Hawaii&quot;,<br>    &quot;San Diego Yacht Club&quot;,<br>    &quot;America&#x27;s Cup&quot;<br>  ],<br>  &quot;years&quot;: [<br>    &quot;1988&quot;,<br>    &quot;1995&quot;<br>  ]<br>}</td></tr></table>


<img src="WARP_3/short-json.svg" alt="Token-level comparison of level 3 against STRICT for the short json prompt">


</details>

<details><summary><b>short · explain</b> — first fork at token 30 · mean KL 0.020 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (308 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: explain the main point of the passage to a twelve-year-old, in one paragraph.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 3 (ended on EOS)</th></tr>
<tr><td>The main point of the passage is that Southern California is a big place for people who love extreme sports like surfing, skateboarding, and snowboarding. <del>There</del> <del>are</del> lots of famous athletes <del>who </del>live<del> there,</del> and <del>it&#x27;s</del> also <del>home</del> <del>to</del> <del>some</del> <del>of</del> <del>the</del> <del>best</del> <del>places</del> <del>to surf</del> and <del>do</del> <del>other exciting sports. Plus,</del> Southern California is <del>important for yachting too, with big races and events happening there. It&#x27;s </del>like a <del>special</del> <del>place</del> <del>where</del> <del>lots</del> <del>of</del> <del>cool</del> <del>sports happen</del> and <del>where many famous athletes come from.</del></td><td>The main point of the passage is that Southern California is a big place for people who love extreme sports like surfing, skateboarding, and snowboarding. <ins>It&#x27;s</ins> <ins>where</ins> lots of famous athletes live and <ins>where big events happen. It&#x27;s</ins> also <ins>a</ins> <ins>special</ins> <ins>place</ins> <ins>for</ins> <ins>yachting,</ins> <ins>with</ins> <ins>important</ins> <ins>races</ins> and <ins>events.</ins> <ins>So,</ins> Southern California is like a <ins>big</ins> <ins>playground</ins> <ins>for</ins> <ins>people</ins> <ins>who</ins> <ins>love</ins> <ins>adventure</ins> and <ins>sports.</ins></td></tr></table>


<img src="WARP_3/short-explain.svg" alt="Token-level comparison of level 3 against STRICT for the short explain prompt">


</details>


## Still to come

These prompts are in the set but not yet captured at this level:

- medium: `medium-fact`, `medium-arith`, `medium-json`, `medium-explain`, `medium-code`
- long: `long-needle`, `long-summarise`, `long-answer`, `long-records`, `long-review`
- very long: `very_long-needle`, `very_long-summarise`, `very_long-answer`, `very_long-records`, `very_long-review`

