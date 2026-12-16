# WARP level 1 (`int8`) — beta: n04 loops (a repeating ending from token 433) at build `4bc2834`; it ships as beta until a fix lands

Qwen3-30B-A3B on an RTX 3090 · lemur `ea8b2443dafd68082957537ab3a687376087e69a` · sidecar sha256 `8a49baa47ded…` · greedy, 256 response tokens, the chat template as a user sees it · STRICT is the reference. Generated from the capture records; regenerated, never edited.

**15 of 25 prompts so far: tiny, short and medium. Long and very long are still to come.** This page is rebuilt as each tier lands.

## The science — level 1 (`int8`)

Level 1 lets the graphics card multiply in whole numbers. Every matrix the card multiplies during
the prompt is rounded to 8-bit integers, one scale per weight row and one per token, and summed
exactly in 32-bit integers; attention on the 30B moves to the card's half-precision multiplier; and
a handful of quick functions replace exact ones where the difference is in the last digit. The
weights were already 8-bit (Q8_0), but level 1 re-rounds each weight row to a single scale and each
token's activations to a single scale. Measured on the first layer, the activations carry about
seven-eighths of the added error and the weight re-rounding about an eighth. Expect most
short answers to be word for word the same as STRICT, and long ones to part company late.

**G06 · int8 prompt matrices on the card** — *data-lossy*

```math
q^x_{j} = \operatorname{round}\!\left(\frac{x_{j}}{s^x_j}\right) \in [-127, 127], \qquad
s^x_j = \frac{\max |x_j|}{127}, \qquad
y_{ij} = s^w_i\, s^x_j \sum_{k} q^w_{ik}\, q^x_{jk} \quad (\text{int32 over } K)
```

Bound: about 2% rms on the rows with outliers, four times the Q8_0 weight floor of 0.5%. Experts
that arrive by copy are rounded the same way on the card. The CPU's experts take the same rounding
per block on AVX-VNNI (G04's level-1 form). [gearbox · G06][g06]

**G14 · f16 tensor-core attention for the 30B** — *data-lossy*

```math
\operatorname{Attn}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d}}\right)V,
\qquad QK^{\top},\ PV \text{ in f16 products with f32 sums}
```

Bound: 3.0 × 10⁻⁴ worst against exact on the 30B's heads, under a 4 × 10⁻⁴ bound. STRICT keeps f32
for the 30B because f16 changed its text on 10 of 31 prompts. [gearbox · G14][g14]

**G20 · rounding-class shortcuts** — *algorithmically lossy*

```math
y_{n+1} = y_n\left(\tfrac{3}{2} - \tfrac{x}{2}\,y_n^2\right) \to \tfrac{1}{\sqrt{x}}, \qquad
\operatorname{fma}(a,b,c) = \operatorname{fl}(ab + c), \qquad
e^{x} = 2^{n} e^{r},\ n = \operatorname{round}(x/\ln 2),\ e^{r} \approx \sum_{i=0}^{5} c_i r^i
```

Bound: each at most 2.4 × 10⁻⁴ relative; the CPU softmax lands within 2 × 10⁻⁶ of STRICT's weights,
and the card's `rsqrtf`, `__expf` and `__fdividef` move no value more than 2 × 10⁻⁶ relative.
[gearbox · G20][g20]

The router (G12) is not a level-1 change: its card form is exact and runs in STRICT.

**Rail floor:** agreement ≥ 97%, perplexity ≤ +0.5%, exact answers ≥ 39 of 40, needles 10 of 10,
zero degenerate outputs. [gearbox · level 1][level]

[g06]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[g14]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[g20]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[level]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#level-1--int8-built-for-the-dense-card-prompt-the-bare-switch

## Speed

![WARP level 1 against STRICT and the rivals](WARP_1-speed.svg)

At 240 and 1,064 prompt tokens level 1 decodes 103.3 and 91.1 tok/s against STRICT's 104.6 and 98.6, and reaches its first token sooner, 1.97 against 2.06 s and 2.24 against 2.42 s. The 1,064 row was timed on lemur `f745ad0`, after a fix that keeps the expert cache swapping once the card is full (it read 82.6 tok/s on `8d10745`); the other rows on `8d10745`. Levels 1 to 3 still trail STRICT by about 8% at 1,064 tokens, and work on that is in progress. At 121,700 tokens its first token comes 139.5 s after ready against STRICT's 240.1 s, and it decodes 28.1 against 29.0 tok/s. At long context a warp level buys the first token, not decode. At 65k tokens it ran out of GPU memory in this hold; [Known issues](../../README.md#two-modes-strict-and-warp_speed) gives the workaround.

## Sense rail

`AGREE 99.09% (teacher-forced) · PPL -0.883% ± 0.224% SE over 17841 tokens, judged at 1.645 SE: -0.513% (bar +0.75%) · EXACT 40 of 40 (lost 0; STRICT right on 40) · needles 10 of 10 · DEGENERATE 2 of 65 · FAIL (failed: degenerate)`

The rail ran at lemur `4bc2834`, not at the build these examples were captured with.

The line above is the rail's own line, verbatim. The line says FAIL because the rail counts 2 degenerates. race prompt_of(20) is excused by hand, as at 99b0737: a correct, fluent answer listing 20 days, forking at token 24, whose repeated 4-gram ' the lemur reads' (x4) is the prompt's own phrase; the 4-gram rule is unchanged. n04 is not excused: in a 512-token rerun level 1 answers BADGER-5530 (right) and then repeats the answer line to the limit, a repeating ending from token 433 (period 10, 7 repeats; the rail's check stopped at 256 tokens, before it began). Under the user's ruling (d3842ef) a loop is no longer cleared by STRICT writing the same loop on the level's branch, so the level ships as beta, named with the loop (rail.loops). As a fact, not an excuse: STRICT, forced onto level 1's text, picks level 1's token at every position from 413 to 511.

The rail's placement: lemur's own placement, --experts-file none ("fitted 48 of 48 layers + 21 GiB experts … — no placement file" on 245 calls, and + 20 GiB on the 4 with 6,075 to 7,576 positions of context; no placement file on 249 of 249); the level reads its prompt at lemur's default chunk, STRICT at --prompt-chunk 16.

It replaces an earlier verdict, at build `25c758d`: `AGREE 99.16% (teacher-forced) · PPL -0.874% ± 0.225% SE over 17841 tokens, judged at 1.645 SE: -0.504% (bar +0.75%) · EXACT 40 of 40 (lost 0; STRICT right on 40) · needles 10 of 10 · DEGENERATE 2 of 65 · FAIL (failed: degenerate)`

It replaces an earlier verdict, at build `19cc8dc`: `AGREE 99.09% (teacher-forced) · PPL -0.883% ± 0.224% SE over 17841 tokens, judged at 1.645 SE: -0.513% (bar +0.75%) · EXACT 40 of 40 (lost 0; STRICT right on 40) · needles 10 of 10 · DEGENERATE 2 of 65 · FAIL (failed: degenerate)`

## What it switches on

lemur's banner from a later build than these examples, verbatim:

- lemur: --warp-speed is on, level 1: cheaper arithmetic (on the card, the prompt multiplies int8 per row and per token, and prompt and decode take the card&#x27;s fast exp, reciprocal root and divide in the norms, swiglu and attention), and the text can differ from the default&#x27;s

## Over these examples

| measure | value |
|---|---|
| examples | 15, 0 refused |
| teacher-forced top-1 agreement | 98.7% of 1,912 tokens |
| KL(STRICT‖level) a token, nats | mean 0.0082 · median 0.0000 · p95 0.0319 |
| free-running text identical to STRICT's | 7 of 15 |
| first fork, where they fork | median token 29.5 · earliest 27 · latest 83 |
| token-edit similarity to STRICT | mean 0.848 |
| length against STRICT | mean 0.97× |
| ended on EOS | 11 of 15 (STRICT: 11 of 15) |

A fork at token *k* means the first *k* tokens of the two free-running texts were the same.

## Examples

<details><summary><b>tiny · fact</b> — first fork at token 27 · mean KL 0.013 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (34 tokens, the chat template included):

<pre>What is the chemical symbol for the element tungsten? Answer with the symbol and one sentence.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 1 (ended on EOS)</th></tr>
<tr><td>The chemical symbol for the element tungsten is **W**. Tungsten is a metallic element known for its high melting point and <del>used in applications like light bulb filaments and alloys.</del></td><td>The chemical symbol for the element tungsten is **W**. Tungsten is a metallic element known for its high melting point and <ins>strength.</ins></td></tr></table>


<img src="WARP_1/tiny-fact.svg" alt="Token-level comparison of level 1 against STRICT for the tiny fact prompt">


</details>

<details><summary><b>tiny · arith</b> — first fork at token 83 · mean KL 0.002 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (73 tokens, the chat template included):

<pre>A train leaves at 09:40 and covers 237 km at 79 km/h. It waits 25 minutes, then returns the same 237 km at 90 km/h. At what time is it back? Show each step.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 1 (ended on the limit)</th></tr>
<tr><td>Let&#x27;s break this down step by step to find out **when the train is back**.<br><br>---<br><br>### **Step 1: Time taken to go 237 km at 79 km/h**<br><br>We use the formula:<br><br>$$<br>\text{Time} = \frac{\text{Distance}}{\text{Speed}}<br>$$<br><br>$$<br>\text{Time} = <del>\frac{237 \text{ km}}{79 \text{ km/h}}</del> = 3 \text{ hours}<br>$$<br><br>So, the train takes **3 hours** to travel the 237 km.<br><br>---<br><br>### **Step 2: Departure time and arrival time at destination**<br><br>- **Departure time**: 09:40<br>- **Travel time**: 3 hours<br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train **arrives at the destination at 12:40**.<br><br>---<br><br>### **Step 3: Waiting time**<br><br>The train **waits 25 minutes** at the destination.<br><br>$$<br>12:40 + 0:25 = 13:05<br>$$<br><br>So,</td><td>Let&#x27;s break this down step by step to find out **when the train is back**.<br><br>---<br><br>### **Step 1: Time taken to go 237 km at 79 km/h**<br><br>We use the formula:<br><br>$$<br>\text{Time} = \frac{\text{Distance}}{\text{Speed}}<br>$$<br><br>$$<br>\text{Time} = <ins>\frac{237}{79}</ins> = 3 \text{ hours}<br>$$<br><br>So, the train takes **3 hours** to travel the 237 km.<br><br>---<br><br>### **Step 2: Departure time and arrival time at destination**<br><br>- **Departure time**: 09:40<br>- **Travel time**: 3 hours<br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train **arrives at the destination at 12:40**.<br><br>---<br><br>### **Step 3: Waiting time**<br><br>The train **waits 25 minutes** at the destination.<br><br>$$<br>12:40 + 0:25 = 13:05<br>$$<br><br>So,<ins> the train **starts the return journey at 1</ins></td></tr></table>


<img src="WARP_1/tiny-arith.svg" alt="Token-level comparison of level 1 against STRICT for the tiny arith prompt">


</details>

<details><summary><b>tiny · code</b> — identical to STRICT · mean KL 0.002 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (41 tokens, the chat template included):

<pre>Write a Python function fib(n) that returns the n-th Fibonacci number iteratively, with a docstring and two example calls.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 1 (ended on the limit)</th></tr>
<tr><td>Here&#x27;s a Python function `fib(n)` that calculates the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    Calculate the n-th Fibonacci number iteratively.<br><br>    The Fibonacci sequence is defined as:<br>    fib(0) = 0<br>    fib(1) = 1<br>    fib(n) = fib(n-1) + fib(n-2) for n &gt;= 2<br><br>    Parameters:<br>    n (int): The position in the Fibonacci sequence (0-based index).<br><br>    Returns:<br>    int: The n-th Fibonacci number.<br><br>    Examples:<br>    &gt;&gt;&gt; fib(0)<br>    0<br>    &gt;&gt;&gt; fib(10)<br>    55<br>    &quot;&quot;&quot;<br>    if n == 0:<br>        return 0<br>    elif n == 1:<br>        return 1<br><br>    a, b = 0, 1<br>    for _ in range(2, n + 1):<br>        a, b = b, a + b<br>    return b<br><br># Example calls<br>print(fib(0))   # Output: 0<br>print(fib(10))  # Output: 55<br>```<br><br>### Explanation:<br>- The</td><td>Here&#x27;s a Python function `fib(n)` that calculates the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    Calculate the n-th Fibonacci number iteratively.<br><br>    The Fibonacci sequence is defined as:<br>    fib(0) = 0<br>    fib(1) = 1<br>    fib(n) = fib(n-1) + fib(n-2) for n &gt;= 2<br><br>    Parameters:<br>    n (int): The position in the Fibonacci sequence (0-based index).<br><br>    Returns:<br>    int: The n-th Fibonacci number.<br><br>    Examples:<br>    &gt;&gt;&gt; fib(0)<br>    0<br>    &gt;&gt;&gt; fib(10)<br>    55<br>    &quot;&quot;&quot;<br>    if n == 0:<br>        return 0<br>    elif n == 1:<br>        return 1<br><br>    a, b = 0, 1<br>    for _ in range(2, n + 1):<br>        a, b = b, a + b<br>    return b<br><br># Example calls<br>print(fib(0))   # Output: 0<br>print(fib(10))  # Output: 55<br>```<br><br>### Explanation:<br>- The</td></tr></table>


<img src="WARP_1/tiny-code.svg" alt="Token-level comparison of level 1 against STRICT for the tiny code prompt">


</details>

<details><summary><b>tiny · json</b> — identical to STRICT · mean KL 0.000 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (52 tokens, the chat template included):

<pre>Extract the name, age and city from this sentence as a JSON object with the keys name, age and city: &quot;Maria Lopez, 34, moved to Valencia last spring.&quot;

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 1 (ended on EOS)</th></tr>
<tr><td>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td><td>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td></tr></table>


<img src="WARP_1/tiny-json.svg" alt="Token-level comparison of level 1 against STRICT for the tiny json prompt">


</details>

<details><summary><b>tiny · explain</b> — identical to STRICT · mean KL 0.000 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (27 tokens, the chat template included):

<pre>In one paragraph, explain why the daytime sky looks blue.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 1 (ended on EOS)</th></tr>
<tr><td>The daytime sky appears blue due to a phenomenon called Rayleigh scattering, in which shorter wavelengths of light (such as blue and violet) are scattered more efficiently by the molecules and small particles in Earth&#x27;s atmosphere than longer wavelengths like red or yellow. Although violet light is scattered even more than blue, our eyes are more sensitive to blue light, and the sun emits more blue light than violet, which is why the sky appears predominantly blue during the day.</td><td>The daytime sky appears blue due to a phenomenon called Rayleigh scattering, in which shorter wavelengths of light (such as blue and violet) are scattered more efficiently by the molecules and small particles in Earth&#x27;s atmosphere than longer wavelengths like red or yellow. Although violet light is scattered even more than blue, our eyes are more sensitive to blue light, and the sun emits more blue light than violet, which is why the sky appears predominantly blue during the day.</td></tr></table>


<img src="WARP_1/tiny-explain.svg" alt="Token-level comparison of level 1 against STRICT for the tiny explain prompt">


</details>

<details><summary><b>short · fact</b> — identical to STRICT · mean KL 0.024 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (304 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: Other than surf, what other culture is southern California home to?

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 1 (ended on EOS)</th></tr>
<tr><td>Southern California is also home to a large home grown skateboard culture.</td><td>Southern California is also home to a large home grown skateboard culture.</td></tr></table>


<img src="WARP_1/short-fact.svg" alt="Token-level comparison of level 1 against STRICT for the short fact prompt">


</details>

<details><summary><b>short · arith</b> — identical to STRICT · mean KL 0.024 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (313 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: using only the years the passage mentions, how many years separate the earliest from the latest? Show the subtraction.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 1 (ended on EOS)</th></tr>
<tr><td>The passage mentions the years 1988 and 1995.<br><br>To find the number of years that separate the earliest from the latest:<br><br>1995 - 1988 = 7 years</td><td>The passage mentions the years 1988 and 1995.<br><br>To find the number of years that separate the earliest from the latest:<br><br>1995 - 1988 = 7 years</td></tr></table>


<img src="WARP_1/short-arith.svg" alt="Token-level comparison of level 1 against STRICT for the short arith prompt">


</details>

<details><summary><b>short · code</b> — first fork at token 32 · mean KL 0.008 nats · ran to the limit</summary>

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


<table><tr><th>STRICT (ended on the limit)</th><th>level 1 (ended on the limit)</th></tr>
<tr><td>Here is the equivalent Python function for the provided Rust code, along with a docstring and an example call:<br><br>```python<br>import numpy as np<br><br>def <del>route(score:</del> np.ndarray, k: int) -&gt; list[tuple[int, float]]:<br>    &quot;&quot;&quot;<br>    Applies softmax to the input scores, selects the top `k` indices based on the scores,<br>    and renormalizes their weights to sum to 1.<br><br>    Args:<br>        <del>score</del> (np.ndarray): Array of scores for each expert.<br>        k (int): Number of top experts to select.<br><br>    Returns:<br>        <del>list[tuple[int, float]]: List</del> of <del>tuples</del> <del>containing</del> <del>the</del> index and normalized <del>weight<br>                                 of the top `k` experts.</del><br>    &quot;&quot;&quot;<br>    # Apply softmax<br>    exp_scores = <del>np.exp(score</del> - <del>np.max(score))</del><br>    softmax_scores = exp_scores / exp_scores.sum()<br><br>    # Get indices sorted by score in descending order<br>    <del>idx</del> = np.argsort(-softmax_scores)<br><br>    # <del>Take</del> top k indices<br>    <del>top_k_idx</del> = <del>idx[:k]</del><br><br>    # Renormalize the scores of <del>the</del> <del>top</del> <del>k</del> <del>experts<br>    top_k_scores = softmax_scores[top_k_idx]<br>    sum_top_k = top_k_scores.sum()<br>    normalized_scores = top_k_scores / sum_top_k<br><br>   </del></td><td>Here is the equivalent Python function for the provided Rust code, along with a docstring and an example call:<br><br>```python<br>import numpy as np<br><br>def <ins>route(scores:</ins> np.ndarray, k: int) -&gt; list[tuple[int, float]]:<br>    &quot;&quot;&quot;<br>    Applies softmax to the input scores, selects the top `k` indices based on the scores,<br>    and renormalizes their weights to sum to 1.<br><br>    Args:<br>        <ins>scores</ins> (np.ndarray): Array of scores for each expert.<br>        k (int): Number of top experts to select.<br><br>    Returns:<br>        <ins>list</ins> of <ins>tuples:</ins> <ins>Each</ins> <ins>tuple contains an</ins> index and <ins>the corresponding </ins>normalized <ins>weight.</ins><br>    &quot;&quot;&quot;<br>    # Apply softmax<br>    exp_scores = <ins>np.exp(scores</ins> - <ins>np.max(scores))  # Numerically stable softmax</ins><br>    softmax_scores = exp_scores / exp_scores.sum()<br><br>    # Get indices sorted by score in descending order<br>    <ins>indices</ins> = np.argsort(-softmax_scores)<br><br>    # <ins>Select</ins> top k indices<br>    <ins>top_k_indices</ins> = <ins>indices[:k]</ins><br><br>    # Renormalize the <ins>selected </ins>scores<ins><br>    top_scores = softmax_scores[top_k_indices]<br>    sum_top = top_scores.sum()<br>    normalized_weights = top_scores / sum_top<br><br>    # Return list</ins> of <ins>(index,</ins> <ins>weight)</ins> <ins>pairs<br>    return</ins> <ins>list</ins></td></tr></table>


<img src="WARP_1/short-code.svg" alt="Token-level comparison of level 1 against STRICT for the short code prompt">


</details>

<details><summary><b>short · json</b> — identical to STRICT · mean KL 0.003 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (323 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: list every person, place and year the passage names, as a JSON object with the keys &quot;people&quot;, &quot;places&quot; and &quot;years&quot;, each an array.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 1 (ended on EOS)</th></tr>
<tr><td>{<br>  &quot;people&quot;: [<br>    &quot;Tony Hawk&quot;,<br>    &quot;Rob Machado&quot;,<br>    &quot;Tim Curran&quot;,<br>    &quot;Bobby Martinez&quot;,<br>    &quot;Pat O&#x27;Connell&quot;,<br>    &quot;Dane Reynolds&quot;,<br>    &quot;Chris Ward&quot;,<br>    &quot;Shaun White&quot;<br>  ],<br>  &quot;places&quot;: [<br>    &quot;Southern California&quot;,<br>    &quot;Volcom&quot;,<br>    &quot;Quiksilver&quot;,<br>    &quot;No Fear&quot;,<br>    &quot;RVCA&quot;,<br>    &quot;Body Glove&quot;,<br>    &quot;Trestles&quot;,<br>    &quot;Rincon&quot;,<br>    &quot;The Wedge&quot;,<br>    &quot;Huntington Beach&quot;,<br>    &quot;Malibu&quot;,<br>    &quot;Oahu&quot;,<br>    &quot;X Games&quot;,<br>    &quot;Boost Mobile Pro&quot;,<br>    &quot;U.S. Open of Surfing&quot;,<br>    &quot;Transpacific Yacht Race&quot;,<br>    &quot;Los Angeles&quot;,<br>    &quot;Hawaii&quot;,<br>    &quot;San Diego Yacht Club&quot;,<br>    &quot;America&#x27;s Cup&quot;<br>  ],<br>  &quot;years&quot;: [<br>    &quot;1988&quot;,<br>    &quot;1995&quot;<br>  ]<br>}</td><td>{<br>  &quot;people&quot;: [<br>    &quot;Tony Hawk&quot;,<br>    &quot;Rob Machado&quot;,<br>    &quot;Tim Curran&quot;,<br>    &quot;Bobby Martinez&quot;,<br>    &quot;Pat O&#x27;Connell&quot;,<br>    &quot;Dane Reynolds&quot;,<br>    &quot;Chris Ward&quot;,<br>    &quot;Shaun White&quot;<br>  ],<br>  &quot;places&quot;: [<br>    &quot;Southern California&quot;,<br>    &quot;Volcom&quot;,<br>    &quot;Quiksilver&quot;,<br>    &quot;No Fear&quot;,<br>    &quot;RVCA&quot;,<br>    &quot;Body Glove&quot;,<br>    &quot;Trestles&quot;,<br>    &quot;Rincon&quot;,<br>    &quot;The Wedge&quot;,<br>    &quot;Huntington Beach&quot;,<br>    &quot;Malibu&quot;,<br>    &quot;Oahu&quot;,<br>    &quot;X Games&quot;,<br>    &quot;Boost Mobile Pro&quot;,<br>    &quot;U.S. Open of Surfing&quot;,<br>    &quot;Transpacific Yacht Race&quot;,<br>    &quot;Los Angeles&quot;,<br>    &quot;Hawaii&quot;,<br>    &quot;San Diego Yacht Club&quot;,<br>    &quot;America&#x27;s Cup&quot;<br>  ],<br>  &quot;years&quot;: [<br>    &quot;1988&quot;,<br>    &quot;1995&quot;<br>  ]<br>}</td></tr></table>


<img src="WARP_1/short-json.svg" alt="Token-level comparison of level 1 against STRICT for the short json prompt">


</details>

<details><summary><b>short · explain</b> — first fork at token 30 · mean KL 0.015 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (308 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: explain the main point of the passage to a twelve-year-old, in one paragraph.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 1 (ended on EOS)</th></tr>
<tr><td>The main point of the passage is that Southern California is a big place for people who love extreme sports like surfing, skateboarding, and snowboarding. <del>There</del> <del>are</del> <del>lots</del> of famous athletes <del>who </del>live<del> there,</del> and <del>it&#x27;s</del> also <del>home</del> <del>to</del> <del>some</del> <del>of</del> <del>the</del> <del>best</del> <del>places</del> <del>to surf</del> and <del>do</del> <del>other exciting sports. Plus,</del> Southern California is <del>important for yachting too, with big races and events happening there. It&#x27;s </del>like a <del>special</del> <del>place</del> <del>where</del> <del>lots</del> <del>of</del> <del>cool</del> <del>sports happen</del> and <del>where many famous athletes come from.</del></td><td>The main point of the passage is that Southern California is a big place for people who love extreme sports like surfing, skateboarding, and snowboarding. <ins>It&#x27;s</ins> <ins>where</ins> <ins>a lot</ins> of famous athletes live and <ins>where big events happen. It&#x27;s</ins> also <ins>a</ins> <ins>special</ins> <ins>place</ins> <ins>for</ins> <ins>yachting,</ins> <ins>with</ins> <ins>important</ins> <ins>races</ins> and <ins>events.</ins> <ins>So,</ins> Southern California is like a <ins>big</ins> <ins>playground</ins> <ins>for</ins> <ins>people</ins> <ins>who</ins> <ins>love</ins> <ins>adventure</ins> and <ins>sports.</ins></td></tr></table>


<img src="WARP_1/short-explain.svg" alt="Token-level comparison of level 1 against STRICT for the short explain prompt">


</details>

<details><summary><b>medium · fact</b> — identical to STRICT · mean KL 0.003 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Victoria_(Australia)&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (1,133 tokens, the chat template included): the first and last 225 words.

<pre>Read the passage, then answer.

Passage (Victoria_(Australia), from Wikipedia):
The economy of Victoria is highly diversified: service sectors including financial and property services, health, education, wholesale, retail, hospitality and manufacturing constitute the majority of employment. Victoria&#x27;s total gross state product (GSP) is ranked second in Australia, although Victoria is ranked fourth in terms of GSP per capita because of its limited mining activity. Culturally, Melbourne is home to a number of museums, art galleries and theatres and is also described as the &quot;sporting capital of Australia&quot;. The Melbourne Cricket Ground is the largest stadium in Australia, and the host of the 1956 Summer Olympics and the 2006 Commonwealth Games. The ground is also considered the &quot;spiritual home&quot; of Australian cricket and Australian rules football, and hosts the grand final of the Australian Football League (AFL) each year, usually drawing crowds of over 95,000 people. Victoria includes eight public universities, with the oldest, the University of Melbourne, having been founded in 1853.

Immigrants arrived from all over the world to search for gold, especially from Ireland and China. Many Chinese miners worked in Victoria, and their legacy is particularly strong in Bendigo and its environs. Although there was some racism directed at them, there was not the level of anti-Chinese violence that was seen at the Lambing Flat riots in New South Wales. However, there was

[…]

is Australia&#x27;s second-largest city. Geographically the smallest state on the Australian mainland, Victoria is bordered by Bass Strait and Tasmania to the south,[note 1] New South Wales to the north, the Tasman Sea to the east, and South Australia to the west.

Prior to European settlement, the area now constituting Victoria was inhabited by a large number of Aboriginal peoples, collectively known as the Koori. With Great Britain having claimed the entire Australian continent east of the 135th meridian east in 1788, Victoria was included in the wider colony of New South Wales. The first settlement in the area occurred in 1803 at Sullivan Bay, and much of what is now Victoria was included in the Port Phillip District in 1836, an administrative division of New South Wales. Victoria was officially created a separate colony in 1851, and achieved self-government in 1855. The Victorian gold rush in the 1850s and 1860s significantly increased both the population and wealth of the colony, and by the Federation of Australia in 1901, Melbourne had become the largest city and leading financial centre in Australasia. Melbourne also served as capital of Australia until the construction of Canberra in 1927, with the Federal Parliament meeting in Melbourne&#x27;s Parliament House and all principal offices of the federal government being based in Melbourne.

Question: What kind of economy does Victoria have?

/no_think</pre>

<details><summary>the full prompt</summary>

<pre>Read the passage, then answer.

Passage (Victoria_(Australia), from Wikipedia):
The economy of Victoria is highly diversified: service sectors including financial and property services, health, education, wholesale, retail, hospitality and manufacturing constitute the majority of employment. Victoria&#x27;s total gross state product (GSP) is ranked second in Australia, although Victoria is ranked fourth in terms of GSP per capita because of its limited mining activity. Culturally, Melbourne is home to a number of museums, art galleries and theatres and is also described as the &quot;sporting capital of Australia&quot;. The Melbourne Cricket Ground is the largest stadium in Australia, and the host of the 1956 Summer Olympics and the 2006 Commonwealth Games. The ground is also considered the &quot;spiritual home&quot; of Australian cricket and Australian rules football, and hosts the grand final of the Australian Football League (AFL) each year, usually drawing crowds of over 95,000 people. Victoria includes eight public universities, with the oldest, the University of Melbourne, having been founded in 1853.

Immigrants arrived from all over the world to search for gold, especially from Ireland and China. Many Chinese miners worked in Victoria, and their legacy is particularly strong in Bendigo and its environs. Although there was some racism directed at them, there was not the level of anti-Chinese violence that was seen at the Lambing Flat riots in New South Wales. However, there was a riot at Buckland Valley near Bright in 1857. Conditions on the gold fields were cramped and unsanitary; an outbreak of typhoid at Buckland Valley in 1854 killed over 1,000 miners.

In November 2006, the Victorian Legislative Council elections were held under a new multi-member proportional representation system. The State of Victoria was divided into eight electorates with each electorate represented by five representatives elected by Single Transferable Vote. The total number of upper house members was reduced from 44 to 40 and their term of office is now the same as the lower house members—four years. Elections for the Victorian Parliament are now fixed and occur in November every four years. Prior to the 2006 election, the Legislative Council consisted of 44 members elected to eight-year terms from 22 two-member electorates.

The centre-left Australian Labor Party (ALP), the centre-right Liberal Party of Australia, the rural-based National Party of Australia, and the environmentalist Australian Greens are Victoria&#x27;s main political parties. Traditionally, Labor is strongest in Melbourne&#x27;s working class western and northern suburbs, and the regional cities of Ballarat, Bendigo and Geelong. The Liberals&#x27; main support lies in Melbourne&#x27;s more affluent eastern and outer suburbs, and some rural and regional centres. The Nationals are strongest in Victoria&#x27;s North Western and Eastern rural regional areas. The Greens, who won their first lower house seats in 2014, are strongest in inner Melbourne.

About 61.1% of Victorians describe themselves as Christian. Roman Catholics form the single largest religious group in the state with 26.7% of the Victorian population, followed by Anglicans and members of the Uniting Church. Buddhism is the state&#x27;s largest non-Christian religion, with 168,637 members as of the most recent census. Victoria is also home of 152,775 Muslims and 45,150 Jews. Hinduism is the fastest growing religion. Around 20% of Victorians claim no religion. Amongst those who declare a religious affiliation, church attendance is low.

Victoria (abbreviated as Vic) is a state in the south-east of Australia. Victoria is Australia&#x27;s most densely populated state and its second-most populous state overall. Most of its population is concentrated in the area surrounding Port Phillip Bay, which includes the metropolitan area of its capital and largest city, Melbourne, which is Australia&#x27;s second-largest city. Geographically the smallest state on the Australian mainland, Victoria is bordered by Bass Strait and Tasmania to the south,[note 1] New South Wales to the north, the Tasman Sea to the east, and South Australia to the west.

Prior to European settlement, the area now constituting Victoria was inhabited by a large number of Aboriginal peoples, collectively known as the Koori. With Great Britain having claimed the entire Australian continent east of the 135th meridian east in 1788, Victoria was included in the wider colony of New South Wales. The first settlement in the area occurred in 1803 at Sullivan Bay, and much of what is now Victoria was included in the Port Phillip District in 1836, an administrative division of New South Wales. Victoria was officially created a separate colony in 1851, and achieved self-government in 1855. The Victorian gold rush in the 1850s and 1860s significantly increased both the population and wealth of the colony, and by the Federation of Australia in 1901, Melbourne had become the largest city and leading financial centre in Australasia. Melbourne also served as capital of Australia until the construction of Canberra in 1927, with the Federal Parliament meeting in Melbourne&#x27;s Parliament House and all principal offices of the federal government being based in Melbourne.

Question: What kind of economy does Victoria have?

/no_think</pre>

</details>


<table><tr><th>STRICT (ended on EOS)</th><th>level 1 (ended on EOS)</th></tr>
<tr><td>Victoria has a highly diversified economy. The service sectors, including financial and property services, health, education, wholesale, retail, and hospitality, along with manufacturing, constitute the majority of employment.</td><td>Victoria has a highly diversified economy. The service sectors, including financial and property services, health, education, wholesale, retail, and hospitality, along with manufacturing, constitute the majority of employment.</td></tr></table>


<img src="WARP_1/medium-fact.svg" alt="Token-level comparison of level 1 against STRICT for the medium fact prompt">


</details>

<details><summary><b>medium · arith</b> — first fork at token 40 · mean KL 0.010 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Victoria_(Australia)&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (1,147 tokens, the chat template included): the first and last 225 words.

<pre>Read the passage, then answer.

Passage (Victoria_(Australia), from Wikipedia):
The economy of Victoria is highly diversified: service sectors including financial and property services, health, education, wholesale, retail, hospitality and manufacturing constitute the majority of employment. Victoria&#x27;s total gross state product (GSP) is ranked second in Australia, although Victoria is ranked fourth in terms of GSP per capita because of its limited mining activity. Culturally, Melbourne is home to a number of museums, art galleries and theatres and is also described as the &quot;sporting capital of Australia&quot;. The Melbourne Cricket Ground is the largest stadium in Australia, and the host of the 1956 Summer Olympics and the 2006 Commonwealth Games. The ground is also considered the &quot;spiritual home&quot; of Australian cricket and Australian rules football, and hosts the grand final of the Australian Football League (AFL) each year, usually drawing crowds of over 95,000 people. Victoria includes eight public universities, with the oldest, the University of Melbourne, having been founded in 1853.

Immigrants arrived from all over the world to search for gold, especially from Ireland and China. Many Chinese miners worked in Victoria, and their legacy is particularly strong in Bendigo and its environs. Although there was some racism directed at them, there was not the level of anti-Chinese violence that was seen at the Lambing Flat riots in New South Wales. However, there was

[…]

Victoria is bordered by Bass Strait and Tasmania to the south,[note 1] New South Wales to the north, the Tasman Sea to the east, and South Australia to the west.

Prior to European settlement, the area now constituting Victoria was inhabited by a large number of Aboriginal peoples, collectively known as the Koori. With Great Britain having claimed the entire Australian continent east of the 135th meridian east in 1788, Victoria was included in the wider colony of New South Wales. The first settlement in the area occurred in 1803 at Sullivan Bay, and much of what is now Victoria was included in the Port Phillip District in 1836, an administrative division of New South Wales. Victoria was officially created a separate colony in 1851, and achieved self-government in 1855. The Victorian gold rush in the 1850s and 1860s significantly increased both the population and wealth of the colony, and by the Federation of Australia in 1901, Melbourne had become the largest city and leading financial centre in Australasia. Melbourne also served as capital of Australia until the construction of Canberra in 1927, with the Federal Parliament meeting in Melbourne&#x27;s Parliament House and all principal offices of the federal government being based in Melbourne.

Question: using only the years the passage mentions, how many years separate the earliest from the latest? Show the subtraction.

/no_think</pre>

<details><summary>the full prompt</summary>

<pre>Read the passage, then answer.

Passage (Victoria_(Australia), from Wikipedia):
The economy of Victoria is highly diversified: service sectors including financial and property services, health, education, wholesale, retail, hospitality and manufacturing constitute the majority of employment. Victoria&#x27;s total gross state product (GSP) is ranked second in Australia, although Victoria is ranked fourth in terms of GSP per capita because of its limited mining activity. Culturally, Melbourne is home to a number of museums, art galleries and theatres and is also described as the &quot;sporting capital of Australia&quot;. The Melbourne Cricket Ground is the largest stadium in Australia, and the host of the 1956 Summer Olympics and the 2006 Commonwealth Games. The ground is also considered the &quot;spiritual home&quot; of Australian cricket and Australian rules football, and hosts the grand final of the Australian Football League (AFL) each year, usually drawing crowds of over 95,000 people. Victoria includes eight public universities, with the oldest, the University of Melbourne, having been founded in 1853.

Immigrants arrived from all over the world to search for gold, especially from Ireland and China. Many Chinese miners worked in Victoria, and their legacy is particularly strong in Bendigo and its environs. Although there was some racism directed at them, there was not the level of anti-Chinese violence that was seen at the Lambing Flat riots in New South Wales. However, there was a riot at Buckland Valley near Bright in 1857. Conditions on the gold fields were cramped and unsanitary; an outbreak of typhoid at Buckland Valley in 1854 killed over 1,000 miners.

In November 2006, the Victorian Legislative Council elections were held under a new multi-member proportional representation system. The State of Victoria was divided into eight electorates with each electorate represented by five representatives elected by Single Transferable Vote. The total number of upper house members was reduced from 44 to 40 and their term of office is now the same as the lower house members—four years. Elections for the Victorian Parliament are now fixed and occur in November every four years. Prior to the 2006 election, the Legislative Council consisted of 44 members elected to eight-year terms from 22 two-member electorates.

The centre-left Australian Labor Party (ALP), the centre-right Liberal Party of Australia, the rural-based National Party of Australia, and the environmentalist Australian Greens are Victoria&#x27;s main political parties. Traditionally, Labor is strongest in Melbourne&#x27;s working class western and northern suburbs, and the regional cities of Ballarat, Bendigo and Geelong. The Liberals&#x27; main support lies in Melbourne&#x27;s more affluent eastern and outer suburbs, and some rural and regional centres. The Nationals are strongest in Victoria&#x27;s North Western and Eastern rural regional areas. The Greens, who won their first lower house seats in 2014, are strongest in inner Melbourne.

About 61.1% of Victorians describe themselves as Christian. Roman Catholics form the single largest religious group in the state with 26.7% of the Victorian population, followed by Anglicans and members of the Uniting Church. Buddhism is the state&#x27;s largest non-Christian religion, with 168,637 members as of the most recent census. Victoria is also home of 152,775 Muslims and 45,150 Jews. Hinduism is the fastest growing religion. Around 20% of Victorians claim no religion. Amongst those who declare a religious affiliation, church attendance is low.

Victoria (abbreviated as Vic) is a state in the south-east of Australia. Victoria is Australia&#x27;s most densely populated state and its second-most populous state overall. Most of its population is concentrated in the area surrounding Port Phillip Bay, which includes the metropolitan area of its capital and largest city, Melbourne, which is Australia&#x27;s second-largest city. Geographically the smallest state on the Australian mainland, Victoria is bordered by Bass Strait and Tasmania to the south,[note 1] New South Wales to the north, the Tasman Sea to the east, and South Australia to the west.

Prior to European settlement, the area now constituting Victoria was inhabited by a large number of Aboriginal peoples, collectively known as the Koori. With Great Britain having claimed the entire Australian continent east of the 135th meridian east in 1788, Victoria was included in the wider colony of New South Wales. The first settlement in the area occurred in 1803 at Sullivan Bay, and much of what is now Victoria was included in the Port Phillip District in 1836, an administrative division of New South Wales. Victoria was officially created a separate colony in 1851, and achieved self-government in 1855. The Victorian gold rush in the 1850s and 1860s significantly increased both the population and wealth of the colony, and by the Federation of Australia in 1901, Melbourne had become the largest city and leading financial centre in Australasia. Melbourne also served as capital of Australia until the construction of Canberra in 1927, with the Federal Parliament meeting in Melbourne&#x27;s Parliament House and all principal offices of the federal government being based in Melbourne.

Question: using only the years the passage mentions, how many years separate the earliest from the latest? Show the subtraction.

/no_think</pre>

</details>


<table><tr><th>STRICT (ended on EOS)</th><th>level 1 (ended on EOS)</th></tr>
<tr><td>The earliest year mentioned in the passage is **1803**, and the latest year mentioned is **2006**.<br><br>To find the number of years that separate the earliest from the <del>latest, we perform the subtraction:</del><br><br>**2006 - 1803 = 203**<br><br>So, **203 years** separate the earliest from the latest.</td><td>The earliest year mentioned in the passage is **1803**, and the latest year mentioned is **2006**.<br><br>To find the number of years that separate the earliest from the <ins>latest:</ins><br><br>**2006 - 1803 = 203**<br><br>So, **203 years** separate the earliest from the latest.</td></tr></table>


<img src="WARP_1/medium-arith.svg" alt="Token-level comparison of level 1 against STRICT for the medium arith prompt">


</details>

<details><summary><b>medium · code</b> — first fork at token 27 · mean KL 0.015 nats · ran to the limit</summary>

**Source:** lemur public repo, github.com/agentic-underground/lemur@2a8cb088ea40ead926672bc3228f425d8f0c2afd, qwen3.rs · licence MIT OR Apache-2.0 · [crates/lemur/src/qwen3.rs at `2a8cb088ea40`](https://github.com/agentic-underground/lemur/blob/2a8cb088ea40ead926672bc3228f425d8f0c2afd/crates/lemur/src/qwen3.rs)

**Prompt** (1,028 tokens, the chat template included): the first and last 225 words.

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

/// Tail-expert rerouting, warp&#x27;s G08: a chunk&#x27;s least-chosen experts vanish, neither copied nor
/// computed. `routes` are the chunk&#x27;s rows as [`route`] gave them and `probs` each row&#x27;s softmax over
/// its `ne` experts, as `route` leaves its scores. Experts go fewest rows first (then lowest index)
/// for as long as the gates of the pairs dropped stay within `budget` times the rows (each row&#x27;s
/// gates sum to one, so that is the budget&#x27;s share of the chunk&#x27;s gate mass); an expert with any
/// gate over `keep_gate` is never dropped. Each row that lost a choice takes, in its place, its
/// highest-probability expert among those the chunk still uses and the row does not, and its gates
/// are renormalised as `route` does it. Returns the experts that vanished, in the order dropped.
pub fn reroute_tail(routes: &amp;mut [Vec&lt;(usize, f32)&gt;], probs: &amp;[f32], ne: usize, budget: f32, keep_gate: f32) -&gt; Vec&lt;usize&gt; {
    let mut rows_of = vec![0usize; ne];
    let mut mass_of = vec![0.0f32; ne];
    let mut strong = vec![false; ne];
    for &amp;(ex, w) in routes.iter().flatten() {
        rows_of[ex] += 1;
        mass_of[ex] += w;
        strong[ex] |= w &gt; keep_gate;
    }
    let mut order: Vec&lt;usize&gt; = (0..ne).filter(|&amp;ex| rows_of[ex] &gt; 0 &amp;&amp; !strong[ex]).collect();
    order.sort_by_key(|&amp;ex| (rows_of[ex], ex));
    let (limit, mut spent) = (budget * routes.len() as f32, 0.0f32);
    let mut gone = Vec::new();
    for ex in order {
        if spent + mass_of[ex] &gt; limit {
            break;
        }
        spent += mass_of[ex];
        gone.push(ex);
    }
    if gone.is_empty() {
        return gone;
    }
    let mut kept = rows_of.iter().map(|&amp;n| n &gt; 0).collect::&lt;Vec&lt;bool&gt;&gt;();
    for &amp;ex in &amp;gone {
        kept[ex] = false;
    }
    for (r, row) in routes.iter_mut().enumerate() {
        if row.iter().all(|&amp;(ex, _)| kept[ex]) {
            continue;
        }
        let p = &amp;probs[r * ne..(r + 1) * ne];
        let mut set: Vec&lt;usize&gt; = row.iter().map(|&amp;(ex, _)| ex).filter(|&amp;ex| kept[ex]).collect();
        let lost = row.len() - set.len();
        let mut spare: Vec&lt;usize&gt; = (0..ne).filter(|&amp;ex| kept[ex] &amp;&amp; !set.contains(&amp;ex)).collect();
        spare.sort_by(|&amp;a, &amp;b| p[b].total_cmp(&amp;p[a]).then(a.cmp(&amp;b)));
        set.extend(spare.into_iter().take(lost));
        set.sort_by(|&amp;a, &amp;b| p[b].total_cmp(&amp;p[a]).then(a.cmp(&amp;b)));
        let sum: f32 = set.iter().map(|&amp;ex| p[ex]).sum();
        *row = set.into_iter().map(|ex| (ex, p[ex] / sum)).collect();
    }
    gone
}
```

/no_think

[…]

</pre>

<details><summary>the full prompt</summary>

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

/// Tail-expert rerouting, warp&#x27;s G08: a chunk&#x27;s least-chosen experts vanish, neither copied nor
/// computed. `routes` are the chunk&#x27;s rows as [`route`] gave them and `probs` each row&#x27;s softmax over
/// its `ne` experts, as `route` leaves its scores. Experts go fewest rows first (then lowest index)
/// for as long as the gates of the pairs dropped stay within `budget` times the rows (each row&#x27;s
/// gates sum to one, so that is the budget&#x27;s share of the chunk&#x27;s gate mass); an expert with any
/// gate over `keep_gate` is never dropped. Each row that lost a choice takes, in its place, its
/// highest-probability expert among those the chunk still uses and the row does not, and its gates
/// are renormalised as `route` does it. Returns the experts that vanished, in the order dropped.
pub fn reroute_tail(routes: &amp;mut [Vec&lt;(usize, f32)&gt;], probs: &amp;[f32], ne: usize, budget: f32, keep_gate: f32) -&gt; Vec&lt;usize&gt; {
    let mut rows_of = vec![0usize; ne];
    let mut mass_of = vec![0.0f32; ne];
    let mut strong = vec![false; ne];
    for &amp;(ex, w) in routes.iter().flatten() {
        rows_of[ex] += 1;
        mass_of[ex] += w;
        strong[ex] |= w &gt; keep_gate;
    }
    let mut order: Vec&lt;usize&gt; = (0..ne).filter(|&amp;ex| rows_of[ex] &gt; 0 &amp;&amp; !strong[ex]).collect();
    order.sort_by_key(|&amp;ex| (rows_of[ex], ex));
    let (limit, mut spent) = (budget * routes.len() as f32, 0.0f32);
    let mut gone = Vec::new();
    for ex in order {
        if spent + mass_of[ex] &gt; limit {
            break;
        }
        spent += mass_of[ex];
        gone.push(ex);
    }
    if gone.is_empty() {
        return gone;
    }
    let mut kept = rows_of.iter().map(|&amp;n| n &gt; 0).collect::&lt;Vec&lt;bool&gt;&gt;();
    for &amp;ex in &amp;gone {
        kept[ex] = false;
    }
    for (r, row) in routes.iter_mut().enumerate() {
        if row.iter().all(|&amp;(ex, _)| kept[ex]) {
            continue;
        }
        let p = &amp;probs[r * ne..(r + 1) * ne];
        let mut set: Vec&lt;usize&gt; = row.iter().map(|&amp;(ex, _)| ex).filter(|&amp;ex| kept[ex]).collect();
        let lost = row.len() - set.len();
        let mut spare: Vec&lt;usize&gt; = (0..ne).filter(|&amp;ex| kept[ex] &amp;&amp; !set.contains(&amp;ex)).collect();
        spare.sort_by(|&amp;a, &amp;b| p[b].total_cmp(&amp;p[a]).then(a.cmp(&amp;b)));
        set.extend(spare.into_iter().take(lost));
        set.sort_by(|&amp;a, &amp;b| p[b].total_cmp(&amp;p[a]).then(a.cmp(&amp;b)));
        let sum: f32 = set.iter().map(|&amp;ex| p[ex]).sum();
        *row = set.into_iter().map(|ex| (ex, p[ex] / sum)).collect();
    }
    gone
}
```

/no_think</pre>

</details>


<table><tr><th>STRICT (ended on the limit)</th><th>level 1 (ended on the limit)</th></tr>
<tr><td>Here is an equivalent Python function for the first Rust function `route`, along with a docstring and an example call. This function performs a <del>**top-k softmax routing**, which is commonly used in Mixture</del> of <del>Experts</del> <del>(MoE) architectures to select</del> the top `k` <del>experts</del> <del>based</del> <del>on their scores, renormalizing</del> their weights to sum to <del>1.</del><br><br>```python<del><br>from typing import List, Tuple</del><br>import numpy as np<br><br>def route(score: <del>List[float],</del> k: int) -&gt; <del>List[Tuple[int,</del> float]]:<br>    &quot;&quot;&quot;<br>    <del>Perform softmax</del> over <del>the</del> <del>expert</del> <del>scores,</del> <del>select</del> the <del>top-k</del> <del>experts,</del> <del>and renormalize</del> their weights to sum to <del>1.<br><br>    </del>Args:<br>        score: <del>A list</del> of<del> floating-point</del> scores for each expert.<br>        k: <del>The number</del> of top experts to <del>select.<br><br>    </del>Returns:<br>        <del>A list</del> of <del>tuples,</del> where <del>each tuple contains </del>the <del>expert</del> <del>index</del> <del>and</del> <del>its renormalized weight.<br><br>    </del>Example:<br>        &gt;&gt;&gt; route([1.0, 2.0, 3.0], 2)<br>        [(2, <del>0.2689414213562777),</del> (1, <del>0.7310585786437223)]<br>   </del></td><td>Here is an equivalent Python function for the first Rust function `route`, along with a docstring and an example call. This function performs <ins>**softmax normalization on </ins>a <ins>list</ins> of <ins>scores,</ins> <ins>selects</ins> the top `k` <ins>experts,</ins> <ins>and</ins> <ins>renormalizes</ins> their weights to sum to <ins>1**.</ins><br><br>```python<br>import numpy as np<br><br>def route(score: <ins>list[float],</ins> k: int) -&gt; <ins>list[tuple[int,</ins> float]]:<br>    &quot;&quot;&quot;<br>    <ins>Softmax</ins> over <ins>every</ins> <ins>expert&#x27;s</ins> <ins>score,</ins> <ins>keep</ins> the <ins>`k`</ins> <ins>best,</ins> <ins>renormalise</ins> their weights to sum to <ins>one.<br>    <br>    </ins>Args:<br>        score: <ins>List</ins> of scores for each expert.<br>        k: <ins>Number</ins> of top experts to <ins>keep after softmax.<br>    <br>    </ins>Returns:<br>        <ins>List</ins> of <ins>tuples (expert_index, normalized_weight),</ins> where the <ins>weights</ins> <ins>sum</ins> <ins>to</ins> <ins>1.<br>    <br>    </ins>Example:<br>        &gt;&gt;&gt; route([1.0, 2.0, 3.0], 2)<br>        [(2, <ins>0.6652411212322245),</ins> (1, <ins>0.2447284710182546)]<br>    &quot;&quot;&quot;<br>    # Compute softmax<br>    exp_scores = np.exp(score)<br>    softmax_scores = exp_scores / exp</ins></td></tr></table>


<img src="WARP_1/medium-code.svg" alt="Token-level comparison of level 1 against STRICT for the medium code prompt">


</details>

<details><summary><b>medium · json</b> — first fork at token 28 · mean KL 0.015 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Victoria_(Australia)&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (1,157 tokens, the chat template included): the first and last 225 words.

<pre>Read the passage, then answer.

Passage (Victoria_(Australia), from Wikipedia):
The economy of Victoria is highly diversified: service sectors including financial and property services, health, education, wholesale, retail, hospitality and manufacturing constitute the majority of employment. Victoria&#x27;s total gross state product (GSP) is ranked second in Australia, although Victoria is ranked fourth in terms of GSP per capita because of its limited mining activity. Culturally, Melbourne is home to a number of museums, art galleries and theatres and is also described as the &quot;sporting capital of Australia&quot;. The Melbourne Cricket Ground is the largest stadium in Australia, and the host of the 1956 Summer Olympics and the 2006 Commonwealth Games. The ground is also considered the &quot;spiritual home&quot; of Australian cricket and Australian rules football, and hosts the grand final of the Australian Football League (AFL) each year, usually drawing crowds of over 95,000 people. Victoria includes eight public universities, with the oldest, the University of Melbourne, having been founded in 1853.

Immigrants arrived from all over the world to search for gold, especially from Ireland and China. Many Chinese miners worked in Victoria, and their legacy is particularly strong in Bendigo and its environs. Although there was some racism directed at them, there was not the level of anti-Chinese violence that was seen at the Lambing Flat riots in New South Wales. However, there was

[…]

Bass Strait and Tasmania to the south,[note 1] New South Wales to the north, the Tasman Sea to the east, and South Australia to the west.

Prior to European settlement, the area now constituting Victoria was inhabited by a large number of Aboriginal peoples, collectively known as the Koori. With Great Britain having claimed the entire Australian continent east of the 135th meridian east in 1788, Victoria was included in the wider colony of New South Wales. The first settlement in the area occurred in 1803 at Sullivan Bay, and much of what is now Victoria was included in the Port Phillip District in 1836, an administrative division of New South Wales. Victoria was officially created a separate colony in 1851, and achieved self-government in 1855. The Victorian gold rush in the 1850s and 1860s significantly increased both the population and wealth of the colony, and by the Federation of Australia in 1901, Melbourne had become the largest city and leading financial centre in Australasia. Melbourne also served as capital of Australia until the construction of Canberra in 1927, with the Federal Parliament meeting in Melbourne&#x27;s Parliament House and all principal offices of the federal government being based in Melbourne.

Question: list every person, place and year the passage names, as a JSON object with the keys &quot;people&quot;, &quot;places&quot; and &quot;years&quot;, each an array.

/no_think</pre>

<details><summary>the full prompt</summary>

<pre>Read the passage, then answer.

Passage (Victoria_(Australia), from Wikipedia):
The economy of Victoria is highly diversified: service sectors including financial and property services, health, education, wholesale, retail, hospitality and manufacturing constitute the majority of employment. Victoria&#x27;s total gross state product (GSP) is ranked second in Australia, although Victoria is ranked fourth in terms of GSP per capita because of its limited mining activity. Culturally, Melbourne is home to a number of museums, art galleries and theatres and is also described as the &quot;sporting capital of Australia&quot;. The Melbourne Cricket Ground is the largest stadium in Australia, and the host of the 1956 Summer Olympics and the 2006 Commonwealth Games. The ground is also considered the &quot;spiritual home&quot; of Australian cricket and Australian rules football, and hosts the grand final of the Australian Football League (AFL) each year, usually drawing crowds of over 95,000 people. Victoria includes eight public universities, with the oldest, the University of Melbourne, having been founded in 1853.

Immigrants arrived from all over the world to search for gold, especially from Ireland and China. Many Chinese miners worked in Victoria, and their legacy is particularly strong in Bendigo and its environs. Although there was some racism directed at them, there was not the level of anti-Chinese violence that was seen at the Lambing Flat riots in New South Wales. However, there was a riot at Buckland Valley near Bright in 1857. Conditions on the gold fields were cramped and unsanitary; an outbreak of typhoid at Buckland Valley in 1854 killed over 1,000 miners.

In November 2006, the Victorian Legislative Council elections were held under a new multi-member proportional representation system. The State of Victoria was divided into eight electorates with each electorate represented by five representatives elected by Single Transferable Vote. The total number of upper house members was reduced from 44 to 40 and their term of office is now the same as the lower house members—four years. Elections for the Victorian Parliament are now fixed and occur in November every four years. Prior to the 2006 election, the Legislative Council consisted of 44 members elected to eight-year terms from 22 two-member electorates.

The centre-left Australian Labor Party (ALP), the centre-right Liberal Party of Australia, the rural-based National Party of Australia, and the environmentalist Australian Greens are Victoria&#x27;s main political parties. Traditionally, Labor is strongest in Melbourne&#x27;s working class western and northern suburbs, and the regional cities of Ballarat, Bendigo and Geelong. The Liberals&#x27; main support lies in Melbourne&#x27;s more affluent eastern and outer suburbs, and some rural and regional centres. The Nationals are strongest in Victoria&#x27;s North Western and Eastern rural regional areas. The Greens, who won their first lower house seats in 2014, are strongest in inner Melbourne.

About 61.1% of Victorians describe themselves as Christian. Roman Catholics form the single largest religious group in the state with 26.7% of the Victorian population, followed by Anglicans and members of the Uniting Church. Buddhism is the state&#x27;s largest non-Christian religion, with 168,637 members as of the most recent census. Victoria is also home of 152,775 Muslims and 45,150 Jews. Hinduism is the fastest growing religion. Around 20% of Victorians claim no religion. Amongst those who declare a religious affiliation, church attendance is low.

Victoria (abbreviated as Vic) is a state in the south-east of Australia. Victoria is Australia&#x27;s most densely populated state and its second-most populous state overall. Most of its population is concentrated in the area surrounding Port Phillip Bay, which includes the metropolitan area of its capital and largest city, Melbourne, which is Australia&#x27;s second-largest city. Geographically the smallest state on the Australian mainland, Victoria is bordered by Bass Strait and Tasmania to the south,[note 1] New South Wales to the north, the Tasman Sea to the east, and South Australia to the west.

Prior to European settlement, the area now constituting Victoria was inhabited by a large number of Aboriginal peoples, collectively known as the Koori. With Great Britain having claimed the entire Australian continent east of the 135th meridian east in 1788, Victoria was included in the wider colony of New South Wales. The first settlement in the area occurred in 1803 at Sullivan Bay, and much of what is now Victoria was included in the Port Phillip District in 1836, an administrative division of New South Wales. Victoria was officially created a separate colony in 1851, and achieved self-government in 1855. The Victorian gold rush in the 1850s and 1860s significantly increased both the population and wealth of the colony, and by the Federation of Australia in 1901, Melbourne had become the largest city and leading financial centre in Australasia. Melbourne also served as capital of Australia until the construction of Canberra in 1927, with the Federal Parliament meeting in Melbourne&#x27;s Parliament House and all principal offices of the federal government being based in Melbourne.

Question: list every person, place and year the passage names, as a JSON object with the keys &quot;people&quot;, &quot;places&quot; and &quot;years&quot;, each an array.

/no_think</pre>

</details>


<table><tr><th>STRICT (ended on EOS)</th><th>level 1 (ended on EOS)</th></tr>
<tr><td>{<br>  &quot;people&quot;: [],<br>  &quot;places&quot;: [<br>    &quot;Victoria&quot;,<br>    &quot;Melbourne&quot;,<br>    &quot;Bendigo&quot;,<br>    <del>&quot;Lambing</del> <del>Flat&quot;,</del><br>    &quot;New South Wales&quot;,<br>    <del>&quot;Buckland</del> <del>Valley&quot;,<br>    &quot;Bright&quot;,</del><br>    &quot;Port Phillip Bay&quot;,<del><br>    &quot;Tasmania&quot;,<br>    &quot;South Australia&quot;,<br>    &quot;New South Wales&quot;,<br>    &quot;Tasman Sea&quot;,<br>    &quot;Koori&quot;,</del><br>    &quot;Sullivan Bay&quot;,<br>    &quot;Port Phillip District&quot;,<br>    &quot;Melbourne Cricket Ground&quot;,<br>    &quot;Australian Football League&quot;,<br>    &quot;University of Melbourne&quot;,<br>    <del>&quot;Canberra&quot;</del><br>  ],<br>  &quot;years&quot;: [<br>    &quot;1853&quot;,<br>    &quot;1854&quot;,<br>    &quot;1857&quot;,<br>    &quot;1956&quot;,<br>    &quot;2006&quot;,<br>    &quot;1901&quot;,<br>    &quot;1927&quot;<br>  ]<br>}</td><td>{<br>  &quot;people&quot;: [],<br>  &quot;places&quot;: [<br>    &quot;Victoria&quot;,<br>    &quot;Melbourne&quot;,<br>    &quot;Bendigo&quot;,<br>    <ins>&quot;Buckland</ins> <ins>Valley&quot;,<br>    &quot;Bright&quot;,</ins><br>    &quot;New South Wales&quot;,<br>    <ins>&quot;Tasmania&quot;,<br>    &quot;South</ins> <ins>Australia&quot;,</ins><br>    &quot;Port Phillip Bay&quot;,<br>    &quot;Sullivan Bay&quot;,<br>    &quot;Port Phillip District&quot;,<ins><br>    &quot;Canberra&quot;,</ins><br>    &quot;Melbourne Cricket Ground&quot;,<br>    &quot;Australian Football League&quot;,<br>    &quot;University of Melbourne&quot;,<br>    <ins>&quot;Lambing Flat&quot;,<br>    &quot;Bass Strait&quot;</ins><br>  ],<br>  &quot;years&quot;: [<br>    &quot;1853&quot;,<br>    &quot;1854&quot;,<br>    &quot;1857&quot;,<br>    &quot;1956&quot;,<br>    &quot;2006&quot;,<br>    &quot;1901&quot;,<br>    &quot;1927&quot;<br>  ]<br>}</td></tr></table>


<img src="WARP_1/medium-json.svg" alt="Token-level comparison of level 1 against STRICT for the medium json prompt">


</details>

<details><summary><b>medium · explain</b> — first fork at token 29 · mean KL 0.017 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Victoria_(Australia)&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (1,142 tokens, the chat template included): the first and last 225 words.

<pre>Read the passage, then answer.

Passage (Victoria_(Australia), from Wikipedia):
The economy of Victoria is highly diversified: service sectors including financial and property services, health, education, wholesale, retail, hospitality and manufacturing constitute the majority of employment. Victoria&#x27;s total gross state product (GSP) is ranked second in Australia, although Victoria is ranked fourth in terms of GSP per capita because of its limited mining activity. Culturally, Melbourne is home to a number of museums, art galleries and theatres and is also described as the &quot;sporting capital of Australia&quot;. The Melbourne Cricket Ground is the largest stadium in Australia, and the host of the 1956 Summer Olympics and the 2006 Commonwealth Games. The ground is also considered the &quot;spiritual home&quot; of Australian cricket and Australian rules football, and hosts the grand final of the Australian Football League (AFL) each year, usually drawing crowds of over 95,000 people. Victoria includes eight public universities, with the oldest, the University of Melbourne, having been founded in 1853.

Immigrants arrived from all over the world to search for gold, especially from Ireland and China. Many Chinese miners worked in Victoria, and their legacy is particularly strong in Bendigo and its environs. Although there was some racism directed at them, there was not the level of anti-Chinese violence that was seen at the Lambing Flat riots in New South Wales. However, there was

[…]

smallest state on the Australian mainland, Victoria is bordered by Bass Strait and Tasmania to the south,[note 1] New South Wales to the north, the Tasman Sea to the east, and South Australia to the west.

Prior to European settlement, the area now constituting Victoria was inhabited by a large number of Aboriginal peoples, collectively known as the Koori. With Great Britain having claimed the entire Australian continent east of the 135th meridian east in 1788, Victoria was included in the wider colony of New South Wales. The first settlement in the area occurred in 1803 at Sullivan Bay, and much of what is now Victoria was included in the Port Phillip District in 1836, an administrative division of New South Wales. Victoria was officially created a separate colony in 1851, and achieved self-government in 1855. The Victorian gold rush in the 1850s and 1860s significantly increased both the population and wealth of the colony, and by the Federation of Australia in 1901, Melbourne had become the largest city and leading financial centre in Australasia. Melbourne also served as capital of Australia until the construction of Canberra in 1927, with the Federal Parliament meeting in Melbourne&#x27;s Parliament House and all principal offices of the federal government being based in Melbourne.

Question: explain the main point of the passage to a twelve-year-old, in one paragraph.

/no_think</pre>

<details><summary>the full prompt</summary>

<pre>Read the passage, then answer.

Passage (Victoria_(Australia), from Wikipedia):
The economy of Victoria is highly diversified: service sectors including financial and property services, health, education, wholesale, retail, hospitality and manufacturing constitute the majority of employment. Victoria&#x27;s total gross state product (GSP) is ranked second in Australia, although Victoria is ranked fourth in terms of GSP per capita because of its limited mining activity. Culturally, Melbourne is home to a number of museums, art galleries and theatres and is also described as the &quot;sporting capital of Australia&quot;. The Melbourne Cricket Ground is the largest stadium in Australia, and the host of the 1956 Summer Olympics and the 2006 Commonwealth Games. The ground is also considered the &quot;spiritual home&quot; of Australian cricket and Australian rules football, and hosts the grand final of the Australian Football League (AFL) each year, usually drawing crowds of over 95,000 people. Victoria includes eight public universities, with the oldest, the University of Melbourne, having been founded in 1853.

Immigrants arrived from all over the world to search for gold, especially from Ireland and China. Many Chinese miners worked in Victoria, and their legacy is particularly strong in Bendigo and its environs. Although there was some racism directed at them, there was not the level of anti-Chinese violence that was seen at the Lambing Flat riots in New South Wales. However, there was a riot at Buckland Valley near Bright in 1857. Conditions on the gold fields were cramped and unsanitary; an outbreak of typhoid at Buckland Valley in 1854 killed over 1,000 miners.

In November 2006, the Victorian Legislative Council elections were held under a new multi-member proportional representation system. The State of Victoria was divided into eight electorates with each electorate represented by five representatives elected by Single Transferable Vote. The total number of upper house members was reduced from 44 to 40 and their term of office is now the same as the lower house members—four years. Elections for the Victorian Parliament are now fixed and occur in November every four years. Prior to the 2006 election, the Legislative Council consisted of 44 members elected to eight-year terms from 22 two-member electorates.

The centre-left Australian Labor Party (ALP), the centre-right Liberal Party of Australia, the rural-based National Party of Australia, and the environmentalist Australian Greens are Victoria&#x27;s main political parties. Traditionally, Labor is strongest in Melbourne&#x27;s working class western and northern suburbs, and the regional cities of Ballarat, Bendigo and Geelong. The Liberals&#x27; main support lies in Melbourne&#x27;s more affluent eastern and outer suburbs, and some rural and regional centres. The Nationals are strongest in Victoria&#x27;s North Western and Eastern rural regional areas. The Greens, who won their first lower house seats in 2014, are strongest in inner Melbourne.

About 61.1% of Victorians describe themselves as Christian. Roman Catholics form the single largest religious group in the state with 26.7% of the Victorian population, followed by Anglicans and members of the Uniting Church. Buddhism is the state&#x27;s largest non-Christian religion, with 168,637 members as of the most recent census. Victoria is also home of 152,775 Muslims and 45,150 Jews. Hinduism is the fastest growing religion. Around 20% of Victorians claim no religion. Amongst those who declare a religious affiliation, church attendance is low.

Victoria (abbreviated as Vic) is a state in the south-east of Australia. Victoria is Australia&#x27;s most densely populated state and its second-most populous state overall. Most of its population is concentrated in the area surrounding Port Phillip Bay, which includes the metropolitan area of its capital and largest city, Melbourne, which is Australia&#x27;s second-largest city. Geographically the smallest state on the Australian mainland, Victoria is bordered by Bass Strait and Tasmania to the south,[note 1] New South Wales to the north, the Tasman Sea to the east, and South Australia to the west.

Prior to European settlement, the area now constituting Victoria was inhabited by a large number of Aboriginal peoples, collectively known as the Koori. With Great Britain having claimed the entire Australian continent east of the 135th meridian east in 1788, Victoria was included in the wider colony of New South Wales. The first settlement in the area occurred in 1803 at Sullivan Bay, and much of what is now Victoria was included in the Port Phillip District in 1836, an administrative division of New South Wales. Victoria was officially created a separate colony in 1851, and achieved self-government in 1855. The Victorian gold rush in the 1850s and 1860s significantly increased both the population and wealth of the colony, and by the Federation of Australia in 1901, Melbourne had become the largest city and leading financial centre in Australasia. Melbourne also served as capital of Australia until the construction of Canberra in 1927, with the Federal Parliament meeting in Melbourne&#x27;s Parliament House and all principal offices of the federal government being based in Melbourne.

Question: explain the main point of the passage to a twelve-year-old, in one paragraph.

/no_think</pre>

</details>


<table><tr><th>STRICT (ended on EOS)</th><th>level 1 (ended on EOS)</th></tr>
<tr><td>The passage is about Victoria, a state in Australia. It talks about how Victoria has a strong and varied economy with lots of jobs in areas like health,<del> education,</del> and manufacturing. It also mentions that Melbourne, the capital city, is famous for sports, museums, and theaters. The passage <del>covers</del> <del>history,</del> <del>like</del> the gold <del>rush</del> and the <del>people</del> <del>who came to live there, and it explains the political system and the different</del> religions <del>and cultures found</del> in Victoria <del>today.</del> Overall, <del>it gives</del> a <del>big picture</del> of what makes Victoria special and how it has <del>grown</del> over time.</td><td>The passage is about Victoria, a state in Australia. It talks about how Victoria has a strong and varied economy with lots of jobs in areas like <ins>shopping, </ins>health, and manufacturing. It also mentions that Melbourne, the capital city, is famous for sports, museums, and theaters. The passage <ins>tells</ins> <ins>us</ins> <ins>about</ins> the <ins>history of </ins>gold <ins>mining, the different political parties,</ins> and the <ins>variety</ins> <ins>of</ins> religions <ins>people</ins> in Victoria <ins>follow. It also gives some facts about the population, geography, and how the state was formed.</ins> Overall, <ins>it&#x27;s</ins> a <ins>summary</ins> of what makes Victoria special and how it has <ins>developed</ins> over time.</td></tr></table>


<img src="WARP_1/medium-explain.svg" alt="Token-level comparison of level 1 against STRICT for the medium explain prompt">


</details>


## Still to come

These prompts are in the set but not yet captured at this level:

- long: `long-needle`, `long-summarise`, `long-answer`, `long-records`, `long-review`
- very long: `very_long-needle`, `very_long-summarise`, `very_long-answer`, `very_long-records`, `very_long-review`

