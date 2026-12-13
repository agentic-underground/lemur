# WARP level 2 (`int8-cpu`) — beta: runs level 1's arithmetic, in which n04 loops (a repeating ending from token 433) at build `4bc2834`; it ships as beta until a fix lands

On this model, level 2 runs level 1's arithmetic. From lemur `4bc2834`, the experts the processor runs beside the card while it reads the prompt take level 1's int8 blocks at every level, and lemur prints `warp_level=1` when asked for level 2. The examples below were captured at `ea8b244`, before that change; a re-capture follows.

Qwen3-30B-A3B on an RTX 3090 · lemur `ea8b2443dafd68082957537ab3a687376087e69a` · sidecar sha256 `8a49baa47ded…` · greedy, 256 response tokens, the chat template as a user sees it · STRICT is the reference. Generated from the capture records; regenerated, never edited.

**15 of 25 prompts so far: tiny, short and medium. Long and very long are still to come.** This page is rebuilt as each tier lands.

## The science — level 2 (`int8-cpu`)

Level 2 takes level 1's whole-number arithmetic to the CPU. The experts the CPU runs are multiplied
in 8-bit integers with one scale per row and per token, so the CPU is cheaper per expert and the
planner hands it more of them, taking them off the cable to the card. The card's own arithmetic is
level 1's: on the card, level 2 runs level 1's bits. The loss is the same kind as level 1's, on
more operations.

**G04 · int8 CPU expert matrices, and the planner priced in int8** — *data-lossy*

The same quantised product as level 1, on AVX-VNNI, now with G10's per-row × per-token scales:

```math
\text{acc}_{32} \mathrel{+}= \sum_{t=0}^{3} u_t\, s_t \ \ (\texttt{vpdpbusd}), \qquad
y = s^w s^x \cdot \text{acc}_{32} \ \text{once per row, not once per block}
```

The planner's crossover falls to τ* ≈ 80 rows: at 949 tokens the CPU would take 67% of the experts
and 18% of the expert-rows (design arithmetic). [gearbox · G04][g04] · [gearbox · G10][g10]

**G10 · the VNNI tile for a dense model's CPU prompt** — *data-lossy*. Each token rounds at one scale
per 1,024 values, so an outlier after SwiGLU no longer takes the bits of a whole token. Not used by
the 30B, whose dense layers are on the card.

**G18 · head sketch with six-sigma rescoring** — *algorithmically lossy*, **off unless asked**
(`LEMUR_WARP_G18=1`): its sweep over every head row cost more than reading the full head.

```math
\sigma_q = \frac{\Delta}{\sqrt{12}} \approx 0.036\,\text{amax}, \qquad
R = \{\, i : \hat{z}_i \ge \max_j \hat{z}_j - 6\sigma_q \,\}
```

[gearbox · G18][g18]

**Rail floor:** agreement ≥ 96%, perplexity ≤ +1.0%, exact answers ≥ 39 of 40, needles 10 of 10,
zero degenerate outputs. [gearbox · level 2][level]

[g04]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[g10]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[g18]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[level]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#level-2--int8-cpu

## Speed

![WARP level 2 against STRICT and the rivals](WARP_2-speed.svg)

These bars come from one timing hold on lemur `4bc2834` (built as `a11def8`), not the build the examples were captured with: STRICT and level 2 alternating, three quiet rounds, medians of 3, on the examples' sidecar. Level 2's first token is 2.233 s after ready at 240 prompt tokens and 2.610 s at 1,064, where the same base without the change took 7.991 and 10.781 s; level 1's, in the same hold, is 2.203 and 2.584 s. In that hold, level 2's text hashes to level 1's at both lengths.

## Sense rail

`AGREE 99.09% (teacher-forced) · PPL -0.883% ± 0.224% SE over 17841 tokens, judged at 1.645 SE: -0.513% (bar +0.75%) · EXACT 40 of 40 (lost 0; STRICT right on 40) · needles 10 of 10 · DEGENERATE 2 of 65 · FAIL (failed: degenerate)`

The rail ran at lemur `4bc2834`, not at the build these examples were captured with.

The line above is level 1's rail verdict at lemur 4bc2834, quoted here because from that build level 2 runs level 1's arithmetic on the 30B (lemur prints warp_level=1); level 2 has no rail of its own at that build. The line says FAIL because the rail counts 2 degenerates. race prompt_of(20) is excused by hand, as at 99b0737: a correct, fluent answer listing 20 days, forking at token 24, whose repeated 4-gram ' the lemur reads' (x4) is the prompt's own phrase; the 4-gram rule is unchanged. n04 is not excused: in a 512-token rerun level 1 answers BADGER-5530 (right) and then repeats the answer line to the limit, a repeating ending from token 433 (period 10, 7 repeats; the rail's check stopped at 256 tokens, before it began). Under the user's ruling (d3842ef) a loop is no longer cleared by STRICT writing the same loop on the level's branch, so the level ships as beta, named with the loop (rail.loops). As a fact, not an excuse: STRICT, forced onto level 1's text, picks level 1's token at every position from 413 to 511.

The rail's placement: lemur's own placement, --experts-file none ("fitted 48 of 48 layers + 21 GiB experts … — no placement file" on 245 calls, and + 20 GiB on the 4 with 6,075 to 7,576 positions of context; no placement file on 249 of 249); the level reads its prompt at lemur's default chunk, STRICT at --prompt-chunk 16.

It replaces an earlier verdict, at build `ea8b244`: `AGREE 99.25% (teacher-forced) · PPL -1.041% ± 0.211% SE over 17841 tokens, judged at 1.645 SE: -0.695% (bar +1.00%) · EXACT 40 of 40 (lost 0; STRICT right on 40) · needles 10 of 10 · DEGENERATE 1 of 65 · FAIL (failed: degenerate)`

It replaces an earlier verdict, at build `0afac1b`: `AGREE 99.25% (teacher-forced) · PPL -0.899% ± 0.233% SE over 17841 tokens, judged at 1.645 SE: -0.515% (bar +1.00%) · EXACT 40 of 40 (lost 0; STRICT right on 31) · needles 10 of 10 · DEGENERATE 0 of 65 · PASS`

## What it switches on

lemur's banner, verbatim:

- lemur: --warp-speed is on, level 2: cheaper arithmetic (on a card, the prompt multiplies int8 per row and per token, from level 3 with int8 attention scores over an f16 cache, and prompt and decode take the card&#x27;s fast exp, reciprocal root and divide in the norms, swiglu and attention; on the CPU, the prompt takes a cheaper softmax, from level 2 int8 rows, and from level 3 int8 attention scores), and the text can differ from the default&#x27;s

On the 30B the prompt's attention stays in half precision; lemur's 8-bit attention runs only where it was measured to win, which so far is the 0.6B, or when asked with --warp-int8-attn.

lemur's banner from build 17a398e names only the gears that run; these examples were captured at ea8b244.

## Over these examples

| measure | value |
|---|---|
| examples | 15, 0 refused |
| teacher-forced top-1 agreement | 98.5% of 1,898 tokens |
| KL(STRICT‖level) a token, nats | mean 0.0081 · median 0.0000 · p95 0.0333 |
| free-running text identical to STRICT's | 5 of 15 |
| first fork, where they fork | median token 31 · earliest 0 · latest 129 |
| token-edit similarity to STRICT | mean 0.806 |
| length against STRICT | mean 0.96× |
| ended on EOS | 11 of 15 (STRICT: 11 of 15) |

A fork at token *k* means the first *k* tokens of the two free-running texts were the same.

## Examples

<details><summary><b>tiny · fact</b> — first fork at token 4 · mean KL 0.034 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (34 tokens, the chat template included):

<pre>What is the chemical symbol for the element tungsten? Answer with the symbol and one sentence.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 2 (ended on EOS)</th></tr>
<tr><td>The chemical symbol for<del> the element</del> tungsten is **W**. Tungsten is a metallic element known for its high melting point and <del>used in applications like light bulb filaments and alloys.</del></td><td>The chemical symbol for tungsten is **W**. Tungsten is a metallic element known for its high melting point and <ins>strength.</ins></td></tr></table>


<img src="WARP_2/tiny-fact.svg" alt="Token-level comparison of level 2 against STRICT for the tiny fact prompt">


</details>

<details><summary><b>tiny · arith</b> — first fork at token 83 · mean KL 0.002 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (73 tokens, the chat template included):

<pre>A train leaves at 09:40 and covers 237 km at 79 km/h. It waits 25 minutes, then returns the same 237 km at 90 km/h. At what time is it back? Show each step.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 2 (ended on the limit)</th></tr>
<tr><td>Let&#x27;s break this down step by step to find out **when the train is back**.<br><br>---<br><br>### **Step 1: Time taken to go 237 km at 79 km/h**<br><br>We use the formula:<br><br>$$<br>\text{Time} = \frac{\text{Distance}}{\text{Speed}}<br>$$<br><br>$$<br>\text{Time} = <del>\frac{237 \text{ km}}{79 \text{ km/h}}</del> = 3 \text{ hours}<br>$$<br><br>So, the train takes **3 hours** to travel the 237 km.<br><br>---<br><br>### **Step 2: Departure time and arrival time at destination**<br><br>- **Departure time**: 09:40<br>- **Travel time**: 3 hours<br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train **arrives at the destination at 12:40**.<br><br>---<br><br>### **Step 3: Waiting time**<br><br>The train **waits 25 minutes** at the destination.<br><br>$$<br>12:40 + 0:25 = 13:05<br>$$<br><br>So,</td><td>Let&#x27;s break this down step by step to find out **when the train is back**.<br><br>---<br><br>### **Step 1: Time taken to go 237 km at 79 km/h**<br><br>We use the formula:<br><br>$$<br>\text{Time} = \frac{\text{Distance}}{\text{Speed}}<br>$$<br><br>$$<br>\text{Time} = <ins>\frac{237}{79}</ins> = 3 \text{ hours}<br>$$<br><br>So, the train takes **3 hours** to travel the 237 km.<br><br>---<br><br>### **Step 2: Departure time and arrival time at destination**<br><br>- **Departure time**: 09:40<br>- **Travel time**: 3 hours<br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train **arrives at the destination at 12:40**.<br><br>---<br><br>### **Step 3: Waiting time**<br><br>The train **waits 25 minutes** at the destination.<br><br>$$<br>12:40 + 0:25 = 13:05<br>$$<br><br>So,<ins> the train **starts the return journey at 1</ins></td></tr></table>


<img src="WARP_2/tiny-arith.svg" alt="Token-level comparison of level 2 against STRICT for the tiny arith prompt">


</details>

<details><summary><b>tiny · code</b> — identical to STRICT · mean KL 0.001 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (41 tokens, the chat template included):

<pre>Write a Python function fib(n) that returns the n-th Fibonacci number iteratively, with a docstring and two example calls.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 2 (ended on the limit)</th></tr>
<tr><td>Here&#x27;s a Python function `fib(n)` that calculates the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    Calculate the n-th Fibonacci number iteratively.<br><br>    The Fibonacci sequence is defined as:<br>    fib(0) = 0<br>    fib(1) = 1<br>    fib(n) = fib(n-1) + fib(n-2) for n &gt;= 2<br><br>    Parameters:<br>    n (int): The position in the Fibonacci sequence (0-based index).<br><br>    Returns:<br>    int: The n-th Fibonacci number.<br><br>    Examples:<br>    &gt;&gt;&gt; fib(0)<br>    0<br>    &gt;&gt;&gt; fib(10)<br>    55<br>    &quot;&quot;&quot;<br>    if n == 0:<br>        return 0<br>    elif n == 1:<br>        return 1<br><br>    a, b = 0, 1<br>    for _ in range(2, n + 1):<br>        a, b = b, a + b<br>    return b<br><br># Example calls<br>print(fib(0))   # Output: 0<br>print(fib(10))  # Output: 55<br>```<br><br>### Explanation:<br>- The</td><td>Here&#x27;s a Python function `fib(n)` that calculates the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    Calculate the n-th Fibonacci number iteratively.<br><br>    The Fibonacci sequence is defined as:<br>    fib(0) = 0<br>    fib(1) = 1<br>    fib(n) = fib(n-1) + fib(n-2) for n &gt;= 2<br><br>    Parameters:<br>    n (int): The position in the Fibonacci sequence (0-based index).<br><br>    Returns:<br>    int: The n-th Fibonacci number.<br><br>    Examples:<br>    &gt;&gt;&gt; fib(0)<br>    0<br>    &gt;&gt;&gt; fib(10)<br>    55<br>    &quot;&quot;&quot;<br>    if n == 0:<br>        return 0<br>    elif n == 1:<br>        return 1<br><br>    a, b = 0, 1<br>    for _ in range(2, n + 1):<br>        a, b = b, a + b<br>    return b<br><br># Example calls<br>print(fib(0))   # Output: 0<br>print(fib(10))  # Output: 55<br>```<br><br>### Explanation:<br>- The</td></tr></table>


<img src="WARP_2/tiny-code.svg" alt="Token-level comparison of level 2 against STRICT for the tiny code prompt">


</details>

<details><summary><b>tiny · json</b> — identical to STRICT · mean KL 0.002 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (52 tokens, the chat template included):

<pre>Extract the name, age and city from this sentence as a JSON object with the keys name, age and city: &quot;Maria Lopez, 34, moved to Valencia last spring.&quot;

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 2 (ended on EOS)</th></tr>
<tr><td>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td><td>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td></tr></table>


<img src="WARP_2/tiny-json.svg" alt="Token-level comparison of level 2 against STRICT for the tiny json prompt">


</details>

<details><summary><b>tiny · explain</b> — identical to STRICT · mean KL 0.000 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (27 tokens, the chat template included):

<pre>In one paragraph, explain why the daytime sky looks blue.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 2 (ended on EOS)</th></tr>
<tr><td>The daytime sky appears blue due to a phenomenon called Rayleigh scattering, in which shorter wavelengths of light (such as blue and violet) are scattered more efficiently by the molecules and small particles in Earth&#x27;s atmosphere than longer wavelengths like red or yellow. Although violet light is scattered even more than blue, our eyes are more sensitive to blue light, and the sun emits more blue light than violet, which is why the sky appears predominantly blue during the day.</td><td>The daytime sky appears blue due to a phenomenon called Rayleigh scattering, in which shorter wavelengths of light (such as blue and violet) are scattered more efficiently by the molecules and small particles in Earth&#x27;s atmosphere than longer wavelengths like red or yellow. Although violet light is scattered even more than blue, our eyes are more sensitive to blue light, and the sun emits more blue light than violet, which is why the sky appears predominantly blue during the day.</td></tr></table>


<img src="WARP_2/tiny-explain.svg" alt="Token-level comparison of level 2 against STRICT for the tiny explain prompt">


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


<table><tr><th>STRICT (ended on EOS)</th><th>level 2 (ended on EOS)</th></tr>
<tr><td>Southern California is also home to a large home grown skateboard culture.</td><td>Southern California is also home to a large home grown skateboard culture.</td></tr></table>


<img src="WARP_2/short-fact.svg" alt="Token-level comparison of level 2 against STRICT for the short fact prompt">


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


<table><tr><th>STRICT (ended on EOS)</th><th>level 2 (ended on EOS)</th></tr>
<tr><td>The passage mentions the years 1988 and 1995.<br><br><del>To</del> <del>find</del> <del>the</del> number of years that separate the earliest from the <del>latest:<br><br>1995</del> <del>-</del> <del>1988 = 7 years</del></td><td>The passage mentions the years 1988 and 1995.<br><br><ins>Subtraction:  <br>1995</ins> <ins>-</ins> <ins>1988 = 7<br><br>The</ins> number of years that separate the earliest from the <ins>latest</ins> <ins>is</ins> <ins>7.</ins></td></tr></table>


<img src="WARP_2/short-arith.svg" alt="Token-level comparison of level 2 against STRICT for the short arith prompt">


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


<table><tr><th>STRICT (ended on the limit)</th><th>level 2 (ended on the limit)</th></tr>
<tr><td>Here is the equivalent Python function for the provided Rust code, along with a docstring and an example call:<br><br>```python<br>import numpy as np<br><br>def <del>route(score:</del> np.ndarray, k: int) -&gt; list[tuple[int, float]]:<br>    &quot;&quot;&quot;<br>    Applies softmax to the input scores, selects the top `k` indices based on the scores,<br>    and renormalizes their weights to sum to 1.<br><br>    Args:<br>        <del>score</del> (np.ndarray): Array of scores for each expert.<br>        k (int): Number of top experts to select.<br><br>    Returns:<br>        <del>list[tuple[int, float]]: List</del> of <del>tuples</del> <del>containing</del> the index and normalized <del>weight<br>                                 of the top `k` experts.</del><br>    &quot;&quot;&quot;<br>    # Apply softmax<br>    exp_scores = <del>np.exp(score</del> - <del>np.max(score))</del><br>    softmax_scores = exp_scores / exp_scores.sum()<br><br>    # Get indices sorted by score <del>in</del> <del>descending</del> <del>order</del><br>    <del>idx</del> = np.argsort(-softmax_scores)# <del>Take</del> top k indices<br>    <del>top_k_idx</del> = <del>idx[:k]<br><br>    </del># <del>Renormalize</del> <del>the</del> scores <del>of</del> <del>the</del> <del>top</del> <del>k</del> <del>experts</del><br>    <del>top_k_scores</del> = <del>softmax_scores[top_k_idx]<br>    sum_top_k = top_k_scores.sum()</del><br>    normalized_scores = <del>top_k_scores</del> / <del>sum_top_k<br><br>   </del></td><td>Here is the equivalent Python function for the provided Rust code, along with a docstring and an example call:<br><br>```python<br>import numpy as np<br><br>def <ins>route(scores:</ins> np.ndarray, k: int) -&gt; list[tuple[int, float]]:<br>    &quot;&quot;&quot;<br>    Applies softmax to the input scores, selects the top `k` indices based on the scores,<br>    and renormalizes their weights to sum to 1.<br><br>    Args:<br>        <ins>scores</ins> (np.ndarray): Array of scores for each expert.<br>        k (int): Number of top experts to select.<br><br>    Returns:<br>        <ins>list</ins> of <ins>tuples:</ins> <ins>Each tuple contains</ins> the index <ins>of an expert </ins>and<ins> its</ins> normalized <ins>weight.</ins><br>    &quot;&quot;&quot;<br>    # Apply softmax<br>    exp_scores = <ins>np.exp(scores</ins> - <ins>np.max(scores))  # Numerically stable softmax</ins><br>    softmax_scores = exp_scores / exp_scores.sum()<br><br>    # Get indices sorted by score <ins>(descending),</ins> <ins>then</ins> <ins>by index (ascending)</ins><br>    <ins>indices</ins> = np.argsort(-softmax_scores)# <ins>Select</ins> top k indices<br>    <ins>top_k_indices</ins> = <ins>indices[:k]<br>    <br>    </ins># <ins>Get</ins> <ins>their softmax</ins> scores <ins>and</ins> <ins>normalize</ins> <ins>them</ins> <ins>to</ins> <ins>sum to 1</ins><br>    <ins>top_scores</ins> = <ins>softmax_scores[top_k_indices]</ins><br>    normalized_scores = <ins>top_scores</ins> / <ins>top_scores.sum()<br>    <br>    # Return list of (</ins></td></tr></table>


<img src="WARP_2/short-code.svg" alt="Token-level comparison of level 2 against STRICT for the short code prompt">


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


<table><tr><th>STRICT (ended on EOS)</th><th>level 2 (ended on EOS)</th></tr>
<tr><td>{<br>  &quot;people&quot;: [<br>    &quot;Tony Hawk&quot;,<br>    &quot;Rob Machado&quot;,<br>    &quot;Tim Curran&quot;,<br>    &quot;Bobby Martinez&quot;,<br>    &quot;Pat O&#x27;Connell&quot;,<br>    &quot;Dane Reynolds&quot;,<br>    &quot;Chris Ward&quot;,<br>    &quot;Shaun White&quot;<br>  ],<br>  &quot;places&quot;: [<br>    &quot;Southern California&quot;,<br>    &quot;Volcom&quot;,<br>    &quot;Quiksilver&quot;,<br>    &quot;No Fear&quot;,<br>    &quot;RVCA&quot;,<br>    &quot;Body Glove&quot;,<br>    &quot;Trestles&quot;,<br>    &quot;Rincon&quot;,<br>    &quot;The Wedge&quot;,<br>    &quot;Huntington Beach&quot;,<br>    &quot;Malibu&quot;,<br>    &quot;Oahu&quot;,<br>    <del>&quot;X Games&quot;,<br>    &quot;Boost Mobile Pro&quot;,<br>    &quot;U.S. Open of Surfing&quot;,<br>    </del>&quot;Transpacific Yacht Race&quot;,<br>    &quot;Los Angeles&quot;,<br>    &quot;Hawaii&quot;,<br>    &quot;San Diego Yacht Club&quot;,<br>    &quot;America&#x27;s Cup&quot;<br>  ],<br>  &quot;years&quot;: [<br>    &quot;1988&quot;,<br>    &quot;1995&quot;<br>  ]<br>}</td><td>{<br>  &quot;people&quot;: [<br>    &quot;Tony Hawk&quot;,<br>    &quot;Rob Machado&quot;,<br>    &quot;Tim Curran&quot;,<br>    &quot;Bobby Martinez&quot;,<br>    &quot;Pat O&#x27;Connell&quot;,<br>    &quot;Dane Reynolds&quot;,<br>    &quot;Chris Ward&quot;,<br>    &quot;Shaun White&quot;<br>  ],<br>  &quot;places&quot;: [<br>    &quot;Southern California&quot;,<br>    &quot;Volcom&quot;,<br>    &quot;Quiksilver&quot;,<br>    &quot;No Fear&quot;,<br>    &quot;RVCA&quot;,<br>    &quot;Body Glove&quot;,<br>    &quot;Trestles&quot;,<br>    &quot;Rincon&quot;,<br>    &quot;The Wedge&quot;,<br>    &quot;Huntington Beach&quot;,<br>    &quot;Malibu&quot;,<br>    &quot;Oahu&quot;,<br>    &quot;Transpacific Yacht Race&quot;,<br>    &quot;Los Angeles&quot;,<br>    &quot;Hawaii&quot;,<br>    &quot;San Diego Yacht Club&quot;,<br>    &quot;America&#x27;s Cup&quot;<br>  ],<br>  &quot;years&quot;: [<br>    &quot;1988&quot;,<br>    &quot;1995&quot;<br>  ]<br>}</td></tr></table>


<img src="WARP_2/short-json.svg" alt="Token-level comparison of level 2 against STRICT for the short json prompt">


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


<table><tr><th>STRICT (ended on EOS)</th><th>level 2 (ended on EOS)</th></tr>
<tr><td>The main point of the passage is that Southern California is a big place for people who love extreme sports like surfing, skateboarding, and snowboarding. <del>There</del> <del>are</del> lots of famous athletes <del>who </del>live<del> there,</del> and <del>it&#x27;s</del> also <del>home</del> <del>to</del> <del>some</del> <del>of</del> <del>the</del> <del>best</del> <del>places</del> <del>to surf</del> and <del>do</del> <del>other exciting sports. Plus,</del> Southern California is <del>important for yachting too, with big races and events happening there. It&#x27;s </del>like a <del>special</del> <del>place</del> <del>where</del> <del>lots</del> <del>of</del> <del>cool</del> <del>sports happen</del> and <del>where many famous athletes come from.</del></td><td>The main point of the passage is that Southern California is a big place for people who love extreme sports like surfing, skateboarding, and snowboarding. <ins>It&#x27;s</ins> <ins>where</ins> lots of famous athletes live and <ins>where big events happen. It&#x27;s</ins> also <ins>a</ins> <ins>special</ins> <ins>place</ins> <ins>for</ins> <ins>yachting,</ins> <ins>with</ins> <ins>important</ins> <ins>races</ins> and <ins>events.</ins> <ins>So,</ins> Southern California is like a <ins>big</ins> <ins>playground</ins> <ins>for</ins> <ins>people</ins> <ins>who</ins> <ins>love</ins> <ins>adventure</ins> and <ins>sports.</ins></td></tr></table>


<img src="WARP_2/short-explain.svg" alt="Token-level comparison of level 2 against STRICT for the short explain prompt">


</details>

<details><summary><b>medium · fact</b> — identical to STRICT · mean KL 0.008 nats · EOS · CC BY-SA 4.0</summary>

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


<table><tr><th>STRICT (ended on EOS)</th><th>level 2 (ended on EOS)</th></tr>
<tr><td>Victoria has a highly diversified economy. The service sectors, including financial and property services, health, education, wholesale, retail, and hospitality, along with manufacturing, constitute the majority of employment.</td><td>Victoria has a highly diversified economy. The service sectors, including financial and property services, health, education, wholesale, retail, and hospitality, along with manufacturing, constitute the majority of employment.</td></tr></table>


<img src="WARP_2/medium-fact.svg" alt="Token-level comparison of level 2 against STRICT for the medium fact prompt">


</details>

<details><summary><b>medium · arith</b> — first fork at token 40 · mean KL 0.024 nats · EOS · CC BY-SA 4.0</summary>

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


<table><tr><th>STRICT (ended on EOS)</th><th>level 2 (ended on EOS)</th></tr>
<tr><td>The earliest year mentioned in the passage is **1803**, and the latest year mentioned is **2006**.<br><br>To find the number of years that separate the earliest from the <del>latest, we perform the subtraction:</del><br><br>**2006 - 1803 = 203**<br><br>So, **203 years** separate the earliest from the latest.</td><td>The earliest year mentioned in the passage is **1803**, and the latest year mentioned is **2006**.<br><br>To find the number of years that separate the earliest from the <ins>latest:</ins><br><br>**2006 - 1803 = 203**<br><br>So, **203 years** separate the earliest from the latest.</td></tr></table>


<img src="WARP_2/medium-arith.svg" alt="Token-level comparison of level 2 against STRICT for the medium arith prompt">


</details>

<details><summary><b>medium · code</b> — first fork at token 0 · mean KL 0.004 nats · ran to the limit</summary>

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


<table><tr><th>STRICT (ended on the limit)</th><th>level 2 (ended on the limit)</th></tr>
<tr><td><del>Here is an equivalent</del> Python <del>function</del> <del>for</del> the <del>first</del> <del>Rust</del> <del>function `route`, along with a docstring and an example call. This function performs a **top-k softmax routing**, which is commonly used in Mixture of Experts (MoE) architectures to select</del> the <del>top `k`</del> experts based on their scores,<del> renormalizing their weights to sum to 1.<br><br>```python<br>from typing import List, Tuple<br>import numpy as np<br><br>def route(score: List[float], k: int) -&gt; List[Tuple[int, float]]:</del><br>    <del>&quot;&quot;&quot;<br>    Perform softmax over the expert scores, select the top-k experts, </del>and <del>renormalize</del> their weights to sum to 1.<br><br>    Args:<br>        score: A list of floating-point <del>scores</del> <del>for</del> <del>each</del> <del>expert.</del><br>        k: The number of top experts to select.<br><br>    Returns:<br>        A list of tuples, <del>where </del>each <del>tuple contains</del> the expert<del> index</del> and its <del>renormalized</del> weight.<br><br>    Example:<br>        &gt;&gt;&gt; route([1.0, 2.0, 3.0], 2)<br>        [(2, 0.2689414213562777), (1, 0.7310585786437223)]</td><td><ins>###</ins> Python <ins>Equivalent</ins> <ins>of `route` Function<br><br>```python<br>def route(score: list[float], k: int) -&gt; list[tuple[int, float]]:<br>    &quot;&quot;&quot;<br>    Applies softmax to</ins> the <ins>input</ins> <ins>scores,</ins> <ins>selects</ins> the <ins>top-k</ins> experts based on their scores,<br>    and <ins>renormalizes</ins> their weights to sum to 1.<br><br>    Args:<br>        score: A list of floating-point <ins>numbers</ins> <ins>representing</ins> <ins>expert</ins> <ins>scores.</ins><br>        k: The number of top experts to select.<br><br>    Returns:<br>        A list of tuples, each <ins>containing</ins> the <ins>index of an </ins>expert and its <ins>normalized</ins> weight.<br><br>    Example:<br>        &gt;&gt;&gt; route([1.0, 2.0, 3.0], 2)<br>        [(2, 0.2689414213562777), (1, 0.7310585786437223)]<ins><br>    &quot;&quot;&quot;<br>    import math<br><br>    # Apply softmax<br>    exp_scores = [math.exp(s) for s in score]<br>    sum_exp = sum(exp_scores)<br>    softmax_scores = [s / sum_exp for s in exp_scores]<br><br>    # Get indices sorted by score (descending), then by index<br>    indices = sorted(range(len(softmax_scores)), key</ins></td></tr></table>


<img src="WARP_2/medium-code.svg" alt="Token-level comparison of level 2 against STRICT for the medium code prompt">


</details>

<details><summary><b>medium · json</b> — first fork at token 115 · mean KL 0.013 nats · EOS · CC BY-SA 4.0</summary>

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


<table><tr><th>STRICT (ended on EOS)</th><th>level 2 (ended on EOS)</th></tr>
<tr><td>{<br>  &quot;people&quot;: [],<br>  &quot;places&quot;: [<br>    &quot;Victoria&quot;,<br>    &quot;Melbourne&quot;,<br>    &quot;Bendigo&quot;,<br>    &quot;Lambing Flat&quot;,<br>    &quot;New South Wales&quot;,<br>    &quot;Buckland Valley&quot;,<br>    &quot;Bright&quot;,<br>    &quot;Port Phillip Bay&quot;,<br>    &quot;Tasmania&quot;,<br>    &quot;South Australia&quot;,<br>    &quot;New South Wales&quot;,<br>    &quot;Tasman Sea&quot;,<br>    &quot;Koori&quot;,<br>    &quot;Sullivan Bay&quot;,<br>    &quot;Port Phillip District&quot;,<br>    &quot;Melbourne Cricket Ground&quot;,<br>    &quot;Australian Football League&quot;,<br>    &quot;University of <del>Melbourne&quot;,<br>    &quot;Canberra&quot;</del><br>  ],<br>  &quot;years&quot;: [<br>    &quot;1853&quot;,<br>    &quot;1854&quot;,<br>    &quot;1857&quot;,<br>    &quot;1956&quot;,<br>    &quot;2006&quot;,<br>    &quot;1901&quot;,<br>    &quot;1927&quot;<br>  ]<br>}</td><td>{<br>  &quot;people&quot;: [],<br>  &quot;places&quot;: [<br>    &quot;Victoria&quot;,<br>    &quot;Melbourne&quot;,<br>    &quot;Bendigo&quot;,<br>    &quot;Lambing Flat&quot;,<br>    &quot;New South Wales&quot;,<br>    &quot;Buckland Valley&quot;,<br>    &quot;Bright&quot;,<br>    &quot;Port Phillip Bay&quot;,<br>    &quot;Tasmania&quot;,<br>    &quot;South Australia&quot;,<br>    &quot;New South Wales&quot;,<br>    &quot;Tasman Sea&quot;,<br>    &quot;Koori&quot;,<br>    &quot;Sullivan Bay&quot;,<br>    &quot;Port Phillip District&quot;,<br>    &quot;Melbourne Cricket Ground&quot;,<br>    &quot;Australian Football League&quot;,<br>    &quot;University of <ins>Melbourne&quot;</ins><br>  ],<br>  &quot;years&quot;: [<br>    &quot;1853&quot;,<br>    &quot;1854&quot;,<br>    &quot;1857&quot;,<br>    &quot;1956&quot;,<br>    &quot;2006&quot;,<br>    <ins>&quot;2014&quot;,<br>    </ins>&quot;1901&quot;,<br>    &quot;1927&quot;<br>  ]<br>}</td></tr></table>


<img src="WARP_2/medium-json.svg" alt="Token-level comparison of level 2 against STRICT for the medium json prompt">


</details>

<details><summary><b>medium · explain</b> — first fork at token 29 · mean KL 0.024 nats · EOS · CC BY-SA 4.0</summary>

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


<table><tr><th>STRICT (ended on EOS)</th><th>level 2 (ended on EOS)</th></tr>
<tr><td>The passage is about Victoria, a state in Australia. It talks about how Victoria has a strong and varied economy with lots of jobs in areas like health,<del> education,</del> and manufacturing. It also mentions that Melbourne, the capital city, is famous for sports, museums, and <del>theaters.</del> The passage covers history, like the gold rush and the people who came to live there, and it explains the <del>political system</del> and the <del>different religions and cultures found in Victoria today.</del> Overall, it gives a big picture of what makes Victoria special and how it has grown over time.</td><td>The passage is about Victoria, a state in Australia. It talks about how Victoria has a strong and varied economy with lots of jobs in areas like <ins>shopping, </ins>health, and manufacturing. It also mentions that Melbourne, the capital city, is famous for sports, museums, and <ins>big events like the Olympics.</ins> The passage covers history, like the gold rush and the people who came to live there, and it explains the <ins>politics</ins> and <ins>religions of </ins>the <ins>state.</ins> Overall, it gives a big picture of what makes Victoria special and how it has grown over time.</td></tr></table>


<img src="WARP_2/medium-explain.svg" alt="Token-level comparison of level 2 against STRICT for the medium explain prompt">


</details>


## Still to come

These prompts are in the set but not yet captured at this level:

- long: `long-needle`, `long-summarise`, `long-answer`, `long-records`, `long-review`
- very long: `very_long-needle`, `very_long-summarise`, `very_long-answer`, `very_long-records`, `very_long-review`

