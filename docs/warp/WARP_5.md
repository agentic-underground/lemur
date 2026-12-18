# WARP level 5 (`int4`) — beta: misses its no-loop bar at build `0afac1b`; it ships as beta until a fix lands

Qwen3-30B-A3B on an RTX 3090 · lemur `ea8b2443dafd68082957537ab3a687376087e69a` · sidecar sha256 `78dba981162a…` · greedy, 256 response tokens, the chat template as a user sees it · STRICT is the reference. Generated from the capture records; regenerated, never edited.

What the sidecar applied, in lemur's words on every run:

- `lemur: --warp-speed=5: each token runs 6 of its experts a MoE layer, 48 layers corrected by the sidecar's LDA`
- `lemur: --warp-speed=5: each prompt token keeps its own int8 scale: the sidecar's static scales (act.clip) make some answers loop; --warp-clip turns them on`

**10 of 25 prompts so far: tiny and short. Medium, long and very long are still to come.** This page is rebuilt as each tier lands.

## The science — level 5 (`int4`)

Level 5 stores the 30B's experts at four bits instead of eight. At eight bits they do not fit on one
card, which is why lemur streams them; at four bits all 6,144 of them do, so an expert is copied the
first time a token chooses it and then never evicted. This is the largest single step on the ladder
and the first with a clearly visible cost: four-bit rounding noise is about four times level 1's.

**G05 · 4-bit experts, packed once, kept resident** — *data-lossy*

Blocks of 32 weights at 4 bits each with a 16-bit scale, the scale chosen to minimise error against
the Q8_0 integers:

```math
\frac{32 \cdot 4 + 16}{32} = 4.5\ \text{bits a weight}, \qquad
\frac{4.5}{8.5} = 0.529, \qquad
6{,}144 \times 4.72\,\text{M} \times 0.5625\ \text{B} = 16.3\ \text{GB} < 24\ \text{GB}
```

The 4-bit noise (about 8% of the weight spread) dominates, so the earlier levels' int8 noise (about
2%) adds almost nothing in quadrature:

```math
\sigma_{\text{total}} = \sqrt{\sigma_{4\text{-bit}}^{2} + \sigma_{\text{int8}}^{2}}
= \sqrt{8^{2} + 2^{2}}\,\% \approx 8.2\,\%
```

[gearbox · G05][g05]

The head sketch's 2-bit gear, once planned here, is dropped: it rescored 6,551 rows a token against
its limit of 1,000. Routing is level 4's (six experts, 1% rerouting).

**Rail floor:** agreement ≥ 90%, perplexity ≤ +4%, exact answers ≥ 37 of 40, needles ≥ 9 of 10,
zero degenerate outputs. [gearbox · level 5][level]

[g05]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[level]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#level-5--int4

## Speed

![WARP level 5 against STRICT and the rivals](WARP_5-speed.svg)

These bars are one run each, so they are indicative: the 240- and 1,064-token rows on lemur's main of 2026-12-17, the two long documents on main of 2026-12-18. At 240 and 1,064 prompt tokens level 5 decodes 131.9 and 120.8 tok/s against STRICT's 104.2 and 97.7, its first token 1.81 against 2.14 s and 1.96 against 2.50 s. At 65,486 tokens its first token comes 45.6 s after ready against STRICT's 82.3 s, and it decodes 57.8 against 40.6 tok/s. On the 121,808-token document its first token comes 121.5 s after ready against 204.3 s, and it decodes 40.4 against 28.0 tok/s.

On this card the f16 cache fits beside every layer and the experts at both long documents, so lemur writes no planar int8 cache and decodes from the f16 cache: level 5's planar decode is not in these bars. Its 240- and 1,064-token bars ran on a sidecar without the routing calibration (sha256 `8a49baa4…`), so they do not show the routing the examples below ran with; they are interim until level 5 is timed again on one sidecar.

## Sense rail

`AGREE 97.22% (teacher-forced) · PPL +0.561% ± 0.316% SE over 17841 tokens, judged at 1.645 SE: +1.080% (bar +4.00%) · EXACT 40 of 40 (lost 0; STRICT right on 31) · needles 10 of 10 · DEGENERATE 4 of 65 · FAIL (failed: degenerate) · excused first-token near-tie: n07 (0.03 nats) · excused first-token near-tie: n08 (0.44 nats) · excused first-token near-tie: n09 (0.12 nats) · excused first-token near-tie: n10 (0.14 nats)`

The rail ran at lemur `0afac1b`, not at the build these examples were captured with.

The rail's placement: --vram 48 --vram-experts 21, TUNE's sidecar.

## What it switches on

lemur's banner from a later build than these examples, verbatim:

- lemur: --warp-speed=5: each token runs 6 of its experts a MoE layer, 48 layers corrected by the sidecar&#x27;s LDA
- lemur: --warp-speed is on, level 5: cheaper arithmetic (on the card, the prompt multiplies int8 per row and per token, and prompt and decode take the card&#x27;s fast exp, reciprocal root and divide in the norms, swiglu and attention), and the text can differ from the default&#x27;s
- lemur: --warp-speed=5: each prompt token keeps its own int8 scale: the sidecar&#x27;s static scales (act.clip) make some answers loop; --warp-clip turns them on
- lemur: --warp-speed=5: the 4-bit experts (15.2 GiB) stream from [the sidecar, sha256 78dba981162a…] onto the card as they are chosen, and stay

## Over these examples

| measure | value |
|---|---|
| examples | 10, 0 refused |
| teacher-forced top-1 agreement | 97.2% of 1,298 tokens |
| KL(STRICT‖level) a token, nats | mean 0.0365 · median 0.0000 · p95 0.1196 |
| free-running text identical to STRICT's | 0 of 10 |
| first fork, where they fork | median token 14 · earliest 0 · latest 83 |
| token-edit similarity to STRICT | mean 0.701 |
| length against STRICT | mean 1.09× |
| ended on EOS | 7 of 10 (STRICT: 7 of 10) |

A fork at token *k* means the first *k* tokens of the two free-running texts were the same.

## Examples

<details><summary><b>tiny · fact</b> — first fork at token 36 · mean KL 0.032 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (34 tokens, the chat template included):

<pre>What is the chemical symbol for the element tungsten? Answer with the symbol and one sentence.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 5 (ended on EOS)</th></tr>
<tr><td>The chemical symbol for the element tungsten is **W**. Tungsten is a metallic element known for its high melting point and used in applications like light bulb filaments and <del>alloys.</del></td><td>The chemical symbol for the element tungsten is **W**. Tungsten is a metallic element known for its high melting point and used in applications like light bulb filaments and <ins>industrial tools.</ins></td></tr></table>


<img src="WARP_5/tiny-fact.svg" alt="Token-level comparison of level 5 against STRICT for the tiny fact prompt">


</details>

<details><summary><b>tiny · arith</b> — first fork at token 83 · mean KL 0.011 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (73 tokens, the chat template included):

<pre>A train leaves at 09:40 and covers 237 km at 79 km/h. It waits 25 minutes, then returns the same 237 km at 90 km/h. At what time is it back? Show each step.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 5 (ended on the limit)</th></tr>
<tr><td>Let&#x27;s break this down step by step to find out **when the train is back**.<br><br>---<br><br>### **Step 1: Time taken to go 237 km at 79 km/h**<br><br>We use the formula:<br><br>$$<br>\text{Time} = \frac{\text{Distance}}{\text{Speed}}<br>$$<br><br>$$<br>\text{Time} = <del>\frac{237 \text{ km}}{79 \text{ km/h}}</del> = 3 \text{ hours}<br>$$<br><br>So, the train takes **3 hours** to travel <del>the </del>237 km.<br><br>---<br><br>### **Step 2: Departure time <del>and</del> <del>arrival time at destination**</del><br><br><del>- **Departure time**: 09:40<br>- **Travel time**:</del> 3 hours<br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train **arrives at the destination at 12:40**.<br><br>---<br><br>### **Step 3: <del>Waiting</del> <del>time**<br><br>The</del> <del>train **waits</del> 25 minutes** <del>at</del> <del>the</del> <del>destination.</del><br><br>$$<br>12:40 + 0:25 = 13:05<br>$$<br><br>So,</td><td>Let&#x27;s break this down step by step to find out **when the train is back**.<br><br>---<br><br>### **Step 1: Time taken to go 237 km at 79 km/h**<br><br>We use the formula:<br><br>$$<br>\text{Time} = \frac{\text{Distance}}{\text{Speed}}<br>$$<br><br>$$<br>\text{Time} = <ins>\frac{237}{79}</ins> = 3 \text{ hours}<br>$$<br><br>So, the train takes **3 hours** to travel 237 km.<br><br>---<br><br>### **Step 2: Departure time <ins>is</ins> <ins>09:40**</ins><br><br><ins>Add</ins> 3 hours<ins> to 09:40:</ins><br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train **arrives at the destination at 12:40**.<br><br>---<br><br>### **Step 3: <ins>Wait</ins> <ins>time</ins> <ins>is</ins> 25 minutes**<ins><br><br>Add</ins> <ins>25</ins> <ins>minutes</ins> <ins>to 12:40:</ins><br><br>$$<br>12:40 + 0:25 = 13:05<br>$$<br><br>So,<ins> the train **starts the return journey at 13:05**</ins></td></tr></table>


<img src="WARP_5/tiny-arith.svg" alt="Token-level comparison of level 5 against STRICT for the tiny arith prompt">


</details>

<details><summary><b>tiny · code</b> — first fork at token 10 · mean KL 0.013 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (41 tokens, the chat template included):

<pre>Write a Python function fib(n) that returns the n-th Fibonacci number iteratively, with a docstring and two example calls.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 5 (ended on the limit)</th></tr>
<tr><td>Here&#x27;s a Python function `fib(n)` that <del>calculates</del> the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    Calculate the n-th Fibonacci number iteratively.<br><br>    The Fibonacci sequence is defined as:<br>    <del>fib(0)</del> = <del>0<br>    fib(1)</del> = <del>1<br>    fib(n)</del> = <del>fib(n-1)</del> + <del>fib(n-2)</del> for n &gt;= <del>2</del><br><br>    Parameters:<br>    n (int): The <del>position</del> <del>in</del> the Fibonacci <del>sequence</del> <del>(0-based</del> <del>index).</del><br><br>    Returns:<br>    int: The n-th Fibonacci number.<br><br>    <del>Examples:</del><br>    &gt;&gt;&gt; fib(0)<br>    0<br>    &gt;&gt;&gt; fib(10)<br>    55<br>    &quot;&quot;&quot;<br>    if n <del>==</del> 0:<br>        return 0<br>    elif n == 1:<br>        return 1<br><br>    a, b = 0, 1<br>    for _ in range(2, n + 1):<br>        a, b = b, a + b<br>    return b<br><br># Example calls<br>print(fib(0))   # Output: 0<br>print(fib(10))  # Output: 55<br>```<br><br>### Explanation:<br>- The</td><td>Here&#x27;s a Python function `fib(n)` that <ins>returns</ins> the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    Calculate the n-th Fibonacci number iteratively.<br><br>    The Fibonacci sequence is defined as:<br>    <ins>F(0)</ins> = <ins>0, F(1)</ins> = <ins>1, and F(n)</ins> = <ins>F(n-1)</ins> + <ins>F(n-2)</ins> for n &gt;= <ins>2.</ins><br><br>    Parameters:<br>    n (int): The <ins>index</ins> <ins>of</ins> the Fibonacci <ins>number</ins> <ins>to</ins> <ins>return.</ins><br><br>    Returns:<br>    int: The n-th Fibonacci number.<br><br>    <ins>Example:</ins><br>    &gt;&gt;&gt; fib(0)<br>    0<br>    &gt;&gt;&gt; fib(10)<br>    55<br>    &quot;&quot;&quot;<br>    if n <ins>&lt;=</ins> 0:<br>        return 0<br>    elif n == 1:<br>        return 1<br><br>    a, b = 0, 1<br>    for _ in range(2, n + 1):<br>        a, b = b, a + b<br>    return b<br><br># Example calls<br>print(fib(0))   # Output: 0<br>print(fib(10))  # Output: 55<br>```<br><br>### Explanation:<br>- The<ins> function uses an</ins></td></tr></table>


<img src="WARP_5/tiny-code.svg" alt="Token-level comparison of level 5 against STRICT for the tiny code prompt">


</details>

<details><summary><b>tiny · json</b> — first fork at token 0 · mean KL 0.064 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (52 tokens, the chat template included):

<pre>Extract the name, age and city from this sentence as a JSON object with the keys name, age and city: &quot;Maria Lopez, 34, moved to Valencia last spring.&quot;

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 5 (ended on EOS)</th></tr>
<tr><td>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td><td><ins>Here is the JSON object extracted from the sentence:<br><br></ins>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td></tr></table>


<img src="WARP_5/tiny-json.svg" alt="Token-level comparison of level 5 against STRICT for the tiny json prompt">


</details>

<details><summary><b>tiny · explain</b> — first fork at token 16 · mean KL 0.082 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (27 tokens, the chat template included):

<pre>In one paragraph, explain why the daytime sky looks blue.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 5 (ended on EOS)</th></tr>
<tr><td>The daytime sky appears blue due to a phenomenon called Rayleigh scattering, in which shorter wavelengths of light (such as blue and violet) are scattered more efficiently by the molecules<del> and small particles in Earth&#x27;s atmosphere</del> than longer wavelengths like red or yellow. Although violet light is scattered even more than blue, our eyes are more sensitive to <del>blue light,</del> and the sun emits more blue light than violet, which is why the sky appears predominantly blue during the day.</td><td>The daytime sky appears blue due to a phenomenon called Rayleigh scattering, in which<ins> sunlight interacts with the molecules and small particles in Earth&#x27;s atmosphere. When sunlight, which contains all the colors of the visible spectrum, enters the atmosphere,</ins> shorter wavelengths of light (such as blue and violet) are scattered more efficiently by the <ins>air </ins>molecules than longer wavelengths like red or yellow. Although violet light is scattered even more than blue, our eyes are more sensitive to <ins>blue,</ins> and the sun emits more blue light than violet, which is why the sky appears predominantly blue during the day.</td></tr></table>


<img src="WARP_5/tiny-explain.svg" alt="Token-level comparison of level 5 against STRICT for the tiny explain prompt">


</details>

<details><summary><b>short · fact</b> — first fork at token 9 · mean KL 0.018 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (304 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: Other than surf, what other culture is southern California home to?

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 5 (ended on EOS)</th></tr>
<tr><td>Southern California is also home to a large <del>home grown</del> skateboard culture.</td><td>Southern California is also home to a large <ins>homegrown</ins> skateboard culture.</td></tr></table>


<img src="WARP_5/short-fact.svg" alt="Token-level comparison of level 5 against STRICT for the short fact prompt">


</details>

<details><summary><b>short · arith</b> — first fork at token 5 · mean KL 0.076 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (313 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: using only the years the passage mentions, how many years separate the earliest from the latest? Show the subtraction.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 5 (ended on EOS)</th></tr>
<tr><td>The passage mentions the years <del>1988</del> and <del>1995.</del><br><br>To find the number of years that separate the earliest from the latest:<br><br><del>1995</del> - 1988 = <del>7</del> <del>years</del></td><td>The passage mentions the years <ins>**1988**</ins> and <ins>**1995**.</ins><br><br>To find the number of years that separate the earliest from the latest:<br><br><ins>**1995</ins> - 1988 = <ins>7**<br><br>So,</ins> <ins>**7 years** separate the earliest from the latest.</ins></td></tr></table>


<img src="WARP_5/short-arith.svg" alt="Token-level comparison of level 5 against STRICT for the short arith prompt">


</details>

<details><summary><b>short · code</b> — first fork at token 25 · mean KL 0.041 nats · ran to the limit</summary>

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


<table><tr><th>STRICT (ended on the limit)</th><th>level 5 (ended on the limit)</th></tr>
<tr><td>Here is the equivalent Python function for the provided Rust code, along with a docstring and an example call:<br><br>```python<br>import <del>numpy</del> <del>as</del> <del>np</del><br><br>def <del>route(score:</del> <del>np.ndarray,</del> k: int) -&gt; <del>list[tuple[int,</del> float]]:<br>    &quot;&quot;&quot;<br>    Applies softmax to the input scores, selects the top `k` indices based on the scores,<br>    and renormalizes their weights to sum to 1.Args:<br>        <del>score</del> <del>(np.ndarray):</del> <del>Array</del> of <del>scores</del> <del>for</del> <del>each</del> <del>expert.<br>        k (int): Number</del> of top <del>experts</del> to select.Returns:<br>        <del>list[tuple[int,</del> <del>float]]: List</del> of <del>tuples</del> containing <del>the</del> index and normalized <del>weight<br>                                 of the top `k` experts.</del><br>    &quot;&quot;&quot;<br>    # Apply softmax<br>    exp_scores = <del>np.exp(score</del> <del>-</del> <del>np.max(score))</del><br>    softmax_scores = <del>exp_scores</del> / <del>exp_scores.sum()<br><br>    </del># <del>Get</del> indices<del> sorted</del> by score <del>in</del> <del>descending</del> <del>order</del><br>    <del>idx</del> = <del>np.argsort(-softmax_scores)<br><br>    </del># <del>Take</del> top k indices<br>    <del>top_k_idx</del> = <del>idx[:k]<br><br>    </del># Renormalize the scores of the top k <del>experts<br>    top_k_scores = softmax_scores[top_k_idx]</del><br>    sum_top_k = <del>top_k_scores.sum()<br>    normalized_scores = top_k_scores / sum_top_k<br><br>   </del></td><td>Here is the equivalent Python function for the provided Rust code, along with a docstring and an example call:<br><br>```python<br><ins>from typing </ins>import <ins>List,</ins> <ins>Tuple<br>import</ins> <ins>math</ins><br><br>def <ins>route(scores:</ins> <ins>List[float],</ins> k: int) -&gt; <ins>List[Tuple[int,</ins> float]]:<br>    &quot;&quot;&quot;<br>    Applies softmax to the input scores, selects the top `k` indices based on the scores,<br>    and renormalizes their weights to sum to 1.Args:<br>        <ins>scores:</ins> <ins>A</ins> <ins>list</ins> of <ins>floating-point</ins> <ins>scores.<br>        k:</ins> <ins>The</ins> <ins>number</ins> of top <ins>indices</ins> to select.Returns:<br>        <ins>A</ins> <ins>list</ins> of <ins>tuples, each</ins> containing <ins>an</ins> index and <ins>its corresponding </ins>normalized <ins>score.</ins><br>    &quot;&quot;&quot;<br>    # Apply softmax<br>    exp_scores = <ins>[math.exp(s)</ins> <ins>for</ins> <ins>s in scores]<br>    sum_exp = sum(exp_scores)</ins><br>    softmax_scores = <ins>[s</ins> / <ins>sum_exp for s in exp_scores]<br>    <br>    </ins># <ins>Sort</ins> indices by score <ins>(descending),</ins> <ins>then</ins> <ins>by index (ascending)</ins><br>    <ins>indices</ins> = <ins>sorted(range(len(softmax_scores)), key=lambda i: (-softmax_scores[i], i))<br>    <br>    </ins># <ins>Keep only the</ins> top k indices<br>    <ins>top_k_indices</ins> = <ins>indices[:k]<br>    <br>    </ins># Renormalize the scores of the top k <ins>indices</ins><br>    sum_top_k = <ins>sum(softmax</ins></td></tr></table>


<img src="WARP_5/short-code.svg" alt="Token-level comparison of level 5 against STRICT for the short code prompt">


</details>

<details><summary><b>short · json</b> — first fork at token 67 · mean KL 0.030 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (323 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: list every person, place and year the passage names, as a JSON object with the keys &quot;people&quot;, &quot;places&quot; and &quot;years&quot;, each an array.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 5 (ended on EOS)</th></tr>
<tr><td>{<br>  &quot;people&quot;: [<br>    &quot;Tony Hawk&quot;,<br>    &quot;Rob Machado&quot;,<br>    &quot;Tim Curran&quot;,<br>    &quot;Bobby Martinez&quot;,<br>    &quot;Pat O&#x27;Connell&quot;,<br>    &quot;Dane Reynolds&quot;,<br>    &quot;Chris Ward&quot;,<br>    &quot;Shaun White&quot;<br>  ],<br>  &quot;places&quot;: [<br>    &quot;Southern California&quot;,<br>    <del>&quot;Volcom&quot;,<br>    &quot;Quiksilver&quot;,<br>    &quot;No Fear&quot;,<br>    &quot;RVCA&quot;,<br>    &quot;Body Glove&quot;,<br>    </del>&quot;Trestles&quot;,<br>    &quot;Rincon&quot;,<br>    &quot;The Wedge&quot;,<br>    &quot;Huntington Beach&quot;,<br>    &quot;Malibu&quot;,<br>    &quot;Oahu&quot;,<br>    <del>&quot;X Games&quot;,<br>    &quot;Boost Mobile Pro&quot;,<br>    &quot;U.S. Open of Surfing&quot;,<br>    &quot;Transpacific Yacht Race&quot;,<br>    </del>&quot;Los Angeles&quot;,<br>    &quot;Hawaii&quot;,<br>    &quot;San Diego Yacht <del>Club&quot;,<br>    &quot;America&#x27;s Cup&quot;</del><br>  ],<br>  &quot;years&quot;: [<br>    &quot;1988&quot;,<br>    &quot;1995&quot;<br>  ]<br>}</td><td>{<br>  &quot;people&quot;: [<br>    &quot;Tony Hawk&quot;,<br>    &quot;Rob Machado&quot;,<br>    &quot;Tim Curran&quot;,<br>    &quot;Bobby Martinez&quot;,<br>    &quot;Pat O&#x27;Connell&quot;,<br>    &quot;Dane Reynolds&quot;,<br>    &quot;Chris Ward&quot;,<br>    &quot;Shaun White&quot;<br>  ],<br>  &quot;places&quot;: [<br>    &quot;Southern California&quot;,<br>    &quot;Trestles&quot;,<br>    &quot;Rincon&quot;,<br>    &quot;The Wedge&quot;,<br>    &quot;Huntington Beach&quot;,<br>    &quot;Malibu&quot;,<br>    &quot;Oahu&quot;,<br>    &quot;Los Angeles&quot;,<br>    &quot;Hawaii&quot;,<br>    &quot;San Diego Yacht <ins>Club&quot;</ins><br>  ],<br>  &quot;years&quot;: [<br>    &quot;1988&quot;,<br>    &quot;1995&quot;<br>  ]<br>}</td></tr></table>


<img src="WARP_5/short-json.svg" alt="Token-level comparison of level 5 against STRICT for the short json prompt">


</details>

<details><summary><b>short · explain</b> — first fork at token 12 · mean KL 0.071 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (308 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: explain the main point of the passage to a twelve-year-old, in one paragraph.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 5 (ended on EOS)</th></tr>
<tr><td>The main point of the passage is that Southern California is a <del>big</del> place for <del>people who love </del>extreme sports <del>like surfing, skateboarding, </del>and <del>snowboarding.</del> <del>There</del> <del>are</del> <del>lots</del> of famous <del>athletes</del> <del>who live there,</del> and <del>it&#x27;s</del> <del>also</del> <del>home</del> <del>to</del> some of the best places to surf and <del>do</del> <del>other</del> <del>exciting</del> <del>sports.</del> Plus, Southern California is important for <del>yachting</del> <del>too,</del> <del>with</del> big <del>races and events happening there. It&#x27;s like a special place where lots of cool sports happen and where many famous athletes come from.</del></td><td>The main point of the passage is that Southern California is a <ins>really cool</ins> place for extreme sports and <ins>big</ins> <ins>events.</ins> <ins>It&#x27;s</ins> <ins>where a lot</ins> of famous <ins>surfers,</ins> <ins>skateboarders,</ins> and <ins>snowboarders</ins> <ins>live,</ins> <ins>and</ins> <ins>it has</ins> some of the best places to surf <ins>in the world. There are also big competitions like the X Games </ins>and <ins>the</ins> <ins>U.S.</ins> <ins>Open</ins> <ins>of Surfing.</ins> Plus,<ins> it&#x27;s a big spot for yachting, with important races like the Transpacific Yacht Race and the America&#x27;s Cup. So,</ins> Southern California is <ins>a super </ins>important<ins> place</ins> for <ins>people</ins> <ins>who</ins> <ins>love action sports and</ins> big <ins>adventures!</ins></td></tr></table>


<img src="WARP_5/short-explain.svg" alt="Token-level comparison of level 5 against STRICT for the short explain prompt">


</details>


## Still to come

These prompts are in the set but not yet captured at this level:

- medium: `medium-fact`, `medium-arith`, `medium-json`, `medium-explain`, `medium-code`
- long: `long-needle`, `long-summarise`, `long-answer`, `long-records`, `long-review`
- very long: `very_long-needle`, `very_long-summarise`, `very_long-answer`, `very_long-records`, `very_long-review`

