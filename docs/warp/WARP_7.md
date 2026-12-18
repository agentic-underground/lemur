# WARP level 7 (`prune`) — beta: misses its perplexity bar at build `0afac1b`; it ships as beta until a fix lands

Level 7 has two perplexity bars. On short prompts its bar is +9%, and it misses it, as the sense rail below shows. On long documents its bar is +13.5%, and it passes there.

Qwen3-30B-A3B on an RTX 3090 · lemur `ea8b2443dafd68082957537ab3a687376087e69a` · sidecar sha256 `78dba981162a…` · greedy, 256 response tokens, the chat template as a user sees it · STRICT is the reference. Generated from the capture records; regenerated, never edited.

What the sidecar applied, in lemur's words on every run:

- `lemur: --warp-speed=7: each token runs 6 of its experts a MoE layer, 48 layers corrected by the sidecar's LDA`
- `lemur: --warp-speed=7: each prompt token keeps its own int8 scale: the sidecar's static scales (act.clip) make some answers loop; --warp-clip turns them on`

**10 of 25 prompts so far: tiny and short. Medium, long and very long are still to come.** This page is rebuilt as each tier lands.

## The science — level 7 (`prune`)

From level 7 the gearbox removes things on purpose. Each MoE layer keeps a calibrated list of its
75% most useful experts, judged by router-weighted activation, and routing chooses only among those.
The prompt's rerouting budget rises to 6%. The design also zeroes the smallest quarter of each
layer's activations in decode (TEAL), but that gear is **held, off unless `--warp-teal`**: on the
0.6B it made 6 of 69 answers loop. This is where exact-answer scores are expected to begin to fall,
and where the rail's red line, no degenerate output ever, matters most.

**G24 · expert pruning by a calibrated keep-list** — *algorithmically lossy*

The keep-list holds 96 of each layer's 128 experts; a pruned expert is never routed to, copied or
run. [gearbox · G24][g24]

**G24 · activation sparsity (TEAL, 25%)** — *algorithmically lossy*, held unless `--warp-teal`

```math
\tilde{a}_i = a_i \cdot \mathbb{1}\big[\,|a_i| \ge \tau_p\,\big], \qquad
\Pr\big(|a_i| < \tau_p\big) = p = 0.25
```

CPU decode only.

**G08 · rerouting budget rises to 6%** — *algorithmically lossy*

```math
\sum_{(r,e) \in \mathcal{D}} g_{r,e} \le \beta \sum_{r,e} g_{r,e}, \qquad \beta = 6\%
```

[gearbox · G08][g08]

**Rail floor:** agreement ≥ 85%, perplexity ≤ +9%, exact answers ≥ 36 of 40, needles ≥ 9 of 10,
zero degenerate outputs. [gearbox · level 7][level]

[g24]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[g08]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[level]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#level-7--prune

## Speed

![WARP level 7 against STRICT and the rivals](WARP_7-speed.svg)

These bars are one run each, so they are indicative: the 240- and 1,064-token rows on lemur's main of 2026-12-17, the two long documents on main of 2026-12-18. At 240 and 1,064 prompt tokens level 7 decodes 113.3 and 106.2 tok/s against STRICT's 104.2 and 97.7, its first token 1.55 against 2.14 s and 1.78 against 2.50 s. At 65,486 tokens its first token comes 43.1 s after ready against STRICT's 82.3 s, and it decodes 55.4 against 40.6 tok/s. On the 121,808-token document its first token comes 116.9 s after ready against 204.3 s, and it decodes 41.0 against 28.0 tok/s.

On this card the f16 cache fits beside every layer and the experts at both long documents, so lemur writes no planar int8 cache and decodes from the f16 cache: level 7's planar decode is not in these bars. Its 240- and 1,064-token bars ran on a sidecar without the routing calibration (sha256 `8a49baa4…`), so they do not show the routing the examples below ran with; they are interim until level 7 is timed again on one sidecar.

## Sense rail

`AGREE 95.25% (teacher-forced) · PPL +26.326% ± 6.204% SE over 17841 tokens, judged at 1.645 SE: +36.532% (bar +9.00%) · EXACT 39 of 40 (lost 1; STRICT right on 31) · needles 10 of 10 · DEGENERATE 0 of 65 · FAIL (failed: ppl) · excused first-token near-tie: f03 (0.48 nats) · excused first-token near-tie: n07 (0.03 nats) · excused first-token near-tie: n09 (0.12 nats) · excused first-token near-tie: n10 (0.14 nats)`

The rail ran at lemur `0afac1b`, not at the build these examples were captured with.

The rail's placement: --vram 48 --vram-experts 21, TUNE's sidecar.

## What it switches on

lemur's banner from a later build than these examples, verbatim:

- lemur: --warp-speed=7: each token runs 6 of its experts a MoE layer, 48 layers corrected by the sidecar&#x27;s LDA
- lemur: --warp-speed=7: pruned — 48 MoE layers route among the 96 of 128 experts their keep-lists keep (REAP)
- lemur: --warp-speed is on, level 7: cheaper arithmetic (on the card, the prompt multiplies int8 per row and per token, and prompt and decode take the card&#x27;s fast exp, reciprocal root and divide in the norms, swiglu and attention), and the text can differ from the default&#x27;s
- lemur: --warp-speed=7: each prompt token keeps its own int8 scale: the sidecar&#x27;s static scales (act.clip) make some answers loop; --warp-clip turns them on
- lemur: --warp-speed=7: the 4-bit experts (15.2 GiB) stream from [the sidecar, sha256 78dba981162a…] onto the card as they are chosen, and stay

## Over these examples

| measure | value |
|---|---|
| examples | 10, 0 refused |
| teacher-forced top-1 agreement | 85.6% of 1,246 tokens |
| KL(STRICT‖level) a token, nats | mean 0.5463 · median 0.0002 · p95 3.1039 |
| free-running text identical to STRICT's | 1 of 10 |
| first fork, where they fork | median token 13 · earliest 5 · latest 36 |
| token-edit similarity to STRICT | mean 0.603 |
| length against STRICT | mean 0.97× |
| ended on EOS | 7 of 10 (STRICT: 7 of 10) |

A fork at token *k* means the first *k* tokens of the two free-running texts were the same.

## Examples

<details><summary><b>tiny · fact</b> — first fork at token 13 · mean KL 1.184 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (34 tokens, the chat template included):

<pre>What is the chemical symbol for the element tungsten? Answer with the symbol and one sentence.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 7 (ended on EOS)</th></tr>
<tr><td>The chemical symbol for the element tungsten is **W**.Tungsten is <del>a metallic element</del> known <del>for</del> its <del>high</del> <del>melting</del> <del>point</del> <del>and</del> <del>used</del> <del>in</del> <del>applications</del> <del>like light bulb filaments and alloys.</del></td><td>The chemical symbol for the element tungsten is **W**.Tungsten is <ins>also</ins> known <ins>as wolfram, but</ins> its <ins>symbol</ins> <ins>is</ins> <ins>derived</ins> <ins>from</ins> <ins>its</ins> <ins>old</ins> <ins>name</ins> <ins>&quot;wolfram.&quot;</ins></td></tr></table>


<img src="WARP_7/tiny-fact.svg" alt="Token-level comparison of level 7 against STRICT for the tiny fact prompt">


</details>

<details><summary><b>tiny · arith</b> — first fork at token 26 · mean KL 0.044 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (73 tokens, the chat template included):

<pre>A train leaves at 09:40 and covers 237 km at 79 km/h. It waits 25 minutes, then returns the same 237 km at 90 km/h. At what time is it back? Show each step.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 7 (ended on the limit)</th></tr>
<tr><td>Let&#x27;s break this down step by step to find out **when the train is back**.<br><br>---<br><br>### **Step 1: <del>Time</del> taken to go 237 km at 79 km/h**<br><br>We use the formula:<br><br>$$<br>\text{Time} = \frac{\text{Distance}}{\text{Speed}}<br>$$<br><br>$$<br>\text{Time} = \frac{237 \text{ km}}{79 \text{ km/h}} = 3 \text{ hours}<br>$$<br><br>So, the train takes **3 hours** to travel <del>the </del>237 km.<br><br>---<br><br>### **Step 2: <del>Departure</del> time <del>and</del> <del>arrival</del> <del>time</del> at <del>destination**</del><br><br><del>- **Departure time**: 09:40<br>- **Travel time**:</del> 3 <del>hours</del><br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train **arrives at <del>the</del> destination at 12:40**.<br><br>---<br><br>### **Step 3: <del>Waiting</del> <del>time**</del><br><br>The train <del>**waits</del> <del>25</del> minutes** at the destination.<br><br>$$<br>12:40 + <del>0:25</del> <del>= 13:05<br>$$<br><br>So,</del></td><td>Let&#x27;s break this down step by step to find out **when the train is back**.<br><br>---<br><br>### **Step 1: <ins>Calculate the time</ins> taken to go 237 km at 79 km/h**<br><br>We use the formula:<br><br>$$<br>\text{Time} = \frac{\text{Distance}}{\text{Speed}}<br>$$<br><br>$$<br>\text{Time} = \frac{237 \text{ km}}{79 \text{ km/h}} = 3 \text{ hours}<br>$$<br><br>So, the train takes **3 hours** to travel 237 km.<br><br>---<br><br>### **Step 2: <ins>Add this</ins> time <ins>to</ins> <ins>the</ins> <ins>departure time**<br><br>The train departs</ins> at <ins>**09:40**.</ins><br><br><ins>Adding</ins> 3 <ins>hours:</ins><br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train **arrives at <ins>its</ins> destination at 12:40**.<br><br>---<br><br>### **Step 3: <ins>Add</ins> <ins>the 25-minute wait**</ins><br><br>The train <ins>waits</ins> <ins>**25</ins> minutes** at the destination.<br><br><ins>Adding 25 minutes to 12:40:<br><br></ins>$$<br>12:40 + <ins>25</ins> <ins>\text</ins></td></tr></table>


<img src="WARP_7/tiny-arith.svg" alt="Token-level comparison of level 7 against STRICT for the tiny arith prompt">


</details>

<details><summary><b>tiny · code</b> — first fork at token 10 · mean KL 1.260 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (41 tokens, the chat template included):

<pre>Write a Python function fib(n) that returns the n-th Fibonacci number iteratively, with a docstring and two example calls.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 7 (ended on the limit)</th></tr>
<tr><td>Here&#x27;s a Python function `fib(n)` that <del>calculates</del> the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    <del>Calculate</del> the n-th Fibonacci number <del>iteratively.<br><br>    </del>The Fibonacci sequence <del>is</del> <del>defined</del> <del>as:</del><br>    <del>fib(0)</del> <del>= 0<br>    fib(1) = 1<br>    fib(n) = fib(n-1) + fib(n-2) for n &gt;= 2<br><br>    Parameters:<br>    n (int): The position in</del> the <del>Fibonacci </del>sequence<del> (0-based index).<br><br>    Returns:<br>    int: The n-th Fibonacci number.<br><br>    Examples:<br>    &gt;&gt;&gt; fib(0)<br>    0<br>    &gt;&gt;&gt; fib(10)<br>    55<br>    &quot;&quot;&quot;</del><br>    if n == 0:<br>        return 0<br>    elif n == 1:<br>        return 1<del><br><br>    a,</del> <del>b</del> = <del>0, 1<br>    for _ in range(2, n</del> + <del>1):</del><br>        <del>a,</del> <del>b</del> <del>=</del> <del>b,</del> a <del>+</del> <del>b<br>    return</del> <del>b<br><br># Example calls</del><br><del>print(fib(0))   # Output: 0<br>print(fib(10))  # Output: 55<br>```<br><br>### Explanation:<br>- The</del></td><td>Here&#x27;s a Python function `fib(n)` that <ins>returns</ins> the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    <ins>Returns</ins> the n-th Fibonacci number <ins>using an iterative approach.<br>    </ins>The Fibonacci sequence <ins>starts</ins> <ins>with</ins> <ins>0, 1, 1, 2, 3, 5, 8, ...</ins><br>    <ins>&quot;&quot;&quot;<br>    #</ins> <ins>Initialize</ins> the sequence<br>    if n == 0:<br>        return 0<br>    elif n == 1:<br>        return 1<ins><br>    #</ins> <ins>Use iteration to compute the sequence<br>    else:<br>        # Start from the second index and build up<br>        # This is a simple iterative approach<br>        # Note: This is not the most efficient for large n, but it&#x27;s straightforward<br>        # for small values of n<br>        # We can use a loop to build the sequence<br>        # However, for a single value, we can compute it directly<br>        # For the sake of iteration, we&#x27;ll use a simple approach<br>        # Compute the Fibonacci number using the formula: fib(n)</ins> = <ins>fib(n-1)</ins> + <ins>fib(n-2)</ins><br>        <ins>#</ins> <ins>But</ins> <ins>since</ins> <ins>we&#x27;re only computing one value, we&#x27;ll use</ins> a <ins>simple</ins> <ins>recursive-like</ins> <ins>approach</ins><br></td></tr></table>


<img src="WARP_7/tiny-code.svg" alt="Token-level comparison of level 7 against STRICT for the tiny code prompt">


</details>

<details><summary><b>tiny · json</b> — identical to STRICT · mean KL 0.003 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (52 tokens, the chat template included):

<pre>Extract the name, age and city from this sentence as a JSON object with the keys name, age and city: &quot;Maria Lopez, 34, moved to Valencia last spring.&quot;

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 7 (ended on EOS)</th></tr>
<tr><td>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td><td>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td></tr></table>


<img src="WARP_7/tiny-json.svg" alt="Token-level comparison of level 7 against STRICT for the tiny json prompt">


</details>

<details><summary><b>tiny · explain</b> — first fork at token 13 · mean KL 0.098 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (27 tokens, the chat template included):

<pre>In one paragraph, explain why the daytime sky looks blue.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 7 (ended on EOS)</th></tr>
<tr><td>The daytime sky appears blue due to a phenomenon called Rayleigh <del>scattering,</del> in <del>which</del> <del>shorter</del> wavelengths of <del>light</del> <del>(such</del> as blue and <del>violet)</del> are scattered more efficiently<del> by the molecules and small particles in Earth&#x27;s atmosphere</del> than longer wavelengths like red <del>or</del> yellow. Although violet light is scattered even more than blue, our eyes are more sensitive to <del>blue light,</del> and the sun emits more blue light than violet, which is why the sky appears predominantly blue during the day.</td><td>The daytime sky appears blue due to a phenomenon called Rayleigh <ins>scattering. When sunlight enters Earth&#x27;s atmosphere, it collides with gas molecules and tiny particles</ins> in <ins>the</ins> <ins>air. Shorter</ins> wavelengths of <ins>light,</ins> <ins>such</ins> as blue and <ins>violet,</ins> are scattered more efficiently than longer wavelengths like red <ins>and</ins> yellow. Although violet light is scattered even more than blue, our eyes are more sensitive to <ins>blue,</ins> and the sun emits more blue light than violet, which is why the sky appears predominantly blue during the day.</td></tr></table>


<img src="WARP_7/tiny-explain.svg" alt="Token-level comparison of level 7 against STRICT for the tiny explain prompt">


</details>

<details><summary><b>short · fact</b> — first fork at token 9 · mean KL 0.219 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (304 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: Other than surf, what other culture is southern California home to?

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 7 (ended on EOS)</th></tr>
<tr><td>Southern California is also home to a large <del>home grown</del> skateboard culture.</td><td>Southern California is also home to a large <ins>homegrown</ins> skateboard culture.</td></tr></table>


<img src="WARP_7/short-fact.svg" alt="Token-level comparison of level 7 against STRICT for the short fact prompt">


</details>

<details><summary><b>short · arith</b> — first fork at token 17 · mean KL 0.327 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (313 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: using only the years the passage mentions, how many years separate the earliest from the latest? Show the subtraction.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 7 (ended on EOS)</th></tr>
<tr><td>The passage mentions the years 1988 and 1995.<br><br><del>To</del> <del>find the number of years that separate the earliest from the latest:<br><br></del>1995 - 1988 = 7 <del>years</del></td><td>The passage mentions the years 1988 and 1995.<br><br><ins>Subtraction:</ins> 1995 - 1988 = 7 <ins>years.</ins></td></tr></table>


<img src="WARP_7/short-arith.svg" alt="Token-level comparison of level 7 against STRICT for the short arith prompt">


</details>

<details><summary><b>short · code</b> — first fork at token 8 · mean KL 1.003 nats · ran to the limit</summary>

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


<table><tr><th>STRICT (ended on the limit)</th><th>level 7 (ended on the limit)</th></tr>
<tr><td>Here is the equivalent Python function for the <del>provided</del> Rust code, along with a docstring and an example call:<br><br>```python<br><del>import numpy as np<br><br></del>def <del>route(score:</del> <del>np.ndarray, k: int) -&gt; list[tuple[int, float]]:</del><br>    &quot;&quot;&quot;<br>    Applies <del>softmax</del> <del>to</del> <del>the</del> <del>input</del> scores, <del>selects</del> the top <del>`k` indices based on the</del> scores,and renormalizes <del>their</del> <del>weights</del> to sum to 1.<br><br>    <del>Args:<br>        score</del> <del>(np.ndarray):</del> <del>Array</del> <del>of</del> scores <del>for</del> <del>each</del> <del>expert.<br>        k</del> <del>(int):</del> <del>Number of top experts to select.<br><br>    Returns:<br>        list[tuple[int, float]]: List of tuples containing the index and normalized weight<br>                                 of</del> the top <del>`k`</del> <del>experts.<br>    &quot;&quot;&quot;</del><br>    # <del>Apply</del> <del>softmax<br>    exp_scores</del> <del>=</del> <del>np.exp(score</del> <del>-</del> <del>np.max(score))<br>    softmax_scores</del> <del>=</del> <del>exp_scores</del> <del>/</del> <del>exp_scores.sum()</del><br><br>    # <del>Get</del> <del>indices</del> <del>sorted</del> <del>by</del> <del>score</del> in descending order<br>    <del>idx</del> = <del>np.argsort(-softmax_scores)</del><br><br>    # <del>Take top k indices<br>    top_k_idx = idx[:k]<br><br>    # Renormalize the scores of</del> the top k <del>experts</del><br>    top_k_scores = <del>softmax_scores[top_k_idx]<br>    sum_top_k = top_k_scores.sum()<br>    normalized_scores = top_k_scores / sum_top_k<br><br>   </del></td><td>Here is the equivalent Python function for the <ins>given</ins> Rust code, along with a docstring and an example call:<br><br>```python<br>def <ins>route(scores,</ins> <ins>k):</ins><br>    &quot;&quot;&quot;<br>    Applies <ins>a</ins> <ins>softmax-like</ins> <ins>selection</ins> <ins>over expert</ins> scores, <ins>keeps</ins> the top <ins>k</ins> scores,and renormalizes <ins>them</ins> <ins>to sum to 1.<br>    &quot;&quot;&quot;<br>    # Example: route([0.1, 0.3, 0.6], 2) should return a list of the top 2 scores normalized</ins> to sum to 1.<br><br>    <ins>#</ins> <ins>Implementation</ins> <ins>steps:<br>    #</ins> <ins>1. Sort the</ins> scores <ins>in</ins> <ins>descending</ins> <ins>order.<br>    #</ins> <ins>2.</ins> <ins>Select</ins> the top <ins>k</ins> <ins>scores.</ins><br>    # <ins>3.</ins> <ins>Normalize</ins> <ins>the</ins> <ins>selected</ins> <ins>scores</ins> <ins>so</ins> <ins>their</ins> <ins>sum</ins> <ins>is</ins> <ins>1.</ins><br><br>    # <ins>Note:</ins> <ins>This</ins> <ins>is</ins> <ins>a</ins> <ins>simplified version of the original Rust function, as Python lacks direct equivalents for some Rust constructs.<br>    #       The actual implementation may vary slightly depending on the exact behavior of the original function.<br><br>    # Implementation:<br>    import numpy as np<br>    from scipy.stats import softmax<br><br>    # However, for simplicity, here&#x27;s a basic version:<br><br>    # Sort the scores</ins> in descending order<br>    <ins>sorted_scores</ins> = <ins>sorted(scores, descending=True)</ins><br><br>    # <ins>Select</ins> the top k <ins>scores</ins><br>    top_k_scores = <ins>sorted_scores[:k</ins></td></tr></table>


<img src="WARP_7/short-code.svg" alt="Token-level comparison of level 7 against STRICT for the short code prompt">


</details>

<details><summary><b>short · json</b> — first fork at token 5 · mean KL 0.017 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (323 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: list every person, place and year the passage names, as a JSON object with the keys &quot;people&quot;, &quot;places&quot; and &quot;years&quot;, each an array.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 7 (ended on EOS)</th></tr>
<tr><td>{<br>  &quot;people&quot;: <del>[<br>    &quot;Tony</del> Hawk&quot;,&quot;Rob Machado&quot;,&quot;Tim Curran&quot;,&quot;Bobby Martinez&quot;,&quot;Pat O&#x27;Connell&quot;,&quot;Dane Reynolds&quot;,&quot;Chris Ward&quot;,&quot;Shaun <del>White&quot;<br>  ],</del><br>  &quot;places&quot;: <del>[<br>    &quot;Southern</del> California&quot;,&quot;Volcom&quot;,&quot;Quiksilver&quot;,&quot;No Fear&quot;,&quot;RVCA&quot;,&quot;Body Glove&quot;,&quot;Trestles&quot;,&quot;Rincon&quot;,&quot;The Wedge&quot;,&quot;Huntington Beach&quot;,&quot;Malibu&quot;,<del><br>    &quot;Oahu&quot;,<br>    </del>&quot;X Games&quot;,&quot;Boost Mobile Pro&quot;,&quot;U.S. Open of Surfing&quot;,&quot;Transpacific Yacht Race&quot;,&quot;Los Angeles&quot;,&quot;Hawaii&quot;,&quot;San Diego Yacht Club&quot;,&quot;America&#x27;s <del>Cup&quot;<br>  ],</del><br>  &quot;years&quot;: <del>[<br>    &quot;1988&quot;,<br>    &quot;1995&quot;<br>  ]</del><br>}</td><td>{<br>  &quot;people&quot;: <ins>[&quot;Tony</ins> Hawk&quot;,&quot;Rob Machado&quot;,&quot;Tim Curran&quot;,&quot;Bobby Martinez&quot;,&quot;Pat O&#x27;Connell&quot;,&quot;Dane Reynolds&quot;,&quot;Chris Ward&quot;,&quot;Shaun <ins>White&quot;],</ins><br>  &quot;places&quot;: <ins>[&quot;Southern</ins> California&quot;,&quot;Volcom&quot;,&quot;Quiksilver&quot;,&quot;No Fear&quot;,&quot;RVCA&quot;,&quot;Body Glove&quot;,&quot;Trestles&quot;,&quot;Rincon&quot;,&quot;The Wedge&quot;,&quot;Huntington Beach&quot;,&quot;Malibu&quot;,&quot;X Games&quot;,&quot;Boost Mobile Pro&quot;,&quot;U.S. Open of Surfing&quot;,&quot;Transpacific Yacht Race&quot;,&quot;Los Angeles&quot;,&quot;Hawaii&quot;,&quot;San Diego Yacht Club&quot;,&quot;America&#x27;s <ins>Cup&quot;],</ins><br>  &quot;years&quot;: <ins>[&quot;1988&quot;, &quot;1995&quot;]</ins><br>}</td></tr></table>


<img src="WARP_7/short-json.svg" alt="Token-level comparison of level 7 against STRICT for the short json prompt">


</details>

<details><summary><b>short · explain</b> — first fork at token 36 · mean KL 0.178 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (308 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: explain the main point of the passage to a twelve-year-old, in one paragraph.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 7 (ended on EOS)</th></tr>
<tr><td>The main point of the passage is that Southern California is a big place for people who love extreme sports like surfing, skateboarding, and snowboarding. There are lots of famous athletes <del>who</del> <del>live</del> there, and it&#x27;s also home to some of the best places to surf and <del>do</del> <del>other</del> <del>exciting</del> <del>sports.</del> Plus, <del>Southern</del> <del>California</del> <del>is</del> <del>important</del> for <del>yachting too,</del> with <del>big</del> races and events happening <del>there.</del> <del>It&#x27;s</del> like a <del>special place where lots of</del> cool <del>sports happen and where many famous athletes come from.</del></td><td>The main point of the passage is that Southern California is a big place for people who love extreme sports like surfing, skateboarding, and snowboarding. There are lots of famous athletes <ins>and</ins> <ins>companies</ins> there, and it&#x27;s also home to some of the best places to surf and <ins>even</ins> <ins>big</ins> <ins>events</ins> <ins>like the X Games.</ins> Plus, <ins>it&#x27;s</ins> <ins>a</ins> <ins>big</ins> <ins>spot</ins> for <ins>yachting,</ins> with <ins>important</ins> races and events happening <ins>there</ins> <ins>too. So, if you</ins> like <ins>action sports and adventure, Southern California is </ins>a <ins>really</ins> cool <ins>place!</ins></td></tr></table>


<img src="WARP_7/short-explain.svg" alt="Token-level comparison of level 7 against STRICT for the short explain prompt">


</details>


## Still to come

These prompts are in the set but not yet captured at this level:

- medium: `medium-fact`, `medium-arith`, `medium-json`, `medium-explain`, `medium-code`
- long: `long-needle`, `long-summarise`, `long-answer`, `long-records`, `long-review`
- very long: `very_long-needle`, `very_long-summarise`, `very_long-answer`, `very_long-records`, `very_long-review`

