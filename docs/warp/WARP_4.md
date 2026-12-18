# WARP level 4 (`route6`) — beta: misses its no-loop bar at build `58a8fc9`; it ships as beta until a fix lands

Qwen3-30B-A3B on an RTX 3090 · lemur `ea8b2443dafd68082957537ab3a687376087e69a` · sidecar sha256 `78dba981162a…` · greedy, 256 response tokens, the chat template as a user sees it · STRICT is the reference. Generated from the capture records; regenerated, never edited.

What the sidecar applied, in lemur's words on every run:

- `lemur: --warp-speed=4: each token runs 6 of its experts a MoE layer, 48 layers corrected by the sidecar's LDA`
- `lemur: --warp-speed=4: each prompt token keeps its own int8 scale: the sidecar's static scales (act.clip) make some answers loop; --warp-clip turns them on`

**10 of 25 prompts so far: tiny and short. Medium, long and very long are still to come.** This page is rebuilt as each tier lands.

## The science — level 4 (`route6`)

Level 4 is the first level that changes *which* experts run, not only how precisely. Each token now
consults six experts instead of eight, with a small fitted correction for the two it no longer
hears; and inside a prompt, experts that only a few tokens want, and want weakly, are dropped and
those tokens use their next choice. Nothing here is rounding: these are algorithmic changes, and
from here on the rail has to judge each level on the 30B.

**G08 · tail-expert rerouting at a gate-mass budget** — *algorithmically lossy*

```math
\max\ |\mathcal{D}| \quad \text{s.t.} \quad
\sum_{(r,e) \in \mathcal{D}} g_{r,e} \le \beta \sum_{r,e} g_{r,e}, \qquad
g_{r,e} > 0.2 \Rightarrow (r,e) \notin \mathcal{D}, \qquad \beta = 1\%
```

A dropped expert is neither copied nor run; each affected token takes its best expert among those
the chunk keeps and renormalises. A gate above 0.2 is never overridden. Prompt chunks only.
[gearbox · G08][g08]

**G09 · six experts a token, with a linear correction** — *algorithmically lossy*

```math
y_k = \sum_{e \in \operatorname{top}k} \frac{g_e}{\sum_{e' \in \operatorname{top}k} g_{e'}}\, f_e(h),
\qquad \tilde{y} = a_\ell \odot y_k + b_\ell, \qquad k = 6
```

The correction is fitted per layer and per dimension, offline, to the difference from k = 8, and is
applied on the CPU and the card, in the prompt and in decode. A run with no fitted sidecar says it
is uncorrected. [gearbox · G09][g09]

**G19 · add, norm and rounding fused with a static clip scale** — *data-lossy*, where the sidecar
carries clips, and held by default: lemur keeps each prompt token's own int8 scale, because the
sidecar's static scales make some answers loop, and only `--warp-clip` turns them on. These pages
show the default. [gearbox · level 4][level]

**Rail floor:** agreement ≥ 93%, perplexity ≤ +2.5%, exact answers ≥ 38 of 40, needles ≥ 9 of 10,
zero degenerate outputs.

[g08]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[g09]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[level]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#level-4--route6

## Speed

![WARP level 4 against STRICT and the rivals](WARP_4-speed.svg)

These bars are one run each, so they are indicative: the 240- and 1,064-token rows on lemur's main of 2026-12-17, the two long documents on main of 2026-12-18. At 240 and 1,064 prompt tokens level 4 decodes 112.6 and 92.1 tok/s against STRICT's 104.2 and 97.7, its first token 1.74 against 2.14 s and 2.02 against 2.50 s. At 65,486 tokens its first token comes 54.5 s after ready against STRICT's 82.3 s, and it decodes 45.2 against 40.6 tok/s. On the 121,808-token document its first token comes 140.9 s after ready against 204.3 s, and it decodes 30.7 against 28.0 tok/s.

On this card the f16 cache fits beside every layer and the experts at both long documents, so lemur writes no planar int8 cache and decodes from the f16 cache: level 4's planar decode is not in these bars. Its 240- and 1,064-token bars ran on a sidecar without the routing calibration (sha256 `8a49baa4…`), so they do not show the routing the examples below ran with; they are interim until level 4 is timed again on one sidecar.

## Sense rail

`AGREE 97.56% (teacher-forced) · PPL -0.368% ± 0.353% SE over 17841 tokens, judged at 1.645 SE: +0.212% (bar +2.50%) · EXACT 39 of 40 (lost 1; STRICT right on 40) · needles 10 of 10 · DEGENERATE 2 of 65 · FAIL (failed: degenerate) · excused first-token near-tie: n07 (0.03 nats) · excused first-token near-tie: n08 (0.44 nats) · excused first-token near-tie: n09 (0.12 nats) · excused first-token near-tie: n10 (0.14 nats)`

The rail ran at lemur `58a8fc9`, not at the build these examples were captured with.

The rail's placement: --vram 48 --vram-experts 21, TUNE's sidecar.

## What it switches on

lemur's banner from a later build than these examples, verbatim:

- lemur: --warp-speed=4: each token runs 6 of its experts a MoE layer, 48 layers corrected by the sidecar&#x27;s LDA
- lemur: --warp-speed is on, level 4: cheaper arithmetic (on the card, the prompt multiplies int8 per row and per token, and prompt and decode take the card&#x27;s fast exp, reciprocal root and divide in the norms, swiglu and attention), and the text can differ from the default&#x27;s
- lemur: --warp-speed=4: each prompt token keeps its own int8 scale: the sidecar&#x27;s static scales (act.clip) make some answers loop; --warp-clip turns them on

## Over these examples

| measure | value |
|---|---|
| examples | 10, 0 refused |
| teacher-forced top-1 agreement | 97.1% of 1,323 tokens |
| KL(STRICT‖level) a token, nats | mean 0.0308 · median 0.0000 · p95 0.1019 |
| free-running text identical to STRICT's | 1 of 10 |
| first fork, where they fork | median token 16 · earliest 4 · latest 128 |
| token-edit similarity to STRICT | mean 0.796 |
| length against STRICT | mean 1.05× |
| ended on EOS | 7 of 10 (STRICT: 7 of 10) |

A fork at token *k* means the first *k* tokens of the two free-running texts were the same.

## Examples

<details><summary><b>tiny · fact</b> — first fork at token 4 · mean KL 0.024 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (34 tokens, the chat template included):

<pre>What is the chemical symbol for the element tungsten? Answer with the symbol and one sentence.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 4 (ended on EOS)</th></tr>
<tr><td>The chemical symbol for<del> the element</del> tungsten is **W**. Tungsten is a metallic element known for its high melting point and used in applications like light bulb filaments and alloys.</td><td>The chemical symbol for tungsten is **W**. Tungsten is a metallic element known for its high melting point and used in applications like light bulb filaments and alloys.</td></tr></table>


<img src="WARP_4/tiny-fact.svg" alt="Token-level comparison of level 4 against STRICT for the tiny fact prompt">


</details>

<details><summary><b>tiny · arith</b> — first fork at token 83 · mean KL 0.007 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (73 tokens, the chat template included):

<pre>A train leaves at 09:40 and covers 237 km at 79 km/h. It waits 25 minutes, then returns the same 237 km at 90 km/h. At what time is it back? Show each step.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 4 (ended on the limit)</th></tr>
<tr><td>Let&#x27;s break this down step by step to find out **when the train is back**.<br><br>---<br><br>### **Step 1: Time taken to go 237 km at 79 km/h**<br><br>We use the formula:<br><br>$$<br>\text{Time} = \frac{\text{Distance}}{\text{Speed}}<br>$$<br><br>$$<br>\text{Time} = <del>\frac{237 \text{ km}}{79 \text{ km/h}}</del> = 3 \text{ hours}<br>$$<br><br>So, the train takes **3 hours** to travel <del>the </del>237 km.<br><br>---<br><br>### **Step 2: Departure time <del>and</del> <del>arrival time at destination**</del><br><br><del>- **Departure time**: 09:40<br>- **Travel time**:</del> 3 hours<br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train **arrives at the destination at 12:40**.<br><br>---<br><br>### **Step 3: <del>Waiting</del> <del>time**<br><br>The</del> <del>train **waits</del> 25 minutes** <del>at</del> <del>the</del> <del>destination.</del><br><br>$$<br>12:40 + 0:25 = 13:05<br>$$<br><br>So,</td><td>Let&#x27;s break this down step by step to find out **when the train is back**.<br><br>---<br><br>### **Step 1: Time taken to go 237 km at 79 km/h**<br><br>We use the formula:<br><br>$$<br>\text{Time} = \frac{\text{Distance}}{\text{Speed}}<br>$$<br><br>$$<br>\text{Time} = <ins>\frac{237}{79}</ins> = 3 \text{ hours}<br>$$<br><br>So, the train takes **3 hours** to travel 237 km.<br><br>---<br><br>### **Step 2: Departure time <ins>is</ins> <ins>09:40**</ins><br><br><ins>Add</ins> 3 hours<ins> to 09:40:</ins><br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train **arrives at the destination at 12:40**.<br><br>---<br><br>### **Step 3: <ins>Wait</ins> <ins>time</ins> <ins>is</ins> 25 minutes**<ins><br><br>Add</ins> <ins>25</ins> <ins>minutes</ins> <ins>to 12:40:</ins><br><br>$$<br>12:40 + 0:25 = 13:05<br>$$<br><br>So,<ins> the train **starts the return journey at 13:05**</ins></td></tr></table>


<img src="WARP_4/tiny-arith.svg" alt="Token-level comparison of level 4 against STRICT for the tiny arith prompt">


</details>

<details><summary><b>tiny · code</b> — first fork at token 128 · mean KL 0.009 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (41 tokens, the chat template included):

<pre>Write a Python function fib(n) that returns the n-th Fibonacci number iteratively, with a docstring and two example calls.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 4 (ended on the limit)</th></tr>
<tr><td>Here&#x27;s a Python function `fib(n)` that calculates the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    Calculate the n-th Fibonacci number iteratively.<br><br>    The Fibonacci sequence is defined as:<br>    fib(0) = 0<br>    fib(1) = 1<br>    fib(n) = fib(n-1) + fib(n-2) for n &gt;= 2<br><br>    Parameters:<br>    n (int): The position in the Fibonacci sequence (0-based index).<br><br>    Returns:<br>    int: The n-th Fibonacci number.<br><br>    <del>Examples:</del><br>    &gt;&gt;&gt; fib(0)<br>    0<br>    &gt;&gt;&gt; fib(10)<br>    55<br>    &quot;&quot;&quot;<br>    if n == 0:<br>        return 0<br>    elif n == 1:<br>        return 1<br><br>    a, b = 0, 1<br>    for _ in range(2, n + 1):<br>        a, b = b, a + b<br>    return b<br><br># Example calls<br>print(fib(0))   # Output: 0<br>print(fib(10))  # Output: 55<br>```<br><br>### Explanation:<br>- The</td><td>Here&#x27;s a Python function `fib(n)` that calculates the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    Calculate the n-th Fibonacci number iteratively.<br><br>    The Fibonacci sequence is defined as:<br>    fib(0) = 0<br>    fib(1) = 1<br>    fib(n) = fib(n-1) + fib(n-2) for n &gt;= 2<br><br>    Parameters:<br>    n (int): The position in the Fibonacci sequence (0-based index).<br><br>    Returns:<br>    int: The n-th Fibonacci number.<br><br>    <ins>Example:</ins><br>    &gt;&gt;&gt; fib(0)<br>    0<br>    &gt;&gt;&gt; fib(10)<br>    55<br>    &quot;&quot;&quot;<br>    if n == 0:<br>        return 0<br>    elif n == 1:<br>        return 1<br><br>    a, b = 0, 1<br>    for _ in range(2, n + 1):<br>        a, b = b, a + b<br>    return b<br><br># Example calls<br>print(fib(0))   # Output: 0<br>print(fib(10))  # Output: 55<br>```<br><br>### Explanation:<br>- The</td></tr></table>


<img src="WARP_4/tiny-code.svg" alt="Token-level comparison of level 4 against STRICT for the tiny code prompt">


</details>

<details><summary><b>tiny · json</b> — identical to STRICT · mean KL 0.009 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (52 tokens, the chat template included):

<pre>Extract the name, age and city from this sentence as a JSON object with the keys name, age and city: &quot;Maria Lopez, 34, moved to Valencia last spring.&quot;

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 4 (ended on EOS)</th></tr>
<tr><td>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td><td>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td></tr></table>


<img src="WARP_4/tiny-json.svg" alt="Token-level comparison of level 4 against STRICT for the tiny json prompt">


</details>

<details><summary><b>tiny · explain</b> — first fork at token 16 · mean KL 0.039 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (27 tokens, the chat template included):

<pre>In one paragraph, explain why the daytime sky looks blue.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 4 (ended on EOS)</th></tr>
<tr><td>The daytime sky appears blue due to a phenomenon called Rayleigh scattering, in which <del>shorter</del> <del>wavelengths</del> <del>of light (such as blue and violet) are scattered more efficiently by</del> the molecules and small particles in Earth&#x27;s <del>atmosphere</del> than longer wavelengths like red or yellow. Although violet light <del>is</del> <del>scattered even more than blue,</del> our eyes are more sensitive to <del>blue light,</del> and the sun emits more blue light than violet, which is why the sky appears predominantly blue during the day.</td><td>The daytime sky appears blue due to a phenomenon called Rayleigh scattering, in which <ins>sunlight</ins> <ins>interacts</ins> <ins>with</ins> the molecules and small particles in Earth&#x27;s <ins>atmosphere. Shorter wavelengths of light, such as blue and violet, are scattered more efficiently by the air molecules</ins> than longer wavelengths like red or yellow. Although <ins>both blue and </ins>violet light <ins>are</ins> <ins>scattered,</ins> our eyes are more sensitive to <ins>blue,</ins> and the sun emits more blue light than violet, which is why the sky appears predominantly blue during the day.</td></tr></table>


<img src="WARP_4/tiny-explain.svg" alt="Token-level comparison of level 4 against STRICT for the tiny explain prompt">


</details>

<details><summary><b>short · fact</b> — first fork at token 9 · mean KL 0.071 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (304 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: Other than surf, what other culture is southern California home to?

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 4 (ended on EOS)</th></tr>
<tr><td>Southern California is also home to a large <del>home grown</del> skateboard culture.</td><td>Southern California is also home to a large <ins>homegrown</ins> skateboard culture.</td></tr></table>


<img src="WARP_4/short-fact.svg" alt="Token-level comparison of level 4 against STRICT for the short fact prompt">


</details>

<details><summary><b>short · arith</b> — first fork at token 4 · mean KL 0.148 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (313 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: using only the years the passage mentions, how many years separate the earliest from the latest? Show the subtraction.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 4 (ended on EOS)</th></tr>
<tr><td>The passage mentions the <del>years</del> 1988 <del>and 1995.</del><br><br>To find the number of years that separate the earliest from the <del>latest:</del><br><br>1995 - 1988 = 7 years</td><td>The passage mentions the <ins>following years:<br><br>-</ins> 1988<ins><br>-</ins> <ins>1995</ins><br><br>To find the number of years that separate the earliest from the <ins>latest, we subtract the earliest year from the latest year:</ins><br><br>1995 - 1988 = 7 years</td></tr></table>


<img src="WARP_4/short-arith.svg" alt="Token-level comparison of level 4 against STRICT for the short arith prompt">


</details>

<details><summary><b>short · code</b> — first fork at token 32 · mean KL 0.029 nats · ran to the limit</summary>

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


<table><tr><th>STRICT (ended on the limit)</th><th>level 4 (ended on the limit)</th></tr>
<tr><td>Here is the equivalent Python function for the provided Rust code, along with a docstring and an example call:<br><br>```python<br>import numpy as np<br><br>def <del>route(score:</del> np.ndarray, k: int) -&gt; list[tuple[int, float]]:<br>    &quot;&quot;&quot;<br>    Applies softmax to the input scores, selects the top `k` indices based on the scores,<br>    and renormalizes their weights to sum to 1.<del><br><br>    Args:<br>        score</del> (np.ndarray): Array of scores for each expert.k (int): Number of top experts to select.Returns:<del><br>        list[tuple[int,</del> <del>float]]: List</del> of <del>tuples</del> <del>containing</del> <del>the</del> index and normalized <del>weight<br>                                 of the top `k` experts.</del><br>    &quot;&quot;&quot;<br>    # Apply softmax<br>    exp_scores = <del>np.exp(score</del> - <del>np.max(score))</del><br>    softmax_scores = exp_scores / exp_scores.sum()# Get indices sorted by score in descending order<br>    <del>idx</del> = np.argsort(-softmax_scores)# Take top k indices<br>    <del>top_k_idx</del> = <del>idx[:k]<br><br>    </del># Renormalize the scores of the top k <del>experts</del><br>    <del>top_k_scores</del> = <del>softmax_scores[top_k_idx]</del><br>    <del>sum_top_k</del> = <del>top_k_scores.sum()</del><br>    normalized_scores = <del>top_k_scores</del> / <del>sum_top_k<br><br>   </del></td><td>Here is the equivalent Python function for the provided Rust code, along with a docstring and an example call:<br><br>```python<br>import numpy as np<br><br>def <ins>route(scores:</ins> np.ndarray, k: int) -&gt; list[tuple[int, float]]:<br>    &quot;&quot;&quot;<br>    Applies softmax to the input scores, selects the top `k` indices based on the scores,<br>    and renormalizes their weights to sum to 1.<ins><br>    <br>    Parameters:<br>    - scores</ins> (np.ndarray): Array of scores for each expert.<ins><br>    - </ins>k (int): Number of top experts to select.Returns:<ins><br>    -</ins> <ins>list</ins> of <ins>tuples:</ins> <ins>Each</ins> <ins>tuple contains an</ins> index and <ins>its corresponding </ins>normalized <ins>score.</ins><br>    &quot;&quot;&quot;<br>    # Apply softmax<br>    exp_scores = <ins>np.exp(scores</ins> - <ins>np.max(scores))  # Numerically stable softmax</ins><br>    softmax_scores = exp_scores / exp_scores.sum()# Get indices sorted by score in descending order<br>    <ins>sorted_indices</ins> = np.argsort(-softmax_scores)# Take top k indices<br>    <ins>top_k_indices</ins> = <ins>sorted_indices[:k]<br>    <br>    </ins># Renormalize the scores of the top k <ins>indices</ins><br>    <ins>top_scores</ins> = <ins>softmax_scores[top_k_indices]</ins><br>    <ins>sum_top</ins> = <ins>top_scores.sum()</ins><br>    normalized_scores = <ins>top_scores</ins> / <ins>sum_top<br>    <br>   </ins></td></tr></table>


<img src="WARP_4/short-code.svg" alt="Token-level comparison of level 4 against STRICT for the short code prompt">


</details>

<details><summary><b>short · json</b> — first fork at token 124 · mean KL 0.030 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (323 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: list every person, place and year the passage names, as a JSON object with the keys &quot;people&quot;, &quot;places&quot; and &quot;years&quot;, each an array.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 4 (ended on EOS)</th></tr>
<tr><td>{<br>  &quot;people&quot;: [<br>    &quot;Tony Hawk&quot;,<br>    &quot;Rob Machado&quot;,<br>    &quot;Tim Curran&quot;,<br>    &quot;Bobby Martinez&quot;,<br>    &quot;Pat O&#x27;Connell&quot;,<br>    &quot;Dane Reynolds&quot;,<br>    &quot;Chris Ward&quot;,<br>    &quot;Shaun White&quot;<br>  ],<br>  &quot;places&quot;: [<br>    &quot;Southern California&quot;,<br>    &quot;Volcom&quot;,<br>    &quot;Quiksilver&quot;,<br>    &quot;No Fear&quot;,<br>    &quot;RVCA&quot;,<br>    &quot;Body Glove&quot;,<br>    &quot;Trestles&quot;,<br>    &quot;Rincon&quot;,<br>    &quot;The Wedge&quot;,<br>    &quot;Huntington Beach&quot;,<br>    &quot;Malibu&quot;,<br>    <del>&quot;Oahu&quot;,<br>    </del>&quot;X Games&quot;,<br>    &quot;Boost Mobile Pro&quot;,<br>    &quot;U.S. Open of Surfing&quot;,<br>    &quot;Transpacific Yacht Race&quot;,<br>    &quot;Los Angeles&quot;,<br>    &quot;Hawaii&quot;,<br>    &quot;San Diego Yacht Club&quot;,<br>    &quot;America&#x27;s Cup&quot;<br>  ],<br>  &quot;years&quot;: [<br>    &quot;1988&quot;,<br>    &quot;1995&quot;<br>  ]<br>}</td><td>{<br>  &quot;people&quot;: [<br>    &quot;Tony Hawk&quot;,<br>    &quot;Rob Machado&quot;,<br>    &quot;Tim Curran&quot;,<br>    &quot;Bobby Martinez&quot;,<br>    &quot;Pat O&#x27;Connell&quot;,<br>    &quot;Dane Reynolds&quot;,<br>    &quot;Chris Ward&quot;,<br>    &quot;Shaun White&quot;<br>  ],<br>  &quot;places&quot;: [<br>    &quot;Southern California&quot;,<br>    &quot;Volcom&quot;,<br>    &quot;Quiksilver&quot;,<br>    &quot;No Fear&quot;,<br>    &quot;RVCA&quot;,<br>    &quot;Body Glove&quot;,<br>    &quot;Trestles&quot;,<br>    &quot;Rincon&quot;,<br>    &quot;The Wedge&quot;,<br>    &quot;Huntington Beach&quot;,<br>    &quot;Malibu&quot;,<br>    &quot;X Games&quot;,<br>    &quot;Boost Mobile Pro&quot;,<br>    &quot;U.S. Open of Surfing&quot;,<br>    &quot;Transpacific Yacht Race&quot;,<br>    &quot;Los Angeles&quot;,<br>    &quot;Hawaii&quot;,<br>    &quot;San Diego Yacht Club&quot;,<br>    &quot;America&#x27;s Cup&quot;<br>  ],<br>  &quot;years&quot;: [<br>    &quot;1988&quot;,<br>    &quot;1995&quot;<br>  ]<br>}</td></tr></table>


<img src="WARP_4/short-json.svg" alt="Token-level comparison of level 4 against STRICT for the short json prompt">


</details>

<details><summary><b>short · explain</b> — first fork at token 12 · mean KL 0.070 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (308 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: explain the main point of the passage to a twelve-year-old, in one paragraph.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 4 (ended on EOS)</th></tr>
<tr><td>The main point of the passage is that Southern California is a <del>big</del> place for <del>people who love </del>extreme sports <del>like surfing, skateboarding, </del>and <del>snowboarding.</del> <del>There</del> <del>are</del> <del>lots</del> of famous <del>athletes</del> <del>who live there,</del> and <del>it&#x27;s</del> <del>also</del> <del>home</del> <del>to</del> some of the best places to surf and <del>do</del> <del>other</del> <del>exciting</del> <del>sports.</del> Plus, Southern California is important for <del>yachting</del> <del>too,</del> <del>with</del> big <del>races and events happening there. It&#x27;s like a special place where lots of cool sports happen and where many famous athletes come from.</del></td><td>The main point of the passage is that Southern California is a <ins>really cool</ins> place for extreme sports and <ins>big</ins> <ins>events.</ins> <ins>It&#x27;s</ins> <ins>where a lot</ins> of famous <ins>surfers,</ins> <ins>skateboarders,</ins> and <ins>snowboarders</ins> <ins>live,</ins> <ins>and</ins> <ins>it has</ins> some of the best places to surf <ins>in the world. There are also big competitions like the X Games </ins>and <ins>the</ins> <ins>U.S.</ins> <ins>Open</ins> <ins>of Surfing.</ins> Plus,<ins> it&#x27;s a big spot for yachting, with important races like the Transpacific Yacht Race and even the America&#x27;s Cup. So,</ins> Southern California is <ins>super </ins>important for <ins>people</ins> <ins>who</ins> <ins>love action sports and</ins> big <ins>adventures!</ins></td></tr></table>


<img src="WARP_4/short-explain.svg" alt="Token-level comparison of level 4 against STRICT for the short explain prompt">


</details>


## Still to come

These prompts are in the set but not yet captured at this level:

- medium: `medium-fact`, `medium-arith`, `medium-json`, `medium-explain`, `medium-code`
- long: `long-needle`, `long-summarise`, `long-answer`, `long-records`, `long-review`
- very long: `very_long-needle`, `very_long-summarise`, `very_long-answer`, `very_long-records`, `very_long-review`

