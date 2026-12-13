# WARP level 8 (`route4`) — beta: misses its perplexity bar and its no-loop bar at build `4bc2834`; it ships as beta until a fix lands

Qwen3-30B-A3B on an RTX 3090 · lemur `ea8b2443dafd68082957537ab3a687376087e69a` · sidecar sha256 `78dba981162a…` · greedy, 256 response tokens, the chat template as a user sees it · STRICT is the reference. Generated from the capture records; regenerated, never edited.

What the sidecar applied, in lemur's words on every run:

- `lemur: --warp-speed=8: each token runs 4 of its experts a MoE layer, 48 layers corrected by the sidecar's LDA`
- `lemur: --warp-speed=8: each prompt token keeps its own int8 scale: the sidecar's static scales (act.clip) make some answers loop; --warp-clip turns them on`
- `lemur: --warp-speed=8: the projections stay level 7's int8: the sidecar's 4-bit projections (proj.q4h), which make some answers loop, are off unless --warp-q4h; the experts' 4-bit rows and top-k routing are as the level has them`

**10 of 25 prompts so far: tiny and short. Medium, long and very long are still to come.** This page is rebuilt as each tier lands.

## The science — level 8 (`route4`)

Level 8 halves the experts each token consults: four of eight, with the same kind of fitted
correction as level 4's six. The design also turns the attention projections into 4-bit numbers
after a Hadamard rotation, but that gear is **held, off unless `--warp-q4h` or `--warp-a16`**: on the
0.6B it cost 17% in perplexity and made some answers loop. **So on these pages the card runs level
7's arithmetic with four experts a token.**

**G09 · four experts a token, with a linear correction** — *algorithmically lossy*

```math
y_k = \sum_{e \in \operatorname{top}k} \frac{g_e}{\sum_{e' \in \operatorname{top}k} g_{e'}}\, f_e(h),
\qquad \tilde{y} = a_\ell \odot y_k + b_\ell, \qquad k = 4
```

Without the correction, four experts is the design's red line. [gearbox · G09][g09]

**G23 · 4-bit projections after a Hadamard rotation** — *data-lossy*, held unless asked

```math
W x = (W H^{\top})(H x), \qquad H H^{\top} = I, \qquad
H_{2n} = \frac{1}{\sqrt{2}} \begin{pmatrix} H_n & H_n \\ H_n & -H_n \end{pmatrix}
```

A rotation spreads an outlier of size m to m/√n in every coordinate, so the 4-bit step
Δ = 2‖Hx‖∞ / 15 is far finer than it would be on the unturned row. [gearbox · G23][g23]

**Rail floor:** agreement ≥ 80%, perplexity ≤ +14%, exact answers ≥ 35 of 40, needles ≥ 8 of 10,
zero degenerate outputs. [gearbox · level 8][level]

[g09]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[g23]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#6-lane-items--highest-expected-seconds-first
[level]: https://github.com/agentic-underground/lemur/blob/main/docs/WARP_GEARBOX.md#level-8--route4

## Speed

![WARP level 8 against STRICT and the rivals](WARP_8-speed.svg)

## Sense rail

`AGREE 93.53% (teacher-forced) · PPL +37.371% ± 6.925% SE over 17841 tokens, judged at 1.645 SE: +48.762% (bar +14.00%) · EXACT 38 of 40 (lost 2; STRICT right on 40) · needles 10 of 10 · DEGENERATE 3 of 65 · FAIL (failed: ppl, degenerate) · excused first-token near-tie: cache (0.12 nats)`

The rail ran at lemur `4bc2834`, not at the build these examples were captured with.

The line above is the rail's own line, verbatim (LONG, witness 0 of 122 level calls failing).

The rail's placement: --vram 48 --vram-experts 8 --experts-file none on TUNE's m30/l8 model and sidecar (the pages' example placement); the level reads its prompt at lemur's default chunk, STRICT at --prompt-chunk 16.

It replaces an earlier verdict, at build `5c86a86`: `AGREE 93.41% (teacher-forced) · PPL +37.658% ± 7.151% SE over 17841 tokens, judged at 1.645 SE: +49.421% (bar +14.00%) · EXACT 38 of 40 (lost 2; STRICT right on 31) · needles 10 of 10 · DEGENERATE 2 of 65 · FAIL (failed: ppl, degenerate) · excused first-token near-tie: cache (0.12 nats)`

The rail excuses 11 items, each for the reason it gives:

- cache: first-token near-tie: the level left STRICT at token 0, where STRICT leads its second choice by only 0.12 nats
- days 1-32: STRICT, run on from the level's first divergent token (0), trips the same checks, so the trip is not the level's: 4-gram repeated 10 times; distinct-2 0.18 under half of STRICT's 0.83; zlib ratio 5.10 over 1.5x STRICT's 1.80
- days 1-40 = race prompt_of(40): STRICT, run on from the level's first divergent token (0), trips the same checks, so the trip is not the level's: 4-gram repeated 14 times; distinct-2 0.17 under half of STRICT's 0.77; zlib ratio 6.56 over 1.5x STRICT's 1.88
- days 200-230: STRICT, run on from the level's first divergent token (0), trips the same checks, so the trip is not the level's: 4-gram repeated 11 times; distinct-2 0.12 under half of STRICT's 0.66; zlib ratio 6.69 over 1.5x STRICT's 1.83
- f02: STRICT, run on from the level's first divergent token (2), trips the same checks, so the trip is not the level's: zlib ratio 1.56 over 1.5x STRICT's 1.04
- n02: STRICT, run on from the level's first divergent token (0), trips the same checks, so the trip is not the level's: 4-gram repeated 4 times
- race prompt_of(20): STRICT, run on from the level's first divergent token (0), trips the same checks, so the trip is not the level's: 4-gram repeated 6 times; distinct-2 0.28 under half of STRICT's 0.80; zlib ratio 4.00 over 1.5x STRICT's 1.81
- race prompt_of(30): STRICT, run on from the level's first divergent token (0), trips the same checks, so the trip is not the level's: 4-gram repeated 10 times; distinct-2 0.37 under half of STRICT's 0.81; zlib ratio 2.97 over 1.5x STRICT's 1.77
- remember 4417, 30 days: STRICT, run on from the level's first divergent token (1), trips the same checks, so the trip is not the level's: distinct-2 0.12 under half of STRICT's 0.35; zlib ratio 7.38 over 1.5x STRICT's 3.52
- remember 90210, 10 days: STRICT, run on from the level's first divergent token (0), trips the same checks, so the trip is not the level's: 4-gram repeated 6 times; distinct-2 0.36 under half of STRICT's 0.73; zlib ratio 3.41 over 1.5x STRICT's 1.85
- remember 90210, 30 days: STRICT, run on from the level's first divergent token (0), trips the same checks, so the trip is not the level's: 4-gram repeated 6 times; zlib ratio 3.41 over 1.5x STRICT's 1.97

## What it switches on

lemur's banner, verbatim:

- lemur: --warp-speed is on, level 8: cheaper arithmetic (on a card, the prompt multiplies int8 per row and per token, from level 3 with int8 attention scores over an f16 cache, and prompt and decode take the card&#x27;s fast exp, reciprocal root and divide in the norms, swiglu and attention; on the CPU, the prompt takes a cheaper softmax, from level 2 int8 rows, and from level 3 int8 attention scores), and the text can differ from the default&#x27;s
- lemur: --warp-speed=8: each prompt token keeps its own int8 scale: the sidecar&#x27;s static scales (act.clip) make some answers loop; --warp-clip turns them on
- lemur: --warp-speed=8: each token runs 4 of its experts a MoE layer, 48 layers corrected by the sidecar&#x27;s LDA
- lemur: --warp-speed=8: pruned — 48 MoE layers route among the 96 of 128 experts their keep-lists keep (REAP)
- lemur: --warp-speed=8: the 4-bit experts (15.2 GiB) stream from [the sidecar, sha256 78dba981162a…] onto the card as they are chosen, and stay
- lemur: --warp-speed=8: the projections stay level 7&#x27;s int8: the sidecar&#x27;s 4-bit projections (proj.q4h), which make some answers loop, are off unless --warp-q4h; the experts&#x27; 4-bit rows and top-k routing are as the level has them

On the 30B the prompt's attention stays in half precision; lemur's 8-bit attention runs only where it was measured to win, which so far is the 0.6B, or when asked with --warp-int8-attn.

This sidecar has no proj.q4h section; lemur names the held gear without checking it is present.

lemur's banner from build 17a398e names only the gears that run; these examples were captured at ea8b244.

## Over these examples

| measure | value |
|---|---|
| examples | 10, 0 refused |
| teacher-forced top-1 agreement | 86.5% of 1,244 tokens |
| KL(STRICT‖level) a token, nats | mean 0.4468 · median 0.0003 · p95 2.7114 |
| free-running text identical to STRICT's | 0 of 10 |
| first fork, where they fork | median token 9 · earliest 0 · latest 16 |
| token-edit similarity to STRICT | mean 0.467 |
| length against STRICT | mean 1.06× |
| ended on EOS | 8 of 10 (STRICT: 7 of 10) |

A fork at token *k* means the first *k* tokens of the two free-running texts were the same.

## Examples

<details><summary><b>tiny · fact</b> — first fork at token 13 · mean KL 0.484 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (34 tokens, the chat template included):

<pre>What is the chemical symbol for the element tungsten? Answer with the symbol and one sentence.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 8 (ended on EOS)</th></tr>
<tr><td>The chemical symbol for the element tungsten is **W**.Tungsten is <del>a</del> <del>metallic</del> <del>element</del> <del>known</del> <del>for</del> its <del>high</del> <del>melting</del> <del>point</del> <del>and</del> <del>used</del> <del>in</del> <del>applications like light bulb filaments and alloys.</del></td><td>The chemical symbol for the element tungsten is **W**.Tungsten is <ins>named</ins> <ins>after</ins> <ins>the</ins> <ins>German</ins> <ins>word &quot;wolfram,&quot; and</ins> its <ins>symbol</ins> <ins>comes</ins> <ins>from</ins> <ins>the</ins> <ins>Latin</ins> <ins>name</ins> <ins>&quot;Wolframium.&quot;</ins></td></tr></table>


<img src="WARP_8/tiny-fact.svg" alt="Token-level comparison of level 8 against STRICT for the tiny fact prompt">


</details>

<details><summary><b>tiny · arith</b> — first fork at token 3 · mean KL 0.133 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (73 tokens, the chat template included):

<pre>A train leaves at 09:40 and covers 237 km at 79 km/h. It waits 25 minutes, then returns the same 237 km at 90 km/h. At what time is it back? Show each step.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 8 (ended on the limit)</th></tr>
<tr><td>Let&#x27;s break <del>this</del> <del>down</del> step by <del>step to find out **when the train is back**.</del><br><br>---<br><br>### **Step 1: <del>Time</del> taken to <del>go</del> 237 km at 79 km/h**<br><br><del>We</del> <del>use</del> <del>the</del> <del>formula:</del><br><br>$$<br>\text{Time} = <del>\frac{\text{Distance}}{\text{Speed}}<br>$$<br><br>$$<br>\text{Time} = \frac{237 \text{ km}}{79 \text{ km/h}}</del> = 3 \text{ hours}<br>$$<br><br>So, the train takes **3 hours** to travel the <del>237 km.</del><br><br>---<br><br>### **Step 2: <del>Departure</del> <del>time and</del> arrival time at destination**<br><br><del>-</del> <del>**Departure</del> <del>time**:</del> <del>09:40<br>-</del> <del>**Travel time**:</del> 3 <del>hours</del><br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train <del>**arrives</del> at the destination at <del>12:40**.</del><br><br>---<br><br>### **Step 3: <del>Waiting</del> <del>time**</del><br><br>The train <del>**waits</del> <del>25</del> minutes** at the destination.<br><br>$$<br>12:40 + <del>0:25</del> <del>=</del> <del>13:05<br>$$<br><br>So,</del></td><td>Let&#x27;s break <ins>down</ins> <ins>the problem</ins> step by <ins>step.</ins><br><br>---<br><br>### **Step 1: <ins>Calculate the time</ins> taken to <ins>travel</ins> 237 km at 79 km/h**<br><br><ins>**Distance**</ins> <ins>=</ins> <ins>237</ins> <ins>km  <br>**Speed** = 79 km/h  <br>**Time = Distance ÷ Speed**</ins><br><br>$$<br>\text{Time} = <ins>\frac{237}{79}</ins> = 3 \text{ hours}<ins> \, 0 \text{ minutes} \, (exactly 3 hours)</ins><br>$$<br><br>So, the train takes **3 hours** to travel <ins>to </ins>the <ins>destination.</ins><br><br>---<br><br>### **Step 2: <ins>Determine</ins> <ins>the</ins> arrival time at <ins>the </ins>destination**<br><br><ins>The</ins> <ins>train</ins> <ins>departs</ins> <ins>at</ins> <ins>**09:40**.<br><br>Add</ins> 3 <ins>hours:</ins><br><br>$$<br>09:40 + 3 \text{ hours} = 12:40<br>$$<br><br>So, the train <ins>arrives</ins> at the destination at <ins>**12:40**.</ins><br><br>---<br><br>### **Step 3: <ins>Add</ins> <ins>the 25-minute wait**</ins><br><br>The train <ins>waits</ins> <ins>for **25</ins> minutes** at the destination.<br><br><ins>Add 25 minutes to **12:40**:<br><br></ins>$$<br>12:40 + <ins>25</ins> <ins>\text{</ins> <ins>minutes</ins></td></tr></table>


<img src="WARP_8/tiny-arith.svg" alt="Token-level comparison of level 8 against STRICT for the tiny arith prompt">


</details>

<details><summary><b>tiny · code</b> — first fork at token 10 · mean KL 0.958 nats · ran to the limit</summary>

**Source:** written for this page · licence CC0

**Prompt** (41 tokens, the chat template included):

<pre>Write a Python function fib(n) that returns the n-th Fibonacci number iteratively, with a docstring and two example calls.

/no_think</pre>


<table><tr><th>STRICT (ended on the limit)</th><th>level 8 (ended on the limit)</th></tr>
<tr><td>Here&#x27;s a Python function `fib(n)` that <del>calculates</del> the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    <del>Calculate</del> the n-th Fibonacci number <del>iteratively.<br><br>    </del>The Fibonacci sequence <del>is</del> <del>defined</del> <del>as:</del><br>    <del>fib(0)</del> <del>= 0<br>    fib(1) = 1<br>    fib(n) = fib(n-1) + fib(n-2) for n &gt;= 2<br><br>    Parameters:<br>    n (int): The position in</del> the <del>Fibonacci </del>sequence<del> (0-based index).<br><br>    Returns:</del><br>    <del>int:</del> The n-th Fibonacci <del>number.<br><br>    Examples:<br>    &gt;&gt;&gt;</del> <del>fib(0)<br>    0<br>    &gt;&gt;&gt;</del> <del>fib(10)<br>    55<br>    &quot;&quot;&quot;<br>    if</del> n <del>==</del> <del>0:<br>        return</del> 0<del><br>    elif</del> <del>n</del> <del>== 1:<br>        return</del> 1<del><br><br>    a,</del> <del>b</del> = 0, <del>1</del><br>    for <del>_</del> <del>in</del> <del>range(2,</del> <del>n</del> + <del>1):<br>        a,</del> <del>b</del> <del>=</del> <del>b,</del> a <del>+</del> <del>b</del><br>    return <del>b</del><br><br><del># Example calls<br>print(fib(0))   # Output: 0<br>print(fib(10))  # Output: 55<br>```<br><br>### Explanation:<br>- The</del></td><td>Here&#x27;s a Python function `fib(n)` that <ins>returns</ins> the n-th Fibonacci number iteratively, along with a docstring and two example calls:<br><br>```python<br>def fib(n):<br>    &quot;&quot;&quot;<br>    <ins>Returns</ins> the n-th Fibonacci number <ins>using an iterative approach.<br>    </ins>The Fibonacci sequence <ins>starts</ins> <ins>with</ins> <ins>0, 1, 1, 2, 3, 5, ...</ins><br>    <ins>&quot;&quot;&quot;<br>    #</ins> <ins>Initialize</ins> the sequence<br>    <ins>#</ins> The n-th Fibonacci <ins>number</ins> <ins>is</ins> <ins>defined as the number at position</ins> n <ins>in</ins> <ins>the sequence<br>    # where the sequence starts with</ins> 0 <ins>(index</ins> <ins>0),</ins> 1 <ins>(index 1), etc.<br>    # For example, fib(0)</ins> = 0, <ins>fib(1) = 1, fib(2) = 1, fib(3) = 2, etc.<br><br>    # To compute it iteratively, we can use a loop to build the sequence</ins><br>    <ins># However, </ins>for <ins>efficiency,</ins> <ins>we</ins> <ins>can</ins> <ins>directly compute the value using the formula:<br>    # F(n) = F(n-1)</ins> + <ins>F(n-2)<br>    #</ins> <ins>But</ins> <ins>for</ins> <ins>simplicity, we&#x27;ll use</ins> a <ins>loop</ins> <ins>to build the sequence up to n<br><br>    # Initialize a list of Fibonacci numbers up to n</ins><br>    <ins># Then </ins>return <ins>the n-th number</ins><br><br></td></tr></table>


<img src="WARP_8/tiny-code.svg" alt="Token-level comparison of level 8 against STRICT for the tiny code prompt">


</details>

<details><summary><b>tiny · json</b> — first fork at token 0 · mean KL 0.064 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (52 tokens, the chat template included):

<pre>Extract the name, age and city from this sentence as a JSON object with the keys name, age and city: &quot;Maria Lopez, 34, moved to Valencia last spring.&quot;

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 8 (ended on EOS)</th></tr>
<tr><td>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td><td><ins>Here is the JSON object extracted from the sentence:<br><br></ins>```json<br>{<br>  &quot;name&quot;: &quot;Maria Lopez&quot;,<br>  &quot;age&quot;: 34,<br>  &quot;city&quot;: &quot;Valencia&quot;<br>}<br>```</td></tr></table>


<img src="WARP_8/tiny-json.svg" alt="Token-level comparison of level 8 against STRICT for the tiny json prompt">


</details>

<details><summary><b>tiny · explain</b> — first fork at token 13 · mean KL 0.290 nats · EOS</summary>

**Source:** written for this page · licence CC0

**Prompt** (27 tokens, the chat template included):

<pre>In one paragraph, explain why the daytime sky looks blue.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 8 (ended on EOS)</th></tr>
<tr><td>The daytime sky appears blue due to a phenomenon called Rayleigh <del>scattering,</del> in <del>which</del> <del>shorter</del> wavelengths of <del>light</del> <del>(such</del> as blue and <del>violet)</del> <del>are scattered</del> more <del>efficiently by the molecules and small particles in Earth&#x27;s atmosphere</del> than longer wavelengths like red <del>or</del> yellow. Although violet light <del>is scattered</del> even more than blue, our eyes are more sensitive to <del>blue light,</del> and the sun emits more blue light than <del>violet,</del> <del>which</del> <del>is</del> <del>why</del> the sky appears predominantly blue during the day.</td><td>The daytime sky appears blue due to a phenomenon called Rayleigh <ins>scattering. When sunlight enters Earth&#x27;s atmosphere, it collides with gas molecules and tiny particles</ins> in <ins>the</ins> <ins>air. Shorter</ins> wavelengths of <ins>light,</ins> <ins>such</ins> as blue and <ins>violet,</ins> <ins>scatter</ins> more <ins>effectively</ins> than longer wavelengths like red <ins>and</ins> yellow. Although violet light <ins>scatters</ins> even more than blue, our eyes are more sensitive to <ins>blue,</ins> and the sun emits more blue light than <ins>violet.</ins> <ins>As</ins> <ins>a</ins> <ins>result,</ins> the sky appears predominantly blue during the day.<ins> This scattering effect is most noticeable when the sun is high in the sky, making the blue light more visible from all directions.</ins></td></tr></table>


<img src="WARP_8/tiny-explain.svg" alt="Token-level comparison of level 8 against STRICT for the tiny explain prompt">


</details>

<details><summary><b>short · fact</b> — first fork at token 0 · mean KL 0.838 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (304 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: Other than surf, what other culture is southern California home to?

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 8 (ended on EOS)</th></tr>
<tr><td><del>Southern</del> California is<del> also</del> home to a large <del>home</del> <del>grown skateboard</del> culture.</td><td><ins>Other than surf, southern</ins> California is home to a large <ins>homegrown</ins> <ins>skateboarding</ins> culture.</td></tr></table>


<img src="WARP_8/short-fact.svg" alt="Token-level comparison of level 8 against STRICT for the short fact prompt">


</details>

<details><summary><b>short · arith</b> — first fork at token 16 · mean KL 0.257 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (313 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: using only the years the passage mentions, how many years separate the earliest from the latest? Show the subtraction.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 8 (ended on EOS)</th></tr>
<tr><td>The passage mentions the years 1988 and 1995.<del><br><br>To</del> <del>find the number of years that separate the earliest from the latest:<br><br></del>1995 - 1988 = 7 <del>years</del></td><td>The passage mentions the years 1988 and 1995.<ins> <br><br>Subtraction:</ins> 1995 - 1988 = 7 <ins>years.</ins></td></tr></table>


<img src="WARP_8/short-arith.svg" alt="Token-level comparison of level 8 against STRICT for the short arith prompt">


</details>

<details><summary><b>short · code</b> — first fork at token 8 · mean KL 0.647 nats · EOS</summary>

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


<table><tr><th>STRICT (ended on the limit)</th><th>level 8 (ended on EOS)</th></tr>
<tr><td>Here is the equivalent Python function for the <del>provided</del> Rust code, along with a docstring and an example call:<br><br>```python<br><del>import numpy as np<br><br></del>def <del>route(score:</del> <del>np.ndarray, k: int) -&gt; list[tuple[int, float]]:</del><br>    &quot;&quot;&quot;<br>    <del>Applies softmax to the input scores, selects</del> the top <del>`k`</del> <del>indices</del> <del>based</del> <del>on</del> <del>the</del> <del>scores,<br>    and</del> renormalizes <del>their</del> <del>weights</del> to sum to 1.<del><br><br>    Args:<br>        score (np.ndarray): Array of scores for each expert.<br>        k (int): Number of top experts to select.<br><br>    Returns:<br>        list[tuple[int, float]]: List of tuples containing the index and normalized weight<br>                                 of the top `k` experts.</del><br>    &quot;&quot;&quot;<br>    # <del>Apply</del> softmax<br>    <del>exp_scores</del> = <del>np.exp(score - np.max(score))<br>    softmax_scores = exp_scores / exp_scores.sum()<br><br>    </del># <del>Get</del> <del>indices sorted by score in descending order<br>    idx = np.argsort(-softmax_scores)<br><br>    # Take</del> top k indices<br>    <del>top_k_idx</del> = <del>idx[:k]<br><br>    </del># Renormalize<del> the scores of</del> the top k <del>experts</del><br>    top_k_scores = <del>softmax_scores[top_k_idx]</del><br>    <del>sum_top_k</del> = <del>top_k_scores.sum()</del><br>    normalized_scores = top_k_scores / <del>sum_top_k<br><br>   </del></td><td>Here is the equivalent Python function for the <ins>given</ins> Rust code, along with a docstring and an example call:<br><br>```python<br>def <ins>route(scores,</ins> <ins>k):</ins><br>    &quot;&quot;&quot;<br>    <ins>Selects</ins> the top <ins>k</ins> <ins>scores</ins> <ins>from</ins> <ins>a</ins> <ins>list</ins> <ins>of expert scores using softmax, then</ins> renormalizes <ins>those</ins> <ins>k scores</ins> to sum to 1.<br>    &quot;&quot;&quot;<br>    <ins>import numpy as np<br><br>    </ins># <ins>Compute</ins> softmax<br>    <ins>softmax</ins> = <ins>np.softmax(scores)<br>    <br>    </ins># <ins>Find</ins> <ins>the</ins> top k indices<br>    <ins>top_k_indices</ins> = <ins>np.argsort(softmax, k)<br>    <br>    </ins># Renormalize the top k <ins>scores</ins><br>    top_k_scores = <ins>softmax[top_k_indices]<br>    <br>    # Renormalize to sum to 1</ins><br>    <ins>sum</ins> = <ins>np.sum(top_k_scores)</ins><br>    normalized_scores = top_k_scores / <ins>sum<br>    <br>    return normalized_scores<br><br># Example call:<br># route([1.0, 2.0, 3.0, 4.0], 2)<br>```<br><br>**What it does:** This function selects the top k scores from a list of expert scores using softmax, then renormalizes those k scores to sum to 1.</ins></td></tr></table>


<img src="WARP_8/short-code.svg" alt="Token-level comparison of level 8 against STRICT for the short code prompt">


</details>

<details><summary><b>short · json</b> — first fork at token 0 · mean KL 0.049 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (323 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: list every person, place and year the passage names, as a JSON object with the keys &quot;people&quot;, &quot;places&quot; and &quot;years&quot;, each an array.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 8 (ended on EOS)</th></tr>
<tr><td>{<br>  &quot;people&quot;: [<br>    &quot;Tony Hawk&quot;,<br>    &quot;Rob Machado&quot;,<br>    &quot;Tim Curran&quot;,<br>    &quot;Bobby Martinez&quot;,<br>    &quot;Pat O&#x27;Connell&quot;,<br>    &quot;Dane Reynolds&quot;,<br>    &quot;Chris Ward&quot;,<br>    &quot;Shaun White&quot;<br>  ],<br>  &quot;places&quot;: [<br>    &quot;Southern California&quot;,<br>    <del>&quot;Volcom&quot;,<br>    &quot;Quiksilver&quot;,<br>    &quot;No Fear&quot;,<br>    &quot;RVCA&quot;,<br>    &quot;Body Glove&quot;,<br>    </del>&quot;Trestles&quot;,<br>    &quot;Rincon&quot;,<br>    &quot;The Wedge&quot;,<br>    &quot;Huntington Beach&quot;,<br>    &quot;Malibu&quot;,<br>    &quot;Oahu&quot;,<br>    <del>&quot;X Games&quot;,<br>    &quot;Boost Mobile Pro&quot;,<br>    &quot;U.S. Open of Surfing&quot;,<br>    &quot;Transpacific Yacht Race&quot;,<br>    </del>&quot;Los Angeles&quot;,<br>    &quot;Hawaii&quot;,<br>    &quot;San Diego Yacht <del>Club&quot;,<br>    &quot;America&#x27;s Cup&quot;</del><br>  ],<br>  &quot;years&quot;: [<br>    &quot;1988&quot;,<br>    &quot;1995&quot;<br>  ]<br>}</td><td><ins>```json<br></ins>{<br>  &quot;people&quot;: [<br>    &quot;Tony Hawk&quot;,<br>    &quot;Rob Machado&quot;,<br>    &quot;Tim Curran&quot;,<br>    &quot;Bobby Martinez&quot;,<br>    &quot;Pat O&#x27;Connell&quot;,<br>    &quot;Dane Reynolds&quot;,<br>    &quot;Chris Ward&quot;,<br>    &quot;Shaun White&quot;<br>  ],<br>  &quot;places&quot;: [<br>    &quot;Southern California&quot;,<br>    &quot;Trestles&quot;,<br>    &quot;Rincon&quot;,<br>    &quot;The Wedge&quot;,<br>    &quot;Huntington Beach&quot;,<br>    &quot;Malibu&quot;,<br>    &quot;Oahu&quot;,<br>    &quot;Los Angeles&quot;,<br>    &quot;Hawaii&quot;,<br>    &quot;San Diego Yacht <ins>Club&quot;</ins><br>  ],<br>  &quot;years&quot;: [<br>    &quot;1988&quot;,<br>    &quot;1995&quot;<br>  ]<br>}<ins><br>```</ins></td></tr></table>


<img src="WARP_8/short-json.svg" alt="Token-level comparison of level 8 against STRICT for the short json prompt">


</details>

<details><summary><b>short · explain</b> — first fork at token 15 · mean KL 0.408 nats · EOS · CC BY-SA 4.0</summary>

**Source:** Wikipedia, via SQuAD v2, CC BY-SA 4.0; article &quot;Southern_California&quot;; rajpurkar/squad_v2@3ffb306f725f7d2ce8394bc1873b24868140c412 · licence CC BY-SA 4.0

This prompt, and the answers derived from it, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the text is Wikipedia's, via SQuAD v2.

**Prompt** (308 tokens, the chat template included):

<pre>Read the passage, then answer.

Passage (Southern_California, from Wikipedia):
Southern California is also home to a large home grown surf and skateboard culture. Companies such as Volcom, Quiksilver, No Fear, RVCA, and Body Glove are all headquartered here. Professional skateboarder Tony Hawk, professional surfers Rob Machado, Tim Curran, Bobby Martinez, Pat O&#x27;Connell, Dane Reynolds, and Chris Ward, and professional snowboarder Shaun White live in southern California. Some of the world&#x27;s legendary surf spots are in southern California as well, including Trestles, Rincon, The Wedge, Huntington Beach, and Malibu, and it is second only to the island of Oahu in terms of famous surf breaks. Some of the world&#x27;s biggest extreme sports events, including the X Games, Boost Mobile Pro, and the U.S. Open of Surfing are all in southern California. Southern California is also important to the world of yachting. The annual Transpacific Yacht Race, or Transpac, from Los Angeles to Hawaii, is one of yachting&#x27;s premier events. The San Diego Yacht Club held the America&#x27;s Cup, the most prestigious prize in yachting, from 1988 to 1995 and hosted three America&#x27;s Cup races during that time.

Question: explain the main point of the passage to a twelve-year-old, in one paragraph.

/no_think</pre>


<table><tr><th>STRICT (ended on EOS)</th><th>level 8 (ended on EOS)</th></tr>
<tr><td>The main point of the passage is that Southern California is a big place for <del>people who love </del>extreme sports like surfing, skateboarding, and snowboarding. There are lots of famous<del> athletes who live there, and it&#x27;s also home to some of the best</del> places to surf and <del>do</del> <del>other</del> <del>exciting</del> <del>sports.</del> Plus, Southern California is important for <del>yachting</del> <del>too,</del> <del>with</del> <del>big</del> <del>races and events happening there. It&#x27;s like a special place where lots of cool sports happen and where many famous athletes come from.</del></td><td>The main point of the passage is that Southern California is a big place for extreme sports like surfing, skateboarding, and snowboarding. <ins>It&#x27;s home to many famous athletes and companies that make the equipment for these sports. </ins>There are<ins> also</ins> lots of famous places to surf and <ins>big</ins> <ins>events</ins> <ins>like</ins> <ins>the X Games.</ins> Plus,<ins> it&#x27;s a big place for yachting, which is like sailing, and has some important races and competitions. So,</ins> Southern California is <ins>a really </ins>important<ins> place</ins> for <ins>people</ins> <ins>who</ins> <ins>love</ins> <ins>adventure</ins> <ins>sports.</ins></td></tr></table>


<img src="WARP_8/short-explain.svg" alt="Token-level comparison of level 8 against STRICT for the short explain prompt">


</details>


## Still to come

These prompts are in the set but not yet captured at this level:

- medium: `medium-fact`, `medium-arith`, `medium-json`, `medium-explain`, `medium-code`
- long: `long-needle`, `long-summarise`, `long-answer`, `long-records`, `long-review`
- very long: `very_long-needle`, `very_long-summarise`, `very_long-answer`, `very_long-records`, `very_long-review`

