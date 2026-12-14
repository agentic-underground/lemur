# Long documents on the 30B: STRICT and WARP levels 1 to 10

Qwen3-30B-A3B (Q8_0) on one RTX 3090, `--vram 48 --vram-experts 21`, main 29877313. Each run reads one document and decodes 64 tokens; every figure is the median of 2 rounds. First token is timed from a model that is already loaded. × STRICT is the decode rate against STRICT's on the same document, as the board states it, and *of STRICT's* is the first token's time as a share of STRICT's. A level whose gears are absent runs a lower one, and the *ran* column says so. Experts held on the card is how many expert records were resident there at the end of the run.

WARP levels are opt-in; STRICT, the default, is the reference text.

## What the rows show

- **16,272 tokens:** STRICT reaches its first token in 16.02 s and decodes 46.25 tok/s; the levels reach theirs in 49–72% of STRICT's time, and decode at level 1 1.04×, level 2 1.04×, level 3 1.02×, level 4 1.06×, level 5 1.42×, level 6 1.36×, level 7 1.33×, level 8 1.84×, level 9 1.84×, level 10 1.86×.
- **32,627 tokens:** STRICT reaches its first token in 35.34 s and decodes 35.60 tok/s; the levels reach theirs in 47–65% of STRICT's time, and decode at level 1 1.21×, level 2 1.22×, level 3 1.20×, level 4 1.20×, level 5 1.60×, level 6 1.50×, level 7 1.46×, level 8 1.92×, level 9 1.94×, level 10 1.92×.
- **65,486 tokens:** STRICT reaches its first token in 90.93 s and decodes 21.45 tok/s; the levels reach theirs in 51–66% of STRICT's time, and decode at level 1 1.40×, level 2 1.38×, level 3 1.29×, level 4 1.05×, level 5 1.69×, level 6 0.99×, level 7 0.98×, level 8 1.08×, level 9 1.08×, level 10 1.08×.
- **121,808 tokens:** STRICT reaches its first token in 243.42 s and decodes 12.20 tok/s; the levels reach theirs in 60–97% of STRICT's time, and decode at level 1 1.58×, level 2 1.58×, level 3 1.59×, level 4 1.18×, level 5 2.07×, level 6 1.09×, level 7 1.13×, level 8 1.12×, level 9 1.11×, level 10 1.12×.
- **Later rows, main 2eec5f7:** STRICT and the levels timed in the same hold, 2 rounds each. At 65,486 tokens STRICT reaches its first token in 90.59 s and decodes 21.60 tok/s; level 5 reaches its first token in 55% of that time and decodes 1.67×, and level 6 in 62% and 1.59×. At 121,808 tokens STRICT reaches its first token in 242.16 s and decodes 12.95 tok/s; level 5 reaches its first token in 57% of that time and decodes 1.90×. Each document's section ends with these rows.

## Level notes

- **Levels 3, 4 and 5:** each recall the number on the 121,808-token document, as STRICT does (one run each).
- **Level 6:** finds the number in a 121k document but does not meet the quality bar there.
- **Levels 2 and 3:** where the *ran* column says *ran as level 1*, lemur ran level 1's arithmetic for that level on that document, so the row times level 1.

## Against llama.cpp on the 121,808-token document

lemur STRICT, the default with no flags, on main 041b530, and llama.cpp's server at build aa16847 (`-ngl 999 --n-cpu-moe 34`, YaRN factor 4 over 32,768, `-c 122880`), on the same card and document, 16 greedy tokens each. Both found the number and wrote the same text: " 48213", then "Okay, let's try to figure out what". lemur's 16 tokens are its first token plus 15 at its decode rate; llama.cpp's are its server's own time for the whole answer.

| runtime | build | first token | prompt tok/s | decode tok/s | 16 tokens done |
|---|---|---|---|---|---|
| lemur STRICT (default) | main 041b530 | 242.49 s | 502.3 | 7.9 | 244.39 s |
| llama.cpp server | aa16847 | 270.16 s | 450.9 | 20.27 | 270.9 s |

- **lemur's exact default answers first:** its first token comes 27.7 s sooner, and its 16-token answer 26.5 s sooner (1.11×).
- **llama.cpp writes 2.6× faster once started**, so on this run it is ahead for answers longer than about 360 tokens.
- **Caveats:** One run each. The placements differ: lemur fitted 9 GiB of experts beside a small resident service on the card, and llama.cpp keeps 34 layers' experts on the CPU. lemur's clock runs from the model being ready; llama.cpp's is its server's whole answer.

## Every row

### 16,272-token document

| level asked | ran | first token s | of STRICT's | decode tok/s | × STRICT | CPU experts a token | experts held on the card | text against STRICT |
|---|---|---|---|---|---|---|---|---|
| STRICT | STRICT | 16.02 | 100% | 46.25 | 1.00× | 44.1 | 3,986 | the reference |
| 1 | 1 | 10.74 | 67% | 48.20 | 1.04× | 61.8 | 3,755 | differs from character 6 |
| 2 | ran as level 1 | 10.81 | 67% | 47.90 | 1.04× | 61.8 | 3,755 | differs from character 6 |
| 3 | ran as level 1 | 10.79 | 67% | 47.30 | 1.02× | 61.8 | 3,755 | differs from character 6 |
| 4 | 4 | 11.51 | 72% | 48.95 | 1.06× | 71.7 | 3,203 | differs from character 70 |
| 5 | 5 | 8.48 | 53% | 65.60 | 1.42× | 0.0 | 4,199 (4-bit) | differs from character 84 |
| 6 | 6 | 8.06 | 50% | 62.75 | 1.36× | 0.0 | 4,034 (4-bit) | differs from character 84 |
| 7 | 7 | 7.81 | 49% | 61.35 | 1.33× | 0.0 | 3,945 (4-bit) | differs from character 84 |
| 8 | 8 | 8.48 | 53% | 85.15 | 1.84× | 0.0 | 4,357 (4-bit) | differs from character 6 |
| 9 | 9 | 8.44 | 53% | 85.30 | 1.84× | 0.0 | 4,340 (4-bit) | differs from character 6 |
| 10 | 10 | 8.25 | 51% | 85.80 | 1.86× | 0.0 | 4,340 (4-bit) | differs from character 6 |

With `--warp-int8-attn`, every prompt attending in int8 (× STRICT and *of STRICT's* against STRICT without it):

| level asked | ran | first token s | of STRICT's | decode tok/s | × STRICT | CPU experts a token | experts held on the card | text against STRICT |
|---|---|---|---|---|---|---|---|---|
| STRICT | STRICT | 16.08 | 100% | 48.30 | 1.04× | 44.1 | 3,986 | identical to STRICT |
| 1 | 1 | 10.73 | 67% | 48.60 | 1.05× | 61.8 | 3,755 | differs from character 6 |
| 2 | ran as level 1 | 10.76 | 67% | 48.50 | 1.05× | 61.8 | 3,755 | differs from character 6 |
| 3 | 3 | 10.56 | 66% | 48.45 | 1.05× | 61.2 | 3,749 | differs from character 6 |
| 4 | 4 | 11.27 | 70% | 48.10 | 1.04× | 72.7 | 3,208 | differs from character 6 |
| 5 | 5 | 8.18 | 51% | 67.90 | 1.47× | 0.0 | 4,173 (4-bit) | differs from character 84 |
| 6 | 6 | 8.39 | 52% | 62.90 | 1.36× | 0.0 | 4,048 (4-bit) | differs from character 6 |
| 7 | 7 | 8.10 | 51% | 61.20 | 1.32× | 0.0 | 3,949 (4-bit) | differs from character 84 |
| 8 | 8 | 8.65 | 54% | 85.65 | 1.85× | 0.0 | 4,364 (4-bit) | differs from character 6 |
| 9 | 9 | 8.64 | 54% | 86.20 | 1.86× | 0.0 | 4,329 (4-bit) | differs from character 6 |
| 10 | 10 | 8.70 | 54% | 86.10 | 1.86× | 0.0 | 4,706 (4-bit) | differs from character 6 |

### 32,627-token document

| level asked | ran | first token s | of STRICT's | decode tok/s | × STRICT | CPU experts a token | experts held on the card | text against STRICT |
|---|---|---|---|---|---|---|---|---|
| STRICT | STRICT | 35.34 | 100% | 35.60 | 1.00× | 53.2 | 3,905 | the reference |
| 1 | 1 | 21.77 | 62% | 43.10 | 1.21× | 61.1 | 3,724 | differs from character 85 |
| 2 | ran as level 1 | 21.56 | 61% | 43.55 | 1.22× | 61.1 | 3,724 | differs from character 85 |
| 3 | ran as level 1 | 21.71 | 61% | 42.85 | 1.20× | 61.1 | 3,724 | differs from character 85 |
| 4 | 4 | 22.92 | 65% | 42.85 | 1.20× | 70.7 | 3,261 | differs from character 85 |
| 5 | 5 | 17.57 | 50% | 56.80 | 1.60× | 0.0 | 4,206 (4-bit) | differs from character 85 |
| 6 | 6 | 17.09 | 48% | 53.30 | 1.50× | 0.0 | 4,056 (4-bit) | differs from character 85 |
| 7 | 7 | 16.71 | 47% | 51.95 | 1.46× | 0.0 | 3,994 (4-bit) | differs from character 35 |
| 8 | 8 | 17.19 | 49% | 68.50 | 1.92× | 0.0 | 4,382 (4-bit) | differs from character 71 |
| 9 | 9 | 17.26 | 49% | 69.10 | 1.94× | 0.0 | 4,348 (4-bit) | differs from character 35 |
| 10 | 10 | 17.20 | 49% | 68.40 | 1.92× | 0.0 | 4,348 (4-bit) | differs from character 35 |

With `--warp-int8-attn`, every prompt attending in int8 (× STRICT and *of STRICT's* against STRICT without it):

| level asked | ran | first token s | of STRICT's | decode tok/s | × STRICT | CPU experts a token | experts held on the card | text against STRICT |
|---|---|---|---|---|---|---|---|---|
| STRICT | STRICT | 35.32 | 100% | 35.45 | 1.00× | 53.2 | 3,904 | identical to STRICT |
| 1 | 1 | 21.86 | 62% | 43.00 | 1.21× | 61.1 | 3,724 | differs from character 85 |
| 2 | ran as level 1 | 21.83 | 62% | 42.90 | 1.21× | 61.1 | 3,724 | differs from character 85 |
| 3 | 3 | 20.86 | 59% | 43.20 | 1.21× | 61.6 | 3,717 | differs from character 116 |
| 4 | 4 | 22.11 | 63% | 41.30 | 1.16× | 75.4 | 3,261 | differs from character 35 |
| 5 | 5 | 16.70 | 47% | 56.75 | 1.59× | 0.0 | 4,200 (4-bit) | differs from character 85 |
| 6 | 6 | 17.82 | 50% | 53.70 | 1.51× | 0.0 | 4,062 (4-bit) | differs from character 85 |
| 7 | 7 | 17.49 | 49% | 51.75 | 1.45× | 0.0 | 3,957 (4-bit) | differs from character 35 |
| 8 | 8 | 18.06 | 51% | 69.65 | 1.96× | 0.0 | 4,373 (4-bit) | differs from character 21 |
| 9 | 9 | 17.66 | 50% | 71.65 | 2.01× | 0.0 | 4,311 (4-bit) | differs from character 7 |
| 10 | 10 | 18.03 | 51% | 74.50 | 2.09× | 0.0 | 5,082 (4-bit) | differs from character 1 |

### 65,486-token document

| level asked | ran | first token s | of STRICT's | decode tok/s | × STRICT | CPU experts a token | experts held on the card | text against STRICT |
|---|---|---|---|---|---|---|---|---|
| STRICT | STRICT | 90.93 | 100% | 21.45 | 1.00× | 107.5 | 3,216 | the reference |
| 1 | 1 | 52.39 | 58% | 30.05 | 1.40× | 109.5 | 3,077 | differs from character 98 |
| 2 | ran as level 1 | 51.64 | 57% | 29.70 | 1.38× | 109.5 | 3,077 | differs from character 98 |
| 3 | 3 | 58.46 | 64% | 27.60 | 1.29× | 150.4 | 2,745 | differs from character 21 |
| 4 | 4 | 59.97 | 66% | 22.45 | 1.05× | 86.7 | 2,749 | differs from character 21 |
| 5 | 5 | 51.97 | 57% | 36.25 | 1.69× | 0.0 | 4,210 (4-bit) | differs from character 21 |
| 6 | 6 | 56.08 | 62% | 21.15 | 0.99× | 0.0 | 4,020 (4-bit) | differs from character 6 |
| 7 | 7 | 55.38 | 61% | 21.00 | 0.98× | 0.0 | 3,948 (4-bit) | differs from character 21 |
| 8 | 8 | 50.79 | 56% | 23.20 | 1.08× | 0.0 | 4,449 (4-bit) | differs from character 7 |
| 9 | 9 | 50.55 | 56% | 23.10 | 1.08× | 0.0 | 4,422 (4-bit) | differs from character 8 |
| 10 | 10 | 46.72 | 51% | 23.10 | 1.08× | 0.0 | 4,437 (4-bit) | differs from character 35 |

With `--warp-int8-attn`, every prompt attending in int8 (× STRICT and *of STRICT's* against STRICT without it):

| level asked | ran | first token s | of STRICT's | decode tok/s | × STRICT | CPU experts a token | experts held on the card | text against STRICT |
|---|---|---|---|---|---|---|---|---|
| STRICT | STRICT | 91.26 | 100% | 21.40 | 1.00× | 107.5 | 3,216 | identical to STRICT |
| 1 | 1 | 53.15 | 58% | 30.00 | 1.40× | 109.5 | 3,077 | differs from character 98 |
| 2 | ran as level 1 | 52.99 | 58% | 30.05 | 1.40× | 109.5 | 3,077 | differs from character 98 |
| 3 | 3 | 57.62 | 63% | 28.55 | 1.33× | 138.4 | 2,745 | differs from character 21 |
| 4 | 4 | 60.03 | 66% | 22.05 | 1.03× | 94.8 | 2,749 | differs from character 6 or 21 |
| 5 | 5 | 49.77 | 55% | 36.25 | 1.69× | 0.0 | 4,210 (4-bit) | differs from character 21 |
| 6 | 6 | 56.17 | 62% | 21.20 | 0.99× | 0.0 | 4,020 (4-bit) | differs from character 6 |
| 7 | 7 | 55.36 | 61% | 21.00 | 0.98× | 0.0 | 3,948 (4-bit) | differs from character 21 |
| 8 | 8 | 50.78 | 56% | 23.30 | 1.09× | 0.0 | 4,449 (4-bit) | differs from character 7 |
| 9 | 9 | 50.69 | 56% | 23.10 | 1.08× | 0.0 | 4,422 (4-bit) | differs from character 8 |
| 10 | 10 | 46.60 | 51% | 23.10 | 1.08× | 0.0 | 4,437 (4-bit) | differs from character 35 |

Later rows, on main 2eec5f7: STRICT, level 5 and level 6 timed in the same hold (× STRICT and *of STRICT's* against this STRICT):

| level asked | ran | first token s | of STRICT's | decode tok/s | × STRICT | CPU experts a token | experts held on the card | text against STRICT |
|---|---|---|---|---|---|---|---|---|
| STRICT | STRICT | 90.59 | 100% | 21.60 | 1.00× | 107.5 | 3,216 | the reference |
| 5 | 5 | 49.65 | 55% | 36.15 | 1.67× | 0.0 | 4,210 (4-bit) | differs from character 21 |
| 6 | 6 | 56.03 | 62% | 34.25 | 1.59× | 0.0 | 4,016 (4-bit) | differs from character 6 |

### 121,808-token document

| level asked | ran | first token s | of STRICT's | decode tok/s | × STRICT | CPU experts a token | experts held on the card | text against STRICT |
|---|---|---|---|---|---|---|---|---|
| STRICT | STRICT | 243.42 | 100% | 12.20 | 1.00× | 214.5 | 2,089 | the reference |
| 1 | 1 | 146.06 | 60% | 19.25 | 1.58× | 246.7 | 1,682 | differs from character 79 |
| 2 | ran as level 1 | 144.85 | 60% | 19.25 | 1.58× | 246.7 | 1,682 | differs from character 79 |
| 3 | 3 | 188.21 | 77% | 19.40 | 1.59× | 292.5 | 1,333 | differs from character 79 |
| 4 | 4 | 176.01 | 72% | 14.45 | 1.18× | 207.5 | 1,337 | differs from character 6 |
| 5 | 5 | 231.47 | 95% | 25.30 | 2.07× | 0.0 | 3,828 (4-bit) | differs from character 6 |
| 6 | 6 | 236.30 | 97% | 13.35 | 1.09× | 0.0 | 3,590 (4-bit) | differs from character 6 |
| 7 | 7 | 216.56 | 89% | 13.80 | 1.13× | 0.0 | 3,157 (4-bit) | differs from character 6 |
| 8 | 8 | 233.20 | 96% | 13.65 | 1.12× | 0.0 | 3,499 (4-bit) | differs from character 6 |
| 9 | 9 | 229.57 | 94% | 13.60 | 1.11× | 0.0 | 3,505 (4-bit) | differs from character 5 |
| 10 | 10 | 215.20 | 88% | 13.65 | 1.12× | 0.0 | 3,493 (4-bit) | differs from character 6 |

With `--warp-int8-attn`, every prompt attending in int8 (× STRICT and *of STRICT's* against STRICT without it):

| level asked | ran | first token s | of STRICT's | decode tok/s | × STRICT | CPU experts a token | experts held on the card | text against STRICT |
|---|---|---|---|---|---|---|---|---|
| STRICT | STRICT | 243.22 | 100% | 12.30 | 1.01× | 214.5 | 2,089 | identical to STRICT |
| 1 | 1 | 142.85 | 59% | 19.65 | 1.61× | 232.6 | 1,682 | differs from character 79 |
| 2 | ran as level 1 | 138.97 | 57% | 19.95 | 1.64× | 218.4 | 1,950 | differs from character 79 |
| 3 | 3 | 178.35 | 73% | 19.80 | 1.62× | 283.1 | 1,333 | differs from character 79 |
| 4 | 4 | 170.99 | 70% | 14.60 | 1.20× | 197.8 | 1,337 | differs from character 6 |
| 5 | 5 | 263.43 | 108% | 24.40 | 2.00× | 0.0 | 3,632 (4-bit) | differs from character 6 |
| 6 | 6 | 236.14 | 97% | 13.30 | 1.09× | 0.0 | 3,590 (4-bit) | differs from character 6 |
| 7 | 7 | 216.54 | 89% | 13.80 | 1.13× | 0.0 | 3,157 (4-bit) | differs from character 6 |
| 8 | 8 | 233.08 | 96% | 13.60 | 1.11× | 0.0 | 3,499 (4-bit) | differs from character 6 |
| 9 | 9 | 229.58 | 94% | 13.60 | 1.11× | 0.0 | 3,505 (4-bit) | differs from character 5 |
| 10 | 10 | 228.76 | 94% | 13.40 | 1.10× | 0.0 | 3,237 (4-bit) | differs from character 6 |

Later rows, on main 2eec5f7: STRICT and level 5 timed in the same hold (× STRICT and *of STRICT's* against this STRICT):

| level asked | ran | first token s | of STRICT's | decode tok/s | × STRICT | CPU experts a token | experts held on the card | text against STRICT |
|---|---|---|---|---|---|---|---|---|
| STRICT | STRICT | 242.16 | 100% | 12.95 | 1.00× | 214.5 | 2,089 | the reference |
| 5 | 5 | 137.15 | 57% | 24.65 | 1.90× | 0.0 | 3,987 (4-bit) | differs from character 6 |

## Notes

- The figures are medians of 2 rounds; a co-resident service on the same card briefly used more memory at the start of three runs.
- In the later rows on main 2eec5f7, the co-resident service held 258 MiB of the card each time it was read: before the 65,486-token runs, before the 121,808-token runs, and after them.
