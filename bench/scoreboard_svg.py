#!/usr/bin/env python3
"""Draw the README's scoreboard from one table of published medians, and write its alt text.

    python3 bench/scoreboard_svg.py <scoreboard.svg> <README.md>

writes the scoreboard and replaces its image's alt text in the README, so the picture and its
description come from the same numbers. Every number is from docs/bench.md, a median unless its
row says one run; change it there and here.

A lemur bar is STRICT, lemur's default, unless it is named WARP: a WARP bar is an opt-in level in
beta, drawn beside STRICT and never instead of it. Each row's verdict compares STRICT with the
fastest rival.
"""
import re
import sys
from html import escape
from pathlib import Path

CARD = "RTX 3090"
CPU = "Core i9-13900F, CPU only"

# The 30B's fastest timed warp level ships as beta, missing two bars; its bar says so wherever it is drawn.
L9 = "WARP L9 (beta, opt-in) · misses 2 bars"  # its perplexity and no-loop bars; a longer label overflows
# The 30B's level 1 is beta at 4bc2834 because n04 loops; every 30B level-1 bar says so.
L1_30B = "WARP L1 (beta, opt-in) · n04 loops"
# WARP bars beside an untraced STRICT bar were timed traced, on an older build; they say so until
# WARP gets its own untraced board. The legend says WARP (beta, opt-in); a longer L9 label overflows.
L9_OLD = "L9 · misses 2 bars · traced, older build"
L1_30B_OLD = "WARP L1 (beta, opt-in) · n04 loops · traced, older build"
# The 30B's STRICT rows from one hold a row at the README's own command: lemur fits its experts to the card.
FIT = "lemur 8d10745 · STRICT own fit, --vram 48"
# The long-document STRICT rows are a later hold, median of 2, at the same own fit.
LONG_FIT = "lemur 70284fa · STRICT own fit"
# llama.cpp's long run read a copy of the document 332 bytes shorter: its bars name its own length.
LLAMA_SHORT = "read 121,700 tokens"
SHORTER = ("llama.cpp's run read a copy of this document 108 tokens shorter (121,700); "
           "lemur's figures are for the full 121,808.")

# One row: (title, lemur commit line, higher_is_better, [(runtime, value, label)]).
# runtime is lemur, warp, llama, vllm or ov. label is drawn after the number; "" for none.
DECODE = [
    (f"Qwen3-0.6B · {CARD} · after a 528-token prompt", "lemur 0afac1b · WARP L1 at 6eaf6ea", True,
     [("lemur", 592.0, "STRICT (default)"), ("warp", 603.8, "WARP L1 (beta, opt-in)"),
      ("llama", 427.4, ""), ("vllm", 386.6, "")]),
    (f"Qwen3-0.6B · {CPU} · after 264 tokens", "lemur f62fa45", True,
     [("lemur", 71.2, "STRICT (default)"), ("warp", 67.6, "WARP L1 (beta, opt-in)"),
      ("llama", 63.0, ""), ("ov", 70.1, "")]),
    (f"Qwen3-30B-A3B · {CARD} · after 240 tokens", f"{FIT} · L9, llama.cpp: 10 GB on card", True,
     [("lemur", 105.00, "STRICT (default)"), ("warp", 153.2, L9_OLD), ("llama", 29.8, "")]),
    (f"Qwen3-30B-A3B · {CARD} · after 1,008 tokens", f"{FIT} · L9, llama.cpp: 10 GB on card", True,
     [("lemur", 98.40, "STRICT (default)"), ("warp", 132.7, L9_OLD), ("llama", 29.6, "")]),
    (f"Qwen3-30B-A3B · {CARD} · after 3,840 tokens", "lemur f62fa45 · board placement, 10 GB on the card", True,
     [("lemur", 31.9, "STRICT (default)"), ("warp", 123.3, L9), ("llama", 29.4, "")]),
    (f"Qwen3-30B-A3B · {CARD} · after 121,808 tokens", LONG_FIT + " · median of 2 · L1 at a9fb321, 1 run", True,
     [("lemur", 28.85, "STRICT (default)"), ("warp", 10.2, L1_30B_OLD), ("llama", 19.5, LLAMA_SHORT)]),
    ("Qwen3-30B-A3B (31 GB) · RTX 3060 12 GB", "lemur 3e9d9f6", True,
     [("lemur", 50.9, "STRICT (default)"), ("llama", 26.7, "")]),
]
PROMPT = [
    (f"Qwen3-0.6B · {CARD} · 264-token prompt", "lemur 0afac1b · WARP L1 at 6eaf6ea", True,
     [("lemur", 40534, "STRICT (default)"), ("warp", 47009, "WARP L1 (beta, opt-in)"), ("llama", 20264, ""),
      ("vllm", 32825, "")]),
    (f"Qwen3-0.6B · {CARD} · 528-token prompt", "lemur 0afac1b · WARP L1 at 6eaf6ea", True,
     [("lemur", 48650, "STRICT (default)"), ("warp", 60998, "WARP L1 (beta, opt-in)"), ("llama", 23925, ""),
      ("vllm", 51231, "")]),
    (f"Qwen3-0.6B · {CPU} · 264 tokens", "lemur 2dde7b5", True,
     [("lemur", 1811, ""), ("llama", 851, ""), ("ov", 1517, "")]),
    (f"Qwen3-0.6B · {CPU} · 528 tokens", "lemur 2dde7b5", True,
     [("lemur", 1523, ""), ("llama", 812, ""), ("ov", 1685, "")]),
]
FIRST = [
    ("from launch · 240-token prompt", "lemur d74cdae", False, [("lemur", 3.32, ""), ("llama", 3.82, "")]),
    ("from launch · 3,840-token prompt", "lemur d74cdae", False, [("lemur", 8.27, ""), ("llama", 10.25, "")]),
    ("from a ready model · 240-token prompt", FIT, False, [("lemur", 2.054, ""), ("llama", 1.55, "")]),
    ("from a ready model · 1,008-token prompt", FIT, False, [("lemur", 2.470, ""), ("llama", 2.96, "")]),
    ("from a ready model · 3,840-token prompt", "lemur d74cdae", False, [("lemur", 7.69, ""), ("llama", 8.01, "")]),
]
# lemur's long-document times are its first token plus 15 tokens at its decode rate; llama.cpp's is
# its own timing of the whole 16-token answer, one run. STRICT is the median of 2: at 65,486 tokens
# 88.093 s plus 15 at 41.8 tok/s, and at 121,808 tokens 218.712 s plus 15 at 28.85 tok/s, decode
# timed untraced. WARP L1 is one run.
LONG = [
    ("65,486-token document", f"{LONG_FIT} · L1 at a9fb321 · first token + 15 at its decode rate", False,
     [("lemur", 88.5, "STRICT (default) · median of 2"), ("warp", 53.6, L1_30B_OLD), ("llama", 130.8, "")]),
    ("121,808-token document", f"{LONG_FIT} · L1 at a9fb321 · first token + 15 at its decode rate", False,
     [("lemur", 219.2, "STRICT (default) · median of 2"), ("warp", 137.1, L1_30B_OLD), ("llama", 271.2, LLAMA_SHORT)]),
]
SECTIONS = [
    ("Writing the answer — tokens per second, higher is better", DECODE, "tps"),
    ("Reading the prompt — tokens per second, higher is better", PROMPT, "int"),
    (f"Qwen3-30B-A3B · {CARD} · seconds to the first token, lower is better", FIRST, "s"),
    (f"Long documents · Qwen3-30B-A3B · {CARD} · seconds until 16 tokens are done, lower is better", LONG, "s1"),
]
NAME = {"lemur": "lemur", "warp": "lemur WARP", "llama": "llama.cpp", "vllm": "vLLM", "ov": "OpenVINO GenAI"}
LEGEND = [("r-lemur", "lemur STRICT (default)"), ("r-warp", "lemur WARP (beta, opt-in)"), ("r-llama", "llama.cpp"),
          ("r-vllm", "vLLM"), ("r-ov", "OpenVINO GenAI")]

STYLE = """<style>
text{font-family:Inter,'Segoe UI',Helvetica,Arial,sans-serif;font-variant-numeric:tabular-nums}
.t{font-size:12px;fill:#e6ebf5}.tm{font-size:11px;fill:#9aa6c4}
.th{font-size:15px;font-weight:700;fill:#e6ebf5}.tt{font-size:20px;font-weight:700;fill:#e6ebf5}
.tn{font-size:11px;fill:#e6ebf5;font-family:ui-monospace,Menlo,Consolas,monospace}
.tw{font-size:12px;font-weight:700;fill:#2bb59a}.tl{font-size:12px;font-weight:700;fill:#e8a33f}
.grid{stroke:#2a3763;stroke-width:1}
.r-lemur{fill:#4c9bf0}.r-warp{fill:#a58cf0}.r-llama{fill:#e8803f}.r-vllm{fill:#d9a520}.r-ov{fill:#d9678f}
</style>"""

X0, BX, BW, RX = 0.0, 400.0, 360.0, 1100.0


def num(v, kind):
    if kind == "s":
        return f"{v:.2f} s"
    if kind == "s1":
        return f"{v:.1f} s"
    if kind == "int":
        return f"{v:,.0f}"
    return f"{v:.1f}"


def ratio(a, b):
    r = max(a, b) / min(a, b)
    return f"{r:.3f}" if f"{r:.2f}" in ("1.00", "1.01") else f"{r:.2f}"


def verdict(bars, higher):
    """STRICT against the fastest rival: (text, lemur ahead)."""
    lemur = next(v for k, v, _ in bars if k == "lemur")
    rivals = [(v, k) for k, v, _ in bars if k not in ("lemur", "warp")]
    best = max(rivals) if higher else min(rivals)
    ahead = lemur > best[0] if higher else lemur < best[0]
    r = ratio(lemur, best[0])
    if not ahead and float(r) < 1.10:
        # A near-tie reads as the share lemur is short by, not as a multiple.
        short = 1 - (lemur / best[0] if higher else best[0] / lemur)
        return f"lemur behind by {round(short * 100)}%", ahead, best
    return (f"lemur {r}× ahead" if ahead else f"lemur behind by {r}×"), ahead, best


def t(x, y, s, cls, anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{escape(s)}</text>'


def draw():
    out = [t(X0, 22, "lemur against the field — every figure from a committed benchmark", "tt"),
           t(X0, 44, "Same model at 8 bits, greedy decoding. Bars are scaled within each benchmark. STRICT is lemur's "
                     "default; a WARP bar is an opt-in level in beta. The commit beside each row is the lemur build; "
                     "docs/bench.md has every run.", "tm")]
    x = X0
    for cls, label in LEGEND:
        out.append(f'<rect x="{x:.1f}" y="58.0" width="12.0" height="12.0" rx="2" class="{cls}"/>')
        out.append(t(x + 18, 68, label, "tm"))
        x += 30 + 6.2 * len(label)
    y = 110.0
    for header, rows, kind in SECTIONS:
        out.append(t(X0, y, header, "th"))
        T = y + 29
        for title, commit, higher, bars in rows:
            if bars[0][0] != "lemur":
                sys.exit(f"ABORT: {title}: STRICT must be the first bar")
            top = max(v for _, v, _ in bars)
            out.append(t(X0, T, title, "t"))
            out.append(t(X0, T + 15, commit, "tm"))
            by = T - 13
            for k, v, label in bars:
                w = BW * v / top
                cls = {"lemur": "r-lemur", "warp": "r-warp", "llama": "r-llama", "vllm": "r-vllm", "ov": "r-ov"}[k]
                out.append(f'<rect x="{BX:.1f}" y="{by:.1f}" width="{w:.1f}" height="13.0" rx="2" class="{cls}">'
                           f'<title>{escape(NAME[k])} {escape(num(v, kind))}{" · " + escape(label) if label else ""}</title></rect>')
                out.append(t(BX + w + 8, by + 11, num(v, kind) + (f" · {label}" if label else ""), "tn"))
                by += 17
            v, ahead, _ = verdict(bars, higher)
            out.append(t(RX, T, v, "tw" if ahead else "tl", "end"))
            grid = T + 20 + 17 * (len(bars) - 1)
            out.append(f'<line x1="{X0:.1f}" y1="{grid:.1f}" x2="{RX:.1f}" y2="{grid:.1f}" class="grid"/>')
            T = grid + 27
        y = grid + 42
    out.append(t(X0, grid + 26, SHORTER, "tm"))
    H = grid + 84
    return out, H


def alt():
    d = []
    for title, commit, _, bars in DECODE:
        parts = [f"{'lemur' if k in ('lemur', 'warp') else NAME[k]}{' ' + label if label else ''} {num(v, 'tps')}"
                 for k, v, label in bars]
        d.append(f"{title.replace(' · ', ', ')}{', ' + commit.split(' · ', 1)[1] if ' · ' in commit else ''}: "
                 + ", ".join(parts))
    p = []
    for title, _, higher, bars in PROMPT:
        v, ahead, best = verdict(bars, higher)
        p.append(f"{title.replace(' · ', ', ')}: {v}" + ("" if ahead else f" to {NAME[best[1]]}"))
    f = []
    for title, _, higher, bars in FIRST:
        v, ahead, _ = verdict(bars, higher)
        f.append(f"{title}: {v.replace('lemur ', 'lemur is ', 1) if ahead else v}")
    g = []
    for title, _, higher, bars in LONG:
        parts = [f"{'lemur' if k in ('lemur', 'warp') else NAME[k]}{' ' + label if label else ''} {num(v, 's1')}"
                 for k, v, label in bars]
        v, ahead, _ = verdict(bars, higher)
        g.append(f"{title}: " + ", ".join(parts) + f" ({v.replace('lemur ', 'lemur STRICT ', 1)})")
    text = ("lemur against llama.cpp, vLLM and OpenVINO GenAI on committed benchmarks. STRICT is lemur's "
            "default; a WARP bar is an opt-in level in beta. Writing the answer, tokens per second: "
            + "; ".join(d) + ". Reading the prompt: " + "; ".join(p) + ". Seconds to the 30B's first token: "
            + "; ".join(f) + ". Long documents on the 30B, seconds until 16 tokens are done, one run each unless marked: "
            + "; ".join(g) + ". " + SHORTER)
    # The alt text lands in the README, which names no commits; the picture and bench.md carry them.
    text = re.sub(r" at [0-9a-f]{7}\b", "", text)
    if re.search(r"\b[0-9a-f]{7}\b", text):
        sys.exit("refused: a commit sha is left in the README alt text")
    return text


def main():
    svg_out, readme = Path(sys.argv[1]), Path(sys.argv[2])
    body, H = draw()
    a = alt()
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-20 -20 1140 {H:.0f}" width="1140" height="{H:.0f}" '
            f'role="img" aria-label="{escape(a)}">{STYLE}'
            f'<rect x="-20" y="-20" width="1140" height="{H:.0f}" rx="10" fill="#0d1530"/>')
    svg_out.write_text(head + "".join(body) + "</svg>")
    rt = readme.read_text()
    start_tag = '<img src="docs/scoreboard.svg" alt="'
    if rt.count(start_tag) != 1:
        sys.exit("ABORT: the README's scoreboard image is not there once")
    i = rt.index(start_tag) + len(start_tag)
    j = rt.index('"', i)
    readme.write_text(rt[:i] + escape(a, quote=False).replace('"', "&quot;") + rt[j:])
    print(f"scoreboard.svg: {sum(len(r) for _, r, _ in SECTIONS)} rows, height {H:.0f}; README alt text written")


if __name__ == "__main__":
    main()
