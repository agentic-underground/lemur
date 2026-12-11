#!/usr/bin/env python3
"""Draw the README's two throughput charts from one table of published medians.

    python3 bench/throughput_charts.py <out-dir>

writes <out-dir>/throughput-bars.svg (grouped bars) and <out-dir>/throughput-table.svg
(a table with inline bars). Every number is a median from docs/bench.md; change it there and here.
"""
import sys
from html import escape
from pathlib import Path

GPU_3090 = "RTX 3090 (24 GB) · Core i9-13900F · 128 GB RAM"
GPU_3060 = "RTX 3060 (12 GB) · Core i5-12600K · 64 GB RAM"
CPU_SERVER = "CPU only · Core i9-13900F (32 threads) · 128 GB RAM"
CPU_DESKTOP = "CPU only · Core i5-12600K (16 threads) · 64 GB RAM"

WARP9 = "lemur WARP L9 (beta, opt-in)"
WARP1 = "lemur WARP L1 (beta, opt-in)"
RUNTIMES = ["lemur", WARP9, WARP1, "llama.cpp", "Ollama", "vLLM", "OpenVINO GenAI"]
COLOUR = {
    "lemur": "#4c9bf0",
    WARP9: "#a58cf0",
    WARP1: "#7fa8e8",
    "llama.cpp": "#e8803f",
    "Ollama": "#2bb59a",
    "vLLM": "#d9a520",
    "OpenVINO GenAI": "#d9678f",
}

# (model, workload, hardware, {runtime: tok/s})
DECODE = [
    # lemur 3cfb256 on the card and f62fa45 on the CPU, the WARP_SPEED beta rows; rivals as already on the board.
    ("Qwen3-0.6B", "256 tokens after a 264-token prompt", GPU_3090,
     {"lemur": 626.9, WARP9: 636.3, "llama.cpp": 442.9, "vLLM": 391.4}),
    ("Qwen3-0.6B", "256 tokens after a 528-token prompt", GPU_3090,
     {"lemur": 593.5, WARP9: 605.3, "llama.cpp": 427.4, "vLLM": 386.6}),
    ("Qwen3-0.6B", "256 tokens after a 264-token prompt", CPU_SERVER,
     {"lemur": 71.2, WARP1: 67.6, "llama.cpp": 63.0, "OpenVINO GenAI": 70.1}),
    ("Qwen3-0.6B", "256 tokens after a 528-token prompt", CPU_SERVER,
     {"lemur": 64.7, WARP1: 66.0, "llama.cpp": 56.4, "OpenVINO GenAI": 66.4}),
    ("Qwen3-0.6B", "256 tokens generated", CPU_DESKTOP,
     {"lemur": 82.2, "llama.cpp": 65.4, "Ollama": 77.6}),
    ("Qwen3-0.6B", "2048 tokens generated", CPU_DESKTOP,
     {"lemur": 60.9, "llama.cpp": 48.1}),
    ("Qwen3-0.6B", "all layers in VRAM", GPU_3060,
     {"lemur": 372.2, "llama.cpp": 291.7, "Ollama": 265.6}),
    ("Qwen3-30B-A3B", "model larger than VRAM", GPU_3060,
     {"lemur": 50.9, "llama.cpp": 26.7}),
    ("Qwen3-30B-A3B", "after a short prompt", GPU_3090,
     {"lemur": 67.2, "llama.cpp": 55.4}),
    # lemur f62fa45 at the board placement (--vram-experts 8 --experts-file none), the WARP_SPEED beta rows.
    ("Qwen3-30B-A3B", "after a 240-token prompt · board placement", GPU_3090,
     {"lemur": 43.4, WARP9: 153.2, "llama.cpp": 29.8}),
    ("Qwen3-30B-A3B", "after a 1008-token prompt · board placement", GPU_3090,
     {"lemur": 34.2, WARP9: 132.7, "llama.cpp": 29.6}),
    ("Qwen3-30B-A3B", "after a 3840-token prompt · board placement", GPU_3090,
     {"lemur": 31.9, WARP9: 123.3, "llama.cpp": 29.4}),
    ("Qwen3-30B-A3B", "after a 16128-token prompt", GPU_3090,
     {"lemur": 21.1, "llama.cpp": 27.8}),
]
PROMPT = [
    # lemur 3cfb256, timed alone; llama.cpp from the 75e84bd re-race and vLLM from the ffd9621 race, both 2026-12-09.
    ("Qwen3-0.6B", "264-token prompt · rivals as recorded 2026-12-09", GPU_3090,
     {"lemur": 33798.5, WARP1: 48026.2, "llama.cpp": 20264.0, "vLLM": 32825.0}),
    ("Qwen3-0.6B", "528-token prompt · rivals as recorded 2026-12-09", GPU_3090,
     {"lemur": 44025.7, WARP1: 58034.7, "llama.cpp": 23925.0, "vLLM": 51231.0}),
    # lemur 7250d25, llama.cpp and OpenVINO GenAI re-raced together, each at its fastest median thread count.
    ("Qwen3-0.6B", "264-token prompt · each at its fastest thread count", CPU_SERVER,
     {"lemur": 1272.5, "llama.cpp": 718.6, "OpenVINO GenAI": 1523.5}),
    ("Qwen3-0.6B", "528-token prompt · each at its fastest thread count", CPU_SERVER,
     {"lemur": 1035.0, "llama.cpp": 789.8, "OpenVINO GenAI": 1728.2}),
    ("Qwen3-30B-A3B", "240-token prompt", GPU_3090,
     {"lemur": 33.0, "llama.cpp": 153.5}),
    ("Qwen3-30B-A3B", "1008-token prompt", GPU_3090,
     {"lemur": 53.7, "llama.cpp": 339.6}),
    ("Qwen3-30B-A3B", "3840-token prompt", GPU_3090,
     {"lemur": 63.0, "llama.cpp": 477.1}),
]
SECTIONS = [
    ("Generation (decode)", "output tokens per second", DECODE),
    ("Prompt processing (prefill)", "prompt tokens per second", PROMPT),
]

TITLE = "Inference throughput: lemur compared with llama.cpp, vLLM, Ollama and OpenVINO GenAI"
SUBTITLE = "Tokens per second, median of repeated runs; higher is better."
NOTE = ("Every number is a median from docs/bench.md, which lists each run, version and flag. "
        "vLLM ran a W8A8 INT8 checkpoint and OpenVINO GenAI an INT8 IR. "
        "lemur is STRICT, its default, unless named WARP: an opt-in level in beta.")

BG = "#0d1530"
PANEL = "#131d3d"
RULE = "#26325a"
TEXT = "#e6ebf5"
MUTED = "#9aa6c4"
WIN = "#8ee6a6"
FONT = "Inter,'Segoe UI',Helvetica,Arial,sans-serif"


def fmt(v):
    return f"{int(v + 0.5):,}" if v >= 1000 else f"{v:.1f}"


def verdict(values):
    """lemur STRICT against the fastest rival, never against its own WARP bars: (text, lemur_won)."""
    lemur = values["lemur"]
    best = max((r for r in values if not r.startswith("lemur")), key=lambda r: values[r])
    other = values[best]
    if round(max(lemur, other) / min(lemur, other), 2) == 1.0:
        return f"Parity with {best}", False
    if lemur > other:
        return f"lemur {lemur / other:.2f}× faster than {best}", True
    return f"{best} {other / lemur:.2f}× faster than lemur", False


def present():
    seen = {r for _, _, rows in SECTIONS for *_, v in rows for r in v}
    return [r for r in RUNTIMES if r in seen]


def text(x, y, s, size=12, fill=TEXT, weight=400, anchor="start", extra=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{anchor}"{extra}>{escape(s)}</text>')


def legend(x, y):
    out = []
    for r in present():
        out.append(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="2" fill="{COLOUR[r]}"/>')
        out.append(text(x + 18, y, r, 12, MUTED))
        x += 30 + 7 * len(r)
    return out


def svg(width, height, body):
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="{FONT}" role="img" aria-label="{escape(TITLE)}">'
            f'<title>{escape(TITLE)}</title>'
            f'<rect width="100%" height="100%" rx="10" fill="{BG}"/>'
            f'<style>text{{font-variant-numeric:tabular-nums}}</style>')
    return head + "".join(body) + "</svg>\n"


def bars():
    W, L, BX, BW, RX = 1200, 32, 430, 330, 1168
    body = [text(L, 46, TITLE, 20, TEXT, 700), text(L, 70, SUBTITLE + " Bars are scaled within each benchmark.", 13, MUTED)]
    body += legend(L + 4, 100)
    y = 130
    for name, unit, rows in SECTIONS:
        y += 16
        body.append(text(L, y, name, 15, TEXT, 700))
        body.append(text(L + 8 + 8.6 * len(name), y, unit, 12, MUTED))
        body.append(text(RX, y, "Result", 12, MUTED, 600, "end"))
        body.append(f'<line x1="{L}" x2="{RX}" y1="{y + 10}" y2="{y + 10}" stroke="{RULE}"/>')
        y += 22
        for model, work, hw, vals in rows:
            runtimes = [r for r in RUNTIMES if r in vals]
            top = max(vals.values())
            h = 18 * len(runtimes) + 14
            body.append(f'<rect x="{L - 8}" y="{y}" width="{RX - L + 16}" height="{h}" rx="6" fill="{PANEL}"/>')
            body.append(text(L, y + 20, f"{model} · {work}", 13, TEXT, 600))
            body.append(text(L, y + 38, hw, 11, MUTED))
            by = y + 8
            for r in runtimes:
                w = BW * vals[r] / top
                body.append(f'<rect x="{BX}" y="{by}" width="{w:.1f}" height="13" rx="2" fill="{COLOUR[r]}">'
                            f'<title>{escape(r)} {fmt(vals[r])}</title></rect>')
                name = "lemur STRICT" if r == "lemur" and any(k.startswith("lemur WARP") for k in vals) else r
                body.append(text(f"{BX + w + 6:.1f}", by + 11, f"{name} {fmt(vals[r])}", 11,
                                 TEXT if r.startswith("lemur") else MUTED, 600 if r.startswith("lemur") else 400))
                by += 18
            v, won = verdict(vals)
            body.append(text(RX, y + 20, v, 13, WIN if won else TEXT, 700 if won else 500, "end"))
            y += h + 8
        y += 10
    body.append(text(L, y + 14, NOTE, 11, MUTED))
    return svg(W, y + 34, body)


def table():
    W, L, RX = 1640, 32, 1608
    cols = present()
    CW = 112                    # one runtime column
    C0, C1 = L, 300             # benchmark, hardware
    CR = C1 + 300               # first runtime column
    body = [text(L, 46, TITLE, 20, TEXT, 700), text(L, 70, SUBTITLE + " Inline bars are scaled within each row.", 13, MUTED)]
    y = 92
    for name, unit, rows in SECTIONS:
        y += 22
        body.append(text(L, y, name, 15, TEXT, 700))
        body.append(text(L + 8 + 8.6 * len(name), y, unit, 12, MUTED))
        y += 24
        body.append(text(C0, y, "Benchmark", 11, MUTED, 600))
        body.append(text(C1, y, "Hardware", 11, MUTED, 600))
        for i, r in enumerate(cols):
            body.append(f'<rect x="{CR + i * CW}" y="{y - 9}" width="8" height="8" rx="1" fill="{COLOUR[r]}"/>')
            head = r.removeprefix("lemur ").replace(" (beta, opt-in)", " (beta)")
            body.append(text(CR + i * CW + 12, y, head, 11, MUTED, 600))
        body.append(text(RX, y, "Result", 11, MUTED, 600, "end"))
        body.append(f'<line x1="{L - 8}" x2="{RX + 8}" y1="{y + 8}" y2="{y + 8}" stroke="{RULE}"/>')
        y += 8
        for k, (model, work, hw, vals) in enumerate(rows):
            h = 40
            if k % 2 == 0:
                body.append(f'<rect x="{L - 8}" y="{y}" width="{RX - L + 16}" height="{h}" fill="{PANEL}"/>')
            body.append(text(C0, y + 17, model, 12, TEXT, 600))
            body.append(text(C0, y + 32, work, 11, MUTED))
            hw_main, _, hw_rest = hw.partition(" · ")
            body.append(text(C1, y + 17, hw_main, 11, TEXT))
            body.append(text(C1, y + 32, hw_rest, 11, MUTED))
            top = max(vals.values())
            for i, r in enumerate(cols):
                x = CR + i * CW
                if r not in vals:
                    body.append(text(x, y + 22, "—", 12, RULE))
                    continue
                body.append(text(x, y + 17, fmt(vals[r]), 12, TEXT, 600 if r == "lemur" else 400))
                body.append(f'<rect x="{x}" y="{y + 24}" width="{CW - 20}" height="5" rx="2" fill="{RULE}"/>')
                body.append(f'<rect x="{x}" y="{y + 24}" width="{(CW - 20) * vals[r] / top:.1f}" height="5" rx="2" '
                            f'fill="{COLOUR[r]}"/>')
            v, won = verdict(vals)
            body.append(text(RX, y + 25, v, 12, WIN if won else TEXT, 700 if won else 500, "end"))
            y += h
        body.append(f'<line x1="{L - 8}" x2="{RX + 8}" y1="{y}" y2="{y}" stroke="{RULE}"/>')
        y += 12
    body.append(text(L, y + 18, NOTE, 11, MUTED))
    return svg(W, y + 38, body)


def main():
    out = Path(sys.argv[1])
    (out / "throughput-bars.svg").write_text(bars())
    (out / "throughput-table.svg").write_text(table())


if __name__ == "__main__":
    main()
