"""Draw a `lemur tune` result (<model>.placement.json) as an SVG: every candidate, ranked by decode
speed, with a strip showing where each of its layers lived and the measurements that ranked it.

    python3 -I bench/placement_svg.py Qwen3-0.6B-Q8_0.placement.json > tune-qwen3-0.6b.svg

Everything drawn comes from the file: the strip from "layers" and "head", the bar from
decode_tok_s.median, the whisker from the spread of decode_tok_s.runs, and the marks from "winner" and
"fastest". Standard library only.
"""
import json, sys
from html import escape

TIER = {"vram": "#ff3f7a", "ram": "#b02a7c", "ssd": "#5e2a8c"}
VERDICT = {"winner": "#ffb21a", "ok": "#b9a7e8", "over_budget": "#6b5f8f", "wrong_answer": "#6b5f8f"}
FONT = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
FIRST = "#5fd3ff"


def first_run(c):
    """A MoE candidate's tok/s on the run that started with no expert use counts; None otherwise."""
    return (c.get("experts") or {}).get("first_run_tok_s")


def warmup(c):
    """The candidate's unscored warm-up run, in files that record one; None in older files."""
    return c.get("warmup_tok_s")


def gpu_line(machine, cands):
    """The cards the candidates were SEEN on (gpus_used, from NVML), never merely the cards present."""
    gpus = machine.get("gpus", [])
    if not gpus:
        return "no GPU"
    if not all("gpus_used" in c for c in cands):
        return f"GPUs used not recorded (machine has {len(gpus)})"
    used = sorted({i for c in cands for i in c["gpus_used"]})
    if not used:
        return f"no GPU used (machine has {len(gpus)})"
    names = [f'GPU {i}: {gpus[i]["name"]} {round(gpus[i]["vram_mib"] / 1024)} GB' for i in used]
    return " + ".join(names) + (f" (of {len(gpus)} in the machine)" if len(used) < len(gpus) else "")


def main(path):
    d = json.load(open(path, encoding="utf-8"))
    cands = sorted(d["candidates"], key=lambda c: -c["decode_tok_s"]["median"])
    n_layers = max(len(c["layers"]) for c in cands)
    top = max(max(c["decode_tok_s"]["runs"] + [first_run(c) or 0, warmup(c) or 0]) for c in cands)
    warm = any(warmup(c) is not None for c in cands)
    moe = not warm and any(first_run(c) is not None for c in cands)
    fastest = d["candidates"][d["fastest"]] if d.get("fastest") is not None else None

    cell, gap = 9, 2
    strip_w = n_layers * (cell + gap) + 6 + 18
    x_strip, x_bar = 24, 24 + strip_w + 16
    bar_w = 300
    x_txt = x_bar + bar_w + 70
    row_h, y0 = 30, 92
    W = x_txt + 330
    H = y0 + row_h * len(cands) + 64

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
         f'aria-label="lemur tune: {len(cands)} placements of {escape(d["model"])} ranked by decode speed">',
         f'<rect width="{W}" height="{H}" fill="#0d0b26"/>',
         f'<g font-family="{FONT}">',
         f'<text x="24" y="34" font-size="18" font-weight="700" fill="#ff3f7a" letter-spacing="1.5">'
         f'LEMUR TUNE · {escape(d["model"])}</text>',
         f'<text x="24" y="54" font-size="11" fill="#b9a7e8">{escape(gpu_line(d["machine"], cands))} · '
         f'{d["machine"]["cpu_threads"]} CPU threads · lemur {escape(d["lemur_sha"])}'
         f'{" (unpublished code)" if d["lemur_sha"].endswith("-dirty") else ""} · '
         f'{d["workload"]["decode_tokens"]} tokens × {d["workload"]["reps"]} runs each'
         f'{", after a warm-up" if warm else ""}</text>',
         f'<text x="{x_strip}" y="80" font-size="10" fill="#8f7fc4">where each layer lived, then the head</text>',
         f'<text x="{x_bar}" y="80" font-size="10" fill="#8f7fc4">decode tok/s (median, and the spread of runs)</text>',
         f'<text x="{x_txt}" y="80" font-size="10" fill="#8f7fc4">peak VRAM · SSD per token · flags</text>']

    for i, c in enumerate(cands):
        y = y0 + i * row_h
        win = c["verdict"] == "winner"
        if win:
            o.append(f'<rect x="12" y="{y - 4}" width="{W - 24}" height="{row_h - 4}" rx="5" fill="#1f1a4d" stroke="#ffb21a"/>')
        for j, t in enumerate(c["layers"]):
            o.append(f'<rect x="{x_strip + j * (cell + gap)}" y="{y + 3}" width="{cell}" height="16" rx="2" fill="{TIER[t]}"/>')
        hx = x_strip + n_layers * (cell + gap) + 6
        o.append(f'<rect x="{hx}" y="{y + 3}" width="14" height="16" rx="2" fill="{TIER[c["head"]]}" stroke="#ffb21a"/>')
        med, runs = c["decode_tok_s"]["median"], c["decode_tok_s"]["runs"]
        w = bar_w * med / top
        colour = VERDICT.get(c["verdict"], "#6b5f8f")
        o.append(f'<rect x="{x_bar}" y="{y + 5}" width="{w:.1f}" height="12" rx="2" fill="{colour}"/>')
        lo, hi = x_bar + bar_w * min(runs) / top, x_bar + bar_w * max(runs) / top
        o.append(f'<line x1="{lo:.1f}" y1="{y + 11}" x2="{hi:.1f}" y2="{y + 11}" stroke="#fff" stroke-width="1.5"/>')
        o.append(f'<text x="{x_bar + w + 6:.1f}" y="{y + 15}" font-size="11" fill="{colour}"'
                 f'{" font-weight=\"700\"" if win else ""}>{med:.1f}</text>')
        wu = warmup(c)
        first = None if warm else first_run(c)
        if wu is not None:
            wx = x_bar + bar_w * wu / top
            o.append(f'<path d="M{wx:.1f} {y + 1} l-4 -4 h8 z" fill="none" stroke="{FIRST}" stroke-width="1.2">'
                     f'<title>warm-up run, not scored: {wu:.1f} tok/s</title></path>')
        if first is not None:
            fx = x_bar + bar_w * first / top
            o.append(f'<path d="M{fx:.1f} {y + 1} l-4 -4 h8 z" fill="{FIRST}"><title>first run, no counts yet: '
                     f'{first:.1f} tok/s</title></path>')
        vram = f'{c["peak_vram_mib"]:.0f} MiB' if c["peak_vram_mib"] else "—"
        ssd = f'{c["ssd_mib_per_token"]:.0f} MiB' if c["ssd_mib_per_token"] else "—"
        mark = "★ kept" if win else ("" if c["verdict"] == "ok" else f'✗ {c["verdict"]}')
        if c["verdict"] == "disturbed" and "host" in c:
            mark += f': others used {c["host"]["foreign_cpu_cores"]:.1f} CPU cores'
        if c is fastest and not win:
            mark = "fastest · ★ is as fast, on less VRAM"
        o.append(f'<text x="{x_txt}" y="{y + 15}" font-size="11" fill="#b9a7e8">{vram:>8} · {ssd:>7} · '
                 f'{escape(c["flags"])}<tspan dx="12" fill="#ffb21a">{mark}</tspan></text>')

    ly = H - 30
    for k, (t, label) in enumerate([("vram", "VRAM"), ("ram", "RAM"), ("ssd", "SSD")]):
        o.append(f'<rect x="{24 + k * 90}" y="{ly}" width="12" height="12" rx="2" fill="{TIER[t]}"/>'
                 f'<text x="{42 + k * 90}" y="{ly + 10}" font-size="11" fill="#b9a7e8">{label}</text>')
    if moe:
        o.append(f'<path d="M{x_bar + 4} {ly - 8} l-4 -4 h8 z" fill="{FIRST}"/>'
                 f'<text x="{x_bar + 12}" y="{ly - 8}" font-size="11" fill="#8f7fc4">first run, no expert use counts '
                 f'yet · the bar: later runs, most-used experts preloaded</text>')
    if warm:
        note = (" — an expert cache starts it with no use counts, and its scored runs preload the most-used"
                if any(first_run(c) is not None for c in cands) else "")
        o.append(f'<path d="M{x_bar + 4} {ly - 8} l-4 -4 h8 z" fill="none" stroke="{FIRST}" stroke-width="1.2"/>'
                 f'<text x="{x_bar + 12}" y="{ly - 8}" font-size="11" fill="#8f7fc4">warm-up run, not scored{note} · '
                 f'the bar: the scored runs, each round in a rotated order</text>')
    struck = any(c["verdict"] not in ("ok", "winner") for c in cands)
    if not all(c["answer_matches_reference"] for c in cands):
        legend = "✗ marks a candidate that was disqualified"
    elif struck:
        legend = "every candidate gave the reference answer · ✗ marks one that cannot win, and why"
    else:
        legend = "every candidate gave the reference answer unless marked ✗ · peak VRAM from NVML · SSD from /proc/&lt;pid&gt;/io"
    o.append(f'<text x="300" y="{ly + 10}" font-size="11" fill="#8f7fc4">{legend}</text>')
    o.append("</g></svg>")
    sys.stdout.write("\n".join(o) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
