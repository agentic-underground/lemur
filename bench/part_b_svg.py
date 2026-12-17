"""Draw Part B's two STRICT stacks from docs/part-b/design-strict.md.

Usage: python3 -I -B bench/part_b_svg.py <design-strict.md> <out dir>
Writes part-b-first-token.svg and part-b-decode.svg.

The first-token stack is parsed from the note's own table. The decode stack is prose in the note,
so its figures are listed here and each one is refused unless its literal text is still in the note.
Every bar carries its tag as the note gives it: measured, arith, or arith on an UNVERIFIED input.
"""
import re
import sys
from pathlib import Path

INK, DIM, SURF, GRID = "#e6ebf5", "#9aa6c4", "#0d1530", "#2a3763"
LEMUR, RIVAL = "#4c9bf0", "#e8803f"   # the scoreboard's lemur and llama.cpp inks
FONT = "Inter,'Segoe UI',Helvetica,Arial,sans-serif"

DECODE = [  # (label, ms a token, tok/s, tag, literal that must be in the note)
    ("today", 92.6, 10.8, "measured", "today 92.6 ms"),
    ("+ BS-01 stream decode attention", 50.0, 20.0, "measured at warp 1", "BS-01 50.0 ms"),
    ("+ BS-03 the 10.5 ms no bench shows", 39.5, 25.3, "arith", "39.5 ms (25.3)"),
    ("+ BS-09 at 850 GB/s", 33.9, 29.5, "arith; 850 GB/s unprobed", "33.9 ms (29.5)"),
    ("+ BS-11 / BS-14 expert room", 30.3, 33.0, "arith", "30.3 ms (33.0)"),
    ("+ BS-10 V skip of one half", 26.8, 37.3, "arith; skip share unprobed", "26.8 ms (37.3)"),
]
RIVAL_DECODE = (19.5, "llama.cpp 19.5 tok/s (51.3 ms), measured · read 121,700 tokens",
                "| 121,808 decode | 19.5 tok/s (read 121,700)")
# llama.cpp's long run read a copy of the document 332 bytes shorter: its figures name its own length.
RIVAL_READ = [None, "121,700"]  # per panel of the first-token stack: 65,486 read as is, 121,808 not
SHORTER = ("llama.cpp's run read a copy of this document 108 tokens shorter (121,700); "
           "lemur's figures are for the full 121,808.")


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=12, fill=INK, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{esc(s)}</text>')


def first_token_rows(note):
    m = re.search(r"\*\*First-token stack.*?\n\n((?:\|.*\n)+)", note)
    if not m:
        sys.exit("refused: the First-token stack table is not in the note")
    rows = []
    for line in m.group(1).splitlines()[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        vals = []
        for c in cells[1:3]:
            c = c.replace(" s", "")
            lo, _, hi = c.partition("-")
            vals.append((float(lo), float(hi or lo), c.replace("-", "–")))
        rows.append((cells[0], vals))
    return rows


def tag_of(label):
    if label == "today":
        return "measured"
    if label == "rival":
        return "llama.cpp, measured"
    return "arith on an UNVERIFIED fraction" if "UNVERIFIED" in label else "arith"


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}" role="img" aria-label="{esc(title)}">'
            f'<title>{esc(title)}</title><rect width="{w}" height="{h}" rx="10" fill="{SURF}"/>'
            + "".join(body) + "</svg>\n")


def bar(x0, y, x_lo, x_hi, colour, solid):
    """A bar from the axis to x_lo, and a lighter range cap from x_lo to x_hi when they differ."""
    out = [f'<rect x="{x0:.1f}" y="{y:.1f}" width="{max(x_lo - x0, 1):.1f}" height="14" rx="3" '
           f'fill="{colour}" fill-opacity="{1 if solid else 0.55}"/>']
    if x_hi - x_lo > 0.5:
        out.append(f'<rect x="{x_lo + 2:.1f}" y="{y:.1f}" width="{x_hi - x_lo - 2:.1f}" height="14" rx="3" '
                   f'fill="{colour}" fill-opacity="0.25"/>')
    return out


def draw_first_token(rows):
    W, LABEL, PLOT = 1100, 330, 300
    body = [text(20, 30, "STRICT first token, step by step (30B, RTX 3090)", 16, weight=700),
            text(20, 50, "seconds; a range is the note's bracket on lemur's own f16 kernel rate. "
                         "Solid = measured, faded = arithmetic.", 11, DIM)]
    for p, (title, scale) in enumerate([("65,486 tokens", 200), ("121,808 tokens", 600)]):
        px = LABEL + p * (PLOT + 90)
        body.append(text(px, 78, title, 13, weight=700))
        for tick in range(0, scale + 1, scale // 4):
            x = px + PLOT * tick / scale
            body.append(f'<line x1="{x:.1f}" y1="86" x2="{x:.1f}" y2="{86 + 30 * len(rows):.1f}" '
                        f'stroke="{GRID}"/>')
            body.append(text(x, 100 + 30 * len(rows), f"{tick} s", 10, DIM, "middle"))
        for i, (label, vals) in enumerate(rows):
            lo, hi, num = vals[p]
            y = 92 + 30 * i
            colour = RIVAL if label == "rival" else LEMUR
            body += bar(px, y, px + PLOT * lo / scale, px + PLOT * hi / scale, colour,
                        tag_of(label).startswith(("measured", "llama")))
            if label == "rival" and RIVAL_READ[p]:
                num = f"{num} · read {RIVAL_READ[p]} tokens"
            body.append(text(px + PLOT * hi / scale + 6, y + 11, num, 11))
    for i, (label, _) in enumerate(rows):
        y = 92 + 30 * i
        name = label.replace(" (UNVERIFIED fraction)", "").replace("rival", "llama.cpp")
        body.append(text(20, y + 8, name, 12))
        body.append(text(20, y + 20, tag_of(label), 10, DIM))
    body.append(text(20, 124 + 30 * len(rows), SHORTER, 11, DIM))
    h = 140 + 30 * len(rows)
    return svg(W, h, body, "STRICT first token at 65,486 and 121,808 tokens, step by step, against llama.cpp")


def draw_decode(note):
    for _, _, _, _, lit in DECODE:
        if lit not in note:
            sys.exit(f"refused: '{lit}' is no longer in the note")
    if RIVAL_DECODE[2] not in note:
        sys.exit("refused: the rival's decode figure is no longer in the note")
    W, X0, PLOT, scale = 1100, 330, 600, 100.0
    rows = DECODE
    body = [text(20, 30, "STRICT decode at 121,808 tokens, step by step (30B, RTX 3090)", 16, weight=700),
            text(20, 50, "milliseconds a token, shorter is faster. Solid = measured, faded = arithmetic.",
                 11, DIM)]
    top = 70
    for tick in range(0, 101, 25):
        x = X0 + PLOT * tick / scale
        body.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + 30 * len(rows):.1f}" stroke="{GRID}"/>')
        body.append(text(x, top + 14 + 30 * len(rows), f"{tick} ms", 10, DIM, "middle"))
    rx = X0 + PLOT * (1000 / RIVAL_DECODE[0]) / scale
    body.append(f'<line x1="{rx:.1f}" y1="{top - 4}" x2="{rx:.1f}" y2="{top + 30 * len(rows):.1f}" '
                f'stroke="{RIVAL}" stroke-width="2" stroke-dasharray="5 4"/>')
    body.append(text(rx + 6, top + 30 * len(rows) + 30, RIVAL_DECODE[1], 11, INK))
    for i, (label, ms, toks, tag, _) in enumerate(rows):
        y = top + 6 + 30 * i
        body += bar(X0, y, X0 + PLOT * ms / scale, X0 + PLOT * ms / scale, LEMUR, tag.startswith("measured"))
        body.append(text(W - 30, y + 11, f"{ms:.1f} ms · {toks:.1f} tok/s", 11, anchor="end"))
        body.append(text(20, y + 8, label, 12))
        body.append(text(20, y + 20, tag, 10, DIM))
    body.append(text(20, top + 50 + 30 * len(rows), SHORTER, 11, DIM))
    return svg(W, top + 66 + 30 * len(rows), body,
               "STRICT decode at 121,808 tokens, step by step, against llama.cpp")


def main(argv):
    note = Path(argv[1]).read_text()
    out = Path(argv[2])
    (out / "part-b-first-token.svg").write_text(draw_first_token(first_token_rows(note)))
    (out / "part-b-decode.svg").write_text(draw_decode(note))


if __name__ == "__main__":
    main(sys.argv)
