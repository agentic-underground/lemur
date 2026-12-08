"""Print where each runtime's first run diverges from lemur's, from a headtohead.py --out file."""
import json, sys

runs = json.load(open(sys.argv[1]))["runs"]
names = [n for n in ("lemur", "llama.cpp", "ollama") if n in runs]
ref = runs[names[0]][0]["text"]
print(f"{names[0]}: {ref[:160]!r}")
for n in names[1:]:
    t = runs[n][0]["text"]
    same = next((i for i, (x, y) in enumerate(zip(ref, t)) if x != y), min(len(ref), len(t)))
    print(f"{n}: identical for the first {same} of {len(ref)} chars · {t[:160]!r}")
