"""Run A (shared history encoder) against the paper's models, on the same synthetic test transcripts.

    uv run python scripts/server/compare_a.py
    uv run python scripts/server/compare_a.py --new 'results/v4/eval_a_e{}.npz' --paper 'results/v3d/eval_main_e{}.npz'

Horizontal energy score, mean of the three sampling seeds. Intervals: 95 %, resampling transcripts.
A negative difference means A is better.
"""
import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--new", default="results/v4/eval_a_e{}.npz")
ap.add_argument("--paper", default="results/v3d/eval_main_e{}.npz")
a = ap.parse_args()
missing = [p for t in (a.new, a.paper) for p in map(t.format, range(3)) if not Path(p).exists()]
if missing:
    raise SystemExit("missing files:\n  " + "\n  ".join(missing))
new, paper = ([dict(np.load(t.format(e), allow_pickle=True)) for e in range(3)] for t in (a.new, a.paper))
if any((d["row"] != paper[0]["row"]).any() for d in new + paper):
    raise SystemExit("the files hold different test transcripts")

v, rng = paper[0]["variant"].astype(str), np.random.default_rng(0)
for key, name in (("oracle", "semantic label"), ("mode", "most probable"), ("composed", "SBM sampling")):
    x, y = (np.mean([d[f"{key}/energy_h"] for d in D], 0) for D in (new, paper))
    for group, m in (("all", v == v), ("maneuver instruction", v == "own"), ("other aircraft", v == "other")):
        p, q = x[m], y[m]
        i = rng.integers(0, len(p), (2000, len(p)))
        lo, hi = np.percentile(100 * (p[i].mean(1) / q[i].mean(1) - 1), [2.5, 97.5])
        print(f"{name:15s} {group:21s} paper {q.mean():6.0f} m   A {p.mean():6.0f} m   "
              f"{100 * (p.mean() / q.mean() - 1):+5.1f} % [{lo:+.1f}, {hi:+.1f}]")
print(f"correct interpretations: paper {100 * paper[0]['mode_exact'].mean():.1f} %, "
      f"A {100 * new[0]['mode_exact'].mean():.1f} %")
