"""Compare SBMs on test transcripts: how often the most probable interpretation is the label.

    uv run python scripts/server/compare_sbm.py --ref runs/v4/sbm_b_sbm.pt \
        --sbm C=runs/v4/sbm_c_sbm.pt D=runs/v4/sbm_d_sbm.pt --label-frac 0.1 --out results/v4/sbm.json

Every model reads the same transcripts (first draw, no "swap" counterexamples). With --label-frac,
the main rows keep only aircraft whose labels were hidden in training. Intervals: 95 %, resampling
aircraft, on the paired difference to --ref. Correct = same motion content and same recipient.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from atc_forecast.models.sbm import load_sbm  # noqa: E402
from atc_forecast.training.common import pick_device  # noqa: E402
from atc_forecast.training.data_v2 import MessageStore, WindowStore, labelled_windows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/v3")
ap.add_argument("--profile", default="jacktol_ho")
ap.add_argument("--ref", required=True)
ap.add_argument("--sbm", nargs="+", required=True, metavar="NAME=PATH")
ap.add_argument("--label-frac", type=float, default=1.0)
ap.add_argument("--n", type=int, default=30000)
ap.add_argument("--out", required=True)
a = ap.parse_args()

dev = pick_device(None)
ws = WindowStore(a.data)
ms = MessageStore(a.data, a.profile, ws)
rows = ms.rows("test")
rows = rows[(ms.msgs["draw"].to_numpy()[rows] == 0) & (ms.variant[rows] != "swap")]
if a.label_frac < 1:
    rows = rows[~labelled_windows(ws, a.label_frac)[ms.window_id[rows]]]
rows = np.sort(np.random.default_rng(7).choice(rows, min(a.n, len(rows)), replace=False))
ac = np.unique(ws.meta["icao24"].to_numpy()[ms.window_id[rows]], return_inverse=True)[1]


@torch.no_grad()
def score(path):
    m, ck = load_sbm(path, dev)
    m.constrain = True
    if list(ck["vocab"]) != list(ms.vocab):
        raise SystemExit(f"{path}: other vocabulary than {a.profile}")
    ok, p, nll = [], [], []
    for i in range(0, len(rows), 256):
        b = ms.batch(rows[i:i + 256], dev)
        enc = m.encode(b)
        z, lp, _ = m.beam(b, 16, enc=enc)
        ok.append((z[:, 0] == b["z"]).all(-1).float().cpu().numpy())
        p.append(lp[:, 0].exp().cpu().numpy())
        nll.append(-m.log_prob(b, b["z"], enc).cpu().numpy())
    return map(np.concatenate, (ok, p, nll))


ok0, p0, nll0 = score(a.ref)
n_ac = ac.max() + 1
W = np.random.default_rng(1).multinomial(n_ac, np.full(n_ac, 1 / n_ac), 2000)
v = ms.variant[rows]
groups = {"all": v == v, "own maneuver": v == "own", "other aircraft": v == "other",
          "maintain": v == "maintain", "own, no instruction": v == "own_other",
          "reference unsure (<0.8)": p0 < 0.8}
res = {"ref": a.ref, "label_frac": a.label_frac, "models": {}}
for item in a.sbm:
    name, path = item.split("=", 1)
    ok, _, nll = score(path)
    r = res["models"][name] = {}
    for g, m in groups.items():
        if not m.any():
            continue
        d = 100 * (ok - ok0)[m]
        boot = (W @ np.bincount(ac[m], d, n_ac)) / np.maximum(W @ np.bincount(ac[m], minlength=n_ac), 1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        r[g] = {"n": int(m.sum()), "ref_correct": 100 * float(ok0[m].mean()),
                "correct": 100 * float(ok[m].mean()), "diff": float(d.mean()), "ci": [lo, hi],
                "ref_nll": float(nll0[m].mean()), "nll": float(nll[m].mean())}
        print(f"{name:6s} {g:26s} n={m.sum():6d}  {r[g]['ref_correct']:.1f} -> {r[g]['correct']:.1f} %"
              f"  ({d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}])  nll {r[g]['ref_nll']:.3f} -> {r[g]['nll']:.3f}")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
