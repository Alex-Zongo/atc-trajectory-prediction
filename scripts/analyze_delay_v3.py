"""Response-delay analysis: prediction quality by the time between the transmission and the
maneuver onset.

Synthetic windows place the prediction origin t0 = onset - delta, delta ~ U(-8, 12) s for
instructed maneuvers in dataset v3 (data/windows_v2.py), so delta is the pilot's response delay the CTP must absorb: the
transmission is heard at t0 and the recorded maneuver starts delta later. If the CTP models the
delay rather than averaging over it, its advantage over ADS-B-only prediction should hold across
delta bins, and conditioning on the semantic label should not degrade as delta grows.

    uv run python scripts/analyze_delay_v3.py [--pm results/v2/eval_ho_s0_full.npz] [--out results/v3/delay.json]

Writes per-bin horizontal energy scores (own-aircraft maneuver instructions) for every
predictor in the per-message file, paired-bootstrap intervals of the gain of SBM sampling + CTP
over ADS-B only and over SBM most probable + CTP, and a CSV for figures
(figures/v3/data/delay_bins.csv). Bins: 2-s bins from -8 (round 3) or 2 s to 12 s; bins under 20 windows are skipped.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# dataset v3 round 3 draws delta ~ U(-8, 12) for instructed maneuvers (negative: the message
# comes after the motion has started); earlier datasets U(2, 12). Empty bins are skipped.
BINS = [(-8, -4), (-4, 0), (0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12.01)]
PRED = ("hist_only", "direct", "mode", "composed", "oracle")


def boot_gain(a, b, rng, n=2000):
    """% reduction of mean(b) against mean(a), with a 95 % paired-bootstrap interval."""
    g = 100 * (1 - b.mean() / a.mean())
    idx = rng.integers(0, len(a), (n, len(a)))
    bs = 100 * (1 - b[idx].mean(1) / a[idx].mean(1))
    return float(g), *map(float, np.percentile(bs, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pm", nargs="+", default=["results/v2/eval_ho_s0_full.npz"],
                    help="per-message files, one per sampling seed; scores are averaged per message")
    ap.add_argument("--windows", default="data/v2/windows.parquet")
    ap.add_argument("--out", default="results/v3/delay.json")
    ap.add_argument("--csv", default="figures/v3/data/delay_bins.csv")
    a = ap.parse_args()
    zs = [np.load(f, allow_pickle=True) for f in a.pm]
    z = zs[0]
    for o in zs[1:]:
        assert np.array_equal(o["row"], z["row"]), "per-message files must cover the same transmissions"
    w = pd.read_parquet(a.windows, columns=["window_id", "delta"]).set_index("window_id")
    own = z["variant"] == "own"
    delta = w.loc[z["window_id"][own], "delta"].to_numpy()
    es = {p: np.mean([o[f"{p}/energy_h"][own] for o in zs], 0) for p in PRED if f"{p}/energy_h" in z.files}
    rng = np.random.default_rng(0)
    rows = []
    for lo, hi in BINS:
        m = (delta >= lo) & (delta < hi)
        if m.sum() < 20:
            continue
        r = {"lo": lo, "hi": min(hi, 12), "n": int(m.sum())}
        for p, v in es.items():
            r[p] = float(v[m].mean())
        r["gain_hist"], r["gain_hist_lo"], r["gain_hist_hi"] = boot_gain(es["hist_only"][m], es["composed"][m], rng)
        r["gain_mode"], r["gain_mode_lo"], r["gain_mode_hi"] = boot_gain(es["mode"][m], es["composed"][m], rng)
        rows.append(r)
    out = {"source": a.pm, "seeds_averaged": len(a.pm), "population": "own-aircraft maneuver instructions", "bins": rows,
           "spearman_delta_vs_composed": float(pd.Series(delta).corr(pd.Series(es["composed"]), method="spearman")),
           "spearman_delta_vs_hist_only": float(pd.Series(delta).corr(pd.Series(es["hist_only"]), method="spearman"))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    df = pd.DataFrame(rows)
    df["x"] = (df.lo + df.hi) / 2
    df.to_csv(a.csv, sep=";", index=False)
    pd.set_option("display.width", 200)
    print(df.round(1).to_string(index=False))
    print({k: round(v, 3) for k, v in out.items() if k.startswith("spearman")})


if __name__ == "__main__":
    main()
