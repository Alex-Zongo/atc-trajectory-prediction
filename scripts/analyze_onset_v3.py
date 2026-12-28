"""Does the CTP infer when a turn starts, or spread its samples over the delays it was trained on?

In the synthetic data the instruction precedes the maneuver onset by delta ~ U(2, 12) s, and
the history ends at the instruction, so delta is not observable. Given the true instruction
(semantic label + CTP), a predictor that matches the data should therefore
  (i)  place sample onsets independently of the true delta (slope ~ 0), and
  (ii) spread them over the training range, so the true onset falls uniformly among them (PIT).
A predictor that infers delta would show slope ~ 1. One that has collapsed to a typical delay
would show slope ~ 0 with sample onsets concentrated far more narrowly than the true onsets.

Onset = first second at which the cross-track velocity departs from its initial value by more
than THR m/s, applied identically to the recorded future and to every sample, so the
detector's roll-in lag cancels in the comparison.

    uv run python scripts/analyze_onset_v3.py [--ctp runs/v2/ctp_basis_atoms_zfix_s0.pt]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from atc_forecast.evaluation.compose_v2 import ctp_samples
from atc_forecast.models.ctp import load_ctp
from atc_forecast.training.common import pick_device
from atc_forecast.training.data_v2 import WindowStore

THR = 2.0           # m/s of cross-track velocity: about 1 s into a standard-rate roll-in


def onset(v):
    """First index where |v_cross - v_cross[0]| > THR, along the last-but-one axis; nan if none."""
    d = np.abs(v[..., 1] - v[..., :1, 1]) > THR
    first = d.argmax(-1).astype(float)
    first[~d.any(-1)] = np.nan
    return first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v2")
    ap.add_argument("--ctp", default="runs/v2/ctp_basis_atoms_zfix_s0.pt")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--s", type=int, default=48)
    ap.add_argument("--out", default="results/v3/onset.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0],
                    help="sampling seeds; their samples are pooled per window")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device)
    ws = WindowStore(a.data)
    ctp, _ = load_ctp(a.ctp, dev)
    m = ws.meta
    turn_col = "instr_lateral" if "instr_lateral" in m else "lateral"     # dataset v3: instructed turns
    # only turns that start after t0 (delta >= 2 s): with a negative delta (round 3) the turn is
    # already in the history and there is no onset to place
    pool = m.index[(m.split == "test") & (m.kind == "maneuver") & m[turn_col].isin(["L", "R"])
                   & (m["delta"] >= 2)].to_numpy()
    idx = np.sort(np.random.default_rng(7).choice(pool, min(a.n, len(pool)), replace=False))
    true_on, samp_on, delta = [], [], []
    for i in range(0, len(idx), 64):
        r = idx[i:i + 64]
        b, r = ws.batch(r, dev, ws.z_true[r])
        z = b["z"][:, None]
        with torch.no_grad():
            V = np.concatenate([ctp_samples(ctp, b, z, 1, a.s, sd, 12).cpu().numpy()
                                for sd in a.seeds], 1)                 # [B, S x seeds, 60, 3]
        true_on.append(onset(np.asarray(ws.fut_vel[r])))
        samp_on.append(onset(V))
        delta.append(m.loc[r, "delta"].to_numpy())
    t, s, d = np.concatenate(true_on), np.concatenate(samp_on), np.concatenate(delta)
    ok = ~np.isnan(t)
    t, s, d = t[ok], s[ok], d[ok]
    det = np.polyfit(d, t, 1)                               # detector check: true onset vs delta
    mean_s = np.nanmean(s, 1)
    slope = np.polyfit(d, mean_s, 1)                        # samples: mean onset vs delta
    pit = (np.nanmean(s < t[:, None], 1) + 0.5 * np.nanmean(s == t[:, None], 1))
    hist = np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit)
    bins = [(2, 4), (4, 6), (6, 8), (8, 10), (10, 12)]
    by = []
    for lo, hi in bins:
        k = (d >= lo) & (d < hi)
        by.append({"delta": f"{lo}-{hi}", "n": int(k.sum()), "true_onset": float(t[k].mean()),
                   "sample_onset_mean": float(np.nanmean(s[k])),
                   "sample_onset_sd_within": float(np.nanmean(np.nanstd(s[k], 1))),
                   "pit_mean": float(pit[k].mean())})
    res = {"seeds": a.seeds, "samples_per_window": a.s * len(a.seeds), "n": int(ok.sum()), "n_no_onset_truth": int((~ok).sum()), "threshold_ms": THR,
           "detector_fit_true_vs_delta": {"slope": det[0], "intercept": det[1],
                                          "corr": float(np.corrcoef(d, t)[0, 1])},
           "samples_fit_mean_onset_vs_delta": {"slope": slope[0], "intercept": slope[1],
                                               "corr": float(np.corrcoef(d, mean_s)[0, 1])},
           "sd_true_onset": float(t.std()), "sd_sample_onset_within_window": float(np.nanmean(np.nanstd(s, 1))),
           "share_samples_without_onset": float(np.isnan(s).mean()),
           "pit_hist_10": hist.tolist(), "by_delta": by}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
