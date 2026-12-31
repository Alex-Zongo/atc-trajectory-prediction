"""Table 5: does the SBM decide who a transmission is for from the callsign or from the motion history?

    uv run python scripts/synthetic/callsign_test.py        -> results/v3d/extra/callsign.json

Protocol of the arXiv draft (scripts/diagnose_v2.py callsign) with the final SBM and data. Test transmissions that
instruct the predicted aircraft are scored again with one input replaced by that of another aircraft
from the test set. Reported: share with q(for this aircraft) > 0.5. Every eligible transmission is used (first transcript
of each window) with three draws of the other aircraft; intervals resample aircraft. The draft kept
transcripts whose first word is not an instruction word, which lets through transcripts with no callsign. Here a callsign
counts as present when at least half of its words occur at the start of the transcript; the draft's rule is also reported.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from atc_forecast.evaluation.addressee_v2 import callsign_heard  # noqa: E402
from atc_forecast.models.sbm import load_sbm  # noqa: E402
from atc_forecast.training.common import pick_device  # noqa: E402
from atc_forecast.training.data_v2 import MessageStore, WindowStore  # noqa: E402

SBM = "runs/v3d/sbm_ho_avail_s0.pt"
HIST = ("hist", "ctx", "wake", "engine", "n_engines", "state")
dev = pick_device(None)
ws = WindowStore(ROOT / "data/v3")
sbm = load_sbm(ROOT / SBM, dev)[0].eval()
icao, kind = ws.meta["icao24"].to_numpy(), ws.meta["kind"].to_numpy()
pool = ws.split("test")
is_test = np.zeros(len(icao), bool)
is_test[pool] = True


@torch.no_grad()
def p_me(ms, rows, cs_from=None, hist_from=None, bs=512):
    out = []
    for i in range(0, len(rows), bs):
        s = slice(i, i + bs)
        b = ms.batch(rows[s], dev)                      # rows are sorted, so the order is kept
        if cs_from is not None:
            b["cs_tokens"] = torch.as_tensor(ms.own_cs[cs_from[s]].astype(np.int64), device=dev)
        if hist_from is not None:
            h, _ = ws.batch(hist_from[s], dev, sort=False)
            b.update({k: h[k] for k in HIST})
        out.append(sbm.status_probs(b)[:, :2].sum(1).cpu().numpy())
    return np.concatenate(out)


def donors(ms, wid, cand, rng):
    d = rng.choice(cand, len(wid))
    while (bad := (icao[d] == icao[wid]) | (ms.own_cs[d] == ms.own_cs[wid]).all(1)).any():
        d[bad] = rng.choice(cand, bad.sum())
    return d


def share(p, wid, B=2000):
    """Percent with p > 0.5 (mean over donor draws) and a 95 % interval over aircraft."""
    y = 100 * (np.atleast_2d(p) > .5).mean(0)
    u, c = np.unique(icao[wid], return_inverse=True)
    n, s = np.bincount(c), np.bincount(c, y)
    W = np.random.default_rng(1).multinomial(len(u), np.full(len(u), 1 / len(u)), B)
    return [round(float(v), 1) for v in (y.mean(), *np.percentile((W @ s) / (W @ n), [2.5, 97.5]))]


def found(ms, rows):
    """Share of the predicted aircraft's callsign words that occur at the start of the transcript."""
    word = {v: k for k, v in ms.vocab.items()} if isinstance(ms.vocab, dict) else dict(enumerate(ms.vocab))
    text = ms.msgs["text"].to_numpy()[rows]
    own = [[word[int(t)] for t in ms.own_cs[w] if t > 0] for w in ms.window_id[rows]]
    return np.array([np.mean([w in t.split()[:len(o) + 2] for w in o]) for t, o in zip(text, own)])


ms = MessageStore(ROOT / "data/v3", "jacktol", ws)
rows = np.where((ms.variant == "own") & (ms.msgs["draw"].to_numpy() == 0) & is_test[ms.window_id])[0]
wid = ms.window_id[rows]
man = pool[kind[pool] == "maneuver"]
P = {"unchanged": [p_me(ms, rows)], "another callsign": [], "another history": [], "another history, before a maneuver": []}
for s in range(3):
    rng = np.random.default_rng(s)
    d, m = donors(ms, wid, pool, rng), donors(ms, wid, man, rng)
    P["another callsign"].append(p_me(ms, rows, cs_from=d))
    P["another history"].append(p_me(ms, rows, hist_from=d))
    P["another history, before a maneuver"].append(p_me(ms, rows, hist_from=m))
f, heard = found(ms, rows), callsign_heard(ms, rows)
group = {"callsign present": f >= .5, "callsign complete": f > .99, "callsign partly misrecognized": (f >= .5) & (f <= .99),
         "callsign missing": f < .5, "draft's first-word rule": heard}
res = {"sbm": SBM}
for g, m in group.items():
    res[g] = {"n": int(m.sum()), "aircraft": len(np.unique(icao[wid[m]])),
              **{k: share(np.array(v)[:, m], wid[m]) for k, v in P.items()}}
i = np.random.default_rng(0).choice(np.where(group["callsign present"])[0], 600, replace=False)
res["600 with callsign present, first draw"] = {k: round(float(100 * (v[0][i] > .5).mean()), 1) for k, v in P.items()}
for g, v in res.items():
    print(g, v)
(ROOT / "results/v3d/extra/callsign.json").write_text(json.dumps(res, indent=1))
