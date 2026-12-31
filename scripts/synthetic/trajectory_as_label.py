"""Can the flown trajectory tell which interpretation was right? (journal-version design question)

    uv run python scripts/synthetic/trajectory_as_label.py   -> results/v3d/extra/trajectory_as_label.json

The 16 best SBM interpretations are re-ranked by q(Z|O,X) p(c|X,Z), with p from the mixture-density
model (closed-form density). An interpretation is correct when its motion content matches the label (the two
statuses without a motion instruction count as one: the trajectory models treat them alike).
CAUTION: synthetic labels are derived from the same future trajectory, so this is an upper bound.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from atc_forecast.models.baselines import load_mdn  # noqa: E402
from atc_forecast.models.sbm import load_sbm  # noqa: E402
from atc_forecast.training.common import pick_device  # noqa: E402
from atc_forecast.training.data_v2 import MessageStore, WindowStore  # noqa: E402

dev = pick_device(None)
ws = WindowStore(ROOT / "data/v3")
sbm = load_sbm(ROOT / "runs/v3d/sbm_ho_avail_s0.pt", dev)[0].eval()
mdn = load_mdn(ROOT / "runs/v3d/mdn_s0.pt", dev)
mdn = (mdn[0] if isinstance(mdn, tuple) else mdn).eval()
ms = MessageStore(ROOT / "data/v3", "jacktol_ho", ws)
is_te = np.zeros(len(ws.meta), bool)
is_te[ws.split("test")] = True
rows = np.where((ms.msgs["draw"].to_numpy() == 0) & is_te[ms.window_id]
                & (ms.variant != "swap"))[0]           # swap: counterexamples whose motion contradicts the label by design
icao = ws.meta["icao24"].to_numpy()[ms.window_id[rows]]
K, H = 16, ("hist", "ctx", "wake", "engine", "n_engines", "state")
canon = lambda z: np.where(z[..., :1] == 0, z, np.array([1, 0, 0, 0]))
Z, LQ, LP, T = [], [], [], []
with torch.no_grad():
    for i in range(0, len(rows), 256):
        r = rows[i:i + 256]
        b = ms.batch(r, dev)
        w, _ = ws.batch(ms.window_id[r], dev, sort=False)
        z, lq = sbm.beam(b, K)[:2]
        B, k = z.shape[:2]
        rep = {n: w[n].repeat_interleave(k, 0) for n in H}
        rep["z"] = z.reshape(B * k, 4)
        x = mdn.space.encode(w["fut_vel"] - w["center"][:, None])[..., 0].repeat_interleave(k, 0)
        lg, mu, ls = mdn.params(rep)
        lp = (-0.5 * ((x[:, None] - mu) / ls.exp()) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1)
        LP.append(torch.logsumexp(lg.log_softmax(-1) + lp, -1).view(B, k).cpu().numpy())
        Z.append(canon(z.cpu().numpy())), LQ.append(lq.cpu().numpy()), T.append(canon(b["z"].cpu().numpy()))
Z, LQ, LP, T = map(np.concatenate, (Z, LQ, LP, T))
ok = (Z == T[:, None]).all(-1)
n = np.arange(len(T))
a, p = ok[n, LQ.argmax(1)], ok[n, (LQ + LP).argmax(1)]
conf = np.exp(LQ.max(1))
var = ms.variant[rows]
u, c = np.unique(icao, return_inverse=True)
W = np.random.default_rng(1).multinomial(len(u), np.full(len(u), 1 / len(u)), 2000)
res = {}
own = var == "own"
sel = {"all": n >= 0, "own q<0.8": own & (conf < .8), "other q<0.8": (var == "other") & (conf < .8), "q<0.95": conf < .95, "q<0.8": conf < .8,
       **{f"variant {v}": var == v for v in np.unique(var)}}
for g, m in sel.items():
    d = p[m].astype(float) - a[m]
    ci = np.nanpercentile((W @ np.bincount(c[m], d, len(u))) / (W @ np.bincount(c[m], minlength=len(u))), [2.5, 97.5])
    res[g] = {"n": int(m.sum()), "sbm": round(100 * a[m].mean(), 1), "sbm+trajectory": round(100 * p[m].mean(), 1),
              "gain": [round(100 * v, 1) for v in (d.mean(), *ci)], "fixed": int((p & ~a)[m].sum()),
              "broken": int((a & ~p)[m].sum()), "label_in_16": round(100 * ok[m].any(1).mean(), 1)}
    print(g, res[g])
(ROOT / "results/v3d/extra/trajectory_as_label.json").write_text(json.dumps(res, indent=1))
