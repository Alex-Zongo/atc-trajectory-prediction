"""Are the history encoders of the SBM and the CTP redundant? (journal-version design question)

    uv run python scripts/synthetic/encoder_overlap.py     -> results/v3d/extra/encoder_overlap.json

1. Linear CKA between the encoded histories of the trained models (test windows).
2. Swap test: a linear map (ridge, training windows) from another encoder's 8 tokens to the tokens the
   model expects, with nothing else retrained. If the swapped model predicts as well, that encoder
   already holds the information. Random encoder = control, shuffled history = no information.
Synthetic data only. Every trained encoder comes from a single training run.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from atc_forecast.evaluation.metrics_v2 import energy  # noqa: E402
from atc_forecast.models.ctp import load_ctp, seeded_noise  # noqa: E402
from atc_forecast.models.encoders import HistoryEncoder  # noqa: E402
from atc_forecast.models.sbm import load_sbm  # noqa: E402
from atc_forecast.training.common import pick_device  # noqa: E402
from atc_forecast.training.data_v2 import MessageStore, WindowStore  # noqa: E402

dev = pick_device(None)
rng = np.random.default_rng(0)
ws = WindowStore(ROOT / "data/v3")
sbm = load_sbm(ROOT / "runs/v3d/sbm_ho_avail_s0.pt", dev)[0].eval()
ctp = load_ctp(ROOT / "runs/v3d/ctp_atoms_s0.pt", dev)[0]
only = load_ctp(ROOT / "runs/v3d/ctp_none_all_s0.pt", dev)[0]
torch.manual_seed(0)
rand = HistoryEncoder(128, 2, 0.0).to(dev).eval()
own_s, own_c = sbm.hist, ctp.hist
E = {"sbm": own_s, "ctp": own_c, "adsb": only.hist, "random": rand}
KEYS = ("hist", "ctx", "wake", "engine", "n_engines")


@torch.no_grad()
def feats(enc, idx):
    out = []
    for i in range(0, len(idx), 1024):
        b, _ = ws.batch(idx[i:i + 1024], dev)
        out.append(enc(*(b[k] for k in KEYS)).flatten(1).cpu().double())
    return torch.cat(out)


def cka(A, B):
    A, B = A - A.mean(0), B - B.mean(0)
    return float((A.T @ B).norm() ** 2 / ((A.T @ A).norm() * (B.T @ B).norm()))


class Mapped(nn.Module):
    """enc, then a linear map to the tokens another model expects."""

    def __init__(self, enc, F, T, lam=1e-3):
        super().__init__()
        self.enc = enc
        mf, mt = F.mean(0), T.mean(0)
        X, Y = F - mf, T - mt
        G = X.T @ X
        G += lam * G.diagonal().mean() * torch.eye(len(G), dtype=G.dtype)
        W = torch.linalg.solve(G, X.T @ Y)
        self.W, self.mf, self.mt = (t.float().to(dev) for t in (W, mf, mt))

    def forward(self, *a):
        h = self.enc(*a)
        return ((h.flatten(1) - self.mf) @ self.W + self.mt).reshape(h.shape)


class Shuffled(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, *a):
        return self.enc(*a).roll(1, 0)


te = ws.split("test")
kind = ws.meta["kind"].to_numpy()
icao = ws.meta["icao24"].to_numpy()
tr = np.sort(rng.choice(ws.split("train"), 40000, replace=False))
sel = np.sort(rng.choice(te, 6000, replace=False))
Ftr = {k: feats(e, tr) for k, e in E.items()}
Fte = {k: feats(e, sel) for k, e in E.items()}
res = {"cka": {f"{a}-{b}": round(cka(Fte[a], Fte[b]), 3)
               for a, b in (("sbm", "ctp"), ("adsb", "ctp"), ("sbm", "random"), ("ctp", "random"))}}
print(res, flush=True)

enc_c = {"own": own_c, "adsb+map": Mapped(only.hist, Ftr["adsb"], Ftr["ctp"]),
         "sbm+map": Mapped(own_s, Ftr["sbm"], Ftr["ctp"]), "random+map": Mapped(rand, Ftr["random"], Ftr["ctp"]),
         "shuffled": Shuffled(own_c)}
groups = {"maneuver": np.sort(rng.choice(te[kind[te] == "maneuver"], 1500, replace=False)),
          "no instruction": np.sort(rng.choice(te[kind[te] == "background"], 1500, replace=False))}


def boot(d, base, idx, B=2000):
    u, c = np.unique(icao[idx], return_inverse=True)
    W = np.random.default_rng(1).multinomial(len(u), np.full(len(u), 1 / len(u)), B)
    r = 100 * (W @ np.bincount(c, d)) / (W @ np.bincount(c, base))
    return [round(float(v), 1) for v in (100 * d.sum() / base.sum(), *np.percentile(r, [2.5, 97.5]))]


res["ctp"] = {}
for g, idx in groups.items():
    es = {}
    for name, enc in enc_c.items():
        ctp.hist = enc
        out = []
        for i in range(0, len(idx), 100):
            j = idx[i:i + 100]
            z = ws.z_true[j].copy()
            if g != "maneuver":
                z[:, 0], z[:, 1:] = 1, 0
            b, _ = ws.batch(j, dev, z=z)
            v = ctp.sample(b, 36, seeded_noise(j, 36, ctp.space.shape))
            X, y = v.cumsum(2)[..., :2].cpu().numpy(), b["fut_vel"].cumsum(1)[..., :2].cpu().numpy()
            out.append(energy(X.astype(np.float64), y.astype(np.float64)))
        es[name] = np.concatenate(out)
    res["ctp"][g] = {n: {"es_h": round(float(e.mean()), 1), "change_pct": boot(e - es["own"], es["own"], idx)}
                     for n, e in es.items()}
    print(g, res["ctp"][g], flush=True)
ctp.hist = own_c

ms = MessageStore(ROOT / "data/v3", "jacktol_ho", ws)
ist = np.zeros(len(icao), bool)
ist[te] = True
rows = np.where((ms.msgs["draw"].to_numpy() == 0) & ist[ms.window_id])[0]
enc_s = {"own": own_s, "ctp+map": Mapped(own_c, Ftr["ctp"], Ftr["sbm"]),
         "random+map": Mapped(rand, Ftr["random"], Ftr["sbm"]), "shuffled": Shuffled(own_s)}
res["sbm"] = {"n": len(rows)}
for name, enc in enc_s.items():
    sbm.hist = enc
    p, t = [], []
    with torch.no_grad():
        for i in range(0, len(rows), 512):
            b = ms.batch(rows[i:i + 512], dev)
            p.append(sbm.status_probs(b).cpu().numpy())
            t.append(b["z"][:, 0].cpu().numpy())
    p, t = np.concatenate(p), np.concatenate(t)
    res["sbm"][name] = {"status_acc": round(100 * float((p.argmax(1) == t).mean()), 2),
                        "status_nll": round(float(-np.log(p[np.arange(len(t)), t] + 1e-9).mean()), 4)}
    print(name, res["sbm"][name], flush=True)
(ROOT / "results/v3d/extra/encoder_overlap.json").write_text(json.dumps(res, indent=1))
