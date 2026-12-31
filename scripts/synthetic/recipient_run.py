"""Synthetic diagnosis: messages for another aircraft (and the other variants for reference).
Same windows, messages, seeds and models as results/v3c/eval_main_e0 (sampling seed 0)."""
import os
RES = os.environ.get("RES", "results/v3d")            # evaluations of the round
RUNS = os.environ.get("RUNS", "runs/v3d")             # trajectory models
SBM_PT = os.environ.get("SBM_PT", "runs/v3d/sbm_ho_avail_s0.pt")
WORK = os.environ.get("WORK", RES + "/extra")         # per-seed intermediate files
FIG = os.environ.get("FIG", "figures/v3/data")        # figure data
PI_TR = float(os.environ.get("PI_TR", 0.513))         # share of motion instructions for this aircraft in SBM training
import sys, json
import numpy as np, torch
from atc_forecast.training.data_v2 import MessageStore, WindowStore
from atc_forecast.training.common import pick_device
from atc_forecast.models.sbm import load_sbm, window_generators
from atc_forecast.models.ctp import load_ctp
from atc_forecast.evaluation.compose_v2 import fixed_messages, ctp_samples
from atc_forecast.evaluation.metrics_v2 import positions_from_velocities, energy, nested
from atc_forecast.data import atoms as A

OUT = sys.argv[1]; SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
dev = pick_device(None)
ws = WindowStore("data/v3"); ms = MessageStore("data/v3", "jacktol", ws)
sbm = load_sbm(SBM_PT, dev)[0]; sbm.constrain = True
ctp = load_ctp(f"{RUNS}/ctp_atoms_s0.pt", dev)[0]
pool = ws.split("test")
win = np.sort(np.random.default_rng(99).choice(pool, min(5000, len(pool)), replace=False))
rows = fixed_messages(ms, win)
variant = ms.variant[rows]
OWN = A.STATUS.index("own_motion")
K, S = 12, 6
g_all = nested(K, S)
rec = {k: [] for k in ("row", "variant", "p_own", "p_ownother", "p_other", "n_own_draws",
                       "es_comp", "es_comp_nonown", "es_ownonly")}
for v in ("other", "own_other", "own", "maintain"):
    rv = rows[variant == v]
    for i in range(0, len(rv), 64):
        r = rv[i:i + 64]
        b = ms.batch(r, dev)
        with torch.no_grad():
            enc = sbm.encode(b)
            ps = sbm.status_probs(b, enc).cpu().numpy()
            zs = sbm.sample(b, K, window_generators(b["window_id"], SEED), enc=enc)
        st = zs[..., 0].cpu().numpy()                     # [B, K]
        rec["row"].append(r); rec["variant"].append(np.full(len(r), v))
        rec["p_own"].append(ps[:, 0]); rec["p_ownother"].append(ps[:, 1]); rec["p_other"].append(ps[:, 2])
        rec["n_own_draws"].append((st == OWN).sum(1))
        if v != "other":
            nan = np.full(len(r), np.nan)
            for k in ("es_comp", "es_comp_nonown", "es_ownonly"): rec[k].append(nan)
            continue
        with torch.no_grad():
            V = ctp_samples(ctp, b, zs, K, S, SEED, 12, "euler")
        X = positions_from_velocities(V.cpu().numpy())[..., :2]
        y = positions_from_velocities(b["fut_vel"].cpu().numpy())[..., :2]
        e_c, e_n, e_o = [], [], []
        for j in range(len(r)):
            e_c.append(energy(X[j:j+1], y[j:j+1], g_all)[0])
            keep = np.repeat(st[j] != OWN, S)
            if keep.any(): e_n.append(energy(X[j:j+1, keep], y[j:j+1], g_all[keep])[0])
            else: e_n.append(np.nan)
            if (~keep).any(): e_o.append(energy(X[j:j+1, ~keep], y[j:j+1], g_all[~keep])[0])
            else: e_o.append(np.nan)
        rec["es_comp"].append(np.array(e_c)); rec["es_comp_nonown"].append(np.array(e_n))
        rec["es_ownonly"].append(np.array(e_o))
    print(v, "done", flush=True)
np.savez_compressed(OUT, **{k: np.concatenate(x) for k, x in rec.items()})
print("DIAG_DONE")
