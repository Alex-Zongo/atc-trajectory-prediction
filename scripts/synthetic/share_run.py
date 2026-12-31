"""Prior correction of the SBM status probability, synthetic test set (sampling seed 0).
For each declared operating share pi of motion instructions for this aircraft, the status
distribution is rescaled from the training share and the K interpretations redrawn with the
same random numbers. Messages whose 12 draws are unchanged keep their evaluation scores."""
import os
RES = os.environ.get("RES", "results/v3d")            # evaluations of the round
RUNS = os.environ.get("RUNS", "runs/v3d")             # trajectory models
SBM_PT = os.environ.get("SBM_PT", "runs/v3d/sbm_ho_avail_s0.pt")
WORK = os.environ.get("WORK", RES + "/extra")         # per-seed intermediate files
FIG = os.environ.get("FIG", "figures/v3/data")        # figure data
PI_TR = float(os.environ.get("PI_TR", 0.513))         # share of motion instructions for this aircraft in SBM training
import sys, numpy as np, torch
from atc_forecast.training.data_v2 import MessageStore, WindowStore
from atc_forecast.training.common import pick_device
from atc_forecast.models.sbm import load_sbm, window_generators
from atc_forecast.models.ctp import load_ctp
from atc_forecast.evaluation.compose_v2 import fixed_messages, ctp_samples, per_message
from atc_forecast.evaluation.metrics_v2 import positions_from_velocities, nested

OUT = sys.argv[1]; SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
PIS = [0.35, 0.20, 0.10, 0.05]
dev = pick_device(None)
ws = WindowStore("data/v3"); ms = MessageStore("data/v3", "jacktol", ws)
sbm = load_sbm(SBM_PT, dev)[0]; sbm.constrain = True
ctp = load_ctp(f"{RUNS}/ctp_atoms_s0.pt", dev)[0]
E = np.load(f"{RES}/eval_main_e{SEED}.npz")
base = {int(r): (h, v) for r, h, v in zip(E["row"], E["composed/energy_h"], E["composed/energy_v"])}
pool = ws.split("test")
win = np.sort(np.random.default_rng(99).choice(pool, min(5000, len(pool)), replace=False))
rows = fixed_messages(ms, win); variant = ms.variant[rows]
K, S = 12, 6; g = nested(K, S)
rec = {"row": [], "variant": [], "p_own": []}
for p in PIS:
    for k in ("h", "v", "changed", "p_adj"): rec[f"{p}_{k}"] = []
done, t_changed = 0, 0
for v in ("own", "maintain", "own_other", "other"):
    rv = rows[variant == v]
    for i in range(0, len(rv), 64):
        b = ms.batch(rv[i:i + 64], dev); r = np.asarray(b["msg_row"])
        with torch.no_grad():
            enc = sbm.encode(b); ps = sbm.status_probs(b, enc)
            z0 = sbm.sample(b, K, window_generators(b["window_id"], SEED), enc=enc)
            zc = sbm.sample(b, K, window_generators(b["window_id"], SEED), enc=enc, p_status=ps)
            assert torch.equal(z0, zc), "p_status path must reproduce the evaluation draws"
        y = positions_from_velocities(b["fut_vel"].cpu().numpy())
        rec["row"].append(r); rec["variant"].append(np.full(len(r), v)); rec["p_own"].append(ps[:, 0].cpu().numpy())
        for p in PIS:
            w = torch.tensor([p / PI_TR, (1 - p) / (1 - PI_TR), (1 - p) / (1 - PI_TR)], device=ps.device)
            pa = ps * w; pa = pa / pa.sum(1, keepdim=True)
            with torch.no_grad():
                za = sbm.sample(b, K, window_generators(b["window_id"], SEED), enc=enc, p_status=pa)
            ch = ~(za == z0).all(-1).all(-1)
            h = np.array([base[int(x)][0] for x in r], float); vv = np.array([base[int(x)][1] for x in r], float)
            idx = torch.where(ch)[0]
            if len(idx):
                sub = ms.batch(r[idx.cpu().numpy()], dev)
                with torch.no_grad():
                    V = ctp_samples(ctp, sub, za[idx], K, S, SEED, 12, "euler")
                X = positions_from_velocities(V.cpu().numpy())
                pm = per_message(X, y[idx.cpu().numpy()], g)
                h[idx.cpu().numpy()] = pm["energy_h"]; vv[idx.cpu().numpy()] = pm["energy_v"]
                t_changed += len(idx)
            rec[f"{p}_h"].append(h); rec[f"{p}_v"].append(vv)
            rec[f"{p}_changed"].append(ch.cpu().numpy()); rec[f"{p}_p_adj"].append(pa[:, 0].cpu().numpy())
        done += len(r)
        if (i // 64) % 10 == 0: print(f"{v} {done}/{len(rows)} recomputed {t_changed}", flush=True)
np.savez_compressed(OUT, **{k: np.concatenate(x) for k, x in rec.items()})
print("PRIOR_DONE")
