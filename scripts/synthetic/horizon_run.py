"""Synthetic-only: error over the horizon, physical plausibility, and cost per prediction.
Full fixed synthetic test set, one sampling seed per run; the timing runs with seed 0 only."""
import os
RES = os.environ.get("RES", "results/v3d")            # evaluations of the round
RUNS = os.environ.get("RUNS", "runs/v3d")             # trajectory models
SBM_PT = os.environ.get("SBM_PT", "runs/v3d/sbm_ho_avail_s0.pt")
WORK = os.environ.get("WORK", RES + "/extra")         # per-seed intermediate files
FIG = os.environ.get("FIG", "figures/v3/data")        # figure data
PI_TR = float(os.environ.get("PI_TR", 0.513))         # share of motion instructions for this aircraft in SBM training
import sys, time, json, types
import numpy as np, torch
from atc_forecast.training.data_v2 import MessageStore, WindowStore
from atc_forecast.training.common import pick_device
from atc_forecast.models.sbm import load_sbm, window_generators
from atc_forecast.models.ctp import load_ctp
from atc_forecast.models.baselines import load_mdn
from atc_forecast.evaluation.compose_v2 import fixed_messages, run_batch
from atc_forecast.evaluation.metrics_v2 import positions_from_velocities, nested

OUT = sys.argv[1]; SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
dev = pick_device(None)
ws = WindowStore("data/v3"); ms = MessageStore("data/v3", "jacktol", ws)
models = {"sbm": load_sbm(SBM_PT, dev)[0],
          "ctp": load_ctp(f"{RUNS}/ctp_atoms_s0.pt", dev)[0],
          "hist_only": load_ctp(f"{RUNS}/ctp_none_s0.pt", dev)[0],
          "direct_init": load_ctp(f"{RUNS}/ctp_text_fair_init_s0.pt", dev)[0],
          "mdn": load_mdn(f"{RUNS}/mdn_s0.pt", dev)[0]}
models["sbm"].constrain = True
pool = ws.split("test")
win = np.sort(np.random.default_rng(99).choice(pool, min(5000, len(pool)), replace=False))
rows = fixed_messages(ms, win); variant = ms.variant[rows]
rng = np.random.default_rng(7)
take = {"own": None, "maintain": None, "own_other": None, "other": None}   # full fixed test set
sel = np.concatenate([np.sort(rows[variant == v]) for v in take])
COND = ["hist_only", "oracle", "mode", "composed", "direct_init", "mdn_composed"]
a = types.SimpleNamespace(k=12, s=6, beam=16, nfe=12, method="euler", seed=SEED, only=COND)
K, S = 12, 6; g = nested(K, S)
ft = 3.28084

def lead_scores(X, y):
    """per-lead horizontal energy score and ensemble-mean error [B, 60]; vertical ES (ft)."""
    out = {}
    for name, sl, unit in (("h", slice(0, 2), 1.0), ("v", slice(2, 3), ft)):
        Xp, yp = X[..., sl], y[..., sl]                         # [B,N,60,d], [B,60,d]
        t1 = np.linalg.norm(Xp - yp[:, None], axis=-1).mean(1)  # [B,60]
        D = np.linalg.norm(Xp[:, :, None] - Xp[:, None], axis=-1)  # [B,N,N,60]
        pair = g[:, None] != g[None, :] if X.shape[1] == len(g) else ~np.eye(X.shape[1], dtype=bool)
        t2 = D[:, pair].mean(1)
        out[f"es_{name}"] = (t1 - 0.5 * t2) * unit
        out[f"err_{name}"] = np.linalg.norm(Xp.mean(1) - yp, axis=-1) * unit
    return out

def kinematics(V):
    """V [..., 60, 3] velocity (m/s, 1 Hz). Turn rate deg/s, vertical rate ft/min, speed change kt/s."""
    hdg = np.degrees(np.arctan2(V[..., 1], V[..., 0]))
    dh = (np.diff(hdg, axis=-1) + 180) % 360 - 180
    vs = V[..., 2] * ft * 60
    gs = np.linalg.norm(V[..., :2], axis=-1) * 1.94384
    return np.abs(dh), np.abs(vs), np.abs(np.diff(gs, axis=-1))

rec = {k: [] for k in ("row", "variant")}
kin = {}
HAVE = os.path.exists(OUT)                  # predictions already saved: only the timing is left
for v in (() if HAVE else take):
    rv = sel[np.isin(sel, rows[variant == v])]
    for i in range(0, len(rv), 32):
        b = ms.batch(rv[i:i + 32], dev); r = np.asarray(b["msg_row"])
        rec["row"].append(r); rec["variant"].append(np.full(len(r), v))
        yv = b["fut_vel"].cpu().numpy(); y = positions_from_velocities(yv)
        out = run_batch(models, b, a)
        for c in COND:
            Vc = out[c].cpu().numpy(); X = positions_from_velocities(Vc)
            for k, x in lead_scores(X, y).items(): rec.setdefault(f"{c}/{k}", []).append(x.astype(np.float32))
            tr, vr, ac = kinematics(Vc[:, ::6])       # 12 of 72 trajectories per message for the distributions
            for nm, x in (("turn", tr), ("vrate", vr), ("accel", ac)):
                kin.setdefault((c, nm), []).append(x.ravel().astype(np.float32))
        tr, vr, ac = kinematics(yv)
        for nm, x in (("turn", tr), ("vrate", vr), ("accel", ac)):
            kin.setdefault(("flown", nm), []).append(x.ravel().astype(np.float32))
        raw = ws.raw_future[ws.meta["raw_row"].to_numpy()[ms.window_id[r]]]
        rec.setdefault("raw_shape", [np.array(raw.shape)])
    print(v, "done", flush=True)
if not HAVE:
    save = {k: np.concatenate(x) for k, x in rec.items() if k != "raw_shape"}
    for (c, nm), x in kin.items(): save[f"kin/{c}/{nm}"] = np.concatenate(x)
    np.savez_compressed(OUT + ".tmp.npz", **save); os.replace(OUT + ".tmp.npz", OUT)   # never leaves a partial file
if SEED != 0:
    print("EXTRA_DONE"); sys.exit(0)        # timing once, with seed 0

# ---------------- cost per prediction: one transmission, 72 trajectories, and a batch of 64
b1 = ms.batch(sel[:1], dev); b64 = ms.batch(sel[:64], dev)
kind = torch.device(dev).type
sync = torch.mps.synchronize if kind == "mps" else torch.cuda.synchronize if kind == "cuda" else (lambda: None)
def timeit(fn, n=15):
    fn(); sync(); t = time.perf_counter()
    for _ in range(n): fn()
    sync(); return (time.perf_counter() - t) / n * 1000
sbm, ctp, mdn = models["sbm"], models["ctp"], models["mdn"]
cost = {}
for name, b in (("1", b1), ("64", b64)):
    with torch.no_grad():
        zs = sbm.sample(b, K, window_generators(b["window_id"], 0))
        cost[f"sbm_sample12_{name}"] = timeit(lambda: sbm.sample(b, K, window_generators(b["window_id"], 0)))
        cost[f"sbm_beam_{name}"] = timeit(lambda: sbm.beam(b, width=16))
        for meth, nfe in (("euler", 12), ("heun", 6), ("euler", 32), ("heun", 32)):
            cost[f"ctp_{meth}{nfe}_{name}"] = timeit(lambda: ctp.sample(b, S, z=zs, nfe=nfe, method=meth), n=8)
        gens = lambda: [torch.Generator().manual_seed(int(w)) for w in np.asarray(b["window_id"])]
        cost[f"mdn_{name}"] = timeit(lambda: torch.cat([mdn.sample({**b, "z": zs[:, k]}, S, generators=gens()) for k in range(K)], 1))
cost["device"] = str(dev)
json.dump(cost, open(OUT.replace(".npz", "_cost.json"), "w"), indent=1)
print(json.dumps(cost, indent=1)); print("EXTRA_DONE")
