"""Per-transmission minADE6 (horizontal, m) of sampling and of the most probable instruction, with a paired interval.

    python scripts/synthetic/minade_run.py run SEED     one sampling seed -> $WORK/minade_e<SEED>.npz
    python scripts/synthetic/minade_run.py analyze      -> $WORK/minade.json
"""
import json, os, sys, types
import numpy as np
RUNS, WORK = os.environ.get("RUNS", "runs/v3d"), os.environ.get("WORK", "results/v3d/extra")
RES = os.environ.get("RES", "results/v3d")
COND = ["mode", "composed"]
if sys.argv[1] == "run":
    from atc_forecast.training.data_v2 import MessageStore, WindowStore
    from atc_forecast.training.common import pick_device
    from atc_forecast.models.sbm import load_sbm
    from atc_forecast.models.ctp import load_ctp
    from atc_forecast.evaluation.compose_v2 import run_batch
    from atc_forecast.evaluation.metrics_v2 import positions_from_velocities, nested, min_ade
    seed = int(sys.argv[2]); dev = pick_device(None)
    ws = WindowStore("data/v3"); ms = MessageStore("data/v3", "jacktol", ws)
    models = {"sbm": load_sbm(f"{RUNS}/sbm_ho_avail_s0.pt", dev)[0], "ctp": load_ctp(f"{RUNS}/ctp_atoms_s0.pt", dev)[0]}
    models["sbm"].constrain = True
    E = np.load(f"{RES}/eval_main_e{seed}.npz"); rows = np.sort(E["row"])
    a = types.SimpleNamespace(k=12, s=6, beam=16, nfe=12, method="euler", seed=seed, only=COND)
    g, rec = nested(12, 6), {}
    for i in range(0, len(rows), 64):
        b = ms.batch(rows[i:i + 64], dev); y = positions_from_velocities(b["fut_vel"].cpu().numpy())
        out = run_batch(models, b, a)
        rec.setdefault("row", []).append(np.asarray(b["msg_row"]))
        for c in COND:
            X = positions_from_velocities(out[c].cpu().numpy())
            rec.setdefault(c, []).append(min_ade(X[..., :2], y[..., :2], 6, g))
            rec.setdefault(c + "/ade", []).append(np.linalg.norm(X[..., :2].mean(1) - y[..., :2], axis=-1).mean(1))
    np.savez(f"{WORK}/minade_e{seed}.npz", **{k: np.concatenate(v) for k, v in rec.items()})
    print("MINADE_DONE")
else:
    M, res = [np.load(f"{WORK}/minade_e{s}.npz") for s in range(3)], {}
    E = [np.load(f"{RES}/eval_main_e{s}.npz") for s in range(3)]
    o = [np.argsort(e["row"]) for e in E]; om = [np.argsort(m["row"]) for m in M]
    var = E[0]["variant"][o[0]]
    for e, m, i, j in zip(E, M, o, om):
        assert (e["row"][i] == m["row"][j]).all()
        res.setdefault("ADE check, median abs difference (m)", []).append(
            [float(np.median(abs(e[c + "/ade_h"][i] - m[c + "/ade"][j]))) for c in COND])
    V = {f"{k}": np.mean([m[c][j] for m, j in zip(M, om)], 0) for k, c in (("mode", "mode"), ("composed", "composed"))}
    V |= {f"{c}/{k}": np.mean([e[f"{c}/{k}"][i] for e, i in zip(E, o)], 0) for c in COND for k in ("ade_h", "energy_h")}
    rng = np.random.default_rng(0)
    for grp, sel in (("own", var == "own"), ("all", np.ones(len(var), bool))):
        for name, a, b in (("minADE6", V["mode"], V["composed"]), ("ADE", V["mode/ade_h"], V["composed/ade_h"]),
                           ("energy", V["mode/energy_h"], V["composed/energy_h"])):
            a, b = a[sel], b[sel]; W = rng.integers(0, len(a), (4000, len(a)))
            A, B = a[W].mean(1), b[W].mean(1)
            res[f"{grp}/{name}"] = dict(n=len(a), mode=a.mean(), sampling=b.mean(), diff=b.mean() - a.mean(),
                diff_ci=list(np.percentile(B - A, [2.5, 97.5])), pct=100 * (b.mean() / a.mean() - 1),
                pct_ci=list(100 * np.percentile(B / A - 1, [2.5, 97.5])))
    json.dump(res, open(f"{WORK}/minade.json", "w"), indent=1, default=float)
    for k, v in res.items():
        print(k, {q: np.round(x, 2).tolist() for q, x in v.items()} if isinstance(v, dict) else v)
