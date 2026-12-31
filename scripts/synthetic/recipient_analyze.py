import os
RES = os.environ.get("RES", "results/v3d")            # evaluations of the round
RUNS = os.environ.get("RUNS", "runs/v3d")             # trajectory models
SBM_PT = os.environ.get("SBM_PT", "runs/v3d/sbm_ho_avail_s0.pt")
WORK = os.environ.get("WORK", RES + "/extra")         # per-seed intermediate files
FIG = os.environ.get("FIG", "figures/v3/data")        # figure data
PI_TR = float(os.environ.get("PI_TR", 0.513))         # share of motion instructions for this aircraft in SBM training
import sys, numpy as np, pandas as pd
from atc_forecast.training.data_v2 import MessageStore, WindowStore
ws = WindowStore("data/v3"); ms = MessageStore("data/v3", "jacktol", ws)
parts = []
for sd in (0, 1, 2):
    D = np.load(f"{WORK}/diag_e{sd}.npz")
    E = np.load(f"{RES}/eval_main_e{sd}.npz")
    x = pd.DataFrame({k: D[k] for k in D.files})
    e = pd.DataFrame({"row": E["row"], "hist_es": E["hist_only/energy_h"], "oracle": E["oracle/energy_h"],
                      "comp_eval": E["composed/energy_h"], "mode": E["mode/energy_h"]})
    x = x.merge(e, on="row"); x["seed"] = sd; parts.append(x)
d = pd.concat(parts, ignore_index=True)   # one row per (transmission, sampling seed): shares and means average over seeds
print("instances", len(d), "seeds", sorted(d.seed.unique()))
m = ms.msgs.loc[d.row]
d["text"], d["said"] = m.text.values, m.said.values
KEY = ("turn", "climb", "descend", "maintain", "reduce", "increase", "contact", "fly", "proceed",
       "cleared", "expect", "say", "speed", "heading", "squawk", "traffic", "monitor", "direct", "resume")
def cs_words(said):
    w = said.split(); out = []
    for x in w:
        if x in KEY: break
        out.append(x)
    return out
def evidence(said, text):
    c = cs_words(said)
    if not c: return "no callsign spoken"
    t = set(text.split()); hit = sum(x in t for x in c) / len(c)
    return "callsign kept" if hit >= 0.99 else "callsign lost" if hit == 0 else "callsign partly lost"
d["evidence"] = [evidence(s, t) for s, t in zip(d.said, d.text)]
o = d[d.variant == "other"].copy()
print("check: diag composed vs eval composed, median abs diff", float(np.nanmedian(np.abs(o.es_comp - o.comp_eval))))
print(f"\n== messages for another aircraft: n={len(o)}")
print(f"ES (m): hist {o.hist_es.mean():.0f}  no-instruction (label) {o.oracle.mean():.0f}  "
      f"most probable {o['mode'].mean():.0f}  sampling {o.es_comp.mean():.0f}")
print(f"mean P(own motion) {o.p_own.mean():.3f}   share with >=1 own-motion draw {(o.n_own_draws>0).mean():.3f}   mean own-motion draws {o.n_own_draws.mean():.2f}/12")
gap = (o.es_comp - o.oracle)
print("\n-- by callsign evidence")
for k, g in o.groupby("evidence"):
    print(f"{k:22s} n={len(g):5d} ({len(g)/len(o):.0%})  P(own)={g.p_own.mean():.3f}  draws>0={(g.n_own_draws>0).mean():.2f}  "
          f"hist {g.hist_es.mean():5.0f}  noinstr {g.oracle.mean():5.0f}  sampling {g.es_comp.mean():5.0f}  "
          f"share of excess {(g.es_comp-g.oracle).sum()/gap.sum():.0%}")
print("\n-- by number of own-motion draws (of 12)")
o["nb"] = pd.cut(o.n_own_draws, [-1, 0, 3, 8, 12], labels=["0", "1-3", "4-8", "9-12"])
for k, g in o.groupby("nb", observed=True):
    print(f"draws {k:5s} n={len(g):5d} ({len(g)/len(o):.0%})  hist {g.hist_es.mean():5.0f}  noinstr {g.oracle.mean():5.0f}  "
          f"sampling {g.es_comp.mean():5.0f}  sampling w/o own-motion draws {g.es_comp_nonown.mean():5.0f}  "
          f"share of excess {(g.es_comp-g.oracle).sum()/gap.sum():.0%}")
print(f"\ncounterfactual, own-motion draws removed (where any non-own draw left): "
      f"{o.es_comp_nonown.mean():.0f} m (n={o.es_comp_nonown.notna().sum()})")
print("\n-- is P(own motion) calibrated? all variants, own-motion label share per bin")
d["is_own"] = (d.variant == "own")
d["pb"] = pd.cut(d.p_own, [0, .05, .2, .4, .6, .8, .95, 1.0001], include_lowest=True)
for k, g in d.groupby("pb", observed=True):
    print(f"P(own) {str(k):16s} n={len(g):5d}  mean P {g.p_own.mean():.3f}  actual own share {g.is_own.mean():.3f}  "
          + "  ".join(f"{v}:{(g.variant==v).sum()}" for v in ("own", "own_other", "other", "maintain")))
print("\n-- callsign evidence on own-instruction messages (the other side of the trade)")
w = d[d.variant == "own"]
for k, g in w.groupby("evidence"):
    print(f"{k:22s} n={len(g):5d} ({len(g)/len(w):.0%})  P(own)={g.p_own.mean():.3f}  hist {g.hist_es.mean():5.0f}  "
          f"label {g.oracle.mean():5.0f}  most probable {g['mode'].mean():5.0f}  sampling {g.comp_eval.mean():5.0f}")
print("\n-- examples: other-aircraft, callsign kept, highest P(own)")
for _, r in o[o.evidence == "callsign kept"].nlargest(8, "p_own").iterrows():
    tgt = ws.meta.callsign.iloc[ms.window_id[r.row]] if hasattr(ms, "window_id") else ""
    print(f"  P(own)={r.p_own:.2f} target {tgt:8s} | text: {r.text[:70]}")
d.to_csv(sys.argv[1], index=False)
