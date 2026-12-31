"""How often the SBM identifies the recipient, on the fixed synthetic test set (no reweighting).
Correct: P(status = for another aircraft) is above 0.5 exactly when the transcript is for another aircraft.
P is computed by the SBM and does not depend on the sampling seed.   -> results/v3d/extra/recipient_accuracy.json"""
import json
import numpy as np, pandas as pd
d = pd.read_csv("results/v3d/extra/recipient.csv", low_memory=False)
print("max spread of P over seeds", d.groupby("row").p_other.agg(np.ptp).max())
d = d[d.seed == 0]
assert len(d) == 7289
d["ok"] = (d.p_other > .5) == (d.variant == "other")
d["false_instr"] = d.p_own > .5
rng, res = np.random.default_rng(0), {}
def ci(x):
    x = 100 * x.to_numpy(float); b = x[rng.integers(0, len(x), (4000, len(x)))].mean(1)
    return [len(x)] + [round(float(v), 1) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))]
for name, m in {"all": d.variant != "", "for the target aircraft": d.variant != "other", "motion instruction": d.variant == "own",
                "maintain": d.variant == "maintain", "no motion instruction": d.variant == "own_other", "for another aircraft": d.variant == "other"}.items():
    res[name] = {"recipient correct": ci(d.ok[m])}
    for e in ("callsign kept", "callsign partly lost", "callsign lost"):
        res[name][e] = ci(d.ok[m & (d.evidence == e)])
o = d[d.variant == "other"]
res["for another aircraft"]["read as a motion instruction for the target"] = ci(o.false_instr)
for k, v in res.items(): print(k, v)
json.dump(res, open("results/v3d/extra/recipient_accuracy.json", "w"), indent=1)
