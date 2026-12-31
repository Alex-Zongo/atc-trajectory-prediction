import os
RES = os.environ.get("RES", "results/v3d")            # evaluations of the round
RUNS = os.environ.get("RUNS", "runs/v3d")             # trajectory models
SBM_PT = os.environ.get("SBM_PT", "runs/v3d/sbm_ho_avail_s0.pt")
WORK = os.environ.get("WORK", RES + "/extra")         # per-seed intermediate files
FIG = os.environ.get("FIG", "figures/v3/data")        # figure data
PI_TR = float(os.environ.get("PI_TR", 0.513))         # share of motion instructions for this aircraft in SBM training
import json, numpy as np, pandas as pd
Ds = [np.load(f"{WORK}/extra_e{sd}.npz") for sd in (0, 1, 2)]
for o in Ds[1:]: assert np.array_equal(o["row"], Ds[0]["row"])
D = {}
for k in Ds[0].files:
    if k.startswith("kin/"): D[k] = np.concatenate([o[k] for o in Ds])          # pooled over seeds
    elif k in ("row", "variant"): D[k] = Ds[0][k]
    else: D[k] = np.mean([o[k] for o in Ds], 0)                                 # per-transmission mean over seeds
v = D["variant"]; print("transmissions", len(v), {x: int((v == x).sum()) for x in np.unique(v)}); own = np.isin(v, ["own", "maintain"]); ins = v == "own"
# test-mix weights (36 % instructions for this aircraft: own 1705, maintain 880, own_other 2352, other 2352)
N = {"own": 1705, "maintain": 880, "own_other": 2352, "other": 2352}; tot = sum(N.values())
w = np.array([N[x] / tot / (v == x).sum() for x in v])
C = ["hist_only", "direct_init", "mode", "composed", "oracle", "mdn_composed"]
rng = np.random.default_rng(0)
lead = {}
for c in C:
    lead[(c, "own")] = D[f"{c}/es_h"][ins].mean(0)
    lead[(c, "all")] = (D[f"{c}/es_h"] * w[:, None]).sum(0)
    lead[(c, "own_v")] = D[f"{c}/es_v"][ins].mean(0)
t = np.arange(1, 61)
rows = []
for i in range(60):
    r = {"t": t[i]}
    for c in C:
        r[f"{c}_own"] = lead[(c, "own")][i]; r[f"{c}_all"] = lead[(c, "all")][i]; r[f"{c}_ownv"] = lead[(c, "own_v")][i]
    rows.append(r)
L = pd.DataFrame(rows)
# gain of SBM sampling over ADS-B only by lead, with a bootstrap over transmissions (own instructions)
h, s = D["hist_only/es_h"][ins], D["composed/es_h"][ins]
B = [rng.integers(0, len(h), len(h)) for _ in range(2000)]
gain = 100 * (1 - s.mean(0) / h.mean(0)); gb = np.array([100 * (1 - s[b].mean(0) / h[b].mean(0)) for b in B])
L["gain_own"] = gain; L["gain_own_lo"] = np.percentile(gb, 2.5, 0); L["gain_own_hi"] = np.percentile(gb, 97.5, 0)
hw, sw = D["hist_only/es_h"], D["composed/es_h"]
ga = 100 * (1 - (sw * w[:, None]).sum(0) / (hw * w[:, None]).sum(0)); L["gain_all"] = ga
diff = s - h
first_clear = next((int(t[i]) for i in range(60) if np.percentile([diff[b, i].mean() for b in B[:400]], 97.5) < 0), None)
L.round(2).to_csv(f"{FIG}/fig_horizon_v3.csv", sep=";", index=False)
print("lead s | ES own: hist, samp, label | gain own % [ci] | gain all %")
for i in (4, 9, 14, 19, 29, 44, 59):
    print(f"{t[i]:3d} | {h.mean(0)[i]:6.0f} {s.mean(0)[i]:6.0f} {lead[('oracle','own')][i]:6.0f} | {gain[i]:5.1f} [{L.gain_own_lo[i]:.1f}, {L.gain_own_hi[i]:.1f}] | {ga[i]:5.1f}")
print("first lead where sampling is clearly better than ADS-B only on own instructions:", first_clear, "s")
print("own: absolute ES difference hist - samp at 10, 30, 60 s:", [round(float(h.mean(0)[i] - s.mean(0)[i])) for i in (9, 29, 59)])
# ---------------- feasibility
qs = [50, 90, 99, 99.9]
fea = {}
print("\nkinematics: p50 p90 p99 p99.9 | share beyond limit")
LIM = {"turn": (3.0, "deg/s (standard-rate turn)"), "vrate": (6000.0, "ft/min"), "accel": (2.0, "kt/s")}
for nm, (lim, unit) in LIM.items():
    print(f"-- {nm} ({unit}), limit {lim}")
    for c in ["flown", "hist_only", "composed", "oracle", "mdn_composed", "direct_init"]:
        x = D[f"kin/{c}/{nm}"]
        q = np.percentile(x, qs); beyond = float((x > lim).mean())
        fea[(c, nm)] = dict(p50=q[0], p90=q[1], p99=q[2], p999=q[3], beyond=beyond)
        print(f"  {c:13s} " + " ".join(f"{a:8.2f}" for a in q) + f" | {100*beyond:.3f} %")
# histograms for the figure (log-spaced bins)
H = {}
for nm, edges in (("turn", np.linspace(0, 6, 61)), ("vrate", np.linspace(0, 6000, 61)), ("accel", np.linspace(0, 3, 61))):
    rowsH = {"x": 0.5 * (edges[1:] + edges[:-1])}
    for c in ["flown", "composed", "mdn_composed"]:
        x = np.clip(D[f"kin/{c}/{nm}"], 0, edges[-1] - 1e-6)
        hh, _ = np.histogram(x, edges); rowsH[c] = hh / hh.sum() / (edges[1] - edges[0])
        cc = np.searchsorted(np.sort(D[f"kin/{c}/{nm}"]), edges[1:]) / len(D[f"kin/{c}/{nm}"])
        rowsH[f"{c}_ccdf"] = np.maximum(1 - cc, 1e-6)
    pd.DataFrame(rowsH).round(6).to_csv(f"{FIG}/fig_kin_{nm}_v3.csv", sep=";", index=False)
json.dump({"feasibility": {f"{c}|{n}": v for (c, n), v in fea.items()}, "first_clear_s": first_clear,
           "cost_ms": json.load(open(f"{WORK}/extra_e0_cost.json"))}, open(f"{FIG}/extra_v3.json", "w"), indent=1, default=float)
