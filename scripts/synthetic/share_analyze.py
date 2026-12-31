"""Tables and figure data for the recipient base-rate analysis (synthetic test set, sampling seeds 0-2)."""
import os
RES = os.environ.get("RES", "results/v3d")            # evaluations of the round
RUNS = os.environ.get("RUNS", "runs/v3d")             # trajectory models
SBM_PT = os.environ.get("SBM_PT", "runs/v3d/sbm_ho_avail_s0.pt")
WORK = os.environ.get("WORK", RES + "/extra")         # per-seed intermediate files
FIG = os.environ.get("FIG", "figures/v3/data")        # figure data
PI_TR = float(os.environ.get("PI_TR", 0.513))         # share of motion instructions for this aircraft in SBM training
import json, sys, numpy as np, pandas as pd
SEEDS = (0, 1, 2)
PIS = [0.35, 0.2, 0.1, 0.05]
per = []
for sd in SEEDS:
    P = np.load(f"{WORK}/prior_e{sd}.npz"); E = np.load(f"{RES}/eval_main_e{sd}.npz")
    e = pd.DataFrame({"row": E["row"], "hist": E["hist_only/energy_h"], "label": E["oracle/energy_h"],
                      "samp": E["composed/energy_h"], "mode": E["mode/energy_h"],
                      "hist_v": E["hist_only/energy_v"], "samp_v": E["composed/energy_v"]})
    per.append(pd.DataFrame({k: P[k] for k in P.files}).merge(e, on="row").sort_values("row").reset_index(drop=True))
for x in per[1:]:
    assert (x.row.values == per[0].row.values).all() and np.allclose(x.p_own, per[0].p_own)
num = ["hist", "label", "samp", "mode", "hist_v", "samp_v"] + [f"{p}_{k}" for p in PIS for k in ("h", "v", "changed")]
d = per[0].copy()
for c in num: d[c] = np.mean([x[c].astype(float).values for x in per], 0)
print("seeds averaged per transmission:", SEEDS)
PIS = [0.35, 0.2, 0.1, 0.05]
d["own"] = d.variant.isin(["own", "maintain"])
assert np.allclose(d["samp"], d["samp"])  # aligned
rng = np.random.default_rng(0)
io, ir = np.where(d.own)[0], np.where(~d.own)[0]
def wmean(x, pi): return pi * x[io].mean() + (1 - pi) * x[ir].mean()
def boot_diff(a, b, pi, n=2000):
    """95 % interval of the relative change of a against b (%), stratified paired bootstrap."""
    out = []
    for _ in range(n):
        so, sr = rng.choice(io, len(io)), rng.choice(ir, len(ir))
        A = pi * a[so].mean() + (1 - pi) * a[sr].mean(); B = pi * b[so].mean() + (1 - pi) * b[sr].mean()
        out.append(100 * (A / B - 1))
    return np.percentile(out, [2.5, 97.5])
TRUE = [PI_TR, 0.35, 0.2, 0.1, 0.05]
cols = {"hist": d["hist"].values, "label": d.label.values, "samp": d.samp.values}
for p in PIS: cols[f"corr{p}"] = d[f"{p}_h"].values
res = {}
print("== energy score (m) by true share of motion instructions for this aircraft")
print("true share | ADS-B only | semantic label | sampling | sampling, corrected to the true share | change vs sampling | vs ADS-B only")
rows_fig = []
for t in TRUE:
    c = cols.get(f"corr{t}", cols["samp"])     # at the training share, no correction is needed
    r = {k: wmean(v, t) for k, v in cols.items()}
    ci_s = boot_diff(c, cols["samp"], t) if t != PI_TR else (0, 0)
    ci_h = boot_diff(c, cols["hist"], t)
    ci_sh = boot_diff(cols["samp"], cols["hist"], t)
    cm = wmean(c, t)
    print(f"{t:.2f} | {r['hist']:6.0f} | {r['label']:6.0f} | {r['samp']:6.0f} ({100*(r['samp']/r['hist']-1):+.1f} % [{ci_sh[0]:+.1f}, {ci_sh[1]:+.1f}]) | "
          f"{cm:6.0f} | {100*(cm/r['samp']-1):+.1f} % [{ci_s[0]:+.1f}, {ci_s[1]:+.1f}] | {100*(cm/r['hist']-1):+.1f} % [{ci_h[0]:+.1f}, {ci_h[1]:+.1f}]")
    res[t] = dict(hist=r["hist"], label=r["label"], samp=r["samp"], corr=cm,
                  samp_vs_hist=100*(r["samp"]/r["hist"]-1), samp_vs_hist_ci=list(ci_sh),
                  corr_vs_samp=100*(cm/r["samp"]-1), corr_vs_samp_ci=list(ci_s),
                  corr_vs_hist=100*(cm/r["hist"]-1), corr_vs_hist_ci=list(ci_h))
# smooth curves for the figure: every share from 2 % to 62 %; correction uses the nearest declared share
grid = np.round(np.arange(0.02, PI_TR + 0.0071, 0.01), 2)
for t in grid:
    rows_fig.append(dict(share=100*t, hist=wmean(cols["hist"], t), label=wmean(cols["label"], t),
                         samp=wmean(cols["samp"], t)))
pd.DataFrame(rows_fig).round(1).to_csv(f"{FIG}/fig_prior_curve_v3.csv", sep=";", index=False)
pd.DataFrame([dict(share=100*t, corr=res[t]["corr"]) for t in TRUE]).round(1).to_csv(
    f"{FIG}/fig_prior_corr_v3.csv", sep=";", index=False)
print("\n== declared share against true share (energy score, m; rows declared, columns true)")
hdr = "declared \\ true " + " ".join(f"{t:>7.2f}" for t in TRUE); print(hdr)
mm = {}
for name, c in [(f"none ({PI_TR:.2f})", cols["samp"])] + [(f"{p:.2f}", cols[f"corr{p}"]) for p in PIS]:
    vals = [wmean(c, t) for t in TRUE]; mm[name] = vals
    print(f"{name:15s} " + " ".join(f"{v:7.0f}" for v in vals))
print(f"{'ADS-B only':15s} " + " ".join(f"{wmean(cols['hist'], t):7.0f}" for t in TRUE))
print("\n== where the correction acts (declared 0.10): mean energy score (m) by message kind")
for v, g in d.groupby("variant"):
    print(f"{v:10s} n={len(g):5d} ADS-B only {g["hist"].mean():6.0f} label {g.label.mean():6.0f} sampling {g.samp.mean():6.0f} "
          f"corrected {g['0.1_h'].mean():6.0f}  changed {g['0.1_changed'].mean():.0%}")
print("\n== reliability of P(motion instruction for this aircraft) on the test set (true share 0.355)")
bins = [0, .05, .2, .4, .6, .8, .95, 1.0001]
rel = []
for lab, col in [("before", "p_own"), ("after", "0.35_p_adj")]:
    d["b"] = pd.cut(d[col], bins, include_lowest=True)
    for k, g in d.groupby("b", observed=True):
        rel.append(dict(which=lab, p=g[col].mean(), actual=g.own.mean(), n=len(g)))
        print(f"{lab:6s} {str(k):16s} n={len(g):5d} mean P {g[col].mean():.3f} actual {g.own.mean():.3f}")
rel = pd.DataFrame(rel); rel["size"] = (1.0 + 2.2 * np.sqrt(rel.n / rel.n.max())).round(2)
for lab in ("before", "after"):
    rel[rel.which == lab][["p", "actual", "n", "size"]].round(3).to_csv(f"{FIG}/fig_prior_rel_{lab}_v3.csv", sep=";", index=False)
ece = lambda col: float(sum(len(g) * abs(g[col].mean() - g.own.mean()) for _, g in d.groupby(pd.cut(d[col], bins, include_lowest=True), observed=True)) / len(d))
print(f"expected calibration error: before {ece('p_own'):.3f}, after {ece('0.35_p_adj'):.3f}")
res["ece"] = {"before": ece("p_own"), "after": ece("0.35_p_adj")}
res["mismatch"] = mm
res["break_even"] = {}
for name, c in [("samp", cols["samp"])] + [(f"corr{p}", cols[f"corr{p}"]) for p in PIS]:
    a1 = c[io].mean() - cols["hist"][io].mean(); a0 = c[ir].mean() - cols["hist"][ir].mean()
    res["break_even"][name] = float(a0 / (a0 - a1)) if a0 > 0 else 0.0
print("\nbreak-even share (sampling equals ADS-B only):", {k: round(v, 3) for k, v in res["break_even"].items()})
json.dump(res, open(f"{FIG}/prior_v3.json", "w"), indent=1, default=float)
