"""Round 1 analysis: tables, paired intervals and figure data from results/v3.

Reads the outputs of scripts/server/round1.sh (eval_<name>_e<seed>.json/.npz for each sampling
seed). Every evaluation scores the same test messages (compose_v2 draws the windows with a fixed
seed), so comparisons are paired message by message. Per message, scores are first averaged over
the sampling seeds; intervals come from a bootstrap over test messages (data uncertainty), and the
spread over seeds is reported next to the means (sampling uncertainty).

Writes results/v3/analysis/:
  summary.md                every table below in one readable file
  main_table.csv/.tex       horizontal energy score (m) by predictor and message type, mean +- sd
                            over sampling seeds, and ADE/FDE and 90 % coverage on own-aircraft
                            instructions
  comparisons.csv           paired differences (percent, 95 % bootstrap interval) for the
                            questions of the revision
  semantic.csv              SBM reading of the transcript: recall@K, exact mode, beam certified,
                            label NLL, per evaluation
  coverage.csv              observed coverage at 50/80/90/95 % for each sampler and model
and figure data in figures/v3/data/r1/ with the columns of the v3 figure templates:
  fig_sampler_cov_v3.csv, fig_sampler_es_v3.csv   (fig_sampler_template_v3)
  fig_ablation_template_v3.csv                    (fig_ablation_template_v3)
  fig_conf_rel_v3.csv, fig_conf_gain_v3.csv       (fig_conf_v3)
To plot round 1, point the templates' \\addplot table paths from data/ to data/r1/.

    uv run python scripts/analyze_round1_v3.py [--res results/v3] [--boot 2000]
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

VARIANTS = ["own", "own_other", "other", "maintain"]
VNAME = {"own": "instruction for this aircraft", "own_other": "this aircraft, no motion instruction",
         "other": "instruction for another aircraft", "maintain": "maintain clause", "all": "all messages"}
PRED = {"hist_only": "ADS-B only", "direct": "transcript-conditioned CTP",
        "direct_init": "transcript-conditioned CTP, SBM text encoder", "mode": "most probable instruction + CTP",
        "composed": "SBM sampling + CTP (ours)", "oracle": "semantic label + CTP"}


# ---------------------------------------------------------------- loading
def load(res: Path):
    """{name: {"json": [per seed], "pm": DataFrame per message, averaged over seeds}}"""
    out = {}
    for f in sorted(glob.glob(str(res / "eval_*_e*.json"))):
        m = re.match(r"eval_(.+)_e(\d+)\.json$", Path(f).name)
        if not m:
            continue
        name, seed = m.group(1), int(m.group(2))
        e = out.setdefault(name, {"json": {}, "pm": {}})
        e["json"][seed] = json.load(open(f))
        npz = Path(f).with_suffix(".npz")
        if npz.exists():
            z = np.load(npz, allow_pickle=True)
            cols = {k: z[k] for k in z.files if z[k].ndim == 1}
            e["pm"][seed] = pd.DataFrame(cols).set_index("row")
    for name, e in out.items():
        seeds = sorted(e["pm"])
        if not seeds:
            e["pm_mean"] = None
            continue
        base = e["pm"][seeds[0]]
        num = [c for c in base.columns if "/" in c or c in ("mode_logp", "margin", "n_distinct", "label_logp")]
        stack = np.stack([e["pm"][s].loc[base.index, num].to_numpy(float) for s in seeds])
        pm = pd.DataFrame(stack.mean(0), index=base.index, columns=num)
        for c in ("variant", "window_id", "mode_exact", "label_in_k", "certified"):
            if c in base:
                pm[c] = base[c]
        e["pm_mean"] = pm
        e["seeds"] = seeds
    return out


def seed_stat(e, cond, variant, metric):
    """Mean and sd over sampling seeds of one aggregate metric."""
    v = [j["by_condition"].get(cond, {}).get(variant, {}).get(metric) for j in e["json"].values()]
    v = [x for x in v if x is not None]
    return (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else np.nan) if v else (np.nan, np.nan)


def all_messages(e, cond, metric="energy_h"):
    """Score over all messages: mean of the per-message scores (variants weighted by count)."""
    pm = e.get("pm_mean")
    col = f"{cond}/{metric}"
    if pm is None or col not in pm:
        return np.nan
    return float(pm[col].mean())


# ---------------------------------------------------------------- paired bootstrap
def paired(a, b, rng, n_boot):
    """Percent change of mean(b) against mean(a), with a 95 % bootstrap interval over messages."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) == 0:
        return np.nan, np.nan, np.nan, 0
    pct = lambda x, y: 100.0 * (y.mean() - x.mean()) / x.mean()
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    boots = 100.0 * (b[idx].mean(1) - a[idx].mean(1)) / a[idx].mean(1)
    return pct(a, b), *np.percentile(boots, [2.5, 97.5]), len(a)


def compare(R, ref, cond_ref, other, cond_other, variant, rng, n_boot, metric="energy_h"):
    if ref not in R or other not in R:
        return None
    pa, pb = R[ref]["pm_mean"], R[other]["pm_mean"]
    ca, cb = f"{cond_ref}/{metric}", f"{cond_other}/{metric}"
    if pa is None or pb is None or ca not in pa or cb not in pb:
        return None
    rows = pa.index.intersection(pb.index)
    if variant != "all":
        rows = rows[pa.loc[rows, "variant"].to_numpy() == variant]
    return paired(pa.loc[rows, ca], pb.loc[rows, cb], rng, n_boot)


# ---------------------------------------------------------------- tables
def main_table(R):
    e = R.get("main")
    if e is None:
        return pd.DataFrame()
    rows = []
    for cond in PRED:
        if not any(cond in j["by_condition"] for j in e["json"].values()):
            continue
        r = {"predictor": PRED[cond]}
        for v in VARIANTS:
            m, s = seed_stat(e, cond, v, "energy_h")
            r[f"ES {v}"], r[f"sd {v}"] = m, s
        r["ES all"] = all_messages(e, cond)
        for k in ("ade_h", "fde_h", "minade6_h", "cov90"):
            r[f"{k} own"] = seed_stat(e, cond, "own", k)[0]
        r["cov90 own"] = 100 * r["cov90 own"]                # percent
        rows.append(r)
    return pd.DataFrame(rows)


def to_tex(df):
    """booktabs table: ES by message type (mean +- sd), best in each column bold when it beats
    the second best by more than the larger sd (the v3 rule), ours shaded."""
    cols = [v for v in VARIANTS if f"ES {v}" in df]
    lines = [r"\begin{tabular}{l" + "r" * (len(cols) + 1) + "}", r"\toprule",
             "Predictor & " + " & ".join(VNAME[v] for v in cols) + r" & all\\", r"\midrule"]
    best = {}
    for v in cols:
        s = df[[f"ES {v}", f"sd {v}"]].dropna().sort_values(f"ES {v}")
        if len(s) > 1 and s.iloc[1, 0] - s.iloc[0, 0] > np.nanmax([s.iloc[0, 1], s.iloc[1, 1], 0]):
            best[v] = s.index[0]
    for i, r in df.iterrows():
        cells = []
        for v in cols:
            c = f"{r[f'ES {v}']:,.0f}" + (f" $\\pm$ {r[f'sd {v}']:,.0f}" if np.isfinite(r[f"sd {v}"]) else "")
            cells.append(f"\\textbf{{{c}}}" if best.get(v) == i else c)
        cells.append(f"{r['ES all']:,.0f}" if np.isfinite(r["ES all"]) else "--")
        row = f"{r['predictor']} & " + " & ".join(cells) + r"\\"
        lines.append((r"\rowcolor{bluewash} " if "ours" in r["predictor"] else "") + row)
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# (question, reference eval, reference condition, other eval, other condition)
QUESTIONS = [
    ("Transcript beyond ADS-B history", "main", "hist_only", "main", "composed"),
    ("Explicit representation vs direct transcript conditioning", "main", "direct", "main", "composed"),
    ("... vs direct conditioning with the SBM text encoder", "main", "direct_init", "main", "composed"),
    ("Keeping alternatives: sampling vs most probable", "main", "mode", "main", "composed"),
    ("Gap to the semantic label", "main", "oracle", "main", "composed"),
    ("Constrained decoding off", "main", "composed", "unconstrained", "composed"),
    ("ADS-B only on every window vs background windows only", "main", "hist_only", "histall", "hist_only"),
    ("SBM without availability flag", "main", "composed", "noavail", "composed"),
    ("Without word confidence (as on recorded speech)", "main", "composed", "noconf", "composed"),
    ("... without flag and without confidence", "noconf", "composed", "noconf_noavail", "composed"),
    ("Sine basis instead of PCA (SBM sampling)", "main", "composed", "abl_sine", "composed"),
    ("Mixture density instead of flow (SBM sampling)", "main", "composed", "abl_mdn", "mdn_composed"),
    ("32 Heun steps instead of 12 Euler (SBM sampling)", "main", "composed", "abl_heun32", "composed"),
    ("Heun 6 steps, 11 network calls (SBM sampling)", "main", "composed", "samp_heun6", "composed"),
    ("Euler 32 steps, 32 network calls (SBM sampling)", "main", "composed", "samp_euler32", "composed"),
    ("Heun 12 steps, 23 network calls (SBM sampling)", "main", "composed", "samp_heun12", "composed"),
    ("Sine basis instead of PCA (semantic label)", "main", "oracle", "abl_sine", "oracle"),
    ("Mixture density instead of flow (semantic label)", "main", "oracle", "abl_mdn", "mdn_oracle"),
]


def comparisons(R, rng, n_boot):
    rows = []
    for q, ra, ca, rb, cb in QUESTIONS:
        for v in ("own", "all"):
            r = compare(R, ra, ca, rb, cb, v, rng, n_boot)
            if r is None:
                continue
            d, lo, hi, n = r
            rows.append({"question": q, "messages": v, "ref": f"{ra}:{ca}", "other": f"{rb}:{cb}",
                         "change_pct": d, "lo": lo, "hi": hi, "n": n,
                         "clear": bool(np.isfinite(lo) and (lo > 0 or hi < 0))})
    return pd.DataFrame(rows)


def semantic(R):
    rows = []
    for name, e in R.items():
        js = list(e["json"].values())
        if not js or js[0].get("recall_at_k") is None:
            continue
        r = {"eval": name}
        for k in ("recall_at_k", "mode_exact_match", "beam_certified", "label_nll"):
            v = [j.get(k) for j in js if j.get(k) is not None]
            r[k] = np.mean(v) if v else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def coverage(R):
    rows = []
    spec = [("euler", "flow, 12 Euler steps (default)", "main", "composed"),
            ("heun", "flow, 32 Heun steps (63 calls)", "abl_heun32", "composed"),
            ("heun6", "flow, 6 Heun steps (11 calls)", "samp_heun6", "composed"),
            ("euler32", "flow, 32 Euler steps", "samp_euler32", "composed"),
            ("heun12", "flow, 12 Heun steps (23 calls)", "samp_heun12", "composed"),
            ("mix", "mixture-density CTP", "abl_mdn", "mdn_composed"),
            ("sine", "sine basis", "abl_sine", "composed")]
    for key, label, ev, cond in spec:
        if ev not in R:
            continue
        for lv in ("0.5", "0.8", "0.9", "0.95"):
            v = [np.mean(j["calibration"][cond]["coverage"][lv]) for j in R[ev]["json"].values()
                 if cond in j.get("calibration", {}) and lv in j["calibration"][cond].get("coverage", {})]
            rows.append({"key": key, "method": label, "nominal": int(float(lv) * 100),
                         "observed": 100 * np.mean(v) if v else np.nan, "observed_all": 100 * np.mean(v) if v else np.nan})
    return pd.DataFrame(rows)


def weighted_all(e, cond, metric):
    """One aggregate metric over all messages: per-variant means weighted by message count,
    then averaged over seeds (for metrics without per-message values, such as minADE6)."""
    vals = []
    for j in e["json"].values():
        bc, n = j["by_condition"].get(cond, {}), j.get("variants", {})
        w = [(n.get(v, 0), bc[v][metric]) for v in bc if metric in bc[v] and n.get(v, 0)]
        if w:
            vals.append(sum(a * b for a, b in w) / sum(a for a, _ in w))
    return float(np.mean(vals)) if vals else np.nan


def point_and_spread(R):
    """Point accuracy (ensemble-mean ADE/FDE, best-of-6 minADE6) on own-aircraft instructions and
    on all messages, and the spread-skill ratio (RMS sample spread over RMSE of the ensemble mean),
    pooled over message types and averaged over leads, and at 60 s. A calibrated ensemble of M
    trajectories has a ratio of sqrt(M / (M + 1)), 0.99 for M = 72; below it is under-dispersed."""
    e = R.get("main")
    if e is None:
        return pd.DataFrame()
    rows = []
    for cond in PRED:
        if not any(cond in j["by_condition"] for j in e["json"].values()):
            continue
        r = {"predictor": PRED[cond]}
        for k in ("ade_h", "fde_h", "minade6_h"):
            r[f"{k} own"] = seed_stat(e, cond, "own", k)[0]
            r[f"{k} all"] = weighted_all(e, cond, k)
        ss = [np.asarray(j["calibration"][cond]["spread_skill_by_lead"]) for j in e["json"].values()
              if cond in j.get("calibration", {}) and "spread_skill_by_lead" in j["calibration"][cond]]
        if ss:
            ss = np.mean(ss, 0)                               # [60 leads, 3 axes: along, cross, vertical]
            r["spread-skill h"] = float(ss[:, :2].mean())
            r["spread-skill v"] = float(ss[:, 2].mean())
            r["spread-skill h 60 s"] = float(ss[-1, :2].mean())
            r["spread-skill v 60 s"] = float(ss[-1, 2])
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure data
def fig_sampler_es(cmp):
    lab = {"main:composed": ("flow, 12 Euler steps (default)", 3),
           "abl_heun32:composed": ("flow, 32 Heun steps", 2), "abl_mdn:mdn_composed": ("mixture-density CTP", 1)}
    rows = [{"method": lab["main:composed"][0], "y": 3, "d_own": 0.0, "d_own_lo": np.nan, "d_own_hi": np.nan,
             "d_all": 0.0, "d_all_lo": np.nan, "d_all_hi": np.nan}]
    for other, (label, y) in lab.items():
        if other == "main:composed":
            continue
        c = cmp[(cmp.ref == "main:composed") & (cmp.other == other)]
        if c.empty:
            continue
        o, a = c[c.messages == "own"].iloc[0], c[c.messages == "all"].iloc[0]
        rows.append({"method": label, "y": y, "d_own": o.change_pct, "d_own_lo": o.lo, "d_own_hi": o.hi,
                     "d_all": a.change_pct, "d_all_lo": a.lo, "d_all_hi": a.hi})
    return pd.DataFrame(rows)


def fig_ablation(cmp, cov):
    spec = [("Reading the transcript", "without the availability flag", "noavail:composed"),
            ("Reading the transcript", "without word confidence", "noconf:composed"),
            ("Conditioning", "no constrained decoding", "unconstrained:composed"),
            ("Trajectory representation", "sine basis", "abl_sine:composed"),
            ("Distribution model", "mixture density", "abl_mdn:mdn_composed"),
            ("Sampler", "32 Heun steps", "abl_heun32:composed")]
    covmap = {"abl_sine:composed": "sine", "abl_mdn:mdn_composed": "mix", "abl_heun32:composed": "heun"}
    rows = []
    for y, (g, label, other) in zip(range(len(spec), 0, -1), spec):
        c = cmp[(cmp.ref == "main:composed") & (cmp.other == other)]
        r = {"group": g, "label": label, "y": y}
        for m in ("own", "all"):
            x = c[c.messages == m]
            r[f"d_{m}"], r[f"d_{m}_lo"], r[f"d_{m}_hi"] = ((x.iloc[0].change_pct, x.iloc[0].lo, x.iloc[0].hi)
                                                           if len(x) else (np.nan,) * 3)
        k = covmap.get(other)
        cv = cov[(cov.key == k) & (cov.nominal == 90)] if k is not None and not cov.empty else pd.DataFrame()
        r["cov"] = float(cv.observed.iloc[0]) if len(cv) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


BINS = [(0.0, 0.5, "$<$0.5"), (0.5, 0.8, "0.5--0.8"), (0.8, 0.95, "0.8--0.95"),
        (0.95, 0.99, "0.95--0.99"), (0.99, 1.01, "$\\geq$0.99")]


def fig_conf(R, rng, n_boot):
    """Reliability of the SBM's top interpretation and the gain of sampling over it, by the top
    interpretation's probability, on own-aircraft instructions."""
    e = R.get("main")
    if e is None or e.get("pm_mean") is None:
        return pd.DataFrame(), pd.DataFrame()
    pm = e["pm_mean"]
    pm = pm[pm["variant"] == "own"]
    q = np.exp(pm["mode_logp"].to_numpy(float))
    exact = pm["mode_exact"].to_numpy(bool)
    a, b = pm["mode/energy_h"].to_numpy(float), pm["composed/energy_h"].to_numpy(float)
    rel, gain = [], []
    for y, (lo, hi, lab) in zip(range(7, 2, -1), BINS):
        m = (q >= lo) & (q < hi)
        if m.sum() == 0:
            continue
        rel.append({"bin": lab, "q_lo": lo, "q_hi": min(hi, 1.0), "q_mean": q[m].mean(), "x_plot": q[m].mean(),
                    "acc": exact[m].mean(), "n": int(m.sum()), "size": 3 + 0.003 * m.sum()})
        d, l, h, n = paired(a[m], b[m], rng, n_boot)
        gain.append({"label": f"{lab} ({n:,})", "n": n, "gain": -d, "lo": -h, "hi": -l, "y": y,
                     "txt": round(-d, 1), "x_txt": -l + 0.5})
    m = ~exact
    d, l, h, n = paired(a[m], b[m], rng, n_boot)
    gain.append({"label": f"top interpretation wrong ({n:,})", "n": n, "gain": -d, "lo": -h, "hi": -l, "y": 1,
                 "txt": round(-d, 1), "x_txt": -l + 0.5})
    return pd.DataFrame(rel), pd.DataFrame(gain)


# ---------------------------------------------------------------- main
def md(df, floatfmt="{:,.2f}"):
    if df.empty:
        return "(no data)\n"
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda x: "" if not np.isfinite(x) else floatfmt.format(x))
    d = d.astype(str)
    rows = [list(d.columns), ["---"] * len(d.columns)] + d.values.tolist()
    return "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/v3")
    ap.add_argument("--fig", default="figures/v3/data/r1")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    res = Path(a.res)
    out = res / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    fig = Path(a.fig)
    fig.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    R = load(res)
    if not R:
        raise SystemExit(f"no eval_*_e*.json in {res}")
    print("evaluations:", {k: sorted(v["json"]) for k, v in R.items()})

    mt = main_table(R)
    cmp = comparisons(R, rng, a.boot)
    sem = semantic(R)
    cov = coverage(R)
    ps = point_and_spread(R)
    ps.to_csv(out / "point_spread.csv", index=False)
    mt.to_csv(out / "main_table.csv", index=False)
    if not mt.empty:
        (out / "main_table.tex").write_text(to_tex(mt) + "\n")
    cmp.to_csv(out / "comparisons.csv", index=False)
    sem.to_csv(out / "semantic.csv", index=False)
    cov.to_csv(out / "coverage.csv", index=False)

    fig_sampler_es(cmp).to_csv(fig / "fig_sampler_es_v3.csv", sep=";", index=False)
    cov[cov.key.isin(["euler", "heun", "mix"])].to_csv(fig / "fig_sampler_cov_v3.csv", sep=";", index=False)
    fig_ablation(cmp, cov).to_csv(fig / "fig_ablation_template_v3.csv", sep=";", index=False)
    rel, gain = fig_conf(R, rng, a.boot)
    rel.to_csv(fig / "fig_conf_rel_v3.csv", sep=";", index=False)
    gain.to_csv(fig / "fig_conf_gain_v3.csv", sep=";", index=False)

    seeds = sorted({s for v in R.values() for s in v["json"]})
    txt = [f"# Results ({res})", "",
           f"Sampling seeds: {seeds}. Intervals: paired bootstrap over test messages ({a.boot} resamples), "
           "per-message scores averaged over seeds first. Change = (other - reference) / reference; "
           "negative is better for energy score.", "",
           "## Horizontal energy score (m) by predictor and message type (mean, sd over seeds)", "", md(mt, "{:,.0f}"),
           "## Point accuracy (m) and spread-skill ratio", "",
           "ADE/FDE: ensemble mean. minADE6: best of 6 trajectories (one per interpretation group). "
           "Spread-skill: RMS sample spread over RMSE of the ensemble mean, all message types; "
           "calibrated value 0.99 for 72 trajectories, lower is under-dispersed.", "",
           md(ps, "{:,.2f}"),
           "## Paired comparisons (percent change in horizontal energy score)", "", md(cmp),
           "## Reading the transcript (SBM)", "", md(sem, "{:.3f}"),
           "## Coverage of the central intervals (percent)", "", md(cov, "{:.1f}"),
           "## Reliability of the top interpretation and gain of sampling (own-aircraft instructions)", "",
           md(rel, "{:.3f}"), md(gain, "{:.1f}")]
    (out / "summary.md").write_text("\n".join(txt))
    print(f"wrote {out}/summary.md and figure data in {fig}")


if __name__ == "__main__":
    main()
