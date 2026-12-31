"""Scenes for the operational demo (index.html), predicted with the paper's final models.

    uv run python demo/prototype/export_ops.py        # writes ops_data.js

Scenes come from a demo bundle built from the test split of data/v3 (demo/build_bundle.py --data
data/v3 --scenes 30 --seed 7, kept in output/, which git ignores). Each featured advisory is read by the
SBM with constrained decoding and recipient identification across the aircraft, and predicted with 12
interpretations x 6 trajectories and 12 Euler steps, as in the paper. 36 trajectories are drawn.
For one trajectory per interpretation, the file also holds the 18 PCA coefficients that rebuild it.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]
from demo.build_static import thin  # noqa: E402
from demo.server import variants as V  # noqa: E402
from demo.server.engine import Engine  # noqa: E402

BUNDLE, MODELS = REPO / "output/demo_bundle_v3_s7", REPO / "runs/v3d"
V.SBM["final"]["file"] = "sbm_ho_avail_s0.pt"
V.CTP["flow_pca"]["file"] = "ctp_atoms_s0.pt"
V.REFERENCE["adsb_only"]["file"] = "ctp_none_s0.pt"
_ck = torch.load(MODELS / "ctp_atoms_s0.pt", map_location="cpu", weights_only=False)["basis"]
B = {k: np.asarray(_ck[k], float) for k in ("scale", "mean")}
COMPS = [np.asarray(_ck[f"comp{i}"], float) for i in range(3)]
CSTD = np.asarray(_ck["cstd"], float)

# (scene index, title, featured transmissions with a one-line note)
SCENES = [
    (12, "Sector A", [(0, "misheard callsign"), (3, "callsign lost")]),
    (6, "Sector B", [(2, "misheard callsign"), (0, "callsign lost, several candidates")]),
    (23, "Sector C", [(2, "self-corrected altitude"), (3, "misheard callsign")]),
]
FT = 3.28084


def to_track(xyz, psi):
    """ENU metres -> along-track, right-of-track, up."""
    x, y = xyz[..., 0], xyz[..., 1]
    return np.stack([x * np.sin(psi) + y * np.cos(psi), x * np.cos(psi) - y * np.sin(psi), xyz[..., 2]], -1)


def coefficients(track, v0):
    """The 18 standardized coefficients of a trajectory (what the flow generates), by projection.
    track: [31, 3] ENU metres every 2 s; v0: current velocity (vx, vy, vz) m/s."""
    psi = np.arctan2(v0[0], v0[1])
    t1 = np.arange(61) * 1.0
    p = np.stack([np.interp(t1, np.arange(31) * 2.0, track[:, k]) for k in range(3)], -1)
    p = to_track(p, psi)
    center = np.array([np.hypot(v0[0], v0[1]), 0.0, v0[2]])
    R = (np.diff(p, axis=0) - center) / B["scale"] - B["mean"]
    c = np.concatenate([COMPS[a] @ R[:, a] for a in range(3)])
    # check: decode back and compare with the trajectory in the track frame
    out, j = [], 0
    for a in range(3):
        out.append(c[j:j + len(COMPS[a])] @ COMPS[a]); j += len(COMPS[a])
    v = (np.stack(out, -1) + B["mean"]) * B["scale"] + center
    rec = np.concatenate([np.zeros((1, 3)), np.cumsum(v, 0)])[::2]
    err = float(np.abs(rec[:, :2] - to_track(track, psi)[:, :2]).max())
    return (c / CSTD).round(3).tolist(), center.round(2).tolist(), err


def fan(a):
    """Forecast for another candidate recipient: readings, trajectories and their reading index."""
    from collections import Counter
    cnt = Counter(a["branch_of_sample"])
    readings = [{"text": t, "n": n} for t, n in sorted(cnt.items(), key=lambda kv: -kv[1])]
    idx = {s["text"]: k for k, s in enumerate(readings)}
    return {"cs": a["callsign"], "p": round(a["p_addressed"], 4), "readings": readings,
            "tracks": np.round(np.array(a["tracks"], float)).astype(int).tolist(),
            "group": [idx[a["branch_of_sample"][g]] for g in a["group_of_track"]]}


def main():
    engine = Engine(BUNDLE, MODELS)
    engine.sbm("final")[0].constrain = True
    W = engine.meta
    out = []
    for si, title, feats in SCENES:
        sc = engine.scenes[si]
        acs = []
        for a in sc["aircraft"]:
            w = W[a["window"]]
            acs.append({"cs": w["callsign"], "t": a["t"], "hist": [[round(p[0], 3), round(p[1], 3), round(p[2])] for p in a["hist_km"]],
                        "flown": w["flown_m"], "gs": w["gs_kt"], "alt": w["alt_ft"]})
        txs = []
        for ti, tx in enumerate(sc["transmissions"]):
            note = dict(feats).get(ti)
            rec = next((W[i]["callsign"] for i in [tx["recipient"]] if i is not None), None)
            item = {"t": tx["t"], "said": tx["message"]["said"], "words": tx["message"]["words"], "label": tx["message"]["label"],
                    "to": rec, "featured": note is not None, "note": note}
            if note:
                r = engine.scene([x["window"] for x in sc["aircraft"]], tx["message"]["words"], adsb=False)
                for x in r["aircraft"]:
                    x.update({k: v for k, v in thin(x, True).items() if k in ("tracks", "group_of_track")})
                top = max(r["aircraft"], key=lambda x: x["p_addressed"])
                ac = next(a for a in sc["aircraft"] if W[a["window"]]["callsign"] == top["callsign"])
                h = np.array(ac["hist_km"], float)
                v0 = np.array([(h[-1, 0] - h[-2, 0]) * 500, (h[-1, 1] - h[-2, 1]) * 500, (h[-1, 2] - h[-2, 2]) / FT / 2])
                # readings as the trajectory model received them (one per sampled representation)
                from collections import Counter
                cnt = Counter(top["branch_of_sample"])
                readings = [{"text": t, "n": n} for t, n in sorted(cnt.items(), key=lambda kv: -kv[1])]
                idx = {s["text"]: k for k, s in enumerate(readings)}
                group = [idx[top["branch_of_sample"][g]] for g in top["group_of_track"]]
                tracks = np.array(top["tracks"], float)
                builds, center = [], None
                for k in range(len(readings)):
                    ids = [i for i, g in enumerate(group) if g == k]
                    end = tracks[ids, -1, :2]
                    rep = ids[int(np.argmin(np.linalg.norm(end - np.median(end, 0), axis=1)))]
                    z, center, err = coefficients(tracks[rep], v0)
                    builds.append(z)
                    print(f"  scene {si} tx {ti} reading {k}: rebuild error {err:.0f} m")
                item["result"] = {
                    "aircraft": top["callsign"],
                    "recipients": sorted([{"cs": a["callsign"], "p": round(a["p_addressed"], 4)} for a in r["aircraft"]], key=lambda x: -x["p"])
                    + [{"cs": "an aircraft outside the scene", "p": round(r["p_outside"], 4)}],
                    "status": {k: round(v, 3) for k, v in top["status"].items()},
                    "readings": [{"text": s["text"], "n": s["n"]} for s in readings],
                    "tracks": np.round(tracks).astype(int).tolist(), "group": group, "coef": builds, "center": center,
                    "tokens": r["input"]["tokens"],
                    "candidates": [fan(a) for a in r["aircraft"] if a["callsign"] != top["callsign"] and a["p_addressed"] >= 0.15],
                }
            txs.append(item)
        out.append({"title": title, "aircraft": acs, "transmissions": txs})
    basis = {"scale": np.round(B["scale"], 4).tolist(), "mean": np.round(B["mean"], 4).tolist(),
             "comps": [np.round(c, 5).tolist() for c in COMPS], "cstd": CSTD.round(4).tolist()}
    (HERE / "ops_data.js").write_text("window.OPS = " + json.dumps(out, separators=(",", ":")) + ";\n"
                                      + "window.BASIS = " + json.dumps(basis, separators=(",", ":")) + ";\n")
    print("wrote", HERE / "ops_data.js", f"{(HERE / 'ops_data.js').stat().st_size / 1e3:.0f} kB")
    for s in out:
        for t in s["transmissions"]:
            if t["featured"]:
                print("SAID :", t["said"]); print("HEARD:", " ".join(w["w"] for w in t["words"]), "| label", t["label"], "| to", t["to"])
                print("      ", [(x["text"], x["n"]) for x in t["result"]["readings"]], t["result"]["recipients"][:3])


if __name__ == "__main__":
    main()
