"""Build the v2 trajectory dataset: strict 1 Hz windows around prediction times.

    python -m atc_forecast.data.windows_v2 --adsb "data/adsb/adsb_*.parquet" --out data/v2

What changed from v1 (data/windows.py), and why:

  prediction time   t0 = onset - delta, three draws per maneuver. Instructed maneuvers
                    (dataset v3, round 3) draw delta ~ U(-8, 12) s: the message usually
                    precedes the motion, but up to 8 s after its start covers a pilot
                    readback, a heading repeated or amended during the turn, and timing
                    error between the transcript and ADS-B. With delta in U(2, 12) only, the
                    CTP never saw an instruction while the aircraft was already turning (6 %
                    of turn windows, against 41 % in dataset v2) and predicted a second,
                    delayed turn. Uninstructed motions keep U(2, 12): no message is heard.
  instructed        (dataset v3) a message instructs only the channels that START at the
  channels          onset (instructed_channels). The segmenter cuts a track wherever any of
                    lateral, vertical or speed changes, so a segment boundary can be a level-off
                    in the middle of a turn: the turn is then already visible in the history
                    and its instruction came earlier. Boundaries where nothing starts (only a
                    roll-out, level-off or end of a speed change) and boundaries without a
                    contiguous previous segment give no maneuver window. Each instructed
                    channel's target is where that channel's own motion ends, which can be a
                    later segment than the one starting at the onset. Motions starting within
                    8 s of each other are one combined instruction, and speed-only
                    instructions are dropped (instructed_channels).
  refined onset     (dataset v3) the segment boundary comes from 1 deg/s (and the vertical and
                    speed equivalents) on an 11-point smoothed signal after merging runs under
                    15 s, which places it a median 0.9 s and often several seconds after the
                    motion really begins. refine_onset walks back on a 1 Hz signal to the last
                    second the channel was quiet, and t0 is placed before that.
  steady windows    t0 inside steady segments too, so "nothing commanded" is not the same
                    as "nothing happening".
  full futures      every window has all 60 future seconds; nothing is cut at the next
                    maneuver. The next onset is recorded (next_onset_rel) so results can be
                    split by whether an unannounced maneuver follows.
  no masks          a window with a raw gap over 4 s on either side is dropped, not masked.
  no leakage        history and future are resampled separately (resample.py).
  ground removed    on-ground rows and windows slower than 50 kt anywhere are dropped.
  pressure altitude what ATC assigns; geometric altitude sits a weather-dependent few
                    hundred feet away and breaks the rounding to assigned levels.

Outputs in --out:

  arrays/hist.npy      [N, 30, 9]  float32   history features (frames.HIST_FEATURES)
  arrays/ctx.npy       [N, 5]      float32   context (frames.CTX_FEATURES)
  arrays/center.npy    [N, 3]      float32   centering velocity c (m/s, track frame)
  arrays/fut_vel.npy   [N, 60, 3]  float32   future 1 s velocities (m/s, track frame)
  arrays/raw_future.npy [M, 100, 4] float32  raw future (t, x, y, z) for val/test windows,
                                             NaN padded; raw_row in meta points into it
  windows.parquet      one row per window: ids, split, kind, delta, labels, atoms, state
  segments.parquet     the v2 segmentation (pressure altitude)
  manifest.json        config, counts, rejection reasons, target scales, PCA basis
"""

import argparse
import glob
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import atoms as A
from .frames import CTX_FEATURES, HIST_FEATURES, make_features, pca_basis, step_scale
from .legs import build_leg_summary, build_segment_dataset
from .resample import REJECT_REASONS, WindowSpec, gather, prepare_track, resample
from .segmentation import SegParams

RAW_PAD = 100
CHUNK = 4096
CONTIG_S = 30.0          # previous segment within this many seconds: the boundary is an onset
MERGE_S = 10.0           # motions starting this close together came from one transmission
SEG_PARAMS = SegParams(per_channel=True)
MIN_ALT_STEP_FT = 300.0  # an instructed altitude lies at least this far beyond the start altitude
APPROACH_FT = 1500.0     # a descent ending below this is the final approach, not an instruction
MIN_SPD_STEP_KT = 10.0   # an instructed speed lies at least this far beyond the start speed
TURN_RANGE_DEG = (10.0, 210.0)  # an instructed heading lies this far round in the turn direction
CHANNELS = {             # channel: (idle state, exit column, rate thresholds high / quiet)
    "lateral": ("S", "hdg_exit", (1.0, 0.3)),          # deg/s
    "vertical": ("level", "alt_exit_ft", (2.5, 1.0)),  # m/s
    "speed": ("const", "spd_exit_kt", (0.5, 0.2)),     # m/s^2
}
ROLLIN_MAX_S = 8          # a roll-in, pitch change or thrust change takes seconds, not longer
SIGN = {"R": 1, "L": -1, "climb": 1, "descend": -1, "accel": 1, "decel": -1}


def instructed_channels(seg: pd.DataFrame, merge_s: float = MERGE_S,
                        speed_only: str = "drop") -> pd.DataFrame:
    """Per segment: which channels start at its onset, and each one's target.

    Adds instr_<channel> (the state if that channel starts here, else its idle state),
    instr_<exit column> (the exit value of the channel's own run, followed through later
    contiguous segments while the channel keeps that state), has_onset (a contiguous
    previous segment exists, so the boundary is an observed change), n_instructed and
    speed_only_dropped. seg is sorted by leg and segment index.

    Near-simultaneous starts: a controller often gives two motions in one transmission
    ("turn left heading 270, descend and maintain 5,000") and the aircraft starts them a few
    seconds apart. With per-channel segmentation each start is its own boundary, so channels
    that start in a contiguous later segment within merge_s seconds join this segment's
    instruction and are removed from the later one.

    Heading targets: the exit track rounded to 5 deg must lie TURN_RANGE_DEG round from the
    track where the turn starts, in the turn direction. Smaller is a heading correction,
    larger is an orbit or circling, which controllers do not give as a heading.

    Channels that start but fail these checks, or the speed-only rule, are recorded in
    uninstr_<channel>: windows before them are uninstructed windows (see _requests).

    Altitude targets: the target rounded to thousands of feet must lie at least
    MIN_ALT_STEP_FT beyond the altitude where the climb or descent starts, and a descent
    ending below APPROACH_FT is the final approach. Otherwise the vertical channel is not
    instructed (alt_dropped).

    Speed-only instructions (speed_only="drop"): a change of ground speed alone is mostly
    not an instruction. About 60 % of them are acceleration in a climb or deceleration in a
    descent (procedures such as 250 kt below 10,000 ft, and wind), so a segment whose only
    instructed channel is speed gives no maneuver window. Speed stays instructed together
    with a turn or a climb or descent."""
    seg = seg.copy()
    n = len(seg)
    leg = seg["leg_id"].to_numpy()
    ts, te = seg["t_start"].to_numpy(float), seg["t_end"].to_numpy(float)
    prev_ok = np.zeros(n, bool)
    prev_ok[1:] = (leg[1:] == leg[:-1]) & (ts[1:] - te[:-1] <= CONTIG_S)
    next_ok = np.zeros(n, bool)
    next_ok[:-1] = prev_ok[1:]
    seg["has_onset"] = prev_ok
    start, state, target = {}, {}, {}
    for ch, (idle, col, _) in CHANNELS.items():
        st = seg[ch].to_numpy().astype(str)
        x = seg[col].to_numpy(float)
        same_next = np.zeros(n, bool)
        same_next[:-1] = next_ok[:-1] & (st[1:] == st[:-1])
        run_exit = x.copy()                       # exit value at the end of the channel's run
        for i in range(n - 2, -1, -1):
            if same_next[i]:
                run_exit[i] = run_exit[i + 1]
        prev_st = np.empty(n, object)
        prev_st[0] = None
        prev_st[1:] = st[:-1]
        start[ch] = (st != idle) & prev_ok & (st != prev_st)
        state[ch], target[ch] = st.astype(object), run_exit
    # merge channels starting in contiguous later segments within merge_s
    merged = np.zeros(n, int)
    entry = seg["alt_entry_ft"].to_numpy(float).copy()   # altitude where the climb/descent starts
    hentry = seg["hdg_entry"].to_numpy(float).copy() if "hdg_entry" in seg else \
        np.full(n, np.nan)
    sentry = seg["spd_entry_kt"].to_numpy(float).copy() if "spd_entry_kt" in seg else \
        np.full(n, np.nan)
    if merge_s > 0:
        any_start = np.any([start[c] for c in CHANNELS], 0)
        for i in np.where(any_start)[0]:
            j = i + 1
            while j < n and prev_ok[j] and ts[j] - ts[i] <= merge_s:
                for c in CHANNELS:
                    if start[c][j] and not start[c][i]:
                        start[c][i], start[c][j] = True, False
                        state[c][i], target[c][i] = state[c][j], target[c][j]
                        if c == "vertical":
                            entry[i] = entry[j]
                        if c == "speed":
                            sentry[i] = sentry[j]
                        if c == "lateral":
                            hentry[i] = hentry[j]
                        merged[i] += 1
                j += 1
    # altitude: ATC assigns thousands of feet, so the rounded target must lie beyond the
    # altitude where the motion starts, and a descent ending near the ground is the approach
    v = start["vertical"]
    sgn = np.where(state["vertical"] == "climb", 1.0, -1.0)
    tgt = np.round(target["vertical"] / 1000.0) * 1000.0
    ok = (sgn * (tgt - entry) >= MIN_ALT_STEP_FT) & ~((sgn < 0) & (target["vertical"] < APPROACH_FT))
    alt_dropped = v & ~ok
    start["vertical"] = v & ok
    la = start["lateral"]
    lsg = np.where(state["lateral"] == "R", 1.0, -1.0)
    htgt = np.round(target["lateral"] / 5.0) * 5.0
    turn = np.mod(lsg * (htgt - hentry), 360.0)
    lok = np.isnan(hentry) | ((turn >= TURN_RANGE_DEG[0]) & (turn <= TURN_RANGE_DEG[1]))
    start["lateral"] = la & lok
    sp = start["speed"]
    ssg = np.where(state["speed"] == "accel", 1.0, -1.0)
    stgt = np.round(target["speed"] / 10.0) * 10.0
    sok = np.isnan(sentry) | (ssg * (stgt - sentry) >= MIN_SPD_STEP_KT)
    start["speed"] = sp & sok
    filtered = {"lateral": la & ~lok, "vertical": alt_dropped, "speed": sp & ~sok}
    dropped = np.zeros(n, bool)
    if speed_only == "drop":
        dropped = start["speed"] & ~start["lateral"] & ~start["vertical"]
        start["speed"] = start["speed"] & ~dropped
    for ch, (idle, col, _) in CHANNELS.items():
        seg[f"instr_{ch}"] = np.where(start[ch], state[ch], idle)
        seg[f"instr_{col}"] = np.where(start[ch], target[ch], seg[col].to_numpy(float))
    seg["n_instructed"] = sum(start[c].astype(int) for c in CHANNELS)
    seg["n_merged"] = merged
    seg["speed_only_dropped"] = dropped
    seg["alt_dropped"] = alt_dropped
    for c in CHANNELS:                    # channels that start but are not instructed
        f = filtered[c] | (dropped if c == "speed" else False)
        seg[f"uninstr_{c}"] = np.where(f, state[c], CHANNELS[c][0])
    seg["n_uninstructed"] = sum((seg[f"uninstr_{c}"] != CHANNELS[c][0]).astype(int)
                                for c in CHANNELS)
    return seg


def _movavg(x, k=5):
    if len(x) < k:
        return x
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")


def refine_onset(track: dict, tb: float, starting: list) -> float:
    """Earliest start of the starting channels around the segment boundary tb (s).

    On a 1 Hz grid with a 5 s moving average: for each channel, take the run where its rate,
    signed in the instructed direction, exceeds the high threshold nearest to tb (first at or
    after tb within 12 s, else last before tb within 10 s), and walk back to the last second
    at which it was below the quiet threshold, at most ROLLIN_MAX_S: a slow drift before a
    turn is not the pilot's response. Returns tb when the track does not cover
    the search span or no channel shows its run."""
    t = track["t"]
    tt = np.arange(np.floor(tb) - 25, np.floor(tb) + 13, 1.0)
    if t[0] > tt[0] or t[-1] < tt[-1]:
        return tb
    sig = {}
    hdg = np.degrees(np.unwrap(np.arctan2(track["ve"], track["vn"])))
    sig["lateral"] = np.gradient(_movavg(np.interp(tt, t, hdg)))
    vz = track["vz"]
    if np.isnan(vz).mean() > 0.2:
        vz = np.gradient(track["z"], t)
    ok = ~np.isnan(vz)
    sig["vertical"] = _movavg(np.interp(tt, t[ok], vz[ok]))
    sig["speed"] = np.gradient(_movavg(np.interp(tt, t, np.hypot(track["ve"], track["vn"]))))
    onsets = []
    for ch, state in starting:
        hi, lo = CHANNELS[ch][2]
        r = SIGN[state] * sig[ch]
        ib = int(np.searchsorted(tt, tb))
        after = np.where(r[ib:] >= hi)[0]
        if len(after):
            i = ib + after[0]
        else:
            before = np.where(r[max(ib - 10, 0):ib] >= hi)[0]
            if not len(before):
                continue
            i = max(ib - 10, 0) + before[-1]
        i_hi = i
        while i > 0 and r[i - 1] > lo and i_hi - (i - 1) <= ROLLIN_MAX_S:
            i -= 1
        onsets.append(tt[i])
    return float(max(min(onsets), tb - 20.0)) if onsets else tb


@dataclass(frozen=True)
class BuildConfig:
    spec: WindowSpec = field(default_factory=WindowSpec)
    delays: int = 3                 # delay draws per maneuver
    delay_lo: float = -8.0          # instructed maneuvers: up to 8 s after the onset
    delay_hi: float = 12.0
    uninstr_delay_lo: float = 2.0   # uninstructed motions: always before the onset
    uninstr_delay_hi: float = 12.0
    steady_every_s: float = 60.0    # one steady window per this much steady flight
    steady_max: int = 3
    background_every_s: float = 60.0  # one background window per this much leg time
    background_max: int = 20          # per leg
    val_frac: float = 0.1
    test_frac: float = 0.1
    seed: int = 0


def leg_split(leg_ids, val_frac=0.1, test_frac=0.1) -> np.ndarray:
    """Train/val/test by a hash of the leg id: stable across rebuilds and day additions,
    and a leg never straddles two splits."""
    u = np.array([int(hashlib.md5(str(x).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                  for x in leg_ids])
    return np.where(u < test_frac, "test", np.where(u < test_frac + val_frac, "val", "train"))


def _requests(seg: pd.DataFrame, cfg: BuildConfig, rng) -> pd.DataFrame:
    """Prediction times: delayed maneuver onsets, delayed onsets of uninstructed motion,
    points inside steady segments, and background times.

    Background windows put t0 uniformly in time along the leg, with no regard to onsets or
    segments. A transmission that is not an instruction to this aircraft (another aircraft's
    instruction, a handoff, "radar contact") arrives at such a time, and so does an ADS-B-only
    prediction. Maneuver windows sit 8 s after to 12 s before a motion starts and
    uninstructed windows 2-12 s before, so a model trained on them alone learns that a motion
    is usually about to begin or under way."""
    seg = seg.sort_values(["leg_id", "seg_idx"]).reset_index(drop=True)
    man = seg[seg["is_maneuver"] & seg["has_onset"] & (seg["n_instructed"] > 0)]
    # uninstructed: a motion starts but no instruction is plausible (approach descent,
    # altitude or heading adjustment, speed alone), so the CTP sees motion start unannounced
    uni = seg[seg["is_maneuver"] & seg["has_onset"] & (seg["n_instructed"] == 0)
              & (seg["n_uninstructed"] > 0)]
    rows = []
    # one delay draw per uninstructed onset (three per maneuver), so they stay a minority
    for kind, src, nd, lo, hi in (
            ("maneuver", man, cfg.delays, cfg.delay_lo, cfg.delay_hi),
            ("uninstructed", uni, 1, cfg.uninstr_delay_lo, cfg.uninstr_delay_hi)):
        for d in range(nd):
            delta = rng.uniform(lo, hi, len(src))
            rows.append(pd.DataFrame({"seg_row": src.index, "kind": kind, "draw": d,
                                      "delta": delta, "t0": src["t_start"].to_numpy() - delta}))
    st = seg[~seg["is_maneuver"]]
    n = np.clip((st["duration_s"] // cfg.steady_every_s).astype(int), 1, cfg.steady_max)
    rep = st.loc[st.index.repeat(n)]
    u = rng.uniform(0, 1, len(rep))
    rows.append(pd.DataFrame({"seg_row": rep.index, "kind": "steady",
                              "draw": rep.groupby(level=0).cumcount().to_numpy(),
                              "delta": np.nan,
                              "t0": rep["t_start"].to_numpy() + u * rep["duration_s"].to_numpy()}))
    # background: t0 uniform over the leg's time span, one per background_every_s
    t_end = seg["t_start"] + seg["duration_s"]
    span = seg.assign(t_end=t_end).groupby("leg_id", sort=False).agg(
        lo=("t_start", "min"), hi=("t_end", "max"))
    nb = np.clip(((span["hi"] - span["lo"]) // cfg.background_every_s).astype(int),
                 0, cfg.background_max)
    bl = span.loc[span.index.repeat(nb)]
    if len(bl):
        tb = bl["lo"].to_numpy() + rng.uniform(0, 1, len(bl)) * (bl["hi"] - bl["lo"]).to_numpy()
        first = seg.reset_index().groupby("leg_id", sort=False)["index"].first()
        starts = seg["t_start"].to_numpy()
        n_leg = seg.groupby("leg_id", sort=False).size()
        srow = []
        for lg, t in zip(bl.index, tb):                # the segment that contains t0
            i0, n = int(first[lg]), int(n_leg[lg])
            srow.append(i0 + max(int(np.searchsorted(starts[i0:i0 + n], t, side="right")) - 1, 0))
        rows.append(pd.DataFrame({"seg_row": srow, "kind": "background",
                                  "draw": bl.groupby(level=0).cumcount().to_numpy(),
                                  "delta": np.nan, "t0": tb}))
    req = pd.concat(rows, ignore_index=True)
    # The first maneuver onset after the window's own message (maneuver windows) or after
    # t0 (steady windows): where an unannounced maneuver may start inside the future.
    onsets = man.groupby("leg_id")["t_start"].apply(np.sort).to_dict()
    legs = seg["leg_id"].to_numpy()[req["seg_row"]]
    after = np.where(~req["kind"].isin(["steady", "background"]),
                     seg["t_start"].to_numpy()[req["seg_row"]], req["t0"])
    nxt = np.array([o[np.searchsorted(o, a, side="right")] if (o := onsets.get(lg)) is not None
                    and np.searchsorted(o, a, side="right") < len(o) else np.inf
                    for lg, a in zip(legs, after)])
    req["next_onset"] = nxt                       # absolute; relative to t0 once t0 is final
    return req


def _labels(seg_rows: pd.DataFrame, kind) -> dict:
    """Instruction representations from the instructed channels (instructed_channels)."""
    man = (np.asarray(kind) == "maneuver")
    lat = A.lateral_atom(seg_rows["instr_lateral"], seg_rows["instr_hdg_exit"])
    ver = A.vertical_atom(seg_rows["instr_vertical"], seg_rows["instr_alt_exit_ft"])
    spd = A.speed_atom(seg_rows["instr_speed"], seg_rows["instr_spd_exit_kt"])
    return {"atom_lateral": np.where(man, lat, A.NONE),
            "atom_vertical": np.where(man, ver, A.NONE),
            "atom_speed": np.where(man, spd, A.NONE)}


def build_day(path, cfg: BuildConfig, rng):
    day = Path(path).stem.replace("adsb_", "")
    t = time.time()
    raw = pd.read_parquet(path)
    raw["icao24"] = raw["icao24"].astype(str)
    if cfg.spec.altitude == "baro":
        # segmentation reads geo_altitude; give it pressure altitude instead
        raw = raw.assign(geo_altitude=raw["baro_altitude"])
    seg = build_segment_dataset(raw, params=SEG_PARAMS)
    seg["leg_id"] = day + "_" + seg["leg_id"].astype(str)
    seg["day"] = day
    seg = seg.merge(build_leg_summary(seg)[["leg_id", "leg_type"]], on="leg_id", how="left")
    seg = seg.sort_values(["leg_id", "seg_idx"]).reset_index(drop=True)
    seg = instructed_channels(seg)
    req = _requests(seg, cfg, rng)
    req["onset_seg"] = np.where(~req["kind"].isin(["steady", "background"]),
                                seg["t_start"].to_numpy()[req["seg_row"]], np.nan)
    req["onset"] = req["onset_seg"]
    req["icao24"] = seg["icao24"].to_numpy()[req["seg_row"]]

    groups = dict(tuple(raw.groupby("icao24", sort=False)))
    reasons = dict.fromkeys(REJECT_REASONS, 0)
    items = []
    for ic, r in req.groupby("icao24", sort=False):
        tr = prepare_track(groups[ic], cfg.spec.altitude) if ic in groups else None
        if tr is not None:                        # refined onsets, then t0 = onset - delta
            mr = r[~r["kind"].isin(["steady", "background"])]
            for (sr_i, kd), g in mr.groupby(["seg_row", "kind"]):
                srow = seg.loc[sr_i]
                pre = "instr" if kd == "maneuver" else "uninstr"
                starting = [(c, srow[f"{pre}_{c}"]) for c in CHANNELS
                            if srow[f"{pre}_{c}"] != CHANNELS[c][0]]
                on = refine_onset(tr, float(srow["t_start"]), starting)
                req.loc[g.index, "onset"] = on
                req.loc[g.index, "t0"] = on - req.loc[g.index, "delta"]
            r = req.loc[r.index]
        it, rs = gather(tr, r["t0"].to_numpy(), cfg.spec)
        for x in rs:
            if x is not None:
                reasons[x] += 1
        for x in it:
            x["req"] = r.index[x["i"]]
        items += it
    del raw, groups

    feats, keep_req = [], []
    for i in range(0, len(items), CHUNK):
        chunk = items[i:i + CHUNK]
        w = resample(chunk, cfg.spec)
        reasons["slow"] += len(w["slow"])
        if len(w["keep"]):
            f = make_features(w)
            f["n_hist_raw"] = w["n_hist_raw"]
            f["offset0"] = w["offset0"]
            feats.append(f)
            keep_req += [chunk[k]["req"] for k in w["keep"]]
    req = req.loc[keep_req].reset_index(drop=True)
    sr = seg.loc[req["seg_row"]].reset_index(drop=True)

    meta = pd.DataFrame({
        "day": day, "leg_id": sr["leg_id"], "seg_idx": sr["seg_idx"], "icao24": req["icao24"],
        "callsign": sr["callsign"], "kind": req["kind"], "draw": req["draw"],
        "delta": req["delta"], "t0": req["t0"],
        "next_onset_rel": req["next_onset"] - req["t0"],
        "onset": req["onset"], "onset_shift": req["onset"] - req["onset_seg"],
        "lateral": sr["lateral"], "vertical": sr["vertical"], "speed": sr["speed"],
        "hdg_exit": sr["hdg_exit"], "alt_exit_ft": sr["alt_exit_ft"],
        "spd_exit_kt": sr["spd_exit_kt"],
        "instr_lateral": sr["instr_lateral"], "instr_vertical": sr["instr_vertical"],
        "instr_speed": sr["instr_speed"], "instr_hdg_exit": sr["instr_hdg_exit"],
        "instr_alt_exit_ft": sr["instr_alt_exit_ft"], "instr_spd_exit_kt": sr["instr_spd_exit_kt"],
        "uninstr_lateral": sr["uninstr_lateral"], "uninstr_vertical": sr["uninstr_vertical"],
        "uninstr_speed": sr["uninstr_speed"],
        "phase": sr["phase"], "leg_type": sr["leg_type"],
        "wake": sr["wake"], "engine_class": sr["engine_class"], "n_engines": sr["n_engines"],
        "typecode": sr["typecode"], "ac_class": sr["ac_class"],
    })
    for k, v in _labels(sr, req["kind"]).items():
        meta[k] = v
    cat = lambda k: np.concatenate([f[k] for f in feats])
    for k in ("trk_deg", "alt_ft", "gs_kt", "vr_fpm"):
        meta[k] = np.concatenate([f["state"][k] for f in feats])
    meta["n_hist_raw"] = cat("n_hist_raw")
    off = cat("offset0")
    meta["offset0_h_m"], meta["offset0_v_m"] = np.hypot(off[:, 0], off[:, 1]), off[:, 2]
    arrays = {k: cat(k) for k in ("hist", "ctx", "center", "fut_vel")}
    raw_future = [r for f in feats for r in f["raw_future"]]
    print(f"v2 - {day}: {len(seg)} segments, {len(req)} windows "
          f"({(meta['kind'] == 'maneuver').sum()} maneuver) in {time.time() - t:.0f}s; "
          f"rejected {reasons}", flush=True)
    return seg, meta, arrays, raw_future, reasons


def build(day_files, out_dir, cfg: BuildConfig = BuildConfig()):
    out = Path(out_dir)
    (out / "arrays").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    segs, metas, arrs, raws = [], [], [], []
    reasons = dict.fromkeys(REJECT_REASONS, 0)
    for p in sorted(day_files):
        seg, meta, a, rf, rs = build_day(p, cfg, rng)
        segs.append(seg)
        metas.append(meta)
        arrs.append(a)
        raws.append(rf)
        for k, v in rs.items():
            reasons[k] += v
    meta = pd.concat(metas, ignore_index=True)
    meta.insert(0, "window_id", np.arange(len(meta)))
    meta["split"] = leg_split(meta["leg_id"], cfg.val_frac, cfg.test_frac)
    arrays = {k: np.concatenate([a[k] for a in arrs]) for k in arrs[0]}
    raw_future = [r for rf in raws for r in rf]

    # raw future only for evaluation windows
    ev = np.where(meta["split"].to_numpy() != "train")[0]
    rf = np.full((len(ev), RAW_PAD, 4), np.nan, np.float32)
    for j, i in enumerate(ev):
        r = raw_future[i][:RAW_PAD]
        rf[j, :len(r)] = r
    meta["raw_row"] = -1
    meta.loc[ev, "raw_row"] = np.arange(len(ev))

    for k, v in arrays.items():
        np.save(out / "arrays" / f"{k}.npy", v)
    np.save(out / "arrays" / "raw_future.npy", rf)
    meta.to_parquet(out / "windows.parquet", index=False)
    pd.concat(segs, ignore_index=True).to_parquet(out / "segments.parquet", index=False)

    # Target statistics from the training split only.
    tr = meta["split"].to_numpy() == "train"
    R = arrays["fut_vel"][tr] - arrays["center"][tr][:, None, :]
    scale = step_scale(R)
    mean, comps, kept = pca_basis(R, scale, k=(6, 4, 8))
    Xc = R / scale - mean
    coef = np.concatenate([Xc[..., i] @ comps[i].T for i in range(3)], 1)
    np.savez(out / "basis.npz", scale=scale, mean=mean, lateral_along=comps[0],
             lateral_right=comps[1], vertical=comps[2], coef_std=coef.std(0))
    manifest = {
        "version": 3, "built": time.strftime("%Y-%m-%d %H:%M"),
        "config": asdict(cfg), "days": [Path(p).stem for p in sorted(day_files)],
        "n_windows": len(meta),
        "by_split": meta["split"].value_counts().to_dict(),
        "by_kind": meta["kind"].value_counts().to_dict(),
        "rejected": reasons,
        "hist_features": HIST_FEATURES, "ctx_features": CTX_FEATURES,
        "atom_sizes": A.SIZES,
        "pca_variance_kept": dict(zip(["along", "right", "vertical"], kept)),
        "full_60s_without_next_onset": float((meta["next_onset_rel"] > 60).mean()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps(manifest, indent=2, default=str))
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adsb", default="data/adsb/adsb_*.parquet")
    ap.add_argument("--out", default="data/v3")
    ap.add_argument("--delays", type=int, default=3)
    ap.add_argument("--delay-lo", type=float, default=-8.0)
    ap.add_argument("--delay-hi", type=float, default=12.0)
    ap.add_argument("--gap", type=float, default=4.0)
    ap.add_argument("--altitude", default="baro", choices=("baro", "geo"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    days = sorted(glob.glob(a.adsb))
    if not days:
        raise SystemExit(f"no files matched {a.adsb}")
    cfg = BuildConfig(spec=WindowSpec(gap_s=a.gap, altitude=a.altitude), delays=a.delays,
                      delay_lo=a.delay_lo, delay_hi=a.delay_hi, seed=a.seed)
    build(days, a.out, cfg)


if __name__ == "__main__":
    main()
