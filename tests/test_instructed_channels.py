"""Dataset v3: a message instructs only the motion that starts at the onset."""
import numpy as np
import pandas as pd

from atc_forecast.data import atoms as A
from atc_forecast.data.windows_v2 import _labels, instructed_channels, refine_onset


def _seg(rows):
    cols = ["lateral", "vertical", "speed", "t_start", "t_end", "hdg_exit", "alt_exit_ft",
            "spd_exit_kt"]
    df = pd.DataFrame(rows, columns=cols)
    df.insert(0, "leg_id", "a")
    df.insert(1, "seg_idx", np.arange(len(df)))
    return df


def test_turn_during_descent_instructs_only_the_turn():
    s = instructed_channels(_seg([
        ("S", "descend", "const", 0, 60, 90, 8000, 250),
        ("L", "descend", "const", 61, 90, 30, 6000, 250),     # turn starts, descent continues
        ("L", "level", "const", 91, 120, 360, 5000, 250),     # level-off mid-turn
        ("S", "level", "const", 121, 200, 360, 5000, 250),    # roll-out
    ]))
    assert not s.has_onset[0]                                 # no previous segment
    assert s.instr_lateral[1] == "L" and s.instr_vertical[1] == "level"
    assert s.instr_hdg_exit[1] == 360                         # where the turn ends, not 30
    assert s.n_instructed[2] == 0                             # level-off: nothing starts
    assert s.n_instructed[3] == 0                             # roll-out: nothing starts
    lab = _labels(s.iloc[[1]], ["maneuver"])
    assert lab["atom_lateral"][0] != A.NONE
    assert lab["atom_vertical"][0] == A.NONE


def test_reversal_and_gap():
    s = instructed_channels(_seg([
        ("L", "level", "const", 0, 30, 300, 5000, 250),
        ("R", "level", "const", 31, 60, 20, 5000, 250),       # reversal starts a new turn
        ("R", "climb", "const", 200, 260, 40, 7000, 250),     # after a 140 s gap: no onset
    ]))
    assert s.instr_lateral[1] == "R"
    assert not s.has_onset[2]


def test_refine_onset_finds_roll_in():
    t = np.arange(0.0, 120.0)
    rate = np.clip((t - 50) / 4, 0, 1) * 3.0                  # roll-in from 50 s to 3 deg/s
    trk = np.radians(np.cumsum(rate))
    tr = {"t": t, "ve": 120 * np.sin(trk), "vn": 120 * np.cos(trk), "vz": np.zeros_like(t),
          "z": np.full_like(t, 3000.0)}
    on = refine_onset(tr, 58.0, [("lateral", "R")])           # segment boundary placed late
    assert 47 <= on <= 52
