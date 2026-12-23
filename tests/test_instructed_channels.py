"""Dataset v3: a message instructs only the motion that starts at the onset."""
import numpy as np
import pandas as pd

from atc_forecast.data import atoms as A
from atc_forecast.data.windows_v2 import _labels, instructed_channels, refine_onset


def _seg(rows):
    cols = ["lateral", "vertical", "speed", "t_start", "t_end", "hdg_exit", "alt_exit_ft",
            "spd_exit_kt"]
    df = pd.DataFrame(rows, columns=cols)
    # entry altitude: the previous segment's exit (the first segment enters at its exit)
    df["alt_entry_ft"] = df["alt_exit_ft"].shift(1).fillna(df["alt_exit_ft"].iloc[0])
    df["hdg_entry"] = df["hdg_exit"].shift(1).fillna(df["hdg_exit"].iloc[0])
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


def test_near_simultaneous_starts_merge_and_speed_only_dropped():
    s = instructed_channels(_seg([
        ("S", "level", "const", 0, 60, 90, 5000, 250),
        ("L", "level", "const", 61, 65, 80, 5000, 250),       # turn starts
        ("L", "descend", "const", 66, 120, 30, 3000, 250),    # descent 5 s later: same message
        ("S", "level", "const", 121, 200, 30, 3000, 250),
        ("S", "level", "decel", 201, 240, 30, 3000, 210),     # speed alone: dropped
    ]))
    assert s.instr_lateral[1] == "L" and s.instr_vertical[1] == "descend"
    assert s.instr_alt_exit_ft[1] == 3000 and s.n_merged[1] == 1
    assert s.n_instructed[2] == 0                             # the descent was already instructed
    assert s.n_instructed[4] == 0 and s.speed_only_dropped[4]


def test_altitude_target_must_lie_beyond_the_start_and_above_the_approach():
    s = instructed_channels(_seg([
        ("S", "level", "const", 0, 60, 90, 3250, 250),
        ("S", "climb", "const", 61, 100, 90, 3400, 250),      # +150 ft, rounds to 3,000: hold
        ("S", "level", "const", 101, 160, 90, 3400, 250),
        ("L", "descend", "const", 161, 260, 30, 300, 250),     # final descent to the runway
        ("S", "level", "const", 261, 300, 30, 300, 250),
        ("S", "climb", "const", 301, 400, 30, 5000, 250),     # a real climb
    ]))
    assert s.n_instructed[1] == 0 and s.alt_dropped[1]
    assert s.instr_lateral[3] == "L" and s.instr_vertical[3] == "level" and s.alt_dropped[3]
    assert s.instr_vertical[5] == "climb" and not s.alt_dropped[5]


def test_heading_target_must_lie_round_in_the_turn_direction():
    s = instructed_channels(_seg([
        ("S", "level", "const", 0, 60, 90, 5000, 250),
        ("R", "level", "const", 61, 100, 85, 5000, 250),     # "right" ending 5 deg left
        ("S", "level", "const", 101, 160, 85, 5000, 250),
        ("L", "level", "const", 161, 300, 105, 5000, 250),   # left 340 deg: an orbit
        ("S", "level", "const", 301, 360, 105, 5000, 250),
        ("R", "level", "const", 361, 400, 195, 5000, 250),   # a 90 deg right turn
    ]))
    assert s.n_instructed[1] == 0 and s.uninstr_lateral[1] == "R"
    assert s.n_instructed[3] == 0 and s.uninstr_lateral[3] == "L"
    assert s.instr_lateral[5] == "R" and s.n_uninstructed[5] == 0


def test_filtered_motion_is_recorded_as_uninstructed():
    s = instructed_channels(_seg([
        ("S", "level", "const", 0, 60, 90, 3000, 250),
        ("S", "descend", "const", 61, 200, 90, 300, 250),     # approach descent
        ("S", "level", "decel", 201, 260, 90, 300, 200),      # speed alone
    ]))
    assert s.uninstr_vertical[1] == "descend" and s.n_instructed[1] == 0
    assert s.uninstr_speed[2] == "decel" and s.n_instructed[2] == 0
