"""The models the demo can run, first training run (seed 0) of each.

Each entry names a checkpoint in the models directory (runs/v2 locally, /app/models on the
Space), the label and note shown in the demo, and where the paper reports it (kept for
reference, not served). Every semantic model can be paired with every
trajectory model that reads a structured representation; the ADS-B-only and the
transcript-conditioned predictors read no representation and run as references.
"""

SBM = {
    "final": {"file": "sbm_jacktol_ho_s0.pt", "label": "Final SBM (default)",
                  "note": "Trained with callsign-contrast transmissions, then fine-tuned on handoff phrases. It compares the callsign it hears with the aircraft's own callsign.",
                  "where": "Sections VI.A to VI.F"},
    "contrast": {"file": "sbm_jacktol_cs_s0.pt", "label": "Callsign-contrast SBM",
                     "note": "Trained with callsign-contrast transmissions, before the handoff fine-tuning.",
                     "where": "Section VI.C"},
    "initial": {"file": "sbm_jacktol_anyorder_s0.pt", "label": "Initial SBM",
                    "note": "Trained before callsign-contrast transmissions were added. It relies more on whether an instruction fits the aircraft's motion, so an instruction for another aircraft misleads it more often.",
                    "where": "Section VI.E, Appendices I and J"},
    "independent": {"file": "sbm_jacktol_independent_s0.pt", "label": "Independent-field SBM",
                        "note": "Predicts each semantic field separately from the inputs.",
                        "where": "Table 6"},
    "mixture": {"file": "sbm_jacktol_mixture_s0.pt", "label": "Mixture SBM",
                    "note": "A learned mixture of independent-field distributions. No beam search: the most probable representation is the most frequent of 48 samples.",
                    "where": "Table 6"},
    "no_history": {"file": "sbm_jacktol_nohist_s0.pt", "label": "SBM without aircraft history",
                       "note": "Reads the transcript and the callsign, but not the last 30 s of ADS-B history.",
                       "where": "Table 6"},
}

# kind: "ctp" (flow, also the category and primitive flows), "mdn" (mixture density)
CTP = {
    "flow_pca": {"file": "ctp_basis_atoms_zfix_s0.pt", "kind": "ctp", "label": "Flow CTP on 18 PCA coefficients (default)",
                     "note": "Flow matching over 18 principal-component coefficients of the future velocity, learned from recorded flights.", "where": "Sections VI.A to VI.F"},
    "flow_pca_earlier": {"file": "ctp_basis_atoms_s0.pt", "kind": "ctp",
                             "label": "Flow on PCA, earlier training labels",
                             "note": "Reference for the per-second velocity variant, which uses the same labels.",
                             "where": "Table 6 (2,000-segment group)"},
    "flow_velocities": {"file": "ctp_steps_atoms_s0.pt", "kind": "ctp", "label": "Flow on 180 per-second velocities",
                            "note": "Representation ablation, earlier training labels.", "where": "Table 6"},
    "flow_sine": {"file": "ctp_sine_atoms_s0.pt", "kind": "ctp", "label": "Flow CTP on a sine basis",
                      "note": "The same flow with fixed sine functions in place of the learned PCA basis.",
                      "where": "Table 6, Appendix J"},
    "mixture_pca": {"file": "anchors_atoms_zfix_s0.pt", "kind": "mdn", "label": "Mixture-density CTP",
                        "note": "A Gaussian mixture over the same 18 PCA coefficients instead of a flow. Similar energy score on maneuver instructions, coverage closer to the nominal level.",
                        "where": "Section VI.D, Appendix C.2"},
    "mixture_sine": {"file": "anchors_sine_atoms_s0.pt", "kind": "mdn", "label": "Mixture density on a sine basis",
                         "note": "Mixture-density head on the sine basis.", "where": "Appendix J"},
    "clusters_cond": {"file": "kindctp_joint_atoms_s0.pt", "kind": "ctp", "label": "Category-conditioned flow (trajectory clusters)",
                          "note": "Samples one of eight trajectory clusters, then the PCA coefficients conditioned on it.",
                          "where": "Table 12"},
    "categories_cond": {"file": "kindctp_axis_atoms_s0.pt", "kind": "ctp", "label": "Separate motion categories, conditioned flow",
                            "note": "Track, altitude and speed categories predicted in sequence, then condition the flow.",
                            "where": "Table 12"},
    "clusters_aux": {"file": "kindctp_ro_atoms_s0.pt", "kind": "ctp", "label": "Trajectory clusters, auxiliary loss only",
                         "note": "Cluster classification as a training loss; the flow never sees the category.",
                         "where": "Table 12"},
    "prim_turn": {"file": "prim_atoms_s0.pt", "kind": "ctp", "label": "Primitives (turn rate), clusters",
                      "note": "Five-parameter rate profiles per axis plus six residual coefficients.",
                      "where": "Table 12"},
    "prim_turn_categories": {"file": "prim_axis_atoms_s0.pt", "kind": "ctp", "label": "Primitives (turn rate), separate categories",
                                 "note": "Primitive profiles conditioned on per-axis categories.", "where": "Table 12"},
    "prim_bank": {"file": "prim_v3_atoms_s0.pt", "kind": "ctp", "label": "Motion primitives (bank angle)",
                      "note": "Samples parameterized bank-angle, vertical-rate and acceleration profiles plus six residual coefficients.", "where": "Table 12"},
    "prim_bank_sampled": {"file": "prim_v3ss_atoms_s0.pt", "kind": "ctp", "label": "Primitives (bank angle), sampled categories in training",
                              "note": "Some training categories replaced by the classifier's own draws.", "where": "Table 12 (dagger)"},
    "prim_bank_aux": {"file": "prim_v3ro_atoms_s0.pt", "kind": "ctp", "label": "Primitives (bank angle), auxiliary loss only",
                          "note": "Category loss only; the flow never sees the category.", "where": "Table 12"},
}

REFERENCE = {
    "adsb_only": {"file": "ctp_basis_none_s0.pt", "label": "ADS-B only",
                      "note": "Same history encoder and flow, without instruction tokens.", "where": "Table 3"},
    "transcript": {"file": "ctp_basis_text_s0.pt", "label": "Transcript-conditioned flow (no SBM)",
                       "note": "Conditions the flow on the transcript tokens directly, without the semantic belief model.",
                       "where": "Table 3"},
    "transcript_sbm_init": {"file": "ctp_basis_textinit_s0.pt", "label": "Transcript-conditioned, SBM-initialized",
                                "note": "Text encoder initialized from a trained SBM.", "where": "Section VI.A"},
}

SAMPLERS = {
    "euler12": {"method": "euler", "nfe": 12, "label": "12 Euler steps (default)"},
    "heun32": {"method": "heun", "nfe": 32, "label": "32 Heun steps (about 5× slower, coverage closer to 90 %)"},
    "euler4": {"method": "euler", "nfe": 4, "label": "4 Euler steps (fast, coarse)"},
}

DEFAULTS = {"sbm": "final", "ctp": "flow_pca", "sampler": "euler12", "K": 12, "S": 6}


def files():
    """Every checkpoint the demo needs."""
    return sorted({v["file"] for t in (SBM, CTP, REFERENCE) for v in t.values()})


# The curated selection shown in the demo: the main models and the comparisons the main
# text discusses. The other entries stay available through the API.
SHOWN = {
    "sbm": ["final", "initial", "no_history"],
    "ctp": ["flow_pca", "mixture_pca", "flow_sine", "clusters_cond", "prim_bank"],
    "samplers": ["euler12", "heun32"],
}


def public(everything=False, available=None):
    """The selectable variants. available: the checkpoint files installed; variants whose
    checkpoint is missing are left out, so a clone with only some models still runs."""
    ok = (lambda e: True) if available is None else (lambda e: e["file"] in available)
    strip = lambda t, keys: {k: {kk: vv for kk, vv in t[k].items() if kk not in ("file", "where")} for k in keys if ok(t[k])}
    pick = lambda name, t: list(t) if everything else SHOWN[name]
    sbm, ctp = strip(SBM, pick("sbm", SBM)), strip(CTP, pick("ctp", CTP))
    defaults = dict(DEFAULTS)
    defaults["sbm"] = defaults["sbm"] if defaults["sbm"] in sbm else next(iter(sbm), None)
    defaults["ctp"] = defaults["ctp"] if defaults["ctp"] in ctp else next(iter(ctp), None)
    return {"sbm": sbm, "ctp": ctp, "reference": strip(REFERENCE, list(REFERENCE)),
            "samplers": {k: SAMPLERS[k]["label"] for k in pick("samplers", SAMPLERS)},
            "defaults": defaults}
