# Round 1 on the training server

Single seed. Synthetic data only. The recorded July evaluation runs on the laptop afterwards (see the end).

## What the round tests

| Fix | Change | Trained here | Compared in |
|---|---|---|---|
| 1 | Word confidence enters as (κ·a, a, exact), with an availability flag a. Training hides κ for 30 % of messages, so "no confidence" is learned rather than read as confidence one. | new SBM, fair baselines | `eval_noconf` vs `eval_noconf_oldsbm`, and vs `eval_main` |
| 2 | Constrained decoding: a non-own status forces every motion slot to none, and an own-aircraft motion instruction needs at least one motion slot. A switch at evaluation, not a trained parameter. | none | `eval_main` vs `eval_unconstrained` |
| 3 | Fair transcript-conditioned baseline: the same messages (`jacktol_ho`), vocabulary (221), callsign features and confidence handling as the SBM. One is trained fresh and one starts from the SBM's text encoder. | `ctp_text_fair`, `ctp_text_fair_init` | `direct`, `direct_init` vs `composed` in `eval_main` |
| 4 | Documented that the two statuses without a motion instruction are identical at the CTP interface. | none | none |
| 5 | Cleanup: the primitive model's fields live in `PrimConfig`. Older checkpoints still load. | none | none |
| 9 | Response delay: scores by the time between the transmission and the maneuver onset. | none | `delay.json` |

Reused unchanged from the arXiv runs: the instruction-conditioned CTP (`ctp_basis_atoms_zfix_s0`), ADS-B only (`ctp_basis_none_s0`), and the arXiv SBM (`sbm_jacktol_ho_s0`) as the comparison without the availability flag.

## Copy to the server

From `data/v2/` (about 2.4 GB):
- `arrays/`
- `windows.parquet`
- `basis.npz`
- `manifest.json`
- `word_conf.json`
- `messages_jacktol/` (the evaluation messages)
- `messages_jacktol_cs/`
- `messages_jacktol_ho/`

From `runs/v2/`:
- `ctp_basis_atoms_zfix_s0.pt`
- `ctp_basis_none_s0.pt`
- `sbm_jacktol_ho_s0.pt`

These arrays are derived from OpenSky ADS-B. Keep them on the server, and don't publish them or put them in a shared bucket.

Do not copy the July recordings (`data/real/july2026`). They are for evaluation only and group-internal.

```bash
rsync -a --relative data/v2/./arrays data/v2/./windows.parquet data/v2/./basis.npz \
  data/v2/./manifest.json data/v2/./word_conf.json data/v2/./messages_jacktol \
  data/v2/./messages_jacktol_cs data/v2/./messages_jacktol_ho  server:atc/data/v2/
rsync -a runs/v2/ctp_basis_atoms_zfix_s0.pt runs/v2/ctp_basis_none_s0.pt \
  runs/v2/sbm_jacktol_ho_s0.pt  server:atc/runs/v2/
```

## Run

```bash
uv sync
bash scripts/server/round1.sh                # all stages in order
# or in parallel on two GPUs:
CUDA_VISIBLE_DEVICES=0 bash scripts/server/round1.sh sbm &
CUDA_VISIBLE_DEVICES=1 bash scripts/server/round1.sh text &
wait
bash scripts/server/round1.sh text_init
bash scripts/server/round1.sh eval
bash scripts/server/round1.sh delay
```

Each stage can be rerun on its own. Training writes `runs/v3/*.pt` with a `.log.jsonl` next to each.

Set `WANDB="--wandb --wandb-group round1"` to log to Weights & Biases.

## Outputs (`results/v3/`)

| File | Contents |
|---|---|
| `eval_main.json`, `.npz` | New SBM with constrained decoding; ADS-B only, label, most probable, sampling, both fair baselines |
| `eval_unconstrained.*` | The same SBM without constrained decoding |
| `eval_noconf.*` | New SBM and fair baselines with word confidence hidden |
| `eval_noconf_oldsbm.*` | The arXiv SBM with word confidence hidden, read as one |
| `delay.json`, `delay_bins.csv` | Scores by response delay |
| `onset.json` | When sampled turns start, against the true delay |

What each evaluation JSON now adds:
- `recall_at_k`: how often the semantic label is among the 12 sampled interpretations;
- `label_nll`: the negative log-likelihood of the label;
- `calibration.<predictor>.coverage`: coverage at 50, 80, 90 and 95 % for each axis;
- per message (`.npz`): `label_in_k`, `label_logp`, `n_distinct`, plus the existing scores, for bootstrap intervals.

Bring `results/v3/` and `runs/v3/` back to the laptop. The figure templates in `figures/v3` read from them.

## Afterwards, on the laptop: recorded speech

Run once with the selected checkpoints, with no tuning:

```bash
uv run python -m atc_forecast.evaluation.real_v2 --transmissions <july transmissions> \
  --adsb <july ADS-B> --sbm runs/v3/sbm_ho_avail_s0.pt \
  --ctp runs/v2/ctp_basis_atoms_zfix_s0.pt --hist-only runs/v2/ctp_basis_none_s0.pt \
  --constrain --out results/v3/july_main.json --per-message results/v3/july_main.npz
```

The July transcripts have no word probabilities, so the new SBM reads them as unavailable. That is the condition its training covered.
