# Round 1 on the training server

Single seed. Synthetic data only, on the corrected dataset `data/v3`. Every model is retrained.

The recorded July evaluation runs on the laptop afterwards (see the end).

## What the round tests

| Change | What it does | Trained here | Compared in |
|---|---|---|---|
| Dataset v3 | A message instructs only the motion that starts after it. The target is where that motion ends, and the onset is placed where the motion really begins (`data/windows_v2.py`). | every model | all results |
| Fix 1 | Word confidence enters as (κ·a, a, exact), with an availability flag a. Training hides κ for 30 % of messages, so "no confidence" is learned rather than read as confidence one. | `sbm_ho_avail`, fair baselines | `eval_main` vs `eval_noavail`, and `eval_noconf` vs `eval_noconf_noavail` |
| Fix 2 | Constrained decoding: a transmission for another aircraft has no motion, and an own-aircraft motion instruction has some. A switch at evaluation, not a trained parameter. | none | `eval_main` vs `eval_unconstrained` |
| Fix 3 | Fair transcript-conditioned baseline: the same messages (`jacktol_ho`), vocabulary, callsign features and confidence handling as the SBM. One is trained fresh and one starts from the SBM's text encoder. | `ctp_text_fair`, `ctp_text_fair_init` | `direct`, `direct_init` vs `composed` in `eval_main` |
| Fix 4 | Documented that the two statuses without a motion instruction are identical at the CTP interface. | none | none |
| Fix 5 | Cleanup: the primitive model's fields live in `PrimConfig`. Older checkpoints still load. | none | none |
| Fix 9 | Response delay: scores by delay, and when sampled turns start against the true delay. | none | `delay.json`, `onset.json` |

## Copy to the server

Clone the branch:

```bash
git clone -b journal-round1 <repo url> atc && cd atc && uv sync
```

Copy `data/v3` from the laptop. It is derived from OpenSky ADS-B, so keep it on the server, and don't publish it or put it in a shared bucket.

```bash
rsync -a --exclude 'figures' data/v3/ server:atc/data/v3/
```

No checkpoints are needed, because every model is retrained.

Do not copy the July recordings (`data/real/july2026`). They are for evaluation only and group-internal.

To rebuild `data/v3` on the server instead, copy `data/adsb/` (759 MB, also private) and `data/v2/word_conf.json`, then run:

```bash
uv run python -m atc_forecast.data.windows_v2 --adsb "data/adsb/adsb_*.parquet" --out data/v3
cp data/v2/word_conf.json data/v3/
uv run python -m atc_forecast.data.messages --data data/v3 --profile jacktol
uv run python -m atc_forecast.data.messages --data data/v3 --profile jacktol --tag _cs \
  --distractors concurrent --swap --real-phrasing 0.15 --vocab-extend data/v3/messages_jacktol/vocab.json
uv run python -m atc_forecast.data.messages --data data/v3 --profile jacktol --tag _ho \
  --distractors concurrent --swap --real-phrasing 0.15 --handoff 0.5 \
  --vocab-extend data/v3/messages_jacktol_cs/vocab.json
```

## Run

```bash
bash scripts/server/round1.sh                 # every stage in order
```

The five training stages are independent. On several GPUs, run them at once and then evaluate:

```bash
mkdir -p logs; i=0
for s in sbm sbm_noavail ctp hist text; do
  CUDA_VISIBLE_DEVICES=$i bash scripts/server/round1.sh $s > logs/$s.log 2>&1 & i=$((i+1))
done; wait
bash scripts/server/round1.sh text_init
bash scripts/server/round1.sh eval
bash scripts/server/round1.sh delay
```

Each stage can be rerun on its own. Training writes `runs/v3/*.pt` with a `.log.jsonl` next to each.

Set `WANDB="--wandb --wandb-group round1"` to log to Weights & Biases.

## Outputs (`results/v3/`)

| File | Contents |
|---|---|
| `eval_main.json`, `.npz` | New SBM with constrained decoding: ADS-B only, label, most probable, sampling, both fair baselines |
| `eval_unconstrained.*` | The same SBM without constrained decoding |
| `eval_noavail.*` | SBM without the availability flag |
| `eval_noconf.*` | New SBM and fair baselines with word confidence hidden |
| `eval_noconf_noavail.*` | SBM without the flag, word confidence hidden (read as one) |
| `delay.json`, `delay_bins.csv` | Scores by response delay |
| `onset.json` | When sampled turns start, against the true delay |

What each evaluation JSON adds:
- `recall_at_k`: how often the semantic label is among the 12 sampled interpretations;
- `label_nll`: the negative log-likelihood of the label;
- `calibration.<predictor>.coverage`: coverage at 50, 80, 90 and 95 % for each axis;
- per message (`.npz`): `label_in_k`, `label_logp` and `n_distinct`, plus the existing scores, for bootstrap intervals.

Bring `results/v3/` and `runs/v3/` back to the laptop. The figure templates in `figures/v3` read from them.

## Afterwards, on the laptop: recorded speech

Run once with the round-1 checkpoints, with no tuning:

```bash
uv run python -m atc_forecast.evaluation.real_v2 --transmissions <july transmissions> \
  --adsb <july ADS-B> --sbm runs/v3/sbm_ho_avail_s0.pt \
  --ctp runs/v3/ctp_atoms_s0.pt --hist-only runs/v3/ctp_none_s0.pt \
  --constrain --out results/v3/july_main.json --per-message results/v3/july_main.npz
```

The July transcripts have no word probabilities, so the new SBM reads them as unavailable. That is the case its training covers.
