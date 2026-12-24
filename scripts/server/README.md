# Round 1 on the training server

Single seed. Synthetic data only, on the corrected dataset `data/v3`. Every model is retrained.

The recorded July evaluation runs on the laptop afterwards (see the end).

## What the round tests

| Change | What it does | Trained here | Compared in |
|---|---|---|---|
| Dataset v3 | A message instructs only the motion that starts after it. The target is where that motion ends, and the onset is placed where the motion really begins. Each motion is segmented on its own, motions starting within 10 s form one combined message, heading, altitude and speed targets must be ones a controller could give (descents ending below 1,500 ft are the approach), speed-only changes are not instructed, and the motions filtered this way give uninstructed windows (no motion instruction for this aircraft) (`data/segmentation.py`, `data/windows_v2.py`). | every model | all results |
| Fix 1 | Word confidence enters as (κ·a, a, exact), with an availability flag a. Training hides κ for 30 % of messages, so "no confidence" is learned rather than read as confidence one. | `sbm_ho_avail`, fair baselines | `eval_main` vs `eval_noavail`, and `eval_noconf` vs `eval_noconf_noavail` |
| Fix 2 | Constrained decoding: a transmission for another aircraft has no motion, and an own-aircraft motion instruction has some. A switch at evaluation, not a trained parameter. | none | `eval_main` vs `eval_unconstrained` |
| Fix 3 | Fair transcript-conditioned baseline: the same messages (`jacktol_ho`), vocabulary, callsign features and confidence handling as the SBM. One is trained fresh and one starts from the SBM's text encoder. | `ctp_text_fair`, `ctp_text_fair_init` | `direct`, `direct_init` vs `composed` in `eval_main` |
| Fix 4 | Documented that the two statuses without a motion instruction are identical at the CTP interface. | none | none |
| Fix 5 | Cleanup: the primitive model's fields live in `PrimConfig`. Older checkpoints still load. | none | none |
| Recognizer mixture | Each synthetic message takes its transcription errors and word confidences from one of three benchmarked recognizers, drawn with equal probability: jacktol large-v3, jacktol medium and the US-ATC Whisper turbo. | every model | all results; per-recognizer robustness from the `recognizer` column of the messages |
| Ablation | The PCA flow against a sine basis with the same number of shapes and a mixture-density model, plus the flow with 32 Heun steps. | `ablation` stage | `eval_abl_*` |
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
MIX=jacktol,jacktol_medium_bench,us_atc_turbo_bench      # recognizer mixture, equal weights
uv run python -m atc_forecast.data.windows_v2 --adsb "data/adsb/adsb_*.parquet" --out data/v3
cp data/v2/word_conf.json data/v3/
uv run python -m atc_forecast.data.messages --data data/v3 --profile jacktol --mixture $MIX
uv run python -m atc_forecast.data.messages --data data/v3 --profile jacktol --mixture $MIX --tag _cs \
  --distractors concurrent --swap --real-phrasing 0.15 --vocab-extend data/v3/messages_jacktol/vocab.json
uv run python -m atc_forecast.data.messages --data data/v3 --profile jacktol --mixture $MIX --tag _ho \
  --distractors concurrent --swap --real-phrasing 0.15 --handoff 0.5 \
  --vocab-extend data/v3/messages_jacktol_cs/vocab.json
```

## Run

```bash
bash scripts/server/round1.sh                 # every stage in order
```

The six training stages are independent. On several GPUs, run them at once and then evaluate:

```bash
mkdir -p logs; i=0
for s in sbm sbm_noavail ctp hist text ablation; do
  CUDA_VISIBLE_DEVICES=$i bash scripts/server/round1.sh $s > logs/$s.log 2>&1 & i=$((i+1))
done; wait
bash scripts/server/round1.sh text_init
bash scripts/server/round1.sh eval
bash scripts/server/round1.sh delay
```

Each stage can be rerun on its own.
The `sampler` stage is not part of the full run: it compares samplers at matched cost on the trained models.

```bash
for E in 0 1 2; do EVAL_SEEDS=$E bash scripts/server/round1.sh sampler > logs/sampler_e$E.log 2>&1 & done; wait
```

Training writes `runs/v3/*.pt` with a `.log.jsonl` next to each.

Set `WANDB="--wandb --wandb-group round1"` to log to Weights & Biases.

## Training and evaluation seeds

Each model is trained once. The arXiv instruction-conditioned and ADS-B-only CTPs had stopped improving by 40k of 60k steps, so they keep 60k. The SBM and the transcript-conditioned CTP were still improving slowly when they stopped, so they now get 60k + 20k and 100k steps. Override with `SBM_CS_STEPS`, `SBM_HO_STEPS`, `CTP_STEPS` and `TEXT_STEPS`.

Training is single-seed by design. Every evaluation runs once per sampling seed (`EVAL_SEEDS`, default `0 1 2`). The test windows and messages stay the same. The seed changes the SBM's interpretation draws and the CTP's noise. Files are named `*_e<seed>`.

## Outputs (`results/v3/`)

| File | Contents |
|---|---|
| `eval_main_e<seed>.json`, `.npz` | New SBM with constrained decoding: ADS-B only, label, most probable, sampling, both fair baselines |
| `eval_unconstrained_e<seed>.*` | The same SBM without constrained decoding |
| `eval_noavail_e<seed>.*` | SBM without the availability flag |
| `eval_noconf_e<seed>.*` | New SBM and fair baselines with word confidence hidden |
| `eval_noconf_noavail_e<seed>.*` | SBM without the flag, word confidence hidden (read as one) |
| `eval_samp_{heun6,euler32,heun12}_e<seed>.*` | Sampler at matched cost: 11, 32 and 23 network calls, against 12 Euler steps in `eval_main` |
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
