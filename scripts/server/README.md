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

## Round 2: background windows, trajectory models retrained

On the recorded July data, the round-1 trajectory models were worse than the arXiv ones, the ADS-B-only model included.
The cause was the window placement: almost every training window sat 2-12 s before a motion started, so the models learned that a motion is usually about to begin.
Dataset v3 now adds background windows, with t0 uniform in time along each flight (`data/windows_v2.py`).
Messages that are not this aircraft's motion instruction (another aircraft's instruction, a handoff, "radar contact") sit on background windows only, and so does the trajectory model's "no motion instruction" condition.
The ADS-B-only model trains on background windows alone.
The round-1 dataset is kept as `data/v3_r1`, because the round-1 SBMs were trained on it.
The new messages reuse its vocabularies, so those SBMs read them unchanged and are not retrained.

Send the rebuilt data. On the server, keep the round-1 data first:

```bash
cd ~/atc-trajectory-prediction && git pull && mv data/v3 data/v3_r1
```

Then from the laptop:

```bash
rsync -avhzP data/v3/ user@server:atc-trajectory-prediction/data/v3/
```

Train in three lanes on one GPU, then evaluate (round-1 SBMs from `runs/v3`, new models in `runs/v3b`):

```bash
export SBM_RUNS=runs/v3 RUNS=runs/v3b RES=results/v3b
R="bash scripts/server/round1.sh"; mkdir -p logs/r2
( $R text )                                           > logs/r2/laneA.log 2>&1 &
( $R text_init )                                      > logs/r2/laneB.log 2>&1 &
( $R ctp && $R hist && $R hist_all && $R ablation )   > logs/r2/laneC.log 2>&1 &
wait
for E in 0 1 2; do EVAL_SEEDS=$E $R eval > logs/r2/eval_e$E.log 2>&1 & done; wait
$R delay > logs/r2/delay.log 2>&1
for E in 0 1 2; do EVAL_SEEDS=$E $R sampler > logs/r2/sampler_e$E.log 2>&1 & done; wait
```

Expected time on the RTX 5000: about 6 h of training (the two transcript-conditioned lanes are the longest), 1-2 h of evaluation and 1-2 h for the sampler comparison.
Copy `runs/v3b/` and `results/v3b/` back afterwards.

## Round 3: instructions heard during the motion

On synthetic data, the round-2 trajectory model handled turns badly when the instruction came while the aircraft was already turning.
In dataset v2 that was 41 % of turn windows (the loose onset detection placed t0 after the turn had started), and in round 2 only 6 %, because t0 always sat 2-12 s before a cleanly detected onset.
On the v2 test set, the round-2 model scored 3,951 m on those windows against 1,994 m for the arXiv model.
Real transmissions often arrive during the motion: a pilot readback, a heading repeated or amended during the turn, and a few seconds of timing error between the transcript and ADS-B.
Dataset v3 now draws the delay of instructed maneuvers from U(-8, 12) s instead of U(2, 12) s (`--delay-lo`, `data/windows_v2.py`): a negative delay puts t0 up to 8 s after the motion has started.
Uninstructed motions keep U(2, 12) s, and background windows are built as in round 2.
The round-2 data is kept as `data/v3_r2`.

Retrained: the instructed trajectory model, both transcript-conditioned baselines and the sine and mixture-density ablations.
Not retrained: the SBMs (round 1, `runs/v3`), which read the same vocabularies, and the ADS-B-only models (round 2, `runs/v3b`), which train on background windows only.

On the server, keep the round-2 data and copy the ADS-B-only models into the round-3 folder:

```bash
cd ~/atc-trajectory-prediction && git pull && mv data/v3 data/v3_r2
mkdir -p runs/v3c && cp runs/v3b/ctp_none_s0.pt runs/v3b/ctp_none_all_s0.pt runs/v3c/
```

Then from the laptop:

```bash
rsync -avhzP data/v3/ user@server:atc-trajectory-prediction/data/v3/
```

Train in three lanes, then evaluate:

```bash
export SBM_RUNS=runs/v3 RUNS=runs/v3c RES=results/v3c
R="bash scripts/server/round1.sh"; mkdir -p logs/r3
( $R text )                   > logs/r3/laneA.log 2>&1 &
( $R text_init )              > logs/r3/laneB.log 2>&1 &
( $R ctp && $R ablation )     > logs/r3/laneC.log 2>&1 &
wait
for E in 0 1 2; do EVAL_SEEDS=$E $R eval > logs/r3/eval_e$E.log 2>&1 & done; wait
$R delay > logs/r3/delay.log 2>&1
```

Do not run `hist` or `hist_all`: they would retrain the ADS-B-only models copied above.
The sampler comparison is not repeated (round 2 settled it: Euler 12 is kept).
Expected time: about 6.5 h of training, set by the transcript-conditioned lane, and 1-2 h of evaluation.
Copy `runs/v3c/`, `results/v3c/` and `logs/r3/` back afterwards.

## Round 4: SBMs retrained on the final dataset, sampler at matched cost

The round-1 SBMs were trained before background windows and the wider delay range were added.
Round 4 retrains both SBMs (with and without the availability flag) on the final `data/v3`, and the transcript-conditioned CTP initialized from the SBM's text encoder, which depends on it.
It then repeats every evaluation and runs the sampler comparison on the round-3 trajectory models.
No data is rebuilt: `data/v3` on the server is the round-3 data, and its SBM messages (`messages_jacktol_cs`, `messages_jacktol_ho`) use the round-1 vocabulary.

Not retrained, copied from round 3: the instruction-conditioned CTP, both ADS-B-only models, the fresh transcript-conditioned CTP, and the sine and mixture-density ablations.

On the server, check that the data matches the laptop (from the laptop, this should list no files), then set up the round-4 folder:

```bash
rsync -avhzn --delete data/v3/ user@server:atc-trajectory-prediction/data/v3/
```

```bash
cd ~/atc-trajectory-prediction && git pull
mkdir -p runs/v3d logs/r4
cp runs/v3c/ctp_atoms_s0.pt runs/v3c/ctp_none_s0.pt runs/v3c/ctp_none_all_s0.pt \
   runs/v3c/ctp_text_fair_s0.pt runs/v3c/ctp_sine_s0.pt runs/v3c/mdn_s0.pt runs/v3d/
```

Train in two lanes, then evaluate, then compare samplers:

```bash
export SBM_RUNS=runs/v3d RUNS=runs/v3d RES=results/v3d
R="bash scripts/server/round1.sh"
( $R sbm && $R text_init )    > logs/r4/laneA.log 2>&1 &
( $R sbm_noavail )            > logs/r4/laneB.log 2>&1 &
wait
for E in 0 1 2; do EVAL_SEEDS=$E $R eval    > logs/r4/eval_e$E.log 2>&1 & done; wait
$R delay > logs/r4/delay.log 2>&1
for E in 0 1 2; do EVAL_SEEDS=$E $R sampler > logs/r4/sampler_e$E.log 2>&1 & done; wait
```

Do not run `ctp`, `hist`, `hist_all`, `text` or `ablation`: they would retrain the models copied above.
Expected time: about 7 h for the two SBMs, then about 5 h for the transcript-conditioned CTP initialized from the SBM, then 4-5 h of evaluation and about 3-4 h for the sampler comparison, roughly 20 h in all.
Check progress with `tail -n 2 logs/r4/*.log`.
Copy `runs/v3d/`, `results/v3d/` and `logs/r4/` back afterwards.

The sampler stage compares, at matched cost, 6 Heun steps (11 network calls), 32 Euler steps and 12 Heun steps (23 calls) against 12 Euler steps from `eval`; 32 Heun steps (63 calls) is already in `eval`.

## Journal version: joint model and hidden-label runs

Code: `src/atc_forecast/training/joint_v2.py`, stages in `scripts/server/joint.sh`. No new data: it uses the final `data/v3`, and the timing test uses `runs/v3d/mdn_s0.pt`.

| Run | What is trained | Labels |
|---|---|---|
| A | SBM and CTP with one shared history encoder | all |
| B | SBM alone | `LABEL_FRAC` of the aircraft |
| C | B + trajectory scores on the transcripts without labels | same as B |
| D | B + one shared space for transcripts and trajectories | same as B |

The timing test comes first, with nothing else running on the GPU:

```bash
mkdir -p logs/joint
bash scripts/server/joint.sh timing 2>&1 | tee logs/joint/timing.log | grep TIMING
```

The first B runs (60,000 steps, checked every 5,000) showed two things. B loses accuracy with labels of 10 % of the aircraft, and far too much with 1 %, so the runs use 10 %. With so few labels the SBM also starts to overfit after about 5,000 steps, and the checkpoint kept for D dated from before its matching loss had started. B, C and D therefore run for 20,000 steps with a check every 1,000, and the extra losses start at step 500 (`HL_STEPS`, `HL_EVERY`, `HL_START`). The code refuses an extra loss that starts after the first check.

```bash
J="bash scripts/server/joint.sh"; export LABEL_FRAC=0.1 ALPHA=0.1
( $J b && $J d ) > logs/joint/bd_short.log 2>&1 &
$J c > logs/joint/c_short.log 2>&1 &
wait; $J compare
```

`scorer` and `alpha` come before `c` when `LABEL_FRAC` changes. `SEED` sets the training seed and is part of the file names. Run A is independent: `a`, then `eval_a`.

The scorer of run C is trained on the labelled aircraft only. A scorer trained on every label would reveal the hidden ones, and the code refuses it.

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
