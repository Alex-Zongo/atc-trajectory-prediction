#!/usr/bin/env bash
# Round 1 of the journal revision: single seed, synthetic data, corrected dataset (data/v3).
#
#   dataset v3  a message instructs only the motion that starts after it, with that motion's
#               own target, and the onset is placed where the motion really begins
#               (data/windows_v2.py). Every model is retrained on it.
#   fix 1  word confidence with an availability flag (SBM and transcript-conditioned CTP)
#   fix 2  constrained decoding (evaluation switch, no training)
#   fix 3  a fair transcript-conditioned baseline: same messages, vocabulary, callsign features
#          and confidence handling as the SBM, trained fresh and initialized from the SBM
#   fix 9  response delay: scores by delay, and sample onsets against the true delay
#
# Usage, from the repository root:
#   bash scripts/server/round1.sh            # every stage, in order
#   bash scripts/server/round1.sh <stage>    # one stage
# Stages and what they need:
#   sbm          new SBM (60k + 20k steps)                 -
#   sbm_noavail  the same SBM without the availability flag -
#   ctp          instruction-conditioned CTP (60k)         -
#   hist         ADS-B only CTP (60k)                      -
#   text         fair transcript-conditioned CTP (100k)    -
#   text_init    the same, text encoder from the new SBM   sbm
#   ablation     sine-basis flow and mixture-density model   -
#   eval         every comparison, per sampling seed       all of the above
#   delay        delay analyses                            eval
#   hist_all     ADS-B only on every window, a check on hist (not part of 'all')  -
#   sampler      sampler at matched cost: Heun 6 (11 network calls), Euler 32,
#                Heun 12 (23 calls), against Euler 12 from eval   ctp, sbm, eval
#                not part of 'all'; run it on its own:  bash scripts/server/round1.sh sampler
# The first five are independent: on several GPUs run them at once, e.g.
#   mkdir -p logs; i=0
#   for s in sbm sbm_noavail ctp hist text ablation; do
#     CUDA_VISIBLE_DEVICES=$((i++ % NGPU)) bash scripts/server/round1.sh $s > logs/$s.log 2>&1 &
#   done; wait
#   bash scripts/server/round1.sh text_init; bash scripts/server/round1.sh eval; bash scripts/server/round1.sh delay
# Smoke test (a few minutes, separate folders):
#   RUNS=runs/smoke RES=results/smoke SBM_CS_STEPS=200 SBM_HO_STEPS=100 CTP_STEPS=200 \
#   TEXT_STEPS=200 EVAL_N=200 EVAL_SEEDS=0 bash scripts/server/round1.sh
#
# Training is single-seed: seeds matter for a new training algorithm, not for this paper.
# Evaluation repeats over sampling seeds (EVAL_SEEDS) and is paired with a bootstrap over
# test messages for intervals.
#
# Set WANDB="--wandb --wandb-group round1" to log to Weights & Biases.
#
# Later rounds reuse this script with other folders (SBM_RUNS, RUNS, RES); see README.
# Round 4 (SBMs retrained on the final data/v3, then eval, delay, sampler):
#   SBM_RUNS=runs/v3d RUNS=runs/v3d RES=results/v3d, stages sbm, sbm_noavail, text_init, eval,
#   delay, sampler, with the round-3 trajectory models copied into runs/v3d.
set -euo pipefail

DATA=${DATA:-data/v3}
RUNS=${RUNS:-runs/v3}
RES=${RES:-results/v3}
SEED=${SEED:-0}                       # one training run per model
EVAL_SEEDS=${EVAL_SEEDS:-"0 1 2"}     # evaluation repeated with these sampling seeds
# Training steps. The arXiv runs had converged for the instruction-conditioned and ADS-B-only
# CTPs by 40k of 60k steps; the SBM stages and the transcript-conditioned CTP were still
# improving slowly at the end, so they get more.
SBM_CS_STEPS=${SBM_CS_STEPS:-60000}; SBM_HO_STEPS=${SBM_HO_STEPS:-20000}
CTP_STEPS=${CTP_STEPS:-60000};       TEXT_STEPS=${TEXT_STEPS:-100000}
P_NO_CONF=${P_NO_CONF:-0.3}          # share of training messages shown without word confidence
EVAL_PROFILE=${EVAL_PROFILE:-jacktol} # test messages, as in the arXiv evaluation
WANDB=${WANDB:-}
PY=${PY:-uv run python}
STAGE=${1:-all}

mkdir -p "$RUNS" "$RES"
S=$SEED
# SBM_RUNS: where the SBMs live. Round 2 retrains the trajectory models only and reads the
# round-1 SBMs: SBM_RUNS=runs/v3 RUNS=runs/v3b RES=results/v3b (see README, "Round 2").
SBM_RUNS=${SBM_RUNS:-$RUNS}
SBM_CS=$SBM_RUNS/sbm_cs_avail_s$S.pt;   SBM=$SBM_RUNS/sbm_ho_avail_s$S.pt
SBM0_CS=$SBM_RUNS/sbm_cs_noavail_s$S.pt; SBM0=$SBM_RUNS/sbm_ho_noavail_s$S.pt
CTP=$RUNS/ctp_atoms_s$S.pt;             HIST=$RUNS/ctp_none_s$S.pt
TEXT=$RUNS/ctp_text_fair_s$S.pt;        TEXT_INIT=$RUNS/ctp_text_fair_init_s$S.pt

run() { echo "+ $*"; "$@"; }
want() { [[ $STAGE == all || $STAGE == "$1" ]]; }

# ---------------------------------------------------------------- SBM, as the arXiv chain:
# jacktol_cs from scratch, then jacktol_ho at a lower rate (steps above).
sbm_chain() {   # out_cs out_ho extra-args...
  local cs=$1 ho=$2; shift 2
  run $PY -m atc_forecast.training.sbm_v2 --data $DATA --profile jacktol_cs --out $cs \
      --factorization anyorder --cs-match "$@" \
      --steps $SBM_CS_STEPS --batch 512 --lr 3e-4 --warmup 1000 --eval-every 4000 --seed $S $WANDB
  run $PY -m atc_forecast.training.sbm_v2 --data $DATA --profile jacktol_ho --out $ho \
      --factorization anyorder --cs-match "$@" --init $cs \
      --steps $SBM_HO_STEPS --batch 512 --lr 1e-4 --warmup 500 --eval-every 2000 --seed $S $WANDB
}
want sbm && sbm_chain $SBM_CS $SBM --conf-avail --p-no-conf $P_NO_CONF
want sbm_noavail && sbm_chain $SBM0_CS $SBM0

# ---------------------------------------------------------------- CTPs (arXiv settings)
CTP_ARGS="--data $DATA --model ctp --output basis --basis pca --time-sampling logit_normal
          --batch 256 --lr 3e-4 --warmup 1000 --ema 0.999 --seed $S"
want ctp && run $PY -m atc_forecast.training.traj_v2 $CTP_ARGS --steps $CTP_STEPS --condition atoms \
    --p-null 0.2 --p-maintain 0.2 --out $CTP $WANDB
# ADS-B only. With background windows in the data it trains on them alone (HIST_KINDS): an
# ADS-B-only prediction is made at an arbitrary time, not just before a motion starts.
# hist_all: the same model on every window, as a check.
HIST_KINDS=${HIST_KINDS:-background}
HK=""; if [[ -n $HIST_KINDS ]] && $PY -c "import pandas as pd,sys; sys.exit(0 if '$HIST_KINDS' in set(pd.read_parquet('$DATA/windows.parquet',columns=['kind']).kind) else 1)" 2>/dev/null; then
  HK="--train-kinds $HIST_KINDS"
fi
want hist && run $PY -m atc_forecast.training.traj_v2 $CTP_ARGS --steps $CTP_STEPS --condition none \
    $HK --out $HIST $WANDB
[[ $STAGE == hist_all ]] && run $PY -m atc_forecast.training.traj_v2 $CTP_ARGS --steps $CTP_STEPS \
    --condition none --out $RUNS/ctp_none_all_s$S.pt $WANDB
# fair transcript-conditioned CTP: same messages (jacktol_ho, same vocabulary), callsign
# features and confidence handling as the SBM
TEXT_ARGS="$CTP_ARGS --steps $TEXT_STEPS --condition text --profile jacktol_ho --cs-match --conf-avail
           --p-no-conf $P_NO_CONF"
want text && run $PY -m atc_forecast.training.traj_v2 $TEXT_ARGS --out $TEXT $WANDB
want text_init && run $PY -m atc_forecast.training.traj_v2 $TEXT_ARGS --init-sbm $SBM \
    --out $TEXT_INIT $WANDB

# ---------------------------------------------------------------- ablation: trajectory model
# The PCA flow ($CTP) against a sine basis with the same number of shapes per axis and a
# mixture-density model on the same coefficients (same conditioning and training settings).
# The sampler comparison (32 Heun steps) needs no training and runs in the eval stage.
if want ablation; then
  run $PY -m atc_forecast.training.traj_v2 $CTP_ARGS --steps $CTP_STEPS --condition atoms \
      --basis sine --p-null 0.2 --p-maintain 0.2 --out $RUNS/ctp_sine_s$S.pt $WANDB
  run $PY -m atc_forecast.training.traj_v2 $CTP_ARGS --steps $CTP_STEPS --condition atoms \
      --model mdn --n-comp 8 --p-null 0.2 --p-maintain 0.2 --out $RUNS/mdn_s$S.pt $WANDB
fi

# ---------------------------------------------------------------- evaluation (test split)
# 5,000 test windows, K = 12, S = 6, beam 16, 12 Euler steps: the arXiv protocol.
EVAL_N=${EVAL_N:-5000}               # test windows per evaluation (smaller for a smoke test)
EVAL="--data $DATA --profile $EVAL_PROFILE --split test --n $EVAL_N --k 12 --s 6 --beam 16 --nfe 12"
if want eval; then
  for E in $EVAL_SEEDS; do
    # main: new SBM, constrained decoding, every predictor
    run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --seed $E --sbm $SBM --ctp $CTP \
        --hist-only $HIST --direct $TEXT --direct-init $TEXT_INIT --constrain \
        --out $RES/eval_main_e$E.json --per-message $RES/eval_main_e$E.npz $WANDB
    # ADS-B only trained on every window, if trained (stage hist_all)
    if [[ -f $RUNS/ctp_none_all_s$S.pt ]]; then
      run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --seed $E --sbm $SBM --ctp $CTP \
          --hist-only $RUNS/ctp_none_all_s$S.pt --only hist_only \
          --out $RES/eval_histall_e$E.json --per-message $RES/eval_histall_e$E.npz $WANDB
    fi
    # constrained decoding off (fix 2)
    run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --seed $E --sbm $SBM --ctp $CTP \
        --only composed mode \
        --out $RES/eval_unconstrained_e$E.json --per-message $RES/eval_unconstrained_e$E.npz $WANDB
    # SBM without the availability flag, with confidences (fix 1)
    run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --seed $E --sbm $SBM0 --ctp $CTP \
        --constrain --only composed mode \
        --out $RES/eval_noavail_e$E.json --per-message $RES/eval_noavail_e$E.npz $WANDB
    # without word confidence, as on recorded speech
    run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --seed $E --sbm $SBM --ctp $CTP \
        --direct $TEXT --direct-init $TEXT_INIT --constrain --no-conf \
        --only composed mode direct direct_init \
        --out $RES/eval_noconf_e$E.json --per-message $RES/eval_noconf_e$E.npz $WANDB
    run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --seed $E --sbm $SBM0 --ctp $CTP \
        --constrain --no-conf --only composed mode \
        --out $RES/eval_noconf_noavail_e$E.json --per-message $RES/eval_noconf_noavail_e$E.npz $WANDB
  done
  # trajectory-model ablation, per sampling seed: semantic label and SBM sampling
  if [[ -f $RUNS/mdn_s$S.pt ]]; then
    for E in $EVAL_SEEDS; do
      run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --seed $E --sbm $SBM \
          --ctp $RUNS/ctp_sine_s$S.pt --constrain --only oracle composed mode \
          --out $RES/eval_abl_sine_e$E.json --per-message $RES/eval_abl_sine_e$E.npz $WANDB
      run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --seed $E --sbm $SBM \
          --mdn $RUNS/mdn_s$S.pt --constrain --only mdn_oracle mdn_composed \
          --out $RES/eval_abl_mdn_e$E.json --per-message $RES/eval_abl_mdn_e$E.npz $WANDB
    done
  fi
  # sampler: the same PCA flow with 32 Heun steps
  for E in $EVAL_SEEDS; do
    run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --seed $E --sbm $SBM --ctp $CTP \
        --constrain --method heun --nfe 32 --only oracle composed mode \
        --out $RES/eval_abl_heun32_e$E.json --per-message $RES/eval_abl_heun32_e$E.npz $WANDB
  done
fi

# ---------------------------------------------------------------- response delay (fix 9)
if want delay; then
  # every sampling seed that has been evaluated, averaged per message
  run $PY scripts/analyze_delay_v3.py --pm $RES/eval_main_e*.npz --windows $DATA/windows.parquet \
      --out $RES/delay.json --csv $RES/delay_bins.csv
  run $PY scripts/analyze_onset_v3.py --data $DATA --ctp $CTP --seeds 0 1 2 --out $RES/onset.json
fi

# ---------------------------------------------------------------- sampler at matched cost
# Heun calls the network twice per step except the last: heun N costs 2N-1 calls, euler N costs N.
# Euler 12 (12 calls) is eval_main. Not part of 'all'.
if [[ $STAGE == sampler ]]; then
  for E in $EVAL_SEEDS; do
    for M in "heun 6" "euler 32" "heun 12"; do
      set -- $M
      run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --seed $E --sbm $SBM --ctp $CTP \
          --constrain --method $1 --nfe $2 --only oracle composed mode \
          --out $RES/eval_samp_$1$2_e$E.json --per-message $RES/eval_samp_$1$2_e$E.npz $WANDB
    done
  done
fi

echo "stage '$STAGE' done; results in $RES"
