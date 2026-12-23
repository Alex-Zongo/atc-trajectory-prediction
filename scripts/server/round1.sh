#!/usr/bin/env bash
# Round 1 of the journal revision: single seed, synthetic data only.
#
#   fix 1  word confidence with an availability flag (SBM and transcript-conditioned CTP)
#   fix 2  constrained decoding (evaluation switch, no training)
#   fix 3  a fair transcript-conditioned baseline: same messages, vocabulary, callsign features
#          and confidence handling as the SBM, trained fresh and initialized from the SBM
#   fix 4  documentation only
#   fix 9  response-delay analysis on the new per-message results
#
# Reused unchanged from the arXiv runs (copy them into runs/v2/):
#   ctp_basis_atoms_zfix_s0.pt   CTP conditioned on instruction representations
#   ctp_basis_none_s0.pt         ADS-B only
#   sbm_jacktol_ho_s0.pt         arXiv SBM, the "without availability flag" comparison
#
# Usage, from the repository root:
#   bash scripts/server/round1.sh            # every stage
#   bash scripts/server/round1.sh sbm        # one stage: sbm | text | text_init | eval | delay
# Stages sbm and text are independent and can run at the same time on two GPUs:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/server/round1.sh sbm &
#   CUDA_VISIBLE_DEVICES=1 bash scripts/server/round1.sh text &
# text_init and eval need the new SBM.
#
# Set WANDB="--wandb --wandb-group round1" to log to Weights & Biases.
set -euo pipefail

DATA=${DATA:-data/v2}
RUNS=${RUNS:-runs/v3}
RES=${RES:-results/v3}
OLD=${OLD:-runs/v2}
SEED=${SEED:-0}
P_NO_CONF=${P_NO_CONF:-0.3}          # share of training messages shown without word confidence
EVAL_PROFILE=${EVAL_PROFILE:-jacktol} # test messages of the arXiv evaluation
WANDB=${WANDB:-}
PY=${PY:-uv run python}
STAGE=${1:-all}

mkdir -p "$RUNS" "$RES"
SBM_CS=$RUNS/sbm_cs_avail_s$SEED.pt
SBM=$RUNS/sbm_ho_avail_s$SEED.pt
TEXT=$RUNS/ctp_text_fair_s$SEED.pt
TEXT_INIT=$RUNS/ctp_text_fair_init_s$SEED.pt
CTP=$OLD/ctp_basis_atoms_zfix_s0.pt
HIST=$OLD/ctp_basis_none_s0.pt
SBM_OLD=$OLD/sbm_jacktol_ho_s0.pt

run() { echo "+ $*"; "$@"; }
want() { [[ $STAGE == all || $STAGE == "$1" ]]; }

# ---------------------------------------------------------------- SBM, as the arXiv chain:
# 40k steps on jacktol_cs from scratch, then 10k steps on jacktol_ho at a lower rate.
if want sbm; then
  run $PY -m atc_forecast.training.sbm_v2 --data $DATA --profile jacktol_cs --out $SBM_CS \
      --factorization anyorder --cs-match --conf-avail --p-no-conf $P_NO_CONF \
      --steps 40000 --batch 512 --lr 3e-4 --warmup 1000 --eval-every 4000 --seed $SEED $WANDB
  run $PY -m atc_forecast.training.sbm_v2 --data $DATA --profile jacktol_ho --out $SBM \
      --factorization anyorder --cs-match --conf-avail --p-no-conf $P_NO_CONF --init $SBM_CS \
      --steps 10000 --batch 512 --lr 1e-4 --warmup 500 --eval-every 2000 --seed $SEED $WANDB
fi

# ------------------------------------------- fair transcript-conditioned CTP (direct baseline)
# Same messages (jacktol_ho, so the same vocabulary), callsign features and confidence handling
# as the SBM, and the CTP's own schedule (60k steps).
TEXT_ARGS="--data $DATA --model ctp --output basis --condition text --profile jacktol_ho
           --cs-match --conf-avail --p-no-conf $P_NO_CONF --steps 60000 --batch 256 --lr 3e-4
           --warmup 1000 --seed $SEED"
if want text; then
  run $PY -m atc_forecast.training.traj_v2 $TEXT_ARGS --out $TEXT $WANDB
fi
# The same, with its text encoder initialized from the new SBM's: the "same text encoder" test.
if want text_init; then
  run $PY -m atc_forecast.training.traj_v2 $TEXT_ARGS --init-sbm $SBM --out $TEXT_INIT $WANDB
fi

# ---------------------------------------------------------------- evaluation (test split)
# 5,000 test windows, K = 12, S = 6, beam 16, 12 Euler steps: the arXiv protocol.
EVAL="--data $DATA --profile $EVAL_PROFILE --split test --n 5000 --k 12 --s 6 --beam 16 --nfe 12"
if want eval; then
  # main: new SBM, constrained decoding, every predictor
  run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --sbm $SBM --ctp $CTP --hist-only $HIST \
      --direct $TEXT --direct-init $TEXT_INIT --constrain \
      --out $RES/eval_main.json --per-message $RES/eval_main.npz $WANDB
  # constrained decoding off (fix 2)
  run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --sbm $SBM --ctp $CTP --only composed mode \
      --out $RES/eval_unconstrained.json --per-message $RES/eval_unconstrained.npz $WANDB
  # without word confidence, as recorded speech without recognizer probabilities (fix 1):
  # new SBM and fair baselines, then the arXiv SBM, which reads missing confidence as one
  run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --sbm $SBM --ctp $CTP \
      --direct $TEXT --direct-init $TEXT_INIT --constrain --no-conf \
      --only composed mode direct direct_init \
      --out $RES/eval_noconf.json --per-message $RES/eval_noconf.npz $WANDB
  run $PY -m atc_forecast.evaluation.compose_v2 $EVAL --sbm $SBM_OLD --ctp $CTP --constrain \
      --no-conf --only composed mode \
      --out $RES/eval_noconf_oldsbm.json --per-message $RES/eval_noconf_oldsbm.npz $WANDB
fi

# ---------------------------------------------------------------- response delay (fix 9)
if want delay; then
  run $PY scripts/analyze_delay_v3.py --pm $RES/eval_main.npz --windows $DATA/windows.parquet \
      --out $RES/delay.json --csv $RES/delay_bins.csv
  # sample onsets against the true delay, given the true instruction
  run $PY scripts/analyze_onset_v3.py --data $DATA --ctp $CTP --out $RES/onset.json
fi

echo "round 1 stage '$STAGE' done; results in $RES"
