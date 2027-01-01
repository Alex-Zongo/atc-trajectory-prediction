#!/usr/bin/env bash
# Journal version: joint model (A) and hidden-label runs (B, C, D). See training/joint_v2.py.
#
#   bash scripts/server/joint.sh timing    # minutes; saves no model
#   bash scripts/server/joint.sh <stage>
# Stages (need):
#   b       SBM, labels of LABEL_FRAC of the aircraft                       -
#   scorer  mixture-density model trained on the same labelled aircraft     -
#   alpha   prints the best score exponent on labelled validation aircraft  b, scorer
#   c       b + trajectory scores (set ALPHA from the alpha stage)          scorer
#   d       b + one shared space, with callsign mismatches                  -
#   compare C and D against B on test aircraft with hidden labels           b, c, d
#   a       two branches, shared history encoder, every label               -
#   eval_a  the paper's evaluation for A                                    a
# Runs at one LABEL_FRAC share a suffix, so several fractions can live side by side.
# Interrupted runs continue where they stopped: run the same stage again.
set -euo pipefail
DATA=${DATA:-data/v3}; RUNS=${RUNS:-runs/v4}; RES=${RES:-results/v4}
LABEL_FRAC=${LABEL_FRAC:-0.1}; ALPHA=${ALPHA:-0.1}
STEPS=${STEPS:-60000}; FT_STEPS=${FT_STEPS:-20000}; SCORER_STEPS=${SCORER_STEPS:-60000}
EVAL_EVERY=${EVAL_EVERY:-5000}; EVAL_SEEDS=${EVAL_SEEDS:-"0 1 2"}; EVAL_N=${EVAL_N:-5000}
WANDB=${WANDB:-}; EXTRA=${EXTRA:-}; PY=${PY:-uv run python}
STAGE=${1:?stage: timing b scorer alpha c d compare a eval_a}
# Hidden-label runs: with few labels the SBM overfits within 5,000 to 10,000 steps, so they are short,
# checked often, and the extra losses start before the first check.
HL_STEPS=${HL_STEPS:-20000}; HL_EVERY=${HL_EVERY:-1000}; HL_START=${HL_START:-500}; SEED=${SEED:-0}
F=f$LABEL_FRAC; SCORER=$RUNS/mdn_$F.pt
T=${F}_short_s$SEED                                       # suffix of b, c and d
mkdir -p "$RUNS" "$RES"
run() { echo "+ $*"; "$@"; }
J="$PY -m atc_forecast.training.joint_v2 --data $DATA --eval-every $EVAL_EVERY --resume $EXTRA $WANDB"
SBM="$J --branches sbm --label-frac $LABEL_FRAC --steps $HL_STEPS --eval-every $HL_EVERY --extra-start $HL_START --seed $SEED"

case $STAGE in
timing)
  N=${N:-100}; OLD=${OLD_SCORER:-runs/v3d/mdn_s0.pt}     # any mixture model will do for timing
  run $J --branches both --time-test $N --steps $STEPS --out $RUNS/A
  run $SBM --time-test $N --out $RUNS/B
  run $SBM --time-test $N --score-weight 1 --scorer $OLD --allow-leaky-scorer --out $RUNS/C
  run $SBM --time-test $N --align-weight 1 --extra-batch 704 --out $RUNS/D ;;
b)      run $SBM --out $RUNS/sbm_b_$T ;;
scorer) run $PY -m atc_forecast.training.traj_v2 --data $DATA --model mdn --n-comp 8 --condition atoms \
          --label-frac $LABEL_FRAC --steps $SCORER_STEPS --out $SCORER $WANDB ;;
alpha)  run $SBM --scorer $SCORER --pick-alpha $RUNS/sbm_b_${T}_sbm.pt --out $RUNS/alpha ;;
c)      run $SBM --score-weight 1 --scorer $SCORER --score-alpha $ALPHA --out $RUNS/sbm_c_$T ;;
d)      # about 37 % of the transcripts have a fully heard callsign: 704 leave about 260 pairs
        run $SBM --align-weight 1 --extra-batch 704 --out $RUNS/sbm_d_$T ;;
compare)
  run $PY scripts/server/compare_sbm.py --data $DATA --label-frac $LABEL_FRAC \
      --ref $RUNS/sbm_b_${T}_sbm.pt --sbm C=$RUNS/sbm_c_${T}_sbm.pt D=$RUNS/sbm_d_${T}_sbm.pt \
      --out $RES/compare_$T.json ;;
a)      # the two stages of the published SBM: jacktol_cs, then jacktol_ho at a lower rate
  [[ -f $RUNS/joint_a1_ctp.pt ]] || run $J --branches both --profile jacktol_cs --steps $STEPS --out $RUNS/joint_a1
  run $J --branches both --init-sbm $RUNS/joint_a1_sbm.pt --init-ctp $RUNS/joint_a1_ctp.pt \
      --steps $FT_STEPS --lr 1e-4 --warmup 500 --out $RUNS/joint_a ;;
eval_a)
  for E in $EVAL_SEEDS; do
    run $PY -m atc_forecast.evaluation.compose_v2 --data $DATA --profile jacktol --split test --n $EVAL_N \
        --k 12 --s 6 --beam 16 --nfe 12 --seed $E --sbm $RUNS/joint_a_sbm.pt --ctp $RUNS/joint_a_ctp.pt \
        --constrain --only oracle composed mode --out $RES/eval_a_e$E.json --per-message $RES/eval_a_e$E.npz
  done ;;
*) echo "unknown stage $STAGE"; exit 1 ;;
esac
echo "stage '$STAGE' done"
