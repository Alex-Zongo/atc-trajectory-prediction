#!/usr/bin/env bash
# Rerun every synthetic analysis on one round and rebuild the figures. No recorded (July) data is read.
#   bash scripts/synthetic/update_figures.sh            # round 4: runs/v3d, results/v3d
# Slow part: about an hour on the laptop (three sampling seeds). Finished files are kept,
# so an interrupted run continues where it stopped. The previous figure data is saved in figures/v3/data/previous.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RES=${RES:-results/v3d} RUNS=${RUNS:-runs/v3d} FIG=${FIG:-figures/v3/data} PI_TR=${PI_TR:-0.513}
export SBM_PT=${SBM_PT:-$RUNS/sbm_ho_avail_s0.pt} WORK=${WORK:-$RES/extra}
PY=${PY:-uv run python}
for f in $SBM_PT $RUNS/ctp_atoms_s0.pt $RUNS/ctp_none_s0.pt $RUNS/ctp_text_fair_init_s0.pt $RUNS/mdn_s0.pt \
         $RES/eval_{main,noconf,unconstrained,abl_sine,abl_mdn,abl_heun32}_e{0,1,2}.npz $RES/eval_samp_{heun6,heun12,euler32}_e{0,1,2}.npz; do
  [ -f "$f" ] || { echo "missing: $f"; MISSING=1; }
done
[ -z "${MISSING:-}" ] || { echo "copy the round back first"; exit 1; }
mkdir -p "$WORK" "$FIG/previous"
[ -f "$FIG/previous/.saved" ] || { cp "$FIG"/v4_*.csv "$FIG"/fig_{horizon,kin,prior}*_v3.csv "$FIG"/{prior,extra}_v3.json "$FIG/previous/"; touch "$FIG/previous/.saved"; }
echo "== tables, confidence, ablation, sampler"
$PY scripts/analyze_round1_v3.py --res "$RES" --fig "$WORK/analysis_fig" > "$WORK/analysis.log" 2>&1
$PY figures/v3/scripts/export_results_v4.py --res "$RES" --out "$FIG" | tee "$WORK/results_v4.txt"
if [ -z "${FAST:-}" ]; then
  one_seed() {
    local E=$1 K O
    for K in recipient share horizon; do
      [ -f "$WORK/$K.e$E.done" ] && continue
      case $K in recipient) O=diag;; share) O=prior;; horizon) O=extra;; esac
      echo "== $K, sampling seed $E"
      $PY scripts/synthetic/${K}_run.py "$WORK/${O}_e$E.npz" $E > "$WORK/$K.e$E.log" 2>&1 || { echo "FAILED: $WORK/$K.e$E.log"; return 1; }
      touch "$WORK/$K.e$E.done"
    done
  }
  one_seed 0                       # alone, because it includes the timing
  one_seed 1 & A=$!; one_seed 2 & B=$!
  wait $A; wait $B
fi
$PY scripts/synthetic/callsign_test.py > "$WORK/callsign.txt" 2>&1
$PY scripts/synthetic/recipient_analyze.py "$WORK/recipient.csv" > "$WORK/recipient.txt" 2>&1 & A=$!
$PY scripts/synthetic/share_analyze.py > "$WORK/share.txt" 2>&1 & B=$!
$PY scripts/synthetic/horizon_analyze.py > "$WORK/horizon.txt" 2>&1 & C=$!
wait $A; wait $B; wait $C
[ -n "${NOBUILD:-}" ] || bash figures/v3/build.sh fig_conf_v4 fig_ablation_v4 fig_sampler_v4 fig_horizon_v4 fig_kin_v4 fig_prior_v4
echo UPDATE_DONE
