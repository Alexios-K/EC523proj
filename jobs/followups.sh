#!/bin/bash
# Follow-up runs promised in the midway report (Table 2), all on the causal
# DCCRN-E of the midway study (train/dccrn_causal.py), same recipe as before:
#
#   dccrn_seed1               SI-SNR baseline, second seed        (seed variance)
#   dccrn_comp_c03_seed1      c = 0.3, lambda = 500, second seed  (seed variance)
#   dccrn_comp_c03_l250_seed0 c = 0.3, lambda = 250               (lambda sensitivity)
#   dccrn_comp_c03_l1000_seed0 c = 0.3, lambda = 1000             (lambda sensitivity)
#
# Each training job (about 2.5-3 GPU-hours on one L40S) is followed by its dev
# evaluation through the official enhance.py/evaluate.py chain, held on the
# training job. Run from the repository root:
#
#   bash jobs/followups.sh            # submit all four
#   bash jobs/followups.sh -n         # print the qsub commands only
#   ONLY=dccrn_seed1 bash jobs/followups.sh   # submit one run
#
# Resubmitting resumes a run from runs/<RUN>/last.pt. When all are done:
#
#   python train/compare.py dccrn=results/dccrn_seed0/dev_eval \
#       dccrn_s1=runs/dccrn_seed1/dev_eval \
#       comp_c03=results/dccrn_comp_c03_seed0/dev_eval \
#       comp_c03_s1=runs/dccrn_comp_c03_seed1/dev_eval \
#       comp_c03_l250=runs/dccrn_comp_c03_l250_seed0/dev_eval \
#       comp_c03_l1000=runs/dccrn_comp_c03_l1000_seed0/dev_eval \
#       --noisy-input results/noisy_input_dev_report.json --out runs/comparison_followups.md

set -euo pipefail
cd "$(dirname "$0")/.."
SOURCE=$PWD/train/dccrn_causal.py
[ -f "$SOURCE" ] || { echo "missing $SOURCE" >&2; exit 1; }
DRY=0; [ "${1:-}" = "-n" ] && DRY=1

# name  seed  train.py arguments
RUNS=(
  "dccrn_seed1                1  --loss sisnr"
  "dccrn_comp_c03_seed1       1  --loss sisnr+comp --comp-power 0.3 --comp-weight 500"
  "dccrn_comp_c03_l250_seed0  0  --loss sisnr+comp --comp-power 0.3 --comp-weight 250"
  "dccrn_comp_c03_l1000_seed0 0  --loss sisnr+comp --comp-power 0.3 --comp-weight 1000"
)

for spec in "${RUNS[@]}"; do
  read -r run seed args <<<"$spec"
  [ -n "${ONLY:-}" ] && [ "$run" != "$ONLY" ] && continue
  if [ -f "runs/$run/model.safetensors" ] && [ ! -f "runs/$run/last.pt" ]; then
    echo "skip $run: finished checkpoint without resume state" >&2; continue
  fi
  train=(qsub -terse -N "tr_$run" -v "RUN=$run,SEED=$seed" jobs/train.sh --source "$SOURCE" $args)
  if [ $DRY = 1 ]; then
    echo "${train[*]}"
    echo "qsub -hold_jid <train job> -N ev_$run -v RUN=$run,SOURCE=$SOURCE jobs/eval_dev.sh"
    continue
  fi
  jid=$("${train[@]}")
  ejid=$(qsub -terse -hold_jid "$jid" -N "ev_$run" -v "RUN=$run,SOURCE=$SOURCE" jobs/eval_dev.sh)
  echo "$run: train $jid, eval $ejid"
done
