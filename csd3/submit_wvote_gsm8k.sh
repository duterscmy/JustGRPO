#!/bin/bash
# Submit the confidence-weighted-voting GSM8K run (AR rollouts, t=0.6, dynamic
# sampling): the same command as the uniform-majority run except for the entry
# point.  train_gsm8k.rollout8.rank.py weights each rollout's vote by its mean
# confidence; train_gsm8k.rollout8.majority_vote.dynamic_sampling.py replaces
# that with one vote per rollout.
#
# 30 steps do not fit in the 36 h job limit (about 37 h), so the run is two
# chained jobs: the first stops after step 25, the second resumes from the
# step-25 state and stops after step 30.  Each gets an evaluation watcher.
#
# Usage: bash csd3/submit_wvote_gsm8k.sh
set -euo pipefail

P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1
cd "$P/dTTRL"

RUN=gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997
RUN_DIR=$P/runs/dttrl/$RUN
if [[ -e "$RUN_DIR" ]]; then
  echo "$RUN_DIR already exists; not submitting again." >&2
  exit 1
fi

export ENTRY=train_gsm8k.rollout8.rank.py
export RUN_NAME=$RUN
export EXTRA_ARGS="--scale_by_grad_accum --dynamic_sampling --dynamic_target_valid_groups 8 --dynamic_max_attempts_per_group 32"

job1=$(TOTAL_STEPS=25 sbatch --parsable -J dttrl-ar06-wv -t 34:00:00 csd3/sbatch_train_gsm8k.sh)
echo "training, steps 1-25:  job $job1"
job2=$(TOTAL_STEPS=30 sbatch --parsable -J dttrl-ar06-wv -t 12:00:00 --dependency=afterany:"$job1" csd3/sbatch_train_gsm8k.sh)
echo "training, steps 26-30: job $job2 (starts when $job1 ends)"

unset ENTRY RUN_NAME EXTRA_ARGS
watch1=$(sbatch --parsable -t 35:00:00 csd3/sbatch_watch_eval.sh "$RUN_DIR" "$job1" 256 32 0.0)
echo "evaluation watcher for $job1: job $watch1"
watch2=$(sbatch --parsable -t 12:00:00 --dependency=after:"$job2" csd3/sbatch_watch_eval.sh "$RUN_DIR" "$job2" 256 32 0.0)
echo "evaluation watcher for $job2: job $watch2"
