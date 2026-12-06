#!/bin/bash
#SBATCH -J dttrl-watch-eval
#SBATCH -A airr-p130-cpu
#SBATCH -p desktop9
#SBATCH -c 1
#SBATCH -t 36:00:00
#SBATCH -o /rds/project/rds-ANp1r5rmWwQ/rc-cao1/logs/%x-%j.out
#
# Evaluate checkpoints while training is still running.
#
# Usage: [TASK=gsm8k|math500] [EVAL_GPUS=4] sbatch csd3/sbatch_watch_eval.sh <run_dir> <train_job_id> [gen_length=256] [block=32] [temperature=0.0]
#
# This CPU-only job holds no GPU.  It polls the training log and submits one
# GPU evaluation job (csd3/sbatch_eval_gsm8k.sh) for every checkpoint the
# trainer reports as fully written ("Saved checkpoint to ...").  It exits once
# the training job has left the queue and every checkpoint has been submitted.
# Re-running it is safe: finished evaluations are skipped by the eval script.
set -uo pipefail

P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1
REPO=${REPO:-$P/dTTRL}
cd "$REPO"

run_dir=$(realpath "${1:?run directory}")
train_job=${2:?training job id}
length=${3:-256}
block=${4:-32}
temperature=${5:-0.0}
EVAL_GPUS=${EVAL_GPUS:-4}
POLL=${POLL:-120}
train_log="$run_dir.log"
name=$(basename "$run_dir")

declare -A submitted

# A job whose time limit crosses the start of the shutdown reservation never
# starts.  Close to the shutdown, give the evaluation only the time that is left.
SHUTDOWN_UTC=${SHUTDOWN_UTC:-2026-12-07 06:50}
eval_time_args() {
  local remaining=$(( $(date -u -d "$SHUTDOWN_UTC" +%s) - $(date +%s) ))
  if (( remaining > 600 && remaining < 6 * 3600 )); then
    echo "-t $(( remaining / 60 ))"
  fi
}

submit_new() {
  local ckpt
  # Only checkpoints announced in the log are complete on disk.
  while read -r ckpt; do
    [[ -n "$ckpt" && -d "$ckpt" && -z "${submitted[$ckpt]:-}" ]] || continue
    local step=${ckpt##*ckpt-}
    # A watcher started for a resumed training sees the earlier checkpoints
    # in the log again; do not queue a GPU job for ones already evaluated.
    local stem="$P/runs/dttrl/eval_results/$name/$(basename "$ckpt").${EVAL_TAG:-${TASK:-gsm8k}}.$length.$block.t$temperature"
    if compgen -G "$stem/*/evaluation_log.json" > /dev/null; then
      submitted[$ckpt]=done
      echo "$(date '+%F %T') already evaluated: $name/ckpt-$step"
      continue
    fi
    local jid
    # shellcheck disable=SC2046
    if jid=$(sbatch --parsable --gres=gpu:"$EVAL_GPUS" -c $((8 * EVAL_GPUS)) $(eval_time_args) \
               -J "dttrl-ev-${EVAL_TAG:-${TASK:-gsm8k}}-${step}" csd3/sbatch_eval_gsm8k.sh "$ckpt" "$length" "$block" "$temperature"); then
      submitted[$ckpt]=$jid
      echo "$(date '+%F %T') submitted eval job $jid for $name/ckpt-$step"
    else
      echo "$(date '+%F %T') sbatch failed for $ckpt; will retry"
    fi
  done < <(grep -a "^Saved checkpoint to " "$train_log" 2>/dev/null | sed 's/^Saved checkpoint to //' | sort -u)
}

while true; do
  submit_new
  if [[ -z "$(squeue -h -j "$train_job" 2>/dev/null)" ]]; then
    sleep 30
    submit_new   # pick up a checkpoint written just before the job ended
    echo "$(date '+%F %T') training job $train_job is no longer queued; ${#submitted[@]} evaluations submitted. Done."
    break
  fi
  sleep "$POLL"
done
