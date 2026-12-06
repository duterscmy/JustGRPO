#!/bin/bash
#SBATCH -J dttrl-eval-gsm8k
#SBATCH -A airr-p130-zenith-gpu
#SBATCH -p airr-mi355x
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH -t 06:00:00
#SBATCH -o /rds/project/rds-ANp1r5rmWwQ/rc-cao1/logs/%x-%j.out
#
# Usage: [TASK=gsm8k|math500] sbatch [--gres=gpu:N] csd3/sbatch_eval_gsm8k.sh <ckpt_dir | run_dir> [gen_length=256] [block=32] [temperature=0.0]
# MATH-500 exists in two different 500-problem versions that share only 53
# problems: HuggingFaceH4/MATH-500 (default here; the one this repo trains on)
# and ankner/math-500 (the one eval.py and the dLLM RL papers use). Select the
# other one with MATH500_PATH=ankner/math-500 EVAL_TAG=math500-ankner.
# EVAL_EXTRA passes extra eval.py arguments, e.g. a held-out subset:
#   EVAL_EXTRA="--split train --limit 500" EVAL_TAG=gsm8k-train500
# Given a run directory, every ckpt-* inside it is evaluated (finished ones are skipped).
# The test set is sharded over all allocated GPUs.
set -eo pipefail

P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1
REPO=${REPO:-$P/dTTRL}
cd "$REPO"

target=$(realpath "${1:?checkpoint directory, or a run directory containing ckpt-*}")
length=${2:-256}
block=${3:-32}
temperature=${4:-0.0}
TASK=${TASK:-gsm8k}
# eval.py reads MATH-500 from MATH500_PATH; APPTAINERENV_* reaches the
# container even with --cleanenv (the cached copy here is HuggingFaceH4's).
export APPTAINERENV_MATH500_PATH=${MATH500_PATH:-HuggingFaceH4/MATH-500}
export MODEL_PATH=${MODEL_PATH:-$P/models/LLaDA-8B-Instruct}
NPROC=${NPROC:-${SLURM_GPUS_ON_NODE:-1}}

eval_one() {
  local model_path=$1
  # ckpt-* directories only hold weights + config; the custom model code
  # comes from the base model.
  # Two evaluations of the same checkpoint can start together (two dataset
  # versions), so copy under a private name and rename: neither job sees a
  # half-written file or trips over the other's copy.
  local src tmp
  for src in "$MODEL_PATH"/*.py; do
    [[ -f "$model_path/$(basename "$src")" ]] && continue
    tmp="$model_path/.$(basename "$src").${SLURM_JOB_ID:-$$}.tmp"
    cp "$src" "$tmp" && mv -f "$tmp" "$model_path/$(basename "$src")"
  done

  local parent_dir base_name target_dir stem
  parent_dir=$(basename "$(dirname "$model_path")")
  base_name=$(basename "$model_path")
  target_dir="$P/runs/dttrl/eval_results/$parent_dir"
  mkdir -p "$target_dir"
  stem="$target_dir/$base_name.${EVAL_TAG:-$TASK}.$length.$block.t$temperature"
  if compgen -G "$stem/*/evaluation_log.json" > /dev/null; then
    echo "Already evaluated: $stem"
    return 0
  fi
  # Two watchers can hand the same checkpoint to two jobs (one watcher ends as
  # the next one starts).  The first job to create the lock directory
  # evaluates; a later one leaves at once while the owner is still queued.
  local lock="$stem.lock" owner
  if ! mkdir "$lock" 2>/dev/null; then
    sleep 5
    owner=$(cat "$lock/job" 2>/dev/null || true)
    if [[ -n "$owner" && "$owner" != "${SLURM_JOB_ID:-}" && -n "$(squeue -h -j "$owner" 2>/dev/null)" ]]; then
      echo "Job $owner is already evaluating $stem; nothing to do."
      return 0
    fi
    mkdir -p "$lock"
  fi
  echo "${SLURM_JOB_ID:-$$}" > "$lock/job"
  echo "Logging to: $stem.log"

  # Read the weights sequentially first.  The loader memory-maps the files, and
  # page faults on the shared filesystem can crawl at about 1 MB/s per process
  # (a 30 GB checkpoint then takes hours); a plain sequential read runs at
  # hundreds of MB/s and leaves the pages in the cache for the loader.
  echo "$(date -u +%T) reading the checkpoint into the page cache"
  cat "$model_path"/*.safetensors > /dev/null 2>&1 || true
  echo "$(date -u +%T) done"

  csd3/run_in_container.sh torchrun --standalone --nproc-per-node="$NPROC" eval.py \
    --task "$TASK" \
    --ckpt_path "$model_path" \
    --output "$stem" \
    --steps "$length" \
    --gen_length "$length" \
    --temperature "$temperature" \
    --block_length "$block" ${EVAL_EXTRA:-} &> "$stem.log" || echo "FAILED: $model_path (see $stem.log)"
  rm -rf "$lock"
  grep -a "Accuracy:" "$stem.log" | tail -1
}

if compgen -G "$target/ckpt-*" > /dev/null; then
  for ckpt in "$target"/ckpt-*; do
    # Skip checkpoints that are still being written.
    [[ -f "$ckpt/config.json" ]] && eval_one "$ckpt"
  done
else
  eval_one "$target"
fi

echo "Evaluation completed!"
