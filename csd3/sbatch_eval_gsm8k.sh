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
# Usage: sbatch [--gres=gpu:N] csd3/sbatch_eval_gsm8k.sh <ckpt_dir | run_dir> [gen_length=256] [block=32] [temperature=0.0]
# Given a run directory, every ckpt-* inside it is evaluated (finished ones are skipped).
# The GSM8K test set is sharded over all allocated GPUs.
set -eo pipefail

P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1
REPO=${REPO:-$P/dTTRL}
cd "$REPO"

target=$(realpath "${1:?checkpoint directory, or a run directory containing ckpt-*}")
length=${2:-256}
block=${3:-32}
temperature=${4:-0.0}
export MODEL_PATH=${MODEL_PATH:-$P/models/LLaDA-8B-Instruct}
NPROC=${NPROC:-${SLURM_GPUS_ON_NODE:-1}}

eval_one() {
  local model_path=$1
  # ckpt-* directories only hold weights + config; the custom model code
  # comes from the base model.
  if [[ ! -f "$model_path/modeling_llada.py" ]]; then
    cp "$MODEL_PATH"/*.py "$model_path"/
  fi

  local parent_dir base_name target_dir stem
  parent_dir=$(basename "$(dirname "$model_path")")
  base_name=$(basename "$model_path")
  target_dir="$P/runs/dttrl/eval_results/$parent_dir"
  mkdir -p "$target_dir"
  stem="$target_dir/$base_name.gsm8k.$length.$block.t$temperature"
  if compgen -G "$stem/*/evaluation_log.json" > /dev/null; then
    echo "Already evaluated: $stem"
    return 0
  fi
  echo "Logging to: $stem.log"

  csd3/run_in_container.sh torchrun --standalone --nproc-per-node="$NPROC" eval.py \
    --ckpt_path "$model_path" \
    --output "$stem" \
    --steps "$length" \
    --gen_length "$length" \
    --temperature "$temperature" \
    --block_length "$block" &> "$stem.log" || echo "FAILED: $model_path (see $stem.log)"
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
