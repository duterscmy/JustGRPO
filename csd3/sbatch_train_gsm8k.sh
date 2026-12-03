#!/bin/bash
#SBATCH -J dttrl-gsm8k
#SBATCH -A airr-p130-zenith-gpu
#SBATCH -p airr-mi355x
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -c 32
#SBATCH --mem=320G
#SBATCH -t 36:00:00
#SBATCH -o /rds/project/rds-ANp1r5rmWwQ/rc-cao1/logs/%x-%j.out
#
# GSM8K training on CSD3 (AMD MI355X, ROCm container).  Everything is set via
# environment variables so one script covers every GSM8K entry point:
#
#   sbatch csd3/sbatch_train_gsm8k.sh                              # uniform-majority dTTRL
#   ENTRY=train_gsm8k.justgrpo.py sbatch csd3/sbatch_train_gsm8k.sh   # supervised JustGRPO baseline
#   ENTRY=train_gsm8k.rollout8.rank.py BLOCK=32 TEMP=1.0 EXTRA_ARGS="--dynamic_sampling" sbatch ...
#   RUN_NAME=math500_... EXTRA_ARGS="--dataset math500 --dynamic_sampling ..." sbatch -J dttrl-math ...   # MATH-500
#
# Resume: resubmit the same command (auto-resume from RUN_DIR), or set
# RESUME=<run_dir>/training-state-000040 TOTAL_STEPS=80 explicitly.
set -eo pipefail

P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1
REPO=${REPO:-$P/dTTRL}
cd "$REPO"

ENTRY=${ENTRY:-train_gsm8k.rollout8.majority_vote.py}
BLOCK=${BLOCK:-1}
TEMP=${TEMP:-0.6}
LR=${LR:-5e-6}
SEED=${SEED:-1997}
TOTAL_STEPS=${TOTAL_STEPS:-40}
SAVE_EVERY=${SAVE_EVERY:-5}
GRAD_ACCUM=${GRAD_ACCUM:-8}
NUM_PROCESSES=${NUM_PROCESSES:-${SLURM_GPUS_ON_NODE:-4}}
export MODEL_PATH=${MODEL_PATH:-$P/models/LLaDA-8B-Instruct}

tag=${ENTRY#train_gsm8k.}; tag=${tag%.py}
RUN_NAME=${RUN_NAME:-gsm8k_${tag}_block${BLOCK}_t${TEMP}_lr${LR}_seed${SEED}}
RUN_DIR=${RUN_DIR:-$P/runs/dttrl/$RUN_NAME}
mkdir -p "$RUN_DIR"
LOG="$RUN_DIR.log"

args=(--run_dir "$RUN_DIR" --model_path "$MODEL_PATH" --block_size "$BLOCK"
      --temperature "$TEMP" --lr "$LR"
      --total_steps "$TOTAL_STEPS" --save_every "$SAVE_EVERY" --grad_accum "$GRAD_ACCUM")
# The original JustGRPO / rollout8 entry points have no --seed argument.
case "$ENTRY" in
  train_gsm8k.justgrpo.py|train_gsm8k.rollout8.py) ;;
  *) args+=(--seed "$SEED") ;;
esac
# Entry points built on train_gsm8k.rollout8.rank.py can write a rolling
# resumable state (STATE_EVERY) and are resumed automatically from the newest
# complete one in RUN_DIR, so a timed-out job can simply be resubmitted.
case "$ENTRY" in
  train_gsm8k.justgrpo.py|train_gsm8k.rollout8.py) ;;
  *)
    args+=(--state_every "${STATE_EVERY:-5}")
    if [[ -z "${RESUME:-}" ]]; then
      for d in $(ls -d "$RUN_DIR"/training-state-* 2>/dev/null | sort -r); do
        if [[ -f "$d/training_progress.json" ]]; then RESUME=$d; break; fi
      done
    fi ;;
esac
if [[ -n "${RESUME:-}" ]]; then args+=(--resume_ckpt "$RESUME"); fi

{
  echo "==== $(date) job=${SLURM_JOB_ID:-none} node=$(hostname) gpus=${ROCR_VISIBLE_DEVICES:-?} ===="
  echo "git: $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (dirty)')"
  echo "cmd: $ENTRY ${args[*]} ${EXTRA_ARGS:-}"
} >> "$LOG"

# shellcheck disable=SC2086  # EXTRA_ARGS is intentionally word-split
csd3/run_in_container.sh accelerate launch \
  --num_processes "$NUM_PROCESSES" \
  --main_process_ip localhost \
  --config_file configs/fsdp.yaml \
  "$ENTRY" "${args[@]}" ${EXTRA_ARGS:-} >> "$LOG" 2>&1
