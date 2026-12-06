#!/bin/bash
#SBATCH -J dttrl-ev-cross
#SBATCH -A airr-p130-zenith-gpu
#SBATCH -p airr-mi355x
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -c 32
#SBATCH -t 06:00:00
#SBATCH -o /rds/project/rds-ANp1r5rmWwQ/rc-cao1/logs/%x-%j.out
#
# Usage: sbatch csd3/sbatch_eval_crosstask_upstream.sh <ckpt_dir> [tasks="math500 humaneval mbpp"]
#
# Evaluates one checkpoint on other tasks with the evaluation code of the
# public JustGRPO repository (a snapshot in $UPSTREAM, commit in
# $UPSTREAM/UPSTREAM_COMMIT).  The snapshot differs from upstream only by the
# environment patches in $UPSTREAM/ENVIRONMENT_PATCH.diff (gloo instead of
# NCCL on AMD GPUs, tokenizer from a local path).  Settings are the upstream
# README's: gen_length 256, steps 256, block_length 32, temperature 0.
#
# The tasks run one after another in one job, so the checkpoint is read from
# the shared filesystem once and comes from the page cache afterwards.
set -o pipefail

P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1
UPSTREAM=${UPSTREAM:-$P/JustGRPO-upstream}
ckpt=$(realpath "${1:?checkpoint directory}")
tasks=${2:-"math500 humaneval mbpp"}
export MODEL_PATH=${MODEL_PATH:-$P/models/LLaDA-8B-Instruct}
NPROC=${NPROC:-${SLURM_GPUS_ON_NODE:-1}}

echo "==== $(date -u) job=${SLURM_JOB_ID:-none} node=$(hostname) ckpt=$ckpt tasks=$tasks"
echo "upstream commit: $(cat "$UPSTREAM/UPSTREAM_COMMIT")"

# Node-local temporary space.  A full /tmp makes the GPU kernel compiler fail
# with "No space left on device".  Remove our own stale environment files,
# show what is there, and move TMPDIR to /dev/shm when /tmp is nearly full.
find /local /tmp /dev/shm -maxdepth 1 -user "$USER" -name "$USER-dttrl-env.*" -mmin +720 -delete 2>/dev/null
df -h /tmp /local /dev/shm 2>/dev/null
echo "our entries in node-local temporary space:"
find /local /tmp /dev/shm -maxdepth 1 -user "$USER" -exec du -sh {} + 2>/dev/null | sort -h | tail -15
tmp_free_kb=$(df --output=avail -k /tmp 2>/dev/null | tail -1 | tr -d ' ')
if [[ -n $tmp_free_kb && $tmp_free_kb -lt 10485760 ]]; then
  JOBTMP=/dev/shm/$USER-dttrl-tmp-${SLURM_JOB_ID:-$$}
  mkdir -p "$JOBTMP" && export APPTAINERENV_TMPDIR=$JOBTMP
  trap 'rm -rf "$JOBTMP"' EXIT
  echo "/tmp has under 10 GB free; TMPDIR inside the container is $JOBTMP"
fi

# ckpt-* directories only hold weights + config; the model code comes from the base model.
for src in "$MODEL_PATH"/*.py; do
  [[ -f "$ckpt/$(basename "$src")" ]] && continue
  tmp="$ckpt/.$(basename "$src").${SLURM_JOB_ID:-$$}.tmp"
  cp "$src" "$tmp" && mv -f "$tmp" "$ckpt/$(basename "$src")"
done

# Read the weights sequentially first: the loader memory-maps the files, and
# page faults on the shared filesystem can crawl at about 1 MB/s per process.
warm_cache() {
  echo "$(date -u +%T) reading the checkpoint into the page cache"
  cat "$ckpt"/*.safetensors > /dev/null 2>&1 || true
  echo "$(date -u +%T) done"
}

target_dir="$P/runs/dttrl/eval_results/$(basename "$(dirname "$ckpt")")"
mkdir -p "$target_dir"
cd "$UPSTREAM" || exit 1
for task in $tasks; do
  stem="$target_dir/$(basename "$ckpt").$task-upstream.256.32.t0.0"
  if compgen -G "$stem/*/evaluation_log.json" > /dev/null; then
    echo "Already evaluated: $stem"
    continue
  fi
  echo "---- $(date -u) $task -> $stem.log"
  warm_cache
  csd3/run_in_container.sh torchrun --standalone --nproc-per-node="$NPROC" eval.py \
    --task "$task" \
    --ckpt_path "$ckpt" \
    --output "$stem" \
    --steps 256 --gen_length 256 --block_length 32 &> "$stem.log" || echo "FAILED: $task (see $stem.log)"
  grep -aE "Accuracy:|^$task: " "$stem.log" | tail -1
done
echo "==== $(date -u) done"
