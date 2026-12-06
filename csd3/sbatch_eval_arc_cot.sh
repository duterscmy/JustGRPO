#!/bin/bash
#SBATCH -J dttrl-ev-arc-cot
#SBATCH -A airr-p130-zenith-gpu
#SBATCH -p airr-mi355x
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH -t 07:00:00
#SBATCH -o /rds/project/rds-ANp1r5rmWwQ/rc-cao1/logs/%x-%j.out
#
# Usage: sbatch csd3/sbatch_eval_arc_cot.sh <ckpt_dir> [gen_length=256] [block=32]
#
# ARC-Challenge test set (1172 questions), zero-shot chain of thought, with the
# lm-eval harness in eval_llada.py and the task in lm-eval-yamls/
# (prompt "Q: ... A: Let's think step by step.", no chat template, temperature
# 0, steps = gen_length).  One question at a time on one GPU.
set -o pipefail

P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1
REPO=${REPO:-$P/dTTRL}
cd "$REPO"

ckpt=$(realpath "${1:?checkpoint directory}")
length=${2:-256}
block=${3:-32}
export MODEL_PATH=${MODEL_PATH:-$P/models/LLaDA-8B-Instruct}

echo "==== $(date -u) job=${SLURM_JOB_ID:-none} node=$(hostname) ckpt=$ckpt length=$length block=$block"
df -h /tmp /local /dev/shm 2>/dev/null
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

target_dir="$P/runs/dttrl/eval_results/$(basename "$(dirname "$ckpt")")"
mkdir -p "$target_dir"
stem="$target_dir/$(basename "$ckpt").arc-cot.$length.$block.t0.0"
echo "Logging to: $stem.log"

# The loader memory-maps the weights; page faults on the shared filesystem can
# crawl, so read the files sequentially first.
echo "$(date -u +%T) reading the checkpoint into the page cache"
cat "$ckpt"/*.safetensors > /dev/null 2>&1 || true
echo "$(date -u +%T) done"
# The node can drop those pages again before the loader gets to them (seen as
# a stall at "Loading checkpoint shards"), so keep re-reading in the
# background until generation has started.
(
  for _ in $(seq 1 15); do
    sleep 120
    grep -aq "Generating" "$stem.log" 2>/dev/null && break
    cat "$ckpt"/*.safetensors > /dev/null 2>&1
  done
) &

# lm-eval 0.4.8 is not in the container; it lives in its own directory, which
# holds only the packages the container lacks (installed without dependency
# resolution, see install.sh there), so torch and the pinned packages the
# training jobs use are untouched.
# The shared dataset cache holds a copy of ARC written by a newer datasets
# release that the pinned datasets==3.1.0 cannot read; a separate cache
# directory makes it rebuild from the downloaded parquet files (offline).
csd3/run_in_container.sh env PYTHONPATH="$REPO:${LMEVAL_SITE:-$P/pyuser-lmeval}" \
  HF_DATASETS_CACHE="$P/cache/hf/datasets-3.1.0" python3 eval_llada.py \
  --tasks arc_cot_zeroshot \
  --include_path "$REPO/lm-eval-yamls" \
  --model llada_dist \
  --num_fewshot 0 \
  --output_path "$stem" --log_samples ${ARC_EXTRA:-} \
  --model_args "model_path=$ckpt,temperature=0.0,enable_early_exit=false,enable_soar=false,gen_length=$length,steps=$length,block_length=$block,answer_length=5,torch_dtype=torch.bfloat16" &> "$stem.log" || echo "FAILED (see $stem.log)"
grep -aE "arc_cot_zeroshot" "$stem.log" | tail -4
echo "==== $(date -u) done"
