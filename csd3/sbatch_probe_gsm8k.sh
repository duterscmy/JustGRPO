#!/bin/bash
#SBATCH -J dttrl-probe
#SBATCH -A airr-p130-zenith-gpu
#SBATCH -p airr-mi355x
#SBATCH -N 1
#SBATCH --gres=gpu:8
#SBATCH -c 64
#SBATCH --mem=400G
#SBATCH -t 08:00:00
#SBATCH -o /rds/project/rds-ANp1r5rmWwQ/rc-cao1/logs/%x-%j.out
#
# Training-free rollout probe: sample N rollouts per GSM8K question from one
# checkpoint and report majority-vote / confidence-weighted-vote accuracy,
# Pass@k, diversity and confidence statistics (eval_gsm8k_probe.py).  Every
# rollout is saved to JSONL, so later analyses need no further GPU time.
#
# TASK=arc is ARC-Challenge with the zero-shot CoT prompt of the lm-eval task
# (no chat template); LENGTH sets both the generation length and the steps.
#
# Usage: [TASK=gsm8k|math500|arc] [LENGTH=256] sbatch csd3/sbatch_probe_gsm8k.sh <model_dir> [block=1] [temperature=0.6] [num_rollouts=8] [num_questions=all] [split=test]
set -eo pipefail

P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1
REPO=${REPO:-$P/dTTRL}
cd "$REPO"

model_path=$(realpath "${1:?model or checkpoint directory}")
block=${2:-1}
temperature=${3:-0.6}
num_rollouts=${4:-8}
split=${6:-test}
# TASK=gsm8k (default), TASK=math500 or TASK=arc
TASK=${TASK:-gsm8k}
case "$TASK" in
  gsm8k)   ds_path=openai/gsm8k;            ds_config=main;    default_q=1319 ;;
  math500) ds_path=HuggingFaceH4/MATH-500;  ds_config=default; default_q=500 ;;
  arc)     ds_path=allenai/ai2_arc;         ds_config=ARC-Challenge; default_q=1172
           # the shared cache's copy of ARC was written by a newer datasets release
           export APPTAINERENV_HF_DATASETS_CACHE=$P/cache/hf/datasets-3.1.0 ;;
  *) echo "unknown TASK=$TASK" >&2; exit 2 ;;
esac
num_questions=${5:-$default_q}
length=${LENGTH:-256}
export MODEL_PATH=${MODEL_PATH:-$P/models/LLaDA-8B-Instruct}
NPROC=${NPROC:-${SLURM_GPUS_ON_NODE:-1}}

if [[ ! -f "$model_path/modeling_llada.py" ]]; then
  cp "$MODEL_PATH"/*.py "$model_path"/
fi

parent_dir=$(basename "$(dirname "$model_path")")
base_name=$(basename "$model_path")
out="$P/runs/dttrl/probe_results/${parent_dir}_${base_name}/${TASK}-${split}_len${length}_block${block}_t${temperature}_n${num_rollouts}_q${num_questions}"
mkdir -p "$out"
echo "Output: $out"

# Read the weights sequentially: the loader memory-maps them, and page faults
# on the shared filesystem can crawl.  Repeat until generation has started,
# because the node may drop the page cache in between.
cat "$model_path"/*.safetensors > /dev/null 2>&1 || true
(
  for _ in $(seq 1 15); do
    sleep 120
    grep -aq "probe:" "$out/eval.log" 2>/dev/null && break
    cat "$model_path"/*.safetensors > /dev/null 2>&1
  done
) &

ks=(); for k in 1 2 4 8 16 32 64; do (( k <= num_rollouts )) && ks+=("$k"); done

csd3/run_in_container.sh torchrun --standalone --nproc_per_node="$NPROC" \
  eval_gsm8k_probe.py \
  --model_path "$model_path" \
  --tokenizer_path "$MODEL_PATH" \
  --task "$TASK" \
  --dataset_path "$ds_path" \
  --dataset_config "$ds_config" \
  --dataset_split "$split" \
  --output_dir "$out" \
  --block_size "$block" \
  --num_questions "$num_questions" \
  --num_rollouts "$num_rollouts" \
  --rollout_batch_size "${ROLLOUT_BATCH:-8}" \
  --temperature "$temperature" \
  --steps "$length" \
  --gen_length "$length" \
  --k_values "${ks[@]}" > "$out/eval.log" 2>&1

echo "Probe completed: $out"
