#!/bin/bash
# Usage (inside a Slurm GPU job on CSD3 airr-mi355x): csd3/run_in_container.sh <command...>
#
# Runs a command from the repo root inside the ROCm container with a clean
# environment.  The container ships torch(ROCm)/accelerate; the versions this
# repo pins (transformers==4.51.3, datasets==3.1.0, latex2sympy2, word2number)
# live in a dedicated user base ($PYUSER) so other projects are not affected.
P=${DTTRL_PROJECT_ROOT:-/rds/project/rds-ANp1r5rmWwQ/rc-cao1}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SIF=${SIF:-$P/containers/verl-0.7.1-rocm7.0.2-vllm0.20.2.sif}
PYUSER=${PYUSER:-$P/pyuser-dttrl}
MODEL_PATH=${MODEL_PATH:-$P/models/LLaDA-8B-Instruct}
# Slurm exposes the AMD GPU allocation as ROCR_VISIBLE_DEVICES; --cleanenv
# drops it, so hand it to the container as HIP_VISIBLE_DEVICES.
GPUS=${ROCR_VISIBLE_DEVICES:-${SLURM_JOB_GPUS:-0}}

# An env file (not --env) because --env splits multi-GPU lists on commas.
# The node-local disk can be full (the file then ends up empty and the job
# dies on a missing module), so take the first location that really holds it.
ENVTEXT=$(cat <<ENV
HIP_VISIBLE_DEVICES="$GPUS"
HOME=$HOME
HF_HOME=$P/cache/hf
HF_HUB_OFFLINE=1
HF_DATASETS_OFFLINE=1
TRANSFORMERS_OFFLINE=1
PIP_CACHE_DIR=$P/cache/pip
PYTHONUSERBASE=$PYUSER
PYTHONPATH=$REPO
PYTHONUNBUFFERED=1
TOKENIZERS_PARALLELISM=false
GSM8K_PATH=${GSM8K_PATH:-openai/gsm8k}
LLADA_TOKENIZER_PATH=${LLADA_TOKENIZER_PATH:-$MODEL_PATH}
ENV
)
ENVFILE=
for TMPBASE in /local "${TMPDIR:-/tmp}" /dev/shm "$P/cache/tmp"; do
  mkdir -p "$TMPBASE" 2>/dev/null
  [[ -d $TMPBASE && -w $TMPBASE ]] || continue
  candidate=$(mktemp "$TMPBASE/$USER-dttrl-env.XXXXXX" 2>/dev/null) || continue
  if printf '%s\n' "$ENVTEXT" > "$candidate" 2>/dev/null && [[ $(wc -c < "$candidate") -gt ${#ENVTEXT} ]]; then
    ENVFILE=$candidate
    break
  fi
  rm -f "$candidate"
done
if [[ -z $ENVFILE ]]; then
  echo "run_in_container.sh: no writable place for the environment file" >&2
  exit 1
fi
apptainer exec --rocm --cleanenv -B /rds -B "$TMPBASE" --pwd "$REPO" --env-file "$ENVFILE" "$SIF" "$@"
rc=$?
rm -f "$ENVFILE"
exit $rc
