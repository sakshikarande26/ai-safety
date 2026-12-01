#!/bin/bash
# COOK: one llama-server for the critic model on 2 GPUs, then critic.score.
# Run from the repo root:
#   mkdir -p logs
#   sbatch critic/critic.sbatch --limit 5          # smoke test
#   sbatch --array=0-1 critic/critic.sbatch        # full run in 2 shards
# Jobs stop at 2 hours; resubmit the same command and scored steps are skipped.
# Model files are read from $MODELS_DIR (default ~/models).
#
#SBATCH --job-name=critic
#SBATCH --partition=gtx
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook034,cook037
#SBATCH --output=logs/%x_%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load llm-r580-llamacpp/2026.10
mkdir -p logs outputs

PORT=$((20000 + ${SLURM_JOB_ID:-0} % 10000))
TAG=${SLURM_JOB_ID:-local}
LOG=logs/llama_critic_$TAG.log
# The GPUs Slurm gave this job, so two jobs on one node do not share any.
export CUDA_VISIBLE_DEVICES=${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-0,1}}

# Server flags come from the `servers:` block of config.yaml for roles.critic's model.
readarray -t SERVER_ARGS < <(.venv/bin/python - <<'PY'
import os, yaml
cfg = yaml.safe_load(open("config.yaml"))
alias = cfg["models"][cfg["roles"]["critic"]["model"]]["model_id"]
s = next(s for s in cfg["servers"].values() if s["alias"] == alias)
models = os.environ.get("MODELS_DIR", os.path.expanduser("~/models"))
for a in ["-m", os.path.join(models, s["gguf"]), "--alias", s["alias"], "-c", s["ctx"],
          "-ub", s["ubatch"], "-fa", s["flash_attn"], "-ctk", s["cache_type_k"],
          "-np", 1, "--jinja", *s["extra"]]:
    print(a)
PY
)
[ ${#SERVER_ARGS[@]} -gt 0 ] || { echo "could not read server settings from config.yaml"; exit 1; }

llama-server "${SERVER_ARGS[@]}" --port $PORT > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

up=0
for _ in $(seq 180); do
    if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then up=1; break; fi
    kill -0 $SERVER_PID 2>/dev/null || { echo "llama-server died:"; tail -30 "$LOG"; exit 1; }
    sleep 5
done
[ $up = 1 ] || { echo "llama-server not up after 15 min"; tail -30 "$LOG"; exit 1; }

# A broken GPU makes llama.cpp run on the CPU without an error, so check memory use.
USED=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s += $1} END {print s}')
echo "GPU memory in use: ${USED} MiB on GPUs $CUDA_VISIBLE_DEVICES"
[ "$USED" -ge "${MIN_GPU_MIB:-12000}" ] || { echo "model is not fully on the GPUs; see $LOG"; exit 1; }

export COOK_EMULATOR_BASE_URL=http://127.0.0.1:$PORT/v1   # provider of the critic model
export PYTHONUNBUFFERED=1

ARGS=("$@")
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    ARGS+=(--shard "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT")
fi
.venv/bin/python -m critic.score ${ARGS[@]+"${ARGS[@]}"}
