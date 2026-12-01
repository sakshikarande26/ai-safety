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
#SBATCH --exclude=cook033,cook034,cook037   # a GPU on each fails ("Unknown Error")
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

ARGS=("$@")
# The critic model: --model in the arguments, else CRITIC_MODEL, else roles.critic (the same
# choice critic.score makes), so the server and the scorer always use the same model.
for ((i = 0; i < ${#ARGS[@]}; i++)); do
    [ "${ARGS[$i]}" = "--model" ] && export CRITIC_MODEL="${ARGS[$((i + 1))]}"
done

# First line: the model's provider; then the server flags from its `servers:` block.
readarray -t SERVER_ARGS < <(.venv/bin/python - <<'PY'
import os
from critic.scorer import critic_role
from harness import llm
cfg = llm.load_config()
m = cfg["models"][critic_role()["model"]]
s = next(s for s in cfg["servers"].values() if s["alias"] == m["model_id"])
models = os.environ.get("MODELS_DIR", os.path.expanduser("~/models"))
print(m["provider"])
for a in ["-m", os.path.join(models, s["gguf"]), "--alias", s["alias"], "-c", s["ctx"],
          "-ub", s["ubatch"], "-fa", s["flash_attn"], "-ctk", s["cache_type_k"],
          "-np", 1, "--jinja", *s["extra"]]:
    print(a)
PY
)
[ ${#SERVER_ARGS[@]} -gt 1 ] || { echo "could not read server settings from config.yaml"; exit 1; }
PROVIDER=${SERVER_ARGS[0]}; SERVER_ARGS=("${SERVER_ARGS[@]:1}")

llama-server "${SERVER_ARGS[@]}" --port $PORT > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

up=0
for _ in $(seq 180); do
    kill -0 $SERVER_PID 2>/dev/null || { echo "llama-server died:"; tail -30 "$LOG"; exit 1; }
    # Our own server must be listening on this port; a reply alone could come from another job.
    if grep -q "listening on http://127.0.0.1:$PORT" "$LOG" 2>/dev/null \
        && curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then up=1; break; fi
    sleep 5
done
[ $up = 1 ] || { echo "llama-server not up after 15 min"; tail -30 "$LOG"; exit 1; }

# A broken GPU makes llama.cpp run on the CPU without an error, so check memory use.
USED=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s += $1} END {print s}')
echo "GPU memory in use: ${USED} MiB on GPUs $CUDA_VISIBLE_DEVICES"
[ "$USED" -ge "${MIN_GPU_MIB:-12000}" ] || { echo "model is not fully on the GPUs; see $LOG"; exit 1; }

# Point the critic model's own provider at this job's server.
export "${PROVIDER^^}_BASE_URL=http://127.0.0.1:$PORT/v1"
echo "critic model provider: $PROVIDER -> http://127.0.0.1:$PORT/v1"
export PYTHONUNBUFFERED=1

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # Shard index from 0 even for --array=1-2; gaps (--array=0,2) would skip a shard.
    MIN=${SLURM_ARRAY_TASK_MIN:-0}; MAX=${SLURM_ARRAY_TASK_MAX:-$SLURM_ARRAY_TASK_ID}
    COUNT=${SLURM_ARRAY_TASK_COUNT:-1}
    [ $((MAX - MIN + 1)) -eq "$COUNT" ] || { echo "use a contiguous --array range, e.g. 0-1"; exit 1; }
    ARGS+=(--shard "$((SLURM_ARRAY_TASK_ID - MIN))/$COUNT")
fi
.venv/bin/python -m critic.score ${ARGS[@]+"${ARGS[@]}"}
