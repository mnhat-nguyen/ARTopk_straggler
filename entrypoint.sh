#!/bin/bash
# =============================================================================
# entrypoint.sh  --  Docker entry point for ARTopK CIFAR-10 benchmark
# =============================================================================
# Required:
#   NODE_RANK    -- this node's rank (0-3)
#   MASTER_ADDR  -- IP of world rank 0
#
# Optional (pass via docker run -e to override config.py defaults):
#   MASTER_PORT          (default: 20015)
#   MODE                 straggler | baseline  (default: straggler)
#   NCCL_SOCKET_IFNAME   (default: enp8s0)
#   MODEL, DATASET, EPOCHS, BATCH_SIZE, LR, etc. — see config.py for defaults
# =============================================================================
set -euo pipefail

: "${NODE_RANK:?ERROR: NODE_RANK is required (0-3)}"
: "${MASTER_ADDR:?ERROR: MASTER_ADDR is required}"

export MASTER_PORT="${MASTER_PORT:-20015}"
export NNODES=4
export NPROC_PER_NODE=1
export WORLD_SIZE=$((NNODES * NPROC_PER_NODE))
MODE="${MODE:-straggler}"

# ── NCCL settings ─────────────────────────────────────────────────────────────
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp8s0}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-7200}"

# ── Results dir (mode-specific, not in config.py) ────────────────────────────
export RESULTS_DIR="/app/results/${MODE}"
export DATA_ROOT="${DATA_ROOT:-/app/data_cache}"

# ── Straggler injection (only set if not already in environment) ──────────────
if [ "${MODE}" = "straggler" ]; then
    export INJECT_TC="${INJECT_TC:-1}"
    export INJECT_SLEEP="${INJECT_SLEEP:-0}"
else
    export INJECT_TC=0
    export INJECT_SLEEP=0
fi

# All other training params (EPOCHS, BATCH_SIZE, LR, MODEL, etc.) are read
# directly from config.py defaults — do not override them here.

echo "============================================================"
echo " NODE_RANK   : ${NODE_RANK}"
echo " MASTER_ADDR : ${MASTER_ADDR}:${MASTER_PORT}"
echo " WORLD_SIZE  : ${WORLD_SIZE}"
echo " MODE        : ${MODE}"
echo " RESULTS_DIR : ${RESULTS_DIR}"
echo "============================================================"

mkdir -p "${RESULTS_DIR}"

exec torchrun \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --nnodes="${NNODES}" \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    --rdzv_backend=static \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    /app/train_artopk.py
