#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace}"
ENV_FILE="${EZSP_SERVER_ENV:-$WORKSPACE/server_env_4090.sh}"
if [[ -f "$ENV_FILE" ]]; then
  # shellcheck source=/dev/null
  source "$ENV_FILE"
fi

PROJECT="${PROJECT:-$WORKSPACE/code/superpoint_transformer}"
PYTHON_BIN="${PYTHON:-python}"
PARTITION_CKPT="${TJU_DPCSS_PARTITION_CKPT:-$WORKSPACE/ckpt/tju_dpcss_handoff/partition_from_scratch.ckpt}"
RUN_NAME="${RUN_NAME:-tju_dpcss_stage1_008m_coarse8}"

cd "$PROJECT"

if [[ ! -f "$PARTITION_CKPT" ]]; then
  echo "Missing partition checkpoint: $PARTITION_CKPT" >&2
  exit 1
fi

mkdir -p "$PROJECT/ckpt"
if [[ ! -e "$PROJECT/ckpt/tju_dpcss_rgbixyz_partition.ckpt" ]]; then
  ln -s "$PARTITION_CKPT" "$PROJECT/ckpt/tju_dpcss_rgbixyz_partition.ckpt"
fi

"$PYTHON_BIN" src/train.py \
  experiment=semantic/tju_dpcss_stage1_008m_ezsp \
  trainer.devices=1 \
  trainer.strategy=auto \
  trainer.sync_batchnorm=False \
  logger.csv.name="$RUN_NAME" \
  "$@"
