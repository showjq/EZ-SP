#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace}"
ENV_FILE="${EZSP_SERVER_ENV:-$WORKSPACE/server_env_4090.sh}"
if [[ -f "$ENV_FILE" ]]; then
  # shellcheck source=/dev/null
  source "$ENV_FILE"
fi

PROJECT="${PROJECT:-$WORKSPACE/code/superpoint_transformer}"
DATA_ROOT="${DATA_ROOT:-$WORKSPACE/TJU-DPCSS}"
RAW_SOURCE="${RAW_SOURCE:-/media/cvrsg/DDD/EZSP/TJU-DPCSS v2}"
PYTHON_BIN="${PYTHON:-python}"
PARTITION_HASH="${PARTITION_HASH:-tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0}"
SEMANTIC_HASH="${SEMANTIC_HASH:-tju_dpcss_m0_official_semantic_rgb_r20_pctile2_full16ignore0}"
HASH="${HASH:-$PARTITION_HASH}"
PARTITION_CKPT="${M0_PARTITION_CKPT:-$PROJECT/ckpt/tju_dpcss_m0_official_partition.ckpt}"
RUN_NAME="${RUN_NAME:-tju_dpcss_m0_official}"

cd "$PROJECT"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh <command> [hydra overrides...]

Commands:
  path_check       Check 4090 paths and LAS file counts.
  prepare_raw      Copy raw TJU LAS files into TJU-DPCSS/Instance_label_hier.
  cache_counts     Count generated M0 H5 files.
  partition_smoke  Run 1-epoch M0 partition smoke test.
  partition_train  Run M0 partition training.
  semantic_smoke   Run 1-epoch M0 semantic smoke test.
  semantic_train   Run M0 semantic training.
EOF
}

command="${1:-}"
if [[ -z "$command" ]]; then
  usage
  exit 2
fi
shift || true

case "$command" in
  path_check)
    echo "WORKSPACE=$WORKSPACE"
    echo "PROJECT=$PROJECT"
    echo "DATA_ROOT=$DATA_ROOT"
    echo "RAW_SOURCE=$RAW_SOURCE"
    test -d "$PROJECT"
    test -d "$RAW_SOURCE"
    echo "raw LAS: $(find "$RAW_SOURCE" -maxdepth 1 -name '*-label-hier.las' | wc -l)"
    if [[ -d "$DATA_ROOT/Instance_label_hier" ]]; then
      echo "training LAS: $(find "$DATA_ROOT/Instance_label_hier" -maxdepth 1 -name '*-label-hier.las' | wc -l)"
    else
      echo "training LAS dir missing: $DATA_ROOT/Instance_label_hier"
    fi
    nvidia-smi || true
    ;;

  prepare_raw)
    mkdir -p "$DATA_ROOT/Instance_label_hier"
    cp "$RAW_SOURCE"/*-label-hier.las "$DATA_ROOT/Instance_label_hier/"
    echo "training LAS: $(find "$DATA_ROOT/Instance_label_hier" -maxdepth 1 -name '*-label-hier.las' | wc -l)"
    ;;

  cache_counts)
    for stage_hash in "partition:$PARTITION_HASH" "semantic:$SEMANTIC_HASH"; do
      stage="${stage_hash%%:*}"
      hash="${stage_hash#*:}"
      for split in train val test; do
        dir="$DATA_ROOT/processed/$split/$hash"
        count=0
        if [[ -d "$dir" ]]; then
          count="$(find "$dir" -maxdepth 1 -name '*.h5' | wc -l)"
        fi
        echo "$stage $split $count $dir"
      done
    done
    ;;

  partition_smoke)
    "$PYTHON_BIN" src/train.py \
      experiment=partition/tju_dpcss_m0_official_ezsp \
      trainer.devices=1 \
      trainer.max_epochs=1 \
      trainer.check_val_every_n_epoch=1 \
      logger.csv.name="${RUN_NAME}_partition_smoke" \
      extras.print_config=False \
      extras.enforce_tags=False \
      "$@"
    ;;

  partition_train)
    "$PYTHON_BIN" src/train.py \
      experiment=partition/tju_dpcss_m0_official_ezsp \
      trainer.devices=1 \
      logger.csv.name="${RUN_NAME}_partition" \
      extras.print_config=False \
      extras.enforce_tags=False \
      "$@"
    ;;

  semantic_smoke)
    if [[ ! -f "$PARTITION_CKPT" ]]; then
      echo "Missing M0 partition checkpoint: $PARTITION_CKPT" >&2
      exit 1
    fi
    "$PYTHON_BIN" src/train.py \
      experiment=semantic/tju_dpcss_m0_official_ezsp \
      datamodule.pretrained_cnn_ckpt_path="$PARTITION_CKPT" \
      trainer.devices=1 \
      trainer.max_epochs=1 \
      trainer.check_val_every_n_epoch=1 \
      logger.csv.name="${RUN_NAME}_semantic_smoke" \
      extras.print_config=False \
      extras.enforce_tags=False \
      "$@"
    ;;

  semantic_train)
    if [[ ! -f "$PARTITION_CKPT" ]]; then
      echo "Missing M0 partition checkpoint: $PARTITION_CKPT" >&2
      exit 1
    fi
    "$PYTHON_BIN" src/train.py \
      experiment=semantic/tju_dpcss_m0_official_ezsp \
      datamodule.pretrained_cnn_ckpt_path="$PARTITION_CKPT" \
      trainer.devices=1 \
      logger.csv.name="${RUN_NAME}_semantic" \
      extras.print_config=False \
      extras.enforce_tags=False \
      "$@"
    ;;

  *)
    usage
    exit 2
    ;;
esac
