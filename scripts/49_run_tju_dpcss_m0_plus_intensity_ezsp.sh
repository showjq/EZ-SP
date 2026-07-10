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

# M0+intensity reuses the M0 partition H5 because those files already contain intensity.
PARTITION_HASH="${PARTITION_HASH:-tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0}"
SEMANTIC_HASH="${SEMANTIC_HASH:-tju_dpcss_m0_plus_intensity_v010_semantic_rgbi_r20_pctile2_full16ignore0}"
PARTITION_CKPT="${M0_PLUS_INTENSITY_PARTITION_CKPT:-$PROJECT/ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_partition.ckpt}"
RUN_NAME="${RUN_NAME:-tju_dpcss_m0_plus_intensity_v010_pctile2}"

cd "$PROJECT"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh <command> [hydra overrides...]

Commands:
  path_check       Check paths, LAS files, GPU, and M0+intensity static configuration.
  prepare_raw      Copy raw TJU LAS files into TJU-DPCSS/Instance_label_hier.
  cache_counts     Count reused partition and newly generated semantic H5 files.
  partition_smoke  Run a 1-epoch M0+intensity partition smoke test.
  partition_train  Train the M0+intensity partition encoder from scratch.
  semantic_smoke   Run a 1-epoch M0+intensity semantic smoke test using M0+intensity partition best.
  semantic_train   Train M0+intensity semantic SPT using M0+intensity partition best.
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
    echo "PARTITION_HASH=$PARTITION_HASH"
    echo "SEMANTIC_HASH=$SEMANTIC_HASH"
    echo "PARTITION_CKPT=$PARTITION_CKPT"
    test -d "$PROJECT"
    test -d "$RAW_SOURCE"
    "$PYTHON_BIN" scripts/53_verify_tju_dpcss_m0_plus_intensity_static.py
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
      experiment=partition/tju_dpcss_m0_plus_intensity_ezsp \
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
      experiment=partition/tju_dpcss_m0_plus_intensity_ezsp \
      trainer.devices=1 \
      logger.csv.name="${RUN_NAME}_partition" \
      extras.print_config=False \
      extras.enforce_tags=False \
      "$@"
    ;;

  semantic_smoke)
    if [[ ! -f "$PARTITION_CKPT" ]]; then
      echo "Missing M0+intensity partition checkpoint: $PARTITION_CKPT" >&2
      exit 1
    fi
    "$PYTHON_BIN" src/train.py \
      experiment=semantic/tju_dpcss_m0_plus_intensity_ezsp \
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
      echo "Missing M0+intensity partition checkpoint: $PARTITION_CKPT" >&2
      exit 1
    fi
    "$PYTHON_BIN" src/train.py \
      experiment=semantic/tju_dpcss_m0_plus_intensity_ezsp \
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
