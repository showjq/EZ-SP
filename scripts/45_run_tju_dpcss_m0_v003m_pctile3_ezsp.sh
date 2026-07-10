#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace}"
PROJECT="${PROJECT:-$WORKSPACE/code/superpoint_transformer}"
BASE_RUNNER="$PROJECT/scripts/41_run_tju_dpcss_m0_official_ezsp.sh"

VOXEL="${VOXEL:-0.03}"
PC_TILING="${PC_TILING:-3}"
RUN_NAME="${RUN_NAME:-tju_dpcss_m0_v003m_pctile3_official}"
PARTITION_HASH="${PARTITION_HASH:-tju_dpcss_m0_v003m_pctile3_official_rgb_r20_pctile3_full16ignore0}"
SEMANTIC_HASH="${SEMANTIC_HASH:-tju_dpcss_m0_v003m_pctile3_official_semantic_rgb_r20_pctile3_full16ignore0}"
M0_PARTITION_CKPT="${M0_PARTITION_CKPT:-$PROJECT/ckpt/tju_dpcss_m0_v003m_pctile3_official_partition.ckpt}"

command="${1:-}"
if [[ -z "$command" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh <command> [hydra overrides...]

Commands are the same as scripts/41_run_tju_dpcss_m0_official_ezsp.sh.
This wrapper keeps the M0 settings unchanged except datamodule.voxel=0.03
and datamodule.pc_tiling=3, with independent cache/logger/checkpoint names.
EOF
  exit 2
fi
shift || true

export RUN_NAME
export PARTITION_HASH
export SEMANTIC_HASH
export M0_PARTITION_CKPT

case "$command" in
  path_check|prepare_raw|cache_counts)
    bash "$BASE_RUNNER" "$command" "$@"
    ;;

  partition_smoke|partition_train)
    bash "$BASE_RUNNER" "$command" \
      datamodule.voxel="$VOXEL" \
      datamodule.pc_tiling="$PC_TILING" \
      datamodule.custom_hash="$PARTITION_HASH" \
      "$@"
    ;;

  semantic_smoke|semantic_train)
    bash "$BASE_RUNNER" "$command" \
      datamodule.voxel="$VOXEL" \
      datamodule.pc_tiling="$PC_TILING" \
      datamodule.custom_hash="$SEMANTIC_HASH" \
      "$@"
    ;;

  *)
    bash "$BASE_RUNNER" "$command" "$@"
    ;;
esac
