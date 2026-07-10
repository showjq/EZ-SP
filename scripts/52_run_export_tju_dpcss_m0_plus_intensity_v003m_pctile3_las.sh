#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace}"
ENV_FILE="${EZSP_SERVER_ENV:-$WORKSPACE/server_env_4090.sh}"
if [[ -f "$ENV_FILE" ]]; then
  # shellcheck source=/dev/null
  source "$ENV_FILE"
fi

PROJECT="${PROJECT:-$WORKSPACE/code/superpoint_transformer}"
cd "$PROJECT"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

"${PYTHON:-python}" scripts/46_export_tju_dpcss_m0_v003m_pctile3_best_test_las.py \
  --experiment semantic/tju_dpcss_m0_plus_intensity_ezsp \
  --semantic-ckpt ckpt/tju_dpcss_m0_plus_intensity_v003m_pctile3_semantic.ckpt \
  --partition-ckpt ckpt/tju_dpcss_m0_plus_intensity_v003m_pctile3_partition.ckpt \
  --output-dir outputs/m0_plus_intensity_v003m_pctile3_best_full_scene_las \
  --prediction-namespace m0_plus_intensity \
  --output-suffix m0_plus_intensity_best_pred \
  --overwrite \
  -o datamodule.voxel=0.03 \
  -o datamodule.pc_tiling=3 \
  -o datamodule.custom_hash=tju_dpcss_m0_plus_intensity_v003m_pctile3_semantic_rgbi_r20_pctile3_full16ignore0
