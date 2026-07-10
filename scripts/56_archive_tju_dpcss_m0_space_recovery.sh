#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace}"
PROJECT="${PROJECT:-$WORKSPACE/code/superpoint_transformer}"
DATA_ROOT="${DATA_ROOT:-$WORKSPACE/TJU-DPCSS}"
ARCHIVE="${ARCHIVE:-/mnt/nas/MapMind/Dataset/TJU-DPCSS v2/EZ-SP_M0_Archive_20260710}"

OUTPUT_DIRS=(
  "$PROJECT/outputs/m0_official_best_full_scene_las_20260709"
  "$PROJECT/outputs/m0_v003m_pctile3_best_full_scene_las_20260710"
)

SEMANTIC_HASHES=(
  "tju_dpcss_m0_official_semantic_rgb_r20_pctile2_full16ignore0"
  "tju_dpcss_m0_v003m_official_semantic_rgb_r20_pctile2_full16ignore0"
  "tju_dpcss_m0_v003m_pctile3_official_semantic_rgb_r20_pctile3_full16ignore0"
)

LEGACY_CACHE_HASHES=(
  "cb8c81ffd8bd5988dc84ee8c39ca474b"
  "tju_dpcss_stage1_008m_coarse8_v1"
  "tju_dpcss_stage1_008m_coarse8_v2"
)

SPLITS=(train val test)

require_safe_roots() {
  [[ "$PROJECT" == /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/code/superpoint_transformer ]]
  [[ "$DATA_ROOT" == /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/TJU-DPCSS ]]
  [[ "$ARCHIVE" == /mnt/nas/MapMind/Dataset/TJU-DPCSS\ v2/EZ-SP_M0_Archive_20260710 ]]
}

archive_path_for_source() {
  local source="$1"
  if [[ "$source" == "$PROJECT/outputs/"* ]]; then
    printf '%s/outputs/%s\n' "$ARCHIVE" "$(basename "$source")"
    return
  fi
  if [[ "$source" == "$DATA_ROOT/processed/"* ]]; then
    printf '%s/processed/%s\n' "$ARCHIVE" "${source#"$DATA_ROOT/processed/"}"
    return
  fi
  echo "Unsupported source path: $source" >&2
  return 1
}

for_each_source() {
  local callback="$1"
  local source split hash
  for source in "${OUTPUT_DIRS[@]}"; do
    [[ -d "$source" ]] && "$callback" "$source"
  done
  for split in "${SPLITS[@]}"; do
    for hash in "${SEMANTIC_HASHES[@]}"; do
      source="$DATA_ROOT/processed/$split/$hash"
      [[ -d "$source" ]] && "$callback" "$source"
    done
    for hash in "${LEGACY_CACHE_HASHES[@]}"; do
      source="$DATA_ROOT/processed/$split/$hash"
      [[ -d "$source" ]] && "$callback" "$source"
    done
  done
}

copy_one() {
  local source="$1"
  local destination
  destination="$(archive_path_for_source "$source")"
  echo "COPY $source -> $destination"
  mkdir -p "$destination"
  rsync -a --info=stats2 "$source/" "$destination/"
}

verify_one() {
  local source="$1"
  local destination changes
  destination="$(archive_path_for_source "$source")"
  [[ -d "$destination" ]] || {
    echo "Missing archive destination: $destination" >&2
    return 1
  }
  changes="$(rsync -ani --delete "$source/" "$destination/")"
  if [[ -n "$changes" ]]; then
    echo "Archive mismatch for $source:" >&2
    echo "$changes" >&2
    return 1
  fi
  echo "VERIFIED $source"
}

cleanup_one() {
  local source="$1"
  local resolved
  resolved="$(readlink -f "$source")"
  case "$resolved" in
    "$PROJECT/outputs/m0_official_best_full_scene_las_20260709"|\
    "$PROJECT/outputs/m0_v003m_pctile3_best_full_scene_las_20260710"|\
    "$DATA_ROOT/processed/train/"tju_dpcss_m0_*_semantic_*|\
    "$DATA_ROOT/processed/val/"tju_dpcss_m0_*_semantic_*|\
    "$DATA_ROOT/processed/test/"tju_dpcss_m0_*_semantic_*|\
    "$DATA_ROOT/processed/train/cb8c81ffd8bd5988dc84ee8c39ca474b"|\
    "$DATA_ROOT/processed/val/cb8c81ffd8bd5988dc84ee8c39ca474b"|\
    "$DATA_ROOT/processed/test/cb8c81ffd8bd5988dc84ee8c39ca474b"|\
    "$DATA_ROOT/processed/train/tju_dpcss_stage1_008m_coarse8_v1"|\
    "$DATA_ROOT/processed/val/tju_dpcss_stage1_008m_coarse8_v1"|\
    "$DATA_ROOT/processed/test/tju_dpcss_stage1_008m_coarse8_v1"|\
    "$DATA_ROOT/processed/train/tju_dpcss_stage1_008m_coarse8_v2"|\
    "$DATA_ROOT/processed/val/tju_dpcss_stage1_008m_coarse8_v2"|\
    "$DATA_ROOT/processed/test/tju_dpcss_stage1_008m_coarse8_v2")
      echo "REMOVE VERIFIED SOURCE $resolved"
      rm -rf -- "$resolved"
      ;;
    *)
      echo "Refusing unsafe cleanup path: $resolved" >&2
      return 1
      ;;
  esac
}

show_size() {
  du -sh "$1"
}

status() {
  echo "=== SOURCE ==="
  for_each_source show_size || true
  echo "=== ARCHIVE ==="
  du -sh "$ARCHIVE" 2>/dev/null || true
  echo "=== FILESYSTEMS ==="
  df -h /media/cvrsg/DDD /mnt/nas
}

command="${1:-}"
require_safe_roots

case "$command" in
  copy)
    mkdir -p "$ARCHIVE"
    for_each_source copy_one
    ;;
  verify)
    for_each_source verify_one
    ;;
  cleanup)
    for_each_source verify_one
    for_each_source cleanup_one
    ;;
  status)
    status
    ;;
  *)
    echo "Usage: bash $0 {copy|verify|cleanup|status}" >&2
    exit 2
    ;;
esac
