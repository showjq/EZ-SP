#!/usr/bin/env bash
set -euo pipefail

PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT"

required_files=(
  "README.md"
  "scripts/41_run_tju_dpcss_m0_official_ezsp.sh"
  "scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh"
  "scripts/46_export_tju_dpcss_m0_v003m_pctile3_best_test_las.py"
  "scripts/47_run_export_tju_dpcss_m0_v003m_pctile3_las.sh"
  "configs/datamodule/partition/tju_dpcss_m0_official_ezsp.yaml"
  "configs/datamodule/semantic/tju_dpcss_m0_official_ezsp.yaml"
  "configs/experiment/partition/tju_dpcss_m0_official_ezsp.yaml"
  "configs/experiment/semantic/tju_dpcss_m0_official_ezsp.yaml"
  "src/datasets/tju_dpcss.py"
  "src/datasets/tju_dpcss_config.py"
  "src/datamodules/tju_dpcss.py"
  "src/metrics/tju_dpcss.py"
  "experiments/tju_dpcss_m0_v003m_pctile3/EXPERIMENT_RECORD_20260710.md"
  "experiments/tju_dpcss_m0_v003m_pctile3/CODEX_AUTORUN_PROMPT.md"
  "experiments/tju_dpcss_m0_v003m_pctile3/results/summary.json"
)

missing=0
for file in "${required_files[@]}"; do
  if [[ ! -f "$file" ]]; then
    echo "missing: $file" >&2
    missing=1
  fi
done

if [[ "$missing" -ne 0 ]]; then
  exit 1
fi

bad_artifacts="$(find . -path ./.git -prune -o -type f \( -name '*.las' -o -name '*.laz' -o -name '*.ckpt' -o -name '*.h5' \) -print)"
if [[ -n "$bad_artifacts" ]]; then
  echo "Large/generated artifacts must not be committed:" >&2
  echo "$bad_artifacts" >&2
  exit 1
fi

python -m py_compile scripts/46_export_tju_dpcss_m0_v003m_pctile3_best_test_las.py

echo "M0 v0.03m + pc_tiling=3 package validation passed."
