#!/usr/bin/env bash
set -Eeuo pipefail

WORKSPACE="${WORKSPACE:-/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace}"
PROJECT="${PROJECT:-$WORKSPACE/code/superpoint_transformer}"
PYTHON_BIN="${PYTHON:-/home/cvrsg/anaconda3/envs/spt/bin/python}"
BLOCKER_PID="${BLOCKER_PID:-}"
WAIT_SECONDS="${WAIT_SECONDS:-300}"
STAGE_A_MIN_MIOU="${STAGE_A_MIN_MIOU:-21.09202003479004}"
START_AT="${START_AT:-stage_a_partition}"
RUN_ID="${RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)}"
LOG_ROOT="${LOG_ROOT:-$PROJECT/logs/m0_plus_intensity_autorun/$RUN_ID}"
STATUS_FILE="$LOG_ROOT/status.txt"
TIMELINE_FILE="$LOG_ROOT/timeline.tsv"

STAGE_A_RUNNER="$PROJECT/scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh"
STAGE_B_RUNNER="$PROJECT/scripts/50_run_tju_dpcss_m0_plus_intensity_v003m_pctile3_ezsp.sh"
STAGE_A_EXPORT="$PROJECT/scripts/51_run_export_tju_dpcss_m0_plus_intensity_v010_las.sh"
STAGE_B_EXPORT="$PROJECT/scripts/52_run_export_tju_dpcss_m0_plus_intensity_v003m_pctile3_las.sh"

STAGE_A_PARTITION_CKPT="$PROJECT/ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_partition.ckpt"
STAGE_A_SEMANTIC_CKPT="$PROJECT/ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_semantic.ckpt"
STAGE_B_PARTITION_CKPT="$PROJECT/ckpt/tju_dpcss_m0_plus_intensity_v003m_pctile3_partition.ckpt"
STAGE_B_SEMANTIC_CKPT="$PROJECT/ckpt/tju_dpcss_m0_plus_intensity_v003m_pctile3_semantic.ckpt"

mkdir -p "$LOG_ROOT" "$PROJECT/ckpt"
cd "$PROJECT"

status() {
  local state="$1"
  local step="$2"
  local detail="${3:-}"
  local now
  now="$(date --iso-8601=seconds)"
  printf '%s\t%s\t%s\t%s\n' "$now" "$state" "$step" "$detail" >> "$TIMELINE_FILE"
  printf 'updated=%s\nstate=%s\nstep=%s\ndetail=%s\nrun_id=%s\nlog_root=%s\n' \
    "$now" "$state" "$step" "$detail" "$RUN_ID" "$LOG_ROOT" > "$STATUS_FILE"
  echo "[$now] $state $step $detail"
}

on_error() {
  local rc="$?"
  status "FAILED" "line_$1" "exit_code=$rc"
  exit "$rc"
}
trap 'on_error $LINENO' ERR

run_logged() {
  local step="$1"
  shift
  local log="$LOG_ROOT/${step}.log"
  status "RUNNING" "$step" "log=$log"
  "$@" 2>&1 | tee "$log"
  status "COMPLETED" "$step" "log=$log"
}

extract_best_ckpt() {
  local log="$1"
  local best
  best="$("$PYTHON_BIN" - "$log" <<'PY'
import re
import sys

ansi_escape = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
marker = "Best ckpt path:"
best = None
with open(sys.argv[1], encoding="utf-8", errors="replace") as handle:
    for line in handle:
        clean = ansi_escape.sub("", line).strip()
        if marker in clean:
            best = clean.split(marker, 1)[1].strip()
if best is None:
    raise SystemExit(1)
print(best)
PY
)"
  if [[ -z "$best" || "$best" == "None" || ! -f "$best" ]]; then
    echo "Could not resolve a valid best checkpoint from $log" >&2
    return 1
  fi
  printf '%s\n' "$best"
}

fix_best_ckpt() {
  local train_log="$1"
  local fixed_path="$2"
  local record_prefix="$3"
  local best
  best="$(extract_best_ckpt "$train_log")"
  if [[ -e "$fixed_path" ]]; then
    echo "Refusing to overwrite existing checkpoint: $fixed_path" >&2
    return 1
  fi
  cp --preserve=timestamps "$best" "$fixed_path"
  printf '%s\n' "$best" > "$LOG_ROOT/${record_prefix}_best_source.txt"
  sha256sum "$fixed_path" | tee "$LOG_ROOT/${record_prefix}_fixed.sha256" >&2
  printf '%s\n' "$best"
}

read_test_miou() {
  local run_dir="$1"
  local metrics_csv
  metrics_csv="$(find "$run_dir" -type f -name metrics.csv -print -quit)"
  if [[ -z "$metrics_csv" ]]; then
    echo "No metrics.csv found below $run_dir" >&2
    return 1
  fi
  "$PYTHON_BIN" - "$metrics_csv" <<'PY'
import csv
import sys

path = sys.argv[1]
value = None
with open(path, newline="", encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        cell = row.get("test/miou")
        if cell not in (None, ""):
            value = float(cell)
if value is None:
    raise SystemExit(f"test/miou was not found in {path}")
print(value)
PY
}

gpu_python_busy() {
  nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null \
    | grep -Eiq 'python'
}

wait_for_gpu() {
  if [[ -n "$BLOCKER_PID" ]]; then
    while kill -0 "$BLOCKER_PID" 2>/dev/null; do
      status "WAITING" "gpu_blocker" "pid=$BLOCKER_PID"
      sleep "$WAIT_SECONDS"
    done
  fi
  while gpu_python_busy; do
    status "WAITING" "gpu_python_process" "another Python compute process is active"
    sleep "$WAIT_SECONDS"
  done
  status "READY" "gpu" "no Python compute process detected"
}

require_absent() {
  local path="$1"
  if [[ -e "$path" ]]; then
    echo "M0+intensity output already exists; refusing ambiguous rerun: $path" >&2
    return 1
  fi
}

validate_start_state() {
  case "$START_AT" in
    stage_a_partition)
      require_absent "$STAGE_A_PARTITION_CKPT"
      require_absent "$STAGE_A_SEMANTIC_CKPT"
      require_absent "$STAGE_B_PARTITION_CKPT"
      require_absent "$STAGE_B_SEMANTIC_CKPT"
      ;;
    stage_a_semantic)
      if [[ ! -f "$STAGE_A_PARTITION_CKPT" ]]; then
        echo "START_AT=stage_a_semantic requires $STAGE_A_PARTITION_CKPT" >&2
        return 1
      fi
      require_absent "$STAGE_A_SEMANTIC_CKPT"
      require_absent "$STAGE_B_PARTITION_CKPT"
      require_absent "$STAGE_B_SEMANTIC_CKPT"
      ;;
    *)
      echo "Unsupported START_AT=$START_AT" >&2
      return 2
      ;;
  esac
}

LAST_SEMANTIC_MIOU=""

run_stage() {
  local stage="$1"
  local runner="$2"
  local partition_ckpt="$3"
  local semantic_ckpt="$4"
  local export_script="$5"
  local skip_partition="${6:-false}"

  run_logged "${stage}_path_check" \
    env PYTHON="$PYTHON_BIN" bash "$runner" path_check
  run_logged "${stage}_cache_counts_before" \
    env PYTHON="$PYTHON_BIN" bash "$runner" cache_counts

  if [[ "$skip_partition" == "true" ]]; then
    status "SKIPPED" "${stage}_partition" "resume checkpoint=$partition_ckpt"
  else
    run_logged "${stage}_partition_smoke" \
      env PYTHON="$PYTHON_BIN" bash "$runner" partition_smoke \
        +trainer.limit_train_batches=1 +trainer.limit_val_batches=1 test=False

    run_logged "${stage}_partition_train" \
      env PYTHON="$PYTHON_BIN" bash "$runner" partition_train

    local partition_best
    partition_best="$(fix_best_ckpt \
      "$LOG_ROOT/${stage}_partition_train.log" \
      "$partition_ckpt" \
      "${stage}_partition")"
    status "FIXED" "${stage}_partition_checkpoint" "$partition_best -> $partition_ckpt"
  fi

  run_logged "${stage}_semantic_smoke" \
    env PYTHON="$PYTHON_BIN" bash "$runner" semantic_smoke \
      +trainer.limit_train_batches=1 +trainer.limit_val_batches=1 test=False
  run_logged "${stage}_cache_counts_after_semantic" \
    env PYTHON="$PYTHON_BIN" bash "$runner" cache_counts

  run_logged "${stage}_semantic_train" \
    env PYTHON="$PYTHON_BIN" bash "$runner" semantic_train

  local semantic_best semantic_run_dir
  semantic_best="$(fix_best_ckpt \
    "$LOG_ROOT/${stage}_semantic_train.log" \
    "$semantic_ckpt" \
    "${stage}_semantic")"
  status "FIXED" "${stage}_semantic_checkpoint" "$semantic_best -> $semantic_ckpt"

  semantic_run_dir="$(dirname "$(dirname "$semantic_best")")"
  LAST_SEMANTIC_MIOU="$(read_test_miou "$semantic_run_dir")"
  printf '%s\n' "$LAST_SEMANTIC_MIOU" > "$LOG_ROOT/${stage}_test_miou.txt"
  status "METRIC" "${stage}_semantic_test_miou" "$LAST_SEMANTIC_MIOU"

  run_logged "${stage}_full_scene_las" \
    env PYTHON="$PYTHON_BIN" bash "$export_script"
}

stage_a_gate_passes() {
  "$PYTHON_BIN" - "$LAST_SEMANTIC_MIOU" "$STAGE_A_MIN_MIOU" <<'PY'
import sys

actual = float(sys.argv[1])
minimum = float(sys.argv[2])
if actual < minimum:
    raise SystemExit(
        f"Stage A gate failed: test/miou={actual:.6f} < {minimum:.6f}")
print(f"Stage A gate passed: test/miou={actual:.6f} >= {minimum:.6f}")
PY
}

main() {
  cat > "$LOG_ROOT/manifest.txt" <<EOF
run_id=$RUN_ID
workspace=$WORKSPACE
project=$PROJECT
python=$PYTHON_BIN
blocker_pid=$BLOCKER_PID
wait_seconds=$WAIT_SECONDS
stage_a_min_miou=$STAGE_A_MIN_MIOU
start_at=$START_AT
stage_a_partition_ckpt=$STAGE_A_PARTITION_CKPT
stage_a_semantic_ckpt=$STAGE_A_SEMANTIC_CKPT
stage_b_partition_ckpt=$STAGE_B_PARTITION_CKPT
stage_b_semantic_ckpt=$STAGE_B_SEMANTIC_CKPT
EOF

  status "STARTED" "autorun" "run_id=$RUN_ID"
  validate_start_state
  wait_for_gpu

  local skip_stage_a_partition="false"
  if [[ "$START_AT" == "stage_a_semantic" ]]; then
    skip_stage_a_partition="true"
  fi

  run_stage \
    "stage_a_v010_pctile2" \
    "$STAGE_A_RUNNER" \
    "$STAGE_A_PARTITION_CKPT" \
    "$STAGE_A_SEMANTIC_CKPT" \
    "$STAGE_A_EXPORT" \
    "$skip_stage_a_partition"

  stage_a_gate_passes | tee "$LOG_ROOT/stage_a_gate.txt"
  status "PASSED" "stage_a_gate" "test_miou=$LAST_SEMANTIC_MIOU minimum=$STAGE_A_MIN_MIOU"

  run_stage \
    "stage_b_v003m_pctile3" \
    "$STAGE_B_RUNNER" \
    "$STAGE_B_PARTITION_CKPT" \
    "$STAGE_B_SEMANTIC_CKPT" \
    "$STAGE_B_EXPORT"

  status "COMPLETED" "autorun" "stage_b_test_miou=$LAST_SEMANTIC_MIOU"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
