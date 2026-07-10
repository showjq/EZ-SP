# Package Manifest

本清单列出 TJU-DPCSS M0 v0.03m + pc_tiling=3 复现实验所需的核心文件。仓库中的模型训练产物、缓存、LAS 输出不应提交。

## Core Source

- `src/datasets/tju_dpcss.py`
- `src/datasets/tju_dpcss_config.py`
- `src/datamodules/tju_dpcss.py`
- `src/metrics/tju_dpcss.py`
- `src/transforms/sampling.py`
- `src/transforms/partition.py`
- `src/utils/output_semantic.py`
- `src/utils/output_partition.py`

## Configs

- `configs/datamodule/semantic/tju_dpcss_m0_official.yaml`
- `configs/datamodule/partition/tju_dpcss_m0_official_ezsp.yaml`
- `configs/datamodule/semantic/tju_dpcss_m0_official_ezsp.yaml`
- `configs/experiment/partition/tju_dpcss_m0_official_ezsp.yaml`
- `configs/experiment/semantic/tju_dpcss_m0_official_ezsp.yaml`
- `configs/model/partition/default_ezsp.yaml`
- `configs/model/semantic/spt-3.yaml`
- `configs/model/semantic/_point_cnn.yaml`

## Scripts

- `scripts/41_run_tju_dpcss_m0_official_ezsp.sh`
- `scripts/42_verify_tju_dpcss_m0_official_static.py`
- `scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh`
- `scripts/46_export_tju_dpcss_m0_v003m_pctile3_best_test_las.py`
- `scripts/47_run_export_tju_dpcss_m0_v003m_pctile3_las.sh`
- `scripts/48_validate_tju_dpcss_m0_v003m_pctile3_package.sh`

## Docs And Results

- `README.md`
- `docs/upstream/SUPERPOINT_TRANSFORMER_README.md`
- `experiments/tju_dpcss_m0_v003m_pctile3/README.md`
- `experiments/tju_dpcss_m0_v003m_pctile3/EXPERIMENT_RECORD_20260710.md`
- `experiments/tju_dpcss_m0_v003m_pctile3/CODEX_AUTORUN_PROMPT.md`
- `experiments/tju_dpcss_m0_v003m_pctile3/SHA256SUMS.txt`
- `experiments/tju_dpcss_m0_v003m_pctile3/results/summary.json`
- `experiments/tju_dpcss_m0_v003m_pctile3/results/semantic_metrics.csv`

## Excluded Artifacts

以下文件必须留在服务器工作区，不进入 GitHub：

- `ckpt/*.ckpt`
- `outputs/**/*.las`
- `outputs/**/*.laz`
- `logs/**`
- `$DATA_ROOT/processed/**/*.h5`
- `$DATA_ROOT/Instance_label_hier/*.las`

本次已生成但未提交的 LAS：

- `outputs/m0_v003m_pctile3_best_full_scene_las_20260710/road1-2_m0_best_pred.las`
- `outputs/m0_v003m_pctile3_best_full_scene_las_20260710/road3-2-1_m0_best_pred.las`
