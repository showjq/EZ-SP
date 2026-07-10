# TJU-DPCSS M0 v0.03m + pc_tiling=3 实验包

这是当前 TJU-DPCSS M0 实验的独立说明目录。仓库根目录 `README.md` 是主复现手册；本目录保存本次实验相关说明、结果摘要、Codex 自动运行提示词和历史参考文档。

## 文件说明

| file | role |
| --- | --- |
| `EXPERIMENT_RECORD_20260710.md` | 本次已完成实验的参数、run id、checkpoint、指标和 LAS 输出记录 |
| `CODEX_AUTORUN_PROMPT.md` | 交给另一个 Codex 自动部署运行的提示词 |
| `PACKAGE_MANIFEST.md` | 本实验相关核心代码与文档清单 |
| `results/summary.json` | 已完成全量 LAS 导出的 scene/tile/coverage/label histogram 摘要 |
| `results/semantic_metrics.csv` | semantic 训练日志指标表 |
| `README_HANDOFF_4090.md` | 前序 4090 工程交接说明 |
| `TJU-DPCSS_M0官方EZSP实验复现手册_20260709.md` | 0.1 m 官方 M0 复现手册参考 |
| `TJU-DPCSS_M0训练到推理完整实验方案_20260709.md` | M0 从训练到推理的完整流程参考 |

## 一句话流程

在 4090 服务器上把本仓库放到 `$WORKSPACE/code/superpoint_transformer`，准备 `$DATA_ROOT/Instance_label_hier/*-label-hier.las`，然后依次运行：

```bash
bash scripts/48_validate_tju_dpcss_m0_v003m_pctile3_package.sh
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh path_check
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh prepare_raw
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh partition_smoke
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh partition_train
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh semantic_smoke
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh semantic_train
bash scripts/47_run_export_tju_dpcss_m0_v003m_pctile3_las.sh
```

partition 和 semantic 的 best checkpoint 需要在对应训练结束后复制到：

```bash
ckpt/tju_dpcss_m0_v003m_pctile3_official_partition.ckpt
ckpt/tju_dpcss_m0_v003m_pctile3_official_semantic.ckpt
```

完整细节见仓库根目录 `README.md`。
