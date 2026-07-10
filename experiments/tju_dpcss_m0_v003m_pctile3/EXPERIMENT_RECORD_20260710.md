# TJU-DPCSS M0 v0.03m + pc_tiling=3 实验执行记录

执行日期：2026-07-09 至 2026-07-10  
远程机器：4090 工作站  
远程项目目录：`/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/code/superpoint_transformer`

## 实验口径

本实验基于 M0 官方 EZ-SP 对齐复现实验继续执行。相对 0.1 m M0 基线，本次目标是验证更细体素下采样：

- `datamodule.voxel=0.03`
- `datamodule.pc_tiling=3`

说明：严格使用 `voxel=0.03 + pc_tiling=2` 时，semantic `PretrainedCNN` cache 阶段在 4090 24 GB 上发生显存 OOM。因此本次按确认后的方案使用 `pc_tiling=3`，其余模型结构、Split-A 划分、标签口径、训练流程和评估方法保持 M0 官方对齐方案不变。

## 运行入口与 Hash

远程运行入口：

- `scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh`
- `scripts/46_export_tju_dpcss_m0_v003m_pctile3_best_test_las.py`
- `scripts/47_run_export_tju_dpcss_m0_v003m_pctile3_las.sh`

Cache hash：

- partition：`tju_dpcss_m0_v003m_pctile3_official_rgb_r20_pctile3_full16ignore0`
- semantic：`tju_dpcss_m0_v003m_pctile3_official_semantic_rgb_r20_pctile3_full16ignore0`

Cache 数量：

| stage | train | val | test |
| --- | ---: | ---: | ---: |
| partition | 72 | 16 | 16 |
| semantic | 72 | 16 | 16 |

## Partition 阶段

Smoke run：

- run dir：`logs/train/runs/2026-07-09_23-43-06`
- smoke `val/omiou`：`95.22770690917969`

Full train：

- run dir：`logs/train/runs/2026-07-10_00-01-08`
- best checkpoint：`logs/train/runs/2026-07-10_00-01-08/checkpoints/epoch_109.ckpt`
- fixed checkpoint：`ckpt/tju_dpcss_m0_v003m_pctile3_official_partition.ckpt`
- SHA256：`92293e1bb930771c74e8d2fc744cabc0de444fed0bc5d8c677fb45203e238175`

Partition test metrics：

| metric | value |
| --- | ---: |
| `test/omiou` | 95.19682312011719 |
| `test/ooa` | 98.8613510131836 |
| `test/omacc` | 97.2752914428711 |
| `test/n_sp` | 897852 |
| `test/points_per_superpoint` | 24.524566650390625 |

## Semantic 阶段

Smoke run：

- run dir：`logs/train/runs/2026-07-10_00-07-11`
- semantic cache 完整生成：train 72 / val 16 / test 16
- 结论：`voxel=0.03 + pc_tiling=3` 可在 4090 24 GB 上完成 semantic 预处理。

Full train：

- run dir：`logs/train/runs/2026-07-10_00-28-17`
- 训练停止原因：`max_epochs=200 reached`
- 训练脚本恢复的 best checkpoint：`logs/train/runs/2026-07-10_00-28-17/checkpoints/epoch_119.ckpt`
- fixed checkpoint：`ckpt/tju_dpcss_m0_v003m_pctile3_official_semantic.ckpt`
- SHA256：`7b0d9b744aeb417c3225b6b99580a2b6d0d34288f2e83417380f8ec421afb9a4`

Semantic test metrics：

| metric | value |
| --- | ---: |
| `test/miou` | 46.87486267089844 |
| `test/oa` | 84.11165618896484 |
| `test/macc` | 60.372154235839844 |
| `test/loss` | 0.14208655059337616 |

Class IoU：

| class | IoU |
| --- | ---: |
| road | 83.39381408691406 |
| sidewalk | 68.39205932617188 |
| road_marking | 36.935264587402344 |
| curb | 39.32191848754883 |
| fence | 70.14018249511719 |
| building | 47.82137680053711 |
| pole | 40.80472183227539 |
| tree | 89.04334259033203 |
| non_map_object | 68.353271484375 |
| manhole | 0.000001 |
| electric_box | 0.9741634130477905 |
| seat | 76.84310913085938 |
| traffic_cone | 1.3924885988235474 |
| bollard | 30.697111129760742 |
| power_line | 48.62749099731445 |
| road_divider | 47.2574348449707 |

注意：`metrics.csv` 是宽表，包含 train / val / test / partition 多组字段，直接 `tail` 宽表时容易误读列位。最终 best checkpoint 与 test metrics 以训练脚本输出的 `Best ckpt path` 和 test table 为准。

## Full-scene LAS 推理导出

远程输出目录：

- `outputs/m0_v003m_pctile3_best_full_scene_las_20260710`

LAS 输出：

| scene | file | points | coverage | size |
| --- | --- | ---: | --- | ---: |
| `road1-2` | `road1-2_m0_best_pred.las` | 60,364,040 | `1-1` | 2,293,836,133 bytes |
| `road3-2-1` | `road3-2-1_m0_best_pred.las` | 69,788,910 | `1-1` | 3,210,291,869 bytes |

导出 LAS extra dimensions：

- `m0_pred_train_id`
- `m0_pred_tju_label`
- `m0_pred_red`
- `m0_pred_green`
- `m0_pred_blue`

标签映射：

- train id：`0..15`
- TJU label：`1..16`
- `m0_pred_tju_label = m0_pred_train_id + 1`

## 当前结论

`voxel=0.03 + pc_tiling=2` 在 4090 上无法稳定完成 semantic cache，主要受 `PretrainedCNN` 稀疏卷积 kernel map 显存峰值限制。

`voxel=0.03 + pc_tiling=3` 已完整跑通：

- partition smoke / full train / test
- semantic smoke / full train / test
- 两个 Split-A 测试场景 full-scene LAS 推理导出

该实验在 test split 上的 semantic `mIoU` 为 `46.87486267089844`，高于此前 0.1 m M0 实验的 test `mIoU=38.67877197265625`。
