# TJU-DPCSS M0+intensity 实验记录

## 当前状态

2026-07-11 05:01 CST，M0+intensity 两阶段实验已全部完成：

```text
partition run ID: 2026-07-10_21-03-25
semantic resume run ID: 2026-07-10_21-33-11
state:          COMPLETED
step:           autorun
effective max_epochs: 800
stage_a_test_miou: 47.75355529785156
stage_b_test_miou: 55.208892822265625
```

状态文件：

```text
logs/m0_plus_intensity_autorun/2026-07-10_21-33-11/status.txt
```

总启动日志：

```text
logs/m0_plus_intensity_autorun/launcher_20260710.log
```

详细结果总结：

```text
experiments/tju_dpcss_m0_plus_intensity/TJU-DPCSS_M0+intensity两阶段实验结果总结_20260711.md
```

## 进程处理记录

按用户指示，已终止占用 GPU 的 Detectron2 PID `890866`。旧命名的等待 autorun PID `949440` 也先行终止，避免 GPU 释放后按旧名称启动。

旧等待日志未删除，已归档为：

```text
logs/m0_plus_intensity_autorun_cancelled_prelaunch_20260710
```

## 命名规范

展示名统一为：

```text
M0+intensity
```

文件、Hydra、hash、checkpoint 与日志 slug 统一为：

```text
m0_plus_intensity
```

既有 M0 partition H5 hash 保持原名，因为它们是复用的只读基线资产。所有新 semantic H5、checkpoint、日志、LAS 和实验文档均使用 `m0_plus_intensity`。

## 启动前验证

4090 `spt` 环境：

```text
M0+intensity static verification passed
19 passed in 7.34s
```

已验证：

- `partition_hf=[rgb,intensity]`。
- `point_hf=[rgb,intensity]`。
- `num_hf_partition=4`。
- `model.net.point_cnn[0]=4`。
- XYZ 不在 `partition_hf` 中。
- semantic `post_cnn_point_hf=[elevation,rgb]`。
- partition 与 semantic 的 `trainer.max_epochs` 均解析为 800。
- 运行、导出和 autorun 脚本均通过 `bash -n`。
- LAS 最长新字段 `m0_plus_intensity_pred_tju_label` 为 32 字节。
- 四个固定 checkpoint 在启动前均不存在。

## 数据与缓存

原始 LAS 与训练 LAS 均为 13 个。

Stage A：

```text
partition hash: tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0
partition H5:   train=36, val=8, test=8
semantic hash:  tju_dpcss_m0_plus_intensity_v010_semantic_rgbi_r20_pctile2_full16ignore0
semantic H5:    train=0, val=0, test=0 before execution
```

Stage B：

```text
partition hash: tju_dpcss_m0_v003m_pctile3_official_rgb_r20_pctile3_full16ignore0
partition H5:   train=72, val=16, test=16
semantic hash:  tju_dpcss_m0_plus_intensity_v003m_pctile3_semantic_rgbi_r20_pctile3_full16ignore0
semantic H5:    train=0, val=0, test=0 before execution
```

代表样本 intensity 审计：

| voxel | intensity shape | max | nonzero |
| --- | --- | ---: | ---: |
| 0.1 m | `(256137, 1)` | 0.953125 | 250487 |
| 0.03 m | `(1107711, 1)` | 0.9765625 | 1074093 |

## 启动与修复记录

首次新命名 autorun 在 partition smoke 配置组合阶段停止：Hydra 严格模式要求新 trainer key 使用 `+` 追加。该次失败发生在训练前，没有生成固定 checkpoint 或 semantic H5。

已将 smoke 参数修正为：

```text
+trainer.limit_train_batches=1
+trainer.limit_val_batches=1
test=False
```

并加入静态回归检查后重新启动。

第二次 autorun 已完成 150-epoch 上限下的 Stage A partition 训练与测试，但在固定 best checkpoint 时停止。根因是日志中的 checkpoint 路径末尾包含 ANSI 颜色码，旧解析器将颜色码误当成文件名的一部分。该 run 的 best 为 `epoch_119.ckpt`，`test/omiou=90.668212890625`；由于随后将实验最大 epoch 改为 800，该结果只保留为诊断记录，不固定、不用于 semantic。

已改用 Python 正则清除 ANSI 控制序列，并用真实日志验证可准确解析：

```text
logs/train/runs/2026-07-10_20-12-07/checkpoints/epoch_119.ckpt
```

同时增加 `START_AT` 续跑状态机。当前 800-epoch 实验从 `START_AT=stage_a_partition` 重新开始。

当前 800-epoch 启动命令：

```bash
nohup env \
  START_AT=stage_a_partition \
  WAIT_SECONDS=60 \
  PYTHON=/home/cvrsg/anaconda3/envs/spt/bin/python \
  bash scripts/54_autorun_tju_dpcss_m0_plus_intensity_two_stage.sh \
  >> logs/m0_plus_intensity_autorun/launcher_20260710.log \
  2>&1 < /dev/null &
```

### 800-epoch Stage A partition 结果

正式 partition 训练已运行至 epoch 800，best checkpoint 取自：

```text
logs/train/runs/2026-07-10_21-03-35/checkpoints/epoch_319.ckpt
```

固定资产与校验值：

```text
ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_partition.ckpt
SHA256=cdf4736241b8555e178415a472949f6e99d01f836bfabc5494e67f30171f602b
```

partition test 指标：

```text
test/omiou=90.78870391845703
test/ooa=98.21717071533203
test/omacc=94.86744689941406
test/n_sp=84085
test/points_per_superpoint=28.16712760925293
```

### 磁盘与 H5 修复

首次 semantic smoke 在生成 train H5 时因 `/media/cvrsg/DDD` 空间耗尽停止。已执行以下恢复流程：

1. 将 2 组旧 M0 LAS 输出和 3 组旧 M0 semantic H5 先复制到飞牛 NAS，再用 `rsync --dry-run` 独立验证后清理源目录；归档约 26 GB。
2. 保留当前实验复用的 partition H5，不移动、不重建。
3. 使用 `scripts/57_validate_h5_cache.py` 检测到唯一截断文件 `road1-1__TILE_4_OF_4.h5`，仅删除该损坏文件并由预处理自动重建。
4. 从 `START_AT=stage_a_semantic` 续跑，semantic H5 已补齐为 train/val/test=`36/8/8`。
5. 对全部 52 个 semantic H5 逐文件打开并读取所有 dataset 尾部，结果为 `checked=52 failed=0`。
6. 为 Stage A LAS 和 Stage B 预留空间，将不属于当前两阶段 hash 的 `cb8c81ffd8bd5988dc84ee8c39ca474b`、`tju_dpcss_stage1_008m_coarse8_v1`、`tju_dpcss_stage1_008m_coarse8_v2` 共 9 个 train/val/test 目录归档到同一 NAS 根目录。9/9 目录均经独立 `rsync -ani --delete` 验证为零差异后清理源目录，额外释放约 12 GB。

NAS 归档根目录：

```text
/mnt/nas/MapMind/Dataset/TJU-DPCSS v2/EZ-SP_M0_Archive_20260710
```

正式 semantic 运行目录为 `logs/train/runs/2026-07-10_21-40-34`。其 Hydra 有效配置已确认 `trainer.max_epochs=800`，且不含 smoke 使用的 `limit_train_batches` 或 `limit_val_batches`。

第二轮空间恢复后，`/media/cvrsg/DDD` 可用空间由 23 GB 增至 35 GB。当前实验 partition H5 与 semantic H5 数量复核仍分别为 36/8/8 和 36/8/8。

## 早期 Stage A smoke 诊断结果

```text
started:   2026-07-10 20:11:56
completed: 2026-07-10 20:12:04
output:    logs/train/runs/2026-07-10_20-11-59
val/omiou: 87.26439666748047
```

模型摘要显示首个 `Conv3d` 参数量约 `43.9 K`，与 4 通道 RGBI 输入一致。smoke 完成后 autorun 已自动进入正式 partition training。

## 自动执行顺序

```text
Stage A partition smoke
-> Stage A partition full train
-> 固定 partition best + SHA256
-> Stage A semantic smoke / 生成新 semantic H5
-> Stage A semantic full train
-> 固定 semantic best + SHA256
-> Stage A 两景全量 LAS
-> test/miou >= 21.092020 门控
-> Stage B 同构流程
-> Stage B 两景全量 LAS
```

## 最终结果索引

### Stage A

- partition best epoch/path/SHA256：epoch 319，已固定并记录 SHA256
- partition test metrics：已完成，`test/omiou=90.78870391845703`
- semantic cache counts：已生成并通过完整性校验，36/8/8
- semantic best：epoch 549，`test/miou=47.75355529785156`
- semantic checkpoint SHA256：`d3b4a7890711c1b8989824b236e878d50bc4c2b11024148ee9e1279ea07e1b7c`
- 两景 LAS：已生成，coverage=1
- Stage A gate：通过，最低要求 `21.09202003479004`

### Stage B

- partition best：epoch 729，`test/omiou=96.03802490234375`
- partition checkpoint SHA256：`f4502e2ce4579e63c3eb79fab7ea5ded5d8c366d65aa5d061f231946f2d26b69`
- semantic cache counts：72/16/16，`checked=104 failed=0`
- semantic best：epoch 359，`test/miou=55.208892822265625`
- semantic checkpoint SHA256：`e65822d1f5be9dac3df1a01b35d7e39398fbbfc77ff7ae5ba5dff2523d682ce5`
- 两景 LAS：已生成，coverage=1
