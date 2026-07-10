# TJU-DPCSS M0+intensity 实验记录

## 当前状态

2026-07-10 20:12 CST，M0+intensity 两阶段实验已在 4090 上开始执行：

```text
autorun run ID: 2026-07-10_20-11-56
state:          RUNNING
step:           stage_a_v010_pctile2_partition_train
autorun PID:    1023833
train PID:      1024246
```

状态文件：

```text
logs/m0_plus_intensity_autorun/2026-07-10_20-11-56/status.txt
```

总启动日志：

```text
logs/m0_plus_intensity_autorun/launcher_20260710.log
```

Stage A 正式 partition 日志：

```text
logs/m0_plus_intensity_autorun/2026-07-10_20-11-56/stage_a_v010_pctile2_partition_train.log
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
19 passed in 6.57s
```

已验证：

- `partition_hf=[rgb,intensity]`。
- `point_hf=[rgb,intensity]`。
- `num_hf_partition=4`。
- `model.net.point_cnn[0]=4`。
- XYZ 不在 `partition_hf` 中。
- semantic `post_cnn_point_hf=[elevation,rgb]`。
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

第二次启动命令：

```bash
nohup env \
  WAIT_SECONDS=60 \
  PYTHON=/home/cvrsg/anaconda3/envs/spt/bin/python \
  bash scripts/54_autorun_tju_dpcss_m0_plus_intensity_two_stage.sh \
  >> logs/m0_plus_intensity_autorun/launcher_20260710.log \
  2>&1 < /dev/null &
```

## Stage A smoke 结果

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

## 待回填结果

### Stage A

- partition best epoch/path/SHA256：运行中
- partition test metrics：运行中
- semantic cache counts：待生成，目标 36/8/8
- semantic best epoch/path/SHA256：待生成
- semantic test metrics：待生成
- 两景 LAS summary：待生成
- Stage A gate：待判定

### Stage B

- partition best epoch/path/SHA256：待生成
- partition test metrics：待生成
- semantic cache counts：待生成，目标 72/16/16
- semantic best epoch/path/SHA256：待生成
- semantic test metrics：待生成
- 两景 LAS summary：待生成
