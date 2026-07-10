# TJU-DPCSS M0+intensity 早期 Intensity 融合完整训练与推理方案

## 1. 实验目的

本实验记为 `M0+intensity`。目标是在 TJU-DPCSS 的官方 EZ-SP 对齐基线 M0 上，仅增加一个受控变量：将激光反射强度 `intensity` 与 RGB 一起输入 partition 和 semantic 共享的 PointStage 稀疏点编码器，检验 intensity 对超点划分和语义分割的贡献。

实验采用两阶段分辨率：

| 阶段 | voxel | pc_tiling | 对照基线 |
| --- | ---: | ---: | --- |
| Stage A | 0.1 m | 2 | M0 0.1 m / pc_tiling=2 |
| Stage B | 0.03 m | 3 | M0 0.03 m / pc_tiling=3 |

必须先完成 Stage A 并通过门控，再执行 Stage B。不同 voxel 的结果不得相互作为 intensity 消融对照。

## 2. 唯一科学变量

M0：

```yaml
partition_hf:
  - rgb
```

M0+intensity：

```yaml
partition_hf:
  - rgb
  - intensity
```

因此共享编码器输入由 3 维变为 4 维：

```text
RGB [N,3] + intensity [N,1]
              |
              v
data.x [N,4] -> PointStage SparseCNN 4 -> 32 -> 32 -> 32
```

XYZ 仍保存在 `data.pos`，只承担稀疏卷积坐标、邻域与几何位置作用，不拼入 `data.x`。语义阶段的 CNN 后特征保持：

```yaml
post_cnn_point_hf:
  - elevation
  - rgb
```

禁止在主实验中再次后拼接 intensity，避免同一变量被重复输入。

## 3. 保持不变的设置

- 数据集：TJU-DPCSS v2，13 个带层级标签的 LAS 场景。
- 划分：Split-A，场景级切分。
- 标签口径：`full16_ignore0`。
- 原始 TJU 标签 0 为 ignore；原始标签 1..16 映射为训练 ID 0..15。
- partition CNN：`4 -> 32 -> 32 -> 32`，仅输入维度由 3 改为 4。
- partition 最大 epoch：150；验证频率：每 10 epoch；FP32。
- semantic 最大 epoch：200；验证频率：每 10 epoch；FP32。
- semantic CNN 从本阶段 partition best 初始化，`freeze_cnn=False`。
- loss、学习率、weight decay、SPT 宽度、采样半径和图参数与 M0 完全一致。
- intensity 使用 LAS reader 已写入 H5 的 `[0,1]` 归一化值。
- 主实验不增加 intensity jitter、dropout、直方图均衡、对数变换或全局标准化。
- 单卡 RTX 4090 24 GB，不启用混合精度。

Split-A：

| split | 场景 |
| --- | --- |
| train | road1-1, road1-3, road1-4, road1-5, road2-2, road3-1-1, road3-2-2, road3-3, road3-4 |
| val | road2-1, road3-1-2 |
| test | road1-2, road3-2-1 |

## 4. H5 与 checkpoint 复用边界

### 4.1 可以复用

M0 partition H5 已包含 `pos`、`rgb`、`intensity`、标签和映射字段，因此 M0+intensity partition 阶段直接复用：

| 阶段 | partition hash | 预期 train/val/test |
| --- | --- | --- |
| A | `tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0` | 36/8/8 |
| B | `tju_dpcss_m0_v003m_pctile3_official_rgb_r20_pctile3_full16ignore0` | 72/16/16 |

复用方式是让 datamodule 指向原 hash，不复制、不重命名、不重新生成。

### 4.2 不可复用

- M0 partition checkpoint 的首层输入为 3 通道，不能加载到 M0+intensity 4 通道模型。
- M0 semantic H5 的层级结构由 RGB-only partition CNN 生成，不能用于真实 M0+intensity。
- M0 semantic checkpoint 同时存在首层维度和层级分布不匹配，不能复用。

M0+intensity 必须从头训练新 partition，使用新 partition best 生成新 semantic H5，再训练新 semantic 模型。

## 5. 服务器环境

默认 4090 环境：

```text
SSH alias: 4090
WORKSPACE: /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace
PROJECT:   /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/code/superpoint_transformer
DATA_ROOT: /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/TJU-DPCSS
PYTHON:    /home/cvrsg/anaconda3/envs/spt/bin/python
RAW:       /media/cvrsg/DDD/EZSP/TJU-DPCSS v2
GPU:       NVIDIA RTX 4090 24 GB
```

连接并进入项目：

```bash
ssh 4090
cd /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/code/superpoint_transformer
source /home/cvrsg/anaconda3/etc/profile.d/conda.sh
conda activate spt
```

`server_env_4090.sh` 存在时，运行器会自动读取其中的环境变量。

## 6. 核心代码

| 文件 | 作用 |
| --- | --- |
| `configs/datamodule/partition/tju_dpcss_m0_plus_intensity_ezsp.yaml` | partition 输入由 RGB 改为 RGBI |
| `configs/datamodule/semantic/tju_dpcss_m0_plus_intensity_ezsp.yaml` | 新 partition ckpt、新 semantic hash、保留 elevation+RGB 后拼接 |
| `configs/experiment/partition/tju_dpcss_m0_plus_intensity_ezsp.yaml` | M0+intensity partition 训练设置 |
| `configs/experiment/semantic/tju_dpcss_m0_plus_intensity_ezsp.yaml` | M0+intensity semantic 训练设置 |
| `scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh` | Stage A 运行器 |
| `scripts/50_run_tju_dpcss_m0_plus_intensity_v003m_pctile3_ezsp.sh` | Stage B 包装器 |
| `scripts/51_run_export_tju_dpcss_m0_plus_intensity_v010_las.sh` | Stage A 全量 LAS 导出 |
| `scripts/52_run_export_tju_dpcss_m0_plus_intensity_v003m_pctile3_las.sh` | Stage B 全量 LAS 导出 |
| `scripts/53_verify_tju_dpcss_m0_plus_intensity_static.py` | 快速静态校验 |
| `scripts/54_autorun_tju_dpcss_m0_plus_intensity_two_stage.sh` | 等待 GPU 后自动执行两阶段、固定 best 并实施 Stage A 门控 |

## 7. 启动前检查

```bash
cd /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/code/superpoint_transformer

/home/cvrsg/anaconda3/envs/spt/bin/python \
  scripts/53_verify_tju_dpcss_m0_plus_intensity_static.py

/home/cvrsg/anaconda3/envs/spt/bin/python \
  -m pytest tests/test_tju_dpcss.py -q

bash -n scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh
bash -n scripts/50_run_tju_dpcss_m0_plus_intensity_v003m_pctile3_ezsp.sh
bash -n scripts/51_run_export_tju_dpcss_m0_plus_intensity_v010_las.sh
bash -n scripts/52_run_export_tju_dpcss_m0_plus_intensity_v003m_pctile3_las.sh
```

检查 Stage A 路径和缓存：

```bash
bash scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh path_check
bash scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh cache_counts
```

启动前必须确认：

- 原始/训练 LAS 均为 13 个。
- Stage A partition cache 为 36/8/8。
- Stage A semantic cache 在首次运行前应为 0/0/0，或来自同一 M0+intensity partition checkpoint 的可追溯缓存。
- Hydra 测试解析得到 `partition_hf=[rgb,intensity]`、`num_hf_partition=4`、`point_cnn[0]=4`。

若 GPU 正被其他任务占用，可后台排队执行全流程：

```bash
mkdir -p logs/m0_plus_intensity_autorun

nohup env \
  BLOCKER_PID=<current_gpu_pid> \
  WAIT_SECONDS=300 \
  PYTHON=/home/cvrsg/anaconda3/envs/spt/bin/python \
  bash scripts/54_autorun_tju_dpcss_m0_plus_intensity_two_stage.sh \
  > logs/m0_plus_intensity_autorun/launcher.log 2>&1 < /dev/null &
```

查看状态：

```bash
cat logs/m0_plus_intensity_autorun/*/status.txt
tail -f logs/m0_plus_intensity_autorun/launcher.log
```

autorun 不会覆盖已存在的 M0+intensity 固定 checkpoint；发现同名文件会直接停止。Stage A 完成后，它从 semantic `metrics.csv` 读取 `test/miou`，只有达到 `21.09202003479004` 才执行 Stage B。

## 8. Stage A：0.1 m / pc_tiling=2

### 8.1 partition smoke

```bash
bash scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh partition_smoke \
  trainer.limit_train_batches=1 \
  trainer.limit_val_batches=1 \
  test=False
```

通过标准：无 missing-key、shape mismatch、NaN 或 OOM；日志中的首层输入维度为 4。

### 8.2 partition 正式训练

```bash
bash scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh partition_train
```

训练结束后，以程序输出的 `Best ckpt path` 为准。固定 checkpoint：

```bash
mkdir -p ckpt
cp logs/train/runs/<partition_run_id>/checkpoints/<best_epoch>.ckpt \
  ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_partition.ckpt

sha256sum ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_partition.ckpt
```

必须记录：run ID、best epoch、`val/omiou`、test partition 指标、源 checkpoint、固定路径、SHA256。

### 8.3 semantic smoke 与 semantic H5 生成

```bash
bash scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh semantic_smoke \
  trainer.limit_train_batches=1 \
  trainer.limit_val_batches=1 \
  test=False
```

semantic 预处理会加载固定的 M0+intensity partition checkpoint，并生成：

```text
tju_dpcss_m0_plus_intensity_v010_semantic_rgbi_r20_pctile2_full16ignore0
```

检查：

```bash
bash scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh cache_counts
```

新 semantic H5 必须达到 36/8/8。若 cache 在失败的 smoke 中只生成了一部分，必须先核对配置和 checkpoint 来源；禁止在未确认来源时删除或继续混用。

### 8.4 semantic 正式训练

```bash
bash scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh semantic_train
```

固定 semantic best：

```bash
cp logs/train/runs/<semantic_run_id>/checkpoints/<best_epoch>.ckpt \
  ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_semantic.ckpt

sha256sum ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_semantic.ckpt
```

必须记录 test mIoU、OA、mAcc、loss、16 类 IoU、tail/critical/boundary 指标及 checkpoint SHA256。

### 8.5 Stage A 全量 LAS 推理

```bash
bash scripts/51_run_export_tju_dpcss_m0_plus_intensity_v010_las.sh
```

输出：

```text
outputs/m0_plus_intensity_v010_pctile2_best_full_scene_las/
  road1-2_m0_plus_intensity_best_pred.las
  road3-2-1_m0_plus_intensity_best_pred.las
  summary.json
```

LAS 新增字段：

- `m0_plus_intensity_pred_train_id`：训练 ID 0..15。
- `m0_plus_intensity_pred_tju_label`：原始 TJU 标签 1..16。
- `m0_plus_intensity_pred_red`、`m0_plus_intensity_pred_green`、`m0_plus_intensity_pred_blue`：预测颜色。

两个场景的 `coverage_min` 和 `coverage_max` 都必须为 1，missing、duplicated、unfilled 都必须为 0。

## 9. Stage A 晋级门槛

Stage A 必须同时满足：

1. 两个 M0+intensity Hydra 配置测试通过，首层为 4 通道。
2. partition cache 仍为 36/8/8，未改写 M0 文件。
3. 新 semantic cache 为 36/8/8。
4. partition 与 semantic 正式训练无 NaN、shape mismatch、OOM、missing-key。
5. 生成完整 test 指标和 per-class IoU。
6. 两个测试场景全量 LAS 覆盖严格为 1。
7. M0+intensity 0.1 semantic test mIoU 相比 M0 0.1 的 24.0920 不得下降超过 3.0 个百分点。

若 mIoU 小于 21.0920，停止 Stage B，依次检查：H5 intensity 非零性、特征顺序、归一化、partition hash、semantic hash、checkpoint 首层维度、seed 与 M0 一致性。

## 10. Stage B：0.03 m / pc_tiling=3

Stage B 仅在 Stage A 通过后执行。命令与 Stage A 一一对应：

```bash
bash scripts/50_run_tju_dpcss_m0_plus_intensity_v003m_pctile3_ezsp.sh path_check
bash scripts/50_run_tju_dpcss_m0_plus_intensity_v003m_pctile3_ezsp.sh cache_counts

bash scripts/50_run_tju_dpcss_m0_plus_intensity_v003m_pctile3_ezsp.sh partition_smoke \
  trainer.limit_train_batches=1 trainer.limit_val_batches=1 test=False

bash scripts/50_run_tju_dpcss_m0_plus_intensity_v003m_pctile3_ezsp.sh partition_train
```

固定 partition best：

```bash
cp logs/train/runs/<partition_run_id>/checkpoints/<best_epoch>.ckpt \
  ckpt/tju_dpcss_m0_plus_intensity_v003m_pctile3_partition.ckpt
sha256sum ckpt/tju_dpcss_m0_plus_intensity_v003m_pctile3_partition.ckpt
```

继续 semantic：

```bash
bash scripts/50_run_tju_dpcss_m0_plus_intensity_v003m_pctile3_ezsp.sh semantic_smoke \
  trainer.limit_train_batches=1 trainer.limit_val_batches=1 test=False

bash scripts/50_run_tju_dpcss_m0_plus_intensity_v003m_pctile3_ezsp.sh cache_counts

bash scripts/50_run_tju_dpcss_m0_plus_intensity_v003m_pctile3_ezsp.sh semantic_train
```

Stage B partition 与 semantic cache 必须分别为 72/16/16。固定 semantic best：

```bash
cp logs/train/runs/<semantic_run_id>/checkpoints/<best_epoch>.ckpt \
  ckpt/tju_dpcss_m0_plus_intensity_v003m_pctile3_semantic.ckpt
sha256sum ckpt/tju_dpcss_m0_plus_intensity_v003m_pctile3_semantic.ckpt
```

全量导出：

```bash
bash scripts/52_run_export_tju_dpcss_m0_plus_intensity_v003m_pctile3_las.sh
```

输出目录：

```text
outputs/m0_plus_intensity_v003m_pctile3_best_full_scene_las
```

发生 OOM 时先确认实际生效的是 `voxel=0.03, pc_tiling=3`，以及没有误用 `pc_tiling=2`。不得自动改变精度、batch、模型宽度、采样设置或 voxel；任何恢复实验必须单独命名。

## 11. 指标与比较

### 11.1 partition

- `test/omiou`
- `test/ooa`
- `test/omacc`
- `test/n_sp`
- `test/points_per_superpoint`

### 11.2 semantic

- `test/miou`，主指标。
- `test/oa`。
- `test/macc`。
- `test/loss`。
- 16 类 per-class IoU。
- tail classes mean IoU。
- critical classes mean IoU。
- boundary 指标。

成对基线：

| 阶段 | M0 semantic test mIoU | M0+intensity 比较对象 |
| --- | ---: | --- |
| A | 24.092020 | M0+intensity 0.1 / pc_tiling=2 |
| B | 46.874863 | M0+intensity 0.03 / pc_tiling=3 |

报告差值使用 `M0+intensity - M0` 的绝对百分点。若差值绝对值小于 1.0，需要为 M0 和 M0+intensity 各补两个 seed，再对均值与波动做结论；单次结果不得宣称 intensity 有稳定增益。

## 12. 结果归档

每个阶段至少保存：

```text
run_id
exact_command
effective_hydra_overrides
partition_hash_and_counts
semantic_hash_and_counts
partition_best_source_path
partition_fixed_path
partition_sha256
semantic_best_source_path
semantic_fixed_path
semantic_sha256
partition_test_metrics
semantic_test_metrics
per_class_metrics
gpu_and_cuda_version
las_summary_json
```

大文件 `.h5`、`.ckpt`、`.las`、`logs/`、`outputs/` 不提交 Git。仓库只提交代码、配置、命令、结果摘要、SHA256 和可复现说明。

## 13. 最终复现检查表

- [ ] M0 资产保持只读且 SHA 未变化。
- [ ] `partition_hf=[rgb,intensity]`。
- [ ] `point_hf=[rgb,intensity]`。
- [ ] `num_hf_partition=4`。
- [ ] `model.net.point_cnn[0]=4`。
- [ ] XYZ 未加入 `partition_hf`。
- [ ] `post_cnn_point_hf=[elevation,rgb]`。
- [ ] Stage A partition/semantic cache 为 36/8/8。
- [ ] Stage A 两个 checkpoint 已固定并记录 SHA256。
- [ ] Stage A test 指标与两景 LAS 已生成，coverage=1。
- [ ] Stage A 门控通过后才启动 Stage B。
- [ ] Stage B partition/semantic cache 为 72/16/16。
- [ ] Stage B 两个 checkpoint 已固定并记录 SHA256。
- [ ] Stage B test 指标与两景 LAS 已生成，coverage=1。
- [ ] 结果仅与同 voxel、同 pc_tiling 的 M0 成对比较。
- [ ] 小于 1.0 点的差异已标注需要额外 seed。
