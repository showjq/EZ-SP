# TJU-DPCSS M0 官方 EZ-SP 对齐实验复现手册

日期：2026-07-09  
实验名：`M0-official-r20-rgb-pctile2-full16ignore0`  
目标：让新的研究成员或另一个 Codex 拿到本文档后，可以在 4090 服务器上复现 TJU-DPCSS 接入官方 EZ-SP 的 M0 baseline，包括数据准备、预处理、两阶段训练、结果保存、指标汇总和排错。

## 0. 本文档的实验边界

M0 是一个 official-aligned baseline。它的任务不是追求当前最高分，而是尽量复现官方 EZ-SP 在 KITTI-360 上的处理方式，只把数据集替换为 TJU-DPCSS，并做必要的路径、标签、划分和显存适配。

M0 主链路固定为：

```text
TJU-DPCSS scene-level LAS
-> EZ-SP Dataset 直接读取 LAS
-> EZ-SP pre_transform 生成 H5/NAG cache
-> partition CNN 训练
-> 固定 partition checkpoint
-> semantic SPT 训练
-> 从 metrics.csv、checkpoints、测试输出中汇总结果
```

本实验不采用旧的 `50 m x 50 m overlap tile -> NPZ -> 训练入口` 作为 M0 主数据处理路线。旧 tile 方案只可用于类别统计、可视化、长尾区域定位或后续 M1-M3 数据分析，不能进入 M0 official-aligned baseline 的训练与评价主链路。

M0 不启用以下增强：

```text
RGB + intensity + XYZ 输入
TJU street prior
PA-SASP 辅助头
长尾 class-balanced sampler
50m x 50m NPZ tile
Stage1 coarse8 两阶段训练口径
```

## 1. 一句话复现实验

在 4090 服务器上进入 EZ-SP 项目目录，确认 13 个 TJU-DPCSS LAS 已放入 `TJU-DPCSS/Instance_label_hier`，运行 `scripts/41_run_tju_dpcss_m0_official_ezsp.sh` 依次完成 `path_check`、`prepare_raw`、`partition_smoke`、`partition_train`、复制 partition checkpoint、`semantic_smoke`、`semantic_train`，最后用 `cache_counts`、`metrics.csv`、`checkpoints` 和测试输出汇总结果。

## 2. 固定实验口径

### 2.1 数据划分

使用 Split-A，按 scene-level 划分，避免同一路段局部 tile 泄漏到不同 split。

| split | scene |
|---|---|
| train | `road1-1`, `road1-3`, `road1-4`, `road1-5`, `road2-2`, `road3-1-1`, `road3-2-2`, `road3-3`, `road3-4` |
| val | `road2-1`, `road3-1-2` |
| test | `road1-2`, `road3-2-1` |

Split-A 的设计目的：

- 训练集保留长尾类学习基础，尤其是座椅、交通锥、柱墩、井盖、电箱等。
- 测试集覆盖标线、路沿、杆、井盖、电箱、座椅、交通锥、柱墩、道路隔离带等测绘关键类。
- 验证集用于早停、学习率选择和配置调试，最终结论以 test 为主。

### 2.2 标签口径

使用 `label_mode=full16_ignore0`。

原始 `tju_label=0` 是过滤/背景类，不作为有效语义类训练和评价。M0 将它映射为 ignore：

```text
raw tju_label=0      -> y=16 ignore
raw tju_label=1..16  -> y=0..15
num_classes          -> 16
ignore_index         -> 16
```

有效类别映射：

| M0 y | 原 tju_label | class_name |
|---:|---:|---|
| 0 | 1 | road |
| 1 | 2 | sidewalk |
| 2 | 3 | road_marking |
| 3 | 4 | curb |
| 4 | 5 | fence |
| 5 | 6 | building |
| 6 | 7 | pole |
| 7 | 8 | tree |
| 8 | 9 | non_map_object |
| 9 | 10 | manhole |
| 10 | 11 | electric_box |
| 11 | 12 | seat |
| 12 | 13 | traffic_cone |
| 13 | 14 | bollard |
| 14 | 15 | power_line |
| 15 | 16 | road_divider |
| 16 | 0 | ignore/background |

指标子集也必须使用迁移后的 0-15 类别空间：

```text
Tail:     [9, 10, 11, 12, 13]
Critical: [2, 3, 6, 9, 10, 11, 12, 13, 15]
Boundary: [2, 3, 4, 15]
```

如果使用旧的 full17 口径，即 `tju_label=0 -> y=0 background`，只能标注为 `M0-legacy-label17`，不能作为 official-aligned 主结果。

### 2.3 官方 EZ-SP 对齐参数

固定参数：

```yaml
voxel: 0.1
sample_graph_r: 20
sample_graph_k: 4
sample_graph_max_nodes: 10000
sample_graph_cylindrical: true
sample_graph_disjoint: true
pc_tiling: 2
xy_tiling: null
partition_hf: [rgb]
post_cnn_point_hf: [elevation, rgb]
instance: false
num_classes: 16
ignore_index: 16
```

说明：

- 官方 KITTI-360 配置使用 RGB 作为 partition CNN 输入，semantic 阶段在 CNN 后加入 elevation 和 RGB。M0 保持这一点。
- 官方 KITTI-360 的 `sample_graph_r` 常用 50 m；TJU-DPCSS 街景扫描密度更高，M0 固定为 20 m。
- 官方 KITTI-360 可不设置 `pc_tiling`；TJU 单 scene 点数很大，4090 24GB 上使用官方内置 `pc_tiling=2` 做显存适配。它会让每个 scene 递归二分为 4 个 sample，不是手写 50 m 网格 tile。

## 3. 服务器与工作区

### 3.1 连接方式

优先使用已有 SSH alias：

```bash
ssh 4090
```

如果 alias 在 IPv6 localhost 上失败，可从本机使用 IPv4 直连：

```bash
ssh -4 -p 7000 cvrsg@127.0.0.1
```

### 3.2 4090 固定路径

```text
服务器：cvrsg-4090
用户：cvrsg
GPU：NVIDIA GeForce RTX 4090 24GB
workspace：/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace
代码目录：/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/code/superpoint_transformer
原始数据：/media/cvrsg/DDD/EZSP/TJU-DPCSS v2
训练数据：/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/TJU-DPCSS
H5 cache：/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/TJU-DPCSS/processed
环境脚本：/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/server_env_4090.sh
Python 环境：/home/cvrsg/anaconda3/envs/spt
```

每次实验先执行：

```bash
source /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/server_env_4090.sh
cd /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/code/superpoint_transformer
```

## 4. 本地补丁包与远端部署

本地交接目录：

```text
D:\CVRSG\DATA\EZ-SP\M0_baseline_workspace_4090
```

M0 补丁包：

```text
tju_dpcss_m0_official_patch_20260709.tar.gz
SHA256: 0CF9833C92812F378F56AC34F06C78249191C3A2F069A5AEB5E2E890572DF9FE
```

如果远端代码还没有部署补丁，从本机上传：

```powershell
scp -4 -P 7000 D:\CVRSG\DATA\EZ-SP\M0_baseline_workspace_4090\tju_dpcss_m0_official_patch_20260709.tar.gz cvrsg@127.0.0.1:/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/
scp -4 -P 7000 D:\CVRSG\DATA\EZ-SP\M0_baseline_workspace_4090\tju_dpcss_m0_official_patch_20260709.sha256.txt cvrsg@127.0.0.1:/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/
```

远端解压：

```bash
WORKSPACE=/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace
PROJECT=$WORKSPACE/code/superpoint_transformer
cd "$WORKSPACE"
sha256sum tju_dpcss_m0_official_patch_20260709.tar.gz
cat tju_dpcss_m0_official_patch_20260709.sha256.txt
tar -xzf tju_dpcss_m0_official_patch_20260709.tar.gz -C "$PROJECT"
chmod +x "$PROJECT/scripts/41_run_tju_dpcss_m0_official_ezsp.sh"
chmod +x "$PROJECT/scripts/42_verify_tju_dpcss_m0_official_static.py"
```

补丁包含或修改的关键文件：

```text
src/datasets/tju_dpcss_config.py
src/datasets/tju_dpcss.py
tests/test_tju_dpcss.py
configs/datamodule/semantic/tju_dpcss_m0_official.yaml
configs/datamodule/partition/tju_dpcss_m0_official_ezsp.yaml
configs/datamodule/semantic/tju_dpcss_m0_official_ezsp.yaml
configs/experiment/partition/tju_dpcss_m0_official_ezsp.yaml
configs/experiment/semantic/tju_dpcss_m0_official_ezsp.yaml
scripts/41_run_tju_dpcss_m0_official_ezsp.sh
scripts/42_verify_tju_dpcss_m0_official_static.py
```

## 5. 部署后静态验证

进入项目目录：

```bash
source /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/server_env_4090.sh
cd /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/code/superpoint_transformer
```

运行：

```bash
python scripts/42_verify_tju_dpcss_m0_official_static.py
python -m pytest tests/test_tju_dpcss.py -q
```

预期：

```text
M0 static verification passed
16 passed
```

静态验证检查内容：

- `full16_ignore0` 标签映射存在且正确。
- `raw tju_label=0 -> 16 ignore`，`1..16 -> 0..15`。
- `sample_graph_r=20`。
- `pc_tiling=2`，`xy_tiling=null`。
- `partition_hf=[rgb]`，不含 intensity 或 pos。
- partition 和 semantic 使用不同的 `custom_hash`。
- semantic 使用 `post_cnn_point_hf=[elevation, rgb]`。

## 6. 原始数据准备

### 6.1 路径检查

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh path_check
```

预期至少出现：

```text
raw LAS: 13
training LAS: 13
```

### 6.2 复制原始 LAS

如果 `training LAS` 缺失或不是 13，运行：

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh prepare_raw
```

该命令会把：

```text
/media/cvrsg/DDD/EZSP/TJU-DPCSS v2/*-label-hier.las
```

复制到：

```text
/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/TJU-DPCSS/Instance_label_hier/
```

训练入口只读取 `TJU-DPCSS/Instance_label_hier` 和 `TJU-DPCSS/processed`。旧方案中的 `tju_dpcss_ezsp/tiles` 不参与 M0 训练。

## 7. 预处理逻辑

EZ-SP 的预处理不是预先手写 NPZ tile，而是在 dataset/datamodule 的 `prepare_data()` 和 `pre_transform` 中完成。M0 的预处理包括：

```text
1. 读取 scene-level LAS。
2. 应用 Split-A。
3. 将 raw tju_label 映射为 full16_ignore0。
4. 使用 voxel=0.1 体素化和官方 transform。
5. 使用 pc_tiling=2 将每个 scene 切为 4 个官方 sample。
6. partition 阶段生成 DataBatch cache。
7. semantic 阶段加载 partition checkpoint，生成 NAG/semantic cache。
```

注意 partition cache 和 semantic cache 的结构不同，必须使用两个 hash：

```text
partition hash:
tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0

semantic hash:
tju_dpcss_m0_official_semantic_rgb_r20_pctile2_full16ignore0
```

如果两阶段共用同一个 hash，semantic 会误读 partition 阶段的 `DataBatch` cache，出现类似：

```text
Unsupported semantic batch type <class 'torch_geometric.data.batch.DataBatch'>
```

因此不要手动把 semantic 的 `custom_hash` 改成 partition hash。

## 8. H5 cache 数量与检查

Split-A 有 9/2/2 个 scene。`pc_tiling=2` 后每个 scene 生成 4 个 sample，因此每个 hash 的预期数量为：

```text
train 36
val 8
test 8
```

检查命令：

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh cache_counts
```

预期输出形式：

```text
partition train 36 /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/TJU-DPCSS/processed/train/tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0
partition val 8 /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/TJU-DPCSS/processed/val/tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0
partition test 8 /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/TJU-DPCSS/processed/test/tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0
semantic train 36 /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/TJU-DPCSS/processed/train/tju_dpcss_m0_official_semantic_rgb_r20_pctile2_full16ignore0
semantic val 8 /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/TJU-DPCSS/processed/val/tju_dpcss_m0_official_semantic_rgb_r20_pctile2_full16ignore0
semantic test 8 /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/TJU-DPCSS/processed/test/tju_dpcss_m0_official_semantic_rgb_r20_pctile2_full16ignore0
```

如果看到旧的 `train 288 / val 64 / test 64`，说明命中了旧 baseline 的 `pc_tiling=5` 或旧 cache，不是 M0。

## 9. Partition 阶段

### 9.1 快速 smoke

建议先做最小链路验证：

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh partition_smoke \
  +trainer.limit_train_batches=1 \
  +trainer.limit_val_batches=1 \
  +trainer.limit_test_batches=0
```

不要写成 `trainer.limit_train_batches=1`。当前 Hydra 配置是 struct 模式，这些字段需要用 `+trainer...` 新增。

smoke 成功的判断：

- 能完成预处理。
- 能完成 1 个 train batch。
- 能完成 1 个 val batch。
- 日志中出现 `val/omiou`。
- `logs/train/runs/<date_time>/checkpoints/epoch_000.ckpt` 存在。

已验证的 smoke 结果示例：

```text
partition cache: train 36, val 8, test 8
val/omiou: 85.49591064453125
best checkpoint: logs/train/runs/2026-07-09_18-25-35/checkpoints/epoch_000.ckpt
```

这里的 `val/omiou` 只是 smoke 的链路指标，不作为论文或正式实验结果。

### 9.2 正式训练

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh partition_train
```

默认配置：

```yaml
experiment: partition/tju_dpcss_m0_official_ezsp
optimized_metric: val/omiou
trainer.max_epochs: 150
trainer.check_val_every_n_epoch: 10
trainer.precision: 32
trainer.devices: 1
model.optimizer.lr: 5e-4
model.partition_criterion.adaptive_sampling_ratio: 0.7
```

如果需要临时缩短验证周期：

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh partition_train \
  trainer.check_val_every_n_epoch=5
```

如果显存不足，优先调整：

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh partition_train \
  datamodule.sample_graph_max_nodes=8000
```

### 9.3 固定 partition checkpoint

semantic 阶段需要固定路径：

```text
ckpt/tju_dpcss_m0_official_partition.ckpt
```

正式训练完成后，找到 best partition checkpoint：

```bash
ls -lt logs/train/runs/*/checkpoints/*.ckpt | head
```

复制选中的 checkpoint：

```bash
mkdir -p ckpt
cp /path/to/best_partition.ckpt ckpt/tju_dpcss_m0_official_partition.ckpt
```

记录 SHA256：

```bash
sha256sum ckpt/tju_dpcss_m0_official_partition.ckpt
```

如果只是为了跑 semantic smoke，可临时使用 partition smoke 的 `epoch_000.ckpt`，但实验记录必须写清楚它不是正式 partition 结果。

## 10. Semantic 阶段

### 10.1 前置检查

确认 partition checkpoint 存在：

```bash
test -f ckpt/tju_dpcss_m0_official_partition.ckpt
sha256sum ckpt/tju_dpcss_m0_official_partition.ckpt
```

### 10.2 快速 smoke

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh semantic_smoke \
  +trainer.limit_train_batches=1 \
  +trainer.limit_val_batches=1 \
  +trainer.limit_test_batches=0
```

smoke 成功的判断：

- 日志中显示加载了 `ckpt/tju_dpcss_m0_official_partition.ckpt`。
- semantic cache 使用 `tju_dpcss_m0_official_semantic_rgb_r20_pctile2_full16ignore0`。
- 能完成 1 个 train batch。
- 能完成 1 个 val batch。
- 日志中出现 `val/miou`、`val/oa`、`val/macc` 和逐类 IoU。

已验证的 smoke 结果示例：

```text
semantic cache: train 36, val 8, test 8
val/miou: 2.1794989109039307
val/oa: 11.155
val/macc: 5.325
```

该数值只表示链路跑通，不代表正式 M0 性能。

### 10.3 正式训练

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh semantic_train
```

默认配置：

```yaml
experiment: semantic/tju_dpcss_m0_official_ezsp
optimized_metric: val/miou
trainer.max_epochs: 200
trainer.check_val_every_n_epoch: 10
trainer.precision: 32
trainer.devices: 1
model.optimizer.lr: 0.005
model.optimizer.weight_decay: 1e-4
model.criterion: WeightedFocalLoss(gamma=2)
model.net.no_ffn: true
model.train_cnn_from_scratch: false
model.freeze_cnn: false
```

如果需要保守起步：

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh semantic_train \
  trainer.check_val_every_n_epoch=5 \
  datamodule.sample_graph_max_nodes=8000
```

如果想先不跑 test，只训练和验证：

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh semantic_train \
  test=False
```

默认 `configs/train.yaml` 中 `test: True`，训练结束后会用 best checkpoint 进入 testing。若 test 在 DDP 或显存上不稳定，可先 `test=False` 完成训练，再单独组织评估。

## 11. 日志、权重与结果保存

### 11.1 训练日志目录

Hydra/Lightning 默认输出在项目目录下：

```text
logs/train/runs/<YYYY-MM-DD_HH-MM-SS>/
```

典型结构：

```text
logs/train/runs/<run_time>/
  .hydra/
    config.yaml
    hydra.yaml
    overrides.yaml
  checkpoints/
    epoch_*.ckpt
    last.ckpt
  tju_dpcss_m0_official_partition/version_0/metrics.csv
  tju_dpcss_m0_official_semantic/version_0/metrics.csv
```

实际 CSV 子目录取决于 `logger.csv.name`。wrapper 中的 smoke 会设置：

```text
tju_dpcss_m0_official_partition_smoke
tju_dpcss_m0_official_semantic_smoke
```

正式训练会设置：

```text
tju_dpcss_m0_official_partition
tju_dpcss_m0_official_semantic
```

### 11.2 快速查找最新 run

```bash
ls -lt logs/train/runs | head
find logs/train/runs -name metrics.csv | sort | tail
find logs/train/runs -path '*checkpoints/*.ckpt' | sort | tail
```

### 11.3 提取 best validation 行

```bash
python - <<'PY'
import csv
from pathlib import Path

metrics_files = sorted(Path("logs/train/runs").glob("**/metrics.csv"))
for path in metrics_files[-10:]:
    rows = list(csv.DictReader(path.open()))
    val_rows = [r for r in rows if r.get("val/miou")]
    if not val_rows:
        continue
    best = max(val_rows, key=lambda r: float(r["val/miou"]))
    print(path)
    print(best)
PY
```

partition 阶段用 `val/omiou`，semantic 阶段用 `val/miou`。

### 11.4 建议实验归档目录

正式训练完成后，把关键信息汇总到一个稳定目录，不要只依赖 Hydra 临时目录：

```text
logs/m0_official_r20_rgb_pctile2_full16ignore0/
  00_environment.txt
  01_path_check.txt
  02_static_verify.txt
  03_partition_smoke.log
  04_partition_train.log
  05_partition_ckpt.sha256
  06_semantic_smoke.log
  07_semantic_train.log
  08_cache_counts.txt
  09_best_checkpoints.txt
  10_val_metrics_summary.csv
  11_test_metrics_summary.csv
  12_per_class_metrics.csv
  README.md
```

生成目录：

```bash
RUN_ARCHIVE=/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/logs/m0_official_r20_rgb_pctile2_full16ignore0
mkdir -p "$RUN_ARCHIVE"
```

保存环境：

```bash
{
  date
  hostname
  whoami
  git rev-parse HEAD || true
  python --version
  nvidia-smi
} > "$RUN_ARCHIVE/00_environment.txt"
```

保存 cache 数量：

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh cache_counts > "$RUN_ARCHIVE/08_cache_counts.txt"
```

保存 checkpoint 校验：

```bash
sha256sum ckpt/tju_dpcss_m0_official_partition.ckpt > "$RUN_ARCHIVE/05_partition_ckpt.sha256"
```

## 12. 指标口径

### 12.1 训练过程中已有指标

EZ-SP 训练日志中应至少保存：

```text
train/loss
val/loss
val/miou
val/oa
val/macc
val/iou_road
val/iou_sidewalk
...
val/iou_road_divider
val/miou_best
val/oa_best
val/macc_best
```

M0 主表至少报告：

```text
3d_miou
3d_macc
3d_oa
3d_per_class_iou
```

其中 `3d_miou` 对应训练日志中的 `val/miou` 或 test 阶段 `test/miou`。所有数值默认按 `[0, 100]` 百分数记录，因为当前 EZ-SP 日志中 `val/miou=2.179` 表示 2.179%，不是 0.02179。

### 12.2 从 EVALUATION_METRICS_GUIDE 继承的扩展指标

如果要形成论文级结果表，建议在 M0 主结果外扩展：

```text
3d_precision / 3d_recall / 3d_f1
3d_fwiou
3d_tail_miou
3d_small_object_iou
3d_critical_recall_macro
3d_critical_recall_micro
3d_boundary_iou
3d_bfscore
3d_assd
3d_dp_node_keep_rate
3d_dp_compression_ratio
3d_dp_relative_node_ratio
3d_dp_mean_deviation
3d_line_rms
```

注意这些扩展指标并不一定已由当前 EZ-SP 训练脚本直接输出。未实现时在结果 JSON 中写 `null`，不要写 0。

### 12.3 M0 指标配置

所有评估必须记录：

```json
{
  "scope": "3d",
  "num_classes": 16,
  "ignore_index": 16,
  "average_policy": "present_class",
  "eval_point_source": "voxelized_or_h5_level0",
  "label_mode": "full16_ignore0",
  "class_names": [
    "road",
    "sidewalk",
    "road_marking",
    "curb",
    "fence",
    "building",
    "pole",
    "tree",
    "non_map_object",
    "manhole",
    "electric_box",
    "seat",
    "traffic_cone",
    "bollard",
    "power_line",
    "road_divider"
  ],
  "tail_class_ids": [9, 10, 11, 12, 13],
  "critical_class_ids": [2, 3, 6, 9, 10, 11, 12, 13, 15],
  "boundary_class_ids": [2, 3, 4, 15],
  "boundary_delta": 0.20,
  "bf_tolerance": 0.20,
  "distance_unit": "meter"
}
```

### 12.4 逐类结果 CSV

建议字段：

```text
split,stage,run_dir,checkpoint,class_id,class_name,present,iou,precision,recall,f1,is_tail,is_critical,is_boundary
```

M0 class_id 必须使用 0-15 的新类别空间。报告中如需给读者展示原始 TJU 类别号，可额外加 `raw_tju_label=class_id+1`。

## 13. 正式复现顺序

以下是推荐的完整执行顺序。

### Step 1：进入环境

```bash
ssh 4090
source /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/server_env_4090.sh
cd /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/code/superpoint_transformer
```

### Step 2：验证代码

```bash
python scripts/42_verify_tju_dpcss_m0_official_static.py
python -m pytest tests/test_tju_dpcss.py -q
```

### Step 3：检查数据

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh path_check
```

如果 `training LAS` 不是 13：

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh prepare_raw
```

### Step 4：跑 partition smoke

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh partition_smoke \
  +trainer.limit_train_batches=1 \
  +trainer.limit_val_batches=1 \
  +trainer.limit_test_batches=0
```

### Step 5：正式训练 partition

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh partition_train
```

训练结束后复制 best checkpoint：

```bash
mkdir -p ckpt
cp /path/to/best_partition.ckpt ckpt/tju_dpcss_m0_official_partition.ckpt
sha256sum ckpt/tju_dpcss_m0_official_partition.ckpt
```

### Step 6：跑 semantic smoke

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh semantic_smoke \
  +trainer.limit_train_batches=1 \
  +trainer.limit_val_batches=1 \
  +trainer.limit_test_batches=0
```

### Step 7：正式训练 semantic

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh semantic_train
```

如果要避免训练结束后自动 test：

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh semantic_train test=False
```

### Step 8：检查 cache 和结果

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh cache_counts
find logs/train/runs -name metrics.csv | sort | tail
find logs/train/runs -path '*checkpoints/*.ckpt' | sort | tail
```

### Step 9：归档

```bash
RUN_ARCHIVE=/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/logs/m0_official_r20_rgb_pctile2_full16ignore0
mkdir -p "$RUN_ARCHIVE"
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh cache_counts > "$RUN_ARCHIVE/08_cache_counts.txt"
find logs/train/runs -name metrics.csv | sort > "$RUN_ARCHIVE/metrics_files.txt"
find logs/train/runs -path '*checkpoints/*.ckpt' | sort > "$RUN_ARCHIVE/checkpoint_files.txt"
```

## 14. 已完成的 4090 链路验证记录

截至 2026-07-09，4090 上已经完成以下验证：

```text
静态校验：M0 static verification passed
单元测试：16 passed
path_check：raw LAS 13，training LAS 13
partition smoke：完成 1 train batch + 1 val batch
semantic smoke：完成 1 train batch + 1 val batch
partition cache：train 36 / val 8 / test 8
semantic cache：train 36 / val 8 / test 8
```

已验证 smoke 的重要结论：

- `sample_graph_r=20` 链路可运行。
- `full16_ignore0` 标签映射可运行。
- partition 和 semantic 双 hash 是必要的。
- `pc_tiling=2` 生成数量符合 Split-A 预期。
- 当前 smoke 指标不能作为正式实验指标。

## 15. 常见问题与排查

### 15.1 SSH alias 不稳定

如果 `ssh 4090` 解析到 IPv6 localhost 或连接失败，用：

```bash
ssh -4 -p 7000 cvrsg@127.0.0.1
```

### 15.2 找不到原始 LAS

运行：

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh path_check
```

如果 `raw LAS` 不是 13，先检查：

```bash
ls "/media/cvrsg/DDD/EZSP/TJU-DPCSS v2"/*-label-hier.las | wc -l
```

如果 `raw LAS` 是 13 但 `training LAS` 不是 13，运行：

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh prepare_raw
```

### 15.3 cache 数量不对

M0 预期每个 hash：

```text
train 36
val 8
test 8
```

如果是 288/64/64，说明使用了旧 baseline cache。检查：

```bash
grep -R "pc_tiling" configs/datamodule/semantic/tju_dpcss_m0_official.yaml
grep -R "custom_hash" configs/datamodule/semantic/tju_dpcss_m0_official*.yaml
```

### 15.4 semantic 读到 DataBatch

报错形态：

```text
Unsupported semantic batch type <class 'torch_geometric.data.batch.DataBatch'>
```

原因通常是 semantic 误用了 partition hash。确认：

```bash
grep -R "custom_hash" configs/datamodule/semantic/tju_dpcss_m0_official*.yaml
```

必须是：

```text
tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0
tju_dpcss_m0_official_semantic_rgb_r20_pctile2_full16ignore0
```

### 15.5 Hydra override 报 struct 错误

如果对 `trainer.limit_train_batches` 报错，使用 `+trainer.limit_train_batches=1`。这是因为该字段不在当前配置结构里，需要显式新增。

### 15.6 缺少 partition checkpoint

semantic 阶段如果报：

```text
Missing M0 partition checkpoint
```

检查：

```bash
ls -lh ckpt/tju_dpcss_m0_official_partition.ckpt
```

如果没有，先跑完 partition，或临时复制 partition smoke checkpoint：

```bash
mkdir -p ckpt
cp logs/train/runs/<partition_run>/checkpoints/epoch_000.ckpt ckpt/tju_dpcss_m0_official_partition.ckpt
```

正式实验必须使用正式 partition train 选出的 best checkpoint。

### 15.7 CUDA OOM

优先级：

```text
1. datamodule.sample_graph_max_nodes=8000
2. datamodule.dataloader.batch_size=1
3. pc_tiling=3
4. trainer.precision=16-mixed
```

不要把 M0 主入口退回 50 m NPZ tile。若必须改 `pc_tiling`，实验名必须同步改为例如 `pctile3`，结果不能和 `pctile2` 混写。

### 15.8 SampleSegments 或 super_index 错误

可先做定位：

```bash
bash scripts/41_run_tju_dpcss_m0_official_ezsp.sh semantic_smoke \
  datamodule.sample_segment_by_size=False \
  +trainer.limit_train_batches=1 \
  +trainer.limit_val_batches=1 \
  +trainer.limit_test_batches=0
```

该 override 只用于定位。若纳入正式 M0，必须在实验记录中明确说明。

## 16. 复现实验验收清单

完成 M0 正式实验后，至少应能给出以下证据：

```text
[ ] 代码 commit 或补丁 SHA256
[ ] 4090 环境记录
[ ] 13 个 raw LAS 和 13 个 training LAS
[ ] Split-A 场景清单
[ ] full16_ignore0 标签映射说明
[ ] partition hash 与 semantic hash
[ ] partition cache 数量 36/8/8
[ ] semantic cache 数量 36/8/8
[ ] partition smoke 日志
[ ] partition 正式训练日志
[ ] partition best checkpoint 路径与 SHA256
[ ] semantic smoke 日志
[ ] semantic 正式训练日志
[ ] semantic best checkpoint 路径与 SHA256
[ ] val/test metrics.csv
[ ] per-class IoU 汇总
[ ] 未计算扩展指标的 null 原因
```

## 17. 与其他文档的关系

本文档是 M0 复现手册，优先级高于旧 50m tile 方案中的 M0 描述。

可参考但不能覆盖本文档口径的资料：

```text
EZ-SP/M0_baseline_workspace_4090/README_HANDOFF.md
docs/plans/EVALUATION_METRICS_GUIDE.md
docs/plans/TJU-DPCSS_M0官方EZSP对齐实验方案.md
docs/plans/TJU-DPCSS_EZ-SP数据集划分与Tile预处理方案（旧）.md
EZ-SP/M0_baseline_workspace_4090/M0_official_4090部署与验证说明_20260709.md
```

其中：

- `README_HANDOFF.md` 主要是旧 TJU-DPCSS v2 RGBIXYZ baseline 的工程交接文档。
- `EVALUATION_METRICS_GUIDE.md` 提供指标定义和结果 schema，M0 需要按 `full16_ignore0` 类别空间重写 class ids。
- `TJU-DPCSS_M0官方EZSP对齐实验方案.md` 是 M0 设计方案。
- `TJU-DPCSS_EZ-SP数据集划分与Tile预处理方案（旧）.md` 中的 Split-A 可以沿用，但 50m tile 主链路不进入 M0。
- `M0_official_4090部署与验证说明_20260709.md` 是部署和 smoke 的简版说明，本文档是更完整的复现手册。

