# TJU-DPCSS M0 EZ-SP Reproduction Package

本仓库是当前版本 TJU-DPCSS M0 实验的可复现代码包。代码主体来自 EZ-SP / Superpoint Transformer 工程快照，并加入了 TJU-DPCSS Split-A、官方 EZ-SP 对齐预处理、M0 baseline 训练脚本，以及本次已跑通的 `voxel=0.03 m + pc_tiling=3` 全流程复现实验入口。

目标是让另一个开发者或另一个 Codex 拿到本仓库后，可以在 4090 服务器上按本文档完成部署、数据预处理、partition 训练、semantic 训练、测试评估和两个测试场景的全量 LAS 推理导出。

## 当前交付内容

核心代码入口：

- `src/datasets/tju_dpcss.py`：TJU-DPCSS LAS 读取、切分、缓存、标签映射入口。
- `src/datasets/tju_dpcss_config.py`：Split-A / Split-B 场景划分、16 类训练标签口径、类别颜色和评估子集。
- `src/datamodules/tju_dpcss.py`：TJU-DPCSS datamodule。
- `src/metrics/tju_dpcss.py`：TJU-DPCSS 相关指标。
- `configs/datamodule/partition/tju_dpcss_m0_official_ezsp.yaml`：M0 partition 官方 EZ-SP 对齐输入。
- `configs/datamodule/semantic/tju_dpcss_m0_official_ezsp.yaml`：M0 semantic 官方 EZ-SP 对齐输入。
- `configs/experiment/partition/tju_dpcss_m0_official_ezsp.yaml`：M0 partition 实验配置。
- `configs/experiment/semantic/tju_dpcss_m0_official_ezsp.yaml`：M0 semantic 实验配置。
- `scripts/41_run_tju_dpcss_m0_official_ezsp.sh`：M0 官方 0.1 m / `pc_tiling=2` 原始复现入口。
- `scripts/42_verify_tju_dpcss_m0_official_static.py`：M0 配置静态检查脚本。
- `scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh`：本次实验入口，只把下采样改为 `0.03`，并把 `pc_tiling` 改为 `3`。
- `scripts/46_export_tju_dpcss_m0_v003m_pctile3_best_test_las.py`：使用 best checkpoint 对 Split-A 两个测试场景做全量推理并写出 LAS。
- `scripts/47_run_export_tju_dpcss_m0_v003m_pctile3_las.sh`：LAS 导出封装入口。
- `scripts/48_validate_tju_dpcss_m0_v003m_pctile3_package.sh`：交付包快速完整性检查。

实验说明与结果摘要：

- `experiments/tju_dpcss_m0_v003m_pctile3/README.md`：本实验的独立 README。
- `experiments/tju_dpcss_m0_v003m_pctile3/EXPERIMENT_RECORD_20260710.md`：本次已完成实验记录。
- `experiments/tju_dpcss_m0_v003m_pctile3/CODEX_AUTORUN_PROMPT.md`：交给 Codex 自动部署运行时可直接使用的提示词。
- `experiments/tju_dpcss_m0_v003m_pctile3/PACKAGE_MANIFEST.md`：包内核心文件清单。
- `experiments/tju_dpcss_m0_v003m_pctile3/results/summary.json`：全量 LAS 推理导出的 JSON 摘要。
- `experiments/tju_dpcss_m0_v003m_pctile3/results/semantic_metrics.csv`：semantic 训练日志中的指标表。

原始 Superpoint Transformer README 已保留在 `docs/upstream/SUPERPOINT_TRANSFORMER_README.md`。

## 实验定义

本次 M0 实验遵守“只改一个地方”的最初约束：以官方 EZ-SP 对齐版 M0 为基线，核心模型、标签口径、Split-A 划分、训练命令和评估方法保持不变；将体素下采样从 `0.1 m` 改为 `0.03 m`。由于严格使用 `voxel=0.03 + pc_tiling=2` 在 4090 24 GB 上会在 semantic `PretrainedCNN` cache 阶段触发显存 OOM，本次经确认将 `pc_tiling` 从 `2` 改为 `3`，其余设置保持 M0 方案一致。

最终实验参数：

- 数据集：TJU-DPCSS v1，LAS 层级实例标注文件。
- 划分：Split-A。
- 训练标签：原始 TJU 标签 `1..16` 映射为训练 ID `0..15`，原始标签 `0` 忽略。
- LAS 输出标签：`m0_pred_tju_label = m0_pred_train_id + 1`，因此输出仍可回到 TJU 原始标签 `1..16`。
- partition 输入：RGB，高频半径与官方 EZ-SP M0 配置一致。
- semantic 输入：pretrained partition CNN 特征，post-CNN point features 为 elevation + RGB。
- 下采样：`datamodule.voxel=0.03`。
- tile：`datamodule.pc_tiling=3`，每个场景沿主轴切为 `2^3=8` 个 tile。
- partition cache hash：`tju_dpcss_m0_v003m_pctile3_official_rgb_r20_pctile3_full16ignore0`。
- semantic cache hash：`tju_dpcss_m0_v003m_pctile3_official_semantic_rgb_r20_pctile3_full16ignore0`。

Split-A 场景：

| split | scenes |
| --- | --- |
| train | `road1-1`, `road1-3`, `road1-4`, `road1-5`, `road2-2`, `road3-1-1`, `road3-2-2`, `road3-3`, `road3-4` |
| val | `road2-1`, `road3-1-2` |
| test | `road1-2`, `road3-2-1` |

在 `pc_tiling=3` 下，预期缓存数量为：

| stage | train | val | test |
| --- | ---: | ---: | ---: |
| partition | 72 | 16 | 16 |
| semantic | 72 | 16 | 16 |

## 推荐服务器布局

本实验在如下 4090 工作区布局下跑通：

```bash
/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace
├── code
│   └── superpoint_transformer
├── TJU-DPCSS
│   ├── Instance_label_hier
│   └── processed
└── server_env_4090.sh
```

默认路径由脚本内环境变量控制：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `WORKSPACE` | `/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace` | 实验工作区根目录 |
| `PROJECT` | `$WORKSPACE/code/superpoint_transformer` | 本仓库在服务器上的位置 |
| `DATA_ROOT` | `$WORKSPACE/TJU-DPCSS` | 训练数据根目录 |
| `RAW_SOURCE` | `/media/cvrsg/DDD/EZSP/TJU-DPCSS v2` | 原始 `*-label-hier.las` 所在目录 |
| `EZSP_SERVER_ENV` | `$WORKSPACE/server_env_4090.sh` | 服务器环境初始化脚本，可选 |
| `PYTHON` | `python` | 训练环境中的 Python |

如果服务器路径不同，不需要改代码，运行前覆盖环境变量即可：

```bash
export WORKSPACE=/your/workspace
export PROJECT=$WORKSPACE/code/superpoint_transformer
export DATA_ROOT=$WORKSPACE/TJU-DPCSS
export RAW_SOURCE="/your/raw/TJU-DPCSS v2"
```

## 数据准备

原始数据目录需要包含 13 个 TJU-DPCSS Split-A 相关场景的层级实例标注 LAS 文件，命名格式为：

```bash
road1-1-label-hier.las
road1-2-label-hier.las
...
road3-4-label-hier.las
```

检查路径与 GPU：

```bash
cd /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/code/superpoint_transformer
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh path_check
```

把原始 LAS 复制到训练数据目录：

```bash
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh prepare_raw
```

预期复制后目录为：

```bash
$DATA_ROOT/Instance_label_hier/*-label-hier.las
```

## 环境安装

如果服务器已经有前序 M0 实验环境，优先复用该环境，并在 `server_env_4090.sh` 中激活它。本实验实际使用 PyTorch/CUDA 环境、Hydra、PyTorch Lightning、torch-geometric、FRNN、laspy 等依赖。

从新服务器部署时，可先参考：

```bash
cd /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/code/superpoint_transformer
bash install.sh
```

如果需要 TorchSparse，可运行：

```bash
bash install.sh with_torchsparse
```

建议在服务器环境脚本中至少设置：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate spt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_CUDA_ARCH_LIST=8.9
```

注意：依赖安装需要联网和编译 CUDA 扩展，第一次部署耗时较长。若已有 4090 workspace，直接复用旧环境最稳。

## 快速完整性检查

在正式训练前，先检查交付包没有缺核心入口，也没有误提交大文件：

```bash
bash scripts/48_validate_tju_dpcss_m0_v003m_pctile3_package.sh
```

这个检查会验证核心文件存在、确认仓库中没有 `.las/.laz/.ckpt/.h5` 训练产物，并对 LAS 导出脚本做 Python 语法编译检查。

## 训练与评估流程

以下命令均在服务器仓库根目录执行：

```bash
cd /media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/code/superpoint_transformer
```

### 1. partition smoke

```bash
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh partition_smoke
```

该命令会触发 partition 阶段预处理缓存。完成后检查缓存数量：

```bash
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh cache_counts
```

预期 partition 为 `train=72, val=16, test=16`。

### 2. partition full train

```bash
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh partition_train
```

训练结束后，查看终端输出中的 `Best ckpt path`，并复制为固定名称：

```bash
mkdir -p ckpt
cp logs/train/runs/<partition_run_id>/checkpoints/<best_epoch>.ckpt \
  ckpt/tju_dpcss_m0_v003m_pctile3_official_partition.ckpt
```

本次已完成实验对应：

```bash
cp logs/train/runs/2026-07-10_00-01-08/checkpoints/epoch_109.ckpt \
  ckpt/tju_dpcss_m0_v003m_pctile3_official_partition.ckpt
```

### 3. semantic smoke

```bash
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh semantic_smoke
```

该命令会使用 partition checkpoint 生成 semantic 阶段 pretrained CNN feature cache。完成后检查缓存数量：

```bash
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh cache_counts
```

预期 semantic 也为 `train=72, val=16, test=16`。

### 4. semantic full train

```bash
bash scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh semantic_train
```

训练结束后，查看终端输出中的 `Best ckpt path`，并复制为固定名称：

```bash
cp logs/train/runs/<semantic_run_id>/checkpoints/<best_epoch>.ckpt \
  ckpt/tju_dpcss_m0_v003m_pctile3_official_semantic.ckpt
```

本次已完成实验对应：

```bash
cp logs/train/runs/2026-07-10_00-28-17/checkpoints/epoch_119.ckpt \
  ckpt/tju_dpcss_m0_v003m_pctile3_official_semantic.ckpt
```

### 5. 全量测试场景 LAS 导出

确认两个固定 checkpoint 存在：

```bash
ls -lh ckpt/tju_dpcss_m0_v003m_pctile3_official_partition.ckpt
ls -lh ckpt/tju_dpcss_m0_v003m_pctile3_official_semantic.ckpt
```

执行导出：

```bash
bash scripts/47_run_export_tju_dpcss_m0_v003m_pctile3_las.sh
```

输出目录：

```bash
outputs/m0_v003m_pctile3_best_full_scene_las_20260710
```

每个 LAS 会新增以下 extra dimensions：

- `m0_pred_train_id`：训练标签 `0..15`。
- `m0_pred_tju_label`：TJU 标签 `1..16`。
- `m0_pred_red`、`m0_pred_green`、`m0_pred_blue`：按类别颜色写出的预测颜色。

## 本次已完成实验结果

partition best checkpoint：

- path：`logs/train/runs/2026-07-10_00-01-08/checkpoints/epoch_109.ckpt`
- fixed path：`ckpt/tju_dpcss_m0_v003m_pctile3_official_partition.ckpt`
- SHA256：`92293e1bb930771c74e8d2fc744cabc0de444fed0bc5d8c677fb45203e238175`

partition test：

| metric | value |
| --- | ---: |
| `test/omiou` | 95.19682312011719 |
| `test/ooa` | 98.8613510131836 |
| `test/omacc` | 97.2752914428711 |
| `test/n_sp` | 897852 |
| `test/points_per_superpoint` | 24.524566650390625 |

semantic best checkpoint：

- path：`logs/train/runs/2026-07-10_00-28-17/checkpoints/epoch_119.ckpt`
- fixed path：`ckpt/tju_dpcss_m0_v003m_pctile3_official_semantic.ckpt`
- SHA256：`7b0d9b744aeb417c3225b6b99580a2b6d0d34288f2e83417380f8ec421afb9a4`

semantic test：

| metric | value |
| --- | ---: |
| `test/miou` | 46.87486267089844 |
| `test/oa` | 84.11165618896484 |
| `test/macc` | 60.372154235839844 |
| `test/loss` | 0.14208655059337616 |

class IoU：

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

全量 LAS 输出：

| scene | points | coverage | output size |
| --- | ---: | --- | ---: |
| `road1-2` | 60,364,040 | `1-1` | 2,293,836,133 bytes |
| `road3-2-1` | 69,788,910 | `1-1` | 3,210,291,869 bytes |

LAS 大文件未提交到 GitHub。重新运行 `scripts/47_run_export_tju_dpcss_m0_v003m_pctile3_las.sh` 即可在服务器上生成。

## 给 Codex 的自动运行提示词

把下面这段给新的 Codex，可让它按本仓库部署并复现实验：

```text
请在 4090 服务器上部署并运行本仓库的 TJU-DPCSS M0 v0.03m + pc_tiling=3 实验。

1. 先阅读 README.md、experiments/tju_dpcss_m0_v003m_pctile3/README.md、experiments/tju_dpcss_m0_v003m_pctile3/EXPERIMENT_RECORD_20260710.md。
2. 确认 WORKSPACE、PROJECT、DATA_ROOT、RAW_SOURCE 路径；如果不同，按 README 覆盖环境变量。
3. 运行 scripts/48_validate_tju_dpcss_m0_v003m_pctile3_package.sh 检查代码包。
4. 运行 scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh path_check 和 prepare_raw。
5. 依次执行 partition_smoke、partition_train、复制 best partition checkpoint、semantic_smoke、semantic_train、复制 best semantic checkpoint。
6. 运行 scripts/47_run_export_tju_dpcss_m0_v003m_pctile3_las.sh 对 Split-A 两个 test scenes 全量推理并导出 LAS。
7. 保存训练 run id、best checkpoint、SHA256、cache_counts、test metrics、LAS output summary，更新 experiments/tju_dpcss_m0_v003m_pctile3/results/。

必须保持 M0 官方设置不变，仅使用 datamodule.voxel=0.03、datamodule.pc_tiling=3 以及 README 中指定的独立 hash/checkpoint/output 名称。不要把 .las、.ckpt、.h5、logs、outputs 提交到 GitHub。
```

同一提示词也单独保存于 `experiments/tju_dpcss_m0_v003m_pctile3/CODEX_AUTORUN_PROMPT.md`。

## 常见问题

`voxel=0.03 + pc_tiling=2` 是否能跑？

不能稳定保证。本次实测在 4090 24 GB 上，semantic `PretrainedCNN` cache 阶段会触发显存 OOM。`pc_tiling=3` 已完整跑通。

为什么训练 ID 不是 TJU 原始标签？

模型训练使用连续类别 ID `0..15`，这是深度学习分类头和损失函数最稳妥的口径；原始 TJU 标签 `1..16` 没有丢失，导出 LAS 时会写入 `m0_pred_tju_label = m0_pred_train_id + 1`。

为什么 GitHub 没有 checkpoint 和 LAS？

这些是大体积实验产物，不适合进入 Git。README 给出了固定文件名、SHA256、导出命令和结果摘要；在服务器上按流程即可再生成。

如何确认没有误提交大文件？

运行：

```bash
bash scripts/48_validate_tju_dpcss_m0_v003m_pctile3_package.sh
git status --short
```

如果看到 `.las/.laz/.ckpt/.h5/logs/outputs` 进入暂存区，需要先移除再提交。
