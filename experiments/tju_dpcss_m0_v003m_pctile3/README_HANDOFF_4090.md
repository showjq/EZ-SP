# TJU-DPCSS EZ-SP Baseline 交接手册

本文档面向接手本项目的成员，也面向辅助接手者工作的 Codex。目标是让新成员在拿到代码、TJU-DPCSS v2 H5 缓存和最佳权重后，能快速理解数据流、训练流、日志位置、权重使用方法，并继续训练或改进 baseline。

当前 baseline 指：TJU-DPCSS v2，RGB + intensity + XYZ 输入，先训练 EZ-SP partition CNN，再使用该 partition checkpoint 训练 semantic SPT。

## 0. 当前交接状态

| 项目 | 状态 |
| --- | --- |
| 代码仓库 | `https://github.com/wyxddsl/Extended-EZSP.git`，当前本地 `main` 已推送到 `origin/main` |
| 推荐稳定 semantic 权重 | `epoch_114.ckpt`，来自成功结束的 `10_semantic_sampling_loss_finetune` |
| 配套 partition 权重 | `tju_dpcss_rgbixyz_partition_from_scratch.ckpt`，semantic 阶段必须指定 |
| H5 cache | 完整，hash 为 `cb8c81ffd8bd5988dc84ee8c39ca474b` |
| H5 cache 数量 | train 288、val 64、test 64，共 416 个 H5 |
| H5 cache 体积 | 约 3.7 GiB |
| 推荐显卡配置 | 4 x 24GB 可继续训；semantic 阶段保守 batch size 为 2 到 4 每进程 |
| NAS 交接目录 | `/mnt/nas/团队文件-MapMind/改进EZSP/baseline_workspace` |

推荐稳定 checkpoint 指标：

```text
run: logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629/01_train/10_semantic_sampling_loss_finetune
checkpoint: checkpoints/epoch_114.ckpt
status: success
best val/miou: 24.712560653686523
best val/oa: 72.42665100097656
best val/macc: 39.34454345703125
epoch/step: 114/2069
```

另有一个 `11_semantic_sampling_loss_deeper/checkpoints/epoch_009.ckpt` 的 observed `val/miou=24.713119506835938`，略高于 `epoch_114`，但该 run 最终状态是 failed。交接默认使用 `epoch_114.ckpt` 作为稳定推荐权重。

## 1. 给新成员和 Codex 的最快入口

新成员接手时，建议先把下面这段话给 Codex：

```text
请阅读 docs/TJU_DPCSS_EZSP_baseline_training_and_data_processing.md。
我现在要接手 TJU-DPCSS EZ-SP baseline。请先帮我确认：
1. 当前代码、H5 cache、权重是否齐全；
2. 我应该用哪个 checkpoint 继续训练或推理；
3. 如果我只想继续 semantic fine-tune，应该运行哪个脚本；
4. 如果我想从随机初始化重训 baseline，应该运行哪个脚本；
5. 如果出 CUDA OOM、DDP test 失败、H5 cache hash 不匹配，应该如何排查。
先不要改代码，先给我项目运行逻辑图和下一步建议。
```

最短试运行流程：

```bash
cd /home/pc/Extended-EZSP-workspace

# 1. 确认 H5 cache 数量
HASH=cb8c81ffd8bd5988dc84ee8c39ca474b
for split in train val test; do
  find "TJU-DPCSS/processed/$split/$HASH" -maxdepth 1 -name '*.h5' | wc -l
done

# 2. 查看已有长训状态
bash scripts/28_status_tju_dpcss_v2_4gpu_from_scratch.sh

# 3. 只继续 semantic fine-tune，不重做数据预处理
RUN_ROOT=/home/pc/Extended-EZSP-workspace/logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629 \
TJUDPCSS_WEIGHTS_CKPT_PATH=/home/pc/Extended-EZSP-workspace/logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629/01_train/10_semantic_sampling_loss_finetune/checkpoints/epoch_114.ckpt \
SEMANTIC_RUN=/home/pc/Extended-EZSP-workspace/logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629/01_train/12_handoff_finetune \
SEMANTIC_LOG=/home/pc/Extended-EZSP-workspace/logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629/01_train/handoff_finetune.log \
bash scripts/29_retry_tju_dpcss_v2_semantic.sh trainer.max_epochs=50 trainer.check_val_every_n_epoch=5
```

如果是新机器，从 NAS 交接包恢复，先按第 2 节把 H5 cache 和权重放到正确位置，再按第 9 节的命令继续训练。

## 2. 从 NAS 包恢复到新机器：到底要复制哪些东西

不要把“原始 LAS 数据”“训练 H5 cache”“最佳权重”混成一件事。它们用途不同，恢复方式也不同。

### 情况 A：只继续训练、评估或导出预测

这是最常见的接手场景。此时**不需要先复制原始 LAS**，需要复制的是 NAS 交接包里的 H5 cache 和 checkpoint。

```bash
WORKSPACE=/home/pc/Extended-EZSP-workspace
NAS=/mnt/nas/团队文件-MapMind/改进EZSP/baseline_workspace

# 1. 准备代码。长期开发建议从 GitHub clone；没有网络时可临时用 NAS code_snapshot。
git clone https://github.com/wyxddsl/Extended-EZSP.git "$WORKSPACE"
cd "$WORKSPACE"

# 2. 复制已经预处理好的 H5 cache。
mkdir -p "$WORKSPACE/TJU-DPCSS"
rsync -a "$NAS/h5_cache/TJU-DPCSS/processed/" "$WORKSPACE/TJU-DPCSS/processed/"

# 3. 复制推荐权重和配套 partition 权重。
mkdir -p "$WORKSPACE/ckpt/tju_dpcss_handoff"
rsync -a "$NAS/artifacts/checkpoints/" "$WORKSPACE/ckpt/tju_dpcss_handoff/"

# 4. 后续训练命令中使用这两个权重变量。
export PARTITION_CKPT="$WORKSPACE/ckpt/tju_dpcss_handoff/partition_from_scratch.ckpt"
export TJUDPCSS_WEIGHTS_CKPT_PATH="$WORKSPACE/ckpt/tju_dpcss_handoff/semantic_epoch_114_stable.ckpt"
```

恢复后检查：

```bash
HASH=cb8c81ffd8bd5988dc84ee8c39ca474b
for split in train val test; do
  echo "$split $(find "$WORKSPACE/TJU-DPCSS/processed/$split/$HASH" -maxdepth 1 -name '*.h5' | wc -l)"
done

sha256sum "$WORKSPACE/ckpt/tju_dpcss_handoff/"*.ckpt
```

预期数量：

```text
train 288
val 64
test 64
```

### 情况 B：团队成员只复制了原始 TJU-DPCSS v2 LAS

只复制原始 LAS 到工作区后，还不能“快速继续训练”。原始 LAS 应放在：

```text
TJU-DPCSS/Instance_label_hier/
  road1-1-label-hier.las
  road1-2-label-hier.las
  ...
  road3-4-label-hier.las
```

如果工作区没有 `TJU-DPCSS/processed/{train,val,test}/cb8c81ffd8bd5988dc84ee8c39ca474b/*.h5`，需要先生成 H5 cache：

```bash
cd /home/pc/Extended-EZSP-workspace

CUDA_VISIBLE_DEVICES=0,1,2,3 \
SHARDS=6 \
GPUS="0 1 2 3 0 1" \
TJUDPCSS_PREPROCESS_EXPERIMENT=partition/tju_dpcss_rgbixyz_ezsp \
bash scripts/21_parallel_preprocess_tju_dpcss_rgbixyz.sh
```

生成完成后，确认 H5 数量。如果 hash 与当前交接包不同，要记录新 hash：

```bash
find TJU-DPCSS/processed -maxdepth 3 -type f -name '*.h5' | wc -l
find TJU-DPCSS/processed -maxdepth 2 -type d | sort
```

如果希望把新生成的 H5 cache 也放回 NAS，按新 hash 并列存放，不要覆盖旧的 `cb8c81...`：

```bash
NAS=/mnt/nas/团队文件-MapMind/改进EZSP/baseline_workspace
rsync -a TJU-DPCSS/processed/ "$NAS/h5_cache/TJU-DPCSS/processed/"
```

### 情况 C：重新做 split/tile 数据整理

这一步不是 baseline 训练读取的主入口，但对复查 split、tile 统计、长尾/边界 tile pool 有用。需要原始 LAS。

如果原始 LAS 已经在 `TJU-DPCSS/Instance_label_hier`：

```bash
bash scripts/25_prepare_tju_dpcss_v2_ezsp.sh --skip-copy
```

如果要从 NAS 或其他源目录重新复制原始 LAS：

```bash
SOURCE="/mnt/nas/团队文件-MapMind/Dataset/TJU-DPCSS v2" \
COPY_WORKERS=4 \
WORKERS=4 \
bash scripts/25_prepare_tju_dpcss_v2_ezsp.sh
```

该脚本会生成：

```text
tju_dpcss_ezsp/raw_las/manifest_raw.csv
tju_dpcss_ezsp/splits/
tju_dpcss_ezsp/tiles/split_A_stage1/tile_50m_overlap5m/
```

一句话判断：

```text
继续训练/评估：需要 H5 cache + 权重，不急需原始 LAS。
重新生成 H5：需要原始 LAS。
重新做 split/tile 统计：需要原始 LAS。
```

## 3. 项目目录和职责

| 路径 | 作用 |
| --- | --- |
| `code/superpoint_transformer/src/datasets/tju_dpcss.py` | TJU-DPCSS LAS 读取、RGB/intensity 归一化、语义和实例标签构造 |
| `code/superpoint_transformer/src/datasets/tju_dpcss_config.py` | split、类别名、颜色、tail/critical/boundary/passability 类定义 |
| `code/superpoint_transformer/src/datamodules/tju_dpcss.py` | LightningDataModule 绑定 TJU-DPCSS dataset |
| `code/superpoint_transformer/configs/datamodule/semantic/tju_dpcss.yaml` | 数据根目录、17 类、metric_config、图构建和采样参数 |
| `code/superpoint_transformer/configs/datamodule/partition/tju_dpcss_ezsp.yaml` | partition 阶段 RGBIXYZ 输入和 contour prior |
| `code/superpoint_transformer/configs/datamodule/semantic/tju_dpcss_ezsp.yaml` | semantic 阶段使用 partition checkpoint 和 post-CNN point features |
| `code/superpoint_transformer/configs/experiment/partition/tju_dpcss_rgbixyz_ezsp.yaml` | partition baseline 实验配置 |
| `code/superpoint_transformer/configs/experiment/semantic/tju_dpcss_rgbixyz_ezsp.yaml` | semantic baseline 实验配置 |
| `code/superpoint_transformer/src/models/semantic.py` | semantic/partition+semantic 训练逻辑、metrics、prediction tracking |
| `code/superpoint_transformer/src/train.py` | Hydra 训练入口，支持 `weights_ckpt_path` 只加载模型权重 |
| `scripts/25_prepare_tju_dpcss_v2_ezsp.py` | v2 LAS 数据整理、split、tile、统计文件生成 |
| `scripts/20_preprocess_tju_dpcss_rgbixyz.py` | 调用 datamodule `prepare_data()` 生成训练 H5 cache |
| `scripts/21_parallel_preprocess_tju_dpcss_rgbixyz.sh` | 多 shard/GPU 并行生成 H5 cache |
| `scripts/24_train_tju_dpcss_rgbixyz_from_scratch.sh` | 两阶段从头训练主脚本 |
| `scripts/26_run_tju_dpcss_v2_4gpu_from_scratch.sh` | 串联 H5 预处理和从头训练 |
| `scripts/27_start_tju_dpcss_v2_4gpu_from_scratch_tmux.sh` | tmux 后台启动四卡完整训练 |
| `scripts/28_status_tju_dpcss_v2_4gpu_from_scratch.sh` | 训练状态、cache、checkpoint、GPU、metrics 汇总 |
| `scripts/29_retry_tju_dpcss_v2_semantic.sh` | 只重跑或继续 semantic |
| `scripts/30_supervise_tju_dpcss_v2_semantic.sh` | semantic cache/training 监督和自动重启 |
| `scripts/32_eval_tju_dpcss_best_guided_metrics.py` | 加载 checkpoint 做 guide metrics 评估 |
| `scripts/export_h5_predictions_to_las.py` | tracked H5 prediction 导出 LAS |

## 4. 数据和 split

原始数据期望结构：

```text
TJU-DPCSS/
  Instance_label_hier/
    road1-1-label-hier.las
    road1-2-label-hier.las
    ...
    road3-4-label-hier.las
```

每个 LAS 必须包含：

```text
X, Y, Z, intensity, red, green, blue, label, id, tju_label, global_id
```

当前主 split 是 Split-A：

| split | scenes |
| --- | --- |
| train | `road1-1`, `road1-3`, `road1-4`, `road1-5`, `road2-2`, `road3-1-1`, `road3-2-2`, `road3-3`, `road3-4` |
| val | `road2-1`, `road3-1-2` |
| test | `road1-2`, `road3-2-1` |

类别分组：

```text
Tail = [10, 11, 12, 13, 14]
Critical = [3, 4, 7, 10, 11, 12, 13, 14, 16]
Boundary = [3, 4, 5, 16]
Passability = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 16]
```

`scripts/25_prepare_tju_dpcss_v2_ezsp.py` 会生成 `tju_dpcss_ezsp/` 下的 split/tile 统计，但训练实际读取的是 `TJU-DPCSS/Instance_label_hier` 和 `TJU-DPCSS/processed`。

## 5. H5 cache 状况和使用方法

当前可交接 H5 cache：

```text
hash: cb8c81ffd8bd5988dc84ee8c39ca474b
root: TJU-DPCSS/processed
test: 64 files, about 644M
train: 288 files, about 2.5G
val: 64 files, about 576M
total: 416 files, about 3.7G
```

目录结构：

```text
TJU-DPCSS/processed/
  train/cb8c81ffd8bd5988dc84ee8c39ca474b/*.h5
  val/cb8c81ffd8bd5988dc84ee8c39ca474b/*.h5
  test/cb8c81ffd8bd5988dc84ee8c39ca474b/*.h5
```

使用原则：

1. 如果代码和 Hydra 配置没有改动，训练会自动命中同一个 hash，可以直接使用这些 H5。
2. 如果新成员改了 datamodule 配置，hash 可能变化，训练会重新预处理。
3. 如果只做评估/导出，又明确要复用此 cache，可以在 Hydra 命令里加：

```bash
+datamodule.custom_hash=cb8c81ffd8bd5988dc84ee8c39ca474b
```

4. 如果新机器只有 H5 cache，没有原始 LAS，部分需要 raw path 的流程可能不能跑；继续训练和常规 evaluation 通常用 H5 即可，但重新生成 cache、重新切 tile、核对原始 ExtraBytes 时需要原始 LAS。

快速验证 cache：

```bash
HASH=cb8c81ffd8bd5988dc84ee8c39ca474b
for split in train val test; do
  dir="TJU-DPCSS/processed/$split/$HASH"
  echo "$split $(find "$dir" -maxdepth 1 -name '*.h5' | wc -l)"
done
```

用 Python 验证 H5 可读：

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import h5py

root = Path("TJU-DPCSS/processed")
hash_name = "cb8c81ffd8bd5988dc84ee8c39ca474b"
expected = {"train": 288, "val": 64, "test": 64}
for split, n in expected.items():
    files = sorted((root / split / hash_name).glob("*.h5"))
    assert len(files) == n, (split, len(files), n)
    for p in files:
        with h5py.File(p, "r") as f:
            assert "level_0" in f
print("h5 cache ok")
PY
```

## 6. 最佳权重状况和使用方法

必须区分两类权重：

| 权重 | 用途 |
| --- | --- |
| partition checkpoint | semantic datamodule 用它做 partition CNN/pretrained CNN，不是最终语义预测权重 |
| semantic checkpoint | semantic SPT 模型权重，用于继续 fine-tune、评估和预测导出 |

推荐稳定权重：

```text
semantic:
  source: logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629/01_train/10_semantic_sampling_loss_finetune/checkpoints/epoch_114.ckpt
  sha256: ee6cde7020445e74bd1cdb06ff5bafa0e139dc5dbb113d23d631fb634c14aaee
  metric: best val/miou 24.712560653686523

partition:
  source: logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629/01_train/checkpoints/tju_dpcss_rgbixyz_partition_from_scratch.ckpt
  sha256: 0b999fd5555a3be4bd16d5444487afdcf64ed27d38c7e074d87a0085c69ac1f1
```

继续 semantic fine-tune 时，推荐使用 `weights_ckpt_path`，它只加载模型参数，不恢复旧 optimizer/scheduler/trainer 状态：

```bash
RUN_ROOT=/home/pc/Extended-EZSP-workspace/logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629 \
TJUDPCSS_WEIGHTS_CKPT_PATH=/path/to/semantic_epoch_114.ckpt \
PARTITION_CKPT=/path/to/tju_dpcss_rgbixyz_partition_from_scratch.ckpt \
SEMANTIC_RUN=/path/to/new_semantic_finetune_run \
SEMANTIC_LOG=/path/to/new_semantic_finetune.log \
TJUDPCSS_SEMANTIC_BATCH_SIZE=4 \
TJUDPCSS_PRECISION=32 \
bash scripts/29_retry_tju_dpcss_v2_semantic.sh trainer.max_epochs=80 trainer.check_val_every_n_epoch=5
```

完整恢复中断训练时才使用 Lightning 的 `ckpt_path`。如果只是想基于最佳权重开新实验，不要用 `ckpt_path`，否则会恢复旧 optimizer/scheduler 状态，学习率和 epoch 也会跟着旧 run 走。

## 7. 环境要求

当前工作区使用：

```text
workspace: /home/pc/Extended-EZSP-workspace
python: /home/pc/Extended-EZSP-workspace/.venv/bin/python
project: /home/pc/Extended-EZSP-workspace/code/superpoint_transformer
GPU: RTX 3090 24GB x 4
```

新机器建议流程：

```bash
git clone https://github.com/wyxddsl/Extended-EZSP.git Extended-EZSP-workspace
cd Extended-EZSP-workspace

# 如果 NAS 交接包里有 code_snapshot，也可以先用 code_snapshot；长期开发仍建议用 git clone。
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip

# 项目依赖以 code/superpoint_transformer 的安装说明为准。
cd code/superpoint_transformer
pip install -e .
```

注意：

- 该项目依赖 PyTorch、PyTorch Lightning、Hydra、torch-geometric、h5py、laspy、numpy 等。
- `src/dependencies/FRNN` 和 `src/dependencies/torchsparse` 可能需要与本机 CUDA/PyTorch 匹配重新编译。
- 如果 import 或 CUDA extension 报错，不要直接改训练代码，先让 Codex 检查环境和 extension 编译状态。

## 8. 从头训练 baseline

如果 H5 cache 已放好，通常不需要重新运行 `21_parallel_preprocess...`，可以直接运行两阶段训练脚本：

```bash
cd /home/pc/Extended-EZSP-workspace
CUDA_VISIBLE_DEVICES=0,1,2,3 \
TJUDPCSS_PARTITION_BATCH_SIZE=16 \
TJUDPCSS_SEMANTIC_BATCH_SIZE=2 \
TJUDPCSS_NUM_WORKERS=4 \
TJUDPCSS_PRECISION=16-mixed \
bash scripts/24_train_tju_dpcss_rgbixyz_from_scratch.sh
```

如果要完整串联“预处理 + 从头训练”，使用：

```bash
bash scripts/27_start_tju_dpcss_v2_4gpu_from_scratch_tmux.sh
```

或前台运行：

```bash
bash scripts/26_run_tju_dpcss_v2_4gpu_from_scratch.sh
```

四卡 24GB 建议起步：

| 阶段 | batch size 每进程 | precision | sample_graph_max_nodes |
| --- | ---: | --- | ---: |
| partition | 16 | `16-mixed` | 50000 |
| semantic | 2 | `16-mixed` 或 `32` | 10000 |
| semantic fine-tune | 4 | `32` 更稳 | 10000 |

如果 OOM，优先降低：

1. `TJUDPCSS_SEMANTIC_BATCH_SIZE`
2. `TJUDPCSS_SEMANTIC_SAMPLE_GRAPH_MAX_NODES`
3. `TJUDPCSS_NUM_WORKERS`

## 9. 继续训练和改进建议

最安全的继续训练路线：

1. 使用稳定 `epoch_114.ckpt` 作为起点。
2. 使用 `scripts/29_retry_tju_dpcss_v2_semantic.sh` 单独开新 run。
3. 保持 partition checkpoint 不变。
4. 每次只改一个因素：loss、sampling、graph size、learning rate、augmentation 或 model depth。
5. 每个实验固定写独立 `SEMANTIC_RUN`，不要覆盖旧 run。

建议命名：

```text
12_handoff_lr5e4
13_handoff_tail_sampler
14_handoff_lovasz
15_handoff_context20k
```

示例：降低学习率继续 fine-tune：

```bash
RUN_ROOT=/home/pc/Extended-EZSP-workspace/logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629 \
SEMANTIC_RUN=/home/pc/Extended-EZSP-workspace/logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629/01_train/12_handoff_lr5e4 \
SEMANTIC_LOG=/home/pc/Extended-EZSP-workspace/logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629/01_train/handoff_lr5e4.log \
TJUDPCSS_WEIGHTS_CKPT_PATH=/home/pc/Extended-EZSP-workspace/logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629/01_train/10_semantic_sampling_loss_finetune/checkpoints/epoch_114.ckpt \
TJUDPCSS_SEMANTIC_LR=0.0005 \
TJUDPCSS_SEMANTIC_BATCH_SIZE=4 \
TJUDPCSS_PRECISION=32 \
bash scripts/29_retry_tju_dpcss_v2_semantic.sh trainer.max_epochs=80 trainer.check_val_every_n_epoch=5
```

## 10. 监控和判断训练是否正常

查看总状态：

```bash
bash scripts/28_status_tju_dpcss_v2_4gpu_from_scratch.sh
```

重点看：

- tmux session 是否存在。
- GPU 是否多卡都有显存和利用率。
- H5 cache 是否是 `total: 416/416`。
- 当前 run 是否有 `status.txt`。
- `metrics.csv` 是否持续更新。
- `val/miou`, `val/oa`, `val/macc`, `train/loss` 是否正常。

手动查看 metrics：

```bash
python3 - <<'PY'
import csv
from pathlib import Path
p = Path("logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629/01_train/10_semantic_sampling_loss_finetune/tju_dpcss_rgbixyz_semantic/version_0/metrics.csv")
rows = list(csv.DictReader(p.open()))
vals = [r for r in rows if r.get("val/miou")]
print(vals[-1])
print(max(vals, key=lambda r: float(r["val/miou"])))
PY
```

资源日志：

```text
RUN_ROOT/01_train/resources.csv
RUN_ROOT/01_train/semantic_retry_resources.csv
RUN_ROOT/01_train/semantic_deeper_resources.csv
```

## 11. 评估和预测导出

用最佳 checkpoint 做验证集 guide metrics：

```bash
.venv/bin/python scripts/32_eval_tju_dpcss_best_guided_metrics.py \
  --run-dir logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629/01_train/10_semantic_sampling_loss_finetune \
  --ckpt logs/tju_dpcss_v2_4gpu_from_scratch/20260708_002629/01_train/10_semantic_sampling_loss_finetune/checkpoints/epoch_114.ckpt \
  --output-dir reports/tju_dpcss_v2_guided_eval_run10_epoch114 \
  --split val
```

导出测试预测时，先让 `src/train.py` 以 `test=true` 跑出 tracked prediction H5，然后用：

```bash
.venv/bin/python scripts/export_h5_predictions_to_las.py \
  --input code/superpoint_transformer/logs/export/predictions/test/0 \
  --target-gib 1.0 \
  --output code/superpoint_transformer/logs/export/tju_dpcss_pred_fullres_approx1g.las \
  --scale 0.001
```

注意：导出的 LAS 使用 level-0 voxel 坐标按 full-resolution count 展开，类别写入 LAS `classification`，颜色写入 RGB。它适合快速看语义预测覆盖，不等同于恢复原始每个 raw point 的独立坐标。

如果本机 Ubuntu apt 安装的 CloudCompare 打不开 `.las` 并提示 `unhandled file extension 'las'`，那不是 LAS 文件坏了，而是该 CloudCompare 构建没有 LAS I/O 支持。可选方案：

- 安装带 LAS/LAZ 支持的新版 CloudCompare。
- 转为 PLY 再看。
- 用 `laspy` 先验证 LAS header 和点数。

## 12. 常见问题排查

**只用了一张卡。**

- 检查 `CUDA_VISIBLE_DEVICES` 是否是 `0,1,2,3`。
- 检查 experiment 是否 override 到 `/trainer: ddp.yaml`。
- 看日志里 Lightning 是否显示 `devices: 4`。

**DDP test 阶段失败。**

- 当前训练脚本默认 `TJUDPCSS_SEMANTIC_TEST=false`，避免 DDP test 输出跨进程 CUDA tensor 问题。
- 需要导出预测时，用单卡或受控 test 命令单独跑。

**H5 cache 不命中。**

- 先确认 `TJU-DPCSS/processed/{split}/cb8c81...` 是否存在。
- 如果改了 datamodule 配置，hash 会变化，这是正常的。
- 只做 eval/export 时可以加 `+datamodule.custom_hash=cb8c81ffd8bd5988dc84ee8c39ca474b`。

**CUDA OOM。**

- semantic 阶段先把 batch size 降到 2。
- 再降 `sample_graph_max_nodes`。
- 保持 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`。
- 如果仍然 OOM，让 Codex 对照实际日志定位是哪一层或哪个 transform 放大了内存。

**训练没有进度输出。**

- `24/26/29` 都用 `tee` 写日志。
- `28_status` 会读 `metrics.csv` 和 log tail。
- 如果 metrics 很久不更新，先看 GPU util、CPU dataloader 是否卡住、H5 是否可读。

**继续训练效果不升。**

- 不要同时改 loss、采样、图大小和学习率。
- 先用 `epoch_114.ckpt` + 小 LR 做 50 到 80 epoch fine-tune。
- 每次改动记录 run dir、命令、best val、失败原因。

## 13. NAS 交接包结构

NAS 目标：

```text
/mnt/nas/团队文件-MapMind/改进EZSP/baseline_workspace/
```

建议交接包结构：

```text
baseline_workspace/
  README_HANDOFF.md
  code_snapshot/
    README.md
    requirements-render.txt
    docs/
    scripts/
    code/superpoint_transformer/
  artifacts/
    checkpoints/
      semantic_epoch_114_stable.ckpt
      partition_from_scratch.ckpt
      optional_semantic_epoch_009_failed_run.ckpt
    manifests/
      artifact_manifest.txt
      h5_cache_filelist.tsv
  h5_cache/
    TJU-DPCSS/processed/
      train/cb8c81ffd8bd5988dc84ee8c39ca474b/*.h5
      val/cb8c81ffd8bd5988dc84ee8c39ca474b/*.h5
      test/cb8c81ffd8bd5988dc84ee8c39ca474b/*.h5
```

恢复到新工作区：

```bash
WORKSPACE=/home/pc/Extended-EZSP-workspace
NAS=/mnt/nas/团队文件-MapMind/改进EZSP/baseline_workspace

mkdir -p "$WORKSPACE/TJU-DPCSS"
rsync -a "$NAS/h5_cache/TJU-DPCSS/processed/" "$WORKSPACE/TJU-DPCSS/processed/"
mkdir -p "$WORKSPACE/ckpt/tju_dpcss_handoff"
rsync -a "$NAS/artifacts/checkpoints/" "$WORKSPACE/ckpt/tju_dpcss_handoff/"
```

然后继续训练时指定：

```bash
PARTITION_CKPT="$WORKSPACE/ckpt/tju_dpcss_handoff/partition_from_scratch.ckpt"
TJUDPCSS_WEIGHTS_CKPT_PATH="$WORKSPACE/ckpt/tju_dpcss_handoff/semantic_epoch_114_stable.ckpt"
```

## 14. 提交和协作规则

不要提交：

```text
TJU-DPCSS/
TJU-DPCSS_backup_*/
tju_dpcss_ezsp/
logs/
code/superpoint_transformer/logs/
reports/
*.h5, *.las, *.laz, *.npz, *.npy, *.pt, *.ckpt
```

可以提交：

```text
docs/
scripts/
code/superpoint_transformer/src/
code/superpoint_transformer/configs/
code/superpoint_transformer/tests/
README.md
requirements*.txt
```

改进代码后至少运行：

```bash
bash -n scripts/24_train_tju_dpcss_rgbixyz_from_scratch.sh scripts/29_retry_tju_dpcss_v2_semantic.sh
.venv/bin/python -m py_compile scripts/25_prepare_tju_dpcss_v2_ezsp.py scripts/32_eval_tju_dpcss_best_guided_metrics.py scripts/export_h5_predictions_to_las.py
cd code/superpoint_transformer
/home/pc/Extended-EZSP-workspace/.venv/bin/python -m pytest tests/test_tju_dpcss.py tests/test_tju_scripts.py tests/test_multi_loss.py tests/test_semantic_sampling_loss.py -q
```

## 15. 接手者第一天建议

第一天不要急着改模型。建议按顺序做：

1. 读本文档。
2. 让 Codex 根据本文档画出数据流和训练流。
3. 验证 H5 cache 和 checkpoint SHA256。
4. 用 `28_status` 看历史长训。
5. 用 `epoch_114.ckpt` 做一次短 eval 或小 batch prediction export。
6. 开一个只改学习率的小 fine-tune run，确认训练、metrics、checkpoint、日志链路都通。
7. 再开始做 loss、采样、网络结构或数据增强改进。
