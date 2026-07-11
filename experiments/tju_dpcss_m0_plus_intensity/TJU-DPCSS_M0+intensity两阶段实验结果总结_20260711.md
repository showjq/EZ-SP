# TJU-DPCSS M0+intensity 两阶段实验结果总结

日期：2026-07-10 至 2026-07-11  
服务器：RTX 4090 24 GB  
数据集：TJU-DPCSS v2  
数据划分：Split-A  
实验名称：M0+intensity  
最终状态：`COMPLETED`

## 1. 结论摘要

本实验在官方 EZ-SP 对齐版 M0 的共享点编码器输入中增加 LiDAR intensity，将点特征由 RGB 三通道扩展为 RGBI 四通道。XYZ 继续仅作为稀疏卷积坐标和几何位置，不拼入 `data.x`；语义阶段 CNN 后拼接特征仍保持 `elevation+RGB`，因此 intensity 只通过共享 PointStage SparseCNN 进入网络。

两阶段实验均完成 partition、semantic、测试和两个完整测试场景的 LAS 推理：

| 阶段 | voxel | pc_tiling | partition test o-mIoU | semantic test mIoU | semantic OA | semantic mAcc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage A | 0.1 m | 2 | 90.789 | 47.754 | 86.613 | 59.759 |
| Stage B | 0.03 m | 3 | 96.038 | 55.209 | 88.606 | 69.452 |
| Stage B - Stage A | - | - | +5.249 | +7.455 | +1.994 | +9.693 |

Stage B 获得本实验的最佳最终结果：semantic test `mIoU=55.2089`、`OA=88.6063`、`mAcc=69.4523`。与 Stage A 相比，更细的 0.03 m 体素和更高的切块数明显提高了总体 mIoU 与平均类别准确率，尤其改善了 `seat`、`traffic_cone`、`curb`、`power_line` 等类别；但 `bollard`、`pole` 等类别出现下降，说明细分辨率并非对所有类别均有利。

同分辨率 M0 历史结果显示，M0+intensity 的 semantic test mIoU 在 Stage A 和 Stage B 分别高出 `9.075` 和 `8.334` 个百分点。然而，本轮 M0+intensity 使用 partition/semantic 各 800 epoch，而历史 M0 使用 150/200 epoch，且最终 Hydra 配置中的 `seed: null`。因此这些差值只能表述为当前运行条件下的观测提升，不能作为 intensity 独立贡献的严格因果消融结论。

## 2. 实验目标与受控变量

### 2.1 目标

实验目标是在尽量保持官方 EZ-SP 对齐结构与训练流程不变的条件下，验证将 LiDAR intensity 与 RGB 一起输入共享点编码器是否有助于 TJU-DPCSS 街景点云语义分割。

### 2.2 唯一结构修改

```text
M0:           RGB  -> PointStage SparseCNN 3 -> 32 -> 32 -> 32
M0+intensity: RGBI -> PointStage SparseCNN 4 -> 32 -> 32 -> 32
```

有效配置满足：

```text
partition_hf=[rgb,intensity]
point_hf=[rgb,intensity]
num_hf_partition=4
model.net.point_cnn[0]=4
post_cnn_point_hf=[elevation,rgb]
```

Intensity 使用 LAS reader 写入 H5 的 `[0,1]` 归一化值。实验未增加 intensity jitter、dropout、直方图均衡、对数变换或全局标准化。

### 2.3 两阶段设置

| 项目 | Stage A | Stage B |
| --- | --- | --- |
| voxel | 0.1 m | 0.03 m |
| pc_tiling | 2 | 3 |
| 每个测试场景 tile 数 | 4 | 8 |
| partition max epochs | 800 | 800 |
| semantic max epochs | 800 | 800 |
| 验证频率 | 每 10 epoch | 每 10 epoch |
| 数值精度 | FP32 | FP32 |
| GPU | 单卡 RTX 4090 24 GB | 单卡 RTX 4090 24 GB |

Stage B 使用 `pc_tiling=3`，因为此前 `voxel=0.03 m, pc_tiling=2` 在 semantic `PretrainedCNN` 缓存阶段会因稀疏卷积 kernel map 峰值发生显存溢出。

### 2.4 模型与优化设置

Partition：

```text
optimized_metric=val/omiou
learning_rate=5e-4
adaptive_sampling_ratio=0.7
point_cnn_kernel_size=[7,3,3]
```

Semantic：

```text
optimized_metric=val/miou
learning_rate=0.005
weight_decay=1e-4
loss=WeightedFocalLoss(gamma=2)
train_cnn_from_scratch=False
freeze_cnn=False
down_dim=[128,128,128,128]
up_dim=[128,128,128]
no_ffn=True
```

Early stopping 的有效 `patience=500`，本轮两阶段均由 `max_epochs=800` 结束。最终 Hydra 配置为 `seed: null`，未锁定随机种子。

### 2.5 术语与指标口径

| 规范术语 | 本文含义 |
| --- | --- |
| M0 | 官方 EZ-SP 对齐的 RGB-only 基线 |
| M0+intensity | 在共享点编码器中使用 RGBI 的本实验版本 |
| partition | 可学习超点划分阶段 |
| semantic | 基于 partition 层级结构的语义分割阶段 |
| o-mIoU / o-OA / o-mAcc | partition 阶段采用的超点划分质量指标 |
| mIoU / OA / mAcc | 16 个有效语义类的语义分割指标 |
| train ID | 网络内部类别编号 `0..15` |
| TJU label | 数据集原始有效标签 `1..16` |

所有日志指标按 `[0,100]` 的百分数口径记录。例如 `test/miou=55.2089` 表示 55.2089%，不是 0.552089。

## 3. 数据划分与标签口径

### 3.1 Split-A 场景级划分

| split | 场景 |
| --- | --- |
| train | road1-1、road1-3、road1-4、road1-5、road2-2、road3-1-1、road3-2-2、road3-3、road3-4 |
| val | road2-1、road3-1-2 |
| test | road1-2、road3-2-1 |

### 3.2 标签映射

- 原始 TJU 标签 `0`：ignore，不参与主指标。
- 原始 TJU 标签 `1..16`：映射为训练 ID `0..15`。
- LAS 输出字段 `m0_plus_intensity_pred_tju_label = m0_plus_intensity_pred_train_id + 1`。

### 3.3 H5 资产

M0 partition H5 已包含 intensity，因此直接只读复用；partition checkpoint、semantic H5 与 semantic checkpoint 均重新生成。

| 阶段 | 类型 | hash | train/val/test | 约占空间 |
| --- | --- | --- | --- | ---: |
| A | partition，复用 | `tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0` | 36/8/8 | 3.25 GB |
| A | semantic，新生成 | `tju_dpcss_m0_plus_intensity_v010_semantic_rgbi_r20_pctile2_full16ignore0` | 36/8/8 | 3.56 GB |
| B | partition，复用 | `tju_dpcss_m0_v003m_pctile3_official_rgb_r20_pctile3_full16ignore0` | 72/16/16 | 5.91 GB |
| B | semantic，新生成 | `tju_dpcss_m0_plus_intensity_v003m_pctile3_semantic_rgbi_r20_pctile3_full16ignore0` | 72/16/16 | 9.10 GB |

Stage A 的 52 个 semantic H5 和 Stage B 的 104 个 semantic H5 均通过逐文件打开、遍历 dataset 并读取尾部元素的完整性检查：

```text
Stage A: checked=52 failed=0
Stage B: checked=104 failed=0
```

## 4. Stage A 结果：0.1 m / pc_tiling=2

### 4.1 Partition

运行目录：`logs/train/runs/2026-07-10_21-03-35`

| 指标 | 结果 |
| --- | ---: |
| 最终 epoch | 800 |
| best epoch | 319 |
| best val o-mIoU | 91.1719 |
| val o-OA at selected epoch | 98.4751 |
| val o-mAcc at selected epoch | 94.1695 |
| test o-mIoU | 90.7887 |
| test o-OA | 98.2172 |
| test o-mAcc | 94.8674 |
| test superpoints | 84,085 |
| points per superpoint | 28.1671 |

### 4.2 Semantic

运行目录：`logs/train/runs/2026-07-10_21-40-34`

| 指标 | 结果 |
| --- | ---: |
| 最终 epoch | 800 |
| best epoch | 549 |
| best val mIoU | 36.4743 |
| val OA at selected epoch | 81.6617 |
| val mAcc at selected epoch | 53.4337 |
| test mIoU | 47.7536 |
| test OA | 86.6128 |
| test mAcc | 59.7588 |
| test loss | 0.2303 |

测试 mIoU 高于验证 mIoU，主要反映 Split-A 的验证场景和测试场景在类别分布与难度上的差异，不能解读为测试集泛化优于训练过程本身。

## 5. Stage B 结果：0.03 m / pc_tiling=3

### 5.1 Partition

运行目录：`logs/train/runs/2026-07-10_23-16-52`

| 指标 | 结果 |
| --- | ---: |
| 最终 epoch | 800 |
| best epoch | 729 |
| best val o-mIoU | 96.3001 |
| val o-OA at selected epoch | 99.2797 |
| val o-mAcc at selected epoch | 97.9906 |
| test o-mIoU | 96.0380 |
| test o-OA | 99.1552 |
| test o-mAcc | 97.9619 |
| test superpoints | 833,231 |
| points per superpoint | 26.4266 |

相较 Stage A，Stage B 的 superpoint 数量增至约 9.91 倍。这一变化同时受到更细 voxel 和 tile 数增加的影响，不应仅用 superpoint 数量判断划分质量；但 o-mIoU、o-OA 和 o-mAcc 均同步提高，说明更细分辨率下的 partition 一致性整体更好。

### 5.2 Semantic

运行目录：`logs/train/runs/2026-07-11_00-16-14`

| 指标 | 结果 |
| --- | ---: |
| 最终 epoch | 800 |
| best epoch | 359 |
| best val mIoU | 47.4547 |
| val OA at selected epoch | 80.5308 |
| val mAcc at selected epoch | 67.7728 |
| test mIoU | 55.2089 |
| test OA | 88.6063 |
| test mAcc | 69.4523 |
| test loss | 0.1294 |

Stage B semantic 的 best checkpoint 出现在 epoch 359，后续训练至 epoch 800 未刷新验证 mIoU。这说明 800 epoch 上限保证了充分训练，但当前 `patience=500` 过大，未能在验证指标长期停滞后节省训练时间。后续可在严格复现实验中保留 800 上限，同时将早停 patience 按验证事件数重新设定。

## 6. 16 类 IoU 与阶段差异

下表所有数值均为测试集 IoU，单位为百分点。`B-A` 表示 Stage B 减 Stage A；`+I-M0` 表示对应分辨率下 M0+intensity 减历史 RGB-only M0。

| Class | Stage A | Stage B | B-A | M0 A | +I-M0 A | M0 B | +I-M0 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| road | 86.300 | 90.289 | +3.989 | 73.451 | +12.849 | 83.394 | +6.895 |
| sidewalk | 72.115 | 75.022 | +2.907 | 50.855 | +21.260 | 68.392 | +6.630 |
| road_marking | 60.117 | 65.946 | +5.829 | 27.881 | +32.236 | 36.935 | +29.011 |
| curb | 38.820 | 51.699 | +12.878 | 25.818 | +13.002 | 39.322 | +12.377 |
| fence | 77.215 | 76.736 | -0.479 | 70.476 | +6.739 | 70.140 | +6.596 |
| building | 52.960 | 61.504 | +8.544 | 53.004 | -0.044 | 47.821 | +13.683 |
| pole | 62.496 | 53.261 | -9.235 | 60.762 | +1.734 | 40.805 | +12.456 |
| tree | 87.210 | 89.849 | +2.640 | 76.207 | +11.003 | 89.043 | +0.806 |
| non_map_object | 71.560 | 70.644 | -0.916 | 50.670 | +20.890 | 68.353 | +2.291 |
| manhole | 0.000 | 3.423 | +3.423 | 0.000 | 0.000 | 0.000 | +3.423 |
| electric_box | 0.000 | 3.779 | +3.779 | 0.000 | 0.000 | 0.974 | +2.805 |
| seat | 26.376 | 83.766 | +57.390 | 15.595 | +10.781 | 76.843 | +6.923 |
| traffic_cone | 3.447 | 26.120 | +22.673 | 0.902 | +2.545 | 1.392 | +24.728 |
| bollard | 36.271 | 25.006 | -11.265 | 24.599 | +11.673 | 30.697 | -5.691 |
| power_line | 45.254 | 56.425 | +11.171 | 51.918 | -6.664 | 48.627 | +7.798 |
| road_divider | 43.916 | 49.872 | +5.956 | 36.722 | +7.194 | 47.257 | +2.614 |

### 6.1 Stage B 相对 Stage A

Stage B 在 12/16 个类别上提高 IoU。最大提升来自：

| 类别 | 提升 |
| --- | ---: |
| seat | +57.390 |
| traffic_cone | +22.673 |
| curb | +12.878 |
| power_line | +11.171 |
| building | +8.544 |
| road_divider | +5.956 |
| road_marking | +5.829 |

下降类别为：

| 类别 | 变化 |
| --- | ---: |
| bollard | -11.265 |
| pole | -9.235 |
| non_map_object | -0.916 |
| fence | -0.479 |

其中 `manhole` 与 `electric_box` 虽从接近 0 提升到 3.423 和 3.779，但绝对水平仍低，不能视为已解决长尾识别问题。Stage B 对 `seat` 和 `traffic_cone` 的大幅改善表明更细体素有利于保留部分小目标结构，但 `bollard` 与 `pole` 的下降也说明类别混淆、样本量和局部几何差异仍需单独分析。

## 7. 与 RGB-only M0 的观测比较

### 7.1 总体语义指标

| 阶段 | 方法 | max epochs（partition/semantic） | mIoU | OA | mAcc | loss |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | M0 RGB | 150/200 | 38.679 | 77.694 | 51.936 | 0.1696 |
| A | M0+intensity RGBI | 800/800 | 47.754 | 86.613 | 59.759 | 0.2303 |
| A | 观测差值 | 不同预算 | +9.075 | +8.919 | +7.823 | +0.0607 |
| B | M0 RGB | 150/200 | 46.875 | 84.112 | 60.372 | 0.1421 |
| B | M0+intensity RGBI | 800/800 | 55.209 | 88.606 | 69.452 | 0.1294 |
| B | 观测差值 | 不同预算 | +8.334 | +4.495 | +9.080 | -0.0127 |

Stage A 中 mIoU、OA 和 mAcc 提高，但 test loss 反而增大，说明类别平均指标改善并不必然伴随更低的整体分类损失；损失还受到类别权重、预测置信度和样本频率影响。Stage B 的四项总体指标方向一致。

### 7.2 可以支持的结论

- 在当前单次运行中，RGBI 版本在两个分辨率下均取得更高 semantic test mIoU。
- `road_marking` 在 Stage A 和 Stage B 分别提高 32.236 和 29.011 个百分点，是最稳定、幅度最大的观测增益之一。
- Stage B 中 15/16 类相对同分辨率 M0 提高，仅 `bollard` 下降。
- 0.03 m RGBI 版本获得本组实验的最高最终语义指标。

### 7.3 不能直接支持的结论

- 不能把全部提升归因于 intensity，因为 M0 与 M0+intensity 的训练 epoch 不一致。
- 不能宣称 intensity 带来稳定统计增益，因为两组实验均为单次运行且 `seed: null`。
- 不能把 Stage B 相对 Stage A 的提升归因于单一因素，因为 voxel 和 pc_tiling 同时改变。
- 当前结果不能替代 Tail-mIoU、Critical-mIoU、Boundary IoU、BFScore 或关键类召回等测绘专项指标。

## 8. 全量场景 LAS 推理结果

### 8.1 输出概览

Stage A 输出目录：

```text
outputs/m0_plus_intensity_v010_pctile2_best_full_scene_las
```

Stage B 输出目录：

```text
outputs/m0_plus_intensity_v003m_pctile3_best_full_scene_las
```

| 阶段 | 场景 | 点数 | tiles | coverage | LAS 大小 |
| --- | --- | ---: | ---: | --- | ---: |
| A | road1-2 | 60,364,040 | 4 | 1-1 | 2,293,836,133 bytes |
| A | road3-2-1 | 69,788,910 | 4 | 1-1 | 3,210,291,869 bytes |
| B | road1-2 | 60,364,040 | 8 | 1-1 | 2,293,836,133 bytes |
| B | road3-2-1 | 69,788,910 | 8 | 1-1 | 3,210,291,869 bytes |

两阶段各约占 5.2 GB。`coverage_min=coverage_max=1` 表明每个原始点均获得且仅获得一次预测结果。

### 8.2 映射检查

| 阶段 | 场景 | 初始 unmatched raw points | unmatched unique voxels | 最大最近邻平方坐标距离 |
| --- | --- | ---: | ---: | ---: |
| A | road1-2 | 21 | 3 | 1 |
| A | road3-2-1 | 0 | 0 | 0 |
| B | road1-2 | 153 | 13 | 1 |
| B | road3-2-1 | 297 | 11 | 1 |

上述少量初始未匹配点通过最近体素映射得到预测，最终 coverage 仍为 1。相对于两景约 1.30 亿点的总规模，该比例很低，但正式数据发布时仍应保留 `summary.json` 作为映射审计证据。

### 8.3 LAS 新增字段

```text
m0_plus_intensity_pred_train_id
m0_plus_intensity_pred_tju_label
m0_plus_intensity_pred_red
m0_plus_intensity_pred_green
m0_plus_intensity_pred_blue
```

## 9. 最终 checkpoint 与校验值

| 阶段 | 类型 | best epoch | 固定路径 | SHA256 |
| --- | --- | ---: | --- | --- |
| A | partition | 319 | `ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_partition.ckpt` | `cdf4736241b8555e178415a472949f6e99d01f836bfabc5494e67f30171f602b` |
| A | semantic | 549 | `ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_semantic.ckpt` | `d3b4a7890711c1b8989824b236e878d50bc4c2b11024148ee9e1279ea07e1b7c` |
| B | partition | 729 | `ckpt/tju_dpcss_m0_plus_intensity_v003m_pctile3_partition.ckpt` | `f4502e2ce4579e63c3eb79fab7ea5ded5d8c366d65aa5d061f231946f2d26b69` |
| B | semantic | 359 | `ckpt/tju_dpcss_m0_plus_intensity_v003m_pctile3_semantic.ckpt` | `e65822d1f5be9dac3df1a01b35d7e39398fbbfc77ff7ae5ba5dff2523d682ce5` |

Partition checkpoint 约 1.3 MB，semantic checkpoint 约 12 MB。

### 9.1 机器精度主指标

以下数值直接来自对应正式 run 的 `metrics.csv`，用于程序化复核：

```text
Stage A partition:
  test/omiou=90.78870391845703
  test/ooa=98.21717071533203
  test/omacc=94.86744689941406

Stage A semantic:
  test/miou=47.75355529785156
  test/oa=86.61278533935547
  test/macc=59.75883102416992
  test/loss=0.23030222952365875

Stage B partition:
  test/omiou=96.03802490234375
  test/ooa=99.15522766113281
  test/omacc=97.96189880371094

Stage B semantic:
  test/miou=55.208892822265625
  test/oa=88.6063232421875
  test/macc=69.45227813720703
  test/loss=0.1293514221906662
```

## 10. 执行时间线

主 autorun ID：`2026-07-10_21-33-11`

| 阶段 | 开始 | 完成 | 约耗时 |
| --- | --- | --- | ---: |
| Stage A semantic smoke/H5 补齐 | 2026-07-10 21:33:11 | 21:40:30 | 7 分 19 秒 |
| Stage A semantic full train | 2026-07-10 21:40:30 | 23:13:25 | 1 小时 32 分 55 秒 |
| Stage A 全量 LAS | 2026-07-10 23:13:25 | 23:16:39 | 3 分 14 秒 |
| Stage B partition full train | 2026-07-10 23:16:49 | 23:52:54 | 36 分 05 秒 |
| Stage B semantic smoke/H5 | 2026-07-10 23:52:54 | 2026-07-11 00:16:08 | 23 分 14 秒 |
| Stage B semantic full train | 2026-07-11 00:16:09 | 04:56:54 | 4 小时 40 分 45 秒 |
| Stage B 全量 LAS | 2026-07-11 04:56:54 | 05:01:32 | 4 分 38 秒 |

续跑 autorun 总时长约 7 小时 28 分。Stage A partition 在此前独立 run 中完成，因此不计入该续跑时长。

## 11. 工程问题与修复

### 11.1 Hydra smoke 参数

Hydra 严格模式要求新 trainer key 使用 `+` 添加：

```text
+trainer.limit_train_batches=1
+trainer.limit_val_batches=1
test=False
```

### 11.2 ANSI checkpoint 路径

早期 best checkpoint 解析器把日志末尾 ANSI 颜色控制码误当成文件名。修复后使用 Python 正则先移除 ANSI 序列，再提取 checkpoint 路径，并用真实日志回归验证。

### 11.3 磁盘占满与截断 H5

Stage A semantic H5 首次生成时 `/media/cvrsg/DDD` 空间耗尽，产生一个截断文件。恢复过程为：

1. 将旧 M0 LAS 和旧 semantic H5 复制到飞牛 NAS。
2. 使用 `rsync -ani --delete` 独立验证零差异。
3. 仅清理严格白名单中的已归档源目录。
4. 使用 `scripts/57_validate_h5_cache.py` 定位唯一截断 H5。
5. 只删除损坏文件并自动重建。
6. 通过 `START_AT=stage_a_semantic` 续跑。

两轮归档共释放约 38 GB，NAS 根目录为：

```text
/mnt/nas/MapMind/Dataset/TJU-DPCSS v2/EZ-SP_M0_Archive_20260710
```

实验结束后 `/media/cvrsg/DDD` 仅剩约 16 GB，使用率约 97%。在开展下一轮实验前，应先将两阶段 LAS、非活跃日志或可复用 H5 按复制、校验、清理流程归档，避免再次产生截断文件。

## 12. 结果解释

### 12.1 分辨率效应

Stage B 相比 Stage A 的 semantic mIoU 提高 7.455 个百分点，mAcc 提高 9.693 个百分点，test loss 降低 0.101。更细 voxel 保留了更多局部几何和反射强度细节，并使 partition o-mIoU 提高 5.249 个百分点。该结果与 `curb`、`road_marking`、`seat` 和 `traffic_cone` 的明显提升一致。

但 Stage B 同时把 `pc_tiling` 从 2 改为 3，因此提升是 voxel 分辨率、tile 范围、样本组织和训练动态的联合结果。需要额外设计同 voxel、不同 pc_tiling 的受控实验，才能拆分各因素贡献。

### 12.2 Intensity 的潜在作用

在两个分辨率下，RGBI 版本的 test mIoU 均高于相应 RGB-only 历史结果，且 `road_marking`、`curb` 等反射属性与材质差异可能较明显的类别均获得较大观测提升。这与 intensity 提供额外表面反射信息的预期一致，但当前证据仍不能排除训练预算和随机初始化的影响。

### 12.3 长尾类别

Stage B 将 `seat` 提高到 83.766、`traffic_cone` 提高到 26.120，但 `manhole` 和 `electric_box` 仍低于 4，`bollard` 反而下降到 25.006。总体 mIoU 的提升没有消除长尾类别不均衡问题。下一阶段应结合类别采样、损失重加权和关键类专项指标，而不是继续只增加训练 epoch。

## 13. 证据边界与局限

1. **训练预算不一致**：历史 M0 主要使用 partition 150/semantic 200 epoch，本轮 M0+intensity 使用 800/800 epoch。
2. **随机种子未锁定**：最终 Hydra 中 `seed: null`，无法评估随机波动。
3. **单次运行**：每个配置只有一个正式 run，没有均值、标准差或置信区间。
4. **Stage A/B 非单变量比较**：voxel 与 pc_tiling 同时改变。
5. **指标不完整**：当前仅有总体语义指标、per-class IoU 和 partition 指标，尚未生成 Tail-mIoU、Critical-mIoU、Boundary IoU、BFScore、关键类召回和拓扑/矢量化指标。
6. **场景规模有限**：测试集仅含两个 Split-A 场景，不能代表所有道路形态、采集条件和强度分布。
7. **最佳 epoch 较早**：Stage B semantic best 在 epoch 359，继续训练至 800 未提升验证 mIoU，表明训练预算存在明显冗余。

## 14. 下一步建议

### 14.1 严格 intensity 消融

优先执行以下四组同预算实验：

```text
M0 RGB Stage A:           0.1 m, pc_tiling=2, 800 epochs
M0+intensity Stage A:     0.1 m, pc_tiling=2, 800 epochs
M0 RGB Stage B:           0.03 m, pc_tiling=3, 800 epochs
M0+intensity Stage B:     0.03 m, pc_tiling=3, 800 epochs
```

每组固定相同 seed，至少运行 3 个 seed，报告均值、标准差和逐类差值。若资源有限，可先以 Stage B 为主配置补齐 RGB-only 800-epoch 对照。

### 14.2 训练效率

- 保持 `max_epochs=800` 作为上限，但将 early stopping patience 调整为 30-50 个验证事件。
- 记录 best epoch 分布，若多数 run 在 300-450 epoch 达到峰值，可把默认预算下调。
- 保留 best checkpoint 测试，不使用 last checkpoint 代替。

### 14.3 长尾与测绘关键类

- 对 `manhole`、`electric_box`、`traffic_cone`、`bollard` 等类别增加 class-aware sampling。
- 评估 focal loss 权重、Lovasz 类损失或关键类重加权。
- 补充 Tail-mIoU、Critical-mIoU、关键类 Recall、Boundary IoU 和 BFScore。
- 对 `pole` 与 `bollard` 的混淆进行点云可视化和混淆矩阵分析。

### 14.4 资产管理

- 将四个固定 checkpoint、两阶段 H5 和两阶段 LAS 同步到 NAS。
- 对归档文件记录 SHA256 和文件清单。
- 在下一轮预处理前保证 `/media/cvrsg/DDD` 至少有 40-50 GB 可用空间。

## 15. 复现与证据路径

完整流程文档：

```text
experiments/tju_dpcss_m0_plus_intensity/TJU-DPCSS_M0+intensity完整训练与推理方案_20260710.md
```

实验记录：

```text
experiments/tju_dpcss_m0_plus_intensity/EXPERIMENT_RECORD_20260710.md
```

Autorun 状态与时间线：

```text
logs/m0_plus_intensity_autorun/2026-07-10_21-33-11/status.txt
logs/m0_plus_intensity_autorun/2026-07-10_21-33-11/timeline.tsv
```

正式运行目录：

```text
Stage A partition: logs/train/runs/2026-07-10_21-03-35
Stage A semantic:  logs/train/runs/2026-07-10_21-40-34
Stage B partition: logs/train/runs/2026-07-10_23-16-52
Stage B semantic:  logs/train/runs/2026-07-11_00-16-14
```

## 16. 最终结论

M0+intensity 已在 TJU-DPCSS Split-A 上完成从 partition、semantic H5 生成、semantic 训练、best checkpoint 测试到两景全量 LAS 输出的两阶段闭环。Stage B 达到 `test mIoU=55.2089`，高于 Stage A 的 `47.7536`，并在多数类别上获得更高 IoU。与历史 RGB-only M0 相比，两个分辨率下均观察到超过 8 个百分点的 mIoU 提升。

当前结果证明 RGBI 输入方案在工程上可部署、可训练、可推理，并提供了具有竞争力的单次运行结果；但由于训练预算不一致、随机种子未固定且缺少重复实验，尚不足以把提升严格归因于 intensity。下一步最重要的工作不是继续增加 epoch，而是补齐同预算、多 seed 的 RGB/RGBI 成对消融，并加入长尾、边界和测绘关键类专项指标。
