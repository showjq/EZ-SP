# TJU-DPCSS M1 Early Intensity 实验记录

## 当前状态

截至 2026-07-10 17:58 CST，两阶段实验已在 4090 服务器排队执行。服务器上的 Detectron2 任务 PID `890866` 正占用 GPU，预计剩余约 11 小时 49 分。为避免显存冲突，M1 autorun PID `949440` 正等待该进程退出。

```text
autorun state: WAITING
autorun pid:   949440
blocker pid:   890866
run id:        2026-07-10_17-58-46
```

服务器状态文件：

```text
logs/m1_early_intensity_autorun/2026-07-10_17-58-46/status.txt
```

总启动日志：

```text
logs/m1_early_intensity_autorun/launcher_20260710.log
```

## 代码版本

本地隔离分支：`feature/m1-early-intensity`。

```text
04bc927 docs: design M1 early intensity experiment
faf61a2 chore: ignore local worktrees
270eea9 feat: add M1 early intensity experiment
```

autorun 脚本与本记录的后续提交应接在 `270eea9` 之后。

## 启动前验证

4090 `spt` 环境：

```text
M1 static verification passed
19 passed in 7.25s
```

已验证：

- partition 和 semantic 的 Hydra 配置均解析为 `partition_hf=[rgb,intensity]`。
- `point_hf=[rgb,intensity]`。
- `num_hf_partition=4`。
- `model.net.point_cnn[0]=4`。
- XYZ 不在 `partition_hf` 中。
- semantic `post_cnn_point_hf=[elevation,rgb]`。
- 4 个阶段运行/导出 shell 与 autorun 均通过 `bash -n`。
- autorun 使用 M0 完成日志实测读取 `test/miou=46.87486267089844`。
- Stage A 门控函数实测可正确接受 `21.1 >= 21.09202003479004`。
- 四个 M1 固定 checkpoint 在启动前均不存在。

## 数据与缓存

原始 LAS 与训练 LAS 均为 13 个。

Stage A：

```text
partition hash: tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0
partition H5:   train=36, val=8, test=8
semantic hash:  tju_dpcss_m1_early_intensity_v010_semantic_rgbi_r20_pctile2_full16ignore0
semantic H5:    train=0, val=0, test=0 before execution
```

Stage B：

```text
partition hash: tju_dpcss_m0_v003m_pctile3_official_rgb_r20_pctile3_full16ignore0
partition H5:   train=72, val=16, test=16
semantic hash:  tju_dpcss_m1_early_intensity_v003m_pctile3_semantic_rgbi_r20_pctile3_full16ignore0
semantic H5:    train=0, val=0, test=0 before execution
```

此前代表样本审计：

| voxel | intensity shape | max | nonzero |
| --- | --- | ---: | ---: |
| 0.1 m | `(256137, 1)` | 0.953125 | 250487 |
| 0.03 m | `(1107711, 1)` | 0.9765625 | 1074093 |

## 实际启动命令

```bash
nohup env \
  BLOCKER_PID=890866 \
  WAIT_SECONDS=300 \
  PYTHON=/home/cvrsg/anaconda3/envs/spt/bin/python \
  bash scripts/54_autorun_tju_dpcss_m1_two_stage.sh \
  > logs/m1_early_intensity_autorun/launcher_20260710.log \
  2>&1 < /dev/null &
```

autorun 顺序：

```text
等待 GPU
-> Stage A path/cache check
-> Stage A partition smoke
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

- partition run ID：待生成
- partition best epoch/path/SHA256：待生成
- partition test metrics：待生成
- semantic cache counts：待生成，目标 36/8/8
- semantic run ID：待生成
- semantic best epoch/path/SHA256：待生成
- semantic test metrics：待生成
- 两景 LAS summary：待生成
- Stage A gate：待判定

### Stage B

- partition run ID：待生成
- partition best epoch/path/SHA256：待生成
- partition test metrics：待生成
- semantic cache counts：待生成，目标 72/16/16
- semantic run ID：待生成
- semantic best epoch/path/SHA256：待生成
- semantic test metrics：待生成
- 两景 LAS summary：待生成
