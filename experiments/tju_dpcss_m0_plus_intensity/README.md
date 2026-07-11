# TJU-DPCSS M0+intensity

本目录记录在官方 EZ-SP 输入范式上增加 LiDAR intensity 的受控实验。完整复现流程见：

- `TJU-DPCSS_M0+intensity完整训练与推理方案_20260710.md`
- `TJU-DPCSS_M0+intensity两阶段实验结果总结_20260711.md`
- `EXPERIMENT_RECORD_20260710.md`
- `../../docs/superpowers/specs/2026-07-10-tju-dpcss-m0-plus-intensity-design.md`
- `../../docs/superpowers/plans/2026-07-10-tju-dpcss-m0-plus-intensity.md`

实验只改变共享 PointStage SparseCNN 的输入特征：

```text
M0: RGB  -> 3 -> 32 -> 32 -> 32
M0+intensity: RGBI -> 4 -> 32 -> 32 -> 32
```

XYZ 继续只作为稀疏坐标，语义阶段 CNN 后拼接特征仍为 elevation+RGB。M0+intensity 复用包含 intensity 的 M0 partition H5，但重新训练 partition checkpoint、重新生成 semantic H5、重新训练 semantic checkpoint。

服务器主入口：

```bash
bash scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh path_check
```

Stage A 使用 `voxel=0.1, pc_tiling=2`；通过门控后，Stage B 使用 `voxel=0.03, pc_tiling=3`。
Partition 与 semantic 的 `trainer.max_epochs` 均为 800，验证频率保持每 10 epoch 一次。

GPU 被其他任务占用时，可使用排队执行器：

```bash
BLOCKER_PID=<current_gpu_pid> \
PYTHON=/home/cvrsg/anaconda3/envs/spt/bin/python \
bash scripts/54_autorun_tju_dpcss_m0_plus_intensity_two_stage.sh
```

它会等待 GPU 空闲，完整执行 Stage A，并仅在 `test/miou >= 21.092020` 时继续 Stage B。
