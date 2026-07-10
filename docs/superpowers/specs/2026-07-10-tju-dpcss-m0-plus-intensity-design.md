# TJU-DPCSS M0+intensity Design

## Objective

Build and run a controlled EZ-SP experiment that adds LiDAR intensity at the earliest shared point encoder input while preserving the original EZ-SP treatment of XYZ as sparse spatial coordinates.

The experiment has two paired stages:

1. `voxel=0.1`, `pc_tiling=2`, compared only with the matching M0 0.1 baseline.
2. `voxel=0.03`, `pc_tiling=3`, compared only with the matching M0 0.03 baseline.

The experiment identifier is `M0+intensity`.

Both partition and semantic training use `trainer.max_epochs=800`, while the
validation frequency and all other optimization settings remain unchanged.

## Scientific Variable

The only intentional model-input change is:

```yaml
partition_hf: [rgb]
```

to:

```yaml
partition_hf: [rgb, intensity]
```

This changes the shared sparse CNN input from three channels to four channels:

```text
M0: RGB               -> PointStage SparseCNN 3 -> 32 -> 32 -> 32
M0+intensity: RGB + intensity   -> PointStage SparseCNN 4 -> 32 -> 32 -> 32
```

XYZ remains in `data.pos/coords` and controls sparse convolution locations and neighborhoods. Raw XYZ is not duplicated into `data.x`.

The semantic post-CNN feature path remains unchanged:

```yaml
post_cnn_point_hf: [elevation, rgb]
```

Intensity is therefore introduced only at the shared point encoder input. It is not duplicated after the CNN.

## Architecture

```text
LAS/H5
  |- pos [N,3] --------------------------> sparse coordinates
  |- rgb [N,3] + intensity [N,1] -------> data.x [N,4]
                                              |
                                  shared PointStage SparseCNN
                                        4 -> 32 -> 32 -> 32
                                              |
                         +--------------------+--------------------+
                         |                                         |
                  partition training                    semantic CNN initialization
                         |                                         |
                  new partition best                    elevation + RGB post-CNN
                         |                                         |
                  new semantic NAG ------------------------> SPT semantic encoder
```

Partition training starts from random initialization, matching the original M0 training protocol. The old three-channel M0 partition checkpoint is not migrated or warm-started.

Semantic training initializes its shared CNN from the new four-channel partition best checkpoint and keeps `freeze_cnn=False`, matching M0.

## Data And Normalization

The TJU-DPCSS reader already loads LAS intensity and normalizes it to `[0,1]`. Existing representative H5 files contain nonzero intensity values.

M0+intensity reuses those stored values without changing normalization. No intensity jitter, dropout, histogram equalization, log transform, or dataset-wide standardization is added in the main experiment. These would be separate ablations.

## Cache Reuse Boundary

### Reused

Existing partition H5 caches are reused because they already contain `rgb`, `intensity`, `pos`, labels, and the required full-resolution mapping fields:

- M0 0.1 partition cache: `36/8/8` train/val/test files.
- M0 0.03 partition cache: `72/16/16` train/val/test files.

The M0+intensity partition datamodule points to the matching M0 partition `custom_hash`. No symlink, copy, rename, or regeneration is required.

### Not Reused

The following M0 artifacts are not valid M0+intensity artifacts:

- M0 partition checkpoints: first convolution expects three channels.
- M0 semantic H5: hierarchy and partition were produced by the RGB-only partition CNN.
- M0 semantic checkpoints: first convolution expects three channels and the learned hierarchy differs.

Each M0+intensity stage writes a new partition checkpoint, semantic cache hash, semantic checkpoint, log namespace, result directory, and LAS output directory.

## Experiment Names

### Stage A: 0.1 m

```text
run prefix:       tju_dpcss_m0_plus_intensity_v010_pctile2
partition cache:  tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0
partition ckpt:   ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_partition.ckpt
semantic cache:   tju_dpcss_m0_plus_intensity_v010_semantic_rgbi_r20_pctile2_full16ignore0
semantic ckpt:    ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_semantic.ckpt
LAS output:       outputs/m0_plus_intensity_v010_pctile2_best_full_scene_las
```

### Stage B: 0.03 m

```text
run prefix:       tju_dpcss_m0_plus_intensity_v003m_pctile3
partition cache:  tju_dpcss_m0_v003m_pctile3_official_rgb_r20_pctile3_full16ignore0
partition ckpt:   ckpt/tju_dpcss_m0_plus_intensity_v003m_pctile3_partition.ckpt
semantic cache:   tju_dpcss_m0_plus_intensity_v003m_pctile3_semantic_rgbi_r20_pctile3_full16ignore0
semantic ckpt:    ckpt/tju_dpcss_m0_plus_intensity_v003m_pctile3_semantic.ckpt
LAS output:       outputs/m0_plus_intensity_v003m_pctile3_best_full_scene_las
```

## Two-Stage Execution

### Stage A Gate

Run static composition tests, a one-batch partition smoke, full partition training, semantic cache generation, a one-batch semantic smoke, full semantic training, test evaluation, and two-scene LAS export at 0.1 m.

Proceed to 0.03 m only after all of the following hold:

- Effective `partition_hf` and `point_hf` are `['rgb', 'intensity']`.
- `num_hf_partition=4` and the first CNN channel count is 4.
- `post_cnn_point_hf=['elevation', 'rgb']`.
- Existing partition cache count remains `36/8/8`.
- New semantic cache count reaches `36/8/8`.
- No NaN, shape mismatch, OOM, or missing-key error occurs.
- Test metrics and per-class IoU are produced.
- Full-scene LAS coverage is exactly one for every raw point.

If 0.1 semantic mIoU drops by more than 3.0 absolute points from the matching M0 result, stop before Stage B and diagnose feature ordering, normalization, cache selection, checkpoint loading, and seed parity.

### Stage B Gate

Repeat the same flow at 0.03 m with `pc_tiling=3`.

Required counts are `72/16/16` for the reused partition cache and the new semantic cache. The semantic preprocessing must stay within the 4090 24 GB limit. Do not reduce voxel resolution, change the split, alter model width, use mixed precision, or change sampling parameters unless a separately named recovery experiment is approved.

## Comparison Policy

Each M0+intensity result is compared only with its matching M0 baseline:

| Pair | Baseline | Treatment |
| --- | --- | --- |
| A | M0 0.1 / pc_tiling=2 | M0+intensity 0.1 / pc_tiling=2 / early intensity |
| B | M0 0.03 / pc_tiling=3 | M0+intensity 0.03 / pc_tiling=3 / early intensity |

Primary semantic metrics are mIoU, OA, mAcc, per-class IoU, tail-class mean IoU, critical-class mean IoU, and boundary metrics already defined by TJU-DPCSS evaluation.

Partition metrics are o-mIoU, o-OA, o-mAcc, superpoint count, and points per superpoint.

The primary run uses the same seed and unchanged optimization settings as M0. If absolute semantic mIoU change is below 1.0 point, run two additional seeds for both baseline and treatment before claiming an intensity effect.

## Failure Handling

- Missing `intensity` in a partition H5 is a hard error; do not regenerate silently.
- A three-channel checkpoint loaded into a four-channel model is a hard error; do not partially load it.
- Existing semantic cache files under an M0+intensity hash are removed only with explicit confirmation after identifying the failed checkpoint/config provenance.
- Any OOM is first handled by confirming the intended voxel and `pc_tiling`; the scientific configuration is not changed automatically.
- M0 caches, checkpoints, logs, and outputs remain read-only throughout M0+intensity execution.

## Deliverables

- M0+intensity datamodule and experiment configs.
- M0+intensity two-stage runner and LAS export wrappers.
- Static Hydra composition tests and package validation.
- New partition and semantic best checkpoints for both stages.
- New semantic H5 caches for both stages.
- Test metrics, per-class metrics, run IDs, SHA256 values, and LAS summaries.
- A final M0 versus M0+intensity comparison report.
