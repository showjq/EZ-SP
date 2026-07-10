# TJU-DPCSS M0+intensity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add normalized LAS intensity to the earliest shared EZ-SP point encoder input, then run controlled 0.1 m and 0.03 m M0+intensity experiments on the 4090 server.

**Architecture:** Keep XYZ as sparse spatial coordinates and change the shared PointStage CNN feature tensor from RGB to RGB+intensity. Reuse existing M0 partition H5 caches, train new four-channel partition models, generate new semantic caches, and train new semantic models without changing the post-CNN elevation+RGB path.

**Tech Stack:** Hydra, PyTorch Lightning, TorchSparse PointStage CNN, PyTorch Geometric, HDF5/NAG caches, Bash runners, pytest, LAS/laspy, NVIDIA RTX 4090 24 GB.

## Global Constraints

- Split-A, `full16_ignore0`, class order, model widths, losses, optimizer settings, sampling settings, and evaluation metrics remain unchanged from M0.
- Stage A uses `voxel=0.1`, `pc_tiling=2`; Stage B uses `voxel=0.03`, `pc_tiling=3`.
- `partition_hf=[rgb,intensity]`; XYZ remains `pos/coords`; `post_cnn_point_hf=[elevation,rgb]`.
- Existing M0 partition H5 caches are reused read-only.
- M0 semantic H5 and all M0 checkpoints are not reused as M0+intensity artifacts.
- All M0+intensity hashes, checkpoints, logs, results, and LAS outputs use independent names.
- No M0 file or directory is deleted, overwritten, renamed, or moved.

---

### Task 1: Add Failing Hydra Composition Tests

**Files:**
- Modify: `tests/test_tju_dpcss.py`

**Interfaces:**
- Consumes: existing `compose_config()` test helper and M0 experiment configs.
- Produces: `test_tju_m0_plus_intensity_experiments_use_four_channel_shared_encoder` covering partition and semantic configurations.

- [ ] Add a parametrized test composing `partition/tju_dpcss_m0_plus_intensity_ezsp` and `semantic/tju_dpcss_m0_plus_intensity_ezsp`.
- [ ] Assert `partition_hf == ['rgb', 'intensity']`, `point_hf == ['rgb', 'intensity']`, `num_hf_partition == 4`, and `model.net.point_cnn[0] == 4`.
- [ ] For semantic, assert `post_cnn_point_hf == ['elevation', 'rgb']`, intensity is absent from the post-CNN list, and the semantic hash contains `m0_plus_intensity`.
- [ ] Run `python -m pytest tests/test_tju_dpcss.py -q` and confirm failure because M0+intensity configs do not exist.

### Task 2: Add M0+intensity Datamodule Configs

**Files:**
- Create: `configs/datamodule/partition/tju_dpcss_m0_plus_intensity_ezsp.yaml`
- Create: `configs/datamodule/semantic/tju_dpcss_m0_plus_intensity_ezsp.yaml`

**Interfaces:**
- Consumes: M0 datamodule defaults and existing H5 fields `rgb`, `intensity`, and `pos`.
- Produces: a four-channel partition PointStage and a semantic datamodule initialized by an M0+intensity partition checkpoint.

- [ ] Make the partition config inherit `partition/tju_dpcss_m0_official_ezsp` and override only `partition_hf` to `[rgb, intensity]`.
- [ ] Keep the 0.1 M0 partition `custom_hash` as the default so existing H5 is selected.
- [ ] Build the semantic config from the M0 semantic base, M0+intensity partition config, and semantic EZ-SP defaults.
- [ ] Set the default M0+intensity 0.1 partition checkpoint path and new semantic cache hash.
- [ ] Keep `post_cnn_point_hf` exactly `[elevation, rgb]`.

### Task 3: Add M0+intensity Experiment Configs

**Files:**
- Create: `configs/experiment/partition/tju_dpcss_m0_plus_intensity_ezsp.yaml`
- Create: `configs/experiment/semantic/tju_dpcss_m0_plus_intensity_ezsp.yaml`

**Interfaces:**
- Consumes: M0+intensity datamodules and unchanged M0 partition/semantic model settings.
- Produces: independently named Lightning runs with the same optimization settings as M0.

- [ ] Copy the M0 partition experiment settings and change only datamodule selection, tags, and logger name.
- [ ] Copy the M0 semantic experiment settings and change only datamodule selection, tags, and logger name.
- [ ] Set partition and semantic max epochs to 800; preserve validation frequency, precision, loss, learning rate, model widths, and `freeze_cnn=False`.
- [ ] Run the targeted pytest test and confirm both configs compose with a four-channel first CNN layer.

### Task 4: Add Two-Stage Runner Scripts

**Files:**
- Create: `scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh`
- Create: `scripts/50_run_tju_dpcss_m0_plus_intensity_v003m_pctile3_ezsp.sh`

**Interfaces:**
- Consumes: M0+intensity experiment configs, existing partition H5 hashes, and server environment variables.
- Produces: `cache_counts`, `partition_smoke`, `partition_train`, `semantic_smoke`, and `semantic_train` commands for both stages.

- [ ] Implement the 0.1 base runner with M0+intensity experiment names, reused M0 partition hash, new semantic hash, and fixed M0+intensity checkpoint path.
- [ ] Make semantic commands fail early when the M0+intensity partition checkpoint is absent.
- [ ] Implement the 0.03 wrapper by overriding voxel, pc_tiling, reused M0 0.03 partition hash, new semantic hash, run name, and checkpoint path.
- [ ] Keep all Hydra overrides visible in the command output.
- [ ] Check both scripts with `bash -n` on Linux.

### Task 5: Add Export Wrappers And Static Validator

**Files:**
- Create: `scripts/51_run_export_tju_dpcss_m0_plus_intensity_v010_las.sh`
- Create: `scripts/52_run_export_tju_dpcss_m0_plus_intensity_v003m_pctile3_las.sh`
- Create: `scripts/53_verify_tju_dpcss_m0_plus_intensity_static.py`

**Interfaces:**
- Consumes: generic script `46_export_tju_dpcss_m0_v003m_pctile3_best_test_las.py`, M0+intensity checkpoints, and semantic hashes.
- Produces: version-correct full-scene LAS exports and a quick package consistency check.

- [ ] Pass the M0+intensity experiment, partition checkpoint, semantic checkpoint, voxel, pc_tiling, semantic hash, and output directory explicitly in each export wrapper.
- [ ] Validate that the M0+intensity configs contain early intensity but no post-CNN intensity.
- [ ] Validate independent M0+intensity names and unchanged M0 files.
- [ ] Run Python compilation, static validation, and targeted pytest tests.

### Task 6: Sync And Validate On 4090

**Files:**
- Sync only files created or modified by Tasks 1-5 to `/media/cvrsg/DDD/EZSP/Extended-EZSP-workspace/code/superpoint_transformer`.

**Interfaces:**
- Consumes: local verified M0+intensity code.
- Produces: a server checkout ready for execution without touching M0 artifacts.

- [ ] Record remote git status and preserve unrelated server changes.
- [ ] Sync M0+intensity files with `rsync -rt`; do not use delete options.
- [ ] Run `python -m pytest tests/test_tju_dpcss.py -q` in the `spt` environment.
- [ ] Run `python scripts/53_verify_tju_dpcss_m0_plus_intensity_static.py`.
- [ ] Confirm partition cache counts and inspect one H5 intensity dataset for each voxel version.

### Task 7: Execute Stage A At 0.1 m

**Files:**
- Outputs: new M0+intensity logs, semantic H5 hash, checkpoints, metrics, and LAS files on 4090.

**Interfaces:**
- Consumes: reused M0 0.1 partition H5 and M0+intensity code.
- Produces: M0+intensity 0.1 partition/semantic best checkpoints and test results.

- [ ] Run one-batch partition smoke and verify four input channels.
- [ ] Run full partition training and copy the selected best checkpoint to `ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_partition.ckpt`.
- [ ] Record run ID, best epoch, best partition metrics, and SHA256.
- [ ] Run semantic smoke, generating the new semantic cache; confirm `36/8/8` files.
- [ ] Run full semantic training and copy the selected best checkpoint to `ckpt/tju_dpcss_m0_plus_intensity_v010_pctile2_semantic.ckpt`.
- [ ] Record test metrics, per-class metrics, run ID, best epoch, and SHA256.
- [ ] Export both test scenes and confirm coverage min/max equals one.
- [ ] Compare with M0 0.1 and apply the Stage A gate from the design.

### Task 8: Execute Stage B At 0.03 m

**Files:**
- Outputs: new M0+intensity 0.03 logs, semantic H5 hash, checkpoints, metrics, and LAS files on 4090.

**Interfaces:**
- Consumes: reused M0 0.03 partition H5 and a passed Stage A gate.
- Produces: final high-resolution M0+intensity results.

- [ ] Run one-batch partition smoke and verify four input channels.
- [ ] Run full partition training and fix the best checkpoint as `ckpt/tju_dpcss_m0_plus_intensity_v003m_pctile3_partition.ckpt`.
- [ ] Run semantic smoke and generate `72/16/16` new semantic cache files without OOM.
- [ ] Run full semantic training and fix the best semantic checkpoint.
- [ ] Export both test scenes and confirm one-to-one coverage.
- [ ] Compare against M0 0.03 metrics and preserve all per-class outputs.

### Task 9: Archive And Report

**Files:**
- Create: `experiments/tju_dpcss_m0_plus_intensity/EXPERIMENT_RECORD_20260710.md`
- Create: `experiments/tju_dpcss_m0_plus_intensity/results/summary.json`
- Create: `experiments/tju_dpcss_m0_plus_intensity/results/m0_vs_m0_plus_intensity_metrics.csv`
- Create: `experiments/tju_dpcss_m0_plus_intensity/README.md`

**Interfaces:**
- Consumes: both completed stages and M0 baseline records.
- Produces: a reproducible, auditable M0+intensity package and paired comparison.

- [ ] Record exact commands, effective Hydra overrides, cache hashes/counts, run IDs, checkpoint paths/SHA256, metrics, GPU information, and LAS summaries.
- [ ] Compare only matched voxel/pc_tiling pairs.
- [ ] State whether additional seeds are required under the less-than-1.0-point effect rule.
- [ ] Run package validation and inspect git diff before committing M0+intensity source and documentation.
