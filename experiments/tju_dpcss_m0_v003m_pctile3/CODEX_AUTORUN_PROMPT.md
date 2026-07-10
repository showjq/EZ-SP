# Codex 自动部署与运行提示词

请在 4090 服务器上部署并运行本仓库的 TJU-DPCSS M0 v0.03m + pc_tiling=3 实验。

1. 先阅读 `README.md`、`experiments/tju_dpcss_m0_v003m_pctile3/README.md`、`experiments/tju_dpcss_m0_v003m_pctile3/EXPERIMENT_RECORD_20260710.md`。
2. 确认 `WORKSPACE`、`PROJECT`、`DATA_ROOT`、`RAW_SOURCE` 路径；如果不同，按 README 覆盖环境变量。
3. 运行 `scripts/48_validate_tju_dpcss_m0_v003m_pctile3_package.sh` 检查代码包。
4. 运行 `scripts/45_run_tju_dpcss_m0_v003m_pctile3_ezsp.sh path_check` 和 `prepare_raw`。
5. 依次执行 `partition_smoke`、`partition_train`、复制 best partition checkpoint、`semantic_smoke`、`semantic_train`、复制 best semantic checkpoint。
6. 运行 `scripts/47_run_export_tju_dpcss_m0_v003m_pctile3_las.sh` 对 Split-A 两个 test scenes 全量推理并导出 LAS。
7. 保存训练 run id、best checkpoint、SHA256、`cache_counts`、test metrics、LAS output summary，更新 `experiments/tju_dpcss_m0_v003m_pctile3/results/`。

必须保持 M0 官方设置不变，仅使用 `datamodule.voxel=0.03`、`datamodule.pc_tiling=3` 以及 README 中指定的独立 hash/checkpoint/output 名称。不要把 `.las`、`.ckpt`、`.h5`、`logs`、`outputs` 提交到 GitHub。
