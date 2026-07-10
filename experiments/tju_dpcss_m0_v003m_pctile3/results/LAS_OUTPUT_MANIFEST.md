# LAS Output Manifest

本目录只提交小型结果摘要，不提交 LAS 大文件。以下 LAS 可通过仓库根目录命令重新生成：

```bash
bash scripts/47_run_export_tju_dpcss_m0_v003m_pctile3_las.sh
```

输出目录：

```bash
outputs/m0_v003m_pctile3_best_full_scene_las_20260710
```

| scene | output LAS | points | coverage | size |
| --- | --- | ---: | --- | ---: |
| `road1-2` | `road1-2_m0_best_pred.las` | 60,364,040 | `1-1` | 2,293,836,133 bytes |
| `road3-2-1` | `road3-2-1_m0_best_pred.las` | 69,788,910 | `1-1` | 3,210,291,869 bytes |

每个 LAS 包含 extra dimensions：

- `m0_pred_train_id`
- `m0_pred_tju_label`
- `m0_pred_red`
- `m0_pred_green`
- `m0_pred_blue`

对应 JSON 摘要见 `summary.json`。
