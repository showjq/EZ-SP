from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def read(path: str) -> str:
    full_path = ROOT / path
    require(full_path.exists(), f"Missing required file: {path}")
    return full_path.read_text(encoding="utf-8")


def require_contains(path: str, *needles: str) -> None:
    text = read(path)
    for needle in needles:
        require(needle in text, f"{path} does not contain {needle!r}")


def require_absent(path: str, *needles: str) -> None:
    text = read(path)
    for needle in needles:
        require(needle not in text, f"{path} unexpectedly contains {needle!r}")


def verify_configs() -> None:
    require_contains(
        "configs/datamodule/partition/tju_dpcss_m0_plus_intensity_ezsp.yaml",
        "/datamodule/partition/tju_dpcss_m0_official_ezsp.yaml",
        "partition_hf:",
        "  - rgb",
        "  - intensity",
    )
    require_contains(
        "configs/datamodule/semantic/tju_dpcss_m0_plus_intensity_ezsp.yaml",
        "/datamodule/semantic/tju_dpcss_m0_official_ezsp.yaml",
        "tju_dpcss_m0_plus_intensity_v010_pctile2_partition.ckpt",
        "tju_dpcss_m0_plus_intensity_v010_semantic_rgbi_r20_pctile2_full16ignore0",
        "partition_hf:",
        "  - intensity",
        "post_cnn_point_hf:",
        "  - elevation",
        "  - rgb",
    )
    require_contains(
        "configs/experiment/partition/tju_dpcss_m0_plus_intensity_ezsp.yaml",
        "override /datamodule: partition/tju_dpcss_m0_plus_intensity_ezsp.yaml",
        "optimized_metric: val/omiou",
        "max_epochs: 800",
    )
    require_contains(
        "configs/experiment/semantic/tju_dpcss_m0_plus_intensity_ezsp.yaml",
        "override /datamodule: semantic/tju_dpcss_m0_plus_intensity_ezsp.yaml",
        "optimized_metric: val/miou",
        "max_epochs: 800",
        "train_cnn_from_scratch: False",
        "freeze_cnn: False",
    )


def verify_scripts() -> None:
    require_contains(
        "scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh",
        "experiment=partition/tju_dpcss_m0_plus_intensity_ezsp",
        "experiment=semantic/tju_dpcss_m0_plus_intensity_ezsp",
        "tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0",
        "tju_dpcss_m0_plus_intensity_v010_semantic_rgbi_r20_pctile2_full16ignore0",
        "M0_PLUS_INTENSITY_PARTITION_CKPT",
    )
    require_absent(
        "scripts/49_run_tju_dpcss_m0_plus_intensity_ezsp.sh",
        "M0+intensity_PARTITION_CKPT",
    )
    require_contains(
        "scripts/50_run_tju_dpcss_m0_plus_intensity_v003m_pctile3_ezsp.sh",
        "VOXEL=\"${VOXEL:-0.03}\"",
        "PC_TILING=\"${PC_TILING:-3}\"",
        "tju_dpcss_m0_v003m_pctile3_official_rgb_r20_pctile3_full16ignore0",
        "tju_dpcss_m0_plus_intensity_v003m_pctile3_semantic_rgbi_r20_pctile3_full16ignore0",
        "M0_PLUS_INTENSITY_PARTITION_CKPT",
    )
    require_absent(
        "scripts/50_run_tju_dpcss_m0_plus_intensity_v003m_pctile3_ezsp.sh",
        "M0+intensity_PARTITION_CKPT",
    )
    require_contains(
        "scripts/46_export_tju_dpcss_m0_v003m_pctile3_best_test_las.py",
        "--prediction-namespace",
        "--output-suffix",
        "set_prediction_namespace(args.prediction_namespace)",
    )
    require_contains(
        "scripts/51_run_export_tju_dpcss_m0_plus_intensity_v010_las.sh",
        "--prediction-namespace m0_plus_intensity",
        "tju_dpcss_m0_plus_intensity_v010_pctile2_semantic.ckpt",
    )
    require_contains(
        "scripts/52_run_export_tju_dpcss_m0_plus_intensity_v003m_pctile3_las.sh",
        "--prediction-namespace m0_plus_intensity",
        "datamodule.voxel=0.03",
        "datamodule.pc_tiling=3",
    )
    require_contains(
        "scripts/54_autorun_tju_dpcss_m0_plus_intensity_two_stage.sh",
        "STAGE_A_MIN_MIOU",
        "START_AT",
        "stage_a_semantic",
        "ansi_escape",
        "partition_smoke",
        "partition_train",
        "semantic_smoke",
        "semantic_train",
        "+trainer.limit_train_batches=1",
        "+trainer.limit_val_batches=1",
        "51_run_export_tju_dpcss_m0_plus_intensity_v010_las.sh",
        "52_run_export_tju_dpcss_m0_plus_intensity_v003m_pctile3_las.sh",
    )


def main() -> int:
    try:
        verify_configs()
        verify_scripts()
    except Exception as exc:
        print(f"M0+intensity static verification failed: {exc}", file=sys.stderr)
        return 1

    print("M0+intensity static verification passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
