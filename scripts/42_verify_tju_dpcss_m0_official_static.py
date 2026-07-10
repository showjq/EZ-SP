from __future__ import annotations

import importlib.util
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


def verify_label_mapping() -> None:
    config_path = ROOT / "src" / "datasets" / "tju_dpcss_config.py"
    spec = importlib.util.spec_from_file_location("tju_dpcss_config", config_path)
    require(spec is not None and spec.loader is not None, "Could not load tju_dpcss_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    import numpy as np

    mapped = module.map_tju_labels_to_full16_ignore0(
        np.asarray([0, 1, 2, 10, 16], dtype=np.uint8))
    require(module.FULL16_IGNORE0_NUM_CLASSES == 16, "FULL16_IGNORE0_NUM_CLASSES must be 16")
    require(mapped.tolist() == [16, 0, 1, 9, 15], "full16_ignore0 mapping is wrong")
    require(
        module.FULL16_IGNORE0_TAIL_CLASS_IDS == [9, 10, 11, 12, 13],
        "tail class ids must be shifted to 16-class label space")
    require(
        module.FULL16_IGNORE0_CRITICAL_CLASS_IDS == [2, 3, 6, 9, 10, 11, 12, 13, 15],
        "critical class ids must be shifted to 16-class label space")
    require(
        module.FULL16_IGNORE0_BOUNDARY_CLASS_IDS == [2, 3, 4, 15],
        "boundary class ids must be shifted to 16-class label space")


def verify_dataset_reader() -> None:
    require_contains(
        "src/datasets/tju_dpcss.py",
        'LABEL_MODE_FULL16_IGNORE0 = "full16_ignore0"',
        "LABEL_MODE_FULL16_IGNORE0,",
        "map_tju_labels_to_full16_ignore0(tju_label)",
        "return FULL16_IGNORE0_CLASS_NAMES",
        "return FULL16_IGNORE0_NUM_CLASSES",
        "return FULL16_IGNORE0_STUFF_CLASSES",
        "return FULL16_IGNORE0_CLASS_COLORS",
    )


def verify_configs() -> None:
    base = "configs/datamodule/semantic/tju_dpcss_m0_official.yaml"
    require_contains(
        base,
        "label_mode: full16_ignore0",
        "custom_hash: tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0",
        "num_classes: 16",
        "instance: False",
        "pc_tiling: 2",
        "xy_tiling: null",
        "ignore_index: 16",
        "tail_class_ids: [9, 10, 11, 12, 13]",
        "critical_class_ids: [2, 3, 6, 9, 10, 11, 12, 13, 15]",
        "boundary_class_ids: [2, 3, 4, 15]",
        "sample_graph_r: 20",
        "sample_graph_k: 4",
        "sample_graph_cylindrical: True",
    )
    require_absent(
        base,
        "  - intensity",
        "  - pos",
        "sample_graph_r: 50",
        "num_classes: 17",
        "ignore_index: 17",
    )

    require_contains(
        "configs/datamodule/partition/tju_dpcss_m0_official_ezsp.yaml",
        "- /datamodule/semantic/tju_dpcss_m0_official.yaml",
        "partition_hf:",
        "  - rgb",
        "contour_prior_min_size: [5]",
        "contour_prior_street_prior: False",
    )
    require_contains(
        "configs/datamodule/semantic/tju_dpcss_m0_official_ezsp.yaml",
        "- /datamodule/semantic/tju_dpcss_m0_official.yaml",
        "- /datamodule/partition/tju_dpcss_m0_official_ezsp.yaml",
        "- /datamodule/semantic/default_ezsp.yaml",
        "pretrained_cnn_ckpt_path: ${paths.root_dir}/ckpt/tju_dpcss_m0_official_partition.ckpt",
        "custom_hash: tju_dpcss_m0_official_semantic_rgb_r20_pctile2_full16ignore0",
        "contour_prior_min_size: [5, 30, 90]",
        "post_cnn_point_hf:",
        "  - elevation",
        "  - rgb",
    )
    require_contains(
        "configs/experiment/partition/tju_dpcss_m0_official_ezsp.yaml",
        "override /datamodule: partition/tju_dpcss_m0_official_ezsp.yaml",
        "override /model: partition/default_ezsp.yaml",
        "optimized_metric: val/omiou",
        "name: tju_dpcss_m0_official_partition",
    )
    require_contains(
        "configs/experiment/semantic/tju_dpcss_m0_official_ezsp.yaml",
        "override /datamodule: semantic/tju_dpcss_m0_official_ezsp.yaml",
        "/model/semantic/spt-3.yaml",
        "/model/semantic/_point_cnn.yaml",
        "optimized_metric: val/miou",
        "name: tju_dpcss_m0_official_semantic",
    )


def verify_run_script() -> None:
    require_contains(
        "scripts/41_run_tju_dpcss_m0_official_ezsp.sh",
        "partition_smoke)",
        "partition_train)",
        "semantic_smoke)",
        "semantic_train)",
        "experiment=partition/tju_dpcss_m0_official_ezsp",
        "experiment=semantic/tju_dpcss_m0_official_ezsp",
        "tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0",
    )


def main() -> int:
    try:
        verify_label_mapping()
        verify_dataset_reader()
        verify_configs()
        verify_run_script()
    except Exception as exc:
        print(f"M0 static verification failed: {exc}", file=sys.stderr)
        return 1

    print("M0 static verification passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
