import math

import numpy as np

from src.metrics.tju_dpcss import TJU_DPCSS_METRIC_CONFIG, evaluate_tju_dpcss_arrays


def test_tju_dpcss_metrics_follow_workspace_standard():
    gt = np.asarray([0, 1, 1, 2, 2, 2])
    pred = np.asarray([0, 1, 2, 2, 0, 2])
    config = {
        **TJU_DPCSS_METRIC_CONFIG,
        "num_classes": 3,
        "class_names": ["background", "road", "curb"],
        "tail_class_ids": [2],
        "critical_class_ids": [1, 2],
        "coarse_mapping": {0: 0, 1: 1, 2: 1},
    }

    metrics = evaluate_tju_dpcss_arrays(gt, pred, config=config)

    assert metrics["3d_miou"] == 0.5
    assert math.isclose(metrics["3d_macc"], (1.0 + 0.5 + 2 / 3) / 3)
    assert metrics["3d_per_class_iou"] == {
        "background": 0.5,
        "road": 0.5,
        "curb": 0.5,
    }
    assert math.isclose(metrics["3d_fwiou"], 0.5)
    assert metrics["3d_tail_miou"] == 0.5
    assert math.isclose(metrics["3d_critical_recall_macro"], (0.5 + 2 / 3) / 2)
    assert math.isclose(metrics["3d_critical_recall_micro"], 3 / 5)
    assert math.isclose(metrics["3d_coarse_miou"], (0.5 + 0.8) / 2)
    assert metrics["3d_boundary_iou"] is None
    assert metrics["3d_bfscore"] is None
    assert metrics["metric_config"]["distance_unit"] == "meter"
