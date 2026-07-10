import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np

from src.datasets.tju_dpcss_config import (
    CLASS_NAMES,
    COARSE_MAPPING,
    CRITICAL_CLASS_IDS,
    TAIL_CLASS_IDS,
    TJU_DPCSS_NUM_CLASSES,
)


__all__ = [
    "TJU_DPCSS_METRIC_CONFIG",
    "evaluate_tju_dpcss_arrays",
    "semantic_metrics",
]


TJU_DPCSS_METRIC_CONFIG = {
    "num_classes": TJU_DPCSS_NUM_CLASSES,
    "ignore_index": TJU_DPCSS_NUM_CLASSES,
    "class_names": CLASS_NAMES[:TJU_DPCSS_NUM_CLASSES],
    "tail_class_ids": TAIL_CLASS_IDS,
    "critical_class_ids": CRITICAL_CLASS_IDS,
    "coarse_mapping": COARSE_MAPPING,
    "small_object_threshold": 1000,
    "small_object_buffer": None,
    "boundary_delta": 0.20,
    "bf_tolerance": 0.20,
    "distance_unit": "meter",
    "average_policy": "present_class",
    "tail_average_policy": "present_class",
    "eval_point_source": "raw",
}


def _as_1d_int(values: np.ndarray) -> np.ndarray:
    return np.asarray(values).reshape(-1).astype(np.int64, copy=False)


def _json_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return value


def _named_values(values: np.ndarray, class_names: Iterable[str]) -> Dict[str, Optional[float]]:
    return {
        str(name): _json_float(value)
        for name, value in zip(class_names, np.asarray(values).reshape(-1))
    }


def semantic_metrics(
        gt: np.ndarray,
        pred: np.ndarray,
        num_classes: int,
        ignore_index: int,
        present_only: bool = True,
) -> Dict[str, np.ndarray]:
    """Compute point-wise semantic metrics in the workspace standard.

    Metrics are returned in [0, 1]. The valid mask follows
    EVALUATION_METRICS_GUIDE.md: gt != ignore_index and 0 <= gt < num_classes.
    Invalid predictions count as false negatives for their GT class but do not
    add false positives to any valid predicted class.
    """
    gt = _as_1d_int(gt)
    pred = _as_1d_int(pred)
    if gt.shape != pred.shape:
        raise ValueError(f"gt and pred must have the same shape, got {gt.shape} and {pred.shape}")

    valid = (gt != ignore_index) & (gt >= 0) & (gt < num_classes)
    gt = gt[valid]
    pred = pred[valid]

    hist = np.zeros((num_classes, num_classes), dtype=np.int64)
    valid_pred = (pred >= 0) & (pred < num_classes)
    if gt.size and valid_pred.any():
        encoded = num_classes * gt[valid_pred] + pred[valid_pred]
        hist = np.bincount(encoded, minlength=num_classes * num_classes).reshape(
            num_classes, num_classes)

    tp = np.diag(hist).astype(np.float64)
    gt_count = np.bincount(gt, minlength=num_classes).astype(np.float64)
    pred_count = np.bincount(pred[valid_pred], minlength=num_classes).astype(np.float64)
    union = gt_count + pred_count - tp

    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    recall = np.divide(tp, gt_count, out=np.zeros_like(tp), where=gt_count > 0)
    precision = np.divide(tp, pred_count, out=np.zeros_like(tp), where=pred_count > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0)

    present = union > 0
    avg_mask = present if present_only else np.ones(num_classes, dtype=bool)
    freq = np.divide(
        gt_count,
        gt_count.sum(),
        out=np.zeros_like(gt_count),
        where=gt_count.sum() > 0)

    return {
        "hist": hist,
        "per_class_iou": iou,
        "per_class_recall": recall,
        "per_class_precision": precision,
        "per_class_f1": f1,
        "per_class_present": present,
        "gt_count": gt_count,
        "pred_count": pred_count,
        "union": union,
        "miou": float(iou[avg_mask].mean()) if avg_mask.any() else 0.0,
        "macc": float(recall[gt_count > 0].mean()) if (gt_count > 0).any() else 0.0,
        "fwiou": float((freq * iou).sum()),
        "valid_points": int(gt.size),
    }


def _subset_mean(values: np.ndarray, ids: Iterable[int], present: np.ndarray) -> Optional[float]:
    selected = [int(i) for i in ids if 0 <= int(i) < values.shape[0] and present[int(i)]]
    if not selected:
        return None
    return float(np.mean(values[selected]))


def _critical_recall(stats: Mapping[str, np.ndarray], ids: Iterable[int]) -> Dict[str, Optional[float]]:
    selected = [int(i) for i in ids if 0 <= int(i) < stats["per_class_recall"].shape[0]]
    selected = [i for i in selected if stats["gt_count"][i] > 0]
    if not selected:
        return {"macro": None, "micro": None}
    recall = stats["per_class_recall"]
    tp = np.diag(stats["hist"]).astype(np.float64)
    gt_count = stats["gt_count"]
    return {
        "macro": float(recall[selected].mean()),
        "micro": float(tp[selected].sum() / gt_count[selected].sum())
        if gt_count[selected].sum() > 0 else None,
    }


def _mapped_labels(labels: np.ndarray, mapping: Mapping[int, int], invalid_value: int) -> np.ndarray:
    labels = _as_1d_int(labels)
    out = np.full(labels.shape, invalid_value, dtype=np.int64)
    for source, target in mapping.items():
        out[labels == int(source)] = int(target)
    return out


def _coarse_metrics(
        gt: np.ndarray,
        pred: np.ndarray,
        mapping: Mapping[int, int],
        ignore_index: int,
) -> Dict[str, Any]:
    if not mapping:
        return {"miou": None, "per_class_iou": None}
    coarse_num_classes = max(int(v) for v in mapping.values()) + 1
    coarse_gt = _mapped_labels(gt, mapping, invalid_value=coarse_num_classes)
    coarse_pred = _mapped_labels(pred, mapping, invalid_value=coarse_num_classes)
    stats = semantic_metrics(
        coarse_gt,
        coarse_pred,
        num_classes=coarse_num_classes,
        ignore_index=coarse_num_classes,
        present_only=True)
    return {
        "miou": float(stats["miou"]),
        "per_class_iou": {
            str(i): _json_float(v)
            for i, v in enumerate(stats["per_class_iou"])
        },
    }


def _small_object_iou(
        gt: np.ndarray,
        pred: np.ndarray,
        instance_ids: Optional[np.ndarray],
        config: Mapping[str, Any],
) -> Optional[float]:
    if instance_ids is None:
        return None
    gt = _as_1d_int(gt)
    pred = _as_1d_int(pred)
    instance_ids = _as_1d_int(instance_ids)
    if instance_ids.shape != gt.shape:
        raise ValueError("instance_ids must have the same shape as gt")

    valid = (
        (gt != int(config["ignore_index"]))
        & (gt >= 0)
        & (gt < int(config["num_classes"]))
        & (instance_ids >= 0))
    if not valid.any():
        return None

    small_mask = np.zeros(gt.shape, dtype=bool)
    threshold = int(config["small_object_threshold"])
    for instance_id in np.unique(instance_ids[valid]):
        idx = valid & (instance_ids == instance_id)
        if idx.sum() <= threshold:
            small_mask |= idx
    if not small_mask.any():
        return None

    stats = semantic_metrics(
        gt[small_mask],
        pred[small_mask],
        num_classes=int(config["num_classes"]),
        ignore_index=int(config["ignore_index"]),
        present_only=True)
    return float(stats["miou"])


def _boundary_mask(xyz: np.ndarray, labels: np.ndarray, k: int = 8) -> np.ndarray:
    from scipy.spatial import cKDTree

    xyz = np.asarray(xyz, dtype=np.float64)
    labels = _as_1d_int(labels)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] != labels.shape[0]:
        raise ValueError("xyz must have shape [N, 3] and align with labels")
    if xyz.shape[0] <= 1:
        return np.zeros(xyz.shape[0], dtype=bool)
    k = min(k + 1, xyz.shape[0])
    neighbor_idx = cKDTree(xyz).query(xyz, k=k, workers=-1)[1]
    if neighbor_idx.ndim == 1:
        neighbor_idx = neighbor_idx[:, None]
    return (labels[neighbor_idx] != labels[:, None]).any(axis=1)


def _geometry_metrics(
        gt: np.ndarray,
        pred: np.ndarray,
        xyz: Optional[np.ndarray],
        config: Mapping[str, Any],
        compute_geometry: bool,
) -> Dict[str, Optional[float]]:
    empty = {"boundary_iou": None, "bfscore": None, "assd": None}
    if xyz is None or not compute_geometry:
        return empty

    from scipy.spatial import cKDTree

    xyz = np.asarray(xyz, dtype=np.float64)
    gt = _as_1d_int(gt)
    pred = _as_1d_int(pred)
    valid = (gt != int(config["ignore_index"])) & (gt >= 0) & (gt < int(config["num_classes"]))
    if not valid.any():
        return empty
    xyz, gt, pred = xyz[valid], gt[valid], pred[valid]

    gt_boundary = _boundary_mask(xyz, gt)
    pred_boundary = _boundary_mask(xyz, pred)
    if not gt_boundary.any() or not pred_boundary.any():
        return empty

    delta = float(config["boundary_delta"])
    band = cKDTree(xyz[gt_boundary]).query(xyz, k=1, workers=-1)[0] <= delta
    boundary_iou = semantic_metrics(
        gt[band],
        pred[band],
        num_classes=int(config["num_classes"]),
        ignore_index=int(config["ignore_index"]),
        present_only=True)["miou"] if band.any() else None

    tolerance = float(config["bf_tolerance"])
    pred_to_gt = cKDTree(xyz[gt_boundary]).query(xyz[pred_boundary], k=1, workers=-1)[0]
    gt_to_pred = cKDTree(xyz[pred_boundary]).query(xyz[gt_boundary], k=1, workers=-1)[0]
    boundary_precision = float((pred_to_gt <= tolerance).mean())
    boundary_recall = float((gt_to_pred <= tolerance).mean())
    bfscore = (
        2 * boundary_precision * boundary_recall / (boundary_precision + boundary_recall)
        if boundary_precision + boundary_recall > 0 else 0.0)
    assd = float(0.5 * (pred_to_gt.mean() + gt_to_pred.mean()))

    return {
        "boundary_iou": _json_float(boundary_iou),
        "bfscore": _json_float(bfscore),
        "assd": _json_float(assd),
    }


def evaluate_tju_dpcss_arrays(
        gt: np.ndarray,
        pred: np.ndarray,
        xyz: Optional[np.ndarray] = None,
        instance_ids: Optional[np.ndarray] = None,
        config: Optional[Mapping[str, Any]] = None,
        compute_geometry: bool = False,
) -> Dict[str, Any]:
    """Evaluate TJU-DPCSS point labels using EVALUATION_METRICS_GUIDE.md."""
    metric_config = deepcopy(TJU_DPCSS_METRIC_CONFIG)
    if config:
        metric_config.update(dict(config))

    num_classes = int(metric_config["num_classes"])
    ignore_index = int(metric_config["ignore_index"])
    class_names = list(metric_config["class_names"])[:num_classes]

    stats = semantic_metrics(gt, pred, num_classes, ignore_index, present_only=True)
    critical = _critical_recall(stats, metric_config["critical_class_ids"])
    coarse = _coarse_metrics(gt, pred, metric_config["coarse_mapping"], ignore_index)
    geometry = _geometry_metrics(gt, pred, xyz, metric_config, compute_geometry)

    metrics = {
        "metric_config": metric_config,
        "3d_valid_points": stats["valid_points"],
        "3d_miou": _json_float(stats["miou"]),
        "3d_macc": _json_float(stats["macc"]),
        "3d_per_class_iou": _named_values(stats["per_class_iou"], class_names),
        "3d_precision": _named_values(stats["per_class_precision"], class_names),
        "3d_recall": _named_values(stats["per_class_recall"], class_names),
        "3d_f1": _named_values(stats["per_class_f1"], class_names),
        "3d_per_class_present": {
            str(name): bool(value)
            for name, value in zip(class_names, stats["per_class_present"])
        },
        "3d_fwiou": _json_float(stats["fwiou"]),
        "3d_tail_miou": _json_float(_subset_mean(
            stats["per_class_iou"],
            metric_config["tail_class_ids"],
            stats["per_class_present"])),
        "3d_small_object_iou": _json_float(_small_object_iou(
            gt, pred, instance_ids, metric_config)),
        "3d_critical_recall_macro": _json_float(critical["macro"]),
        "3d_critical_recall_micro": _json_float(critical["micro"]),
        "3d_boundary_iou": _json_float(geometry["boundary_iou"]),
        "3d_bfscore": _json_float(geometry["bfscore"]),
        "3d_assd": _json_float(geometry["assd"]),
        "3d_dp_node_keep_ratio": None,
        "3d_dp_compression_ratio": None,
        "3d_line_fit_rms": None,
        "3d_coarse_miou": _json_float(coarse["miou"]),
        "3d_coarse_per_class_iou": coarse["per_class_iou"],
        "3d_fine_miou": _json_float(stats["miou"]),
    }
    return metrics


def _load_npz_arrays(
        paths: Iterable[Path],
        gt_key: str,
        pred_key: str,
        xyz_key: str,
        instance_key: str,
) -> Dict[str, Optional[np.ndarray]]:
    gt_parts = []
    pred_parts = []
    xyz_parts = []
    instance_parts = []
    has_xyz = True
    has_instance = True

    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            gt_parts.append(data[gt_key])
            pred_parts.append(data[pred_key])
            if xyz_key in data:
                xyz_parts.append(data[xyz_key])
            else:
                has_xyz = False
            if instance_key in data:
                instance_parts.append(data[instance_key])
            else:
                has_instance = False

    return {
        "gt": np.concatenate([_as_1d_int(x) for x in gt_parts]),
        "pred": np.concatenate([_as_1d_int(x) for x in pred_parts]),
        "xyz": np.concatenate(xyz_parts, axis=0) if has_xyz and xyz_parts else None,
        "instance_ids": np.concatenate([_as_1d_int(x) for x in instance_parts])
        if has_instance and instance_parts else None,
    }


def _write_per_class_csv(metrics: Mapping[str, Any], path: Path) -> None:
    names = list(metrics["3d_per_class_iou"].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_name", "present", "iou", "precision", "recall", "f1"])
        writer.writeheader()
        for name in names:
            writer.writerow({
                "class_name": name,
                "present": metrics["3d_per_class_present"][name],
                "iou": metrics["3d_per_class_iou"][name],
                "precision": metrics["3d_precision"][name],
                "recall": metrics["3d_recall"][name],
                "f1": metrics["3d_f1"][name],
            })


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate TJU-DPCSS point predictions with the workspace metric standard.")
    parser.add_argument("inputs", nargs="+", type=Path, help="NPZ files containing gt/pred arrays.")
    parser.add_argument("--gt-key", default="gt")
    parser.add_argument("--pred-key", default="pred")
    parser.add_argument("--xyz-key", default="xyz")
    parser.add_argument("--instance-key", default="instance_ids")
    parser.add_argument("--output", type=Path, default=Path("tju_dpcss_metrics.json"))
    parser.add_argument("--per-class-csv", type=Path, default=None)
    parser.add_argument("--compute-geometry", action="store_true")
    args = parser.parse_args()

    arrays = _load_npz_arrays(args.inputs, args.gt_key, args.pred_key, args.xyz_key, args.instance_key)
    metrics = evaluate_tju_dpcss_arrays(
        arrays["gt"],
        arrays["pred"],
        xyz=arrays["xyz"],
        instance_ids=arrays["instance_ids"],
        compute_geometry=args.compute_geometry)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.per_class_csv is not None:
        args.per_class_csv.parent.mkdir(parents=True, exist_ok=True)
        _write_per_class_csv(metrics, args.per_class_csv)


if __name__ == "__main__":
    main()
