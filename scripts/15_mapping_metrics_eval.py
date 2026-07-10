import csv
import json
import math
import os
import os.path as osp
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

import hydra
import numpy as np
import pyrootutils
import torch
from omegaconf import DictConfig, OmegaConf
from scipy import ndimage
from scipy.spatial import cKDTree

root = str(pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "README.md"],
    pythonpath=True,
    dotenv=True))

from src import utils  # noqa: E402

if not OmegaConf.has_resolver("eval"):
    OmegaConf.register_new_resolver("eval", eval)


CLASS_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "person",
    "car", "truck", "motorcycle", "bicycle",
]

PLANE_CLASSES = [0, 1, 2, 3, 9]
LINE_CLASSES = [5, 6, 7]
TOPOLOGY_CLASSES = [0, 1, 2, 3, 4, 8, 9]
DP_CLASSES = [0, 1, 2, 3, 4, 9]


def _to_numpy(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _sample_points(points: np.ndarray, max_points: int, seed: int) -> np.ndarray:
    if points.shape[0] <= max_points:
        return points
    rng = np.random.default_rng(seed)
    idx = rng.choice(points.shape[0], size=max_points, replace=False)
    return points[idx]


def _boundary_points(
        xy: np.ndarray,
        labels: np.ndarray,
        valid: np.ndarray,
        k: int = 8,
        max_points: int = 120000) -> np.ndarray:
    idx = np.where(valid)[0]
    if idx.size < k + 1:
        return np.empty((0, 2), dtype=np.float32)
    if idx.size > max_points:
        rng = np.random.default_rng(17)
        idx = rng.choice(idx, size=max_points, replace=False)
    pts = xy[idx].astype(np.float32, copy=False)
    lab = labels[idx]
    tree = cKDTree(pts)
    _, nbr = tree.query(pts, k=min(k + 1, pts.shape[0]), workers=-1)
    if nbr.ndim == 1:
        nbr = nbr[:, None]
    nbr = nbr[:, 1:]
    is_boundary = (lab[:, None] != lab[nbr]).any(axis=1)
    return pts[is_boundary]


def _boundary_metrics(
        pred_boundary: np.ndarray,
        gt_boundary: np.ndarray,
        tolerance: float,
        max_boundary_points: int = 60000) -> Dict[str, float]:
    if pred_boundary.shape[0] == 0 or gt_boundary.shape[0] == 0:
        return {
            "boundary_precision": 0.0,
            "boundary_recall": 0.0,
            "boundary_f1": 0.0,
            "boundary_iou": 0.0,
            "assd_m": float("nan"),
            "bfi": 0.0,
        }
    pred = _sample_points(pred_boundary, max_boundary_points, 101)
    gt = _sample_points(gt_boundary, max_boundary_points, 103)
    pred_tree = cKDTree(pred)
    gt_tree = cKDTree(gt)
    d_pred_to_gt, _ = gt_tree.query(pred, k=1, workers=-1)
    d_gt_to_pred, _ = pred_tree.query(gt, k=1, workers=-1)
    precision = float(np.mean(d_pred_to_gt <= tolerance))
    recall = float(np.mean(d_gt_to_pred <= tolerance))
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    biou = 0.0 if f1 == 0 else f1 / (2 - f1)
    assd = float((d_pred_to_gt.mean() + d_gt_to_pred.mean()) / 2)
    bfi = float(math.exp(-assd / max(tolerance, 1e-6)))
    return {
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
        "boundary_iou": biou,
        "assd_m": assd,
        "bfi": bfi,
    }


def _rasterize_labels(xy: np.ndarray, labels: np.ndarray, valid: np.ndarray, resolution: float):
    xy = xy[valid]
    labels = labels[valid]
    if xy.shape[0] == 0:
        return np.full((1, 1), -1, dtype=np.int16), np.zeros(2, dtype=np.float32)
    min_xy = xy.min(axis=0)
    ij = np.floor((xy - min_xy) / resolution).astype(np.int32)
    ij -= ij.min(axis=0)
    shape = tuple(ij.max(axis=0)[::-1] + 1)
    flat = ij[:, 1] * shape[1] + ij[:, 0]
    order = np.lexsort((labels, flat))
    flat_s = flat[order]
    lab_s = labels[order]
    uniq, start = np.unique(flat_s, return_index=True)
    out = np.full(shape[0] * shape[1], -1, dtype=np.int16)
    for u, s, e in zip(uniq, start, list(start[1:]) + [flat_s.size]):
        vals, cnt = np.unique(lab_s[s:e], return_counts=True)
        out[u] = vals[np.argmax(cnt)]
    return out.reshape(shape), min_xy


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    if mask.size == 0:
        return mask
    eroded = ndimage.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return mask & ~eroded


def _rdp(points: np.ndarray, epsilon: float) -> np.ndarray:
    if points.shape[0] <= 2:
        return points
    start = points[0]
    end = points[-1]
    line = end - start
    denom = np.linalg.norm(line)
    if denom < 1e-12:
        dist = np.linalg.norm(points - start, axis=1)
    else:
        dist = np.abs(np.cross(line, start - points) / denom)
    idx = int(np.argmax(dist))
    if dist[idx] > epsilon:
        left = _rdp(points[:idx + 1], epsilon)
        right = _rdp(points[idx:], epsilon)
        return np.vstack([left[:-1], right])
    return np.vstack([start, end])


def _polyline_distance(points: np.ndarray, polyline: np.ndarray) -> float:
    if points.shape[0] == 0 or polyline.shape[0] < 2:
        return float("nan")
    best = np.full(points.shape[0], np.inf, dtype=np.float64)
    for a, b in zip(polyline[:-1], polyline[1:]):
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < 1e-12:
            d = np.linalg.norm(points - a, axis=1)
        else:
            t = np.clip(((points - a) @ ab) / denom, 0, 1)
            proj = a + t[:, None] * ab
            d = np.linalg.norm(points - proj, axis=1)
        best = np.minimum(best, d)
    return float(best.mean())


def _ordered_boundary_points(mask: np.ndarray, resolution: float) -> List[np.ndarray]:
    labeled, n_comp = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    polylines = []
    for comp_id in range(1, n_comp + 1):
        boundary = _mask_boundary(labeled == comp_id)
        yx = np.argwhere(boundary)
        if yx.shape[0] < 20:
            continue
        xy = np.column_stack([yx[:, 1], yx[:, 0]]).astype(np.float32) * resolution
        centroid = xy.mean(axis=0)
        angle = np.arctan2(xy[:, 1] - centroid[1], xy[:, 0] - centroid[0])
        polylines.append(xy[np.argsort(angle)])
    return polylines


def _dp_metrics(
        raster: np.ndarray,
        classes: Iterable[int],
        resolution: float,
        epsilon: float) -> Dict[str, float]:
    errors = []
    compressions = []
    for cls in classes:
        mask = raster == cls
        for contour in _ordered_boundary_points(mask, resolution):
            if contour.shape[0] < 20:
                continue
            simplified = _rdp(contour, epsilon)
            if simplified.shape[0] < 2:
                continue
            errors.append(_polyline_distance(contour, simplified))
            compressions.append(float(contour.shape[0]) / float(simplified.shape[0]))
    if not errors:
        return {"dp_error_m": float("nan"), "dp_node_compression_ratio": float("nan")}
    return {
        "dp_error_m": float(np.nanmean(errors)),
        "dp_node_compression_ratio": float(np.nanmean(compressions)),
    }


def _topology_metrics(raster_pred: np.ndarray, raster_gt: np.ndarray, classes: Iterable[int]) -> Dict[str, float]:
    comp_errors = []
    hole_errors = []
    for cls in classes:
        pred = raster_pred == cls
        gt = raster_gt == cls
        if pred.sum() == 0 and gt.sum() == 0:
            continue
        _, pred_comp = ndimage.label(pred, structure=np.ones((3, 3), dtype=bool))
        _, gt_comp = ndimage.label(gt, structure=np.ones((3, 3), dtype=bool))
        comp_errors.append(abs(pred_comp - gt_comp))
        hole_errors.append(abs(_hole_ratio(pred) - _hole_ratio(gt)))
    if not comp_errors:
        return {"component_count_abs_error": float("nan"), "hole_ratio_abs_error": float("nan")}
    return {
        "component_count_abs_error": float(np.mean(comp_errors)),
        "hole_ratio_abs_error": float(np.mean(hole_errors)),
    }


def _hole_ratio(mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return 0.0
    filled = ndimage.binary_fill_holes(mask)
    holes = filled & ~mask
    return float(holes.sum() / max(mask.sum(), 1))


def _plane_rmse(points: np.ndarray) -> float:
    if points.shape[0] < 30:
        return float("nan")
    pts = _sample_points(points, 30000, 201).astype(np.float64)
    centered = pts - pts.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    return float(np.sqrt(np.mean((centered @ normal) ** 2)))


def _line_rmse(points: np.ndarray) -> float:
    if points.shape[0] < 30:
        return float("nan")
    pts = _sample_points(points, 30000, 203).astype(np.float64)
    centered = pts - pts.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    proj = np.outer(centered @ axis, axis)
    return float(np.sqrt(np.mean(np.sum((centered - proj) ** 2, axis=1))))


def _geometry_metrics(pos: np.ndarray, pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    plane_pred = []
    plane_gt = []
    line_pred = []
    line_gt = []
    for cls in PLANE_CLASSES:
        plane_pred.append(_plane_rmse(pos[pred == cls]))
        plane_gt.append(_plane_rmse(pos[target == cls]))
    for cls in LINE_CLASSES:
        line_pred.append(_line_rmse(pos[pred == cls]))
        line_gt.append(_line_rmse(pos[target == cls]))
    plane_pred = np.array(plane_pred, dtype=float)
    plane_gt = np.array(plane_gt, dtype=float)
    line_pred = np.array(line_pred, dtype=float)
    line_gt = np.array(line_gt, dtype=float)
    return {
        "plane_fit_rmse_pred_m": float(np.nanmean(plane_pred)),
        "plane_fit_rmse_gt_m": float(np.nanmean(plane_gt)),
        "plane_fit_rmse_abs_delta_m": float(np.nanmean(np.abs(plane_pred - plane_gt))),
        "line_fit_rmse_pred_m": float(np.nanmean(line_pred)),
        "line_fit_rmse_gt_m": float(np.nanmean(line_gt)),
        "line_fit_rmse_abs_delta_m": float(np.nanmean(np.abs(line_pred - line_gt))),
    }


@dataclass
class MappingMetricsAccumulator:
    run_name: str
    output_dir: str
    boundary_tolerance: float = 1.0
    raster_resolution: float = 1.0
    dp_epsilon: float = 1.0
    rows: List[Dict[str, float]] = field(default_factory=list)

    def track_batch(self, batch, batch_idx: int, output, folder: str = None) -> None:
        del folder
        pos = _to_numpy(batch[1].pos).astype(np.float32)
        pred = _to_numpy(output.semantic_pred()).astype(np.int16)
        y_hist = _to_numpy(output.semantic_target)
        target = y_hist[:, :len(CLASS_NAMES)].argmax(axis=1).astype(np.int16)
        total = y_hist.sum(axis=1)
        void = y_hist[:, len(CLASS_NAMES)] if y_hist.shape[1] > len(CLASS_NAMES) else np.zeros_like(total)
        valid = (total > 0) & ((void / np.maximum(total, 1)) <= 0.5)

        xy = pos[:, :2]
        pred_boundary = _boundary_points(xy, pred, valid)
        gt_boundary = _boundary_points(xy, target, valid)
        b = _boundary_metrics(pred_boundary, gt_boundary, self.boundary_tolerance)

        raster_pred, min_xy = _rasterize_labels(xy, pred, valid, self.raster_resolution)
        raster_gt, min_xy_gt = _rasterize_labels(xy, target, valid, self.raster_resolution)
        # The two rasters are built from the same valid positions, so origins should match.
        if raster_pred.shape != raster_gt.shape:
            h = max(raster_pred.shape[0], raster_gt.shape[0])
            w = max(raster_pred.shape[1], raster_gt.shape[1])
            rp = np.full((h, w), -1, dtype=np.int16)
            rg = np.full((h, w), -1, dtype=np.int16)
            rp[:raster_pred.shape[0], :raster_pred.shape[1]] = raster_pred
            rg[:raster_gt.shape[0], :raster_gt.shape[1]] = raster_gt
            raster_pred, raster_gt = rp, rg

        dp = _dp_metrics(raster_pred, DP_CLASSES, self.raster_resolution, self.dp_epsilon)
        topo = _topology_metrics(raster_pred, raster_gt, TOPOLOGY_CLASSES)
        geom = _geometry_metrics(pos[valid], pred[valid], target[valid])

        row = {
            "run_name": self.run_name,
            "batch_idx": batch_idx,
            "num_superpoints": int(valid.sum()),
            **b,
            **dp,
            **topo,
            **geom,
        }
        self.rows.append(row)

    def finalize(self, callback_metrics: Dict[str, object]) -> Dict[str, float]:
        os.makedirs(self.output_dir, exist_ok=True)
        batch_csv = osp.join(self.output_dir, f"{self.run_name}_mapping_metrics_batches.csv")
        with open(batch_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
            writer.writeheader()
            writer.writerows(self.rows)

        weights = np.array([r["num_superpoints"] for r in self.rows], dtype=float)
        weights = weights / weights.sum()
        summary = {"run_name": self.run_name, "num_batches": len(self.rows)}
        metric_names = [k for k in self.rows[0] if k not in ("run_name", "batch_idx", "num_superpoints")]
        for k in metric_names:
            vals = np.array([r[k] for r in self.rows], dtype=float)
            mask = np.isfinite(vals)
            summary[k] = float(np.average(vals[mask], weights=weights[mask])) if mask.any() else float("nan")

        for k, v in callback_metrics.items():
            if k.startswith("val/"):
                value = v.detach().cpu().item() if isinstance(v, torch.Tensor) else float(v)
                summary[k.replace("/", "_")] = float(value)

        summary["dp_score_0_100"] = 100.0 * (
            (summary["dp_node_compression_ratio"] / (summary["dp_node_compression_ratio"] + 1.0))
            / (1.0 + summary["dp_error_m"] / max(self.dp_epsilon, 1e-6))
        )
        summary["topology_score_0_100"] = 100.0 * math.exp(
            -summary["component_count_abs_error"] / 10.0
            -summary["hole_ratio_abs_error"] / 0.1)
        summary["geometry_score_0_100"] = 100.0 * math.exp(
            -(summary["plane_fit_rmse_abs_delta_m"] + summary["line_fit_rmse_abs_delta_m"]) / 2.0)
        summary["mapping_quality_index_0_100"] = (
            40.0 * summary["boundary_iou"]
            + 20.0 * summary["bfi"]
            + 15.0 * summary["dp_score_0_100"] / 100.0
            + 15.0 * summary["topology_score_0_100"] / 100.0
            + 10.0 * summary["geometry_score_0_100"] / 100.0
        )

        summary_json = osp.join(self.output_dir, f"{self.run_name}_mapping_metrics_summary.json")
        with open(summary_json, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary


@hydra.main(version_base="1.2", config_path=root + "/configs", config_name="eval.yaml")
def main(cfg: DictConfig) -> None:
    run_name = cfg.get("mapping_run_name", "mapping_eval")
    output_dir = cfg.get("mapping_output_dir", osp.join(root, "reports", "mapping_metrics"))
    boundary_tolerance = float(cfg.get("mapping_boundary_tolerance", 1.0))
    raster_resolution = float(cfg.get("mapping_raster_resolution", 1.0))
    dp_epsilon = float(cfg.get("mapping_dp_epsilon", 1.0))

    log = utils.get_pylogger(__name__)
    log.info("Instantiating datamodule <%s>", cfg.datamodule._target_)
    datamodule = hydra.utils.instantiate(cfg.datamodule)
    log.info("Instantiating model <%s>", cfg.model._target_)
    model = hydra.utils.instantiate(cfg.model)
    model.hparams.track_val_idx = -1
    model.hparams.track_val_every_n_epoch = 1

    accumulator = MappingMetricsAccumulator(
        run_name=run_name,
        output_dir=output_dir,
        boundary_tolerance=boundary_tolerance,
        raster_resolution=raster_resolution,
        dp_epsilon=dp_epsilon)
    model.track_batch = accumulator.track_batch

    logger = utils.instantiate_loggers(cfg.get("logger"))
    trainer = hydra.utils.instantiate(cfg.trainer, logger=logger)
    if float(".".join(torch.__version__.split(".")[:2])) >= 2.0:
        torch.set_float32_matmul_precision(cfg.float32_matmul_precision)

    log.info("Starting validation mapping metrics for %s", run_name)
    trainer.validate(model=model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)
    summary = accumulator.finalize(trainer.callback_metrics)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
