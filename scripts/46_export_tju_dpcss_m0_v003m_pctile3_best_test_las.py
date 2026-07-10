#!/usr/bin/env python3
"""Export full-scene TJU-DPCSS M0 best predictions to LAS.

This script is meant to be run from the EZ-SP/superpoint_transformer
repository on the 4090 workspace. It loads the latest M0 official EZ-SP
semantic checkpoint, predicts the two Split-A test scenes tile by tile, maps
tile-local full-resolution predictions back to each original scene, and writes
one LAS file per scene with prediction extra dimensions.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import hydra
import laspy
import numpy as np
import pyrootutils
import torch


ROOT = str(pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "README.md"],
    pythonpath=True,
    dotenv=True))

from src.datasets.tju_dpcss_config import (  # noqa: E402
    FULL16_IGNORE0_CLASS_COLORS,
    FULL16_IGNORE0_CLASS_NAMES,
)
from src.datasets.tju_dpcss import read_tju_dpcss_cloud  # noqa: E402
from src.transforms import SampleRecursiveMainXYAxisTiling  # noqa: E402
from src.utils import init_config  # noqa: E402


DEFAULT_EXPERIMENT = "semantic/tju_dpcss_m0_official_ezsp"
DEFAULT_SEMANTIC_CKPT = os.path.join(
    ROOT, "ckpt", "tju_dpcss_m0_official_semantic.ckpt")
DEFAULT_PARTITION_CKPT = os.path.join(
    ROOT, "ckpt", "tju_dpcss_m0_official_partition.ckpt")
DEFAULT_OUTPUT_DIR = os.path.join(
    ROOT, "outputs", "m0_official_best_full_scene_las_20260709")

PRED_TRAIN_FIELD = "m0_pred_train_id"
PRED_TJU_FIELD = "m0_pred_tju_label"
PRED_RED_FIELD = "m0_pred_red"
PRED_GREEN_FIELD = "m0_pred_green"
PRED_BLUE_FIELD = "m0_pred_blue"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full-scene TJU-DPCSS M0 best inference and export LAS.")
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--semantic-ckpt", default=DEFAULT_SEMANTIC_CKPT)
    parser.add_argument("--partition-ckpt", default=DEFAULT_PARTITION_CKPT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--prediction-namespace",
        default="m0",
        help="Prefix for LAS prediction extra dimensions (default: m0).")
    parser.add_argument(
        "--output-suffix",
        default="m0_best_pred",
        help="Scene filename suffix before .las (default: m0_best_pred).")
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=None,
        help="Optional subset of Split-A test scene ids to export.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing LAS outputs.")
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        help="Additional Hydra override. Can be passed multiple times.")
    return parser.parse_args()


def set_prediction_namespace(namespace: str) -> None:
    if not namespace or not namespace.replace("_", "").isalnum():
        raise ValueError(
            "prediction namespace must contain only letters, numbers, and underscores")

    global PRED_TRAIN_FIELD, PRED_TJU_FIELD
    global PRED_RED_FIELD, PRED_GREEN_FIELD, PRED_BLUE_FIELD
    PRED_TRAIN_FIELD = f"{namespace}_pred_train_id"
    PRED_TJU_FIELD = f"{namespace}_pred_tju_label"
    PRED_RED_FIELD = f"{namespace}_pred_red"
    PRED_GREEN_FIELD = f"{namespace}_pred_green"
    PRED_BLUE_FIELD = f"{namespace}_pred_blue"


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_paths(args: argparse.Namespace) -> None:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    for path in (args.semantic_ckpt, args.partition_ckpt):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)


def build_config(args: argparse.Namespace):
    overrides = [
        f"experiment={args.experiment}",
        f"ckpt_path={args.semantic_ckpt}",
        f"datamodule.pretrained_cnn_ckpt_path={args.partition_ckpt}",
        "datamodule.load_full_res_idx=False",
        "datamodule.prepare_only_test=True",
        "datamodule.dataloader.batch_size=1",
        "datamodule.dataloader.num_workers=0",
        "datamodule.dataloader.persistent_workers=False",
    ]
    overrides.extend(args.override)
    return init_config(overrides=overrides)


def instantiate_test_dataset(cfg):
    datamodule = hydra.utils.instantiate(cfg.datamodule)
    datamodule.setup(stage="test")
    return datamodule, datamodule.test_dataset


def load_model(cfg, ckpt_path: str, device: str):
    model = hydra.utils.instantiate(cfg.model)
    model = model._load_from_checkpoint(ckpt_path)
    model = model.eval().to(device)
    return model


def group_processed_paths(dataset, selected_scenes: Iterable[str] | None):
    selected = set(selected_scenes) if selected_scenes else None
    grouped: Dict[str, List[Tuple[int, int, str]]] = defaultdict(list)

    for idx, processed_path in enumerate(dataset.processed_paths):
        stem = Path(processed_path).stem
        tile, scene_id, _ = dataset.get_tile_from_path(stem)
        tile_x, steps = tile
        if selected is not None and scene_id not in selected:
            continue
        grouped[scene_id].append((idx, tile_x, processed_path))

    for scene_id in grouped:
        grouped[scene_id].sort(key=lambda x: x[1])

    return dict(sorted(grouped.items()))


def read_scene_with_orig_idx(dataset, raw_las_path: str):
    data = read_tju_dpcss_cloud(
        raw_las_path,
        xyz=True,
        rgb=False,
        intensity=False,
        semantic=False,
        instance=False,
        label_mode=dataset.label_mode)
    data.orig_idx = torch.arange(data.num_points, dtype=torch.long)
    return data


def _coord_hash(coords: torch.Tensor, spans: torch.Tensor) -> torch.Tensor:
    if spans.numel() != 3:
        raise ValueError(f"Expected 3D spans, received {spans}.")
    if int(spans[0]) * int(spans[1]) * int(spans[2]) >= 2 ** 62:
        raise ValueError(f"Coordinate hash span is too large: {spans.tolist()}.")
    return coords[:, 0] + coords[:, 1] * spans[0] + coords[:, 2] * spans[0] * spans[1]


def _decode_coord_hash(keys: torch.Tensor, spans: torch.Tensor) -> torch.Tensor:
    z = keys // (spans[0] * spans[1])
    rem = keys - z * spans[0] * spans[1]
    y = rem // spans[0]
    x = rem - y * spans[0]
    return torch.stack((x, y, z), dim=1)


def _nearest_cached_voxels(
        query_coords: torch.Tensor,
        cached_coords: torch.Tensor,
        chunk_size: int = 256) -> Tuple[torch.Tensor, float]:
    nearest = []
    max_sq_distance = 0.0
    cached_float = cached_coords.float()
    for chunk in query_coords.split(chunk_size):
        dist = (chunk.float().unsqueeze(1) - cached_float.unsqueeze(0)).square().sum(dim=2)
        values, indices = dist.min(dim=1)
        nearest.append(indices)
        max_sq_distance = max(max_sq_distance, float(values.max().detach().cpu()))
    return torch.cat(nearest, dim=0), max_sq_distance


def raw_points_to_cached_voxels(
        raw_data,
        tile_x: int,
        steps: int,
        cached_level0_pos: torch.Tensor,
        voxel_size: float,
        device: str) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    tile_data = SampleRecursiveMainXYAxisTiling(x=tile_x, steps=steps)(raw_data)
    raw_pos = tile_data.pos.to(device, non_blocking=False)
    scene_idx = tile_data.orig_idx.to(device, non_blocking=False).long()
    cached_pos = cached_level0_pos.to(device, non_blocking=False)

    raw_coords = torch.round(raw_pos / voxel_size).long()
    cached_coords = torch.round(cached_pos / voxel_size).long()
    coord_min = torch.minimum(
        raw_coords.min(dim=0).values,
        cached_coords.min(dim=0).values)
    raw_shift = raw_coords - coord_min
    cached_shift = cached_coords - coord_min
    spans = torch.maximum(
        raw_shift.max(dim=0).values,
        cached_shift.max(dim=0).values) + 1

    raw_key = _coord_hash(raw_shift, spans)
    cached_key = _coord_hash(cached_shift, spans)
    sorted_cached_key, sorted_cached_idx = torch.sort(cached_key)

    duplicate_cached = int((sorted_cached_key[1:] == sorted_cached_key[:-1]).sum().detach().cpu())
    if duplicate_cached:
        raise ValueError(f"Cached level-0 voxels contain {duplicate_cached} duplicate coordinates.")

    pos = torch.searchsorted(sorted_cached_key, raw_key)
    in_range = pos < sorted_cached_key.numel()
    matched = torch.zeros_like(in_range)
    matched[in_range] = sorted_cached_key[pos[in_range]] == raw_key[in_range]

    voxel_idx = torch.empty(raw_key.shape[0], dtype=torch.long, device=device)
    voxel_idx[matched] = sorted_cached_idx[pos[matched]]

    unmatched_raw_points = int((~matched).sum().detach().cpu())
    unmatched_unique_coords = 0
    nearest_max_sq_coord_distance = 0.0
    if unmatched_raw_points:
        unmatched_keys, inverse = torch.unique(raw_key[~matched], return_inverse=True)
        unmatched_unique_coords = int(unmatched_keys.numel())
        if unmatched_unique_coords > 1024:
            raise ValueError(
                f"Too many unmatched raw voxel coordinates: {unmatched_unique_coords}.")
        unmatched_coords = _decode_coord_hash(unmatched_keys, spans)
        nearest, nearest_max_sq_coord_distance = _nearest_cached_voxels(
            unmatched_coords, cached_shift)
        voxel_idx[~matched] = nearest[inverse]

    stats = {
        "raw_points": int(raw_key.numel()),
        "cached_voxels": int(cached_key.numel()),
        "raw_unique_voxels": int(torch.unique(raw_key).numel()),
        "cached_unique_voxels": int(torch.unique(cached_key).numel()),
        "unmatched_raw_points": unmatched_raw_points,
        "unmatched_unique_voxels": unmatched_unique_coords,
        "nearest_max_sq_coord_distance": nearest_max_sq_coord_distance,
    }
    return scene_idx, voxel_idx, stats


def predict_processed_tile(
        dataset,
        datamodule,
        model,
        raw_data,
        idx: int,
        tile_x: int,
        steps: int,
        voxel_size: float,
        device: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
    nag = dataset[idx]
    nag = datamodule.transfer_batch_to_device(nag, torch.device(device), 0)
    if datamodule.on_device_test_transform is not None:
        nag = datamodule.on_device_test_transform(nag)

    with torch.no_grad():
        output = model(nag)
        voxel_pred = output.semantic_pred()[nag[0].super_index]

    scene_idx, voxel_idx, mapping_stats = raw_points_to_cached_voxels(
        raw_data=raw_data,
        tile_x=tile_x,
        steps=steps,
        cached_level0_pos=nag[0].pos,
        voxel_size=voxel_size,
        device=device)
    pred = voxel_pred[voxel_idx]

    return (
        scene_idx.detach().cpu().numpy().astype(np.int64, copy=False),
        pred.detach().cpu().numpy().astype(np.uint8, copy=False),
        mapping_stats)


def prediction_colors(pred_train_id: np.ndarray) -> np.ndarray:
    colors = np.asarray(FULL16_IGNORE0_CLASS_COLORS, dtype=np.uint8)
    return colors[pred_train_id]


def add_or_set_extra_dim(las: laspy.LasData, name: str, values: np.ndarray, dtype) -> None:
    current = set(las.point_format.extra_dimension_names)
    if name not in current:
        las.add_extra_dim(laspy.ExtraBytesParams(name=name, type=np.dtype(dtype)))
    las[name] = values.astype(dtype, copy=False)


def write_prediction_las(
        raw_las_path: str,
        output_las_path: str,
        pred_train_id: np.ndarray,
        overwrite: bool) -> None:
    if os.path.exists(output_las_path) and not overwrite:
        raise FileExistsError(
            f"Output exists: {output_las_path}. Re-run with --overwrite.")

    las = laspy.read(raw_las_path)
    if len(las.points) != pred_train_id.shape[0]:
        raise ValueError(
            f"Point count mismatch for {raw_las_path}: "
            f"LAS has {len(las.points)}, predictions have {pred_train_id.shape[0]}.")

    pred_tju_label = pred_train_id.astype(np.uint8, copy=False) + np.uint8(1)
    colors = prediction_colors(pred_train_id)

    add_or_set_extra_dim(las, PRED_TRAIN_FIELD, pred_train_id, np.uint8)
    add_or_set_extra_dim(las, PRED_TJU_FIELD, pred_tju_label, np.uint8)
    add_or_set_extra_dim(las, PRED_RED_FIELD, colors[:, 0], np.uint8)
    add_or_set_extra_dim(las, PRED_GREEN_FIELD, colors[:, 1], np.uint8)
    add_or_set_extra_dim(las, PRED_BLUE_FIELD, colors[:, 2], np.uint8)

    Path(output_las_path).parent.mkdir(parents=True, exist_ok=True)
    las.write(output_las_path)


def histogram(values: np.ndarray, minlength: int) -> Dict[str, int]:
    counts = np.bincount(values.astype(np.int64), minlength=minlength)
    return {str(i): int(counts[i]) for i in range(minlength) if counts[i] > 0}


def export_scene(
        scene_id: str,
        tile_records: List[Tuple[int, int, str]],
        dataset,
        datamodule,
        model,
        voxel_size: float,
        args: argparse.Namespace) -> Dict:
    raw_las_path = dataset.processed_to_raw_path(tile_records[0][2])
    raw_header = laspy.open(raw_las_path).header
    n_points = int(raw_header.point_count)

    raw_data = read_scene_with_orig_idx(dataset, raw_las_path)
    if raw_data.num_points != n_points:
        raise ValueError(
            f"Raw Data/LAS point count mismatch for {scene_id}: "
            f"{raw_data.num_points} vs {n_points}.")

    pred_scene = np.full(n_points, 255, dtype=np.uint8)
    coverage = np.zeros(n_points, dtype=np.uint8)
    tile_summaries = []

    for idx, tile_x, processed_path in tile_records:
        stem = Path(processed_path).stem
        (parsed_tile_x, steps), parsed_scene_id, _ = dataset.get_tile_from_path(stem)
        if parsed_scene_id != scene_id or parsed_tile_x != tile_x:
            raise ValueError(f"Unexpected tile parsing result for {processed_path}")

        print(f"[{scene_id}] tile {tile_x + 1}/{2 ** steps}: {stem}", flush=True)
        orig_idx, pred_tile, mapping_stats = predict_processed_tile(
            dataset=dataset,
            datamodule=datamodule,
            model=model,
            raw_data=raw_data,
            idx=idx,
            tile_x=tile_x,
            steps=steps,
            voxel_size=voxel_size,
            device=args.device)

        if pred_tile.shape[0] != orig_idx.shape[0]:
            raise ValueError(
                f"Tile point count mismatch for {stem}: "
                f"pred={pred_tile.shape[0]}, orig_idx={orig_idx.shape[0]}.")
        if pred_tile.min(initial=0) < 0 or pred_tile.max(initial=0) > 15:
            raise ValueError(f"Predictions outside train_id 0..15 for {stem}.")

        pred_scene[orig_idx] = pred_tile
        coverage[orig_idx] += 1
        tile_summaries.append({
            "tile": stem,
            "processed_path": processed_path,
            "tile_x_zero_based": int(tile_x),
            "steps": int(steps),
            "points": int(pred_tile.shape[0]),
            "mapping_stats": mapping_stats,
            "pred_train_id_hist": histogram(pred_tile, 16),
        })

        del orig_idx, pred_tile
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    cov_min = int(coverage.min())
    cov_max = int(coverage.max())
    cov_hist = histogram(coverage, int(coverage.max()) + 1)
    missing = int((coverage == 0).sum())
    duplicated = int((coverage > 1).sum())
    unfilled = int((pred_scene == 255).sum())
    if cov_min != 1 or cov_max != 1 or missing != 0 or duplicated != 0 or unfilled != 0:
        raise ValueError(
            f"Scene coverage failed for {scene_id}: "
            f"coverage_min={cov_min}, coverage_max={cov_max}, "
            f"missing={missing}, duplicated={duplicated}, unfilled={unfilled}.")

    del raw_data, coverage
    gc.collect()

    output_las_path = os.path.join(
        args.output_dir, f"{scene_id}_{args.output_suffix}.las")
    write_prediction_las(raw_las_path, output_las_path, pred_scene, args.overwrite)

    scene_summary = {
        "scene_id": scene_id,
        "raw_las_path": raw_las_path,
        "output_las_path": output_las_path,
        "points": n_points,
        "tiles": tile_summaries,
        "coverage_min": cov_min,
        "coverage_max": cov_max,
        "coverage_hist": cov_hist,
        "pred_train_id_hist": histogram(pred_scene, 16),
        "pred_tju_label_hist": histogram(pred_scene.astype(np.uint8) + np.uint8(1), 17),
        "extra_dims": [
            PRED_TRAIN_FIELD,
            PRED_TJU_FIELD,
            PRED_RED_FIELD,
            PRED_GREEN_FIELD,
            PRED_BLUE_FIELD,
        ],
    }

    del pred_scene
    gc.collect()
    return scene_summary


def main() -> None:
    args = parse_args()
    set_prediction_namespace(args.prediction_namespace)
    ensure_paths(args)

    cfg = build_config(args)
    datamodule, dataset = instantiate_test_dataset(cfg)
    model = load_model(cfg, args.semantic_ckpt, args.device)

    grouped = group_processed_paths(dataset, args.scenes)
    if not grouped:
        raise RuntimeError("No test scenes matched the requested selection.")

    summary = {
        "experiment": args.experiment,
        "label_space": {
            "train_id": "0..15",
            "tju_label": "1..16",
            "mapping": f"{PRED_TJU_FIELD} = {PRED_TRAIN_FIELD} + 1",
            "class_names_train_id_order": list(FULL16_IGNORE0_CLASS_NAMES[:16]),
        },
        "semantic_ckpt": args.semantic_ckpt,
        "semantic_ckpt_sha256": sha256_file(args.semantic_ckpt),
        "partition_ckpt": args.partition_ckpt,
        "partition_ckpt_sha256": sha256_file(args.partition_ckpt),
        "output_dir": args.output_dir,
        "device": args.device,
        "hydra_overrides": list(args.override),
        "processed_hash": dataset.pre_transform_hash,
        "scenes": {},
    }

    for scene_id, tile_records in grouped.items():
        print(f"=== Exporting scene {scene_id} ({len(tile_records)} tiles) ===", flush=True)
        summary["scenes"][scene_id] = export_scene(
            scene_id, tile_records, dataset, datamodule, model,
            float(cfg.datamodule.voxel), args)

    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=== Done ===", flush=True)
    print(f"Summary: {summary_path}", flush=True)
    for scene_id, item in summary["scenes"].items():
        print(f"{scene_id}: {item['output_las_path']} ({item['points']} points)", flush=True)


if __name__ == "__main__":
    main()
