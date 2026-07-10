#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
from typing import Optional, Tuple

import hydra
import numpy as np
import pyrootutils
import torch
from plyfile import PlyData, PlyElement

root = str(pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "README.md"],
    pythonpath=True,
    dotenv=True))

DEFAULT_EXPERIMENT = "semantic/kitti360_ezsp"
DEFAULT_SEMANTIC_CKPT = os.path.join(root, "ckpt", "ezsp_semantic_kitti360.ckpt")
DEFAULT_PARTITION_CKPT = os.path.join(root, "ckpt", "ezsp_partition_kitti360.ckpt")

from src.data import Data
from src.transforms import NAGRemoveKeys, instantiate_transforms
from src.utils import init_config
from src.utils.color import to_float_rgb


PALETTE = np.asarray([
    [31, 119, 180],
    [255, 127, 14],
    [44, 160, 44],
    [214, 39, 40],
    [148, 103, 189],
    [140, 86, 75],
    [227, 119, 194],
    [127, 127, 127],
    [188, 189, 34],
    [23, 190, 207],
    [174, 199, 232],
    [255, 187, 120],
    [152, 223, 138],
    [255, 152, 150],
    [197, 176, 213],
    [196, 156, 148],
    [247, 182, 210],
    [199, 199, 199],
    [219, 219, 141],
    [158, 218, 229],
], dtype=np.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EZ-SP semantic inference on a single PLY file.")
    parser.add_argument(
        "--ply",
        required=True,
        help="Path to the input PLY file.")
    parser.add_argument(
        "--experiment",
        default=DEFAULT_EXPERIMENT,
        help=f"Hydra experiment config. Default: {DEFAULT_EXPERIMENT}.")
    parser.add_argument(
        "--ckpt",
        default=DEFAULT_SEMANTIC_CKPT,
        help=f"Path to the EZ-SP semantic checkpoint (*.ckpt). "
             f"Default: {DEFAULT_SEMANTIC_CKPT}.")
    parser.add_argument(
        "--partition-ckpt",
        default=DEFAULT_PARTITION_CKPT,
        help=f"Path to the EZ-SP partition checkpoint (*.ckpt). "
             f"Default: {DEFAULT_PARTITION_CKPT}.")
    parser.add_argument(
        "--output",
        default=None,
        help="Path to the output PLY. Defaults to <input>_pred.ply.")
    parser.add_argument(
        "output_positional",
        nargs="?",
        default=None,
        help="Optional positional alias for --output.")
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Inference device. EZ-SP configs expect CUDA. Default: cuda:0.")
    parser.add_argument(
        "--intensity-max",
        type=float,
        default=None,
        help="Optional clipping/normalization max for intensity. "
             "If omitted, uses the maximum value found in the PLY.")
    return parser.parse_args()


def _pick_ply_element(ply: PlyData):
    if "vertex" in ply:
        return ply["vertex"]
    if "testing" in ply:
        return ply["testing"]
    return ply.elements[0]


def _property_names(element) -> set:
    return {p.name for p in element.properties}


def _find_rgb_keys(names: set):
    if {"red", "green", "blue"}.issubset(names):
        return ("red", "green", "blue")
    if {"r", "g", "b"}.issubset(names):
        return ("r", "g", "b")
    return None


def _find_intensity_key(names: set):
    for key in ("intensity", "Intensity", "i"):
        if key in names:
            return key
    return None


def required_raw_features(cfg) -> Tuple[bool, bool]:
    needed = set()
    for key in (
        cfg.datamodule.partition_hf,
        cfg.datamodule.point_hf,
        cfg.datamodule.post_cnn_point_hf,
    ):
        needed.update(key)
    return "rgb" in needed, "intensity" in needed


def read_ply_as_data(
        ply_path: str,
        need_rgb: bool,
        need_intensity: bool,
        intensity_max: Optional[float]) -> Tuple[Data, np.ndarray, dict]:
    with open(ply_path, "rb") as f:
        ply = PlyData.read(f)

    element = _pick_ply_element(ply)
    names = _property_names(element)
    xyz_keys = ("x", "y", "z")
    if not set(xyz_keys).issubset(names):
        raise ValueError(f"PLY is missing coordinates {xyz_keys}: {ply_path}")

    pos_np = np.stack([np.asarray(element[k], dtype=np.float32) for k in xyz_keys], axis=1)
    pos = torch.from_numpy(pos_np)

    data = Data()
    data.pos_offset = pos[0].clone()
    data.pos = pos - data.pos_offset

    rgb_keys = _find_rgb_keys(names)
    if need_rgb:
        if rgb_keys is None:
            raise ValueError(
                "The selected EZ-SP experiment requires RGB, but the PLY has "
                "no red/green/blue fields.")
        rgb = np.stack([np.asarray(element[k]) for k in rgb_keys], axis=1)
        data.rgb = to_float_rgb(torch.from_numpy(rgb))

    intensity_key = _find_intensity_key(names)
    raw_intensity = None
    if need_intensity:
        if intensity_key is None:
            raise ValueError(
                "The selected EZ-SP experiment requires intensity, but the PLY "
                "has no intensity field.")
        intensity = np.asarray(element[intensity_key], dtype=np.float32)
        raw_intensity = intensity.copy()
        clip_max = intensity_max if intensity_max is not None else max(float(intensity.max()), 1.0)
        data.intensity = torch.from_numpy(np.clip(intensity, 0, clip_max) / clip_max).view(-1, 1)
    elif intensity_key is not None:
        raw_intensity = np.asarray(element[intensity_key], dtype=np.float32)

    return data, pos_np, {
        "rgb_keys": rgb_keys,
        "intensity_key": intensity_key,
        "raw_intensity": raw_intensity,
    }


def prune_nag_for_inference(nag, cfg):
    keep_level0 = set(cfg.datamodule.point_load_keys)
    keep_level0.add("sub")
    nag = NAGRemoveKeys(
        level=0,
        keys=[k for k in nag[0].keys if k not in keep_level0])(nag)

    keep_level1p = set(cfg.datamodule.segment_load_keys)
    nag = NAGRemoveKeys(
        level="1+",
        keys=[k for k in nag[1].keys if k not in keep_level1p])(nag)
    return nag


def build_inference_transforms(cfg):
    try:
        pre_transform = instantiate_transforms(cfg.datamodule.pre_transform)
    except Exception as e:
        raise RuntimeError(f"Failed to instantiate datamodule.pre_transform: {e}") from e

    try:
        on_device_test_transform = instantiate_transforms(
            cfg.datamodule.on_device_test_transform)
    except Exception as e:
        raise RuntimeError(
            f"Failed to instantiate datamodule.on_device_test_transform: {e}") from e

    return pre_transform, on_device_test_transform


def colorize_labels(labels: np.ndarray) -> np.ndarray:
    return PALETTE[labels % len(PALETTE)]


def write_prediction_ply(
        output_path: str,
        pos: np.ndarray,
        pred: np.ndarray,
        meta: dict,
        data: Data) -> None:
    colors = colorize_labels(pred)

    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("pred", "i4"),
        ("pred_red", "u1"),
        ("pred_green", "u1"),
        ("pred_blue", "u1"),
    ]

    include_rgb = meta["rgb_keys"] is not None and getattr(data, "rgb", None) is not None
    if include_rgb:
        dtype.extend([("red", "u1"), ("green", "u1"), ("blue", "u1")])

    include_intensity = meta["intensity_key"] is not None and meta["raw_intensity"] is not None
    if include_intensity:
        dtype.append(("intensity", "f4"))

    vertices = np.empty(pos.shape[0], dtype=dtype)
    vertices["x"] = pos[:, 0]
    vertices["y"] = pos[:, 1]
    vertices["z"] = pos[:, 2]
    vertices["pred"] = pred.astype(np.int32)
    vertices["pred_red"] = colors[:, 0]
    vertices["pred_green"] = colors[:, 1]
    vertices["pred_blue"] = colors[:, 2]

    if include_rgb:
        rgb = (data.rgb.cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
        vertices["red"] = rgb[:, 0]
        vertices["green"] = rgb[:, 1]
        vertices["blue"] = rgb[:, 2]

    if include_intensity:
        vertices["intensity"] = meta["raw_intensity"].astype(np.float32)

    ply = PlyData([PlyElement.describe(vertices, "vertex")], text=False)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    ply.write(output_path)


def main() -> None:
    args = parse_args()
    if args.output is not None and args.output_positional is not None:
        raise ValueError("Use either --output or the positional output path, not both.")
    if args.output is None and args.output_positional is not None:
        args.output = args.output_positional

    if "ezsp" not in args.experiment.lower():
        raise ValueError(
            f"This script is intended for EZ-SP experiments, got: {args.experiment}")

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Semantic checkpoint not found: {args.ckpt}")
    if not os.path.exists(args.partition_ckpt):
        raise FileNotFoundError(f"Partition checkpoint not found: {args.partition_ckpt}")
    if not os.path.exists(args.ply):
        raise FileNotFoundError(f"Input PLY not found: {args.ply}")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but no CUDA device is available.")

    cfg = init_config(overrides=[
        f"experiment={args.experiment}",
        f"ckpt_path={args.ckpt}",
        f"datamodule.pretrained_cnn_ckpt_path={args.partition_ckpt}",
    ])

    need_rgb, need_intensity = required_raw_features(cfg)
    data, pos_np, meta = read_ply_as_data(
        args.ply,
        need_rgb=need_rgb,
        need_intensity=need_intensity,
        intensity_max=args.intensity_max)

    pre_transform, on_device_test_transform = build_inference_transforms(cfg)
    nag = pre_transform(data)
    nag = prune_nag_for_inference(nag, cfg)
    nag = nag.to(args.device)
    nag = on_device_test_transform(nag)

    model = hydra.utils.instantiate(cfg.model)
    model = model._load_from_checkpoint(args.ckpt)
    model = model.eval().to(args.device)

    with torch.no_grad():
        output = model(nag)

    pred = output.full_res_semantic_pred(
        super_index_level0_to_level1=nag[0].super_index,
        sub_level0_to_raw=nag[0].sub).cpu().numpy()

    output_path = args.output
    if output_path is None:
        input_path = Path(args.ply)
        output_path = str(input_path.with_name(f"{input_path.stem}_pred.ply"))

    write_prediction_ply(output_path, pos_np, pred, meta, data)

    print(f"Input PLY: {args.ply}")
    print(f"Experiment: {args.experiment}")
    print(f"Semantic checkpoint: {args.ckpt}")
    print(f"Partition checkpoint: {args.partition_ckpt}")
    print(f"Predicted points: {pred.shape[0]}")
    print(f"Output PLY: {output_path}")


if __name__ == "__main__":
    main()
