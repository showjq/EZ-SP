import os
import sys
import torch
import laspy
import logging
import numpy as np
import os.path as osp
from typing import List, Tuple
from torch_geometric.nn.pool.consecutive import consecutive_cluster

from src.datasets import BaseDataset
from src.data import Data, InstanceData
from src.datasets.tju_dpcss_config import *


log = logging.getLogger(__name__)

__all__ = ["TJUDPCSS", "MiniTJUDPCSS", "read_tju_dpcss_cloud"]

LABEL_MODE_FULL = "full"
LABEL_MODE_FULL16_IGNORE0 = "full16_ignore0"
LABEL_MODE_STAGE1_COARSE = "stage1_coarse"
LABEL_MODES = {
    LABEL_MODE_FULL,
    LABEL_MODE_FULL16_IGNORE0,
    LABEL_MODE_STAGE1_COARSE,
}


def _decode_tju_hierarchical_labels(extra_bytes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Decode TJU-DPCSS packed ExtraBytes as tju_label + global_id."""
    extra_bytes = np.asarray(extra_bytes, dtype=np.uint8)
    if extra_bytes.ndim != 2 or extra_bytes.shape[1] < 5:
        raise ValueError(
            "Expected TJU-DPCSS ExtraBytes with shape [N, >=5], received "
            f"{extra_bytes.shape}")

    tju_label = extra_bytes[:, 0].astype(np.uint8, copy=False)
    global_id = np.ascontiguousarray(extra_bytes[:, 1:5]).view("<u4").reshape(-1)
    return tju_label, global_id


def _las_attr(las: laspy.LasData, name: str):
    return np.asarray(getattr(las, name)) if hasattr(las, name) else None


def _read_hierarchical_labels(las: laspy.LasData) -> Tuple[np.ndarray, np.ndarray]:
    tju_label = _las_attr(las, "tju_label")
    global_id = _las_attr(las, "global_id")
    if tju_label is not None and global_id is not None:
        return tju_label.astype(np.uint8), global_id.astype(np.uint32)

    extra_bytes = _las_attr(las, "ExtraBytes")
    if extra_bytes is None:
        raise ValueError(
            "Could not find tju_label/global_id or packed ExtraBytes in "
            "TJU-DPCSS LAS file.")
    return _decode_tju_hierarchical_labels(extra_bytes)


def _normalize_las_rgb(las: laspy.LasData) -> torch.Tensor:
    rgb = np.stack([np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)], axis=1)
    rgb = torch.from_numpy(rgb.astype(np.float32, copy=False))
    max_value = float(rgb.max()) if rgb.numel() else 0.0
    if max_value > 255:
        scale = 65535.0 if max_value > 65280 else 65280.0
    else:
        scale = 255.0
    return (rgb / scale).clamp(min=0, max=1)


def _normalize_las_intensity(las: laspy.LasData) -> torch.Tensor:
    intensity = torch.from_numpy(np.asarray(las.intensity).astype(np.float32, copy=False))
    max_value = float(intensity.max()) if intensity.numel() else 0.0
    scale = 65025.0 if max_value > 255 else 255.0
    return (intensity.view(-1, 1) / scale).clamp(min=0, max=1)


def read_tju_dpcss_cloud(
        filepath: str,
        xyz: bool = True,
        rgb: bool = True,
        intensity: bool = True,
        semantic: bool = True,
        instance: bool = True,
        label_mode: str = LABEL_MODE_FULL,
) -> Data:
    """Read a TJU-DPCSS LAS cloud into the project's Data format."""
    if label_mode not in LABEL_MODES:
        raise ValueError(
            f"Unsupported TJU-DPCSS label_mode={label_mode!r}; "
            f"expected one of {sorted(LABEL_MODES)}.")

    las = laspy.read(filepath)
    data = Data()

    if xyz:
        pos_np = np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], axis=1)
        pos = torch.from_numpy(pos_np.astype(np.float32, copy=False))
        pos_offset = pos[0].clone()
        data.pos = pos - pos_offset
        data.pos_offset = pos_offset

    if rgb:
        data.rgb = _normalize_las_rgb(las)

    if intensity:
        data.intensity = _normalize_las_intensity(las)

    tju_label = global_id = None
    if semantic or instance:
        tju_label, global_id = _read_hierarchical_labels(las)
        if label_mode == LABEL_MODE_STAGE1_COARSE:
            tju_label = map_tju_labels_to_stage1_coarse(tju_label)
        elif label_mode == LABEL_MODE_FULL16_IGNORE0:
            tju_label = map_tju_labels_to_full16_ignore0(tju_label)

    if semantic:
        data.y = torch.from_numpy(tju_label.astype(np.int64, copy=False))

    if instance:
        idx = torch.arange(data.num_points)
        y = torch.from_numpy(tju_label.astype(np.int64, copy=False))
        global_id_t = torch.from_numpy(global_id.astype(np.int64, copy=False))
        obj = y * (global_id_t.max() + 1) + global_id_t
        obj = consecutive_cluster(obj)[0]
        count = torch.ones_like(obj)
        data.obj = InstanceData(idx, obj, count, y, dense=True)

    return data


class TJUDPCSS(BaseDataset):
    """TJU-DPCSS street-scene mobile LiDAR dataset."""

    def __init__(
            self,
            *args,
            label_mode: str = LABEL_MODE_FULL,
            instance: bool = True,
            **kwargs):
        if label_mode not in LABEL_MODES:
            raise ValueError(
                f"Unsupported TJU-DPCSS label_mode={label_mode!r}; "
                f"expected one of {sorted(LABEL_MODES)}.")
        self._label_mode = label_mode
        self._read_instance = bool(instance)
        super().__init__(*args, **kwargs)

    @property
    def label_mode(self) -> str:
        return self._label_mode

    @property
    def read_instance(self) -> bool:
        return self._read_instance

    @property
    def class_names(self) -> List[str]:
        if self.label_mode == LABEL_MODE_STAGE1_COARSE:
            return STAGE1_COARSE_CLASS_NAMES
        if self.label_mode == LABEL_MODE_FULL16_IGNORE0:
            return FULL16_IGNORE0_CLASS_NAMES
        return CLASS_NAMES

    @property
    def num_classes(self) -> int:
        if self.label_mode == LABEL_MODE_STAGE1_COARSE:
            return STAGE1_COARSE_NUM_CLASSES
        if self.label_mode == LABEL_MODE_FULL16_IGNORE0:
            return FULL16_IGNORE0_NUM_CLASSES
        return TJU_DPCSS_NUM_CLASSES

    @property
    def stuff_classes(self) -> List[int]:
        if self.label_mode == LABEL_MODE_STAGE1_COARSE:
            return STAGE1_COARSE_STUFF_CLASSES
        if self.label_mode == LABEL_MODE_FULL16_IGNORE0:
            return FULL16_IGNORE0_STUFF_CLASSES
        return STUFF_CLASSES

    @property
    def class_colors(self) -> List[List[int]]:
        if self.label_mode == LABEL_MODE_STAGE1_COARSE:
            return STAGE1_COARSE_CLASS_COLORS
        if self.label_mode == LABEL_MODE_FULL16_IGNORE0:
            return FULL16_IGNORE0_CLASS_COLORS
        return CLASS_COLORS

    @property
    def all_base_cloud_ids(self) -> List[str]:
        return SCENES

    @property
    def data_subdir_name(self) -> str:
        return "TJU-DPCSS"

    @property
    def raw_dir(self) -> str:
        return self.root

    @property
    def processed_dir(self) -> str:
        return osp.join(self.root, "processed")

    @property
    def raw_file_structure(self) -> str:
        return f"""
    {osp.dirname(self.root)}/
        └── TJU-DPCSS/
            ├── Instance_label_hier/
            │   └── {{scene}}-label-hier.las
            └── TJU-DPCSS数据集统计/
                └── TJU-DPCSS_dataset_overview_and_statistics.md
            """

    def download_dataset(self) -> None:
        log.error(
            "\nTJU-DPCSS does not support automatic download. Copy the "
            f"dataset folder into '{self.root}' and re-run.\n"
            f"Expected structure:\n{self.raw_file_structure}\n")
        sys.exit(1)

    def id_to_relative_raw_path(self, id: str) -> str:
        base_id = self.id_to_base_id(id)
        return osp.join(LAS_DIR, f"{base_id}-label-hier.las")

    def processed_to_raw_path(self, processed_path: str) -> str:
        stage, hash_dir, cloud_id = osp.splitext(processed_path)[0].split(os.sep)[-3:]
        base_cloud_id = self.id_to_base_id(cloud_id)
        return osp.join(self.raw_dir, LAS_DIR, f"{base_cloud_id}-label-hier.las")

    def read_single_raw_cloud(self, raw_cloud_path: str) -> Data:
        return read_tju_dpcss_cloud(
            raw_cloud_path,
            xyz=True,
            rgb=True,
            intensity=True,
            semantic=True,
            instance=self.read_instance,
            label_mode=self.label_mode)


class MiniTJUDPCSS(TJUDPCSS):
    """A mini version of TJU-DPCSS with only a few scenes."""

    _NUM_MINI = 1

    @property
    def all_cloud_ids(self) -> List[str]:
        return {k: v[:self._NUM_MINI] for k, v in super().all_cloud_ids.items()}

    @property
    def data_subdir_name(self) -> str:
        return "TJU-DPCSS"

    def process(self) -> None:
        super().process()

    def download(self) -> None:
        super().download()
