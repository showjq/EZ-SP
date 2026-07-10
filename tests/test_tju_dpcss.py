import numpy as np
import laspy
import pytest
import torch
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from src.datasets.tju_dpcss import (
    LABEL_MODE_STAGE1_COARSE,
    TJUDPCSS,
    _decode_tju_hierarchical_labels,
    read_tju_dpcss_cloud,
)
from src.datasets.tju_dpcss_config import (
    CRITICAL_CLASS_IDS,
    SCENES,
    STAGE1_COARSE_NUM_CLASSES,
    TAIL_CLASS_IDS,
    map_tju_labels_to_stage1_coarse,
)
from src.data import Data, NAG
from src.data.cluster import Cluster


def test_decode_tju_extra_bytes_layout():
    extra_bytes = np.asarray(
        [[14, 17, 0, 0, 0], [1, 0, 0, 0, 0]],
        dtype=np.uint8,
    )

    tju_label, global_id = _decode_tju_hierarchical_labels(extra_bytes)

    assert tju_label.tolist() == [14, 1]
    assert global_id.tolist() == [17, 0]


def test_read_tju_dpcss_cloud_decodes_features_and_labels(tmp_path):
    path = tmp_path / "tiny_tju.las"
    header = laspy.LasHeader(point_format=3, version="1.2")
    las = laspy.LasData(header)
    las.x = np.asarray([10.0, 11.0])
    las.y = np.asarray([20.0, 21.0])
    las.z = np.asarray([30.0, 31.0])
    las.red = np.asarray([0, 65280], dtype=np.uint16)
    las.green = np.asarray([32640, 65280], dtype=np.uint16)
    las.blue = np.asarray([65280, 0], dtype=np.uint16)
    las.intensity = np.asarray([0, 65025], dtype=np.uint16)
    las.add_extra_dim(laspy.ExtraBytesParams(name="label", type=np.uint8))
    las.add_extra_dim(laspy.ExtraBytesParams(name="id", type=np.uint8))
    las.add_extra_dim(laspy.ExtraBytesParams(name="ExtraBytes", type="5u1"))
    las.label = np.asarray([13, 17], dtype=np.uint8)
    las.id = np.asarray([1, 0], dtype=np.uint8)
    las.ExtraBytes = np.asarray(
        [[14, 17, 0, 0, 0], [1, 0, 0, 0, 0]],
        dtype=np.uint8,
    )
    las.write(path)

    data = read_tju_dpcss_cloud(path)

    assert data.num_points == 2
    assert torch.allclose(data.pos[0], torch.zeros(3))
    assert torch.allclose(data.pos[1], torch.ones(3))
    assert torch.allclose(data.rgb[0], torch.tensor([0.0, 0.5, 1.0]))
    assert torch.allclose(data.intensity.flatten(), torch.tensor([0.0, 1.0]))
    assert data.y.tolist() == [14, 1]
    assert data.obj.y.tolist() == [14, 1]


def test_stage1_coarse_mapping_ignores_non_coarse_tju_labels():
    labels = np.asarray([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16], dtype=np.uint8)

    mapped = map_tju_labels_to_stage1_coarse(labels)

    assert STAGE1_COARSE_NUM_CLASSES == 8
    assert mapped.tolist() == [8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8]


def test_full16_ignore0_mapping_ignores_zero_and_shifts_valid_labels():
    from src.datasets import tju_dpcss_config as cfg

    assert hasattr(cfg, "map_tju_labels_to_full16_ignore0")

    labels = np.asarray([0, 1, 2, 10, 16], dtype=np.uint8)

    mapped = cfg.map_tju_labels_to_full16_ignore0(labels)

    assert cfg.FULL16_IGNORE0_NUM_CLASSES == 16
    assert mapped.tolist() == [16, 0, 1, 9, 15]
    assert cfg.FULL16_IGNORE0_TAIL_CLASS_IDS == [9, 10, 11, 12, 13]
    assert cfg.FULL16_IGNORE0_CRITICAL_CLASS_IDS == [2, 3, 6, 9, 10, 11, 12, 13, 15]
    assert cfg.FULL16_IGNORE0_BOUNDARY_CLASS_IDS == [2, 3, 4, 15]


def test_read_tju_dpcss_cloud_full16_ignore0_ignores_zero_and_shifts_valid_labels(tmp_path):
    path = tmp_path / "tiny_tju_full16.las"
    header = laspy.LasHeader(point_format=3, version="1.2")
    las = laspy.LasData(header)
    las.x = np.asarray([0.0, 1.0, 2.0])
    las.y = np.asarray([0.0, 1.0, 2.0])
    las.z = np.asarray([0.0, 1.0, 2.0])
    las.red = np.asarray([0, 0, 0], dtype=np.uint16)
    las.green = np.asarray([0, 0, 0], dtype=np.uint16)
    las.blue = np.asarray([0, 0, 0], dtype=np.uint16)
    las.intensity = np.asarray([0, 0, 0], dtype=np.uint16)
    las.add_extra_dim(laspy.ExtraBytesParams(name="ExtraBytes", type="5u1"))
    las.ExtraBytes = np.asarray(
        [[0, 0, 0, 0, 0], [1, 1, 0, 0, 0], [16, 2, 0, 0, 0]],
        dtype=np.uint8,
    )
    las.write(path)

    data = read_tju_dpcss_cloud(path, instance=False, label_mode="full16_ignore0")

    assert data.y.tolist() == [16, 0, 15]
    assert data.obj is None


def test_tju_dataset_reader_honors_datamodule_instance_flag(monkeypatch):
    calls = {}

    def fake_read_tju_dpcss_cloud(filepath, **kwargs):
        calls["filepath"] = filepath
        calls.update(kwargs)
        return object()

    monkeypatch.setattr(
        "src.datasets.tju_dpcss.read_tju_dpcss_cloud",
        fake_read_tju_dpcss_cloud)

    dataset = object.__new__(TJUDPCSS)
    dataset._label_mode = LABEL_MODE_STAGE1_COARSE
    dataset._read_instance = False

    result = dataset.read_single_raw_cloud("dummy.las")

    assert result is not None
    assert calls["filepath"] == "dummy.las"
    assert calls["instance"] is False
    assert calls["label_mode"] == LABEL_MODE_STAGE1_COARSE


def test_tju_dpcss_uses_ezsp_stage1_split_a_and_metric_groups():
    assert SCENES == {
        "train": [
            "road1-1",
            "road1-3",
            "road1-4",
            "road1-5",
            "road2-2",
            "road3-1-1",
            "road3-2-2",
            "road3-3",
            "road3-4",
        ],
        "val": ["road2-1", "road3-1-2"],
        "test": ["road1-2", "road3-2-1"],
    }
    assert TAIL_CLASS_IDS == [10, 11, 12, 13, 14]
    assert CRITICAL_CLASS_IDS == [3, 4, 7, 10, 11, 12, 13, 14, 16]


@pytest.mark.parametrize(
    "experiment",
    [
        "partition/tju_dpcss_rgbixyz_ezsp",
        "partition/tju_dpcss_rgbixyz_ezsp_2gpu",
        "semantic/tju_dpcss_rgbixyz_ezsp",
        "semantic/tju_dpcss_rgbixyz_ezsp_2gpu",
    ],
)
def test_tju_rgbixyz_experiments_keep_pos_available_for_point_stage(experiment):
    GlobalHydra.instance().clear()
    with initialize(version_base="1.2", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )
    GlobalHydra.instance().clear()

    assert "pos" in cfg.datamodule.point_hf or "pos" in cfg.datamodule.post_cnn_point_hf
    assert cfg.model.net.store_features is True
    assert cfg.datamodule.metric_config.tail_class_ids == [10, 11, 12, 13, 14]
    assert cfg.datamodule.metric_config.critical_class_ids == [3, 4, 7, 10, 11, 12, 13, 14, 16]


def test_tju_stage1_008m_experiment_uses_coarse_label_space():
    GlobalHydra.instance().clear()
    with initialize(version_base="1.2", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=semantic/tju_dpcss_stage1_008m_ezsp"],
        )
    GlobalHydra.instance().clear()

    assert cfg.datamodule.label_mode == "stage1_coarse"
    assert cfg.datamodule.instance is False
    assert cfg.datamodule.custom_hash == "tju_dpcss_stage1_008m_coarse8_v2"
    assert cfg.datamodule.num_classes == 8
    assert cfg.datamodule.metric_config.ignore_index == 8
    assert cfg.datamodule.voxel == 0.08
    assert cfg.model.num_classes == 8
    assert "pos" in cfg.datamodule.partition_hf
    assert "intensity" in cfg.datamodule.partition_hf


@pytest.mark.parametrize(
    "experiment",
    [
        "partition/tju_dpcss_rgbixyz_ezsp",
        "partition/tju_dpcss_rgbixyz_ezsp_2gpu",
    ],
)
def test_tju_partition_experiments_use_stable_large_subgraphs(experiment):
    GlobalHydra.instance().clear()
    with initialize(version_base="1.2", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )
    GlobalHydra.instance().clear()

    assert cfg.datamodule.sample_graph_max_nodes == 50000
    if experiment.endswith("_2gpu"):
        assert cfg.trainer.devices == 2


@pytest.mark.parametrize(
    "experiment",
    [
        "partition/tju_dpcss_m0_official_ezsp",
        "semantic/tju_dpcss_m0_official_ezsp",
    ],
)
def test_tju_m0_official_experiments_align_with_kitti360_ezsp_input(experiment):
    GlobalHydra.instance().clear()
    with initialize(version_base="1.2", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )
    GlobalHydra.instance().clear()

    assert cfg.datamodule.label_mode == "full16_ignore0"
    assert cfg.datamodule.instance is False
    assert cfg.datamodule.num_classes == 16
    assert cfg.datamodule.metric_config.ignore_index == 16
    assert cfg.datamodule.pc_tiling == 2
    assert cfg.datamodule.xy_tiling is None
    assert cfg.datamodule.voxel == 0.1
    assert cfg.datamodule.sample_graph_r == 20
    assert cfg.datamodule.sample_graph_k == 4
    assert cfg.datamodule.sample_graph_cylindrical is True
    assert cfg.datamodule.partition_hf == ["rgb"]
    assert "intensity" not in cfg.datamodule.partition_hf
    assert "pos" not in cfg.datamodule.partition_hf

    if experiment.startswith("semantic/"):
        assert cfg.datamodule.custom_hash == (
            "tju_dpcss_m0_official_semantic_rgb_r20_pctile2_full16ignore0")
        assert cfg.datamodule.post_cnn_point_hf == ["elevation", "rgb"]
        assert cfg.model.num_classes == 16
    else:
        assert cfg.datamodule.custom_hash == (
            "tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0")
        assert cfg.model.net.store_features is True


@pytest.mark.parametrize(
    "experiment",
    [
        "partition/tju_dpcss_m0_plus_intensity_ezsp",
        "semantic/tju_dpcss_m0_plus_intensity_ezsp",
    ],
)
def test_tju_m0_plus_intensity_enters_shared_point_encoder(experiment):
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)

    GlobalHydra.instance().clear()
    with initialize(version_base="1.2", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )
    GlobalHydra.instance().clear()

    assert cfg.datamodule.label_mode == "full16_ignore0"
    assert cfg.datamodule.partition_hf == ["rgb", "intensity"]
    assert cfg.datamodule.point_hf == ["rgb", "intensity"]
    assert cfg.datamodule.num_hf_partition == 4
    assert cfg.model.net.point_cnn[0] == 4
    assert "pos" not in cfg.datamodule.partition_hf
    assert cfg.trainer.max_epochs == 800

    if experiment.startswith("semantic/"):
        assert cfg.datamodule.custom_hash == (
            "tju_dpcss_m0_plus_intensity_v010_semantic_rgbi_"
            "r20_pctile2_full16ignore0")
        assert cfg.datamodule.post_cnn_point_hf == ["elevation", "rgb"]
        assert cfg.datamodule.pretrained_cnn_dim[0] == 4
        assert cfg.model.train_cnn_from_scratch is False
        assert cfg.model.freeze_cnn is False
    else:
        assert cfg.datamodule.custom_hash == (
            "tju_dpcss_m0_official_rgb_r20_pctile2_full16ignore0")
        assert cfg.model.net.store_features is True


def test_nag_select_preserves_higher_sub_when_intermediate_level_is_unchanged():
    level0 = Data(
        pos=torch.arange(18, dtype=torch.float32).view(6, 3),
        super_index=torch.tensor([0, 0, 1, 1, 2, 2]),
    )
    level1 = Data(
        pos=torch.arange(9, dtype=torch.float32).view(3, 3),
        sub=Cluster(torch.tensor([0, 2, 4, 6]), torch.arange(6)),
        super_index=torch.tensor([0, 0, 0]),
    )
    level2 = Data(
        pos=torch.zeros((1, 3)),
        sub=Cluster(torch.tensor([0, 3]), torch.arange(3)),
        super_index=torch.tensor([0]),
    )
    level3 = Data(
        pos=torch.ones((1, 3)),
        sub=Cluster(torch.tensor([0, 1]), torch.arange(1)),
    )
    nag = NAG([level0, level1, level2, level3])

    selected = nag.select(1, torch.tensor([0, 1]))

    assert selected[2].sub is not None
    assert selected[2].sub.sizes.tolist() == [2]
    assert selected[3].sub is not None
    assert selected[3].sub.sizes.tolist() == [1]
