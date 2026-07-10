import os

import numpy as np


########################################################################
#                              Data splits                             #
########################################################################

LAS_DIR = os.environ.get("TJU_DPCSS_LAS_DIR", "Instance_label_hier")

SPLIT_A_SCENES = {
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
    "val": [
        "road2-1",
        "road3-1-2",
    ],
    "test": [
        "road1-2",
        "road3-2-1",
    ],
}

SPLIT_B_SCENES = {
    "train": [
        "road1-1",
        "road1-2",
        "road1-3",
        "road1-4",
        "road1-5",
        "road2-1",
        "road2-2",
        "road3-1-1",
        "road3-1-2",
    ],
    "val": [
        "road3-2-1",
        "road3-2-2",
    ],
    "test": [
        "road3-3",
        "road3-4",
    ],
}

# Split-A is the main EZ-SP stage-1 split from
# TJU-DPCSS_EZ-SP数据集划分与Tile预处理方案(1).md.
SCENES = SPLIT_A_SCENES


########################################################################
#                                Labels                                #
########################################################################

TJU_DPCSS_NUM_CLASSES = 17

CLASS_NAMES = [
    "background",
    "road",
    "sidewalk",
    "road_marking",
    "curb",
    "fence",
    "building",
    "pole",
    "tree",
    "non_map_object",
    "manhole",
    "electric_box",
    "seat",
    "traffic_cone",
    "bollard",
    "power_line",
    "road_divider",
    "void",
]

CLASS_COLORS = np.asarray([
    [0, 0, 0],
    [128, 64, 128],
    [244, 35, 232],
    [250, 170, 30],
    [220, 20, 60],
    [190, 153, 153],
    [70, 70, 70],
    [153, 153, 153],
    [107, 142, 35],
    [0, 0, 142],
    [102, 102, 156],
    [0, 80, 100],
    [220, 220, 0],
    [255, 0, 0],
    [119, 11, 32],
    [250, 170, 160],
    [230, 150, 140],
    [255, 255, 255],
])

FULL16_IGNORE0_NUM_CLASSES = 16
FULL16_IGNORE0_CLASS_NAMES = CLASS_NAMES[1:17] + ["ignored"]
FULL16_IGNORE0_CLASS_COLORS = CLASS_COLORS[1:17]


def map_tju_labels_to_full16_ignore0(
        tju_label,
        ignore_label=FULL16_IGNORE0_NUM_CLASSES):
    """Map raw TJU labels 1-16 to 0-15 and label 0 to ignore."""
    labels = np.asarray(tju_label)
    mapped = np.full(labels.shape, ignore_label, dtype=np.int64)
    valid = (labels >= 1) & (labels <= FULL16_IGNORE0_NUM_CLASSES)
    mapped[valid] = labels[valid].astype(np.int64) - 1
    return mapped

# Stage-1 of the two-resolution experiment trains a coarse semantic
# model on the eight map-relevant classes 1-8. Labels outside this set
# are mapped to the dataset void label.
STAGE1_COARSE_TJU_LABEL_IDS = list(range(1, 9))
STAGE1_COARSE_NUM_CLASSES = len(STAGE1_COARSE_TJU_LABEL_IDS)
STAGE1_COARSE_CLASS_NAMES = CLASS_NAMES[1:9] + ["void"]
STAGE1_COARSE_CLASS_COLORS = np.concatenate(
    [CLASS_COLORS[1:9], CLASS_COLORS[-1:]], axis=0)
STAGE1_COARSE_LABEL_MAP = {
    raw_label: coarse_label
    for coarse_label, raw_label in enumerate(STAGE1_COARSE_TJU_LABEL_IDS)
}
STAGE1_COARSE_STUFF_CLASSES = [0, 1, 3, 4, 5]
STAGE1_COARSE_CRITICAL_CLASS_IDS = [0, 1, 2, 3, 4, 6, 7]


def map_tju_labels_to_stage1_coarse(
        tju_label,
        void_label=STAGE1_COARSE_NUM_CLASSES):
    """Map raw TJU labels to the Stage-1 coarse 8-class label space."""
    labels = np.asarray(tju_label)
    mapped = np.full(labels.shape, void_label, dtype=np.int64)
    for raw_label, coarse_label in STAGE1_COARSE_LABEL_MAP.items():
        mapped[labels == raw_label] = coarse_label
    return mapped


# Classes with valid instance ids in the TJU-DPCSS hierarchy report:
# 3, 7, 8, 10, 11, 12, 13, 14.
THING_CLASSES = [3, 7, 8, 10, 11, 12, 13, 14]
STUFF_CLASSES = [
    i for i in range(TJU_DPCSS_NUM_CLASSES) if i not in THING_CLASSES
]

# Evaluation subsets from TJU-DPCSS_EZ-SP数据集划分与Tile预处理方案(1).md.
TAIL_CLASS_IDS = [10, 11, 12, 13, 14]
CRITICAL_CLASS_IDS = [3, 4, 7, 10, 11, 12, 13, 14, 16]
BOUNDARY_CLASS_IDS = [3, 4, 5, 16]
PASSABILITY_CLASS_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 16]
FULL16_IGNORE0_THING_CLASSES = [raw_label - 1 for raw_label in THING_CLASSES]
FULL16_IGNORE0_STUFF_CLASSES = [
    i for i in range(FULL16_IGNORE0_NUM_CLASSES)
    if i not in FULL16_IGNORE0_THING_CLASSES
]
FULL16_IGNORE0_TAIL_CLASS_IDS = [raw_label - 1 for raw_label in TAIL_CLASS_IDS]
FULL16_IGNORE0_CRITICAL_CLASS_IDS = [
    raw_label - 1 for raw_label in CRITICAL_CLASS_IDS
]
FULL16_IGNORE0_BOUNDARY_CLASS_IDS = [
    raw_label - 1 for raw_label in BOUNDARY_CLASS_IDS
]
FULL16_IGNORE0_PASSABILITY_CLASS_IDS = [
    raw_label - 1 for raw_label in PASSABILITY_CLASS_IDS
]
COARSE_MAPPING = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    7: 7,
    8: 8,
    9: 9,
    10: 10,
    11: 10,
    12: 10,
    13: 10,
    14: 10,
    15: 10,
    16: 10,
}
