from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from src.models.semantic import SemanticSegmentationModule


class _FakeNAG:
    absolute_num_levels = 2
    num_levels = 2

    def __init__(self):
        self.levels = [
            SimpleNamespace(
                y=torch.tensor([0, 1, 1], dtype=torch.long),
                super_index=torch.tensor([0, 0, 1], dtype=torch.long)),
            SimpleNamespace(
                y=torch.zeros((2, 3), dtype=torch.long))]

    def __getitem__(self, idx):
        return self.levels[idx]


def test_sampling_loss_uses_model_net_when_net_hparams_are_ignored():
    module = SemanticSegmentationModule.__new__(SemanticSegmentationModule)
    module._hparams = OmegaConf.create({"sampling_loss": True})
    module.net = SimpleNamespace(nano=False)
    module.num_classes = 2
    module.criterion = object()

    output = module.get_target(_FakeNAG(), SimpleNamespace())

    assert output.y_hist.shape == (2, 3)
