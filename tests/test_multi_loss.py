import torch

from src.loss import LovaszLoss, MultiLoss, WeightedFocalLoss


def test_multi_loss_state_dict_handles_criteria_without_registered_weight():
    loss = MultiLoss(
        [LovaszLoss(), LovaszLoss()],
        [torch.tensor(1.0), torch.tensor(1.0)],
    )

    state = loss.state_dict()

    assert "criteria.0.weight" not in state
    assert "criteria.1.weight" not in state
    assert "weight" not in state


def test_multi_loss_state_dict_keeps_shared_registered_weight():
    weight = torch.tensor([1.0, 2.0, 3.0])
    loss = MultiLoss(
        [WeightedFocalLoss(weight=weight), WeightedFocalLoss(weight=weight)],
        [torch.tensor(1.0), torch.tensor(1.0)],
    )

    state = loss.state_dict()

    assert "criteria.0.weight" not in state
    assert "criteria.1.weight" not in state
    assert torch.equal(state["weight"], weight)
