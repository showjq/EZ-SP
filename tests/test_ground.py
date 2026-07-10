import pytest
import torch

from src.utils import ground


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_single_plane_model_falls_back_when_cuda_ransac_returns_none(monkeypatch):
    pos = torch.tensor(
        [
            [0.0, 0.0, 3.0],
            [1.0, 0.0, 4.0],
            [0.0, 1.0, 5.0],
        ],
        device="cuda",
    )

    monkeypatch.setattr(ground, "plane_fit", lambda **_: None)

    model = ground.single_plane_model(pos)
    elevation = model(pos)

    assert torch.isfinite(elevation).all()
    assert torch.allclose(elevation.cpu(), torch.tensor([0.0, 1.0, 2.0]))
