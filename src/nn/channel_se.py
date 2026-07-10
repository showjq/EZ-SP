import torch
from torch import nn
from torch_scatter import scatter_mean


__all__ = ['ChannelSE1d']


class ChannelSE1d(nn.Module):
    """SENet-style channel attention for point features.

    The module pools point features per graph when a batch/norm index is
    provided, then gates each channel before the sparse CNN input.
    """

    def __init__(self, channels, reduction=4, min_hidden=4):
        super().__init__()
        hidden = max(min_hidden, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x, batch=None):
        if batch is None:
            gate = self.fc(x.mean(dim=0, keepdim=True))
        else:
            batch = batch.view(-1).long()
            pooled = scatter_mean(x, batch, dim=0)
            gate = self.fc(pooled).index_select(0, batch)
        return x * gate

