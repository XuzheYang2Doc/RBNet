"""Two independent attention examples for in-memory feature tensors."""

import torch
from torch import nn


def routed_attention(query, key, value, neighbors):
    """Illustrate bi-level routing with a single head and pre-grouped tokens.

    Inputs have shape (batch, regions, tokens, channels). Returns attended
    values and the selected region indices. Projections, spatial partitioning
    and local positional encoding are outside this example.
    """
    if query.ndim != 4 or query.shape != key.shape or key.shape != value.shape:
        raise ValueError("Expected three matching four-dimensional tensors")
    batch, regions, tokens, channels = query.shape
    if min(query.shape) < 1 or not 1 <= neighbors <= regions:
        raise ValueError("Check tensor dimensions and the number of neighbors")

    region_scores = query.mean(2) @ key.mean(2).transpose(-1, -2)
    indices = region_scores.topk(neighbors, dim=-1).indices
    batches = torch.arange(batch, device=query.device)[:, None, None]

    def gather(features):
        return features[batches, indices].flatten(2, 3)

    scores = query @ gather(key).transpose(-1, -2)
    weights = (scores * channels ** -0.5).softmax(dim=-1)
    return weights @ gather(value), indices


class AdaptiveCoordinateExcitation(nn.Module):
    """Recalibrate a feature map using directional and channel information."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        if reduction < 1 or channels < reduction or channels % reduction:
            raise ValueError("Use a positive reduction that divides channels")
        width = channels // reduction
        shared = max(8, width)
        self.describe = nn.Sequential(
            nn.Conv2d(channels, shared, 1), nn.BatchNorm2d(shared), nn.Hardswish()
        )
        self.row_gate = nn.Conv2d(shared, channels, 1)
        self.column_gate = nn.Conv2d(shared, channels, 1)
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Linear(channels, width, bias=False), nn.ReLU())
            for _ in range(4)
        )
        self.merge = nn.Linear(4 * width, channels, bias=False)

    def forward(self, x):
        height, width = x.shape[-2:]
        rows = x.mean(dim=3, keepdim=True)
        columns = x.mean(dim=2, keepdim=True).transpose(2, 3)
        descriptors = self.describe(torch.cat((rows, columns), dim=2))
        rows, columns = descriptors.split((height, width), dim=2)
        vertical = self.row_gate(rows).sigmoid()
        horizontal = self.column_gate(columns.transpose(2, 3)).sigmoid()
        features = x + vertical * horizontal
        features = features + self.refine(features)
        pooled = features.mean(dim=(2, 3))
        combined = torch.cat([branch(pooled) for branch in self.branches], dim=1)
        gate = self.merge(combined).sigmoid()
        return x + features * gate[:, :, None, None]
