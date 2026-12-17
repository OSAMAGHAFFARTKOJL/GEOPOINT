"""A lightweight PointNet classifier (no spatial transformer networks).

The network is permutation invariant: each point is lifted independently by a shared
MLP, a symmetric max pool collapses the set into one global descriptor, and a small
head classifies it. The input channel count is 3 for raw xyz, or 9 when the local
geometric features are concatenated.
"""
import torch
import torch.nn as nn


class PointNet(nn.Module):
    def __init__(self, in_ch=3, n_classes=10, p_drop=0.3):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Conv1d(in_ch, 64, 1), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, 1), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        # x: (B, N, C) -> (B, C, N)
        x = x.transpose(1, 2)
        x = self.feat(x)
        x = torch.max(x, dim=2).values
        return self.head(x)
