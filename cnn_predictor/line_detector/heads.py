"""F-Clip style multi-task prediction heads for line detection."""
import torch
import torch.nn as nn


class PredictionHead(nn.Module):
    """Standard conv head with optional access to the pre-final feature."""

    def __init__(self, in_channels, mid_channels, out_channels):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.final = nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x, return_feature=False):
        feat = self.pre(x)
        out = self.final(feat)
        if return_feature:
            return out, feat
        return out


class MultitaskHeads(nn.Module):
    """F-Clip heads with an optional two-component doubled-angle output."""

    def __init__(self, in_channels, mid_channels=64, angle_channels=1):
        super().__init__()
        self.lcmap_head = PredictionHead(in_channels, mid_channels, 2)
        self.lcoff_head = PredictionHead(in_channels, mid_channels, 2)
        self.lleng_head = PredictionHead(in_channels, mid_channels, 1)
        self.angle_head = PredictionHead(in_channels, mid_channels, angle_channels)

    def forward(self, features, return_features=False):
        lcmap = self.lcmap_head(features)
        if return_features:
            lcoff, lcoff_feat = self.lcoff_head(features, return_feature=True)
            lleng, lleng_feat = self.lleng_head(features, return_feature=True)
            angle, angle_feat = self.angle_head(features, return_feature=True)
            line_feat = torch.cat([lcoff_feat, lleng_feat, angle_feat], dim=1)
            return lcmap, lcoff, lleng.squeeze(1), angle.squeeze(1), line_feat

        lcoff = self.lcoff_head(features)
        lleng = self.lleng_head(features).squeeze(1)
        angle = self.angle_head(features).squeeze(1)
        return lcmap, lcoff, lleng, angle
