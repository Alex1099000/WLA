"""U-Net encoder-decoder backbone for floorplan line detection."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_norm(num_channels, norm="batch", num_groups=8):
    norm = str(norm).lower()
    if norm in {"batch", "bn", "batchnorm"}:
        return nn.BatchNorm2d(num_channels)
    if norm in {"group", "gn", "groupnorm"}:
        groups = min(int(num_groups), num_channels)
        while num_channels % groups != 0 and groups > 1:
            groups -= 1
        return nn.GroupNorm(groups, num_channels)
    if norm in {"identity", "none"}:
        return nn.Identity()
    raise ValueError(f"Unknown UNet norm '{norm}'")


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm="batch", norm_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            _make_norm(out_ch, norm=norm, num_groups=norm_groups),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            _make_norm(out_ch, norm=norm, num_groups=norm_groups),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class FirstEncoderBlock(nn.Module):
    """Wider-context stem followed by the standard first encoder block."""

    def __init__(self, in_ch, out_ch, norm="batch", norm_groups=8):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 5, padding=2, bias=False),
            _make_norm(out_ch, norm=norm, num_groups=norm_groups),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 5, padding=2, bias=False),
            _make_norm(out_ch, norm=norm, num_groups=norm_groups),
            nn.ReLU(inplace=True),
        )
        self.block = ConvBlock(
            out_ch, out_ch, norm=norm, norm_groups=norm_groups
        )

    def forward(self, x):
        return self.block(self.stem(x))


class UNet(nn.Module):
    """Standard U-Net with configurable channel widths.

    Input:  (B, K, H, W)   — K z-quantile channels
    Output: (B, C_out, H, W) — feature map at original resolution
    """

    def __init__(self, in_channels, channels=(32, 64, 128, 256), out_channels=64, norm="batch", norm_groups=8):
        super().__init__()
        self.enc_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()

        prev = in_channels
        for level, ch in enumerate(channels):
            if level == 0:
                block = FirstEncoderBlock(
                    prev, ch, norm=norm, norm_groups=norm_groups
                )
            else:
                block = ConvBlock(
                    prev, ch, norm=norm, norm_groups=norm_groups
                )
            self.enc_blocks.append(block)
            self.pools.append(nn.MaxPool2d(2))
            prev = ch

        self.bottleneck = ConvBlock(channels[-1], channels[-1] * 2, norm=norm, norm_groups=norm_groups)

        self.upconvs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        prev = channels[-1] * 2
        for ch in reversed(channels):
            self.upconvs.append(nn.ConvTranspose2d(prev, ch, 2, stride=2))
            self.dec_blocks.append(ConvBlock(ch * 2, ch, norm=norm, norm_groups=norm_groups))
            prev = ch

        self.out_conv = nn.Conv2d(channels[0], out_channels, 1)

    def forward(self, x):
        enc_features = []
        for enc, pool in zip(self.enc_blocks, self.pools):
            x = enc(x)
            enc_features.append(x)
            x = pool(x)

        x = self.bottleneck(x)

        for upconv, dec, skip in zip(
            self.upconvs, self.dec_blocks, reversed(enc_features)
        ):
            x = upconv(x)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = dec(x)

        return self.out_conv(x)
