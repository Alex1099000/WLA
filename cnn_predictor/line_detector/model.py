"""Full floorplan line detection model with UNet backbone + F-Clip heads + losses."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import UNet
from .heads import MultitaskHeads
from .line_parsing import parse_lines
from .nms import structure_nms


class ConvBnGelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class HiResEncoder(nn.Module):
    """Encode (B, K, 512, 512) -> (B, out_ch, 256, 256)."""

    def __init__(self, in_channels, mid_channels=32, out_channels=16):
        super().__init__()
        self.conv1 = ConvBnGelu(in_channels, mid_channels, kernel_size=5)
        self.conv2 = ConvBnGelu(mid_channels, mid_channels, kernel_size=3)
        self.pool = nn.MaxPool2d(2)
        self.conv3 = ConvBnGelu(mid_channels, mid_channels, kernel_size=3)
        self.conv4 = ConvBnGelu(mid_channels, mid_channels, kernel_size=3)
        self.proj = nn.Conv2d(mid_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pool(x)
        x = self.conv3(x)
        x = self.conv4(x)
        return self.proj(x)


class LoResProjection(nn.Module):
    """Project (B, K, 256, 256) -> (B, out_ch, 256, 256)."""

    def __init__(self, in_channels, out_channels=16):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.proj(x)


def focal_loss(
    logits,
    target,
    gamma=5.0,
    pos_weight=1.0,
    neg_weight=1.0,
):
    """F-Clip focal loss for center classification.

    Args:
        logits: (B, 2, H, W) raw logits for 2-class (bg/center)
        target: (B, H, W) target in [0,1] (hard or soft/gaussian)
        gamma: focal focusing exponent
        pos_weight: weight multiplier for positive term
        neg_weight: weight multiplier for negative term
    """
    log_p = F.log_softmax(logits, dim=1)
    p = F.softmax(logits, dim=1)

    pos_loss = -pos_weight * (p[:, 0] ** gamma) * log_p[:, 1] * target
    neg_loss = -neg_weight * (p[:, 1] ** gamma) * log_p[:, 0] * (1 - target)

    npos = target.sum(dim=(1, 2)).clamp(min=1)
    loss = (pos_loss.sum(dim=(1, 2)) + neg_loss.sum(dim=(1, 2))) / npos
    return loss.mean()


def sigmoid_l1_loss(logits, target, mask, offset=0.0):
    """Sigmoid L1 loss, masked to positive pixels, normalized by npos.

    Args:
        logits: (B, H, W) raw logits
        target: (B, H, W) ground truth
        mask: (B, H, W) binary mask (1 at line centers)
        offset: shift after sigmoid (use -0.5 for lcoff)
    """
    pred = torch.sigmoid(logits) + offset
    loss = torch.abs(pred - target)
    masked_loss = (loss * mask).sum(dim=(1, 2))
    npos = mask.sum(dim=(1, 2)).clamp(min=1)
    return (masked_loss / npos).mean()


def angle_l1_loss(logits, target, mask):
    """Sigmoid L1 loss with circular wrapping for angle prediction.

    Angles are normalized to [0, 1) representing [0, pi). This loss handles
    the wrapping: an angle near 0 and near pi are close, so we take
    min(|err|, 1 - |err|).

    Args:
        logits: (B, H, W) raw logits
        target: (B, H, W) ground truth in [0, 1)
        mask: (B, H, W) binary mask (1 at line centers)
    """
    pred = torch.sigmoid(logits)
    err = (pred - target).abs()
    loss = torch.min(err, 1.0 - err)
    masked_loss = (loss * mask).sum(dim=(1, 2))
    npos = mask.sum(dim=(1, 2)).clamp(min=1)
    return (masked_loss / npos).mean()


def angle_from_vector(vector):
    """Decode (cos(2 theta), sin(2 theta)) to the existing [0, 1) map.

    A zero vector deterministically represents zero angle. Protect atan2's
    undefined derivative there; the direct vector loss still supplies a
    nonzero training gradient toward the target unit vector.
    """
    x, y = vector.unbind(dim=1)
    valid = x.square() + y.square() > 1e-12
    x = torch.where(valid, x, torch.ones_like(x))
    y = torch.where(valid, y, torch.zeros_like(y))
    return torch.remainder(torch.atan2(y, x) / (2 * math.pi), 1.0)


def angle_vector_loss(vector, target, mask):
    """Masked chord distance to unit doubled-angle targets.

    Dividing by 2*pi matches normalized angular L1 locally for unit vectors.
    Regressing the raw vector also constrains its magnitude without a separate
    norm penalty. Targets separated by pi have the same representation.
    """
    phase = target * (2 * math.pi)
    unit_target = torch.stack((torch.cos(phase), torch.sin(phase)), dim=1)
    loss = torch.linalg.vector_norm(vector - unit_target, dim=1) / (2 * math.pi)
    npos = mask.sum(dim=(1, 2)).clamp(min=1)
    return ((loss * mask).sum(dim=(1, 2)) / npos).mean()


def masked_l1_loss(pred, target, mask):
    """Masked L1 normalized by the number of positive pixels per batch item."""
    loss = torch.abs(pred - target) * mask
    denom = mask.sum(dim=(1, 2)).clamp(min=1)
    return (loss.sum(dim=(1, 2)) / denom).mean()


class FloorplanModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        voxel_cfg = cfg["voxel"]
        model_cfg = cfg["model"]
        self.loss_cfg = cfg["loss"]
        self.eval_cfg = cfg["eval"]

        K = voxel_cfg["K"]
        mid = model_cfg["head_mid_channels"]
        out_features = mid
        hires_cfg = model_cfg.get("hires", {})
        self._use_hires = bool(hires_cfg.get("enabled", False))
        hires_mid_channels = int(hires_cfg.get("mid_channels", 32))
        hires_out_channels = int(hires_cfg.get("out_channels", 16))
        lores_out_channels = int(hires_cfg.get("out_channels", 16))
        if self._use_hires:
            self.hires_encoder = HiResEncoder(
                in_channels=K,
                mid_channels=hires_mid_channels,
                out_channels=hires_out_channels,
            )
            self.lores_proj = LoResProjection(
                in_channels=K,
                out_channels=lores_out_channels,
            )
        else:
            self.hires_encoder = None
            self.lores_proj = None
        backbone_in_channels = hires_out_channels + lores_out_channels if self._use_hires else K

        self.backbone = UNet(
            in_channels=backbone_in_channels,
            channels=tuple(model_cfg["backbone_channels"]),
            out_channels=out_features,
            norm=model_cfg.get("norm", "batch"),
            norm_groups=int(model_cfg.get("norm_groups", 8)),
        )

        angle_representation = model_cfg.get("angle_representation", "sigmoid")
        if angle_representation not in {"sigmoid", "double_angle"}:
            raise ValueError(f"Unknown angle_representation: {angle_representation}")
        self._use_angle_vector = angle_representation == "double_angle"
        self.heads = MultitaskHeads(
            out_features, mid, angle_channels=2 if self._use_angle_vector else 1
        )
        height_cfg = model_cfg.get("height_pred", {})
        self._height_enabled = bool(height_cfg.get("enabled", False))
        self._height_n_q_feats = int(height_cfg.get("n_q_feats", 30))
        self._height_min = float(height_cfg.get("min_height", 0.05))
        self._height_max = float(height_cfg.get("max_height", 8.0))
        self._height_clamp = bool(height_cfg.get("clamp", False))
        if self._height_enabled:
            h_hidden = int(height_cfg.get("hidden_dim", 32))
            h_feat = int(height_cfg.get("feat_dim", 32))
            use_layernorm = bool(height_cfg.get("layer_norm", True))
            layers = [
                nn.Linear(self._height_n_q_feats, h_hidden),
                nn.GELU(),
                nn.Linear(h_hidden, h_hidden),
                nn.GELU(),
                nn.Linear(h_hidden, h_feat),
            ]
            if use_layernorm:
                layers.append(nn.LayerNorm(h_feat))
            self.height_mlp = nn.Sequential(*layers)
            line_feat_channels = mid * 3
            self.height_head = nn.Sequential(
                nn.Conv2d(line_feat_channels + h_feat, line_feat_channels + h_feat, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(line_feat_channels + h_feat, 1, kernel_size=3, padding=1),
            )
        else:
            self.height_mlp = None
            self.height_head = None
        self.resolution = max(voxel_cfg["H"], voxel_cfg["W"])
        self.max_room_scale = voxel_cfg["max_room_scale"]
        lcmap_cfg = self.loss_cfg.get("lcmap", {})
        self._lcmap_target_type = str(lcmap_cfg.get("target_type", "hard")).lower()
        self._lcmap_gaussian_sigma_px = float(lcmap_cfg.get("gaussian_sigma_px", 1.0))
        # Backward-compatible focal parameters:
        # - focal_alpha historically acted as gamma (focusing exponent).
        # - optional class-balance weights can be set via focal_pos_weight/focal_neg_weight.
        self._lcmap_focal_gamma = float(
            lcmap_cfg.get("focal_gamma", lcmap_cfg.get("focal_alpha", 2.5))
        )
        self._lcmap_focal_pos_weight = float(lcmap_cfg.get("focal_pos_weight", 1.0))
        self._lcmap_focal_neg_weight = float(lcmap_cfg.get("focal_neg_weight", 1.0))

    def forward(self, voxel, voxel_hires=None, height_quantiles=None):
        """Forward pass.

        Args:
            voxel: (B, H, W, K) voxelized input
            voxel_hires: optional (B, 2H, 2W, K) voxelized high-res input
            height_quantiles: optional (B, n_q_feats) scene-level z quantiles

        Returns:
            dict with raw logits and activated predictions
        """
        x_lo = voxel.permute(0, 3, 1, 2)
        if self._use_hires:
            if voxel_hires is None:
                raise ValueError("model.hires.enabled=True requires voxel_hires input")
            x_hi = voxel_hires.permute(0, 3, 1, 2)
            x_hi = self.hires_encoder(x_hi)
            x_lo = self.lores_proj(x_lo)
            x = torch.cat([x_hi, x_lo], dim=1)
        else:
            x = x_lo
        features = self.backbone(x)
        if self._height_enabled and height_quantiles is not None:
            lcmap_logits, lcoff_logits, lleng_logits, angle_logits, line_feat = self.heads(
                features, return_features=True
            )
        else:
            line_feat = None
            lcmap_logits, lcoff_logits, lleng_logits, angle_logits = self.heads(features)
        height_raw = None
        if self._height_enabled and height_quantiles is not None:
            if height_quantiles.shape[-1] != self._height_n_q_feats:
                raise ValueError(
                    f"height_quantiles has {height_quantiles.shape[-1]} values, "
                    f"expected {self._height_n_q_feats}"
                )
            z_feat = self.height_mlp(height_quantiles.to(features.dtype))
            z_feat = z_feat[:, :, None, None].expand(
                -1, -1, line_feat.shape[-2], line_feat.shape[-1]
            )
            height_raw = self.height_head(torch.cat([line_feat, z_feat], dim=1)).squeeze(1)
        target_hw = voxel.shape[1:3]
        if lcmap_logits.shape[2:] != target_hw:
            lcmap_logits = F.interpolate(
                lcmap_logits, size=target_hw, mode="bilinear", align_corners=False
            )
            lcoff_logits = F.interpolate(
                lcoff_logits, size=target_hw, mode="bilinear", align_corners=False
            )
            lleng_logits = F.interpolate(
                lleng_logits.unsqueeze(1), size=target_hw, mode="bilinear", align_corners=False
            ).squeeze(1)
            angle_logits = F.interpolate(
                angle_logits if self._use_angle_vector else angle_logits.unsqueeze(1),
                size=target_hw, mode="bilinear", align_corners=False
            )
            if not self._use_angle_vector:
                angle_logits = angle_logits.squeeze(1)
            if height_raw is not None:
                height_raw = F.interpolate(
                    height_raw.unsqueeze(1), size=target_hw, mode="bilinear", align_corners=False
                ).squeeze(1)

        angle_vector = angle_logits if self._use_angle_vector else None
        if self._use_angle_vector:
            angle = angle_from_vector(angle_vector)
            # Keep the scalar-logit API for optional legacy auxiliary losses.
            # The vector loss below supervises raw components directly.
            angle_logits = torch.logit(angle.clamp(1e-6, 1.0 - 1e-6))
        else:
            angle = torch.sigmoid(angle_logits)
        out = {
            "lcmap_logits": lcmap_logits,
            "lcoff_logits": lcoff_logits,
            "lleng_logits": lleng_logits,
            "angle_logits": angle_logits,
            "lcmap_prob": F.softmax(lcmap_logits, dim=1)[:, 1],
            "lcoff": torch.sigmoid(lcoff_logits) - 0.5,
            "lleng": torch.sigmoid(lleng_logits),
            "angle": angle,
        }
        if angle_vector is not None:
            out["angle_vector"] = angle_vector
        if height_raw is not None:
            if self._height_clamp:
                raw_min = math.log(max(self._height_min, 1e-6))
                raw_max = math.log(max(self._height_max, self._height_min + 1e-6))
                height_for_exp = height_raw.clamp(min=raw_min, max=raw_max)
            else:
                height_for_exp = height_raw
            out["height_raw"] = height_raw
            out["height"] = torch.exp(height_for_exp)
        return out

    def compute_loss(self, preds, targets):
        lcfg = self.loss_cfg
        mask = targets["lcmap"]
        lcmap_target = self._build_lcmap_target(mask)

        loss_lcmap = focal_loss(
            preds["lcmap_logits"], lcmap_target,
            gamma=self._lcmap_focal_gamma,
            pos_weight=self._lcmap_focal_pos_weight,
            neg_weight=self._lcmap_focal_neg_weight,
        ) * lcfg["lcmap"]["weight"]

        loss_lcoff = (
            sigmoid_l1_loss(preds["lcoff_logits"][:, 0], targets["lcoff"][:, 0], mask, offset=-0.5) +
            sigmoid_l1_loss(preds["lcoff_logits"][:, 1], targets["lcoff"][:, 1], mask, offset=-0.5)
        ) * lcfg["lcoff"]["weight"]

        loss_lleng = sigmoid_l1_loss(
            preds["lleng_logits"], targets["lleng"], mask,
        ) * lcfg["lleng"]["weight"]

        if self._use_angle_vector:
            loss_angle = angle_vector_loss(preds["angle_vector"], targets["angle"], mask)
        else:
            loss_angle = angle_l1_loss(preds["angle_logits"], targets["angle"], mask)
        loss_angle = loss_angle * lcfg["angle"]["weight"]

        if self._height_enabled and "height" in preds and "height_target" in targets:
            height_cfg = lcfg.get("height", {})
            height_weight = float(height_cfg.get("weight", 1.0))
            loss_height = masked_l1_loss(
                preds["height"], targets["height_target"], targets["height_mask"]
            ) * height_weight
        else:
            loss_height = torch.tensor(0.0, device=preds["lcmap_logits"].device)

        total = loss_lcmap + loss_lcoff + loss_lleng + loss_angle + loss_height
        losses = {
            "total": total,
            "lcmap": loss_lcmap,
            "lcoff": loss_lcoff,
            "lleng": loss_lleng,
            "angle": loss_angle,
            "height": loss_height,
        }
        return losses

    def _build_lcmap_target(self, lcmap_hard):
        """Build configurable lcmap target map (hard or gaussian-smoothed)."""
        if self._lcmap_target_type == "hard":
            return lcmap_hard
        if self._lcmap_target_type != "gaussian":
            raise ValueError(
                f"Unknown lcmap target_type='{self._lcmap_target_type}', expected hard|gaussian"
            )

        sigma = max(float(self._lcmap_gaussian_sigma_px), 1e-6)
        radius = max(1, int(math.ceil(3.0 * sigma)))
        size = 2 * radius + 1
        device = lcmap_hard.device
        dtype = lcmap_hard.dtype

        yy, xx = torch.meshgrid(
            torch.arange(-radius, radius + 1, device=device, dtype=dtype),
            torch.arange(-radius, radius + 1, device=device, dtype=dtype),
            indexing="ij",
        )
        kernel = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
        kernel = kernel / kernel.max().clamp_min(1e-12)  # center = 1
        kernel = kernel.view(1, 1, size, size)

        x = lcmap_hard.unsqueeze(1).float()
        smooth = F.conv2d(x, kernel.float(), padding=radius)
        return smooth.squeeze(1).clamp_(0.0, 1.0).to(dtype=lcmap_hard.dtype)

    def pixel_to_world(self, lines_pixel):
        """Convert (N, 2, 2) line endpoints from pixel coords to world coords (meters)."""
        return (lines_pixel / self.resolution - 0.5) * self.max_room_scale

    @torch.no_grad()
    def predict_lines(self, voxel, voxel_hires=None, score_thr=None, max_lines=None, nms_thr=None):
        """Predict lines and return endpoints in world coordinates (meters).

        Returns:
            list of (lines_world, lines_pixel, scores) per batch element.
        """
        if score_thr is None:
            score_thr = self.eval_cfg["score_threshold"]
        if max_lines is None:
            max_lines = self.eval_cfg["max_lines"]
        if nms_thr is None:
            nms_thr = self.eval_cfg["nms_threshold"]

        preds = self.forward(voxel, voxel_hires=voxel_hires)
        results = []
        B = voxel.shape[0]

        for i in range(B):
            lines_pixel, scores = parse_lines(
                preds["lcmap_prob"][i],
                preds["lcoff"][i],
                preds["lleng"][i],
                preds["angle"][i],
                score_thr=score_thr,
                max_lines=max_lines,
                resolution=self.resolution,
            )
            if len(lines_pixel) > 0:
                lines_world = self.pixel_to_world(lines_pixel)
                if nms_thr > 0:
                    lines_world, lines_pixel, scores = structure_nms(
                        lines_world, lines_pixel, scores, nms_thr
                    )
            else:
                lines_world = lines_pixel
            results.append((lines_world, lines_pixel, scores))

        return results

    @torch.no_grad()
    def predict_walls_3d(
        self, voxel, voxel_hires=None, height_quantiles=None,
        score_thr=None, max_lines=None, nms_thr=None,
    ):
        """Predict 3D wall quads using model-predicted heights.

        Returns a list of (quads_3d, lines_world, scores) per batch element.
        Quad vertex order matches TUN3D: a_floor, b_floor, a_ceil, b_ceil.
        """
        if not self._height_enabled:
            raise RuntimeError("predict_walls_3d requires model.height_pred.enabled=True")
        if height_quantiles is None:
            raise ValueError("predict_walls_3d requires height_quantiles")
        if score_thr is None:
            score_thr = self.eval_cfg["score_threshold"]
        if max_lines is None:
            max_lines = self.eval_cfg["max_lines"]
        if nms_thr is None:
            nms_thr = self.eval_cfg["nms_threshold"]

        preds = self.forward(
            voxel, voxel_hires=voxel_hires, height_quantiles=height_quantiles
        )
        if "height" not in preds:
            raise RuntimeError("Height prediction was not produced by forward()")

        results = []
        B = voxel.shape[0]
        for i in range(B):
            lines_pixel, scores = parse_lines(
                preds["lcmap_prob"][i],
                preds["lcoff"][i],
                preds["lleng"][i],
                preds["angle"][i],
                score_thr=score_thr,
                max_lines=max_lines,
                resolution=self.resolution,
            )
            if len(lines_pixel) == 0:
                empty_quads = voxel.new_zeros((0, 4, 3))
                empty_lines = voxel.new_zeros((0, 2, 2))
                results.append((empty_quads, empty_lines, scores))
                continue

            centers = lines_pixel.mean(dim=1)
            ci = centers[:, 0].round().long().clamp(0, preds["height"].shape[1] - 1)
            cj = centers[:, 1].round().long().clamp(0, preds["height"].shape[2] - 1)
            heights = preds["height"][i, ci, cj]
            lines_world = self.pixel_to_world(lines_pixel)
            if nms_thr > 0:
                lines_world, lines_pixel, scores = structure_nms(
                    lines_world, lines_pixel, scores, nms_thr
                )
                centers = lines_pixel.mean(dim=1)
                ci = centers[:, 0].round().long().clamp(0, preds["height"].shape[1] - 1)
                cj = centers[:, 1].round().long().clamp(0, preds["height"].shape[2] - 1)
                heights = preds["height"][i, ci, cj]

            quads = lines_world.new_zeros((lines_world.shape[0], 4, 3))
            quads[:, 0, :2] = lines_world[:, 0]
            quads[:, 1, :2] = lines_world[:, 1]
            quads[:, 2, :2] = lines_world[:, 0]
            quads[:, 3, :2] = lines_world[:, 1]
            quads[:, 2, 2] = heights
            quads[:, 3, 2] = heights
            results.append((quads, lines_world, scores))
        return results

