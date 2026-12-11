"""Convert F-Clip heatmap predictions to line segment endpoints."""
import math
import torch
import torch.nn.functional as F


def non_maximum_suppression(heatmap, kernel=3):
    """Apply NMS via max-pooling on the heatmap."""
    pad = kernel // 2
    pooled = F.max_pool2d(heatmap.unsqueeze(0).unsqueeze(0), kernel, stride=1, padding=pad)
    pooled = pooled.squeeze(0).squeeze(0)
    return heatmap * (heatmap == pooled).float()


def parse_lines(lcmap, lcoff, lleng, angle, score_thr=0.1, max_lines=500, resolution=128, *, return_indices=False):
    """Parse line segments from F-Clip prediction maps.

    Args:
        lcmap: (H, W) line center probability map (after softmax[:, 1])
        lcoff: (2, H, W) sub-pixel center offset
        lleng: (H, W) normalized line length (sigmoid output)
        angle: (H, W) normalized angle (sigmoid output), maps to [0, pi)
        score_thr: minimum score to keep
        max_lines: maximum number of lines to return
        resolution: spatial resolution for length denormalization

    Returns:
        lines: (N, 2, 2) line endpoints in pixel coordinates
        scores: (N,) confidence scores
    """
    diag = math.sqrt(resolution ** 2 + resolution ** 2)

    nms_map = non_maximum_suppression(lcmap, kernel=5)


    flat = nms_map.flatten()
    n_keep = min(max_lines, (flat > score_thr).sum().item())
    if n_keep == 0:
        result = (torch.zeros(0, 2, 2, device=lcmap.device), torch.zeros(0, device=lcmap.device))
        return result + (torch.empty(0, dtype=torch.long, device=lcmap.device),) if return_indices else result

    scores, indices = flat.topk(n_keep)
    mask = scores > score_thr
    scores = scores[mask]
    indices = indices[mask]

    H, W = lcmap.shape
    yi = indices // W
    xi = indices % W

    cx = yi.float() + lcoff[0, yi, xi]
    cy = xi.float() + lcoff[1, yi, xi]

    length = lleng[yi, xi] * diag
    theta = angle[yi, xi] * math.pi

    dx = length * 0.5 * torch.cos(theta)
    dy = length * 0.5 * torch.sin(theta)

    x1 = cx - dx
    y1 = cy - dy
    x2 = cx + dx
    y2 = cy + dy

    lines = torch.stack([
        torch.stack([x1, y1], dim=-1),
        torch.stack([x2, y2], dim=-1),
    ], dim=1)

    return (lines, scores, indices) if return_indices else (lines, scores)
