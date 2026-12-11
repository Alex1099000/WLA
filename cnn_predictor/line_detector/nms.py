"""Structure NMS for line segments, adapted from F-Clip.

Distance computations are done in world coordinates (meters).
"""
import torch


def structure_nms(lines_world, lines_pixel, scores, threshold=0.3, *, return_indices=False):
    """Remove duplicate line detections based on endpoint distance in meters.

    Args:
        lines_world: (N, 2, 2) line endpoints in world coords (meters)
        lines_pixel: (N, 2, 2) line endpoints in pixel coords (for viz)
        scores: (N,) confidence scores
        threshold: distance threshold in meters for suppression

    Returns:
        lines_world: (M, 2, 2) filtered world lines
        lines_pixel: (M, 2, 2) filtered pixel lines
        scores: (M,) filtered scores
    """
    if len(lines_world) == 0:
        result = (lines_world, lines_pixel, scores)
        return result + (torch.empty(0, dtype=torch.long, device=scores.device),) if return_indices else result

    diff = ((lines_world[:, None, :, None] - lines_world[:, None]) ** 2).sum(-1)
    diff0 = diff[:, :, 0, 0] + diff[:, :, 1, 1]
    diff1 = diff[:, :, 0, 1] + diff[:, :, 1, 0]
    diff = torch.min(diff0, diff1)

    idx = diff <= threshold ** 2
    eye = torch.eye(len(lines_world), device=lines_world.device, dtype=torch.bool)
    idx[eye] = False

    k = lines_world.shape[0]
    hit = idx[0].clone()
    for i in range(1, max(k - 2, 1)):
        if hit[i]:
            continue
        hit[i + 1:] = hit[i + 1:] | idx[i, i + 1:]

    keep = ~hit
    result = (lines_world[keep], lines_pixel[keep], scores[keep])
    return result + (keep.nonzero(as_tuple=True)[0],) if return_indices else result


def _polygon_area(poly):
    """Signed area of a polygon represented as [(x, y), ...]."""
    if poly is None or len(poly) < 3:
        return 0.0
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def _line_intersection(p1, p2, p3, p4, eps=1e-9):
    """Intersection point of two infinite lines through p1-p2 and p3-p4."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4

    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) <= eps:
        return p2

    a = x1 * y2 - y1 * x2
    b = x3 * y4 - y3 * x4
    px = (a * (x3 - x4) - (x1 - x2) * b) / den
    py = (a * (y3 - y4) - (y1 - y2) * b) / den
    return (px, py)


def _is_inside(p, a, b, orient_sign, eps=1e-9):
    """Check if p is inside half-plane of directed edge a->b."""
    cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    return orient_sign * cross >= -eps


def _convex_clip(subject_poly, clip_poly):
    """Sutherland-Hodgman clipping of subject by convex clip polygon."""
    if subject_poly is None or clip_poly is None:
        return []
    if len(subject_poly) < 3 or len(clip_poly) < 3:
        return []

    output = list(subject_poly)
    clip_area = _polygon_area(clip_poly)
    orient_sign = 1.0 if clip_area >= 0 else -1.0

    for i in range(len(clip_poly)):
        a = clip_poly[i]
        b = clip_poly[(i + 1) % len(clip_poly)]
        input_poly = output
        output = []
        if not input_poly:
            break

        s = input_poly[-1]
        for e in input_poly:
            e_inside = _is_inside(e, a, b, orient_sign)
            s_inside = _is_inside(s, a, b, orient_sign)
            if e_inside:
                if not s_inside:
                    output.append(_line_intersection(s, e, a, b))
                output.append(e)
            elif s_inside:
                output.append(_line_intersection(s, e, a, b))
            s = e
    return output


