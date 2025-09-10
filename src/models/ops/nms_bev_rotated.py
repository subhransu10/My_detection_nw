# src/models/ops/nms_bev_rotated.py
import torch

# Try torchvision first
_TV_AVAILABLE = False
try:
    from torchvision.ops import nms_rotated as _tv_nms_rotated
    _TV_AVAILABLE = True
except Exception:
    _TV_AVAILABLE = False

if not _TV_AVAILABLE:
    # Fallback to Shapely-based rotated NMS
    import numpy as np
    from shapely.geometry import box as shp_box
    from shapely import affinity

def _rotated_rect_to_poly(cx, cy, w, l, angle_deg):
    """Return a Shapely polygon for a rotated rectangle centered at (cx,cy)."""
    # local axis-aligned rect centered at origin: x in [-w/2,w/2], y in [-l/2,l/2]
    poly = shp_box(-w/2, -l/2, w/2, l/2)
    poly = affinity.rotate(poly, angle_deg, origin=(0, 0), use_radians=False)
    poly = affinity.translate(poly, xoff=cx, yoff=cy)
    return poly

def _iou_rotated_shapely(a, b):
    inter = a.intersection(b).area
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return float(inter / max(union, 1e-12))

def bev_nms_rotated(boxes_bev: torch.Tensor, scores: torch.Tensor, iou_thr: float = 0.8):
    """
    boxes_bev: (N,5) [xc, yc, w, l, angle_deg]
    scores:    (N,)
    returns: indices to keep (on same device as inputs)
    """
    if boxes_bev.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=scores.device)

    if _TV_AVAILABLE:
        return _tv_nms_rotated(boxes_bev, scores, iou_thr)

    # Shapely fallback (CPU)
    boxes = boxes_bev.detach().cpu().numpy()
    scores_np = scores.detach().cpu().numpy()

    # Precompute polygons
    polys = [
        _rotated_rect_to_poly(float(xc), float(yc), float(w), float(l), float(a))
        for (xc, yc, w, l, a) in boxes
    ]

    order = np.argsort(-scores_np)  # descending
    keep = []
    suppressed = np.zeros(len(order), dtype=bool)

    for _i in range(len(order)):
        i = order[_i]
        if suppressed[_i]:
            continue
        keep.append(i)
        pi = polys[i]
        # Suppress overlaps
        for _j in range(_i + 1, len(order)):
            if suppressed[_j]:
                continue
            j = order[_j]
            pj = polys[j]
            iou = _iou_rotated_shapely(pi, pj)
            if iou > iou_thr:
                suppressed[_j] = True

    return torch.tensor(keep, dtype=torch.long, device=scores.device)
