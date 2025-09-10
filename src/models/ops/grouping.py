# src/models/ops/grouping.py
import torch

def square_distance(src, dst):
    # src: (B,N,3), dst: (B,M,3)
    return torch.sum((src[:, :, None, :] - dst[:, None, :, :])**2, dim=-1)  # (B,N,M)

def ball_query(new_xyz, xyz, radius, nsample):
    B, S, _ = new_xyz.shape
    dist = square_distance(new_xyz, xyz)  # (B,S,N)
    mask = dist <= (radius * radius)
    idx = torch.argsort(torch.where(mask, dist, torch.full_like(dist, 1e10)), dim=-1)[:, :, :nsample]
    nearest = torch.argmin(dist, dim=-1, keepdim=True).expand(-1, -1, nsample)
    fill = (dist.gather(-1, idx) >= 1e9)
    idx = torch.where(fill, nearest, idx)
    return idx

def group_points(points, idx):
    """
    points: (B,N,D)  (xyz or features)
    idx:    (B,S,K)
    returns grouped: (B,S,K,D)
    """
    B = points.shape[0]
    batch = torch.arange(B, device=points.device)[:, None, None]
    return points[batch, idx, :]

def three_nn_interpolate(xyz1, xyz2, feat2):
    """
    3-NN inverse-distance interpolation.
    xyz1: (B,N1,3) target
    xyz2: (B,N2,3) source
    feat2: (B,C2,N2)
    returns: (B,C2,N1)
    """
    eps = 1e-8
    dist = square_distance(xyz1, xyz2)                      # (B,N1,N2)
    d3, i3 = torch.topk(dist, k=3, dim=-1, largest=False)   # (B,N1,3)

    w = 1.0 / (d3 + eps)                                    # (B,N1,3)
    w = w / (w.sum(dim=-1, keepdim=True) + eps)

    # Gather features of the 3-NN using advanced indexing
    B, C, N2 = feat2.shape
    feat2_t = feat2.transpose(1, 2)                         # (B,N2,C)
    batch = torch.arange(B, device=feat2.device)[:, None, None]
    gathered = feat2_t[batch, i3, :]                        # (B,N1,3,C)

    out = (w.unsqueeze(-1) * gathered).sum(dim=2)           # (B,N1,C)
    return out.transpose(1, 2).contiguous()                 # (B,C,N1)
