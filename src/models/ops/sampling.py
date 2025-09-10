# src/models/ops/sampling.py
import os, torch

USE_FAST = os.getenv("DYNFILT_FAST", "0") == "1"

def farthest_point_sample(xyz, npoint):
    """
    xyz: (B,N,3) -> indices: (B,npoint)
    """
    B, N, _ = xyz.shape
    device = xyz.device
    if USE_FAST:
        # random subset (per-batch) — much faster, good for debug
        idx = torch.stack([torch.randperm(N, device=device)[:npoint] for _ in range(B)], dim=0)
        return idx

    # original (slow but accurate)
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distances = torch.full((B, N), 1e10, device=device)
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_indices = torch.arange(B, device=device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].unsqueeze(1)
        dist = torch.sum((xyz - centroid)**2, dim=-1)
        mask = dist < distances
        distances[mask] = dist[mask]
        farthest = torch.max(distances, dim=1).indices
    return centroids
