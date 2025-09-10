# src/models/ops/sampling.py
import torch

def farthest_point_sample(xyz, npoint):
    """
    xyz: (B,N,3)
    returns indices: (B,npoint)
    """
    B, N, _ = xyz.shape
    device = xyz.device
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distances = torch.full((B, N), 1e10, device=device)
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_indices = torch.arange(B, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].unsqueeze(1)  # (B,1,3)
        dist = torch.sum((xyz - centroid)**2, dim=-1)            # (B,N)
        mask = dist < distances
        distances[mask] = dist[mask]
        farthest = torch.max(distances, dim=1).indices
    return centroids
