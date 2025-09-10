# src/data/dataset_kitti_like.py
import torch
from torch.utils.data import Dataset

class KittiLikeDummy(Dataset):
    """
    Shape-correct synthetic dataset for plumbing tests.
    Replace with real IO later: returns (points, targets)
    """
    def __init__(self, N=16000, length=16):
        self.N = N
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # points: (N,4)
        pts = torch.randn(self.N, 4)
        # simple targets
        fg = (torch.rand(self.N) > 0.7).long()                # sparse positives
        cx = pts[:,0] + torch.randn(self.N)*0.2
        cy = pts[:,1] + torch.randn(self.N)*0.1
        cz = pts[:,2] + torch.randn(self.N)*0.2
        yaw= (torch.rand(self.N) * 2*torch.pi)
        hwl= torch.randn(self.N,3)*0.1 + torch.tensor([1.5,1.6,3.9])  # around mean

        targets = {
            "fg": fg, "cx": cx, "cy": cy, "cz": cz,
            "yaw": yaw, "h": hwl[:,0], "w": hwl[:,1], "l": hwl[:,2]
        }
        return pts, targets
