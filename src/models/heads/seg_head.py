# src/models/heads/seg_head.py
import torch.nn as nn
class SegHead(nn.Module):
    def __init__(self, in_ch=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, in_ch, 1, bias=False), nn.BatchNorm1d(in_ch), nn.ReLU(True),
            nn.Conv1d(in_ch, 1, 1)  # logits
        )
    def forward(self, x):  # (B,256,N)
        return self.net(x) # (B,1,N)
