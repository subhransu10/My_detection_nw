# src/models/heads/proposal_head.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class ProposalHead(nn.Module):
    """
    Outputs per-point proposal params:
      - quality logit: 1
      - x/z bin logits: 2*n_center_bins
      - x/z residuals: 2
      - yaw bin logits: yaw_bins
      - yaw residual:   1
      - y residual:     1
      - size residuals: 3   (h,w,l) residuals w.r.t. class mean (or 0 if class-agnostic)
    Total C = 1 + 2*ncb + 2 + yb + 1 + 1 + 3
    """
    def __init__(self, in_ch=256, n_center_bins=12, yaw_bins=12, hidden=256):
        super().__init__()
        self.ncb = n_center_bins
        self.yb = yaw_bins
        out_ch = 1 + 2*n_center_bins + 2 + yaw_bins + 1 + 1 + 3
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, 1, bias=False), nn.BatchNorm1d(hidden), nn.ReLU(True),
            nn.Conv1d(hidden, out_ch, 1)
        )
        for m in self.net.modules():
            if isinstance(m, torch.nn.Conv1d):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.001)
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0.0)

    def forward(self, feats):  # feats: (B,C,N)
        out = self.net(feats)  # (B, C_out, N)
        B, C, N = out.shape
        i = 0
        quality = out[:, i:i+1]; i += 1                      # (B,1,N)
        x_bins  = out[:, i:i+self.ncb]; i += self.ncb        # (B,ncb,N)
        z_bins  = out[:, i:i+self.ncb]; i += self.ncb        # (B,ncb,N)
        x_res   = out[:, i:i+1]; i += 1                      # (B,1,N)
        z_res   = out[:, i:i+1]; i += 1                      # (B,1,N)
        yaw_bins= out[:, i:i+self.yb]; i += self.yb          # (B,yb,N)
        yaw_res = out[:, i:i+1]; i += 1                      # (B,1,N)
        y_res   = out[:, i:i+1]; i += 1                      # (B,1,N)
        size_res= out[:, i:i+3]; i += 3                      # (B,3,N)

        return {
            "quality": quality, "x_bins": x_bins, "z_bins": z_bins,
            "x_res": x_res, "z_res": z_res,
            "yaw_bins": yaw_bins, "yaw_res": yaw_res,
            "y_res": y_res, "size_res": size_res
        }
