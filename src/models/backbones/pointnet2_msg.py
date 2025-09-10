# src/models/backbones/pointnet2_msg.py
import torch
import torch.nn as nn

from .utils import MLP2d, MLP1d
from ..ops.sampling import farthest_point_sample
from ..ops.grouping import ball_query, group_points, three_nn_interpolate


class SetAbstractionMSG(nn.Module):
    """
    Multi-Scale Grouping (MSG) set abstraction layer.

    Inputs
      xyz:  (B, N, 3)
      feat: (B, C, N) or None
    Returns
      new_xyz:  (B, S, 3)            # sampled centroids
      new_feat: (B, C_out, S)        # concatenated across scales
    """

    def __init__(self, npoint, radii, nsamples, mlps, in_ch):
        """
        Args:
          npoint: int, number of sampled centroids (S)
          radii: List[float], ball query radii per scale
          nsamples: List[int], K neighbors per scale
          mlps: List[List[int]], per-scale MLP output channels (excludes in_ch+3)
          in_ch: int, input feature channels (NOT including xyz)
        """
        super().__init__()
        assert len(radii) == len(nsamples) == len(mlps), "Scale lists must align"
        self.npoint = npoint
        self.radii = radii
        self.nsamples = nsamples

        towers = []
        for mlp in mlps:
            # +3 for relative xyz concatenated to features
            towers.append(MLP2d([in_ch + 3] + mlp))
        self.towers = nn.ModuleList(towers)

    def forward(self, xyz, feat):
        """
        xyz:  (B, N, 3)
        feat: (B, C, N) or None
        """
        B, N, _ = xyz.shape

        # FPS to get centroids
        idx = farthest_point_sample(xyz, self.npoint)  # (B, S)
        new_xyz = torch.gather(xyz, 1, idx[..., None].expand(-1, -1, 3))  # (B, S, 3)

        outs = []
        for radius, k, tower in zip(self.radii, self.nsamples, self.towers):
            # neighbor indices per centroid
            grp_idx = ball_query(new_xyz, xyz, radius, k)  # (B, S, K)

            # group xyz and compute relative xyz
            grouped_xyz = group_points(xyz, grp_idx)                   # (B, S, K, 3)
            rel_xyz = grouped_xyz - new_xyz[:, :, None, :]            # (B, S, K, 3)

            if feat is None:
                x = rel_xyz                                           # (B, S, K, 3)
            else:
                # group features: feat is (B, C, N) -> (B, N, C) for gather
                grouped_feat = group_points(feat.transpose(1, 2), grp_idx)  # (B, S, K, C)
                x = torch.cat([rel_xyz, grouped_feat], dim=-1)        # (B, S, K, 3+C)

            # to (B, Cin, S, K) for Conv2d towers
            x = x.permute(0, 3, 1, 2).contiguous()
            x = tower(x)                                              # (B, Cout, S, K)
            x = torch.max(x, dim=-1, keepdim=False).values            # max over K -> (B, Cout, S)
            outs.append(x)

        new_feat = torch.cat(outs, dim=1)                             # concat scales along C
        return new_xyz, new_feat


class FeaturePropagation(nn.Module):
    """
    Interpolates features from sparse set (xyz2, feat2) to denser set xyz1, then applies MLP1d.
    """

    def __init__(self, in_ch, mlp):
        """
        Args:
          in_ch: int, channels of [interp(feat2) (+ optional skip feat1)] input
          mlp:   List[int], output channels of FP MLP1d
        """
        super().__init__()
        self.mlp = MLP1d([in_ch] + mlp)

    def forward(self, xyz1, xyz2, feat1, feat2):
        """
        xyz1:  (B, N1, 3)  target (denser)
        xyz2:  (B, N2, 3)  source (sparser)
        feat1: (B, C1, N1) skip, or None
        feat2: (B, C2, N2) source features
        Returns:
          (B, C_out, N1)
        """
        interp = three_nn_interpolate(xyz1, xyz2, feat2)              # (B, C2, N1)
        x = torch.cat([interp, feat1], dim=1) if (feat1 is not None) else interp
        return self.mlp(x)                                            # (B, C_out, N1)


class PointNet2MSGBackbone(nn.Module):
    """
    PointNet++ MSG backbone producing per-point features aligned with input order.
    Input:  points (B, N, 4) as [x, y, z, intensity]
    Output: (B, 256, N)  # matches feat_dim=256 in your YAML
    """

    def __init__(self, in_ch=4):
        super().__init__()
        # ---- Set Abstraction (downsampling) ----
        # Level-1 uses only intensity as initial feature (C=1). Rel-xyz (+3) is added inside SA.
        self.sa1 = SetAbstractionMSG(
            npoint=1024,
            radii=[0.2, 0.4, 0.8],
            nsamples=[16, 32, 64],
            mlps=[[32, 32, 64], [64, 64, 128], [64, 96, 128]],
            in_ch=1,
        )
        # Channels after sa1 = 64 + 128 + 128 = 320
        self.sa2 = SetAbstractionMSG(
            npoint=256,
            radii=[0.4, 0.8, 1.2],
            nsamples=[16, 32, 64],
            mlps=[[64, 64, 128], [128, 128, 256], [128, 196, 256]],
            in_ch=(64 + 128 + 128),  # 320
        )
        # Channels after sa2 = 128 + 256 + 256 = 640
        self.sa3 = SetAbstractionMSG(
            npoint=64,
            radii=[0.8, 1.6, 2.4],
            nsamples=[16, 32, 64],
            mlps=[[128, 128, 256], [256, 256, 512], [256, 384, 512]],
            in_ch=(128 + 256 + 256),  # 640
        )
        # Channels after sa3 = 256 + 512 + 512 = 1280

        # ---- Feature Propagation (upsampling to original N) ----
        # FP3: from level3 (64) -> level2 (256)
        self.fp3 = FeaturePropagation(
            in_ch=(1280 + 640),   # feat2(1280) interpolated to N2 + skip feat1(640)
            mlp=[512, 512],
        )
        # FP2: from level2 (256) -> level1 (1024)
        self.fp2 = FeaturePropagation(
            in_ch=(512 + 320),    # feat2(512) + skip feat1(320)
            mlp=[256, 256],
        )
        # FP1: from level1 (1024) -> level0 (N)
        # include original per-point feature: intensity (C=1) a the skip
        self.fp1 = FeaturePropagation(
            in_ch=(256 + 1),  # 256 + 4  (we concatenate interp(256) with original feat1=1? we pass l0_feat=1; to be robust use in_ch here)
            mlp=[256, 128],       # -> final 256-dim per point
        )

    def forward(self, points):
        """
        Args:
          points: (B, N, 4) with [x, y, z, intensity]
        Returns:
          (B, 256, N)
        """
        xyz = points[..., :3]                         # (B, N, 3)
        intensity = points[..., 3:4]                  # (B, N, 1)
        feat0 = intensity.transpose(1, 2)             # (B, 1, N)

        # SA
        l0_xyz, l0_feat = xyz, feat0                  # (B, N, 3), (B, 1, N)
        l1_xyz, l1_feat = self.sa1(l0_xyz, l0_feat)   # (B, 1024, 3), (B, 320, 1024)
        l2_xyz, l2_feat = self.sa2(l1_xyz, l1_feat)   # (B, 256, 3),  (B, 640, 256)
        l3_xyz, l3_feat = self.sa3(l2_xyz, l2_feat)   # (B, 64, 3),   (B, 1280, 64)

        # FP back to original resolution
        l2_feat_up = self.fp3(l2_xyz, l3_xyz, l2_feat, l3_feat)     # -> (B, 512, 256)
        l1_feat_up = self.fp2(l1_xyz, l2_xyz, l1_feat, l2_feat_up)  # -> (B, 256, 1024)
        l0_feat_up = self.fp1(l0_xyz, l1_xyz, l0_feat, l1_feat_up)  # -> (B, 256, N)

        return l0_feat_up  # (B, 256, N)
