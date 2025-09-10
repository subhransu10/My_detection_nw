# src/models/stage1_model.py
import torch.nn as nn
from .backbones.pointnet2_msg import PointNet2MSGBackbone
from .heads.seg_head import SegHead
from .heads.proposal_head import ProposalHead
from .decoding import decode_stage1

class Stage1Model(nn.Module):
    def __init__(self, in_ch=4, feat_dim=256, bin_S=3.0, bin_delta=0.5, yaw_bins=12, topk=300, size_mean=(1.5,1.6,3.9)):
        super().__init__()
        from ..utils.box_encoding import make_center_bins
        n_center_bins, _, _ = make_center_bins(bin_S, bin_delta)

        self.backbone = PointNet2MSGBackbone(in_ch=in_ch)
        self.seg_head = SegHead(in_ch=feat_dim)
        self.prop_head = ProposalHead(in_ch=feat_dim, n_center_bins=n_center_bins, yaw_bins=yaw_bins)
        self.decoding_cfg = dict(S=bin_S, delta=bin_delta, yaw_bins=yaw_bins, topk=topk, size_mean=size_mean)

    def forward(self, points):
        feats = self.backbone(points)                # (B,256,N)
        seg_logits = self.seg_head(feats)            # (B,1,N)
        props = self.prop_head(feats)                # dict of tensors, each (B,*,N)
        return seg_logits, props

    def infer_boxes(self, points, seg_logits, props, train_mode=False, iou_thr=0.8):
        # Decodes per-point predictions to proposals, runs oriented BEV NMS, keeps top-K.
        return decode_stage1(points, seg_logits, props, iou_thr=iou_thr, train_mode=train_mode, **self.decoding_cfg)
