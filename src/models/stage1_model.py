# src/models/stage1_model.py
import inspect
import torch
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

    # inside class Stage1Model(nn.Module):


    def infer_boxes(
        self,
        points: torch.Tensor,      # (B,N,4)
        seg: torch.Tensor,         # (B,1,N) logits or probs
        props: dict,               # proposal head outputs
        iou_thr: float = 0.8,
        score_thr: float | None = None,
        topk: int | None = None,
        train_mode: bool = False,
    ):
    
         #from .decoding import decode_stage1  # local import to avoid cycles

         # Try modern signature first; fall back to older decode
        try:
            sig = inspect.signature(decode_stage1).parameters
            if {"points", "seg", "props"}.issubset(sig.keys()):
                boxes_b, scores_b = decode_stage1(
                    points=points, seg=seg, props=props,
                    iou_thr=iou_thr,
                    train_mode=train_mode
                )
            else:
                # older/simple signature: decode_stage1(props, seg, iou_thr=..., ...)
                boxes_b, scores_b = decode_stage1(
                    props, seg, iou_thr=iou_thr, train_mode=train_mode
                )
        except TypeError:
            # absolute fallback to avoid hard crash
            boxes_b, scores_b = decode_stage1(
                points, seg, props, iou_thr=iou_thr
            )

        # 2) Apply local score/top-k filtering if the decoder didn’t
        if score_thr is not None or topk is not None:
            new_boxes, new_scores = [], []
            for b in range(len(boxes_b)):
                if boxes_b[b] is None or boxes_b[b].numel() == 0:
                    new_boxes.append(boxes_b[b]); new_scores.append(scores_b[b]); continue

                keep = torch.ones_like(scores_b[b], dtype=torch.bool)
                if score_thr is not None:
                    keep &= scores_b[b] >= float(score_thr)

                if topk is not None and keep.any():
                    k = min(int(topk), int(keep.sum()))
                    top_idx = torch.topk(scores_b[b][keep], k=k, largest=True).indices
                    # map back to original indices
                    full_idx = torch.nonzero(keep, as_tuple=False).squeeze(1)[top_idx]
                else:
                    full_idx = torch.nonzero(keep, as_tuple=False).squeeze(1)

                new_boxes.append(boxes_b[b][full_idx])
                new_scores.append(scores_b[b][full_idx])

            boxes_b, scores_b = new_boxes, new_scores

        return boxes_b, scores_b

