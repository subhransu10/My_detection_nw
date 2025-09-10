# src/models/decoding.py
import torch
import torch.nn.functional as F
from .ops.nms_bev_rotated import bev_nms_rotated
from ..utils.box_encoding import make_center_bins

def _decode_center_offset(px, pz, x_bin_idx, z_bin_idx, x_res, z_res, S, delta):
    """
    px,pz: (B,N) point coords
    x_bin_idx,z_bin_idx: (B,N) chosen bins (0..n_bins-1)
    x_res,z_res: (B,N) residual in [-1,1]
    Returns decoded center cx,cz (B,N)
    """
    n_bins, _, _ = make_center_bins(S, delta)
    # bin center offset from left edge:
    bin_center = x_bin_idx * delta + delta/2.0  # (B,N)
    cx = px - S + bin_center + x_res * delta    # relative from px within window
    bin_center = z_bin_idx * delta + delta/2.0
    cz = pz - S + bin_center + z_res * delta
    return cx, cz

def _decode_yaw(theta_ref, yaw_bin_idx, yaw_res, yaw_bins):
    """
    theta_ref can be zero for Stage-1 (we predict absolute yaw in [0,2π) bins).
    yaw_res assumed in [-1,1], scaled by half-bin.
    """
    two_pi = 2.0 * torch.pi
    bin_size = two_pi / yaw_bins
    base = yaw_bin_idx * bin_size + bin_size/2.0               # center of bin
    yaw = (base + yaw_res.squeeze(1) * (bin_size/2.0)) % two_pi
    return yaw  # (B,N)

def decode_stage1(points, seg_logits, props, S=3.0, delta=0.5, yaw_bins=12, topk=300, size_mean=(1.5,1.6,3.9), iou_thr=0.8, train_mode=False):
    """
    Inputs:
      points:    (B,N,4) [x,y,z,intensity]
      seg_logits:(B,1,N)
      props: dict from ProposalHead
    Returns (per batch item):
      boxes_3d: (K,7) [cx,cy,cz,l,w,h,yaw], scores: (K,)
    """
    B, N, _ = points.shape
    device = points.device
    x = points[..., 0]     # (B,N)
    y = points[..., 1]
    z = points[..., 2]

    # scores = sigmoid(seg) * sigmoid(quality)
    seg_prob = torch.sigmoid(seg_logits).squeeze(1)            # (B,N)
    quality  = torch.sigmoid(props["quality"].squeeze(1))      # (B,N)
    scores   = seg_prob * quality                               # (B,N)

    # center bins
    x_bin_idx = torch.argmax(props["x_bins"], dim=1)           # (B,N)
    z_bin_idx = torch.argmax(props["z_bins"], dim=1)           # (B,N)
    x_res = torch.tanh(props["x_res"].squeeze(1))              # clamp to [-1,1]
    z_res = torch.tanh(props["z_res"].squeeze(1))

    cx, cz = _decode_center_offset(x, z, x_bin_idx, z_bin_idx, x_res, z_res, S, delta)

    # y & size
    cy = y + props["y_res"].squeeze(1)                         # simple residual on y
    size_res = props["size_res"]                                # (B,3,N) -> (h,w,l) residuals
    sh = size_res[:, 0, :]
    sw = size_res[:, 1, :]
    sl = size_res[:, 2, :]
    h0, w0, l0 = size_mean
    h = torch.clamp(h0 + sh, min=0.1)
    w = torch.clamp(w0 + sw, min=0.1)
    l = torch.clamp(l0 + sl, min=0.1)

    # yaw
    yaw_bin_idx = torch.argmax(props["yaw_bins"], dim=1)       # (B,N)
    yaw = _decode_yaw(torch.zeros_like(cx), yaw_bin_idx, torch.tanh(props["yaw_res"]), yaw_bins)  # (B,N)

    # build BEV boxes for NMS: (xc, yc, w, l, angle_deg)
    angle_deg = yaw * (180.0 / torch.pi)
    boxes_bev = torch.stack([cx, cz, w, l, angle_deg], dim=-1)  # (B,N,5)

    # Run NMS per batch
    out_boxes, out_scores = [], []
    for b in range(B):
        sb = scores[b]                        # (N,)
        bb = boxes_bev[b]                     # (N,5)
        # preselect top 2000 to keep NMS fast
        pre_k = min(bb.shape[0], max(topk*5, 2000))
        top_vals, top_idx = torch.topk(sb, k=pre_k)
        keep = bev_nms_rotated(bb[top_idx], top_vals, iou_thr=iou_thr)
        keep = top_idx[keep][:topk]
        # 3D boxes: [cx,cy,cz,l,w,h,yaw]
        b3d = torch.stack([cx[b], cy[b], cz[b], l[b], w[b], h[b], yaw[b]], dim=-1)
        out_boxes.append(b3d[keep])
        out_scores.append(sb[keep])

    return out_boxes, out_scores  # lists of tensors per batch
