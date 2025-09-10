# src/models/losses_stage1.py
import torch
import torch.nn.functional as F
from ..utils.losses import FocalLoss

def proposal_loss(points, targets, seg_logits, props, S=3.0, delta=0.5, yaw_bins=12, seg_alpha=0.25, seg_gamma=2.0, size_mean=(1.5,1.6,3.9)):
    """
    targets: dict of per-point supervision tensors
      - fg:         (B,N) in {0,1}
      - cx,cy,cz:   (B,N)
      - yaw:        (B,N) in radians
      - h,w,l:      (B,N)
    Returns: dict of loss scalars
    """
    B, N, _ = points.shape
    device = points.device
    fg = targets["fg"].float().to(device)                     # (B,N)
    # ---- segmentation focal loss ----
    seg_logits = seg_logits.squeeze(1)                        # (B,N)
    seg_loss = FocalLoss(alpha=seg_alpha, gamma=seg_gamma)(seg_logits.flatten(), fg.flatten())

    # mask to use only FG points for proposal parts
    mask = (fg > 0.5)

    # ---- center x/z bins & residuals ----
    # Build GT bins
    from ..utils.box_encoding import make_center_bins
    n_bins, _, _ = make_center_bins(S, delta)
    px, pz = points[..., 0], points[..., 2]                   # (B,N)
    cx_gt, cz_gt = targets["cx"].to(device), targets["cz"].to(device)
    # Bin indices (int) and residuals in [-1,1]
    # compute offset u = cx_gt - (px - S), then bin = floor(u/delta)
    u_x = torch.clamp(((cx_gt - (px - S)) / delta).floor().long(), 0, n_bins-1)
    u_z = torch.clamp(((cz_gt - (pz - S)) / delta).floor().long(), 0, n_bins-1)
    # residuals relative to bin centers:
    bx_center = u_x * delta + delta/2.0
    bz_center = u_z * delta + delta/2.0
    rx_gt = ((cx_gt - (px - S)) - bx_center) / delta          # ~[-1,1]
    rz_gt = ((cz_gt - (pz - S)) - bz_center) / delta

    # CE for bins
    x_bin_logits = props["x_bins"].permute(0,2,1)[mask]       # (M,n_bins)
    z_bin_logits = props["z_bins"].permute(0,2,1)[mask]
    x_bin_ce = F.cross_entropy(x_bin_logits, u_x[mask])
    z_bin_ce = F.cross_entropy(z_bin_logits, u_z[mask])

    # L1 residuals
    x_res = torch.tanh(props["x_res"].squeeze(1))[mask]       # (M,)
    z_res = torch.tanh(props["z_res"].squeeze(1))[mask]
    x_res_l1 = F.l1_loss(x_res, rx_gt[mask])
    z_res_l1 = F.l1_loss(z_res, rz_gt[mask])

    # ---- yaw bins & residual ----
    two_pi = 2.0 * torch.pi
    bin_size = two_pi / yaw_bins
    # Map yaw_gt to [0,2π)
    yaw_gt = targets["yaw"].to(device) % two_pi               # (B,N)
    yaw_u = torch.clamp((yaw_gt / bin_size).floor().long(), 0, yaw_bins-1)
    yaw_center = yaw_u * bin_size + bin_size/2.0
    yaw_r_gt = (yaw_gt - yaw_center) / (bin_size/2.0)         # in [-1,1]

    yaw_bin_logits = props["yaw_bins"].permute(0,2,1)[mask]   # (M,yaw_bins)
    yaw_bin_ce = F.cross_entropy(yaw_bin_logits, yaw_u[mask])

    yaw_res = torch.tanh(props["yaw_res"].squeeze(1))[mask]
    yaw_res_l1 = F.l1_loss(yaw_res, yaw_r_gt[mask])

    # ---- y and size residual SmoothL1 ----
    y_res = props["y_res"].squeeze(1)[mask]
    y_res_l1 = F.smooth_l1_loss(y_res, (targets["cy"].to(device) - points[...,1])[mask])

    h0, w0, l0 = size_mean
    size_res = props["size_res"].permute(0,2,1)[mask]         # (M,3)
    size_gt  = torch.stack([targets["h"], targets["w"], targets["l"]], dim=-1).to(device)[mask]  # (M,3)
    size_res_gt = size_gt - torch.tensor([h0,w0,l0], device=device)  # residual vs mean
    size_l1 = F.smooth_l1_loss(size_res, size_res_gt)

    loss = (seg_loss
            + x_bin_ce + z_bin_ce
            + x_res_l1 + z_res_l1
            + yaw_bin_ce + yaw_res_l1
            + y_res_l1 + size_l1)

    return {
        "loss": loss,
        "seg": seg_loss.detach(),
        "bin_x": x_bin_ce.detach(), "bin_z": z_bin_ce.detach(),
        "res_x": x_res_l1.detach(), "res_z": z_res_l1.detach(),
        "yaw_bin": yaw_bin_ce.detach(), "yaw_res": yaw_res_l1.detach(),
        "y": y_res_l1.detach(), "size": size_l1.detach()
    }
