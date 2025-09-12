# src/models/losses_stage1.py
import torch
import torch.nn.functional as F
from ..utils.losses import FocalLoss
from ..utils.box_encoding import make_center_bins

def proposal_loss(points, targets, seg_logits, props,
                  S=3.0, delta=0.5, yaw_bins=12,
                  seg_alpha=0.25, seg_gamma=2.0,
                  size_mean=(1.5,1.6,3.9),
                  w_seg=1.0, w_center=1.0, w_yaw=1.0, w_y=0.5, w_size=0.5):
    """
    Robust to empty/low-FG batches; never leaves locals unassigned.
    """
    device = points.device
    B, N, _ = points.shape

    # ---- segmentation focal loss ----
    fg = targets["fg"].float().to(device)              # (B,N)
    seg_logits = seg_logits.squeeze(1)                 # (B,N)
    seg_loss = FocalLoss(alpha=seg_alpha, gamma=seg_gamma)(seg_logits, fg)

    # default zeros for all terms (avoid UnboundLocalError)
    z = torch.tensor(0.0, device=device)
    x_bin_ce = z; z_bin_ce = z
    x_res_l1 = z; z_res_l1 = z
    yaw_bin_ce = z; yaw_res_l1 = z
    y_res_l1 = z; size_l1 = z

    # if not enough positives, return seg-only
    mask = (fg > 0.5)
    fg_count = int(mask.sum().item())
    had_fg = fg_count >= 8
    if mask.sum() < 8:
        loss = w_seg * seg_loss
        return {
            "loss": loss,
            "seg": seg_loss.detach(),
            "bin_x": x_bin_ce, "bin_z": z_bin_ce,
            "res_x": x_res_l1, "res_z": z_res_l1,
            "yaw_bin": yaw_bin_ce, "yaw_res": yaw_res_l1,
            "y": y_res_l1, "size": size_l1
        }

    # ---- center x/z bins & residuals ----
    n_bins, _, _ = make_center_bins(S, delta)
    px, pz = points[..., 0], points[..., 2]
    cx_gt = targets["cx"].to(device); cz_gt = targets["cz"].to(device)

    # bins
    u_x = torch.clamp(((cx_gt - (px - S)) / delta).floor().long(), 0, n_bins-1)
    u_z = torch.clamp(((cz_gt - (pz - S)) / delta).floor().long(), 0, n_bins-1)
    # residual targets in [-1,1]
    bx_center = u_x * delta + delta/2.0
    bz_center = u_z * delta + delta/2.0
    rx_gt = torch.clamp(((cx_gt - (px - S)) - bx_center) / delta, -1.0, 1.0)
    rz_gt = torch.clamp(((cz_gt - (pz - S)) - bz_center) / delta, -1.0, 1.0)

    # CE for bins (gather only masked points)
    x_bin_logits = props["x_bins"].permute(0,2,1)[mask]   # (M,n_bins)
    z_bin_logits = props["z_bins"].permute(0,2,1)[mask]
    x_bin_ce = F.cross_entropy(x_bin_logits, u_x[mask])
    z_bin_ce = F.cross_entropy(z_bin_logits, u_z[mask])

    # L1 for residuals
    x_res = torch.tanh(props["x_res"].squeeze(1))
    z_res = torch.tanh(props["z_res"].squeeze(1))
    x_res_l1 = F.l1_loss(x_res[mask], rx_gt[mask])
    z_res_l1 = F.l1_loss(z_res[mask], rz_gt[mask])

    # ---- yaw bins & residual ----
    two_pi = 2.0 * torch.pi
    bin_size = two_pi / yaw_bins
    yaw_gt = (targets["yaw"].to(device) % two_pi)
    yaw_u = torch.clamp((yaw_gt / bin_size).floor().long(), 0, yaw_bins-1)
    yaw_center = yaw_u * bin_size + bin_size/2.0
    yaw_r_gt = torch.clamp((yaw_gt - yaw_center) / (bin_size/2.0), -1.0, 1.0)

    yaw_bin_logits = props["yaw_bins"].permute(0,2,1)[mask]
    yaw_bin_ce = F.cross_entropy(yaw_bin_logits, yaw_u[mask])

    yaw_res = torch.tanh(props["yaw_res"].squeeze(1))
    yaw_res_l1 = F.l1_loss(yaw_res[mask], yaw_r_gt[mask])

    # ---- y & size ----
    y_res = props["y_res"].squeeze(1)
    y_res_l1 = F.smooth_l1_loss(y_res[mask], (targets["cy"].to(device) - points[...,1])[mask])

    h0,w0,l0 = size_mean
    size_res = props["size_res"].permute(0,2,1)  # (B,N,3)
    size_gt  = torch.stack([targets["h"],targets["w"],targets["l"]], dim=-1).to(device)
    size_res_gt = size_gt - torch.tensor([h0,w0,l0], device=device)
    size_l1 = F.smooth_l1_loss(size_res[mask], size_res_gt[mask])

    # numerical guard: zero out non-finite terms (rare, but safe)
    def _finite(t): 
        return t if torch.isfinite(t) else torch.zeros((), device=device)
    x_bin_ce = _finite(x_bin_ce); z_bin_ce = _finite(z_bin_ce)
    x_res_l1 = _finite(x_res_l1); z_res_l1 = _finite(z_res_l1)
    yaw_bin_ce = _finite(yaw_bin_ce); yaw_res_l1 = _finite(yaw_res_l1)
    y_res_l1 = _finite(y_res_l1); size_l1 = _finite(size_l1)

    loss_center = x_bin_ce + z_bin_ce + x_res_l1 + z_res_l1
    loss_yaw    = yaw_bin_ce + yaw_res_l1

    loss = (w_seg*seg_loss
            + w_center*loss_center
            + w_yaw*loss_yaw
            + w_y*y_res_l1
            + w_size*size_l1)

    return {
        "loss": loss,
        "seg": seg_loss.detach(),
        "bin_x": x_bin_ce.detach(), "bin_z": z_bin_ce.detach(),
        "res_x": x_res_l1.detach(), "res_z": z_res_l1.detach(),
        "yaw_bin": yaw_bin_ce.detach(), "yaw_res": yaw_res_l1.detach(),
        "y": y_res_l1.detach(), "size": size_l1.detach(),
        "fg_count": torch.tensor(fg_count, device=device), "had_fg": torch.tensor(1 if had_fg else 0, device=device)
    }
