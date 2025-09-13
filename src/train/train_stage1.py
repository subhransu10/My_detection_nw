# src/train/train_stage1.py
# training for stage 1 (proposal generation) of the 3D object detection pipeline
import os
import yaml
import torch

# Keep CPU thread usage sane
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
torch.set_num_threads(2)

from torch.utils.data import DataLoader
from ..data.kitti_lidar import KittiLiDARDataset
from ..models.stage1_model import Stage1Model
from ..models.losses_stage1 import proposal_loss


def train(cfg_path):
    # -------------------
    # Load config
    # -------------------
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)

    root = cfg["dataset"]["root"]
    bs   = cfg["dataset"]["batch_size"]
    nw   = cfg["dataset"]["num_workers"]
    feat = cfg["model"]["feat_dim"]
    S    = cfg["model"]["bin_S"]
    dlt  = cfg["model"]["bin_delta"]
    yawb = cfg["model"]["yaw_bins"]
    lr   = cfg["train"]["lr"]
    wd   = cfg["train"]["weight_decay"]
    topk = cfg["nms"]["topk_train"]
    nms_iou = cfg["nms"]["train_iou"]

    max_pts = cfg["dataset"].get("max_points", 4096)

    # -------------------
    # Data
    # -------------------
    ds = KittiLiDARDataset(root, split='training', with_labels=True, max_points=max_pts)
    dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=False)

    # -------------------
    # Model & Optim
    # -------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Stage1Model(in_ch=4, feat_dim=feat, bin_S=S, bin_delta=dlt, yaw_bins=yawb, topk=topk).to(device)

    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=2000)

    os.makedirs("checkpoints", exist_ok=True)

    # -------------------
    # Train loop
    # -------------------
    for it, batch in enumerate(dl, 1):
        pts = batch["points"].to(device)  # (B, N, 4)
        tgt = {k: v.to(device) for k, v in batch["targets"].items()}

        optim.zero_grad(set_to_none=True)

        # Forward + loss (AMP)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            seg, props = model(pts)
            loss_dict = proposal_loss(
                pts, tgt, seg, props,
                S=S, delta=dlt, yaw_bins=yawb,
                seg_alpha=cfg["model"]["seg_focal_alpha"],
                seg_gamma=cfg["model"]["seg_focal_gamma"]
            )
            loss = loss_dict["loss"]

        # Backward + clip + step (AMP)
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optim)
        scaler.update()

        # Scheduler
        sched.step()

        # Logging
        if it % 10 == 0:
            # fg_count may be provided by loss_dict; otherwise compute quickly
            if "fg_count" in loss_dict:
                fg_count = int(loss_dict["fg_count"].item())
            else:
                fg_count = int((tgt["fg"] > 0.5).sum().item())

            print(
                f"iter {it:05d} | "
                f"loss {loss.item():.3f} | seg {loss_dict['seg'].item():.3f} | "
                f"fg {fg_count} | "
                f"cx {loss_dict['bin_x'].item():.3f}+{loss_dict['res_x'].item():.3f} "
                f"cz {loss_dict['bin_z'].item():.3f}+{loss_dict['res_z'].item():.3f} "
                f"yaw {loss_dict['yaw_bin'].item():.3f}+{loss_dict['yaw_res'].item():.3f} "
                f"y {loss_dict['y'].item():.3f} size {loss_dict['size'].item():.3f}"
            )

        # Periodic checkpoint
        if it % 500 == 0:
            ckpt = {
                "it": it,
                "model": model.state_dict(),
                "optim": optim.state_dict(),
                "sched": sched.state_dict(),
                "cfg": cfg,
            }
            torch.save(ckpt, f"checkpoints/stage1_it{it:06d}.pt")

        # Occasional decode sanity check
        if it % 200 == 0:
            with torch.no_grad():
                boxes, scores = model.infer_boxes(pts, seg, props, iou_thr=nms_iou, train_mode=True)
            kept = sum(b.shape[0] for b in boxes)
            print(f"[dbg] proposals kept (sum over batch): {kept}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", type=str, required=True)
    args = ap.parse_args()
    train(args.cfg)
