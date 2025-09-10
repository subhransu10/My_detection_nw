# src/train/train_stage1.py
import os, yaml, torch
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
torch.set_num_threads(2)
from torch.utils.data import DataLoader
from ..data.kitti_lidar import KittiLiDARDataset
from ..models.stage1_model import Stage1Model
from ..models.losses_stage1 import proposal_loss

def train(cfg_path):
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

   
    max_pts = cfg["dataset"].get("max_points", 4096)
    ds = KittiLiDARDataset(root, split='training', with_labels=True, max_points=max_pts)
    dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=False)


    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Stage1Model(in_ch=4, feat_dim=feat, bin_S=S, bin_delta=dlt, yaw_bins=yawb, topk=topk).to(device)
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    for it, batch in enumerate(dl, 1):
    # batch is a dict produced by PyTorch’s default collate
        pts = batch["points"].to(device)                 # (B, N, 4)
        tgt = {k: v.to(device) for k, v in batch["targets"].items()}

        optim.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            seg, props = model(pts)
            loss_dict = proposal_loss(
                pts, tgt, seg, props,
                S=S, delta=dlt, yaw_bins=yawb,
                seg_alpha=cfg["model"]["seg_focal_alpha"],
                seg_gamma=cfg["model"]["seg_focal_gamma"]
        )
        loss = loss_dict["loss"]

    # backward + clip + step (AMP)
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optim)
        scaler.update()

        if it % 10 == 0:
            print(f"iter {it:05d} | loss {loss.item():.3f} | seg {loss_dict['seg'].item():.3f}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", type=str, required=True)
    args = ap.parse_args()
    train(args.cfg)
