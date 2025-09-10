# src/train/train_stage1_smoke.py
import torch
from torch.utils.data import DataLoader
from ..data.dataset_kitti_like import KittiLikeDummy
from ..models.stage1_model import Stage1Model
from ..models.losses_stage1 import proposal_loss

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = KittiLikeDummy(N=8192, length=4)
    dl = DataLoader(ds, batch_size=2, shuffle=True, num_workers=0, drop_last=True)
    m = Stage1Model().to(device)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)

    for it, (pts, tgt) in enumerate(dl, 1):
        pts = pts.to(device)
        for k in tgt: tgt[k] = tgt[k].to(device)
        seg, props = m(pts)
        loss_dict = proposal_loss(pts, tgt, seg, props)
        opt.zero_grad()
        loss_dict["loss"].backward()
        opt.step()
        print(f"iter {it}: loss {loss_dict['loss'].item():.3f} (seg {loss_dict['seg'].item():.3f})")

if __name__ == "__main__":
    main()
