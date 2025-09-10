# src/data/collate.py
import torch

def collate_kitti(batch):
    """
    Pads points/targets by simple concatenation per batch item (variable N supported).
    For Stage-1, we usually fix N via downsampling; but this lets you start quickly.
    Returns:
      points: (B, Ni, 4) as a list OR padded; here we’ll pad to max_N and return mask.
    """
    B = len(batch)
    Ns = [b["points"].shape[0] for b in batch]
    maxN = max(Ns)

    def pad(x, fill=0.0):
        if x is None: return None
        out = torch.full((B, maxN) + x.shape[1:], fill, dtype=x.dtype)
        for i, b in enumerate(batch):
            n = b["points"].shape[0]
            out[i, :n] = b[xname] if isinstance(x, str) else b[x][:n]
        return out

    # Build points and mask
    pts = torch.zeros(B, maxN, 4)
    mask = torch.zeros(B, maxN, dtype=torch.bool)
    for i, b in enumerate(batch):
        n = b["points"].shape[0]
        pts[i, :n] = b["points"]
        mask[i, :n] = True

    # Targets
    t_out = None
    if batch[0]["targets"] is not None:
        t_out = {}
        for k in batch[0]["targets"].keys():
            t = torch.zeros(B, maxN)
            for i, b in enumerate(batch):
                n = b["points"].shape[0]
                t[i, :n] = b["targets"][k]
            t_out[k] = t

    metas = [b["meta"] for b in batch]
    return {"points": pts, "mask": mask, "targets": t_out, "meta": metas}
