#!/usr/bin/env python3
import os, sys, argparse, json, math
import numpy as np
from tqdm import tqdm

# --- make 'src' importable regardless of where you run this from ---
PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

from src.data.kitti_lidar import KittiLiDARDataset

# ------------------------ geometry utils ------------------------

def box_corners_bev(cx, cy, l, w, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    dx, dz = l * 0.5, w * 0.5
    corners_local = np.array([
        [ +dx, +dz],
        [ +dx, -dz],
        [ -dx, -dz],
        [ -dx, +dz],
    ], dtype=np.float32)
    return (corners_local @ R.T) + np.array([cx, cy], dtype=np.float32)

def poly_area(poly):
    x = poly[:,0]; y = poly[:,1]
    return 0.5 * abs(np.dot(x, np.roll(y,-1)) - np.dot(y, np.roll(x,-1)))

def sutherland_hodgman(subject, clip):
    def inside(p, a, b):
        return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]) >= 0.0
    def intersect(p1, p2, a, b):
        x1,y1 = p1; x2,y2 = p2; x3,y3 = a; x4,y4 = b
        denom = (y4-y3)*(x2-x1) - (x4-x3)*(y2-y1)
        if abs(denom) < 1e-8:
            return p2
        ua = ((x4-x3)*(y1-y3) - (y4-y3)*(x1-x3)) / denom
        return np.array([x1 + ua*(x2-x1), y1 + ua*(y2-y1)], dtype=np.float32)

    output = subject.copy()
    for i in range(len(clip)):
        a = clip[i]; b = clip[(i+1)%len(clip)]
        input_list = output
        if len(input_list) == 0:
            return input_list
        output = []
        S = input_list[-1]
        for E in input_list:
            if inside(E, a, b):
                if not inside(S, a, b):
                    output.append(intersect(S, E, a, b))
                output.append(E)
            elif inside(S, a, b):
                output.append(intersect(S, E, a, b))
            S = E
        output = np.array(output, dtype=np.float32)
    return output

def bev_iou(b1, b2):
    # b = [cx, cy, cz, l, w, h, yaw] in LiDAR; use (x=cx, y=cy) plane
    cx1, cy1, _, l1, w1, _, yaw1 = b1
    cx2, cy2, _, l2, w2, _, yaw2 = b2
    P1 = box_corners_bev(cx1, cy1, l1, w1, yaw1)
    P2 = box_corners_bev(cx2, cy2, l2, w2, yaw2)
    inter_poly = sutherland_hodgman(P1, P2)
    inter = 0.0 if inter_poly is None or len(inter_poly) == 0 else poly_area(inter_poly)
    a1 = poly_area(P1); a2 = poly_area(P2)
    union = a1 + a2 - inter
    return 0.0 if union <= 0 else float(inter / union)

# ------------------------ IO helpers ------------------------

def load_proposals_npy(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        data = np.load(path)
        boxes = data["boxes"]; scores = data["scores"]
    else:
        data = np.load(path, allow_pickle=True)
        if isinstance(data.item(), dict):
            d = data.item()
            boxes, scores = d["boxes"], d["scores"]
        else:
            raise ValueError(f"{path} does not contain a dict with 'boxes' and 'scores'.")
    if boxes.ndim != 2 or boxes.shape[1] != 7:
        raise ValueError(f"{path}: boxes must be (N,7)")
    scores = scores.reshape(-1)
    return boxes.astype(np.float32), scores.astype(np.float32)

def _maybe_np(x):
    try:
        return np.asarray(x)
    except Exception:
        return None

def get_gt_boxes(sample):
    """
    Build GT boxes (LiDAR) as (M,7): [cx, cy, cz, l, w, h, yaw]
    from your dataset's targets dict: keys ['fg','cx','cy','cz','yaw','h','w','l'].
    Returns None if not available.
    """
    import numpy as _np
    import torch as _torch

    def _to_np(x):
        if x is None:
            return None
        if isinstance(x, _torch.Tensor):
            return x.detach().cpu().numpy()
        return _np.asarray(x)

    tgt = sample.get("targets", None)
    if not isinstance(tgt, dict):
        return None

    required = ["cx", "cy", "cz", "l", "w", "h", "yaw"]
    # Your dict has l,w,h,yaw as keys; confirm presence (rename if needed)
    remap = {
        "cx": "cx", "cy": "cy", "cz": "cz",
        "l": "l", "w": "w", "h": "h", "yaw": "yaw",
    }
    # If any missing, try fallbacks (e.g., 'length' vs 'l') — extend as needed
    fallbacks = {
        "l": ["length", "len"],
        "w": ["width"],
        "h": ["height"],
        "yaw": ["ry", "theta"],
    }
    got = {}
    for k in ["cx","cy","cz","l","w","h","yaw"]:
        key = remap[k]
        v = tgt.get(key, None)
        if v is None and k in fallbacks:
            for alt in fallbacks[k]:
                if alt in tgt:
                    v = tgt[alt]; break
        got[k] = _to_np(v)

    if any(v is None for v in got.values()):
        return None

    # Ensure 1D arrays and same length
    lens = [_np.asarray(got[k]).reshape(-1).shape[0] for k in required]
    if len(set(lens)) != 1:
        # lengths mismatch; cannot assemble
        return None
    M = lens[0]
    if M == 0:
        return _np.zeros((0,7), dtype=_np.float32)

    cx = got["cx"].reshape(M)
    cy = got["cy"].reshape(M)
    cz = got["cz"].reshape(M)
    l  = got["l"].reshape(M)
    w  = got["w"].reshape(M)
    h  = got["h"].reshape(M)
    yaw= got["yaw"].reshape(M)

    boxes = _np.stack([cx, cy, cz, l, w, h, yaw], axis=1).astype(_np.float32)

    # Optional: remove any NaN rows
    mask = ~_np.isnan(boxes).any(axis=1)
    return boxes[mask]



# ------------------------ evaluation ------------------------

def recall_for_frame(props_boxes, props_scores, gt_boxes, iou_thr=0.5, topk=None):
    if props_boxes.size == 0 or gt_boxes.size == 0:
        return 0.0, 0, int(gt_boxes.shape[0])
    order = np.argsort(-props_scores)
    if topk is not None:
        order = order[:topk]
    P = props_boxes[order]
    matched = np.zeros(len(gt_boxes), dtype=bool)
    for p in P:
        best = -1; best_iou = 0.0
        for gi, g in enumerate(gt_boxes):
            if matched[gi]:
                continue
            iou = bev_iou(p, g)
            if iou > best_iou:
                best_iou = iou; best = gi
        if best_iou >= iou_thr and best >= 0:
            matched[best] = True
    tp = int(matched.sum())
    return tp / max(1, len(gt_boxes)), tp, len(gt_boxes)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg_root", required=True, help="KITTI root (contains training/velodyne, label_2, calib).")
    ap.add_argument("--split", default="training")
    ap.add_argument("--proposals_dir", required=True)
    ap.add_argument("--index_list", type=str, default="")
    ap.add_argument("--pattern", default="frame_{:06d}_boxes_dumpall.npy")
    ap.add_argument("--iou_thrs", type=str, default="0.5,0.7")
    ap.add_argument("--topk_list", type=str, default="10,50,100,300")
    args = ap.parse_args()

    ds = KittiLiDARDataset(args.cfg_root, split=args.split, with_labels=True, max_points=60000)

    # indices to eval
    indices = []
    if args.index_list:
        if os.path.isfile(args.index_list):
            with open(args.index_list) as f:
                indices = [int(line.strip()) for line in f if line.strip()]
        else:
            indices = [int(x) for x in args.index_list.split(",") if x.strip()]
    else:
        for fn in os.listdir(args.proposals_dir):
            if fn.startswith("frame_") and ("_boxes_" in fn) and fn.endswith((".npy",".npz")):
                try:
                    idx = int(fn.split("frame_")[1][:6])
                    indices.append(idx)
                except Exception:
                    pass
        indices = sorted(set(indices))
    if not indices:
        raise SystemExit("No indices to evaluate. Provide --index_list or ensure proposals exist in proposals_dir.")

    iou_thrs = [float(x) for x in args.iou_thrs.split(",")]
    topk_list = [int(x) for x in args.topk_list.split(",")]

    stats = {(iou, k): {"tp":0, "gt":0, "frames":0, "skipped":0} for iou in iou_thrs for k in topk_list}

    for idx in tqdm(indices, desc="Evaluating"):
        sample = ds[idx]
        gt_boxes = get_gt_boxes(sample)
        if gt_boxes is None or gt_boxes.shape[0] == 0:
            # warn and skip this frame (no GT found)
            for iou in iou_thrs:
                for k in topk_list:
                    stats[(iou,k)]["skipped"] += 1
            continue

        # locate proposals
        prop_path = os.path.join(args.proposals_dir, args.pattern.format(idx))
        if not os.path.exists(prop_path):
            found = False
            for tag in ["dumpall", "filtered"]:
                for ext in [".npy", ".npz"]:
                    alt = os.path.join(args.proposals_dir, f"frame_{idx:06d}_boxes_{tag}{ext}")
                    if os.path.exists(alt):
                        prop_path = alt; found = True; break
                if found: break
            if not found:
                # no proposals for this frame; count gt but 0 tp
                for iou in iou_thrs:
                    for k in topk_list:
                        stats[(iou,k)]["gt"] += gt_boxes.shape[0]
                        stats[(iou,k)]["frames"] += 1
                continue

        boxes, scores = load_proposals_npy(prop_path)
        for iou in iou_thrs:
            for k in topk_list:
                r, tp, gt = recall_for_frame(boxes, scores, gt_boxes, iou_thr=iou, topk=k)
                stats[(iou,k)]["tp"] += tp
                stats[(iou,k)]["gt"] += gt
                stats[(iou,k)]["frames"] += 1

    print("\nStage-1 Proposal Recall (KITTI, BEV IoU):")
    for iou in iou_thrs:
        parts = [f"IoU≥{iou:.2f}"]
        for k in topk_list:
            S = stats[(iou,k)]
            rec = (S["tp"] / max(1, S["gt"])) if S["gt"] else 0.0
            parts.append(f"Top-{k}: {rec*100:.2f}%  ({S['tp']}/{S['gt']})  skipped:{S['skipped']}")
        print("  " + " | ".join(parts))

    out_json = {f"iou_{iou:.2f}_top{k}": 
                {"recall": ((stats[(iou,k)]['tp']/max(1,stats[(iou,k)]['gt'])) if stats[(iou,k)]['gt'] else 0.0),
                 "tp": stats[(iou,k)]['tp'], "gt": stats[(iou,k)]['gt'], "skipped": stats[(iou,k)]['skipped']}
                for iou in iou_thrs for k in topk_list}
    with open(os.path.join(args.proposals_dir, "stage1_recall_summary.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSaved summary → {os.path.join(args.proposals_dir, 'stage1_recall_summary.json')}")

if __name__ == "__main__":
    main()
