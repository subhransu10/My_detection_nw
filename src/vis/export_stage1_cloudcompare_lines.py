# src/vis/export_stage1_cloudcompare_lines.py
import os, argparse, yaml, math
import numpy as np
import torch
import open3d as o3d

from ..data.kitti_lidar import KittiLiDARDataset
from ..models.stage1_model import Stage1Model
from ..models.decoding import decode_stage1


def _to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _parse_rgb(s, default=(255, 165, 0)):
    """Parse 'R,G,B' -> (R,G,B) uint8."""
    if s is None:
        return tuple(map(int, default))
    parts = str(s).split(",")
    if len(parts) != 3:
        return tuple(map(int, default))
    return tuple(int(max(0, min(255, int(p)))) for p in parts)


def _corners_from_box(cx, cy, cz, l, w, h, yaw):
    L, W, H = l / 2.0, w / 2.0, h / 2.0
    corners = np.array([
        [ L,  W,  H], [ L, -W,  H], [-L, -W,  H], [-L,  W,  H],
        [ L,  W, -H], [ L, -W, -H], [-L, -W, -H], [-L,  W, -H],
    ], dtype=np.float32)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    return (corners @ R.T) + np.array([cx, cy, cz], dtype=np.float32)


_EDGES = [
    (0,1),(1,2),(2,3),(3,0),
    (4,5),(5,6),(6,7),(7,4),
    (0,4),(1,5),(2,6),(3,7)
]


def _score_colors(scores):
    scores = _to_numpy(scores).astype(np.float32)
    if scores.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    smin, smax = float(scores.min()), float(scores.max())
    denom = max(1e-6, smax - smin)
    vals = ((scores - smin) / denom * 255.0).clip(0, 255).astype(np.uint8)
    return np.stack([vals, vals, vals], axis=-1)


def _write_dxf_lines(path, boxes, box_colors=None, rgb=(255, 165, 0)):
    try:
        import ezdxf
    except ImportError:
        raise SystemExit("Please install ezdxf: pip install ezdxf")

    boxes = _to_numpy(boxes)
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    use_per_box_color = box_colors is not None and len(box_colors) == len(boxes)
    default_tc = (int(rgb[0]) << 16) | (int(rgb[1]) << 8) | int(rgb[2])

    for bi, b in enumerate(boxes):
        cx, cy, cz, l, w, h, yaw = [float(v) for v in b.tolist()]
        C = _corners_from_box(cx, cy, cz, l, w, h, yaw)
        if use_per_box_color:
            r, g, b_ = [int(x) for x in box_colors[bi].tolist()]
            tc = (r << 16) | (g << 8) | b_
        else:
            tc = default_tc
        for i, j in _EDGES:
            msp.add_polyline3d([C[i], C[j]], dxfattribs={"true_color": tc})

    doc.saveas(path)


def _write_obj_lines(path, boxes):
    boxes = _to_numpy(boxes)
    vs, ls, vid = [], [], 1
    for b in boxes:
        cx, cy, cz, l, w, h, yaw = [float(v) for v in b.tolist()]
        C = _corners_from_box(cx, cy, cz, l, w, h, yaw)
        vs.extend(C.tolist())
        base = vid
        ls.extend([(base+i, base+j) for (i,j) in _EDGES])
        vid += 8
    with open(path, "w") as f:
        for x, y, z in vs:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for i, j in ls:
            f.write(f"l {i} {j}\n")


def _safe_topk(scores, k):
    scores = _to_numpy(scores).astype(np.float32)
    if k is None or scores.size <= k:
        return np.arange(scores.size, dtype=np.int64)
    idx = np.argpartition(-scores, kth=k-1)[:k]
    return idx[np.argsort(-scores[idx])]


def _decode_fg_mask(seg_tensor, thr=0.5):
    """
    seg_tensor: (B, N, C) or (B, C, N) or (B, N) logits/probs.
    Returns boolean mask (N,) for B=1.
    """
    s = seg_tensor
    if s.dim() == 2:  # (B, N)
        probs = torch.sigmoid(s)[0]  # assume logits of FG
        return (probs >= thr).cpu().numpy().astype(bool)

    # normalize to (B,N,C)
    if s.dim() == 3 and s.shape[1] in (1,2) and s.shape[-1] != 1:
        # (B,C,N) -> (B,N,C)
        s = s.permute(0, 2, 1)

    B, N, C = s.shape
    s = s[0]  # (N,C)
    if C == 1:
        probs = torch.sigmoid(s[:, 0])
        return (probs >= thr).cpu().numpy().astype(bool)
    elif C == 2:
        # treat channel 1 as FG; assume logits
        probs = torch.softmax(s, dim=-1)[:, 1]
        return (probs >= thr).cpu().numpy().astype(bool)
    else:
        # multi-class: use argmax!=0 as FG
        labels = torch.argmax(s, dim=-1)
        return (labels != 0).cpu().numpy().astype(bool)


def export(cfg_path, ckpt_path, split, index, out_dir,
           score_thr=None, topk=None,
           dump_all=False, max_dump=2000, color_by_score=False,
           boxes_color=None, fg_color="255,0,0", bg_color="170,190,210",
           fg_thr=0.5):

    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = KittiLiDARDataset(cfg["dataset"]["root"], split=split,
                           with_labels=(split == "training"),
                           max_points=60000)
    sample = ds[index]
    pts = sample["points"].unsqueeze(0).to(device)

    model = Stage1Model(
        in_ch=4,
        feat_dim=cfg["model"]["feat_dim"],
        bin_S=cfg["model"]["bin_S"],
        bin_delta=cfg["model"]["bin_delta"],
        yaw_bins=cfg["model"]["yaw_bins"],
        topk=cfg["nms"]["topk_test"]
    ).to(device).eval()

    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)

    with torch.no_grad():
        seg, props = model(pts)

        # ---- decode boxes/scores ----
        if dump_all:
            decoded = False
            try:
                boxes_b, scores_b = decode_stage1(props, seg, topk=None, score_thr=None)
                decoded = True
            except TypeError:
                pass
            if not decoded:
                try:
                    boxes_b, scores_b = decode_stage1(props, seg)
                    decoded = True
                except TypeError:
                    pass
            if not decoded:
                boxes_b, scores_b = model.infer_boxes(pts, seg, props)
        else:
            decoded = False
            try:
                boxes_b, scores_b = decode_stage1(props, seg, topk=topk, score_thr=score_thr)
                decoded = True
            except TypeError:
                pass
            if not decoded:
                try:
                    boxes_b, scores_b = decode_stage1(props, seg)
                except TypeError:
                    boxes_b, scores_b = model.infer_boxes(pts, seg, props)

    boxes = _to_numpy(boxes_b[0])
    scores = _to_numpy(scores_b[0]).astype(np.float32)
    raw_n = len(boxes)

    # ---- choose boxes ----
    if dump_all:
        order = np.argsort(-scores) if raw_n > 0 else np.arange(0, dtype=np.int64)
        if order.size > max_dump:
            order = order[:max_dump]
        sel_idx = order
    else:
        sel_mask = np.ones(raw_n, dtype=bool)
        if score_thr is not None:
            sel_mask &= (scores >= float(score_thr))
        sel_idx = np.nonzero(sel_mask)[0]
        if topk is not None and sel_idx.size > 0:
            idx_local = _safe_topk(scores[sel_idx], k=int(topk))
            sel_idx = sel_idx[idx_local]

    sel_boxes = boxes[sel_idx] if raw_n > 0 else boxes
    sel_scores = scores[sel_idx] if raw_n > 0 else scores
    tag = "dumpall" if dump_all else "filtered"
    # save proposals for eval
    np.save(os.path.join(out_dir, f"frame_{index:06d}_boxes_{tag}.npy"),
            {"boxes": sel_boxes.astype(np.float32), "scores": sel_scores.astype(np.float32)})
    sel_n = len(sel_boxes)


    os.makedirs(out_dir, exist_ok=True)

    # ---- Point colors: FG vs BG ----
    P = sample["points"].cpu().numpy()  # (N,4)
    fg_mask = _decode_fg_mask(seg, thr=float(fg_thr))
    fg_rgb = np.array(_parse_rgb(fg_color, (255,0,0)), dtype=np.float32) / 255.0
    bg_rgb = np.array(_parse_rgb(bg_color, (170,190,210)), dtype=np.float32) / 255.0

    cols = np.tile(bg_rgb[None, :], (P.shape[0], 1))
    if fg_mask.shape[0] == P.shape[0]:
        cols[fg_mask] = fg_rgb

    # 1) Points as PLY (FG vs BG)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(P[:, :3])
    pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float32))
    ply_path = os.path.join(out_dir, f"frame_{index:06d}.ply")
    o3d.io.write_point_cloud(ply_path, pcd)
    print(f"[export] points -> {ply_path}  (FG={tuple((fg_rgb*255).astype(int))}, BG={tuple((bg_rgb*255).astype(int))})")

    # 2) Boxes (DXF/OBJ)
    
    dxf_path = os.path.join(out_dir, f"frame_{index:06d}_boxes_{tag}.dxf")
    if sel_n > 0:
        box_colors = _score_colors(sel_scores) if color_by_score else None
        boxes_rgb = _parse_rgb(boxes_color, default=(0, 255, 0))  # bright green default
        _write_dxf_lines(dxf_path, sel_boxes, box_colors=box_colors, rgb=boxes_rgb)
        print(f"[export] wire boxes -> {dxf_path} (DXF, color_by_score={color_by_score}, base_color={boxes_rgb})")

        obj_path = os.path.join(out_dir, f"frame_{index:06d}_boxes_{tag}.obj")
        _write_obj_lines(obj_path, sel_boxes)
        print(f"[export] wire boxes -> {obj_path} (OBJ lines)")
    else:
        print("[export] no boxes to export")

    # Summary
    if raw_n > 0 and sel_n > 0:
        def _stat(a, fn, default=np.nan):
            a = _to_numpy(a)
            return float(fn(a)) if a.size else default
        print(
            "[export] summary: "
            f"raw={raw_n}, selected={sel_n}, "
            f"min={_stat(sel_scores, np.min):.4f}, "
            f"p50={_stat(sel_scores, np.median):.4f}, "
            f"max={_stat(sel_scores, np.max):.4f}"
        )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="training")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--out_dir", default="exports_lines")
    ap.add_argument("--score_thr", type=float, default=None)
    ap.add_argument("--topk", type=int, default=None)

    # New flags
    ap.add_argument("--dump_all", action="store_true", help="Bypass score_thr/topk and dump everything decode returns.")
    ap.add_argument("--max_dump", type=int, default=2000, help="Safety cap when --dump_all is set.")
    ap.add_argument("--color_by_score", action="store_true", help="Encode proposal score as truecolor in DXF (grayscale).")
    ap.add_argument("--boxes_color", type=str, default="0,255,0", help="Box color as 'R,G,B' when not using --color_by_score.")
    ap.add_argument("--fg_color", type=str, default="255,0,0", help="Foreground point color 'R,G,B'.")
    ap.add_argument("--bg_color", type=str, default="170,190,210", help="Background point color 'R,G,B'.")
    ap.add_argument("--fg_thr", type=float, default=0.5, help="Threshold for FG probability/logit to color points.")

    args = ap.parse_args()

    export(args.cfg, args.ckpt, args.split, args.index, args.out_dir,
           args.score_thr, args.topk,
           dump_all=args.dump_all, max_dump=args.max_dump, color_by_score=args.color_by_score,
           boxes_color=args.boxes_color, fg_color=args.fg_color, bg_color=args.bg_color,
           fg_thr=args.fg_thr)


if __name__ == "__main__":
    main()
