# src/vis/export_stage1_cloudcompare.py
import os, argparse, yaml, torch
import numpy as np
import open3d as o3d

from ..data.kitti_lidar import KittiLiDARDataset
from ..models.stage1_model import Stage1Model
from ..models.decoding import decode_stage1

def _box_mesh(cx, cy, cz, l, w, h, yaw, color=(1,0,0)):
    mesh = o3d.geometry.TriangleMesh.create_box(width=l, height=w, depth=h)
    mesh.compute_vertex_normals()
    mesh.translate([-l/2, -w/2, -h/2])
    R = mesh.get_rotation_matrix_from_axis_angle([0, 0, yaw])
    mesh.rotate(R, center=[0,0,0])
    mesh.translate([cx, cy, cz])
    mesh.paint_uniform_color(color)
    return mesh

def _safe_decode(model, pts, seg, props, *, topk=None, score_thr=None, iou_thr=None):
    """
    Try every known signature of infer_boxes / decode_stage1 and fall back cleanly.
    Always returns two Python lists of length B: [Tensor(Bi,7)], [Tensor(Bi,)].
    """
    # 1) Newest: model.infer_boxes(pts, seg, props, topk=..., score_thr=..., iou_thr=...)
    try:
        return model.infer_boxes(pts, seg, props, topk=topk, score_thr=score_thr, iou_thr=iou_thr)
    except TypeError:
        pass

    # 2) Newest decode_stage1(props, seg, topk=..., score_thr=..., iou_thr=...)
    try:
        return decode_stage1(props, seg, topk=topk, score_thr=score_thr, iou_thr=iou_thr)
    except TypeError:
        pass

    # 3) Older: decode_stage1(props, seg)
    try:
        return decode_stage1(props, seg)
    except TypeError:
        pass

    # 4) Very old: decode_stage1(seg, props)
    try:
        return decode_stage1(seg, props)
    except TypeError:
        pass

    # Final fallback: nothing decoded
    B = seg.shape[0]
    empty_boxes = [torch.empty((0,7), device=pts.device)] * B
    empty_scores = [torch.empty((0,), device=pts.device)] * B
    return empty_boxes, empty_scores

def export(cfg_path, ckpt_path, split, index, out_dir, score_thr=0.3, topk=100):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = KittiLiDARDataset(cfg["dataset"]["root"], split=split,
                           with_labels=(split == "training"), max_points=60000)
    sample = ds[index]
    pts = sample["points"].unsqueeze(0).to(device)   # (1,N,4)

    # Build model + load weights
    model = Stage1Model(
        in_ch=4, feat_dim=cfg["model"]["feat_dim"],
        bin_S=cfg["model"]["bin_S"], bin_delta=cfg["model"]["bin_delta"],
        yaw_bins=cfg["model"]["yaw_bins"], topk=cfg["nms"]["topk_test"]
    ).to(device).eval()

    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)

    with torch.no_grad():
        seg_logits, props = model(pts)  # seg_logits: (B,1,N)
        seg_prob = torch.sigmoid(seg_logits[0,0])   # (N,)
        # Print segmentation confidence stats
        sp = seg_prob
        thr_list = [0.05, 0.1, 0.2, 0.3]
        print(f"[dbg] seg min/mean/max = {float(sp.min()):.3f}/{float(sp.mean()):.3f}/{float(sp.max()):.3f}")
        print("[dbg] seg counts @thr:", ", ".join([f"{t:.2f}:{int((sp>t).sum())}" for t in thr_list]))

        # Try multiple decoder signatures with very lax thresholds
        boxes_b = scores_b = None
        try:
            boxes_b, scores_b = model.infer_boxes(
                pts, seg_logits, props,
                topk=max(1000, topk),         # keep many
                score_thr=min(0.0, score_thr if score_thr is not None else 0.0),
                iou_thr=0.99                  # effectively disable NMS
        )
        except TypeError:
            try:
                boxes_b, scores_b = decode_stage1(
                    props, seg_logits,
                    topk=max(1000, topk),
                    score_thr=min(0.0, score_thr if score_thr is not None else 0.0),
                    iou_thr=0.99
               )
            except TypeError:
            # Oldest signature
                boxes_b, scores_b = decode_stage1(props, seg_logits)

    boxes = boxes_b[0].detach().cpu().numpy() if boxes_b and len(boxes_b) else np.zeros((0,7))
    scores = scores_b[0].detach().cpu().numpy() if scores_b and len(scores_b) else np.zeros((0,))
    print(f"[dbg] decoded {boxes.shape[0]} boxes; score min/mean/max:",
          ("n/a" if scores.size==0 else f"{scores.min():.3f}/{scores.mean():.3f}/{scores.max():.3f}"))

    boxes  = boxes_b[0].detach().cpu().numpy() if len(boxes_b) else np.zeros((0,7))
    scores = scores_b[0].detach().cpu().numpy() if len(scores_b) else np.zeros((0,))

    # Colors: threshold sigmoid(seg) at 0.5
    pts_np = sample["points"].cpu().numpy()
    seg_mask = (torch.sigmoid(seg_logits)[0, 0] > 0.5).cpu().numpy()  # (N,)
    colors = np.zeros((pts_np.shape[0], 3), dtype=np.float32)
    colors[seg_mask]  = [1.0, 0.0, 0.0]      # red = foreground
    colors[~seg_mask] = [0.6, 0.6, 0.6]      # gray = background

    # Write outputs
    os.makedirs(out_dir, exist_ok=True)

    ply_points = os.path.join(out_dir, f"frame_{index:06d}.ply")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_np[:, :3])
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(ply_points, pcd)
    print(f"[export] saved {ply_points}")

    txt_boxes = os.path.join(out_dir, f"frame_{index:06d}_boxes.txt")
    with open(txt_boxes, "w") as f:
        for b, s in zip(boxes, scores):
            cx, cy, cz, l, w, h, yaw = b
            f.write(f"{cx} {cy} {cz} {l} {w} {h} {yaw} {s}\n")
    print(f"[export] saved {txt_boxes}")

    if boxes.shape[0] > 0:
        meshes = []
        for b, s in zip(boxes, scores):
            cx, cy, cz, l, w, h, yaw = b.tolist()
            sc = float(s)
            col = (0.2 + 0.8*sc, 0.3, 1.0 - 0.8*sc)  # low→blue, high→orange-ish
            meshes.append(_box_mesh(cx, cy, cz, l, w, h, yaw, color=col))
        merged = meshes[0]
        for m in meshes[1:]:
            merged += m
        ply_boxes = os.path.join(out_dir, f"frame_{index:06d}_boxes.ply")
        o3d.io.write_triangle_mesh(ply_boxes, merged)
        print(f"[export] saved {ply_boxes}")
    else:
        print("[export] no boxes to export")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="training")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--out_dir", default="exports")
    ap.add_argument("--score_thr", type=float, default=0.3)
    ap.add_argument("--topk", type=int, default=100)
    args = ap.parse_args()
    export(args.cfg, args.ckpt, args.split, args.index, args.out_dir,
           args.score_thr, args.topk)

if __name__ == "__main__":
    main()
