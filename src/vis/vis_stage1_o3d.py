# src/vis/vis_stage1_o3d.py
import os, argparse, yaml
import numpy as np
import torch
import open3d as o3d

from ..data.kitti_lidar import KittiLiDARDataset
from ..models.stage1_model import Stage1Model
from ..models.decoding import decode_stage1

# -------------------- helpers --------------------

def box_to_lineset(cx, cy, cz, w, l, h, yaw, color=(1.0, 0.6, 0.0)):
    """
    Build an Open3D LineSet for an oriented 3D box in LiDAR coords.
    center=(cx,cy,cz), size=(l,w,h), yaw around +Z.
    """
    c = np.array([cx, cy, cz], dtype=np.float32)
    # half sizes (note: extent order is [l, w, h])
    hl, hw, hh = l * 0.5, w * 0.5, h * 0.5
    # corners in a local frame (x->forward, y->left, z->up)
    corners = np.array([
        [ hl,  hw,  hh], [ hl, -hw,  hh], [-hl, -hw,  hh], [-hl,  hw,  hh],
        [ hl,  hw, -hh], [ hl, -hw, -hh], [-hl, -hw, -hh], [-hl,  hw, -hh],
    ], dtype=np.float32)
    # rotate around z
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0],
                  [s,  c, 0.0],
                  [0.0, 0.0, 1.0]], dtype=np.float32)
    corners = (corners @ R.T) + c

    lines = np.array([
        [0,1],[1,2],[2,3],[3,0],  # top
        [4,5],[5,6],[6,7],[7,4],  # bottom
        [0,4],[1,5],[2,6],[3,7],  # sides
    ], dtype=np.int32)

    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(corners),
        lines=o3d.utility.Vector2iVector(lines),
    )
    col = np.array(color, dtype=np.float32).reshape(1,3)
    ls.colors = o3d.utility.Vector3dVector(np.tile(col, (lines.shape[0],1)))
    return ls


def points_to_o3d_pcd(points, seg=None, voxel_size=None):
    """points: (N,4) tensor. seg: (N,) bool/0-1 tensor or None."""
    pts = points.detach().cpu().numpy()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts[:, :3])

    if seg is not None:
        seg = seg.detach().cpu().numpy().astype(bool)
        colors = np.zeros((pts.shape[0], 3), dtype=np.float32)
        colors[seg]  = [1.0, 0.0, 0.0]   # red = FG
        colors[~seg] = [0.6, 0.6, 0.6]   # gray = BG
    else:
        colors = np.tile([0.5, 0.5, 0.5], (pts.shape[0], 1)).astype(np.float32)

    pcd.colors = o3d.utility.Vector3dVector(colors)

    if voxel_size:
        pcd = pcd.voxel_down_sample(float(voxel_size))

    return pcd


def draw_interactive(geoms):
    try:
        o3d.visualization.draw_geometries(
            geoms, window_name="Stage-1 proposals", point_show_normal=False
        )
        return True
    except Exception as e:
        print(f"[warn] Open3D interactive draw failed: {e}")
        return False


def draw_offscreen(geoms, outfile, bg=(0, 0, 0, 1), size=(1280, 960)):
    w, h = size
    renderer = o3d.visualization.rendering.OffscreenRenderer(w, h)

    # scene + lighting
    renderer.scene.set_lighting(
        o3d.visualization.rendering.Open3DScene.LightingProfile.NO_SHADOWS,
        (0, 0, 0),
    )
    renderer.scene.set_background(np.array(bg, dtype=np.float32))

    # add
    for g in geoms:
        name = f"geom_{id(g)}"
        mat = o3d.visualization.rendering.MaterialRecord()
        if isinstance(g, o3d.geometry.PointCloud):
            mat.shader = "defaultUnlit"
        else:
            mat.shader = "defaultUnlit"
        renderer.scene.add_geometry(name, g, mat)

    # camera
    bounds = renderer.scene.bounding_box
    center = bounds.get_center()
    extent = np.linalg.norm(bounds.get_max_bound() - bounds.get_min_bound()) + 1e-3
    eye = center + np.array([0.0, -1.5 * extent, 0.8 * extent], dtype=np.float32)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    renderer.scene.camera.look_at(center, eye, up)

    img = renderer.render_to_image()
    o3d.io.write_image(outfile, img)
    print(f"[info] saved {outfile}")

# -------------------- main viz --------------------

def visualize(cfg_path, ckpt_path, split, index, voxel_ds, score_thr, topk,
              cpu=False, offscreen=False, out_png=None):

    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cpu" if cpu or (not torch.cuda.is_available()) else "cuda")

    # dataset sample
    max_pts = cfg["dataset"].get("max_points", 80000)
    ds = KittiLiDARDataset(
        cfg["dataset"]["root"],
        split=split,
        with_labels=(split == "training"),
        max_points=max_pts,
    )
    sample = ds[index]
    pts = sample["points"].unsqueeze(0).to(device)  # (1,N,4)

    # model
    feat  = cfg["model"]["feat_dim"]
    S     = cfg["model"]["bin_S"]
    dlt   = cfg["model"]["bin_delta"]
    yawb  = cfg["model"]["yaw_bins"]
    iou_n = cfg["nms"].get("test_iou", 0.80)

    model = Stage1Model(
        in_ch=4, feat_dim=feat, bin_S=S, bin_delta=dlt, yaw_bins=yawb,
        topk=cfg["nms"]["topk_test"]
    ).to(device).eval()

    # ckpt
    print(f"[info] loading {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)

    with torch.no_grad():
        seg_logits, props = model(pts)          # seg_logits: (1,1,N)
        seg_prob = torch.sigmoid(seg_logits)[0,0]  # (N,)
        seg_mask = seg_prob > 0.5

        # decode proposals (handle old/new signatures)
        boxes_b, scores_b = [], []
        try:
            boxes_b, scores_b = model.infer_boxes(
                pts, seg_logits, props, topk=topk, score_thr=score_thr, iou_thr=iou_n
            )
        except TypeError:
            try:
                boxes_b, scores_b = decode_stage1(
                    props, seg_logits, topk=topk, score_thr=score_thr, iou_thr=iou_n
                )
            except TypeError:
                boxes_b, scores_b = decode_stage1(props, seg_logits, iou_thr=iou_n)

    boxes  = boxes_b[0].cpu() if len(boxes_b) else torch.zeros((0, 7))
    scores = scores_b[0].cpu() if len(scores_b) else torch.zeros((0,))
    print(f"[info] decoded {boxes.shape[0]} boxes (min score={float(scores.min()) if scores.numel() else 'n/a'})")

    # geometries (NOTE: pass seg correctly and voxel_size by name)
    pcd = points_to_o3d_pcd(sample["points"], seg=seg_mask, voxel_size=voxel_ds)
    geoms = [pcd]

    for i in range(boxes.shape[0]):
        sc = float(scores[i]) if scores.numel() else 0.5
        col = (0.1 + 0.9 * sc, 0.2, 1.0 - 0.8 * sc)  # purple→orange
        cx, cy, cz, l, w, h, yaw = boxes[i].tolist()
        geoms.append(box_to_lineset(cx, cy, cz, w, l, h, yaw, color=col))

    # render
    if offscreen or out_png:
        outfile = out_png or f"vis_{split}_{index:06d}.png"
        draw_offscreen(geoms, outfile=outfile)
    else:
        ok = draw_interactive(geoms)
        if not ok:
            print("[hint] If the window hangs, try: "
                  "LIBGL_ALWAYS_SOFTWARE=1 python -m src.vis.vis_stage1_o3d ... "
                  "--offscreen --save_png out.png")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="training", choices=["training","testing"])
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--voxel_ds", type=float, default=0.15)
    ap.add_argument("--score_thr", type=float, default=None)
    ap.add_argument("--topk", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--offscreen", action="store_true")
    ap.add_argument("--save_png", type=str, default=None)
    args = ap.parse_args()

    visualize(
        cfg_path=args.cfg,
        ckpt_path=args.ckpt,
        split=args.split,
        index=args.index,
        voxel_ds=args.voxel_ds,
        score_thr=args.score_thr,
        topk=args.topk,
        cpu=args.cpu,
        offscreen=args.offscreen or (args.save_png is not None),
        out_png=args.save_png,
    )

if __name__ == "__main__":
    main()
