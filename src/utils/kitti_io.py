# src/utils/kitti_io.py
import os, torch

def read_calib(calib_path):
    """
    Returns dict with keys: P2 (3x4), Tr_velo_to_cam (3x4) as torch.float32
    """
    vals = {}
    with open(calib_path, 'r') as f:
        for line in f:
            if ':' not in line: continue
            k, v = line.strip().split(':', 1)
            nums = [float(x) for x in v.strip().split()]
            if k in ('P2', 'P3'):
                vals[k] = torch.tensor(nums, dtype=torch.float32).reshape(3,4)
            if k in ('Tr_velo_to_cam', 'Tr_velo_cam'):
                vals['Tr_velo_to_cam'] = torch.tensor(nums, dtype=torch.float32).reshape(3,4)
            if k == 'R0_rect' or k == 'R_rect':
                vals['R0_rect'] = torch.tensor(nums, dtype=torch.float32).reshape(3,3)
    if 'Tr_velo_to_cam' not in vals:
        raise FileNotFoundError("Tr_velo_to_cam not found in calib file")
    return vals

def read_label2(label_path, classes=('Car','Pedestrian','Cyclist')):
    """
    Parse KITTI label_2 file. Returns tensors for selected classes.
    Fields per line: type trunc occl alpha bbox(4) dimensions(h,w,l) location(x,y,z) rotation_y
    """
    if not os.path.exists(label_path):
        return {k: torch.zeros((0,), dtype=torch.float32) for k in ['x','y','z','h','w','l','ry','cls_id']}
    xs, ys, zs, hs, ws, ls, rys, cls_ids = [], [], [], [], [], [], [], []
    cls_map = {c:i for i,c in enumerate(classes)}
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15: continue
            typ = parts[0]
            if typ not in cls_map: continue
            h, w, l = map(float, parts[8:11])
            x, y, z = map(float, parts[11:14])
            ry = float(parts[14])
            hs.append(h); ws.append(w); ls.append(l)
            xs.append(x); ys.append(y); zs.append(z); rys.append(ry); cls_ids.append(cls_map[typ])
    to_t = lambda a: torch.tensor(a, dtype=torch.float32)
    return {"x": to_t(xs), "y": to_t(ys), "z": to_t(zs),
            "h": to_t(hs), "w": to_t(ws), "l": to_t(ls),
            "ry": to_t(rys), "cls_id": torch.tensor(cls_ids, dtype=torch.long)}
