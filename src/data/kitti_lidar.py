# src/data/kitti_lidar.py
import os, glob, numpy as np, torch
from torch.utils.data import Dataset
from ..utils.kitti_io import read_calib, read_label2
from ..utils.geometry import cam_boxes_to_lidar, point_in_3d_box

class KittiLiDARDataset(Dataset):
    def __init__(self, root, split='training', with_labels=True, max_points=None):
        """
        root: KITTI root containing training/ and testing/
        split: 'training' or 'testing'
        with_labels: True for training split with label_2
        max_points: if set, randomly downsample to this many points per frame
        """
        self.root = root
        self.split = split
        self.with_labels = with_labels and split == 'training'
        self.max_points = max_points

        self.velo_dir = os.path.join(root, split, 'velodyne')
        self.calib_dir = os.path.join(root, split, 'calib')
        self.label_dir = os.path.join(root, 'training', 'label_2')  # testing has no labels

        self.ids = sorted([os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(self.velo_dir, '*.bin'))])

    def __len__(self):
        return len(self.ids)

    def _load_points(self, idx):
        path = os.path.join(self.velo_dir, f'{idx}.bin')
        pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)  # (N,4): x,y,z,intensity
        if self.max_points is not None and pts.shape[0] > self.max_points:
            choice = np.random.choice(pts.shape[0], self.max_points, replace=False)
            pts = pts[choice]
        return torch.from_numpy(pts.copy())  # (N,4) float32

    def __getitem__(self, i):
        idx = self.ids[i]
        pts = self._load_points(idx)  # (N,4)
        out = {"points": pts}

        if self.with_labels:
            calib = read_calib(os.path.join(self.calib_dir, f'{idx}.txt'))
            labels_cam = read_label2(os.path.join(self.label_dir, f'{idx}.txt'))

            # Safe-guard: if there are no labels, return all-background targets
            if labels_cam["x"].numel() == 0:
                N = pts.shape[0]
                fg = torch.zeros(N, dtype=torch.long)
                zeros = torch.zeros(N, dtype=torch.float32)
                out["targets"] = {"fg": fg, "cx": zeros, "cy": zeros, "cz": zeros,
                                  "yaw": zeros, "h": zeros, "w": zeros, "l": zeros}
                out["meta"] = {"idx": idx}
                return out

            # Camera -> LiDAR boxes
            boxes_lidar, _ = cam_boxes_to_lidar(calib['Tr_velo_to_cam'], labels_cam)

            N = pts.shape[0]
            fg = torch.zeros(N, dtype=torch.long)
            cx = torch.zeros(N); cy = torch.zeros(N); cz = torch.zeros(N)
            yaw = torch.zeros(N); h  = torch.zeros(N); w  = torch.zeros(N); l = torch.zeros(N)

            # Assign per-point targets using first matching box (greedy)
            M = boxes_lidar["cx"].numel()
            if M > 0:
                P = pts[:, :3]  # (N,3)
                for j in range(M):
                    # fetch GT box j
                    cx_j  = boxes_lidar["cx"][j]
                    cy_j  = boxes_lidar["cy"][j]
                    cz_j  = boxes_lidar["cz"][j]
                    w_j   = boxes_lidar["w"][j]
                    l_j   = boxes_lidar["l"][j]
                    h_j   = boxes_lidar["h"][j]
                    yaw_j = boxes_lidar["yaw"][j]

                    # --- dilation for assignment only (robust FG labeling) ---
                    assign_w = w_j + 0.2
                    assign_l = l_j + 0.2

                    mask = point_in_3d_box(
                        P,
                        cx_j, cy_j, cz_j,
                        assign_w, assign_l, h_j,
                        yaw_j,
                    )
                    # fill only where not already assigned
                    new_idx = (~fg.bool()) & mask
                    fg[new_idx]  = 1
                    cx[new_idx]  = cx_j
                    cy[new_idx]  = cy_j
                    cz[new_idx]  = cz_j
                    yaw[new_idx] = yaw_j
                    h[new_idx]   = h_j
                    w[new_idx]   = w_j
                    l[new_idx]   = l_j

            out["targets"] = {
                "fg": fg, "cx": cx, "cy": cy, "cz": cz,
                "yaw": yaw, "h": h, "w": w, "l": l
            }
            out["meta"] = {"idx": idx}
        else:
            out["targets"] = None
            out["meta"] = {"idx": idx}
        return out

