# src/utils/geometry.py
import torch

def rotation_y(ry):
    """Yaw around camera Y-axis (KITTI camera coords)."""
    c, s = torch.cos(ry), torch.sin(ry)
    R = torch.zeros(ry.shape + (3, 3), device=ry.device, dtype=ry.dtype)
    R[..., 0, 0] =  c; R[..., 0, 2] =  s
    R[..., 1, 1] =  1
    R[..., 2, 0] = -s; R[..., 2, 2] =  c
    return R

def camera_box3d_to_corners(h, w, l, ry, x, y, z):
    """
    KITTI 3D boxes are (h,w,l) with center at bottom (x,y,z) in CAM coords, yaw ry about Y.
    Returns corners (8,3) in cam frame for each box (vectorized over M).
    """
    # local corners in box frame (x-right, y-down, z-forward in cam)
    # NOTE: KITTI camera coords: x right, y down, z forward; y center at bottom => y range [-h, 0]
    x_c = torch.tensor([ l/2,  l/2, -l/2, -l/2,  l/2,  l/2, -l/2, -l/2], device=x.device, dtype=x.dtype).T
    y_c = torch.tensor([ 0.0,  0.0,  0.0,  0.0, -h, -h, -h, -h], device=x.device, dtype=x.dtype).T
    w2  = (w/2)
    z_c = torch.stack([ w2, -w2, -w2,  w2,  w2, -w2, -w2,  w2], dim=-1)

    # rotate around Y
    R = rotation_y(ry)                  # (...,3,3)
    corners = torch.stack([x_c, y_c, z_c], dim=-1)  # (...,8,3)
    corners = torch.einsum('...ij,...kj->...ki', R, corners)  # (...,8,3)

    # translate to cam center
    center = torch.stack([x, y, z], dim=-1)[..., None, :]     # (...,1,3)
    return corners + center                                   # (...,8,3)

def transform_points(P, pts):
    """Apply 3x4 or 4x4 matrix P to Nx3 points (homogeneous). Returns Nx3."""
    if P.shape[-2:] == (3,4):
        ones = torch.ones((*pts.shape[:-1], 1), device=pts.device, dtype=pts.dtype)
        ph = torch.cat([pts, ones], dim=-1)
        out = torch.matmul(ph, P.transpose(-1, -2))
        return out
    elif P.shape[-2:] == (4,4):
        ones = torch.ones((*pts.shape[:-1], 1), device=pts.device, dtype=pts.dtype)
        ph = torch.cat([pts, ones], dim=-1)
        out = torch.matmul(ph, P.transpose(-1, -2))
        return out[..., :3]
    else:
        raise ValueError("P must be 3x4 or 4x4")

def cam_boxes_to_lidar(Tr_velo_to_cam, boxes_cam):
    """
    Convert camera-frame boxes to LiDAR frame centers + yaw.
    boxes_cam dict with tensors (M,): x,y,z,h,w,l,ry
    Tr_velo_to_cam: (3,4) mapping velodyne->camera. We need its inverse to map cam->velo.
    """
    # make 4x4
    T = torch.eye(4, device=Tr_velo_to_cam.device, dtype=Tr_velo_to_cam.dtype)
    T[:3, :4] = Tr_velo_to_cam
    T_inv = torch.inverse(T)  # cam->velo

    M = boxes_cam["x"].shape[0]
    if M == 0:
        return {k: v.new_zeros((0,)) for k,v in boxes_cam.items()}, T_inv

    centers_cam = torch.stack([boxes_cam["x"], boxes_cam["y"], boxes_cam["z"]], dim=-1)  # (M,3)
    centers_velo = transform_points(T_inv, centers_cam)                                   # (M,3)
    # yaw in LiDAR: rotate yaw by extrinsic yaw part; approximate using only ry (since KITTI ry is about Y in cam)
    # Convert to BEV yaw in LiDAR by rotating the forward axis; simplest: rotate unit z-axis and take atan2 in velo XY.
    ry = boxes_cam["ry"]
    # direction in cam frame for yaw ry (unit forward along box l-axis): [0, 0, 1] rotated by R_y(ry)
    dir_cam = torch.stack([torch.sin(ry), torch.zeros_like(ry), torch.cos(ry)], dim=-1)  # (M,3)
    dir_velo = transform_points(T_inv, centers_cam + dir_cam) - centers_velo             # (M,3)
    yaw_velo = torch.atan2(dir_velo[:,1], dir_velo[:,0])                                 # atan2(y, x) in LiDAR XY (x-forward, y-left)

    out = {
        "cx": centers_velo[:,0], "cy": centers_velo[:,1], "cz": centers_velo[:,2],
        "h": boxes_cam["h"], "w": boxes_cam["w"], "l": boxes_cam["l"],
        "yaw": yaw_velo
    }
    return out, T_inv

def point_in_bev_box(points_xy, cx, cy, w, l, yaw):
    """
    points_xy: (N,2) in LiDAR XY plane; box center/yaw in LiDAR; yaw rotates box l-axis from x-axis.
    Returns mask (N,) whether point lies inside rotated rectangle in BEV.
    """
    # translate
    dx = points_xy[:,0] - cx
    dy = points_xy[:,1] - cy
    c, s = torch.cos(-yaw), torch.sin(-yaw)  # rotate points by -yaw into box frame
    x_local =  c*dx - s*dy
    y_local =  s*dx + c*dy
    return (x_local.abs() <= l/2) & (y_local.abs() <= w/2)

def point_in_3d_box(points, cx, cy, cz, w, l, h, yaw, z_center_is_middle=False):
    """
    points: (N,3) LiDAR; KITTI boxes' center z is at ground? In LiDAR z-up; we’ll assume cy is lateral (Y), cz vertical (Z).
    For simplicity we treat vertical extent symmetric around cz if z_center_is_middle, else bottom at cz - h/2.
    """
    bev_mask = point_in_bev_box(points[:, :2], cx, cy, w, l, yaw)
    if z_center_is_middle:
        z_mask = (points[:,2] >= cz - h/2) & (points[:,2] <= cz + h/2)
    else:
        # If cz is at box center in LiDAR (common): use ±h/2
        z_mask = (points[:,2] >= cz - h/2) & (points[:,2] <= cz + h/2)
    return bev_mask & z_mask
