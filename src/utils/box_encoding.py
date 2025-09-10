# src/utils/box_encoding.py
import torch, math

def make_center_bins(S=3.0, delta=0.5):
    n_bins = int((2*S)/delta)
    return n_bins, S, delta

def encode_center_bins(px, pz, cx, cz, S=3.0, delta=0.5):
    # px,pz: point coords; cx,cz: GT box center
    bx = torch.clamp(((cx - px + S)/delta).floor().long(), 0, int((2*S)/delta)-1)
    bz = torch.clamp(((cz - pz + S)/delta).floor().long(), 0, int((2*S)/delta)-1)
    rx = ( (cx - px + S) - (bx*delta + delta/2.0) ) / delta
    rz = ( (cz - pz + S) - (bz*delta + delta/2.0) ) / delta
    return bx, bz, rx, rz

def encode_yaw_bins(theta, theta_gt, n_bins=12):
    # angles in radians; map to [0, 2π), then to bins
    two_pi = 2*math.pi
    d = (theta_gt - theta + two_pi) % two_pi   # relative angle
    bin_size = two_pi / n_bins
    b = torch.clamp((d / bin_size).floor().long(), 0, n_bins-1)
    r = ( (d - (b*bin_size + bin_size/2.0)) ) * (2.0/bin_size)  # residual in [-1,1]
    return b, r
