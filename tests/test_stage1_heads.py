# tests/test_stage1_heads.py
import torch
from models.stage1_model import Stage1Model

def test_heads():
    B, N = 2, 4096
    pts = torch.randn(B, N, 4)
    m = Stage1Model()
    seg, props = m(pts)
    assert seg.shape == (B,1,N)
    # spot-check a couple of fields
    assert "x_bins" in props and "yaw_bins" in props
    assert props["x_bins"].shape[-1] == N

def test_decode_nms_smoke():
    B, N = 1, 4096
    pts = torch.randn(B, N, 4)
    m = Stage1Model()
    seg, props = m(pts)
    boxes, scores = m.infer_boxes(pts, seg, props, iou_thr=0.85)
    assert len(boxes) == B and len(scores) == B
