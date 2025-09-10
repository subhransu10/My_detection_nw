# tests/test_pointnet2_msg.py
import torch
from models.backbones.pointnet2_msg import PointNet2MSGBackbone

def test_forward_cpu():
    B, N = 2, 2048
    pts = torch.randn(B, N, 4)
    net = PointNet2MSGBackbone(in_ch=4)
    out = net(pts)
    assert out.shape == (B, 256, N)

def test_backbone_grad():
    import torch
    from models.backbones.pointnet2_msg import PointNet2MSGBackbone
    pts = torch.randn(1, 2048, 4, requires_grad=True)
    net = PointNet2MSGBackbone()
    out = net(pts).sum()
    out.backward()
    assert pts.grad is not None
