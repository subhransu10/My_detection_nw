import torch.nn as nn

class MLP2d(nn.Module):
    def __init__(self, chs):
        super().__init__()
        layers = []
        for i in range(len(chs)-1):
            layers += [nn.Conv2d(chs[i], chs[i+1], 1, bias=False),
                       nn.BatchNorm2d(chs[i+1]),
                       nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):            # x: (B,C,H,W)
        return self.net(x)

class MLP1d(nn.Module):
    def __init__(self, chs):
        super().__init__()
        layers = []
        for i in range(len(chs)-1):
            layers += [nn.Conv1d(chs[i], chs[i+1], 1, bias=False),
                       nn.BatchNorm1d(chs[i+1]),
                       nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):            # x: (B,C,N)
        return self.net(x)
