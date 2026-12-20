import torch
import torch.nn as nn


class ConvBNReLU6(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=None, g=1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return self.act(x)


class StarBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=4):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.dw1 = nn.Conv2d(
            dim, dim, kernel_size=5, stride=1, padding=2, groups=dim, bias=False
        )
        self.bn1 = nn.BatchNorm2d(dim)

        self.f1 = nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False)
        self.f2 = nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False)
        self.act = nn.ReLU6(inplace=True)

        self.g = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(dim)
        self.dw2 = nn.Conv2d(
            dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=False
        )

    def forward(self, x):
        shortcut = x
        x = self.bn1(self.dw1(x))
        # 两路都用同一份输入，只有第一路经过 ReLU6。
        x1 = self.act(self.f1(x))
        x2 = self.f2(x)
        x = x1 * x2
        x = self.bn2(self.g(x))
        x = self.dw2(x)
        return shortcut + x


class StarNetBackbone(nn.Module):
    def __init__(self, dims=(16, 32, 64, 128), depths=(1, 1, 1, 1)):
        super().__init__()
        self.stem = ConvBNReLU6(3, 8, k=3, s=2)

        self.stages = nn.ModuleList()
        in_c = 8
        for out_c, depth in zip(dims, depths):
            down = ConvBNReLU6(in_c, out_c, k=3, s=2)
            blocks = nn.Sequential()
            for _ in range(depth):
                blocks.append(StarBlock(out_c))
            self.stages.append(nn.Sequential(down, blocks))
            in_c = out_c

    def forward(self, x):
        x = self.stem(x)
        outs = []
        for stage in self.stages:
            x = stage(x)
            outs.append(x)
        return outs


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = StarNetBackbone().to(device).eval()
    x = torch.randn(1, 3, 640, 640, device=device)
    with torch.no_grad():
        feats = model(x)
    for i, f in enumerate(feats, 1):
        print(f"stage{i}: shape={tuple(f.shape)}")
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"StarNetBackbone Params: {params_m:.2f}M")
