import math
import torch
import torch.nn as nn
from ultralytics.nn.modules import Detect
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import initialize_weights


class ConvGN(nn.Module):
    def __init__(self, in_c, out_c, k=3):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, stride=1, padding=k // 2, bias=False)
        self.gn = nn.GroupNorm(16, out_c)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.gn(x)
        return self.act(x)


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return x * self.scale


class LSCD(Detect):
    def __init__(self, nc=6, hidden=64, reg_max=16, ch=(64, 128, 256)):
        super().__init__(nc=nc, reg_max=reg_max, ch=ch)
        self.stems = nn.ModuleList()
        for c in ch:
            self.stems.append(ConvGN(c, hidden, k=1))
        self.share_conv = nn.Sequential(
            ConvGN(hidden, hidden, k=3), ConvGN(hidden, hidden, k=3)
        )
        self.cv2 = nn.ModuleList()
        self.cv3 = nn.ModuleList()
        for _ in ch:
            self.cv2.append(
                nn.Sequential(nn.Conv2d(hidden, 4 * self.reg_max, 1), Scale())
            )
            self.cv3.append(nn.Sequential(nn.Conv2d(hidden, nc, 1)))

    def forward(self, x):
        features = []
        for i in range(self.nl):
            # 各自转成 64 通道，再走同一组卷积。最后的预测层按尺度分开。
            feature = self.stems[i](x[i])
            feature = self.share_conv(feature)
            features.append(feature)
        return super().forward(features)

    def bias_init(self):
        with torch.no_grad():
            for i in range(self.nl):
                self.cv2[i][0].bias.fill_(1.0)
                stride = float(self.stride[i])
                self.cv3[i][0].bias.fill_(math.log(5 / self.nc / (640 / stride) ** 2))


def replace_head(model, nc):
    old = model.model[-1]
    new = LSCD(nc=nc, hidden=64, reg_max=old.reg_max, ch=(64, 128, 256))
    new.f = old.f
    new.i = old.i
    new.type = "LSCD"
    new.np = sum(p.numel() for p in new.parameters())
    new.stride = old.stride.clone()
    new.bias_init()
    model.model[-1] = new
    model.stride = new.stride
    return model


def build_yolov8_lscd_model(nc=6):
    model = DetectionModel("yolov8n.yaml", nc=nc, verbose=False)
    replace_head(model, nc)
    initialize_weights(model)
    return model


if __name__ == "__main__":
    from inspect_models import inspect_model

    inspect_model(build_yolov8_lscd_model())
