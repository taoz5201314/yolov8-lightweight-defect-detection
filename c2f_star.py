import torch.nn as nn
from ultralytics.nn.modules import C2f
from ultralytics.nn.tasks import DetectionModel
from starnet_backbone import StarBlock

class C2f_Star(C2f):
    def __init__(self,c1,c2,n=1,e=0.5,mlp_ratio=4):
        super().__init__(c1,c2,n=n,shortcut=False,e=e)
        self.m = nn.ModuleList()
        for i in range(n):
            self.m.append(StarBlock(self.c,mlp_ratio=mlp_ratio))

def replace_neck(model):
    for idx in [12,15,18,21]:
        old = model.model[idx]
        c1 = old.cv1.conv.in_channels
        c2 = old.cv2.conv.out_channels
        new = C2f_Star(c1,c2,n=len(old.m),e=0.25,mlp_ratio=4)
        new.f, new.i, new.type = old.f, old.i, 'C2f_Star'
        new.np = sum(p.numel() for p in new.parameters())
        model.model[idx] = new
        print(f'Layer {idx}: {c1} -> {c2}')
    return model

def build_yolov8_c2f_star_model(nc=6):
    return replace_neck(DetectionModel('yolov8n.yaml',nc=nc,verbose=False))

if __name__ == '__main__':
    from inspect_models import inspect_model
    inspect_model(build_yolov8_c2f_star_model())
