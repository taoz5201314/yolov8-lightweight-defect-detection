import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules import C2f, SPPF
from ultralytics.nn.tasks import DetectionModel
from starnet_backbone import ConvBNReLU6, StarBlock

def build_yolov8_starnet_model(nc=6):
    yolo = YOLO('yolov8n.yaml')
    model = DetectionModel(yolo.model.yaml, nc=nc, verbose=False)
    yolo.model = model
    layers = [ConvBNReLU6(3,8,k=3,s=2), ConvBNReLU6(8,16,k=3,s=2),
              StarBlock(16,mlp_ratio=4), ConvBNReLU6(16,32,k=3,s=2),
              StarBlock(32,mlp_ratio=4), ConvBNReLU6(32,64,k=3,s=2),
              StarBlock(64,mlp_ratio=4), ConvBNReLU6(64,128,k=3,s=2),
              StarBlock(128,mlp_ratio=4), SPPF(128,128,k=5)]
    neck = list(model.model.children())[10:]
    neck[2] = C2f(192,128,n=1,shortcut=False)
    neck[5] = C2f(160,64,n=1,shortcut=False)
    neck[11] = C2f(256,256,n=1,shortcut=False)
    f_list = [-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,[-1,6],-1,-1,[-1,4],-1,-1,[-1,12],-1,-1,[-1,9],-1,[15,18,21]]
    modules = layers + neck
    for idx,(m,f) in enumerate(zip(modules,f_list)):
        m.f = f
        m.i = idx
        m.type = m.__class__.__name__
        m.np = sum(p.numel() for p in m.parameters())
    model.model = nn.Sequential(*modules)
    model.save = [4,6,9,12,15,18,21]
    return yolo, model

if __name__ == '__main__':
    from inspect_models import inspect_model
    inspect_model(build_yolov8_starnet_model()[1])
