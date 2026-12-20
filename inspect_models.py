import torch
from ultralytics.utils.torch_utils import get_flops


def inspect_model(model):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    with torch.no_grad():
        output = model(torch.randn(1, 3, 640, 640, device=device))
    if isinstance(output, (list, tuple)):
        output = output[0]
    print("Output:", tuple(output.shape))
    print("Params (M):", sum(p.numel() for p in model.parameters()) / 1e6)
    print("GFLOPs:", get_flops(model, imgsz=640))
