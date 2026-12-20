import argparse
from pathlib import Path
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

# 旧权重里的自定义层需要能按原模块名加载。
from starnet_backbone import ConvBNReLU6, StarBlock
from c2f_star import C2f_Star
from lscd_head import ConvGN, Scale, LSCD


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--name", default="evaluation")
    args = parser.parse_args()
    weights = Path(args.weights).resolve()
    model = YOLO(str(weights))
    params = sum(p.numel() for p in model.model.parameters())
    flops = get_flops(model.model, imgsz=640)
    size = weights.stat().st_size / 1e6
    metrics = model.val(
        data=str(Path(args.data).resolve()),
        split=args.split,
        imgsz=640,
        batch=16,
        device=args.device,
        workers=0,
        project=str(Path("runs").resolve()),
        name=args.name,
        plots=True,
    )
    print(f"Precision: {metrics.box.mp:.4f} | Recall: {metrics.box.mr:.4f}")
    print(f"mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")
    print(f"Params: {params/1e6:.4f}M | GFLOPs: {flops:.4f} | MB: {size:.4f}")
    speed = metrics.speed
    infer = speed["inference"]
    total = speed["preprocess"] + infer + speed["postprocess"]
    print("Speed (ms/image):", speed)
    if infer > 0:
        print(f"Batch inference throughput: {1000/infer:.2f} FPS")
    if total > 0:
        print(f"Batch processing throughput: {1000/total:.2f} FPS")


if __name__ == "__main__":
    main()
