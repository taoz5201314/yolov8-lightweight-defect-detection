import argparse
from pathlib import Path
from ultralytics.models.yolo.detect import DetectionTrainer

ROOT = Path(__file__).resolve().parent


def run(trainer_cls, name):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to dataset data.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default=str(ROOT / "runs"))
    args = parser.parse_args()
    close_mosaic = 10
    if args.epochs < 10:
        close_mosaic = 0
    if args.epochs != 100:
        name += "_debug"

    overrides = dict(
        model="yolov8n.yaml",
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=640,
        batch=16,
        device=args.device,
        workers=args.workers,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        pretrained=False,
        cos_lr=True,
        warmup_epochs=3,
        close_mosaic=close_mosaic,
        patience=0,
        seed=args.seed,
        deterministic=True,
        project=args.project,
        name=name,
        val=True,
        save=True,
        plots=True,
    )
    trainer = trainer_cls(overrides=overrides)
    trainer.train()
