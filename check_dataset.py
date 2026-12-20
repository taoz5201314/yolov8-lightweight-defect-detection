import cv2
import random
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("dataset")
ROOT = Path(parser.parse_args().dataset)
OUTPUT = Path("dataset_preview")
OUTPUT.mkdir(exist_ok=True)

NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

image_dir = ROOT / "train" / "images"
label_dir = ROOT / "train" / "labels"
images = sorted(image_dir.glob("*.*"))
if not images:
    raise SystemExit(f"找不到训练图片，请检查目录 {image_dir}")
random.seed(42)
samples = random.sample(images, min(12, len(images)))

saved = 0
for image_path in samples:
    image = cv2.imread(str(image_path))
    if image is None:
        continue
    label_path = label_dir / (image_path.stem + ".txt")
    if label_path.exists():
        with open(label_path, "r") as f:
            for line in f:
                data = line.split()
                if not data:
                    continue
                cls = int(data[0])
                x, y, w, h = map(float, data[1:])
                H, W = image.shape[:2]
                x1 = int((x - w / 2) * W)
                y1 = int((y - h / 2) * H)
                x2 = int((x + w / 2) * W)
                y2 = int((y + h / 2) * H)
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    image,
                    NAMES[cls],
                    (x1, max(y1 - 5, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                )
    if cv2.imwrite(str(OUTPUT / image_path.name), image):
        saved += 1

print("可视化完成")
print("图片数量:", saved)
print("保存位置:", OUTPUT)
