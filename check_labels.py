import math
from pathlib import Path
from collections import Counter
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("dataset")
root = Path(parser.parse_args().dataset)

count = Counter()
bad = []

for part in ["train", "valid", "test"]:
    label_dir = root / part / "labels"
    if not label_dir.is_dir():
        raise SystemExit(f"找不到标签目录 {label_dir}")
    for path in sorted(label_dir.glob("*.txt")):
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                row = line.split()
                if not row:
                    continue
                where = f"{part}/{path.name} 第 {line_no} 行"
                if len(row) != 5:
                    bad.append((where, "应有五列"))
                    continue
                try:
                    cls = int(row[0])
                    x, y, w, h = map(float, row[1:])
                except ValueError:
                    bad.append((where, "数字格式错误"))
                    continue
                if cls not in range(6):
                    bad.append((where, "类别编号错误"))
                elif not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h)):
                    bad.append((where, "坐标超出范围"))
                elif w == 0 or h == 0:
                    bad.append((where, "框的宽高必须大于零"))
                else:
                    count[cls] += 1

print("各类别有效标注数量：", dict(sorted(count.items())))
print("异常标注数量：", len(bad))
print("异常示例：", bad[:10])
