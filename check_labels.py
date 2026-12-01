import os
from collections import Counter
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("dataset")
root = parser.parse_args().dataset

count = Counter()
bad = []

for part in ["train", "valid", "test"]:
    label_dir = os.path.join(root, part, "labels")
    for name in os.listdir(label_dir):
        if not name.endswith(".txt"):
            continue
        path = os.path.join(label_dir, name)
        with open(path, "r") as f:
            for line_no, line in enumerate(f, 1):
                data = line.split()
                if len(data) != 5:
                    bad.append((name, line_no, "格式错误"))
                    continue
                try:
                    cls = int(data[0])
                    box = list(map(float, data[1:]))
                except ValueError:
                    bad.append((name, line_no, "数据格式错误"))
                    continue
                count[cls] += 1
                if cls not in range(6):
                    bad.append((name, line_no, "类别编号错误"))
                if any(x < 0 or x > 1 for x in box):
                    bad.append((name, line_no, "坐标超出范围"))
                if box[2] <= 0 or box[3] <= 0:
                    bad.append((name, line_no, "边界框尺寸错误"))

print("各类别标注数量：", dict(sorted(count.items())))
print("异常标注数量：", len(bad))
print("异常示例：", bad[:10])
