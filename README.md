# 在 NEU-DET 上试了三种 YOLOv8n 轻量化改法

参考方明等的[《基于改进YOLOv8的轻量化皮革缺陷检测方法》](https://doi.org/10.19651/j.cnki.emt.2416795)。论文做的是皮革缺陷检测，这里换成了 NEU-DET 钢材表面缺陷数据集，部分结构也做了简化。

想弄清楚两个问题。主干、颈部和检测头分开改，哪一处对精度影响最大？三处一起改，模型能缩小多少？

## 五组测试结果

| 模型 | 参数量 (M) | GFLOPs | mAP50 (%) | mAP50-95 (%) |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n | 3.0120 | 8.1971 | 76.26 | 42.78 |
| 换 StarNet 主干 | 2.0902 | 5.8619 | 77.34 | 42.27 |
| 换 LSCD 检测头 | 2.3762 | 6.6330 | 71.63 | 40.71 |
| 颈部用 C2f_Star | 2.4628 | 7.0257 | 74.62 | 42.24 |
| 三处一起改 | 0.9349 | 3.1921 | 70.85 | 37.20 |

单换 StarNet 的 mAP50 最高，但 mAP50-95 比原版低了 0.51 个百分点。三处一起改，参数量少了约 69%，mAP50 下降了 5.41 个百分点。五组都只跑了一个随机种子，差距能不能重复出来还需要再测。

[实验记录和分类别结果](docs/reproduction_report.md) · [测试指标](results/test_metrics.csv) · [训练日志](results/)

![参数量和 mAP50 的关系](figures/accuracy_size.svg)

## 代码从哪里看

- [starnet_backbone.py](starnet_backbone.py) 里写了 StarBlock。看它怎么接到 YOLOv8n 上，可以从 [test_starnet_yolo.py](test_starnet_yolo.py) 的 `build_yolov8_starnet_model` 开始。
- [c2f_star.py](c2f_star.py) 换了颈部的四个 C2f，同时把隐藏通道比例调到 0.25。
- [lscd_head.py](lscd_head.py) 让三个尺度共用两层卷积。最后的分类层和回归层仍然分开。
- [full_model.py](full_model.py) 把这三处改动放在一起。[train_common.py](train_common.py) 里是五组共用的训练参数。

## 怎么跑

本地环境为 Windows、Python 3.11.13、PyTorch 2.8.0+cu128、Ultralytics 8.4.215，显卡为 RTX 5060 Laptop。先按设备安装 [PyTorch](https://pytorch.org/get-started/locally/)，然后在仓库根目录运行下面的命令。检查模型结构不需要数据集。

```bash
pip install -r requirements.txt
python full_model.py
```

六类缺陷，输入 640 × 640，检测输出形状应为 `(1, 10, 8400)`。要分开看三个模型，可以运行 `test_starnet_yolo.py`、`lscd_head.py` 和 `c2f_star.py`。

实验用的是 [NEU-DET 的 YOLO 格式导出版本](https://universe.roboflow.com/myproject-1pb3l/neu-det-ijntm)（v1）。把 [configs/data.example.yaml](configs/data.example.yaml) 复制到根目录并改名为 `data.yaml`，将 `path` 改为数据集的绝对路径。目录名和类别顺序要与配置一致。下面的检查命令把数据集放在当前目录下。

```bash
python check_labels.py NEU-DET.v1i.yolov8
python check_dataset.py NEU-DET.v1i.yolov8
python train_full_model.py --data data.yaml --epochs 3 --workers 0
```

默认用第 0 张显卡。只用 CPU 时在训练或评估命令后加 `--device cpu`。正式实验每组训练 100 轮，按需要单独运行。

```bash
python train_baseline_fair.py --data data.yaml
python train_ablation_starnet.py --data data.yaml
python train_ablation_lscd.py --data data.yaml
python train_ablation_c2f_star.py --data data.yaml
python train_full_model.py --data data.yaml
```

用实际生成的 `best.pt` 评估。调参时用 `--split val`，下面这条命令用的是测试集。

```bash
python evaluate.py --data data.yaml --weights runs/full_model_100/weights/best.pt --split test --name full_model_test
```

数据和权重没有放进仓库。自定义层由 Python 代码组装，单靠原版 YAML 无法重建。只加载来源可信的权重。

## 记录说明

代码和文档整理时使用了 AI 辅助。五份训练 CSV 已与原始日志核对，五个模型用原来的最佳权重在 180 张测试图上重新评估过。整理后的完整模型另用 32 张训练图和 16 张验证图试跑了 3 轮，没有重新训练五组 100 轮实验。
