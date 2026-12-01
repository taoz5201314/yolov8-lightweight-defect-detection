# Lightweight YOLOv8 for Surface Defect Detection

基于 StarNet、LSCD 与 C2f_Star 的轻量级表面缺陷检测论文近似复现。

本项目参考方明等《基于改进YOLOv8的轻量化皮革缺陷检测方法》（2025），在 NEU-DET 钢材表面缺陷数据集上实现三个改进模块，并进行基准实验、单模块消融及完整融合实验。由于数据集、模型配置和训练参数存在差异，项目定位为跨数据集近似复现，不宣称复现原论文精度或提出原创算法。

## 1. 实验结果

独立测试集包含 180 张图像及 392 个缺陷实例。所有模型以 640×640 输入、100 轮训练、相同优化器及随机种子进行比较。精度以百分比表示。

| 模型 | P (%) | R (%) | mAP50 (%) | mAP50:95 (%) | Params (M) | GFLOPs | Weights (MB) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 72.72 | 69.52 | 76.26 | 42.78 | 3.0120 | 8.1971 | 6.2582 | 361.47 |
| StarNet | 72.87 | 73.24 | 77.34 | 42.27 | 2.0902 | 5.8619 | 4.3883 | 469.15 |
| LSCD | 70.08 | 66.37 | 71.63 | 40.71 | 2.3762 | 6.6330 | 4.9688 | 423.22 |
| C2f_Star | 73.08 | 68.81 | 74.62 | 42.24 | 2.4628 | 7.0257 | 5.1634 | 392.21 |
| Full model | 61.06 | 70.50 | 70.85 | 37.20 | 0.9349 | 3.1921 | 2.0635 | 421.48 |

完整模型相对基准降低参数量约 68.96%、计算量约 61.06%、权重大小约 67.03%，mAP50 下降 5.41 个百分点。StarNet 单模块在当前单种子实验中取得最高测试集 mAP50，较基准提升 1.08 个百分点。FPS 为 batch=16 评估日志中的推理耗时倒数，仅作为批量推理吞吐量估算；未进行多次独立测速。参数量和 GFLOPs 采用模型融合前的统计口径。

![Accuracy versus size](figures/accuracy_size.svg)

![Validation curves](figures/validation_curves.svg)

## 2. 模型结构

- StarNet Backbone：以轻量 StarBlock 和逐级下采样替换原主干，保留 SPPF；四个 stage 通道为 16、32、64、128，stem 为 8 通道。
- C2f_Star Neck：保留 C2f 的分割、拼接和融合框架，将内部 Bottleneck 替换为 StarBlock；仅替换 Neck 的第 12、15、18、21 层，隐藏通道比例 0.25，扩展倍数 4。
- LSCD Head：各尺度先统一为 64 通道，再经过同一组 3×3 Conv/GN；回归使用每尺度 Scale，最终分类与回归卷积仍独立，属于对论文检测头的近似实现。

```mermaid
flowchart TD
    A[Input 640x640x3] --> B[StarNet Backbone]
    B --> C[C2f_Star Neck]
    C --> D[P3 / P4 / P5]
    D --> E[LSCD Head]
    E --> F[6-class predictions]
```

## 3. 文件说明

| 文件或目录 | 用途 |
|---|---|
| `check_dataset.py`, `check_labels.py` | 数据集可视化及标签检查 |
| `starnet_backbone.py` | StarBlock 与 StarNet 基础组件 |
| `test_starnet_yolo.py` | StarNet 主干集成与结构检查 |
| `lscd_head.py` | LSCD 检测头构建 |
| `c2f_star.py` | C2f_Star 模块及颈部替换 |
| `full_model.py` | 三模块融合 |
| `train_baseline_fair.py` | 随机初始化的公平基准 |
| `train_ablation_*.py` | 单模块消融训练 |
| `train_full_model.py` | 完整模型训练 |
| `train_common.py`, `evaluate.py` | 公共训练参数与评估入口 |
| `configs/` | 数据集配置模板 |
| `results/` | 五组原始训练 CSV 与汇总表 |
| `figures/` | 从实验数据生成的图表 |
| `docs/reproduction_report.md` | 简要复现技术报告 |

## 4. 环境与数据

实验环境：Windows，Python 3.11.13，PyTorch 2.8.0+cu128，Ultralytics 8.4.215，NVIDIA RTX 5060 Laptop GPU（约 8 GB 显存）。请按本机平台安装兼容的 PyTorch/CUDA，参考 [PyTorch](https://pytorch.org/get-started/locally/)，再安装项目依赖。

```bash
pip install -r requirements.txt
```

数据采用已转换为 YOLO 标注格式的 NEU-DET 数据集，共 6 类：crazing、inclusion、patches、pitted_surface、rolled-in_scale、scratches。原实验划分为 train 1259 张、valid 360 张、test 180 张。需使用同一数据划分才能直接比较结果。数据集与权重未随仓库分发，请自行取得合法数据，确认类别索引和数据集使用条件。

将 `configs/data.example.yaml` 复制为本地 `data.yaml`，将 `path` 改为实际数据集根目录；也可直接使用原实验的 data.yaml。检查标签：

```bash
python check_labels.py "NEU-DET.v1i.yolov8"
python check_dataset.py "NEU-DET.v1i.yolov8"
```

## 5. 运行方法

先检查模型输出与复杂度（预期推理输出为 1×10×8400）。

```bash
python test_starnet_yolo.py
python lscd_head.py
python c2f_star.py
python full_model.py
```

正式训练采用统一设置：epochs=100，batch=16，imgsz=640，SGD，lr0=0.01，lrf=0.01，momentum=0.937，weight_decay=0.0005，cos_lr=True，warmup_epochs=3，close_mosaic=10，pretrained=False，seed=42，deterministic=True，patience=0，workers=4。

```bash
python train_baseline_fair.py --data data.yaml
python train_ablation_starnet.py --data data.yaml
python train_ablation_lscd.py --data data.yaml
python train_ablation_c2f_star.py --data data.yaml
python train_full_model.py --data data.yaml
```

调试示例：`python train_full_model.py --data data.yaml --epochs 3 --workers 0`。

评估训练后实际生成的 `best.pt`，按实际输出目录调整路径：

```bash
python evaluate.py --data data.yaml --weights runs/full_model_100/weights/best.pt --split test --name full_model_test
```

自定义模块通过 Python 构造网络；原版 YAML 不完整描述自定义结构。普通 YAML 重建或断点续训未验证。仅加载可信的模型权重。

## 6. 结论与后续方向

本实验验证了三类结构改进在当前钢材数据集上的轻量化效果。完整模型的复杂度显著下降，同时精度损失较明显，尤其是龟裂和氧化铁皮。可能原因包括过度压缩和多模块交互，需通过双模块组合、通道宽度实验及多随机种子重复实验验证。现有测试集已用于最终比较，后续模型选择应以验证集为依据；若需无偏最终评估，应保留新的未参与决策的测试数据。

## 7. 版本、来源与限制

- 本仓库整理版根据对话中的最终结构代码重建，训练与评估入口经过路径参数化。五组训练 CSV 保留原始上传数据，测试汇总来自实际控制台输出；图表由这些数据生成。整理后的代码仅进行了静态语法检查，尚未重新进行 GPU 训练或与本地最终文件逐字核对。建议发布前用已成功训练的本地版本核对或替换对应源代码，并执行一次 3 轮调试。
- `results/validation_peak_map50_95.csv` 按每组 CSV 的最高验证集 mAP50:95 提取同轮指标；不等同于重新加载 best.pt 的评估结果。
- 目前仅有 seed=42 的单次实验；不同设备与版本可能影响精度和测速。
- 参考：方明等，《基于改进YOLOv8的轻量化皮革缺陷检测方法》，2025。DOI: [10.19651/j.cnki.emt.2416795](https://doi.org/10.19651/j.cnki.emt.2416795)。框架：[Ultralytics](https://github.com/ultralytics/ultralytics)。
- 本整理版尚未设置独立开源许可证。公开前请确认代码和所依赖框架的许可义务（Ultralytics 提供 AGPL-3.0 等许可选项），以及数据和论文的分发权限。未附原论文 PDF、数据集、模型权重或第三方素材。
