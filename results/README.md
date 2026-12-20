# 实验数据

- 五份 `*_training.csv` 各有 100 轮，和本地训练目录下的 results.csv 一致。
- `test_metrics.csv` 记录每组最佳权重在测试集上的结果。P、R 和 mAP 使用 0 到 1 的小数。FPS 由 batch 为 16 时的平均每图耗时估算。
- `validation_peak_map50_95.csv` 取每组验证集 mAP50-95 最高的那一行，其他指标来自同一轮。
