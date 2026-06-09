# 数据准备

本目录用于放置比赛提供的 Cora 数据文件，但开源仓库不直接提交原始数据。

请从计图挑战赛热身赛一页面下载数据，并放置为：

```text
data/cora.pkl
```

`cora.pkl` 应包含以下字段：

- `x`：节点特征，形状为 `[2708, 1433]`
- `y`：节点标签，形状为 `[2708]`
- `edge_index`：边列表，形状为 `[2, num_edges]`
- `train_mask`：训练集掩码
- `val_mask`：验证集掩码
- `test_mask`：测试集掩码
- `num_classes`：类别数
- `num_features`：特征维度
