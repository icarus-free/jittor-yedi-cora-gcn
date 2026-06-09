# jittor-yedi-cora-gcn

第六届计图人工智能挑战赛热身赛一：基于引用网络的论文分类任务。

本项目使用计图（Jittor）实现一个两层 GCN 模型，在 Cora 引用网络数据集上进行节点分类，并生成比赛提交所需的 `result.json`。

## 队伍信息

- 战队名：yedi
- 项目名：cora-gcn
- 仓库名：jittor-yedi-cora-gcn
- 赛题：热身赛一，基于引用网络的论文分类任务

## 运行环境

推荐使用 Docker 运行，避免本地依赖差异。

- Docker
- 镜像：`jittor/jittor`
- Python：镜像内置 `python3.7`
- 深度学习框架：Jittor

本项目不依赖 `JittorGeometric`，GCN 的图卷积通过 Jittor 矩阵乘法实现。

## 文件结构

```text
.
├── data/
│   └── cora.pkl
├── gcn.py
├── result.json
├── result.zip
├── Dockerfile
└── README.md
```

其中：

- `gcn.py`：训练、验证、预测和生成提交文件的主程序。
- `data/cora.pkl`：比赛提供的 Cora 数据集文件。
- `result.json`：测试集预测结果。
- `result.zip`：提交到平台的压缩包，包含 `gcn.py` 和 `result.json`。

## 运行方式

在本目录下执行：

```bash
docker run --rm -v "%cd%:/workspace" -w /workspace jittor/jittor python3.7 gcn.py
```

如果在 Linux 或 macOS 上运行，可以使用：

```bash
docker run --rm -v "$PWD:/workspace" -w /workspace jittor/jittor python3.7 gcn.py
```

程序运行完成后会生成：

```text
result.json
```

然后可以打包提交：

```powershell
Compress-Archive -LiteralPath gcn.py,result.json -DestinationPath result.zip -Force
```

## 方法说明

本项目实现的是两层 GCN：

1. 对节点特征做行归一化。
2. 根据 `edge_index` 构建无向邻接矩阵，并加入自环。
3. 使用 GCN 常见的归一化形式：

```text
A_hat = D^(-1/2) A D^(-1/2)
```

4. 每层图卷积执行：

```text
H_next = A_hat H W
```

其中 `A_hat H` 表示从邻居节点聚合信息，`W` 是可训练的线性变换参数。

## 结果

本地复现结果：

```text
Final Best Val Acc: 0.8060
Saved result.json with 1000 test nodes.
```

热身赛提交排名：60。

## 开源说明

本仓库代码基于计图框架实现，未使用预训练模型。运行 `gcn.py` 可以从比赛数据生成提交结果，用于复现热身赛提交。
