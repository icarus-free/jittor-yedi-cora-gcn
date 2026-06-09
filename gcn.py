import json
import os.path as osp
import pickle

import jittor as jt
from jittor import nn
import numpy as np


jt.flags.use_cuda = 0
jt.misc.set_global_seed(42)
np.random.seed(42)


class GraphData:
    pass


def normalize_features(x):
    row_sum = x.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return x / row_sum


def build_normalized_adjacency(edge_index, num_nodes):
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    src, dst = edge_index

    adj[src, dst] = 1.0
    adj[dst, src] = 1.0
    np.fill_diagonal(adj, 1.0)

    degree = adj.sum(axis=1)
    degree_inv_sqrt = np.power(degree, -0.5)
    degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0.0
    return degree_inv_sqrt[:, None] * adj * degree_inv_sqrt[None, :]


def load_data():
    data_path = osp.join("data", "cora.pkl")
    with open(data_path, "rb") as f:
        raw = pickle.load(f)

    x = normalize_features(raw["x"].astype(np.float32))
    adj = build_normalized_adjacency(raw["edge_index"].astype(np.int64), x.shape[0])

    data = GraphData()
    data.x = jt.array(x)
    data.adj = jt.array(adj)
    data.y = jt.array(raw["y"].astype(np.int64))
    data.train_idx = jt.array(np.where(raw["train_mask"])[0].astype(np.int64))
    data.val_idx_np = np.where(raw["val_mask"])[0]
    data.test_idx_np = np.where(raw["test_mask"])[0]
    data.labels_np = raw["y"].astype(np.int64)
    return data, raw["num_features"], raw["num_classes"]


class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def execute(self, x, adj):
        x = jt.matmul(adj, x)
        return self.linear(x)


class GCNNet(nn.Module):
    def __init__(self, num_features, num_classes, hidden_dim=64, dropout=0.55):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GCNLayer(num_features, hidden_dim)
        self.conv2 = GCNLayer(hidden_dim, num_classes)

    def execute(self, x, adj):
        x = self.conv1(x, adj)
        x = nn.relu(x)
        x = nn.dropout(x, self.dropout, is_train=self.is_training())
        x = self.conv2(x, adj)
        return x


data, num_features, num_classes = load_data()
model = GCNNet(num_features, num_classes)
optimizer = nn.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)


def forward():
    return model(data.x, data.adj)


def train():
    model.train()
    logits = forward()
    loss = nn.cross_entropy_loss(logits[data.train_idx], data.y[data.train_idx])
    optimizer.step(loss)
    return float(loss.data[0])


def predict():
    model.eval()
    logits = forward()
    return jt.argmax(logits, dim=1)[0].numpy()


def accuracy(indices):
    pred = predict()
    return float((pred[indices] == data.labels_np[indices]).mean())


best_val_acc = 0.0
best_pred = None

for epoch in range(1, 501):
    loss = train()
    val_acc = accuracy(data.val_idx_np)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_pred = predict()

    if epoch % 25 == 0:
        print(
            "Epoch: {:03d}, Loss: {:.4f}, Best Val Acc: {:.4f}".format(
                epoch, loss, best_val_acc
            )
        )


if best_pred is None:
    best_pred = predict()

result = {str(int(idx)): int(best_pred[int(idx)]) for idx in data.test_idx_np}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print("Final Best Val Acc: {:.4f}".format(best_val_acc))
print("Saved result.json with {} test nodes.".format(len(result)))
