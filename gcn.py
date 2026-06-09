import argparse
import json
import os
import os.path as osp
import pickle
import sys

import jittor as jt
from jittor import nn
import numpy as np


DEFAULT_CONFIG = {
    "data_root": "data",
    "data_file": "cora.pkl",
    "output_path": "outputs/result.json",
    "log_dir": "outputs",
    "epochs": 500,
    "hidden_dim": 64,
    "dropout": 0.55,
    "lr": 0.01,
    "weight_decay": 5e-4,
    "seed": 42,
    "use_cuda": 0,
}


class GraphData:
    pass


def parse_args():
    parser = argparse.ArgumentParser(description="Train a Jittor GCN on Cora.")
    parser.add_argument("--config", default="configs/cora_gcn.json")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def load_config(args):
    config = dict(DEFAULT_CONFIG)
    if args.config:
        if not osp.exists(args.config):
            raise FileNotFoundError(
                "Config file not found: {}. Run from the repository root or "
                "pass --config with the correct path.".format(args.config)
            )
        with open(args.config, "r", encoding="utf-8") as f:
            config.update(json.load(f))

    overrides = {
        "data_root": args.data_root,
        "output_path": args.output,
        "log_dir": args.log_dir,
        "epochs": args.epochs,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
    }
    for key, value in overrides.items():
        if value is not None:
            config[key] = value
    return config


def set_seed(seed):
    """Set all random seeds used by this script."""
    jt.misc.set_global_seed(seed)
    np.random.seed(seed)


def normalize_features(x):
    """Row-normalize node features with shape [num_nodes, num_features]."""
    row_sum = x.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return x / row_sum


def build_normalized_adjacency(edge_index, num_nodes):
    """Build D^(-1/2) A D^(-1/2) from edge_index with shape [2, num_edges]."""
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    src, dst = edge_index

    adj[src, dst] = 1.0
    adj[dst, src] = 1.0
    np.fill_diagonal(adj, 1.0)

    degree = adj.sum(axis=1)
    degree_inv_sqrt = np.power(degree, -0.5)
    degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0.0
    return degree_inv_sqrt[:, None] * adj * degree_inv_sqrt[None, :]


def load_data(data_root, data_file):
    data_path = osp.join(data_root, data_file)
    if not osp.exists(data_path):
        raise FileNotFoundError(
            "Dataset file not found: {}. Download cora.pkl from the competition "
            "page and place it under {}.".format(data_path, data_root)
        )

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
    def __init__(self, num_features, num_classes, hidden_dim, dropout):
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


def save_run_info(config, command):
    os.makedirs(config["log_dir"], exist_ok=True)
    with open(osp.join(config["log_dir"], "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    with open(osp.join(config["log_dir"], "command.txt"), "w", encoding="utf-8") as f:
        f.write(command + "\n")


def main():
    args = parse_args()
    config = load_config(args)
    jt.flags.use_cuda = int(config["use_cuda"])
    set_seed(int(config["seed"]))
    save_run_info(config, " ".join(sys.argv))

    data, num_features, num_classes = load_data(config["data_root"], config["data_file"])
    model = GCNNet(
        num_features=num_features,
        num_classes=num_classes,
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config["dropout"]),
    )
    optimizer = nn.Adam(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )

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

    for epoch in range(1, int(config["epochs"]) + 1):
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
    output_path = config["output_path"]
    output_dir = osp.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Final Best Val Acc: {:.4f}".format(best_val_acc))
    print("Saved {} with {} test nodes.".format(output_path, len(result)))


if __name__ == "__main__":
    main()
