import csv
import random
import numpy as np
import torch

def read_pairs(path):
    pairs = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.reader(f):
            if len(r) >= 2:
                a, b = str(r[0]).strip(), str(r[1]).strip()
                if a and b:
                    pairs.append((a, b))
    return pairs

def read_id_order_optional(path):
    try:
        ids = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    ids.append(s)
        return ids if len(ids) > 0 else None
    except FileNotFoundError:
        return None

def build_node_list(pos_pairs, id_csv_path=None):

    id_order = read_id_order_optional(id_csv_path) if id_csv_path else None
    if id_order is not None:
        id_set = set(id_order)
        for a, b in pos_pairs:
            if a not in id_set or b not in id_set:
                raise ValueError(f"[ID ORDER ERROR] edge ({a},{b}) has id not in {id_csv_path}")
        return id_order

    left = sorted(list({a for a, _ in pos_pairs}))
    right = sorted(list({b for _, b in pos_pairs}))
    return left + right

def build_adj_from_edges(node_ids, edges, undirected=True, self_loop=True):

    n = len(node_ids)
    node2idx = {nid: i for i, nid in enumerate(node_ids)}
    A = np.zeros((n, n), dtype=np.float32)
    for a, b in edges:
        i, j = node2idx[a], node2idx[b]
        A[i, j] = 1.0
        if undirected:
            A[j, i] = 1.0
    if self_loop:
        np.fill_diagonal(A, 1.0)
    return torch.tensor(A, dtype=torch.float32), node2idx

def negative_sampling(pos_set, left_ids, right_ids, k, seed=123):

    rng = random.Random(seed)
    neg = []
    used = set()
    while len(neg) < k:
        a = rng.choice(left_ids)
        b = rng.choice(right_ids)
        if (a, b) in pos_set:
            continue
        if (a, b) in used:
            continue
        used.add((a, b))
        neg.append((a, b))
    return neg

def edge_list_to_index(edges, node2idx):
    src = np.array([node2idx[a] for a, _ in edges], dtype=np.int64)
    dst = np.array([node2idx[b] for _, b in edges], dtype=np.int64)
    return src, dst

def mask_edges_from_adj(adj, edges_idx, undirected=True):

    src, dst = edges_idx
    adj = adj.clone()
    adj[src, dst] = 0.0
    if undirected:
        adj[dst, src] = 0.0
    return adj
from sklearn.model_selection import KFold

