
from __future__ import division, print_function

import os
import csv
import math
import random
import argparse
import warnings
import copy
from collections import defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler

from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score, precision_score,
    recall_score, confusion_matrix, matthews_corrcoef
)

from transformers import AutoTokenizer, AutoModel

from models1 import GAT  # python base_with_metrics.py --gat_layers 4 --nb_heads 4 --hidden 64 --dropout 0.3
import inspect
import models1

print("models1 file:", models1.__file__)
print("GAT object:", GAT)
print("GAT init signature:", inspect.signature(GAT.__init__))
print("GAT source head:")
print(inspect.getsource(GAT)[:800])
from sklearn.model_selection import KFold

try:
    from utils import build_kfold_splits_rebuild_graph, edge_list_to_index
except Exception:
    build_kfold_splits_rebuild_graph = None
    edge_list_to_index = None

warnings.filterwarnings("ignore")



class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        msd = model.state_dict()
        for k, v in msd.items():
            if k not in self.shadow:
                self.shadow[k] = v.detach().clone()
            else:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=(1.0 - d))

    def copy_to(self, model):
        model.load_state_dict({k: v.clone() for k, v in self.shadow.items()})

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, sd):
        self.shadow = {k: v.clone() for k, v in sd.items()}


class WarmupCosineLR:

    def __init__(self, optimizer, warmup_steps, total_steps, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_steps = max(0, int(warmup_steps))
        self.total_steps = max(self.warmup_steps + 1, int(total_steps))
        self.min_lr = float(min_lr)
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self._step = 0

    def step(self):
        self._step += 1
        for i, pg in enumerate(self.optimizer.param_groups):
            base = self.base_lrs[i]
            if self._step <= self.warmup_steps and self.warmup_steps > 0:
                lr = base * (self._step / float(self.warmup_steps))
            else:
                t = (self._step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
                t = min(max(t, 0.0), 1.0)
                lr = self.min_lr + 0.5 * (base - self.min_lr) * (1.0 + math.cos(math.pi * t))
            pg["lr"] = float(lr)

    def get_last_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]


@torch.no_grad()
def build_dropedge_adj(adj_dense, edge_index_undirected, drop_p=0.0, keep_self_loops=True):

    p = float(drop_p)
    if p <= 0.0 or edge_index_undirected.numel() == 0:
        return adj_dense
    keep_prob = 1.0 - p
    E = edge_index_undirected.shape[1]
    mask = (torch.rand((E,), device=edge_index_undirected.device) < keep_prob)
    ei = edge_index_undirected[:, mask]


    out = torch.zeros_like(adj_dense)
    if keep_self_loops:
        diag = torch.diagonal(adj_dense).clamp_min(1.0)
        out.diagonal().copy_(diag)
    src = ei[0]
    dst = ei[1]
    w = adj_dense[src, dst]
    out[src, dst] = w
    out[dst, src] = w
    return out


def set_seed(seed=72):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def read_csv(file_name):
    with open(file_name, newline="", encoding="utf-8") as csvfile:
        return list(csv.reader(csvfile))


def save_to_csv(data, file_name):
    with open(file_name, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(data)



def generate_negative_samples(positive_samples, all_circRNA, all_miRNA, seed=123):
    rng = random.Random(seed)
    positive_set = set(map(tuple, positive_samples))
    negative_samples = []
    while len(negative_samples) < len(positive_samples):
        circRNA = rng.choice(all_circRNA)
        miRNA = rng.choice(all_miRNA)
        if (miRNA, circRNA) not in positive_set and [miRNA, circRNA] not in negative_samples:
            negative_samples.append([miRNA, circRNA])
    return negative_samples



def seq2kmer(seq, k=6):
    if len(seq) < k:
        return ""
    return " ".join([seq[i: i + k] for i in range(len(seq) - k + 1)])


@torch.no_grad()
def extract_features_batch(
    sequences,
    tokenizer,
    model_bert,
    device,
    k=6,
    max_length=128,
    batch_size=16,
    pooling="cls",
):
    model_bert.eval()
    out = []
    for i in tqdm(range(0, len(sequences), batch_size), desc="DNABERT embedding"):
        batch_seqs = sequences[i: i + batch_size]
        batch_kmer = [seq2kmer(s, k=k) for s in batch_seqs]

        inputs = tokenizer(
            batch_kmer,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        inputs = {kk: vv.to(device) for kk, vv in inputs.items()}

        outputs = model_bert(**inputs)
        last = outputs.last_hidden_state

        if pooling == "cls":
            emb = last[:, 0, :]
        else:
            attn = inputs.get("attention_mask", None)
            if attn is None:
                emb = last.mean(dim=1)
            else:
                attn = attn.unsqueeze(-1).float()
                emb = (last * attn).sum(dim=1) / attn.sum(dim=1).clamp_min(1.0)

        emb = F.normalize(emb, dim=1)
        out.append(emb.detach().cpu().numpy().astype(np.float32))

    return np.vstack(out)


def calculate_similarity_matrix_from_embeddings(embeddings_np, device, chunk_size=512):
    X = torch.tensor(embeddings_np, dtype=torch.float32, device=device)
    N = X.shape[0]
    dist = torch.zeros((N, N), dtype=torch.float32, device="cpu")
    for i in tqdm(range(0, N, chunk_size), desc="cdist chunk"):
        xi = X[i: i + chunk_size]
        d = torch.cdist(xi, X, p=2)
        dist[i: i + d.shape[0], :] = d.detach().cpu()
    return dist.numpy()



def load_embedding_dict(csv_path):
    df = pd.read_csv(csv_path, header=None)
    ids = df.iloc[:, 0].astype(str).tolist()
    vals = df.iloc[:, 1:].values.astype(np.float32)
    return {i: vals[k] for k, i in enumerate(ids)}


def build_node_tensor_multi(node_ids, dict_list, device, normalize_each=True, final_norm=False):

    feats_all = []
    for feat_dict in dict_list:
        feats = []
        for nid in node_ids:
            if nid not in feat_dict:
                raise KeyError(f"[FATAL] missing node feature id={nid} in dict size={len(feat_dict)}")
            feats.append(feat_dict[nid])
        X = torch.tensor(np.vstack(feats), dtype=torch.float32, device=device)
        if normalize_each:
            X = F.normalize(X, dim=1)
        feats_all.append(X)

    out = torch.cat(feats_all, dim=1)
    if final_norm:
        out = F.normalize(out, dim=1)
    return out



def _collect_train_nodes_from_train_pos(train_pos_pairs_mi_circ):
    s = set()
    for mi, circ in train_pos_pairs_mi_circ:
        s.add(str(mi))
        s.add(str(circ))
    return s


def build_fold_pca_feature_dict(
    node_ids,
    raw_feat_dict,
    train_node_set,
    n_components=128,
    seed=123,
):

    train_ids_in_fold = [nid for nid in node_ids if nid in train_node_set]
    if len(train_ids_in_fold) < 3:
        draw = len(next(iter(raw_feat_dict.values())))
        out_dim = min(n_components, draw)
        z = np.zeros((len(node_ids), out_dim), dtype=np.float32)
        return {nid: z[i] for i, nid in enumerate(node_ids)}

    X_train = np.vstack([raw_feat_dict[nid] for nid in train_ids_in_fold]).astype(np.float32)
    X_all = np.vstack([raw_feat_dict[nid] for nid in node_ids]).astype(np.float32)

    max_nc = min(n_components, X_train.shape[1], max(2, X_train.shape[0] - 1))
    pca = PCA(n_components=max_nc, random_state=seed)
    pca.fit(X_train)
    X_all_pca = pca.transform(X_all).astype(np.float32)

    return {nid: X_all_pca[i] for i, nid in enumerate(node_ids)}



def normalize_bipartite_pairs(pairs, mir_set, circ_set):

    out = []
    for a, b in pairs:
        a = str(a)
        b = str(b)
        if (a in mir_set) and (b in circ_set):
            out.append([a, b])
        elif (a in circ_set) and (b in mir_set):
            out.append([b, a])
        else:
            continue
    return out



def _pairs_to_set(pairs):
    return set((str(a), str(b)) for a, b in pairs)


def sanity_check_pairs_oriented(pairs, mir_set, circ_set, name, max_show=5):
    bad = []
    for a, b in pairs:
        if (a not in mir_set) or (b not in circ_set):
            bad.append((a, b))
            if len(bad) >= max_show:
                break
    if bad:
        raise RuntimeError(f"[SANITY FAIL] {name}: found non-(mi,circ) pairs, examples={bad}")


def sanity_check_negatives_not_in_global_pos(neg_pairs, global_pos_set, name, max_show=5):
    conflict = []
    for a, b in neg_pairs:
        if (a, b) in global_pos_set:
            conflict.append((a, b))
            if len(conflict) >= max_show:
                break
    if conflict:
        raise RuntimeError(f"[SANITY FAIL] {name}: negative edges overlap TRUE positives, examples={conflict}")


def sanity_check_split_disjoint(train_pos, val_pos, test_pos, name_prefix=""):
    tr = _pairs_to_set(train_pos)
    va = _pairs_to_set(val_pos)
    te = _pairs_to_set(test_pos)
    inter1 = tr.intersection(va)
    inter2 = tr.intersection(te)
    inter3 = va.intersection(te)
    if inter1 or inter2 or inter3:
        raise RuntimeError(
            f"[SANITY FAIL] {name_prefix} split overlap: "
            f"train∩val={len(inter1)} train∩test={len(inter2)} val∩test={len(inter3)}"
        )


def sanity_check_adj_valid(adj, name="adj_train"):
    if adj.is_sparse:
        adj = adj.to_dense()
    if not torch.isfinite(adj).all():
        raise RuntimeError(f"[SANITY FAIL] {name}: contains NaN/Inf")
    if (adj < 0).any():
        mn = float(adj.min().item())
        raise RuntimeError(f"[SANITY FAIL] {name}: contains negative weights, min={mn}")
    diag_min = float(torch.diagonal(adj).min().item())
    if diag_min <= 0:
        print(f"[WARN] {name}: diagonal has non-positive entries (min diag={diag_min:.6f}).")



def edge_list_to_index_local(pairs, node2idx):
    src, dst = [], []
    for a, b in pairs:
        a = str(a)
        b = str(b)
        if a in node2idx and b in node2idx:
            src.append(int(node2idx[a]))
            dst.append(int(node2idx[b]))
    return src, dst


def read_pairs_csv_2col(path):
    df = pd.read_csv(path, header=None)
    if df.shape[1] < 2:
        raise ValueError(f"pairs_csv must have at least 2 columns, got shape={df.shape}")
    return [[str(df.iat[i, 0]), str(df.iat[i, 1])] for i in range(df.shape[0])]


def _sample_neg_pairs(num, mir_ids, circ_ids, forbid_set, rng, max_tries_factor=50):
    neg = []
    neg_set = set()
    max_tries = max(1000, int(num * max_tries_factor))
    tries = 0
    while len(neg) < num and tries < max_tries:
        tries += 1
        mi = rng.choice(mir_ids)
        circ = rng.choice(circ_ids)
        key = (mi, circ)
        if key in forbid_set or key in neg_set:
            continue
        neg.append([mi, circ])
        neg_set.add(key)
    if len(neg) < num:
        raise RuntimeError(
            f"[FATAL] negative sampling exhausted: requested={num}, got={len(neg)}. "
            f"Check dataset density or increase max_tries_factor."
        )
    return neg


def build_kfold_splits_from_pairs(
    pos_pairs_all,
    mir_ids,
    circ_ids,
    n_splits=5,
    val_ratio=0.2,
    seed=123,
    train_neg_exclude_global_pos=True,
    add_self_loops_in_base_adj=False,
):

    node_ids = [str(x) for x in (circ_ids + mir_ids)]
    node2idx = {nid: i for i, nid in enumerate(node_ids)}

    _uniq = list(dict.fromkeys([(str(a), str(b)) for a, b in pos_pairs_all]))
    pos_pairs_all = [[a, b] for a, b in _uniq]

    global_pos_set = set((str(a), str(b)) for a, b in pos_pairs_all)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    idx_all = np.arange(len(pos_pairs_all))

    fold_iter = []
    for fold_i, (tr_idx, te_idx) in enumerate(kf.split(idx_all), start=1):
        rng = random.Random(seed + 1000 * fold_i)

        tr_full = [pos_pairs_all[i] for i in tr_idx.tolist()]
        te_pos = [pos_pairs_all[i] for i in te_idx.tolist()]

        tr_full_idx = list(range(len(tr_full)))
        rng.shuffle(tr_full_idx)
        n_val = int(round(len(tr_full) * float(val_ratio)))
        val_take = set(tr_full_idx[:n_val])
        va_pos = [tr_full[i] for i in range(len(tr_full)) if i in val_take]
        tr_pos = [tr_full[i] for i in range(len(tr_full)) if i not in val_take]

        N = len(node_ids)
        adj = torch.zeros((N, N), dtype=torch.float32)
        if add_self_loops_in_base_adj:
            adj.fill_diagonal_(1.0)
        for mi, circ in tr_pos:
            if mi not in node2idx or circ not in node2idx:
                continue
            s = node2idx[mi]
            d = node2idx[circ]
            adj[s, d] = 1.0
            adj[d, s] = 1.0

        tr_forbid = set((a, b) for a, b in tr_pos)
        if train_neg_exclude_global_pos:
            tr_forbid |= global_pos_set
        tr_neg = _sample_neg_pairs(len(tr_pos), mir_ids, circ_ids, tr_forbid, rng)

        va_neg = _sample_neg_pairs(len(va_pos), mir_ids, circ_ids, global_pos_set, rng)
        te_neg = _sample_neg_pairs(len(te_pos), mir_ids, circ_ids, global_pos_set, rng)

        fold_iter.append({
            "fold": fold_i,
            "node_ids": node_ids,
            "node2idx": node2idx,
            "adj_train": adj,
            "train_pos": tr_pos,
            "train_neg": tr_neg,
            "val_pos": va_pos,
            "val_neg": va_neg,
            "test_pos": te_pos,
            "test_neg": te_neg,
        })
    return fold_iter


if edge_list_to_index is None:
    edge_list_to_index = edge_list_to_index_local



def _linear_ramp(ep, total_epochs, ramp_frac=0.25, start_mult=0.0):

    ramp_epochs = max(1, int(round(total_epochs * float(ramp_frac))))
    if ep <= 1:
        return float(start_mult)
    if ep >= ramp_epochs:
        return 1.0
    t = (ep - 1) / float(max(1, ramp_epochs - 1))
    return float(start_mult + (1.0 - start_mult) * t)


@torch.no_grad()
def _hardneg_keep_mask_from_logits(logits, drop_th=0.8):

    if logits.numel() == 0:
        return torch.empty((0,), dtype=torch.bool, device=logits.device)
    p = torch.sigmoid(logits)
    return (p <= float(drop_th))



@torch.no_grad()
def add_same_type_similarity_edges(
    adj_train,
    node_features,
    node_ids,
    circ_id_set,
    mir_id_set,
    topk_circ=10,
    topk_mir=10,
    sim_threshold=0.0,
    add_self_loops=True,
):

    if adj_train.is_sparse:
        adj_train = adj_train.to_dense()
    adj_train = adj_train.float()

    if add_self_loops:
        diag = torch.diagonal(adj_train)
        torch.diagonal(adj_train).copy_(torch.maximum(diag, torch.ones_like(diag)))

    circ_idx = [i for i, nid in enumerate(node_ids) if nid in circ_id_set]
    mir_idx = [i for i, nid in enumerate(node_ids) if nid in mir_id_set]

    def _knn_add(idxs, topk):
        if topk <= 0 or len(idxs) <= 1:
            return
        idxs_t = torch.tensor(idxs, dtype=torch.long, device=node_features.device)
        X = node_features[idxs_t]
        X = F.normalize(X, dim=1)
        S = X @ X.t()
        k = min(topk + 1, S.shape[1])
        vals, nn = torch.topk(S, k=k, dim=1, largest=True)

        for i in range(S.shape[0]):
            gi = idxs[i]
            for t in range(1, k):
                simv = float(vals[i, t].item())
                if simv < sim_threshold:
                    continue
                j_local = int(nn[i, t].item())
                gj = idxs[j_local]
                if gi == gj:
                    continue
                w = 1.0 + max(0.0, simv)
                if adj_train[gi, gj].item() < w:
                    adj_train[gi, gj] = w
                    adj_train[gj, gi] = w

    _knn_add(circ_idx, topk_circ)
    _knn_add(mir_idx, topk_mir)
    return adj_train


@torch.no_grad()
def build_global_same_type_knn_adj(
    node_features,
    node_ids,
    circ_id_set,
    mir_id_set,
    topk_circ=8,
    topk_mir=8,
    sim_threshold=0.5,
    mutual=True,
    lambda_w=0.6,
    add_self_loops=True,
    restrict_node_set=None,
):

    device = node_features.device
    N = node_features.size(0)

    X = node_features.float()
    X = F.normalize(X, dim=1)

    adj_knn = torch.zeros((N, N), dtype=torch.float32, device=device)
    if add_self_loops:
        adj_knn.diagonal().fill_(1.0)

    def _subset_indices(id_set):
        idxs = []
        for i, nid in enumerate(node_ids):
            if nid in id_set and (restrict_node_set is None or nid in restrict_node_set):
                idxs.append(i)
        return idxs

    def _build_for_subset(idxs, topk):
        if topk <= 0 or len(idxs) <= 1:
            return
        idxs_t = torch.tensor(idxs, dtype=torch.long, device=device)
        Xs = X.index_select(0, idxs_t)
        n = Xs.size(0)


        S = torch.matmul(Xs, Xs.t())

        k = min(int(topk) + 1, n)
        vals, nn = torch.topk(S, k=k, dim=1, largest=True)
        src_local = torch.arange(n, device=device).unsqueeze(1).expand(n, k-1)
        dst_local = nn[:, 1:]
        sim = vals[:, 1:]

        keep = (sim >= float(sim_threshold))
        if mutual:
            knn_bool = torch.zeros((n, n), dtype=torch.bool, device=device)
            knn_bool[src_local.reshape(-1), dst_local.reshape(-1)] = True
            mutual_mask = knn_bool & knn_bool.t()
            keep = keep & mutual_mask[src_local, dst_local]

        if not keep.any():
            return

        src_keep = src_local[keep]
        dst_keep = dst_local[keep]
        sim_keep = sim[keep].clamp_min(0.0)

        w = 1.0 + float(lambda_w) * sim_keep
        gsrc = idxs_t[src_keep]
        gdst = idxs_t[dst_keep]

        adj_knn[gsrc, gdst] = torch.maximum(adj_knn[gsrc, gdst], w)
        adj_knn[gdst, gsrc] = torch.maximum(adj_knn[gdst, gsrc], w)

    circ_idxs = _subset_indices(circ_id_set)
    mir_idxs = _subset_indices(mir_id_set)
    _build_for_subset(circ_idxs, topk_circ)
    _build_for_subset(mir_idxs, topk_mir)

    return adj_knn


@torch.no_grad()
def fuse_adjacency(base_adj, overlay_adj, mode="max"):

    if base_adj.is_sparse:
        base_adj = base_adj.to_dense()
    if overlay_adj.is_sparse:
        overlay_adj = overlay_adj.to_dense()
    base_adj = base_adj.float()
    overlay_adj = overlay_adj.float()
    if mode == "add":
        return base_adj + overlay_adj
    return torch.maximum(base_adj, overlay_adj)


@torch.no_grad()
def build_same_type_dense_sim_adj(
    node_features,
    node_ids,
    circ_id_set,
    mir_id_set,
    sim_threshold=0.0,
    lambda_w=1.0,
    add_self_loops=True,
    sim_power=1.0,
):

    device = node_features.device
    X = node_features.float()
    X = F.normalize(X, dim=1)
    N = int(X.shape[0])

    out = torch.zeros((N, N), dtype=torch.float32, device=device)
    if add_self_loops:
        out.diagonal().fill_(1.0)

    circ_idx = [i for i, nid in enumerate(node_ids) if nid in circ_id_set]
    mir_idx = [i for i, nid in enumerate(node_ids) if nid in mir_id_set]

    thr = float(sim_threshold) if sim_threshold is not None else 0.0
    lam = float(lambda_w)
    pwr = float(sim_power)

    def _fill_block(idxs):
        if len(idxs) <= 1:
            return
        idxs_t = torch.tensor(idxs, dtype=torch.long, device=device)
        Xs = X[idxs_t]
        S_raw = torch.matmul(Xs, Xs.t())
        S_pos = torch.clamp(S_raw, min=0.0)
        keep = (S_pos >= thr) if (thr > 0.0) else None

        if pwr != 1.0:
            S_use = S_pos.pow(pwr)
        else:
            S_use = S_pos

        W = 1.0 + lam * S_use
        if keep is not None:
            W = W * keep.float()

        if add_self_loops:
            W.fill_diagonal_(1.0)

        out[idxs_t[:, None], idxs_t[None, :]] = W

    _fill_block(circ_idx)
    _fill_block(mir_idx)

    if add_self_loops:
        out.diagonal().fill_(1.0)
    return out

def add_train_cointeraction_projection_edges(
    adj_train,
    train_pos_pairs_mi_circ,
    node2idx,
    topk_mi=20,
    topk_circ=20,
):

    if adj_train.is_sparse:
        adj_train = adj_train.to_dense()
    adj_train = adj_train.float()

    circ_to_mis = defaultdict(list)
    mi_to_circs = defaultdict(list)

    for mi, circ in train_pos_pairs_mi_circ:
        if mi not in node2idx or circ not in node2idx:
            continue
        mi_to_circs[mi].append(circ)
        circ_to_mis[circ].append(mi)

    mi_nei_cnt = defaultdict(lambda: defaultdict(int))
    for circ, mis in circ_to_mis.items():
        mis = list(dict.fromkeys(mis))
        for i in range(len(mis)):
            for j in range(i + 1, len(mis)):
                mi_nei_cnt[mis[i]][mis[j]] += 1
                mi_nei_cnt[mis[j]][mis[i]] += 1

    circ_nei_cnt = defaultdict(lambda: defaultdict(int))
    for mi, circs in mi_to_circs.items():
        circs = list(dict.fromkeys(circs))
        for i in range(len(circs)):
            for j in range(i + 1, len(circs)):
                circ_nei_cnt[circs[i]][circs[j]] += 1
                circ_nei_cnt[circs[j]][circs[i]] += 1

    def _w_from_cnt(cnt):
        return 1.0 + math.log1p(float(cnt))

    for mi, nei_map in mi_nei_cnt.items():
        mi_idx = node2idx.get(mi, None)
        if mi_idx is None:
            continue
        items = sorted(nei_map.items(), key=lambda x: x[1], reverse=True)
        for nb, cnt in items[:max(0, topk_mi)]:
            nb_idx = node2idx.get(nb, None)
            if nb_idx is None:
                continue
            w = _w_from_cnt(cnt)
            if adj_train[mi_idx, nb_idx].item() < w:
                adj_train[mi_idx, nb_idx] = w
                adj_train[nb_idx, mi_idx] = w

    for circ, nei_map in circ_nei_cnt.items():
        c_idx = node2idx.get(circ, None)
        if c_idx is None:
            continue
        items = sorted(nei_map.items(), key=lambda x: x[1], reverse=True)
        for nb, cnt in items[:max(0, topk_circ)]:
            nb_idx = node2idx.get(nb, None)
            if nb_idx is None:
                continue
            w = _w_from_cnt(cnt)
            if adj_train[c_idx, nb_idx].item() < w:
                adj_train[c_idx, nb_idx] = w
                adj_train[nb_idx, c_idx] = w

    return adj_train



class PairScorerV2(nn.Module):


    def __init__(self, emb_dim, raw_dim, raw_proj_dim=64, hidden_dim=256, num_layers=3, dropout=0.2):
        super().__init__()
        self.raw_proj = nn.Sequential(
            nn.Linear(raw_dim, raw_proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.h_dim = emb_dim + raw_proj_dim
        self.bilinear = nn.Bilinear(self.h_dim, self.h_dim, hidden_dim)
        in_dim = self.h_dim * 4 + 1 + hidden_dim

        layers = []
        d = in_dim
        for _ in range(max(1, num_layers - 1)):
            layers += [nn.Linear(d, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden_dim
        layers += [nn.Linear(d, 1)]
        self.mlp = nn.Sequential(*layers)

    def _h(self, z, x_raw):
        pr = self.raw_proj(x_raw)
        return torch.cat([z, pr], dim=1)

    def forward(self, z, x_raw, src_idx, dst_idx):
        hu = self._h(z[src_idx], x_raw[src_idx])
        hv = self._h(z[dst_idx], x_raw[dst_idx])


        bi_out = self.bilinear(hu, hv)

        cosine = F.cosine_similarity(hu, hv, dim=1).unsqueeze(1)

        feat = torch.cat([hu, hv, torch.abs(hu - hv), hu * hv, cosine, bi_out], dim=1)

        return self.mlp(feat).squeeze(-1)


def build_pos_by_mi(full_pos_pairs):
    d = {}
    for mi, circ in full_pos_pairs:
        mi = str(mi)
        circ = str(circ)
        d.setdefault(mi, set()).add(circ)
    return d


@torch.no_grad()
def mine_hard_negatives_topk_per_pos(
    z_eval,
    x_raw,
    scorer_eval,
    pos_s_idx,
    node_ids,
    circ_idx_pool,
    pos_by_mi,
    circ_id_set=None,
    mir_id_set=None,
    hard_cand=128,
    hard_k=4,
    rng=None,
    device=None,
):

    if rng is None:
        rng = random.Random(123)
    if device is None:
        device = z_eval.device

    B = pos_s_idx.shape[0]
    hard_k = max(1, int(hard_k))
    hard_cand = max(hard_k, int(hard_cand))

    cand_flat = []
    for i in range(B):
        mi_idx = int(pos_s_idx[i].item())
        mi_id = node_ids[mi_idx]
        banned = pos_by_mi.get(mi_id, set())

        cands = []
        tries = 0
        while len(cands) < hard_cand and tries < hard_cand * 80:
            tries += 1
            cj = rng.choice(circ_idx_pool)
            circ_id = node_ids[cj]
            if circ_id in banned:
                continue
            cands.append(cj)

        while len(cands) < hard_cand:
            cands.append(rng.choice(circ_idx_pool))

        cand_flat.extend(cands)

    src_rep = pos_s_idx.unsqueeze(1).repeat(1, hard_cand).reshape(-1)
    dst_cand = torch.tensor(cand_flat, dtype=torch.long, device=device)

    logits = scorer_eval(z_eval, x_raw, src_rep, dst_cand).reshape(B, hard_cand)
    topk = torch.topk(logits, k=hard_k, dim=1, largest=True).indices
    dst_mat = dst_cand.reshape(B, hard_cand).gather(1, topk)
    return dst_mat



@torch.no_grad()
def eval_edges_auc_aupr(model, scorer, x_raw, adj_train, pos_src, pos_dst, neg_src, neg_dst, device, l2norm_z=True):
    model.eval()
    scorer.eval()

    with autocast(enabled=False):
        z, _ = model(x_raw.float(), adj_train)
    if l2norm_z:
        z = F.normalize(z, dim=1)

    pos_s = torch.tensor(pos_src, dtype=torch.long, device=device)
    pos_d = torch.tensor(pos_dst, dtype=torch.long, device=device)
    neg_s = torch.tensor(neg_src, dtype=torch.long, device=device)
    neg_d = torch.tensor(neg_dst, dtype=torch.long, device=device)

    pos_logit = scorer(z, x_raw, pos_s, pos_d)
    neg_logit = scorer(z, x_raw, neg_s, neg_d)

    y_true = np.concatenate([np.ones(len(pos_src)), np.zeros(len(neg_src))]).astype(np.int32)
    y_score = torch.sigmoid(torch.cat([pos_logit, neg_logit], dim=0)).detach().cpu().numpy()

    aucv = roc_auc_score(y_true, y_score)
    auprv = average_precision_score(y_true, y_score)
    return aucv, auprv




@torch.no_grad()
def eval_edges_full_metrics(
    model, scorer, x_raw, adj_train, pos_src, pos_dst, neg_src, neg_dst,
    device, l2norm_z=True, threshold=0.5
):

    model.eval()
    scorer.eval()

    with autocast(enabled=False):
        z, _ = model(x_raw.float(), adj_train)
    if l2norm_z:
        z = F.normalize(z, dim=1)

    pos_s = torch.tensor(pos_src, dtype=torch.long, device=device)
    pos_d = torch.tensor(pos_dst, dtype=torch.long, device=device)
    neg_s = torch.tensor(neg_src, dtype=torch.long, device=device)
    neg_d = torch.tensor(neg_dst, dtype=torch.long, device=device)

    pos_logit = scorer(z, x_raw, pos_s, pos_d)
    neg_logit = scorer(z, x_raw, neg_s, neg_d)

    y_true = np.concatenate([np.ones(len(pos_src)), np.zeros(len(neg_src))]).astype(np.int32)
    y_score = torch.sigmoid(torch.cat([pos_logit, neg_logit], dim=0)).detach().cpu().numpy()
    y_pred = (y_score >= float(threshold)).astype(np.int32)

    aucv = roc_auc_score(y_true, y_score)
    auprv = average_precision_score(y_true, y_score)
    acc = accuracy_score(y_true, y_pred)
    sen = recall_score(y_true, y_pred, zero_division=0)
    pre = precision_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spe = (tn / float(tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "AUC": float(aucv),
        "AUPR": float(auprv),
        "ACC": float(acc),
        "SEN": float(sen),
        "SPE": float(spe),
        "PRE": float(pre),
        "MCC": float(mcc),
    }



def train_one_fold_end2end(
    fold,
    x_raw,
    adj_train,
    tr_pos_src, tr_pos_dst,
    tr_neg_src, tr_neg_dst,
    va_pos_src, va_pos_dst,
    va_neg_src, va_neg_dst,
    args,
    device,
    node_ids,
    circ_id_set,
    mir_id_set,
    circ_idx_pool,
    pos_by_mi,
    save_dir="./output/folds",
):
    ensure_dir(save_dir)

    model = GAT(
        nfeat=x_raw.shape[1],
        nhid=args.hidden,
        nclass=args.emb_dim,
        dropout=args.dropout,
        nheads=args.nb_heads,
        alpha=args.alpha,
        gat_layers=args.gat_layers,
    ).to(device)

    scorer = PairScorerV2(
        emb_dim=args.emb_dim,
        raw_dim=x_raw.shape[1],
        raw_proj_dim=args.raw_proj_dim,
        hidden_dim=args.mlp_hidden,
        num_layers=args.mlp_layers,
        dropout=args.mlp_dropout,
    ).to(device)

    optimizer = optim.AdamW(
        list(model.parameters()) + list(scorer.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_eps,
    )

    # Schedulers:
    #   - Warmup + cosine (step-based): strong default for stable gains
    #   - Optional ReduceLROnPlateau on val_AUC (epoch-based): sometimes helps late training
    steps_per_epoch = 1  # we do one forward/backward per epoch in this script
    total_opt_steps = max(1, int(math.ceil(args.epochs * steps_per_epoch / float(max(1, args.grad_accum)))))
    warmup_steps = int(round(total_opt_steps * float(args.warmup_frac)))

    sched_cos = WarmupCosineLR(optimizer, warmup_steps=warmup_steps, total_steps=total_opt_steps, min_lr=args.min_lr) if args.use_cosine else None
    sched_plateau = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(5, args.patience // 8),
        threshold=1e-4,
    ) if args.use_plateau else None

    bce = torch.nn.BCEWithLogitsLoss()

    tr_pos_s_all = torch.tensor(tr_pos_src, dtype=torch.long, device=device)
    tr_pos_d_all = torch.tensor(tr_pos_dst, dtype=torch.long, device=device)
    tr_neg_s_all = torch.tensor(tr_neg_src, dtype=torch.long, device=device)
    tr_neg_d_all = torch.tensor(tr_neg_dst, dtype=torch.long, device=device)

    rng = random.Random(args.seed + 1000 * int(fold))

    best_auc = -1.0
    best_aupr = -1.0
    best_state = None
    bad = 0
    history = {"epoch": [], "loss": [], "val_auc": [], "val_aupr": [], "lr": []}

    scaler = GradScaler(enabled=(args.amp and (device.type == "cuda")))
    ema_gat = EMA(model, decay=args.ema_decay) if args.use_ema else None
    ema_scorer = EMA(scorer, decay=args.ema_decay) if args.use_ema else None

    # Keep a static base adjacency (used when fusing refreshed overlays).
    # This avoids uncontrolled growth when we refresh the graph multiple times.
    adj_static = adj_train.clone().detach()

    def _compute_edge_index_undirected(_adj):
        # i<j where weight>0
        m = (_adj > 0).triu(diagonal=1)
        return m.nonzero(as_tuple=False).t().contiguous().to(device)

    # Precompute undirected edge indices for DropEdge (i<j where weight>0)
    optimizer.zero_grad(set_to_none=True)

    if args.dropedge > 0:
        with torch.no_grad():
            m = (adj_train > 0).triu(diagonal=1)
            ei = m.nonzero(as_tuple=False).t().contiguous()
            edge_index_undirected = ei.to(device)
    else:
        edge_index_undirected = torch.empty((2, 0), dtype=torch.long, device=device)

    accum = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        scorer.train()
        if args.refresh_graph_every and int(args.refresh_graph_every) > 0:
            if ep >= int(args.refresh_graph_start) and ((ep - int(args.refresh_graph_start)) % int(args.refresh_graph_every) == 0):
                with torch.no_grad():
                    model.eval()
                    with autocast(enabled=False):
                        z_ref, _ = model(x_raw.float(), adj_train)
                    z_ref = F.normalize(z_ref, dim=1)

                    if args.refresh_graph_use_dense:
                        overlay = build_same_type_dense_sim_adj(
                            node_features=z_ref,
                            node_ids=node_ids,
                            circ_id_set=circ_id_set,
                            mir_id_set=mir_id_set,
                            sim_threshold=args.refresh_graph_threshold,
                            lambda_w=args.refresh_graph_lambda,
                            add_self_loops=(not args.no_self_loops),
                            sim_power=args.refresh_graph_power,
                        )
                    else:
                        overlay = build_global_same_type_knn_adj(
                            node_features=z_ref,
                            node_ids=node_ids,
                            circ_id_set=circ_id_set,
                            mir_id_set=mir_id_set,
                            topk_circ=args.refresh_graph_topk_circ,
                            topk_mir=args.refresh_graph_topk_mir,
                            sim_threshold=args.refresh_graph_threshold,
                            mutual=args.refresh_graph_mutual,
                            lambda_w=args.refresh_graph_lambda,
                            add_self_loops=(not args.no_self_loops),
                            restrict_node_set=None,
                        )
                    adj_train = fuse_adjacency(adj_static, overlay, mode=args.refresh_graph_fuse)

                    if args.dropedge > 0:
                        edge_index_undirected = _compute_edge_index_undirected(adj_train)

                    model.train()

        adj_epoch = build_dropedge_adj(adj_train, edge_index_undirected, drop_p=args.dropedge, keep_self_loops=(not args.no_self_loops))

        with autocast(enabled=False):
            z, _ = model(x_raw.float(), adj_epoch)
        if args.l2norm_z:
            z = F.normalize(z, dim=1)

        B = min(args.pos_batch, tr_pos_s_all.shape[0])
        pos_idx = torch.randint(0, tr_pos_s_all.shape[0], (B,), device=device)
        pos_s = tr_pos_s_all[pos_idx]
        pos_d = tr_pos_d_all[pos_idx]


        ramp = _linear_ramp(
            ep=ep,
            total_epochs=args.epochs,
            ramp_frac=args.curriculum_frac,
            start_mult=args.curriculum_min,
        )
        cur_hard_frac = float(args.hard_frac) * ramp
        cur_rank_weight = float(args.rank_weight) * ramp


        hard_k = max(1, int(args.hard_k))
        hard_total = int(max(0, round(B * args.neg_ratio * cur_hard_frac)))

        hard_s_flat = torch.empty((0,), dtype=torch.long, device=device)
        hard_d_flat = torch.empty((0,), dtype=torch.long, device=device)
        hard_dst_mat = None

        if hard_total > 0:
            model_was_training = model.training
            scorer_was_training = scorer.training

            model.eval()
            scorer.eval()
            with torch.no_grad():
                with autocast(enabled=False):
                    z_eval, _ = model(x_raw.float(), adj_epoch)
                if args.l2norm_z:
                    z_eval = F.normalize(z_eval, dim=1)

                hard_dst_mat = mine_hard_negatives_topk_per_pos(
                    z_eval=z_eval,
                    x_raw=x_raw,
                    scorer_eval=scorer,
                    pos_s_idx=pos_s,
                    node_ids=node_ids,
                    circ_id_set=circ_id_set,
                    mir_id_set=mir_id_set,
                    circ_idx_pool=circ_idx_pool,
                    pos_by_mi=pos_by_mi,
                    hard_cand=args.hard_cand,
                    hard_k=hard_k,
                    rng=rng,
                    device=device,
                )

            if model_was_training:
                model.train()
            if scorer_was_training:
                scorer.train()

            hard_s_flat = pos_s.unsqueeze(1).repeat(1, hard_k).reshape(-1)
            hard_d_flat = hard_dst_mat.reshape(-1)

            if hard_s_flat.numel() > hard_total:
                hard_s_flat = hard_s_flat[:hard_total]
                hard_d_flat = hard_d_flat[:hard_total]

        neg_total = int(max(1, round(B * args.neg_ratio)))
        rand_total = max(0, neg_total - hard_s_flat.numel())
        if rand_total > 0:
            ridx = torch.randint(0, tr_neg_s_all.shape[0], (rand_total,), device=device)
            rand_s = tr_neg_s_all[ridx]
            rand_d = tr_neg_d_all[ridx]
        else:
            rand_s = torch.empty((0,), dtype=torch.long, device=device)
            rand_d = torch.empty((0,), dtype=torch.long, device=device)

        with autocast(enabled=(args.amp and (device.type == "cuda"))):
            pos_logit = scorer(z, x_raw, pos_s, pos_d)
            rand_logit = scorer(z, x_raw, rand_s, rand_d) if rand_s.numel() > 0 else torch.empty((0,), device=device)
            hard_logit_full = scorer(z, x_raw, hard_s_flat, hard_d_flat) if hard_s_flat.numel() > 0 else torch.empty((0,), device=device)


        if hard_logit_full.numel() > 0:
            hard_keep = _hardneg_keep_mask_from_logits(hard_logit_full, drop_th=args.neg_drop_th)
            hard_logit = hard_logit_full[hard_keep]
        else:
            hard_keep = torch.empty((0,), dtype=torch.bool, device=device)
            hard_logit = torch.empty((0,), device=device)

        loss = bce(pos_logit, torch.ones_like(pos_logit))

        if rand_logit.numel() > 0:
            loss = loss + bce(rand_logit, torch.zeros_like(rand_logit))

        if hard_logit.numel() > 0:
            p_hard = torch.sigmoid(hard_logit)
            # self-paced down-weight (matches your request: reduce impact when p is high)
            w = (1.0 - p_hard).clamp_min(1e-6) ** float(args.neg_focal_gamma)
            w = w * float(args.neg_focal_alpha)
            hard_bce = F.binary_cross_entropy_with_logits(hard_logit, torch.zeros_like(hard_logit), reduction="none")
            loss = loss + (w * hard_bce).mean()

        if cur_rank_weight > 0 and hard_dst_mat is not None:
            all_rank_logits = scorer(
                z, x_raw,
                pos_s.unsqueeze(1).repeat(1, hard_k).reshape(-1),
                hard_dst_mat.reshape(-1)
            ).reshape(B, hard_k)

            with torch.no_grad():
                rk_keep = _hardneg_keep_mask_from_logits(all_rank_logits.reshape(-1), drop_th=args.neg_drop_th).reshape(B, hard_k)

            if rk_keep.any():
                pos_rep = pos_logit.unsqueeze(1).expand(B, hard_k)
                pos_kept = pos_rep[rk_keep]
                neg_kept = all_rank_logits[rk_keep]

                if args.rank_loss == "bpr":
                    rank = (-F.logsigmoid(pos_kept - neg_kept)).mean()
                else:
                    rank = F.relu(float(args.rank_margin) - pos_kept + neg_kept).mean()

                loss = loss + float(cur_rank_weight) * rank


        loss = loss / float(max(1, args.grad_accum))
        scaler.scale(loss).backward()
        accum += 1
        if accum >= max(1, args.grad_accum):
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(scorer.parameters()), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            accum = 0


            if args.use_cosine:
                sched_cos.step()

            if ema_gat is not None:
                ema_gat.update(model)
            if ema_scorer is not None:
                ema_scorer.update(scorer)


        if (ep % args.eval_every == 0) or (ep == 1):
            val_auc, val_aupr = eval_edges_auc_aupr(
                model, scorer, x_raw, adj_train,
                va_pos_src, va_pos_dst, va_neg_src, va_neg_dst,
                device=device, l2norm_z=args.l2norm_z
            )

            if args.use_plateau:
                sched_plateau.step(val_auc)

            cur_lr = float(optimizer.param_groups[0]["lr"])
            history["epoch"].append(ep)
            history["loss"].append(float(loss.item()))
            history["val_auc"].append(float(val_auc))
            history["val_aupr"].append(float(val_aupr))
            history["lr"].append(cur_lr)

            print(
                f"[Fold {fold}] ep={ep:04d} "
                f"loss={loss.item():.4f} val_AUC={val_auc:.4f} val_AUPR={val_aupr:.4f} "
                f"lr={cur_lr:.2e} bad={bad}/{args.patience} "
                f"(ramp={ramp:.2f} hard_frac={cur_hard_frac:.3f} rank_w={cur_rank_weight:.3f})"
            )

            improved = (val_auc > best_auc + 1e-6) or (abs(val_auc - best_auc) <= 1e-6 and val_aupr > best_aupr + 1e-6)
            if improved:
                best_auc = float(val_auc)
                best_aupr = float(val_aupr)
                # Save EMA weights if enabled (usually improves test-time metrics)
                if (ema_gat is not None) and (ema_scorer is not None):
                    best_state = {
                        "gat": {k: v.detach().cpu().clone() for k, v in ema_gat.shadow.items()},
                        "scorer": {k: v.detach().cpu().clone() for k, v in ema_scorer.shadow.items()},
                    }
                else:
                    best_state = {
                        "gat": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "scorer": {k: v.detach().cpu().clone() for k, v in scorer.state_dict().items()},
                    }
                bad = 0
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"[Fold {fold}] Early stop @ ep={ep}, best_val_AUC={best_auc:.4f}, best_val_AUPR={best_aupr:.4f}")
                    break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state["gat"].items()})
        scorer.load_state_dict({k: v.to(device) for k, v in best_state["scorer"].items()})

    ckpt_path = os.path.join(save_dir, f"gat_pairsv2_fold{fold}.pt")
    torch.save(
        {"gat": model.state_dict(), "scorer": scorer.state_dict(), "best_val_auc": best_auc, "best_val_aupr": best_aupr, "ema_gat": (ema_gat.state_dict() if ema_gat is not None else None), "ema_scorer": (ema_scorer.state_dict() if ema_scorer is not None else None)},
        ckpt_path
    )
    print(f"[OK] saved: {ckpt_path}")

    model.eval()
    scorer.eval()
    with torch.no_grad():
        with autocast(enabled=False):
            z_final, _ = model(x_raw.float(), adj_train)
        if args.l2norm_z:
            z_final = F.normalize(z_final, dim=1)

    return model, scorer, z_final.detach().cpu(), history


# -------------------------
# 10) Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    # 9589
    # parser.add_argument("--pairs_csv", type=str, default="./data/CMI-9589/9589pair.csv")
    # parser.add_argument("--id_csv", type=str, default=".code/data/CMI-9589/id_from_9589pair.csv")
    # parser.add_argument("--circ_csv", type=str, default="./data/CMI-9589/circRNA.csv")
    # parser.add_argument("--mir_csv", type=str, default="./data/CMI-9589/miRNA.csv")
    # # 9905
    parser.add_argument("--pairs_csv", type=str, default="D:\项目文件夹\EGATCMI - FATE\code\data\CMI-9905\9905pairs.csv")
    parser.add_argument("--id_csv", type=str, default="./CMI-9905/id_from_CMI-9905pair.csv")
    parser.add_argument("--circ_csv", type=str, default="D:\项目文件夹\EGATCMI - FATE\code\data\CMI-9905\circRNA.csv")
    parser.add_argument("--mir_csv", type=str, default="D:\项目文件夹\EGATCMI - FATE\code\data\CMI-9905\miRNA.csv")

    parser.add_argument("--train_neg_exclude_global_pos", action="store_true", default=True,
                        help="(less strict) sample TRAIN negatives excluding all GLOBAL positives (may leak labels)")

    parser.add_argument("--rebuild_node_features", action="store_true", default=True)

    # BERT feature extraction (to avoid CUDA OOM, default is CPU)
    parser.add_argument("--bert_device", type=str, default="cpu", choices=["cpu", "cuda"],
                        help="Device for DNABERT/Transformer feature extraction. Default cpu to avoid OOM.")
    parser.add_argument("--bert_batch_size", type=int, default=8,
                        help="Batch size for sequence embedding extraction.")
    parser.add_argument("--bert_max_length", type=int, default=128,
                        help="Max token length for sequence embedding extraction.")
    parser.add_argument("--bert_pooling", type=str, default="cls", choices=["cls", "mean"],
                        help="Pooling strategy for sequence embeddings.")

    # GAT
    parser.add_argument("--no-cuda", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--epochs", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=0.005)
    # 0.005 0.945 5E-4
    parser.add_argument("--weight_decay", type=float, default=8e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--nb_heads", type=int, default=6)

    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--val_ratio", type=float, default=0.1)

    # embeddings + scorer
    parser.add_argument("--emb_dim", type=int, default=64)

    group_norm = parser.add_mutually_exclusive_group()
    group_norm.add_argument("--l2norm_z", dest="l2norm_z", action="store_true")
    group_norm.add_argument("--no_l2norm_z", dest="l2norm_z", action="store_false")
    parser.set_defaults(l2norm_z=True)

    group_wmd = parser.add_mutually_exclusive_group()
    group_wmd.add_argument("--use_wmd", dest="use_wmd", action="store_true")
    group_wmd.add_argument("--no_wmd", dest="use_wmd", action="store_false")
    parser.set_defaults(use_wmd=True)

    parser.add_argument("--raw_proj_dim", type=int, default=64)
    parser.add_argument("--mlp_hidden", type=int, default=256)
    parser.add_argument("--mlp_layers", type=int, default=3)
    parser.add_argument("--mlp_dropout", type=float, default=0.2)

    # sampling + hard negatives
    parser.add_argument("--pos_batch", type=int, default=2048)
    parser.add_argument("--neg_ratio", type=float, default=4.0)
    parser.add_argument("--hard_frac", type=float, default=0)
    #0.4  0
    parser.add_argument("--hard_cand", type=int, default=256)
    parser.add_argument("--hard_k", type=int, default=4)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--cls_threshold", type=float, default=0.5,
                        help="Decision threshold applied to sigmoid scores for Acc/Sen/Spe/Pre/MCC.")

    # ranking loss
    parser.add_argument("--rank_weight", type=float, default=0.0)
    # 0.3
    parser.add_argument("--rank_margin", type=float, default=0.5)

    # same-type edges
    parser.add_argument("--sim_topk_circ", type=int, default=15)
    parser.add_argument("--sim_topk_mir", type=int, default=15)
    parser.add_argument("--sim_threshold", type=float, default=0.65)
    parser.add_argument("--no_self_loops", action="store_true", default=False)

    parser.add_argument('--gat_layers', type=int, default=3, choices=[1, 2, 3, 4, 5],
                        help='number of GAT layers')
    parser.add_argument("--use_global_knn", action="store_true", default=False,
                        help="Enable Global same-type KNN overlay (circ-circ + mi-mi) built from ALL nodes.")
    parser.add_argument("--global_knn_fuse", type=str, default="max", choices=["max", "add"],
                        help="How to fuse overlay with base adj. 'max' is conservative (recommended).")
    parser.add_argument("--global_knn_topk_circ", type=int, default=8)
    parser.add_argument("--global_knn_topk_mir", type=int, default=8)
    parser.add_argument("--global_knn_threshold", type=float, default=0.3,
                        help="Cosine threshold for keeping KNN edges.")
    parser.add_argument("--global_knn_mutual", action="store_true", default=True,
                        help="Keep only mutual-KNN edges (more conservative).")
    parser.add_argument("--global_knn_no_mutual", dest="global_knn_mutual", action="store_false")
    parser.set_defaults(global_knn_mutual=True)
    parser.add_argument("--global_knn_lambda", type=float, default=0.7,
                        help="Edge weight scale: w = 1 + lambda * sim (keeps weights close to 1).")
    parser.add_argument("--global_knn_train_only", action="store_true", default=False,
                        help="If set, restrict KNN construction to TRAIN nodes only (more inductive).")


    parser.add_argument("--use_dense_sim", action="store_true", default=False,
                        help="Use dense same-type cosine similarity adjacency (circ-circ + mi-mi).")
    parser.add_argument("--dense_sim_threshold", type=float, default=0.0,
                        help="Cosine threshold for dense sim edges (<=0 keeps all).")
    parser.add_argument("--dense_sim_lambda", type=float, default=1.0,
                        help="Weight scaling for dense sim: w=1+lambda*sim^p.")
    parser.add_argument("--dense_sim_power", type=float, default=1.0,
                        help="Similarity power p (>=1) to sharpen: sim^p.")
    parser.add_argument("--dense_sim_fuse", type=str, default="max", choices=["max", "add"],
                        help="How to fuse dense sim overlay with base adj.")


    parser.add_argument("--refresh_graph_every", type=int, default=0,
                        help="If >0, refresh same-type overlay every N epochs using current embeddings z.")
    parser.add_argument("--refresh_graph_start", type=int, default=10,
                        help="Epoch to start refreshing the graph (only if refresh_graph_every>0).")
    parser.add_argument("--refresh_graph_use_dense", action="store_true", default=False,
                        help="If set, refresh uses dense similarity adjacency on z (else KNN on z).")
    parser.add_argument("--refresh_graph_topk_circ", type=int, default=64,
                        help="TopK for circ nodes when refreshing KNN overlay (ignored if use_dense).")
    parser.add_argument("--refresh_graph_topk_mir", type=int, default=64,
                        help="TopK for mi nodes when refreshing KNN overlay (ignored if use_dense).")
    parser.add_argument("--refresh_graph_threshold", type=float, default=0.0,
                        help="Cosine threshold for refresh overlay.")
    parser.add_argument("--refresh_graph_mutual", action="store_true", default=False,
                        help="Use mutual-KNN for refresh overlay (more conservative).")
    parser.add_argument("--refresh_graph_lambda", type=float, default=1.0,
                        help="Weight scaling for refresh overlay: w=1+lambda*sim^p.")
    parser.add_argument("--refresh_graph_power", type=float, default=1.0,
                        help="Similarity power p for refresh overlay.")
    parser.add_argument("--refresh_graph_fuse", type=str, default="max", choices=["max", "add"],
                        help="How to fuse refreshed overlay with the static base adj.")





    parser.add_argument("--proj_topk_mi", type=int, default=25)
    parser.add_argument("--proj_topk_circ", type=int, default=25)


    parser.add_argument("--grad_clip", type=float, default=1.0)


    parser.add_argument("--amp", action="store_true", default=True,
                        help="Use AMP mixed precision on CUDA (recommended).")
    parser.add_argument("--no_amp", dest="amp", action="store_false")
    parser.set_defaults(amp=True)

    parser.add_argument("--grad_accum", type=int, default=1,
                        help="Gradient accumulation steps (increase if GPU memory is tight).")

    parser.add_argument("--use_ema", action="store_true", default=True,
                        help="Track EMA weights and use them for best checkpoint selection.")
    parser.add_argument("--no_ema", dest="use_ema", action="store_false")
    parser.set_defaults(use_ema=False)
    parser.add_argument("--ema_decay", type=float, default=0.99)

    parser.add_argument("--dropedge", type=float, default=0.0,
                        help="DropEdge probability on adj (0 disables). Typical: 0.05~0.20")
    # 0.1
    # AdamW knobs
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_eps", type=float, default=1e-8)

    # LR schedule knobs
    parser.add_argument("--use_cosine", action="store_true", default=True,
                        help="Warmup+cosine LR schedule (recommended for score squeezing).")
    parser.add_argument("--no_cosine", dest="use_cosine", action="store_false")
    parser.set_defaults(use_cosine=True)

    parser.add_argument("--use_plateau", action="store_true", default=False,
                        help="Also use ReduceLROnPlateau on val_AUC (optional).")
    parser.add_argument("--warmup_frac", type=float, default=0.05,
                        help="Warmup fraction of total optimizer steps.")
    parser.add_argument("--min_lr", type=float, default=1e-6)

    parser.add_argument("--neg_drop_th", type=float, default=0.6,
                        help="Drop hard negatives with p(sigmoid(logit)) > th (likely unlabeled positives).")
    parser.add_argument("--neg_focal_gamma", type=float, default=2.0,
                        help="Down-weight power gamma for remaining hard negatives (self-paced/focal-style).")
    parser.add_argument("--neg_focal_alpha", type=float, default=1.0,
                        help="Scalar multiplier for hard-negative down-weight term.")


    parser.add_argument("--curriculum_frac", type=float, default=0.20,
                        help="First curriculum_frac of epochs linearly ramps hard_frac and rank_weight from 0 to target.")
    parser.add_argument("--curriculum_min", type=float, default=0.0,
                        help="Start multiplier at epoch 1 (usually 0.0).")


    parser.add_argument("--rank_loss", type=str, default="bpr", choices=["bpr", "hinge"],
                        help="Ranking loss type for pos vs hard neg. bpr is usually more stable.")

    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dir("./output")
    ensure_dir("./output/folds")

    device = torch.device("cuda" if (torch.cuda.is_available() and (not args.no_cuda)) else "cpu")
    print("Device:", device)


    if args.pairs_csv:
        pos_pairs_all_raw = read_pairs_csv_2col(args.pairs_csv)
    else:
        original_data = read_csv(args.interaction_csv)
        pos_pairs_all_raw = [[str(row[0]), str(row[1])] for row in original_data]

    pos_by_mi = build_pos_by_mi(pos_pairs_all_raw)


    circRNA_df = pd.read_csv(args.circ_csv, header=None)
    miRNA_df = pd.read_csv(args.mir_csv, header=None)

    circ_ids = circRNA_df.iloc[:, 0].astype(str).tolist()
    mir_ids = miRNA_df.iloc[:, 0].astype(str).tolist()
    circ_id_set = set(circ_ids)
    mir_id_set = set(mir_ids)

    global_pos_pairs = normalize_bipartite_pairs(pos_pairs_all_raw, mir_id_set, circ_id_set)
    global_pos_set = _pairs_to_set(global_pos_pairs)
    if len(global_pos_set) == 0:
        raise RuntimeError("[FATAL] global_pos_set is empty after normalization; check ID sets or interaction file format.")


    all_circRNA = list(set(row[1] for row in pos_pairs_all_raw))
    all_miRNA = list(set(row[0] for row in pos_pairs_all_raw))
    negative_samples = generate_negative_samples(pos_pairs_all_raw, all_circRNA, all_miRNA, seed=123)
    save_to_csv(negative_samples, "NegativeSamples.csv")
    data_final = np.vstack((pos_pairs_all_raw, negative_samples))
    save_to_csv(data_final, "PositiveAndNegativeSamples.csv")
    print("[OK] PositiveAndNegativeSamples.csv generated.")


    dnabert_path = "./output/DNABERT.csv"

    wmd_path = "./output/WMD.csv"

    need_electra = (not os.path.exists(dnabert_path)) or args.rebuild_node_features
    need_wmd = (not os.path.exists(wmd_path)) or args.rebuild_node_features

    if (not need_electra) and (not need_wmd):
        print("[OK] Found existing ELECTRA.csv/WMD.csv; skipping DNABERT inference.")
    else:
        model_name = "zhihan1996/DNA_bert_6"
        print(f"Loading DNABERT: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        # choose device for BERT extraction (default CPU to avoid CUDA OOM)
        if args.bert_device == "cuda" and (device.type == "cuda"):
            bert_device = device
        elif args.bert_device == "cuda" and torch.cuda.is_available() and (not args.no_cuda):
            bert_device = torch.device("cuda")
        else:
            bert_device = torch.device("cpu")

        try:
            model_bert = AutoModel.from_pretrained(model_name, trust_remote_code=False).to(bert_device)
        except Exception as e:
            if "out of memory" in str(e).lower():
                print("[WARN] CUDA OOM while loading BERT; falling back to CPU for embedding extraction.")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                bert_device = torch.device("cpu")
                model_bert = AutoModel.from_pretrained(model_name, trust_remote_code=False).to(bert_device)
            else:
                raise

        circ_seqs = circRNA_df.iloc[:, 1].astype(str).tolist()
        mir_seqs = miRNA_df.iloc[:, 1].astype(str).tolist()

        print("Extract circRNA DNABERT features...")
        circ_emb = extract_features_batch(
            circ_seqs, tokenizer, model_bert, bert_device,
            k=6, max_length=args.bert_max_length, batch_size=args.bert_batch_size, pooling=args.bert_pooling
        )
        print("Extract miRNA DNABERT features...")
        mir_emb = extract_features_batch(
            mir_seqs, tokenizer, model_bert, bert_device,
            k=6, max_length=args.bert_max_length, batch_size=args.bert_batch_size, pooling=args.bert_pooling
        )
        try:
            del model_bert
        except NameError:
            pass
        if 'bert_device' in locals() and getattr(bert_device, 'type', '') == 'cuda':
            torch.cuda.empty_cache()


        if need_electra:
            merged_emb = np.vstack([circ_emb, mir_emb]).astype(np.float32)
            merged_ids = circ_ids + mir_ids
            df_e = pd.DataFrame(merged_emb)
            df_e.insert(0, "ID", merged_ids)
            df_e.to_csv(dnabert_path, index=False, header=False)
            print("[OK] output/ELECTRA.csv generated (RAW DNABERT; fold-wise PCA later).")

        if need_wmd:
            print("Compute distance matrices (DNABERT) ...")
            circ_dist = calculate_similarity_matrix_from_embeddings(circ_emb, device=device, chunk_size=512)
            mir_dist = calculate_similarity_matrix_from_embeddings(mir_emb, device=device, chunk_size=512)

            pca2 = PCA(n_components=2, random_state=123)
            circ_2d = pca2.fit_transform(circ_dist).astype(np.float32)
            pca2b = PCA(n_components=2, random_state=123)
            mir_2d = pca2b.fit_transform(mir_dist).astype(np.float32)

            df_c = pd.DataFrame(circ_2d)
            df_c.insert(0, "id", circ_ids)
            df_m = pd.DataFrame(mir_2d)
            df_m.insert(0, "id", mir_ids)

            df_w = pd.concat([df_c, df_m], axis=0)
            df_w.to_csv(wmd_path, index=False, header=False)
            print("[OK] output/WMD.csv generated.")

    electra_raw_dict = load_embedding_dict(dnabert_path)
    wmd_dict = load_embedding_dict(wmd_path) if args.use_wmd else None

    if args.pairs_csv:
        fold_iter = build_kfold_splits_from_pairs(
            pos_pairs_all=normalize_bipartite_pairs(pos_pairs_all_raw, mir_id_set, circ_id_set),
            mir_ids=mir_ids,
            circ_ids=circ_ids,
            n_splits=5,
            val_ratio=args.val_ratio,
            seed=123,
            train_neg_exclude_global_pos=args.train_neg_exclude_global_pos,
            add_self_loops_in_base_adj=False,
        )
    else:
        if build_kfold_splits_rebuild_graph is None:
            raise RuntimeError("utils.py is required unless --pairs_csv is provided")
        fold_iter = build_kfold_splits_rebuild_graph(
            interaction_csv=args.interaction_csv,
            id_csv=args.id_csv,
            n_splits=5,
            val_ratio=args.val_ratio,
            seed=123,
        )

    fold_metrics = []

    for fold_data in fold_iter:
        fold = fold_data["fold"]
        node_ids = [str(x) for x in fold_data["node_ids"]]
        node2idx = fold_data["node2idx"]

        adj_train = fold_data["adj_train"]
        if adj_train.is_sparse:
            adj_train = adj_train.to_dense()
        adj_train = adj_train.float().to(device)

        train_pos = normalize_bipartite_pairs(fold_data["train_pos"], mir_id_set, circ_id_set)
        train_neg = normalize_bipartite_pairs(fold_data["train_neg"], mir_id_set, circ_id_set)
        val_pos = normalize_bipartite_pairs(fold_data["val_pos"], mir_id_set, circ_id_set)
        val_neg = normalize_bipartite_pairs(fold_data["val_neg"], mir_id_set, circ_id_set)
        test_pos = normalize_bipartite_pairs(fold_data["test_pos"], mir_id_set, circ_id_set)
        test_neg = normalize_bipartite_pairs(fold_data["test_neg"], mir_id_set, circ_id_set)

        pos_by_mi_train = build_pos_by_mi(train_pos)

        sanity_check_pairs_oriented(train_pos, mir_id_set, circ_id_set, f"fold{fold}/train_pos")
        sanity_check_pairs_oriented(val_pos, mir_id_set, circ_id_set, f"fold{fold}/val_pos")
        sanity_check_pairs_oriented(test_pos, mir_id_set, circ_id_set, f"fold{fold}/test_pos")
        sanity_check_pairs_oriented(train_neg, mir_id_set, circ_id_set, f"fold{fold}/train_neg")
        sanity_check_pairs_oriented(val_neg, mir_id_set, circ_id_set, f"fold{fold}/val_neg")
        sanity_check_pairs_oriented(test_neg, mir_id_set, circ_id_set, f"fold{fold}/test_neg")

        sanity_check_negatives_not_in_global_pos(val_neg, global_pos_set, f"fold{fold}/val_neg")
        sanity_check_negatives_not_in_global_pos(test_neg, global_pos_set, f"fold{fold}/test_neg")

        sanity_check_split_disjoint(train_pos, val_pos, test_pos, name_prefix=f"fold{fold}")

        tr_pos_src, tr_pos_dst = edge_list_to_index(train_pos, node2idx)
        tr_neg_src, tr_neg_dst = edge_list_to_index(train_neg, node2idx)
        va_pos_src, va_pos_dst = edge_list_to_index(val_pos, node2idx)
        va_neg_src, va_neg_dst = edge_list_to_index(val_neg, node2idx)
        te_pos_src, te_pos_dst = edge_list_to_index(test_pos, node2idx)
        te_neg_src, te_neg_dst = edge_list_to_index(test_neg, node2idx)

        with torch.no_grad():
            for (s, d) in zip(va_pos_src, va_pos_dst):
                if adj_train[s, d].item() > 0.0 or adj_train[d, s].item() > 0.0:
                    raise RuntimeError(f"[LEAK] fold={fold}: val edge exists in adj_train: ({s},{d})")
            for (s, d) in zip(te_pos_src, te_pos_dst):
                if adj_train[s, d].item() > 0.0 or adj_train[d, s].item() > 0.0:
                    raise RuntimeError(f"[LEAK] fold={fold}: test edge exists in adj_train: ({s},{d})")

        print(
            f"\n================ Fold {fold} ================\n"
            f"N={len(node_ids)} | train_pos={len(train_pos)} val_pos={len(val_pos)} test_pos={len(test_pos)}"
        )

        train_node_set = _collect_train_nodes_from_train_pos(train_pos)
        train_cov = len([nid for nid in node_ids if nid in train_node_set]) / max(1, len(node_ids))
        print(f"[Fold {fold}] PCA fit nodes: {len(train_node_set)} (coverage in fold node_ids: {train_cov:.3f})")

        electra_dict = build_fold_pca_feature_dict(
            node_ids=node_ids,
            raw_feat_dict=electra_raw_dict,
            train_node_set=train_node_set,
            n_components=128,
            seed=123,
        )

        dicts = [electra_dict]
        if args.use_wmd and (wmd_dict is not None):
            dicts.append(wmd_dict)
        x_raw = build_node_tensor_multi(node_ids, dicts, device, normalize_each=True, final_norm=False)

        if not torch.isfinite(x_raw).all():
            raise RuntimeError(f"[SANITY FAIL] fold={fold}: x_raw contains NaN/Inf")


        if args.use_dense_sim:
            dense_adj = build_same_type_dense_sim_adj(
                node_features=x_raw,
                node_ids=node_ids,
                circ_id_set=circ_id_set,
                mir_id_set=mir_id_set,
                sim_threshold=args.dense_sim_threshold,
                lambda_w=args.dense_sim_lambda,
                add_self_loops=(not args.no_self_loops),
                sim_power=args.dense_sim_power,
            )
            adj_train = fuse_adjacency(adj_train, dense_adj, mode=args.dense_sim_fuse)
            with torch.no_grad():
                A = adj_train
                nnz = int((A > 0).sum().item())
                N = A.size(0)
                dens = nnz / float(N * N)
                w_mean = float(A[A > 0].mean().item())
                w_max = float(A.max().item())
                print(f"[Fold {fold}] adj stats: nnz={nnz} dens={dens:.4f} w_mean={w_mean:.3f} w_max={w_max:.3f}")

        elif args.use_global_knn:
            restrict_set = train_node_set if args.global_knn_train_only else None
            knn_adj = build_global_same_type_knn_adj(
                node_features=x_raw,
                node_ids=node_ids,
                circ_id_set=circ_id_set,
                mir_id_set=mir_id_set,
                topk_circ=args.global_knn_topk_circ,
                topk_mir=args.global_knn_topk_mir,
                sim_threshold=args.global_knn_threshold,
                mutual=args.global_knn_mutual,
                lambda_w=args.global_knn_lambda,
                add_self_loops=(not args.no_self_loops),
                restrict_node_set=restrict_set,
            )
            adj_train = fuse_adjacency(adj_train, knn_adj, mode=args.global_knn_fuse)

        else:
            adj_train = add_same_type_similarity_edges(
                adj_train=adj_train,
                node_features=x_raw,
                node_ids=node_ids,
                circ_id_set=circ_id_set,
                mir_id_set=mir_id_set,
                topk_circ=args.sim_topk_circ,
                topk_mir=args.sim_topk_mir,
                sim_threshold=args.sim_threshold,
                add_self_loops=(not args.no_self_loops),
            )


        adj_train = add_train_cointeraction_projection_edges(
            adj_train=adj_train,
            train_pos_pairs_mi_circ=train_pos,
            node2idx=node2idx,
            topk_mi=args.proj_topk_mi,
            topk_circ=args.proj_topk_circ,
        )

        sanity_check_adj_valid(adj_train, name=f"fold{fold}/adj_train")

        circ_idx_pool = [i for i, nid in enumerate(node_ids) if nid in circ_id_set]
        if len(circ_idx_pool) == 0:
            raise RuntimeError(f"[FATAL] fold={fold}: no circ nodes found in node_ids; check id sets.")

        model, scorer, node_emb_cpu, history = train_one_fold_end2end(
            fold=fold,
            x_raw=x_raw,
            adj_train=adj_train,
            tr_pos_src=tr_pos_src, tr_pos_dst=tr_pos_dst,
            tr_neg_src=tr_neg_src, tr_neg_dst=tr_neg_dst,
            va_pos_src=va_pos_src, va_pos_dst=va_pos_dst,
            va_neg_src=va_neg_src, va_neg_dst=va_neg_dst,
            args=args,
            device=device,
            node_ids=node_ids,
            circ_id_set=circ_id_set,
            mir_id_set=mir_id_set,
            circ_idx_pool=circ_idx_pool,
            pos_by_mi=pos_by_mi_train,
            save_dir="./output/folds",
        )

        test_metrics = eval_edges_full_metrics(
            model, scorer, x_raw, adj_train,
            te_pos_src, te_pos_dst, te_neg_src, te_neg_dst,
            device=device, l2norm_z=args.l2norm_z, threshold=args.cls_threshold
        )
        print(
            f"[Fold {fold}] TEST AUC={test_metrics['AUC']:.4f} | TEST AUPR={test_metrics['AUPR']:.4f} | "
            f"Acc. (%)={test_metrics['ACC'] * 100:.2f} | Sen. (%)={test_metrics['SEN'] * 100:.2f} | "
            f"Spe. (%)={test_metrics['SPE'] * 100:.2f} | Pre. (%)={test_metrics['PRE'] * 100:.2f} | "
            f"MCC. (%)={test_metrics['MCC'] * 100:.2f}"
        )
        fold_metrics.append((fold, test_metrics))

        pd.DataFrame(history).to_csv(f"./output/folds/history_fold{fold}.csv", index=False)

        emb_df = pd.DataFrame(node_emb_cpu.numpy())
        emb_df.insert(0, "ID", node_ids)
        emb_path = f"./output/folds/Z_fold{fold}.csv"
        emb_df.to_csv(emb_path, index=False, header=False)

    print("\n================ SUMMARY ================")
    for fold, metrics in fold_metrics:
        print(
            f"Fold {fold}: TEST AUC={metrics['AUC']:.4f} | TEST AUPR={metrics['AUPR']:.4f} | "
            f"Acc. (%)={metrics['ACC'] * 100:.2f} | Sen. (%)={metrics['SEN'] * 100:.2f} | "
            f"Spe. (%)={metrics['SPE'] * 100:.2f} | Pre. (%)={metrics['PRE'] * 100:.2f} | "
            f"MCC. (%)={metrics['MCC'] * 100:.2f}"
        )

    if len(fold_metrics) > 0:
        aucs = [x[1]['AUC'] for x in fold_metrics]
        auprs = [x[1]['AUPR'] for x in fold_metrics]
        accs = [x[1]['ACC'] * 100 for x in fold_metrics]
        sens = [x[1]['SEN'] * 100 for x in fold_metrics]
        spes = [x[1]['SPE'] * 100 for x in fold_metrics]
        pres = [x[1]['PRE'] * 100 for x in fold_metrics]
        mccs = [x[1]['MCC'] * 100 for x in fold_metrics]

        print(f"Mean TEST AUC : {float(np.mean(aucs)):.4f} ± {float(np.std(aucs)):.4f}")
        print(f"Mean TEST AUPR: {float(np.mean(auprs)):.4f} ± {float(np.std(auprs)):.4f}")
        print(f"Mean Acc. (%): {float(np.mean(accs)):.2f} ± {float(np.std(accs)):.2f}")
        print(f"Mean Sen. (%): {float(np.mean(sens)):.2f} ± {float(np.std(sens)):.2f}")
        print(f"Mean Spe. (%): {float(np.mean(spes)):.2f} ± {float(np.std(spes)):.2f}")
        print(f"Mean Pre. (%): {float(np.mean(pres)):.2f} ± {float(np.std(pres)):.2f}")
        print(f"Mean MCC. (%): {float(np.mean(mccs)):.2f} ± {float(np.std(mccs)):.2f}")

if __name__ == "__main__":
    main()