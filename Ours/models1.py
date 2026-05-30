
import torch
import torch.nn as nn
import torch.nn.functional as F



class SpecialSpmmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, indices, values, shape, b):
        assert indices.requires_grad is False
        a = torch.sparse_coo_tensor(indices, values, shape)
        ctx.save_for_backward(a, b)
        ctx.N = shape[0]
        return torch.matmul(a.float(), b.float()).to(b.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        a, b = ctx.saved_tensors
        grad_values = None
        grad_b = None

        if ctx.needs_input_grad[1]:

            grad_a_dense = grad_output.matmul(b.t())
            edge_idx = a._indices()[0, :] * ctx.N + a._indices()[1, :]
            grad_values = grad_a_dense.reshape(-1)[edge_idx]

        if ctx.needs_input_grad[3]:

            grad_b = a.t().matmul(grad_output)

        return None, grad_values, None, grad_b


class SpecialSpmm(nn.Module):
    def forward(self, indices, values, shape, b):
        return SpecialSpmmFunction.apply(indices, values, shape, b)



class EdgeGraphAttentionLayer(nn.Module):


    def __init__(self, in_features, out_features, dropout, alpha, concat=True,
                 use_edge_weight=True, use_edge_conf=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.concat = concat
        self.use_edge_weight = use_edge_weight
        self.use_edge_conf = use_edge_conf

        self.W = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)


        self.a = nn.Parameter(torch.empty(2 * out_features + 2, 1))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.attn_dropout = nn.Dropout(dropout)
        self.feat_dropout = nn.Dropout(dropout)
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.special_spmm = SpecialSpmm()

        self.log_tau = nn.Parameter(torch.tensor(0.0))
        self.beta_w = nn.Parameter(torch.tensor(0.5))


        if self.use_edge_conf:
            hid = max(16, out_features // 2)
            self.edge_mlp = nn.Sequential(
                nn.Linear(2 * out_features + 2, hid),
                nn.LeakyReLU(alpha),
                nn.Linear(hid, 1)
            )


        self._cache_key = None
        self._cache_edge = None

    def _get_edge_index(self, adj):
        key = (adj.data_ptr(), adj.shape)
        if self._cache_key == key and self._cache_edge is not None:
            return self._cache_edge
        edge = adj.nonzero(as_tuple=False).t().contiguous()
        self._cache_key = key
        self._cache_edge = edge
        return edge

    def forward(self, x, adj, semantic_sim=None):
        device = x.device
        N = x.size(0)

        x = self.feat_dropout(x)

        edge = self._get_edge_index(adj)
        if edge.numel() == 0:
            h = torch.mm(x, self.W)
            return F.elu(h) if self.concat else h

        E = edge.size(1)
        h = torch.mm(x, self.W)

        h_i = h[edge[0]]
        h_j = h[edge[1]]

        if semantic_sim is None:
            sem = torch.zeros((E, 1), device=device, dtype=h.dtype)
        else:
            sem = semantic_sim.reshape(-1, 1).to(device=device, dtype=h.dtype)
            if sem.size(0) != E:
                raise ValueError(f"semantic_sim length mismatch: got {sem.size(0)} but E={E}")

        if self.use_edge_weight:
            w = adj[edge[0], edge[1]].to(device=device, dtype=h.dtype).reshape(-1, 1)
            w = w.clamp_min(1e-6)
            w_log = torch.log(w)
        else:
            w_log = torch.zeros((E, 1), device=device, dtype=h.dtype)

        edge_h = torch.cat([h_i, h_j, sem, w_log], dim=1)

        e_raw = self.leakyrelu(edge_h.matmul(self.a)).squeeze(1)

        if self.use_edge_weight:
            e_raw = e_raw + self.beta_w * w_log.squeeze(1)

        src = edge[0]
        min_val = torch.finfo(e_raw.dtype).min
        e_max = torch.full((N,), min_val, device=device, dtype=e_raw.dtype)
        e_max = e_max.scatter_reduce(0, src, e_raw, reduce="amax", include_self=True)

        tau = torch.exp(self.log_tau).clamp(0.5, 5.0)
        e = torch.exp((e_raw - e_max[src]) / tau)

        if self.use_edge_conf:
            conf = torch.sigmoid(self.edge_mlp(edge_h)).squeeze(1)
            e = e * conf

        e = self.attn_dropout(e)

        ones = torch.ones((N, 1), device=device, dtype=h.dtype)
        e_rowsum = self.special_spmm(edge, e, torch.Size([N, N]), ones).clamp_min(1e-12)

        h_prime = self.special_spmm(edge, e, torch.Size([N, N]), h)
        h_prime = h_prime / e_rowsum

        return F.elu(h_prime) if self.concat else h_prime




# -------------------------
class GAT(nn.Module):


        def __init__(self, nfeat, nhid, nclass, dropout, alpha, nheads, gat_layers=2):
            super().__init__()
            assert gat_layers in [1, 2, 3, 4, 5], f"gat_layers must be 1/2/3/4/5, got {gat_layers}"

            self.dropout = dropout
            self.nheads = nheads
            self.gat_layers = gat_layers


            if gat_layers == 1:
                self.input_attentions = None
                self.hidden_attentions = None
                self.out_att = EdgeGraphAttentionLayer(
                    nfeat, nclass, dropout=dropout, alpha=alpha, concat=False
                )
            else:

                self.input_attentions = nn.ModuleList([
                    EdgeGraphAttentionLayer(
                        nfeat, nhid, dropout=dropout, alpha=alpha, concat=True
                    )
                    for _ in range(nheads)
                ])


                self.hidden_attentions = nn.ModuleList([
                    nn.ModuleList([
                        EdgeGraphAttentionLayer(
                            nhid * nheads, nhid, dropout=dropout, alpha=alpha, concat=True
                        )
                        for _ in range(nheads)
                    ])
                    for _ in range(gat_layers - 2)
                ])

                self.out_att = EdgeGraphAttentionLayer(
                    nhid * nheads, nclass, dropout=dropout, alpha=alpha, concat=False
                )

        def forward(self, x, adj, semantic_sim=None):
            x = F.dropout(x, self.dropout, training=self.training)

            if self.gat_layers == 1:
                emb = F.elu(self.out_att(x, adj, semantic_sim=semantic_sim))
                logp = F.log_softmax(emb, dim=1)
                return emb, logp

            x = torch.cat(
                [att(x, adj, semantic_sim=semantic_sim) for att in self.input_attentions],
                dim=1
            )
            x = F.dropout(x, self.dropout, training=self.training)

            for block in self.hidden_attentions:
                x = torch.cat(
                    [att(x, adj, semantic_sim=semantic_sim) for att in block],
                    dim=1
                )
                x = F.dropout(x, self.dropout, training=self.training)


            emb = F.elu(self.out_att(x, adj, semantic_sim=semantic_sim))
            logp = F.log_softmax(emb, dim=1)
            return emb, logp


class SpGAT(GAT):
    pass

