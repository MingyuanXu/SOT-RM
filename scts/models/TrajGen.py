import copy
from abc import ABC, abstractmethod

import numpy as np
import torch
import math 
from ..util.functional import zero_com,edges_from_nodes
from einops import rearrange, repeat
def adj_to_attn_mask(adj_matrix, pos_inf=False):
    """Assumes adj_matrix is only 0s and 1s"""

    inf = float("inf") if pos_inf else float("-inf")
    attn_mask = torch.zeros_like(adj_matrix.float())
    attn_mask[adj_matrix == 0] = inf

    # Ensure nodes with no connections (fake nodes) don't have all -inf in the attn mask
    # Otherwise we would have problems when softmaxing
    n_nodes = adj_matrix.sum(dim=-1)
    attn_mask[n_nodes == 0] = 0.0

    return attn_mask


# *************************************************************************************************
# *********************************** Helper Classes **********************************************
# *************************************************************************************************


class CoordNorm(torch.nn.Module):
    """Coordinate normalisation layer for coordinate sets with inductive bias towards molecules

    This layer allows 4 different types of coordinate normalisation (defined in the norm argument):
        1. 'none' - The coordinates are zero-centred and multiplied by learnable weights
        2. 'gvp' - Coords are zero-centred, scaled by learnable weights and each is scaled by sqrt(n_sets) / ||x_i||_2
        3. 'length' - Coords are zero-centred, multiplied by learnable weights and scaled by 1 / avg vector length

    Note that 'length' provides the same coordinate normalisation that is commonly used in current models but adapted
    to multiple coordinate sets, thereby allowing easier comparison to existing approaches.
    """

    def __init__(self, n_hidden_sets, norm="length", eps=1e-6):
        super().__init__()

        norm = "none" if norm is None else norm
        if norm not in ["none", "gvp", "length"]:
            raise ValueError(f"Unknown normalisation type '{norm}'")

        self.n_hidden_sets = n_hidden_sets
        self.norm = norm
        self.eps = eps

        self.set_weights = torch.nn.Parameter(torch.ones((1, n_hidden_sets, 1, 1)))

    def forward(self, coord_sets, node_mask):
        """Apply coordinate normlisation layer

        Args:
            coord_sets (torch.Tensor): Coordinate tensor, shape [batch_size, n_sets, n_nodes, 3]
            node_mask (torch.Tensor): Mask for nodes, shape [batch_size, n_sets, n_nodes], 1 for real, 0 otherwise

        Returns:
            torch.Tensor: Normalised coords, shape [batch_size, n_sets, n_nodes, 3]
        """

        # Zero the CoM in case it isn't already
        coord_sets = zero_com(coord_sets, node_mask)
        coord_sets = coord_sets * node_mask.unsqueeze(-1)

        n_atoms = node_mask.sum(dim=-1, keepdim=True)
        lengths = torch.linalg.vector_norm(coord_sets, dim=-1)

        if self.norm == "length":
            scaled_lengths = lengths.sum(dim=-1, keepdim=True) / n_atoms
            coord_div = scaled_lengths.unsqueeze(-1) + self.eps

        elif self.norm == "gvp":
            coord_div = (lengths.unsqueeze(-1) + self.eps) / np.sqrt(self.n_hidden_sets)

        else:
            coord_div = torch.ones_like(coord_sets)

        coord_sets = (coord_sets * self.set_weights) / coord_div
        coord_sets = coord_sets * node_mask.unsqueeze(-1)
        return coord_sets

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)

class EdgeMessages(torch.nn.Module):
    def __init__(self, d_model, d_message, d_edge, d_out, n_hidden_sets, d_ff=None, eps=1e-6):
        super().__init__()

        edge_feats = 0 if d_edge is None else d_edge
        d_ff = d_out if d_ff is None else d_ff

        extra_feats = n_hidden_sets + edge_feats
        in_feats = (d_message * 2) + extra_feats

        self.n_hidden_sets = n_hidden_sets
        self.d_edge = d_edge
        self.eps = eps

        self.coord_norm = CoordNorm(n_hidden_sets, norm="none")
        self.node_norm = torch.nn.LayerNorm(d_model)
        self.edge_norm = torch.nn.LayerNorm(d_edge) if d_edge is not None else None

        self.node_proj = torch.nn.Linear(d_model, d_message)
        self.message_mlp = torch.nn.Sequential(
            torch.nn.Linear(in_feats, d_ff), torch.nn.SiLU(inplace=False), torch.nn.Linear(d_ff, d_out)
        )

    def forward(self, coords, node_feats, node_mask, edge_feats=None):
        """Compute edge messages

        Args:
            coords (torch.Tensor): Coordinate tensor, shape [batch_size, n_sets, n_nodes, 3]
            node_feats (torch.Tensor): Node features, shape [batch_size, n_nodes, d_model]
            node_mask (torch.Tensor): Mask for nodes, shape [batch_size, n_sets, n_nodes], 1 for real, 0 otherwise
            edge_feats (torch.Tensor): Incoming edge features, shape [batch_size, n_nodes, n_nodes, d_edge]

        Returns:
            torch.Tensor: Edge messages tensor, shape [batch_size, n_nodes, n_nodes, d_out]
        """

        batch_size, n_nodes, _ = tuple(node_feats.shape)

        node_feats = self.node_norm(node_feats)

        coords = self.coord_norm(coords, node_mask).flatten(0, 1)
        coord_dotprods = torch.bmm(coords, coords.transpose(1, 2))
        coord_feats = coord_dotprods.unflatten(0, (-1, self.n_hidden_sets)).movedim(1, -1)

        # Project to smaller dimension and create pairwise node features
        node_feats = self.node_proj(node_feats)
        node_feats_start = node_feats.unsqueeze(2).expand(batch_size, n_nodes, n_nodes, -1)
        node_feats_end = node_feats.unsqueeze(1).expand(batch_size, n_nodes, n_nodes, -1)
        node_pairs = torch.cat((node_feats_start, node_feats_end), dim=-1)

        in_edge_feats = torch.cat((node_pairs, coord_feats), dim=3)
        
        edge_feats = self.edge_norm(edge_feats)
        in_edge_feats = torch.cat((in_edge_feats, edge_feats), dim=-1)

        return self.message_mlp(in_edge_feats)


class NodeAttention(torch.nn.Module):
    def __init__(self, d_model, n_attn_heads, d_attn=None):
        super().__init__()

        d_attn = d_model if d_attn is None else d_attn
        d_head = d_model // n_attn_heads

        if d_attn % n_attn_heads != 0:
            raise ValueError("n_attn_heads must divide d_model (or d_attn if provided) exactly.")

        self.d_model = d_model
        self.d_attn = d_attn
        self.n_attn_heads = n_attn_heads
        self.d_head = d_head

        self.feat_norm = torch.nn.LayerNorm(d_model)
        self.in_proj = torch.nn.Linear(d_model, d_attn)
        self.out_proj = torch.nn.Linear(d_attn, d_model)

    def forward(self, node_feats, messages, adj_matrix):
        """Accumulate edge messages to each node using attention-based message passing

        Args:
            node_feats (torch.Tensor): Node feature tensor, shape [batch_size, n_nodes, d_model]
            messages (torch.Tensor): Messages tensor, shape [batch_size, n_nodes, n_nodes, d_message]
            adj_matrix (torch.Tensor): Adjacency matrix, shape [batch_size, n_nodes, n_nodes]

        Returns:
            torch.Tensor: Accumulated node features, shape [batch_size, n_nodes, d_model]
        """

        attn_mask = adj_to_attn_mask(adj_matrix)
        messages = messages + attn_mask.unsqueeze(3)
        attentions = torch.softmax(messages, dim=2)

        node_feats = self.feat_norm(node_feats)
        proj_feats = self.in_proj(node_feats)
        head_feats = proj_feats.unflatten(-1, (self.n_attn_heads, self.d_head))

        # Put n_heads into the batch dim for both the features and the attentions
        # head_feats shape [B * n_heads, n_nodes, d_head]
        # attentions shape [B * n_heads, n_nodes, n_nodes]
        head_feats = head_feats.movedim(-2, 1).flatten(0, 1)
        attentions = attentions.movedim(-1, 1).flatten(0, 1)

        attn_out = torch.bmm(attentions, head_feats)

        # Apply variance preserving updates as proposed in GNN-VPA (https://arxiv.org/abs/2403.04747)
        weights = torch.sqrt((attentions**2).sum(dim=-1))
        attn_out = attn_out * weights.unsqueeze(-1)

        attn_out = attn_out.unflatten(0, (-1, self.n_attn_heads))
        attn_out = attn_out.movedim(1, -2).flatten(2, 3)
        return self.out_proj(attn_out)


class CoordAttention(torch.nn.Module):
    def __init__(self, n_hidden_sets, proj_sets=None, coord_norm="length", eps=1e-6):
        super().__init__()

        proj_sets = n_hidden_sets if proj_sets is None else proj_sets

        self.eps = eps

        self.coord_norm = CoordNorm(n_hidden_sets, norm=coord_norm)
        self.coord_proj = torch.nn.Linear(n_hidden_sets, proj_sets, bias=False)
        self.attn_proj = torch.nn.Linear(proj_sets, n_hidden_sets, bias=False)

    def forward(self, coord_sets, messages, adj_matrix, node_mask):
        """Compute an attention update for coordinate sets

        Args:
            coord_sets (torch.Tensor): Coordinate tensor, shape [batch_size, n_sets, n_nodes, 3]
            messages (torch.Tensor): Messages tensor, shape [batch_size, n_nodes, n_nodes, proj_sets]
            adj_matrix (torch.Tensor): Adjacency matrix, shape [batch_size, n_nodes, n_nodes]
            node_mask (torch.Tensor): Mask for nodes, shape [batch_size, n_sets, n_nodes], 1 for real, 0 otherwise

        Returns:
            torch.Tensor: Updated coordinate sets, shape [batch_size, n_sets, n_nodes, 3]
        """

        coord_sets = self.coord_norm(coord_sets, node_mask)
        proj_coord_sets = self.coord_proj(coord_sets.transpose(1, -1))

        # proj_coord_sets shape [B, 3, N, P]
        # norm_dists shape [B, 1, N, N, P]
        vec_dists = proj_coord_sets.unsqueeze(3) - proj_coord_sets.unsqueeze(2)
        lengths = torch.linalg.vector_norm(vec_dists, dim=1, keepdim=True)
        norm_dists = vec_dists / (lengths + self.eps)

        attn_mask = adj_to_attn_mask(adj_matrix)
        messages = messages + attn_mask.unsqueeze(3)
        attentions = torch.softmax(messages, dim=2)

        # Dim 1 is currently 1 on dists so we need to unsqueeze attentions
        updates = norm_dists * attentions.unsqueeze(1)
        updates = updates.sum(dim=3)

        # Apply variance preserving updates as proposed in GNN-VPA (https://arxiv.org/abs/2403.04747)
        weights = torch.sqrt((attentions**2).sum(dim=2))
        updates = updates * weights.unsqueeze(1)

        # updates shape [B, 3, N, P] -> [B, S, N, 3]
        return self.attn_proj(updates).transpose(1, -1)


class LengthsTrajMLP(torch.nn.Module):
    def __init__(self, d_model, n_hidden_sets, d_ff=None):
        super().__init__()

        d_ff = d_model * 4 if d_ff is None else d_ff

        self.n_hidden_sets = n_hidden_sets
        self.node_ff = torch.nn.Sequential(
            torch.nn.Linear(d_model + n_hidden_sets, d_ff),
            torch.nn.SiLU(inplace=False),
            torch.nn.Linear(d_ff, d_model)
        )

    def forward(self, coord_sets, node_feats):
        """Pass data through the layer

        Assumes coords and node_feats have already been normalised

        Args:
            coord_sets (torch.Tensor): Coordinate tensor, shape [batch_size, n_sets, n_nodes, 3]
            node_feats (torch.Tensor): Node feature tensor, shape [batch_size, n_sets, n_nodes, d_model]

        Returns:
            torch.Tensor: Updated node features, shape [batch_size, n_nodes, d_model]
        """

        # 每个节点各组坐标长度（旋转不变），形状 [B, S, N]
        lengths = torch.linalg.vector_norm(coord_sets, dim=-1)  # [B, S, N]
        # 将长度向量（跨 S 组）拼到每个组的节点特征后面
        # 先做 [B, N, S]，再扩为 [B, S, N, S] 以便与 [B, S, N, d_model] 拼接
        lengths_all = lengths.movedim(1, -1)                    # [B, N, S]
        lengths_expand = lengths_all.unsqueeze(1).expand(-1, self.n_hidden_sets, -1, -1)  # [B, S, N, S]
        #print (node_feats.shape,lengths_expand.shape)
        if len(node_feats.shape)==3:
            node_feats=node_feats.unsqueeze(1)
        in_feats = torch.cat((node_feats, lengths_expand), dim=-1)  # [B, S, N, d_model + S]
        return self.node_ff(in_feats)

class EquivariantTrajMLP(torch.nn.Module):
    def __init__(self, d_model, n_hidden_sets, proj_sets=None, rank=32):
        super().__init__()
        proj_sets = n_hidden_sets if proj_sets is None else proj_sets
        self.proj_sets = proj_sets
        self.rank = rank

        # 不变侧
        self.node_proj = torch.nn.Sequential(
            torch.nn.Linear(d_model, proj_sets),
            torch.nn.SiLU(inplace=False),
            torch.nn.Linear(proj_sets, proj_sets)
        )
        self.node_norm = torch.nn.LayerNorm(proj_sets)
        self.node_compress = torch.nn.Sequential(
            torch.nn.Linear(proj_sets * n_hidden_sets, proj_sets),
            torch.nn.SiLU(inplace=False),
            torch.nn.Linear(proj_sets, proj_sets)
        )

        # 坐标侧（只在 set 维上映射，轴间不混合 => 保持旋转等变）
        self.coord_proj = torch.nn.Linear(n_hidden_sets, proj_sets, bias=False)
        self.attn_proj  = torch.nn.Linear(proj_sets, n_hidden_sets, bias=False)

        # 低秩双线性 f(inv) ⊙ g(||coord||)
        self.inv_to_rank   = torch.nn.Linear(proj_sets, rank, bias=False)
        self.coord_to_rank = torch.nn.Linear(proj_sets, rank, bias=False)
        self.rank_to_P     = torch.nn.Linear(rank, proj_sets, bias=False)

    def forward(self, coord_sets, node_feats):
        """
        coord_sets: [B, S, N, 3]  (已由上游 CoordNorm 归一化零质心)
        node_feats: [B, S, N, d_model]
        returns:    [B, S, N, 3]
        """
        B, S, N, _ = coord_sets.shape

        # 1) 不变特征：投影到 P，并跨 S 聚合
        inv_feats = self.node_proj(node_feats)                         # [B, S, N, P]
        inv_feats = self.node_norm(inv_feats)
        inv_feats = rearrange(inv_feats, 'b s n p -> b n (s p)')       # [B, N, S*P]
        inv_feats = self.node_compress(inv_feats)                      # [B, N, P]

        # 2) 坐标投影（按 set 维）：得到每通道的向量场 v_p ∈ R^3
        proj_coords = self.coord_proj(coord_sets.transpose(1, -1))     # [B, 3, N, P]
        # 通道范数（旋转不变）：||v_p||_2
        coord_norm = torch.linalg.vector_norm(proj_coords, dim=1)      # [B, N, P]

        # 3) 低秩双线性：w = A_inv(inv) ⊙ A_coord(||v||)，再映射回 P
        inv_r   = self.inv_to_rank(inv_feats)                          # [B, N, R]
        coord_r = self.coord_to_rank(coord_norm)                        # [B, N, R]
        wP      = self.rank_to_P(inv_r * coord_r)                      # [B, N, P]

        # 4) 轴共享的通道缩放（保持等变）：按通道对向量缩放
        attentions = wP.unsqueeze(1) * proj_coords                     # [B, 3, N, P]

        # 5) P -> S，恢复 [B, S, N, 3]
        return self.attn_proj(attentions).transpose(1, -1)             # [B, S, N, 3]

class TemporalNodeAttention(torch.nn.Module):
    def __init__(self, d_model, n_attn_heads=8, dropout=0.0):
        super().__init__()
        self.attn = torch.nn.MultiheadAttention(d_model, n_attn_heads, batch_first=True, dropout=dropout)
        self.ln = torch.nn.LayerNorm(d_model)

    def forward(self, node_feats):
        """
        node_feats: [B, S, N, d_model]
        returns:    [B, S, N, d_model]
        """
        B, S, N, D = node_feats.shape
        x = self.ln(node_feats)
        x = x.permute(0, 2, 1, 3).reshape(B * N, S, D)  # [B*N, S, D]
        y, _ = self.attn(x, x, x)                      # [B*N, S, D]
        y = y.reshape(B, N, S, D).permute(0, 2, 1, 3)  # [B, S, N, D]
        return y

class TrajNodeFeedForward(torch.nn.Module):
    def __init__(self, d_model, n_hidden_sets, n_attn_heads=None, d_ff=None, proj_sets=None, coord_norm="length"):
        super().__init__()

        self.node_norm = torch.nn.LayerNorm(d_model)
        self.coord_norm = CoordNorm(n_hidden_sets, norm=coord_norm)

        self.invariant_mlp = LengthsTrajMLP(d_model, n_hidden_sets, d_ff=d_ff)
        if n_attn_heads is None:
            n_attn_heads = max(1, d_model//64)

        self.temporal_layer = TemporalNodeAttention(d_model, n_attn_heads = n_attn_heads)

        self.equivariant_mlp = EquivariantTrajMLP(d_model, n_hidden_sets, proj_sets=proj_sets)
        
    def forward(self, coord_sets, node_feats, node_mask):
        """Pass data through the layer

        Args:
            coord_sets (torch.Tensor): Coordinate tensor, shape [batch_size, n_sets, n_nodes, 3]
            node_feats (torch.Tensor): Node feature tensor, shape [batch_size, n_sets, n_nodes, d_model]
            node_mask (torch.Tensor): Mask for nodes, shape [batch_size, n_sets, n_nodes], 1 for real, 0 otherwise

        Returns:
            torch.Tensor, torch.Tensor: Updates to coords and node features
        """

        node_feats = self.node_norm(node_feats)
        coord_sets = self.coord_norm(coord_sets, node_mask)

        out_node_feats = self.invariant_mlp(coord_sets, node_feats)
        out_coord_sets = self.equivariant_mlp(coord_sets, node_feats)
        out_node_feats = self.temporal_layer(out_node_feats)

        return out_coord_sets, out_node_feats

class EdgeFeedForward(torch.nn.Module):
    def __init__(self, d_edge, expansion=4, dropout=0.0):
        super().__init__()
        self.norm = torch.nn.LayerNorm(d_edge)
        self.ff = torch.nn.Sequential(
            torch.nn.Linear(d_edge, expansion * d_edge),
            torch.nn.SiLU(inplace=False),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(expansion * d_edge, d_edge),
        )

    def forward(self, edge_feats):
        x = self.norm(edge_feats)
        return self.ff(x)

# *************************************************************************************************
# ********************************** Equivariant Layers *******************************************
# *************************************************************************************************

class GlobalContextMPLayer(torch.nn.Module):
    """
    跨 set/帧的全局上下文分支：
      1) 对 node_feats 计算可学习的 set 权重，reduce 到 [B,N,D]
      2) 用同权重聚合 edge_feats[S] -> [B,N,N,E]
      3) 基于多帧几何 coords[B,S,N,3] + reduced node/edge 做一次消息传递 -> 全局增量
      4) 将全局增量用逐帧 gate (来自每帧 node_feats) 调制，得到逐帧不同的增量并回写
    输出: (g_coords[B,S,N,3], g_nodes[B,S,N,D], g_edges[B,S,N,N,E])
    """
    def __init__(self, d_model, d_message, n_hidden_sets, d_edge=None,
                 n_attn_heads=8, d_message_hidden=None, coord_norm="length", eps=1e-6):
        super().__init__()
        self.d_model = d_model
        self.n_hidden_sets = n_hidden_sets
        self.d_edge = d_edge

        # set 权重
        self.set_reduce_ln = torch.nn.LayerNorm(d_model)
        self.set_reduce_proj = torch.nn.Linear(d_model, 1)

        # 全局消息传递（与主干一致的构件）
        d_message_out = n_attn_heads + n_hidden_sets + (d_edge if d_edge is not None else 0)
        self.edge_messages = EdgeMessages(
            d_model=d_model, d_message=d_message, d_edge=d_edge,
            d_out=d_message_out, n_hidden_sets=n_hidden_sets,
            d_ff=d_message_hidden, eps=eps
        )
        self.node_attn = NodeAttention(d_model, n_attn_heads, d_attn=d_model)
        self.coord_attn = CoordAttention(n_hidden_sets, proj_sets=n_hidden_sets, coord_norm=coord_norm)

        # 逐帧 gate：让每帧增量不同
        self.node_gate = torch.nn.Sequential(
            torch.nn.LayerNorm(d_model),
            torch.nn.Linear(d_model, d_model),
            torch.nn.SiLU(inplace=False),
            torch.nn.Linear(d_model, d_model),
            torch.nn.Sigmoid(),
        )

    def _reduce_nodes(self, node_feats):
        # node_feats: [B,S,N,D] -> (reduced[B,N,D], weights[B,S,N,1])
        x = self.set_reduce_ln(node_feats)              # [B,S,N,D]
        scores = self.set_reduce_proj(x).squeeze(-1)    # [B,S,N]
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # [B,S,N,1]
        reduced = (node_feats * weights).sum(dim=1)     # [B,N,D]
        return reduced, weights

    def _reduce_edges(self, edge_feats, weights):
        # edge_feats: [B,S,N,N,E] or None; weights: [B,S,N,1]
        if edge_feats is None:
            return None
        w_i = weights.unsqueeze(3)                      # [B,S,N,1,1]
        w_j = weights.unsqueeze(2)                      # [B,S,1,N,1]
        w_pair = 0.5 * (w_i + w_j)                      # [B,S,N,N,1]
        edge_use = (w_pair * edge_feats).sum(dim=1)     # [B,N,N,E]
        return edge_use

    def _expand_edge_delta(self, edge_delta_global, weights):
        # edge_delta_global: [B,N,N,E] -> [B,S,N,N,E] by pair weights
        if edge_delta_global is None:
            return None
        w_i = weights.unsqueeze(3)                      # [B,S,N,1,1]
        w_j = weights.unsqueeze(2)                      # [B,S,1,N,1]
        w_pair = 0.5 * (w_i + w_j)                      # [B,S,N,N,1]
        return w_pair * edge_delta_global.unsqueeze(1)  # [B,S,N,N,E]

    def forward(self, coords, node_feats, node_mask, adj_matrix, edge_feats=None):
        """
        coords:      [B,S,N,3]
        node_feats:  [B,S,N,D]
        node_mask:   [B,S,N]
        adj_matrix:  [B,S,N,N] (逐帧) 或 [B,N,N] (会做 union)
        edge_feats:  [B,S,N,N,E] or None
        """
        B, S, N, D = node_feats.shape

        # 逐帧邻接 -> union 供全局分支使用（本分支聚合语义）
        if adj_matrix.dim() == 4:
            adj_union = adj_matrix.any(dim=1).long()    # [B,N,N]
        else:
            adj_union = adj_matrix

        # 1) 聚合节点/边
        node_red, weights = self._reduce_nodes(node_feats)      # [B,N,D], [B,S,N,1]
        edge_red = self._reduce_edges(edge_feats, weights)      # [B,N,N,E] or None

        # 2) 全局消息（多帧几何 + 聚合节点/边）
        messages = self.edge_messages(coords, node_red, node_mask, edge_feats=edge_red)
        n_heads = self.node_attn.n_attn_heads
        node_msgs  = messages[:, :, :, : n_heads]
        coord_msgs = messages[:, :, :, n_heads : (n_heads + self.n_hidden_sets)]
        edge_delta_global = None
        if self.d_edge is not None:
            edge_delta_global = messages[:, :, :, (n_heads + self.n_hidden_sets):]  # [B,N,N,E]

        node_delta_global = self.node_attn(node_red, node_msgs, adj_union)          # [B,N,D]
        coord_delta_global = self.coord_attn(coords, coord_msgs, adj_union, node_mask)  # [B,S,N,3]

        # 3) 逐帧 gate，让每帧不同
        gate = self.node_gate(node_feats)                     # [B,S,N,D] in [0,1]
        node_delta = gate * node_delta_global.unsqueeze(1)    # [B,S,N,D]
        edge_delta = self._expand_edge_delta(edge_delta_global, weights)  # [B,S,N,N,E] or None

        return coord_delta_global, node_delta, edge_delta

class EquiMPLayer(torch.nn.Module):
    def __init__(
        self,
        d_model,
        d_message,
        d_edge,
        n_hidden_sets,
        n_attn_heads=None,
        d_message_hidden=None,
        coord_norm="length",
        eps=1e-6,
    ):
        super().__init__()

        n_attn_heads = d_message if n_attn_heads is None else n_attn_heads
        if d_model != ((d_model // n_attn_heads) * n_attn_heads):
            raise ValueError(f"n_attn_heads must exactly divide d_model, got {n_attn_heads} and {d_model}")

        self.d_model = d_model
        self.d_message = d_message
        self.n_hidden_sets = n_hidden_sets
        self.n_attn_heads = n_attn_heads
        self.d_message_hidden = d_message_hidden
        self.d_edge=d_edge
        self.d_coord_message = n_hidden_sets
        self.eps = eps

        d_ff = d_model * 4
        d_attn = d_model
        d_message_out = n_attn_heads + self.d_coord_message
        d_message_out = d_message_out + self.d_edge if self.d_edge is not None else d_message_out

        self.edge_feat_norm = torch.nn.LayerNorm(self.d_edge)

        self.node_ff = TrajNodeFeedForward(
            d_model,
            n_hidden_sets,
            d_ff=d_ff,
            proj_sets=d_message,
            coord_norm=coord_norm,
        )

        self.message_ff = EdgeMessages(
            d_model, d_message, d_edge, d_message_out, n_hidden_sets, d_ff=d_message_hidden, eps=eps
        )
        self.coord_attn = CoordAttention(n_hidden_sets, self.d_coord_message, coord_norm=coord_norm, eps=eps)
        self.node_attn = NodeAttention(d_model, n_attn_heads, d_attn=d_attn)

    def forward(self, coords, node_feats, adj_matrix, node_mask, edge_feats):
        """Pass data through the layer

        Args:
            coords (torch.Tensor): Coordinate tensor, shape [batch_size, n_sets, n_nodes, 3]
            node_feats (torch.Tensor): Node features, shape [batch_size, n_nodes, d_model]
            adj_matrix (torch.Tensor): Adjacency matrix, shape [batch_size, n_nodes, n_nodes]
            node_mask (torch.Tensor): Mask for nodes, shape [batch_size, n_sets, n_nodes], 1 for real, 0 otherwise
            edge_feats (torch.Tensor): Incoming edge features, shape [batch_size, n_nodes, n_nodes, d_edge_in]

        Returns:
            Either a two-tuple of the new node coordinates and the new node features, or a three-tuple of the new
            node coords, new node features and new edge features.
        """

        coord_updates, node_updates = self.node_ff(coords, node_feats, node_mask)

        coords = coords + coord_updates
        node_feats = node_feats + node_updates

        node_feats = node_feats.squeeze(1)

        messages = self.message_ff(coords, node_feats, node_mask, edge_feats=edge_feats)
        node_messages = messages[:, :, :, : self.n_attn_heads]
        coord_messages = messages[:, :, :, self.n_attn_heads : (self.n_attn_heads + self.d_coord_message)]

        node_feats = node_feats + self.node_attn(node_feats, node_messages, adj_matrix)
        coords = coords + self.coord_attn(coords, coord_messages, adj_matrix, node_mask)

        edge_out = messages[:, :, :, (self.n_attn_heads + self.d_coord_message) :]
        edge_out = edge_feats + edge_out if edge_feats is not None else edge_out
        return coords, node_feats, edge_out

# === New: Spatial message passing per set (parallel over S via batch folding) ===
class SpatialMPPerSet(torch.nn.Module):
    def __init__(self, d_model, d_message, d_edge, n_attn_heads=None, d_message_hidden=None, coord_norm="length", eps=1e-6):
        super().__init__()
        self.core = EquiMPLayer(
            d_model,
            d_message,
            d_edge,
            n_hidden_sets=1,
            n_attn_heads=n_attn_heads,
            d_message_hidden=d_message_hidden,
            coord_norm=coord_norm,
            eps=eps,
        )

    def forward(self, coords, node_feats, adj_matrix, node_mask, edge_feats=None):
        """
        coords:      [B, S, N, 3]
        node_feats:  [B, S, N, d_model]
        adj_matrix:  [B, S, N, N] or [B, 1, N, N]
        node_mask:   [B, S, N]
        edge_feats:  [B, S, N, N, d_edge] or None
        returns:
            coords_new:     [B, S, N, 3]
            node_feats_new: [B, S, N, d_model]
            edge_feats_new: [B, S, N, N, d_edge] or None (unchanged if provided)
        """
        B, S, N, _ = coords.shape
        coords_f = coords.reshape(B * S, 1, N, 3)
        node_f   = node_feats.reshape(B * S, 1, N, -1)
        mask_f   = node_mask.reshape(B * S, 1, N)
        adj_f = adj_matrix.reshape(B * S, N, N)

        edge_f = None
        if edge_feats is not None:
            edge_f = edge_feats.reshape(B * S, N, N, -1)

        out = self.core(coords_f, node_f, adj_f, mask_f, edge_f)

        if isinstance(out, tuple) and len(out) == 3:
            coords_upd, node_upd, edge_upd = out
        else:
            coords_upd, node_upd = out
            edge_upd = edge_f

        coords_upd = coords_upd.reshape(B, S, N, 3)
        node_upd   = node_upd.reshape(B, S, N, -1)
        if edge_upd is not None:
            edge_upd = edge_upd.reshape(B, S, N, N, -1)
        return coords_upd, node_upd, edge_upd

# === New: Spatio-temporal equivariant layer ===
class EquiSpatioTemporalLayer(torch.nn.Module):
    def __init__(self, d_model, d_message, n_hidden_sets, d_edge, n_attn_heads=None,  d_message_hidden=None, coord_norm="length", eps=1e-6):
        super().__init__()
        self.n_attn_heads = max (1,d_model//64) if n_attn_heads is None else n_attn_heads
        self.temporal_node = TemporalNodeAttention(d_model, n_attn_heads=self.n_attn_heads)
        self.temporal_coord = EquivariantTrajMLP(d_model, n_hidden_sets, proj_sets=None, rank=32)
        self.spatialMP = SpatialMPPerSet(d_model, d_message, d_edge=d_edge, n_attn_heads=self.n_attn_heads, d_message_hidden=d_message_hidden, coord_norm=coord_norm, eps=eps)
        self.globalMP = GlobalContextMPLayer(
                d_model=d_model, d_message=d_message, n_hidden_sets=n_hidden_sets,
                d_edge=d_edge, n_attn_heads=self.n_attn_heads, d_message_hidden=d_message_hidden,
                coord_norm=coord_norm, eps=eps
            )
        self.final_ff = TrajNodeFeedForward(d_model, n_hidden_sets, coord_norm=coord_norm)
        self.edge_ff = EdgeFeedForward(d_edge, expansion=4, dropout=0.0) 
        self.coord_norm = CoordNorm(n_hidden_sets, norm=coord_norm)
        self.feat_norm = torch.nn.LayerNorm(d_model)
        self.edge_norm = torch.nn.LayerNorm(d_edge)


    def forward(self, coords, node_feats, adj_matrix, node_mask, edge_feats=None):

        # Pre-normalization at the start (pre-norm)
        node_feats = self.feat_norm(node_feats)
        coords     = self.coord_norm(coords, node_mask)
        edge_feats = self.edge_norm(edge_feats)

        # Temporal block
        node_feats = node_feats + self.temporal_node(node_feats)
        coords     = coords + self.temporal_coord(coords, node_feats)
        
        # Spatial block
        coords_s, node_s, edge_s = self.spatialMP(coords, node_feats, adj_matrix, node_mask, edge_feats)
        g_coords, g_nodes, g_edges = self.globalMP(coords, node_feats, node_mask, adj_matrix, edge_feats)
        coords_s = coords_s + g_coords
        node_s   = node_s + g_nodes
        edge_s = edge_s + g_edges

        # Local FF with residual (no post-norm here)
        du_coords, du_feats = self.final_ff(coords_s, node_s, node_mask)
        coords_out = coords_s + du_coords
        feats_out  = node_s + du_feats
        edge_s = edge_s + self.edge_ff(edge_s)

        return coords_out, feats_out, edge_s

class BondRefine(torch.nn.Module):
    def __init__(self, d_model, d_message, d_edge, d_ff=None):
        super().__init__()

        d_ff = d_message if d_ff is None else d_ff
        in_feats = (2 * d_message) + d_edge + 2

        self.coord_norm = CoordNorm(1, norm="none")
        self.node_norm = torch.nn.LayerNorm(d_model)
        self.edge_norm = torch.nn.LayerNorm(d_edge)

        self.node_proj = torch.nn.Linear(d_model, d_message)
        self.message_mlp = torch.nn.Sequential(
            torch.nn.Linear(in_feats, d_ff), torch.nn.SiLU(inplace=False), torch.nn.Linear(d_ff, d_edge)
        )

    def forward(self, coords, node_feats, node_mask, edge_feats):
        """Refine the bond predictions with a message passing layer that only updates bonds
        Args:
            coords (torch.Tensor): Coordinate tensor without coord sets, shape [batch_size, n_nodes, 3]
            node_feats (torch.Tensor): Node feature tensor, shape [batch_size, n_nodes, d_model]
            node_mask (torch.Tensor): Mask for nodes, shape [batch_size, n_nodes], 1 for real, 0 otherwise
            edge_feats (torch.Tensor): Current edge features, shape [batch_size, n_nodes, n_nodes, d_edge]

        Returns:
            torch.Tensor: Bond predictions tensor, shape [batch_size, n_nodes, n_nodes, n_bond_types]
        """

        assert len(coords.shape) == 3

        batch_size, n_nodes, _ = tuple(node_feats.shape)

        # Calculate distances and dot products
        coords = self.coord_norm(coords.unsqueeze(1), node_mask.unsqueeze(1)).squeeze(1)
        coord_diffs = coords.unsqueeze(2) - coords.unsqueeze(1)
        dists = (coord_diffs * coord_diffs).sum(dim=-1).unsqueeze(-1)
        coord_dotprods = torch.bmm(coords, coords.transpose(1, 2)).unsqueeze(-1)

        # Project to smaller dimension and create pairwise node features
        node_feats = self.node_proj(self.node_norm(node_feats))
        node_feats_i = node_feats.unsqueeze(2).expand(batch_size, n_nodes, n_nodes, -1)
        node_feats_j = node_feats.unsqueeze(1).expand(batch_size, n_nodes, n_nodes, -1)
        node_pairs = torch.cat((node_feats_i, node_feats_j), dim=-1)

        edge_feats = self.edge_norm(edge_feats)
        in_feats = torch.cat((node_pairs, dists, coord_dotprods, edge_feats), dim=3)
        return self.message_mlp(in_feats)

# *************************************************************************************************
# ************************************* Dynamics Models *******************************************
# *************************************************************************************************

class EquiInvTrajDynamics(torch.nn.Module):
    def __init__(
        self,
        d_model,
        d_message,
        d_edge,
        n_hidden_sets,
        n_layers,
        in_sets=3,
        out_sets=1,
        n_attn_heads=None,
        d_message_hidden=None,
        coord_norm="length",
        eps=1e-6,
    ):
        super().__init__()
        
        n_attn_heads = d_message if n_attn_heads is None else n_attn_heads

        if d_model != ((d_model // n_attn_heads) * n_attn_heads):
            raise ValueError(f"n_attn_heads must exactly divide d_model, got {n_attn_heads} and {d_model}")

        self.d_model = d_model
        self.n_hidden_sets = n_hidden_sets
        self.n_attn_heads = n_attn_heads 
        self.in_sets = in_sets
        self.out_sets = out_sets

        self.d_edge = d_edge

        # Spatio-temporal layers
        self.layers = torch.nn.ModuleList(EquiSpatioTemporalLayer(
            d_model,
            d_message, 
            d_edge=d_edge,
            n_hidden_sets=n_hidden_sets, 
            n_attn_heads=n_attn_heads,
            d_message_hidden=d_message_hidden,
            coord_norm=coord_norm, 
            eps=eps,
        ) for i in range(n_layers))

        self.final_ff_block = TrajNodeFeedForward(d_model, n_hidden_sets, coord_norm = coord_norm)
        
        # I/O projections on set dimension
        self.coord_in  = torch.nn.Linear(in_sets, n_hidden_sets, bias=False)
        self.node_in   = torch.nn.Linear(in_sets, n_hidden_sets, bias=False)
        self.coord_head = torch.nn.Linear(n_hidden_sets, out_sets, bias=False)
        self.node_head = torch.nn.Linear(n_hidden_sets, out_sets, bias=False)
        
        self.edge_in   = torch.nn.Linear(in_sets, n_hidden_sets, bias = False)
        self.edge_head = torch.nn.Linear(n_hidden_sets, out_sets, bias=False)

        self.coord_norm = CoordNorm(n_hidden_sets, norm=coord_norm)
        self.node_norm1  = torch.nn.LayerNorm(d_model)
        self.node_norm2 = torch.nn.LayerNorm(d_model)

        self.bond_norm1 = torch.nn.LayerNorm(d_edge)
        self.bond_norm2 = torch.nn.LayerNorm(d_edge)

        self.refine_layer = BondRefine(d_model, d_message, d_edge)

        return 

    def forward(self, coords, node_feats, edge_feats, adj_matrix, atom_mask=None):
        """
        
        coords:      [B, in_sets, N, 3]
        node_feats:  [B, in_sets, N, d_model]
        edge_feats:  [B, in_sets, N, N, d_edge]
        adj_matrix:  [B, N, N]
        atom_mask:   [B, N]

        returns:
            coords_out: [B, N, 3]
            feats_out:  [B, N, d_model]
            edge_out:   [B, N, N, d_edge] or None
        """

        B, Sin, N, _ = coords.shape
        device = coords.device
        D = node_feats.size(-1)
        D_edge=edge_feats.size(-1)

        # Combine input and conditional coords along set dim, project to model sets
        coords_model = self.coord_in(coords.transpose(1, -1)).transpose(1, -1)       # [B, S, N, 3]
        node_feats_model = self.node_in(node_feats.transpose(1,-1)).transpose(1, -1)       # [B, S, N, d_model]
        edge_feats_model = self.edge_in(edge_feats.transpose(1,-1)).transpose(1, -1)     # [B, S, N, N, d_edge]
        
        S = coords_model.size(1)

        # Build node features aligned to S (append zeros for cond sets before projection)
        # Node mask aligned to S (replicate first-set mask)

        adj_matrix_expand = adj_matrix.unsqueeze(1).expand(-1, S, -1, -1)
        atom_mask_expand = atom_mask.unsqueeze(1).expand(-1, S, -1) 

        x_coords, x_feats, x_edges = coords_model, node_feats_model, edge_feats_model

        for lid, layer in enumerate(self.layers):
            out = layer(x_coords, x_feats, adj_matrix_expand, atom_mask_expand, x_edges)
            x_coords, x_feats, x_edges = out

        coords_out, feats_out=self.final_ff_block(x_coords, x_feats, atom_mask_expand)

        # Final projection to output sets and reduction as required
        coords_out=self.coord_norm(coords_out,atom_mask_expand) # [B, S, N, 3]
        coords_out = self.coord_head(coords_out.transpose(1,-1)) 
        coords_out = coords_out.transpose(1,-1)

        feats_out = self.node_norm1(feats_out)  # [B, S, N, D]
        feats_out = self.node_head(feats_out.transpose(1,-1))
        feats_out = feats_out.transpose(1,-1)
        feats_out = self.node_norm2(feats_out)

        edges_out = self.bond_norm1(x_edges)
        edges_out = self.edge_head(edges_out.transpose(1,-1))
        edges_out = edges_out.transpose(1,-1)

        atom_mask0 = atom_mask.unsqueeze(1).expand(-1, self.out_sets, -1).reshape(-1,N)
        edges_out = self.refine_layer(coords_out.reshape(-1,N,3), feats_out.reshape(-1,N,D), atom_mask0, edges_out.reshape(-1,N,N,D_edge))
        edges_out = self.bond_norm2(edges_out).reshape(B,-1,N,N,D_edge)

        return coords_out, feats_out, edges_out
    
    def _get_clones(self, module, n):
        return [copy.deepcopy(module) for _ in range(n)]

# *********************************************************************************************************************
# ****************************************** Molecular Generation Models **********************************************
# *********************************************************************************************************************

class TrajGen(torch.nn.Module):
    def __init__(
        self,
        d_model,
        trajdynamics,
        n_atom_feats,
        d_edge=None,
        n_edge_types=None,
        size_emb=8,
        max_atoms=256,
        n_frames=10,
    ):

        super().__init__()

        in_feats = n_atom_feats + size_emb + 16
        edge_in_feats = n_edge_types * 2 

        self.edge_in_proj = torch.nn.Sequential(
                torch.nn.Linear(edge_in_feats, d_edge), torch.nn.SiLU(inplace=False), torch.nn.Linear(d_edge, d_edge)
            )

        self.edge_out_proj = torch.nn.Sequential(
                torch.nn.Linear(d_edge, d_edge), torch.nn.SiLU(inplace=False), torch.nn.Linear(d_edge, n_edge_types)
            )
        
        self.time_emb = torch.nn.Sequential(
            torch.nn.Linear(1, d_model), torch.nn.SiLU(inplace=False), torch.nn.Linear(d_model, 8)
        )

        self.dt_emb = torch.nn.Embedding(10, 8)

        self.size_emb = torch.nn.Embedding(max_atoms, size_emb)
        
        self.frame_pos_emb = torch.nn.Embedding(n_frames+2,d_model)

        self.feat_proj = torch.nn.Sequential(
            torch.nn.Linear(in_feats, d_model), torch.nn.SiLU(inplace=False), torch.nn.Linear(d_model, d_model)
        )

        self.trajdynamics = trajdynamics
        self.n_frames = n_frames

    def build_adjacency(self, trajcoords, atom_mask):
        # trajcoords: [B,S,N,3]
        # atom_mask: [B,N]

        B, S, N, _ = trajcoords.shape

        # Build per-frame adjacency
        adj_matrices = []
        for frame_idx in range(self.n_frames):
            frame_coords = trajcoords[:, frame_idx, :, :]
            adj_matrix = edges_from_nodes(frame_coords, node_mask=atom_mask)
            adj_matrices.append(adj_matrix)
        
        adj_matrix = torch.stack(adj_matrices, dim=1)  # [B, S, N, N]
        adj_matrix = adj_matrix.any(dim=1).long()

        return adj_matrix  # [B, S, N, N]

    def forward(
        self,atomics,redges,pedges,trajcoords,t,dt,atom_mask,
        rcoords=None,pcoords=None
    ):
        
        if rcoords is None:
            rcoords = torch.zeros_like(trajcoords[:, 0]).to(trajcoords.device)
        if pcoords is None:
            pcoords = torch.zeros_like(trajcoords[:, 0]).to(trajcoords.device)

        trajcoords = torch.concat((rcoords.unsqueeze(1), trajcoords, pcoords.unsqueeze(1)), dim=1)
        B, S, N, _ = trajcoords.shape

        adj_matrix=self.build_adjacency(trajcoords,atom_mask)

        # Embed sizes and times
        n_atoms = atom_mask.sum(dim=-1, keepdim=True)
        size_emb = self.size_emb(n_atoms).expand(-1, atomics.size(1), -1)
        t_emb = self.time_emb(t)
        dt_emb = self.dt_emb(dt).squeeze(-2)
        
        atom_feats = torch.cat((atomics, size_emb, t_emb, dt_emb), dim=-1)
        atom_feats = self.feat_proj(atom_feats).unsqueeze(1).expand(-1, S, -1, -1)

        frame_emb = self.frame_pos_emb(torch.arange(S, device=atom_feats.device).unsqueeze(0))
        frame_emb=frame_emb.expand(B,-1,-1).unsqueeze(-2)
        atom_feats = atom_feats + frame_emb

        edge_feats = torch.cat((redges.float(), pedges.float()), dim=-1)
        edge_feats = self.edge_in_proj(edge_feats).unsqueeze(1).expand(-1, S, -1, -1, -1)

        pred_coords, pred_feats, pred_edges = self.trajdynamics(
            trajcoords, atom_feats, edge_feats, adj_matrix, atom_mask=atom_mask,
        )
   
        atom_mask0=atom_mask.unsqueeze(1).expand(-1, self.n_frames, -1)
        pred_coords = zero_com(pred_coords, node_mask=atom_mask0)
        pred_coords = pred_coords * atom_mask0.unsqueeze(-1)

        # If you later enable edge logits and Ea heads, add them here
        return pred_coords, pred_feats, pred_edges

