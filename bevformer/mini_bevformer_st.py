#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MiniBEVFormer-ST: BEVFormer (spatiotemporal) in plain PyTorch, structured like the official code.

Mapping to the official source (github.com/fundamentalvision/BEVFormer,
projects/mmdet3d_plugin/bevformer/):
  MiniBEVFormerST.get_bev_features -> modules/transformer.py  PerceptionTransformer.get_bev_features
  BEVFormerEncoder                 -> modules/encoder.py      BEVFormerEncoder
    .get_reference_points / .point_sampling
  BEVFormerLayer                   -> modules/encoder.py      BEVFormerLayer
  TemporalSelfAttention            -> modules/temporal_self_attention.py
  SpatialCrossAttention            -> modules/spatial_cross_attention.py
  MSDeformableAttention3D          -> modules/spatial_cross_attention.py
  FFN                              -> mmcv/cnn/bricks/transformer.py FFN
  LearnedPosEncoding               -> mmdet LearnedPositionalEncoding
  train_bev_st.forward_clip        -> detectors/bevformer.py  obtain_history_bev

Data flow (one frame):
  imgs [B,6,3,H,W] -> backbone -> img_feats [B,6,C,h,w] -> flatten + cams_embeds -> value [B,6,hw,C]
  bev_embedding [Q,C] + can_bus_mlp(can_bus) -> bev_query [B,Q,C]
  prev_bev -> align(cur2prev) -> hybrid [prev_bev, bev_query]
  BEVFormerEncoder: point_sampling (once) -> reference_points_cam, bev_mask -> rebatch indices
    x num_layers BEVFormerLayer (post-norm):
      self_attn  TSA(query, value=hybrid, ref_2d)          residual inside the module
      norm
      cross_attn SCA(query, value=img feats, projected ref_3d, bev_mask)
      norm
      ffn        query + MLP(query)
      norm
  -> bev [B,Q,C] -> CenterHead

Intentional differences from the official code (everything else follows it closely):
  1. Previous-BEV alignment: one grid_sample does rotation + translation (mathematically
     equivalent to rotating prev_bev and shifting TSA reference points; checked in the self-test).
  2. prev_bev validity is decided per sample (official uses img_metas[0] with batch=1 per GPU).
  3. SCA rebatch indices are computed once per encoder and per sample.
  4. Single scale (num_levels=1), so no level_embeds.
  5. CenterPoint heatmap head instead of the DETR-style BEVFormerHead.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_bevformer import ImageBackbone, CenterHead, focal_loss

__all__ = ['MiniBEVFormerST', 'focal_loss']


# ==================== 工具 ====================
class LearnedPosEncoding(nn.Module):
    """行编码 + 列编码 拼接 → [H*W, C]（mmdet LearnedPositionalEncoding）"""

    def __init__(self, embed_dims, bev_h, bev_w):
        super().__init__()
        self.row = nn.Embedding(bev_h, embed_dims // 2)
        self.col = nn.Embedding(bev_w, embed_dims // 2)
        self.bev_h, self.bev_w = bev_h, bev_w

    def forward(self):
        r = self.row.weight[:, None, :].expand(-1, self.bev_w, -1)
        c = self.col.weight[None, :, :].expand(self.bev_h, -1, -1)
        return torch.cat([c, r], dim=-1).flatten(0, 1)       # 官方顺序：先 x(列) 后 y(行)


def _init_deform_offsets(linear, num_heads, num_levels, num_points):
    """
    Deformable DETR / BEVFormer 通用初始化（各 attention 的 init_weights）:
      权重置 0，偏置排成「每个头朝一个方向、第 i 个点距离 i+1 像素」的放射状
    偏置布局 [num_heads, num_levels, num_points, 2]
    """
    nn.init.zeros_(linear.weight)
    thetas = torch.arange(num_heads, dtype=torch.float32) * (2 * math.pi / num_heads)
    grid = torch.stack([thetas.cos(), thetas.sin()], -1)
    grid = grid / grid.abs().max(-1, keepdim=True)[0]
    grid = grid.view(num_heads, 1, 1, 2).repeat(1, num_levels, num_points, 1)
    for i in range(num_points):
        grid[:, :, i, :] *= i + 1
    with torch.no_grad():
        linear.bias.copy_(grid.flatten())


# ==================== FFN ====================
class FFN(nn.Module):
    """
    mmcv FFN（num_fcs=2, add_identity=True）:
        out = identity + [Linear → ReLU → Dropout → Linear → Dropout](x)
    官方配置 feedforward_channels = _ffn_dim_ = 2 × 256 = 512, ffn_drop = 0.1
    """

    def __init__(self, embed_dims=256, feedforward_channels=512, ffn_drop=0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embed_dims, feedforward_channels), nn.ReLU(inplace=True),
            nn.Dropout(ffn_drop),
            nn.Linear(feedforward_channels, embed_dims), nn.Dropout(ffn_drop))

    def forward(self, x, identity=None):
        return (x if identity is None else identity) + self.layers(x)


# ==================== 时序自注意力 TSA ====================
class TemporalSelfAttention(nn.Module):
    """
    源码 temporal_self_attention.py（num_bev_queue=2, num_levels=1, num_points=4, num_heads=8）

    value = [对齐后的 prev_bev, bev_query(encoder 输入)]，两个「队列」
      · 偏移/权重由 cat(prev_bev, query+pos) 预测 → query 看到历史后再决定去哪采
      · 两个队列各自做可变形采样，结果取平均
      · 没有上一帧时 value = [query, query]（当前层的 query）→ 退化为 BEV 内部的可变形自注意力
    """

    def __init__(self, embed_dims=256, num_heads=8, num_points=4,
                 num_bev_queue=2, dropout=0.1):
        super().__init__()
        self.C, self.H, self.P, self.T = embed_dims, num_heads, num_points, num_bev_queue
        self.sampling_offsets = nn.Linear(embed_dims * num_bev_queue,
                                          num_bev_queue * num_heads * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims * num_bev_queue,
                                           num_bev_queue * num_heads * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.dropout = nn.Dropout(dropout)

        # 官方 init_weights: grid_init.view(num_heads,1,1,2).repeat(1, num_levels*num_bev_queue, num_points, 1)
        #   → 偏置布局 [H, T, P, 2]：8 个头朝 8 个方向，同一个头在两个队列里方向相同
        _init_deform_offsets(self.sampling_offsets, num_heads, num_bev_queue, num_points)
        nn.init.zeros_(self.attention_weights.weight); nn.init.zeros_(self.attention_weights.bias)
        nn.init.xavier_uniform_(self.value_proj.weight); nn.init.zeros_(self.value_proj.bias)
        nn.init.xavier_uniform_(self.output_proj.weight); nn.init.zeros_(self.output_proj.bias)

    def forward(self, query, value=None, identity=None, query_pos=None,
                reference_points=None, spatial_shape=None, prev_valid=None):
        """
        query            [B,Q,C]
        value            [B,2,Q,C] 或 None
        reference_points [Q,2]  每格中心，归一化到 [0,1]（官方 ref_2d）
        spatial_shape    (bev_h, bev_w)
        prev_valid       [B] bool，False 的样本按「无上一帧」处理
        """
        B, Q, C = query.shape
        Hb, Wb = spatial_shape
        H, P, T = self.H, self.P, self.T
        Ch = C // H

        # ---- 官方: if value is None: value = torch.stack([query, query], 1) ----构造时序输入query value
        self_value = torch.stack([query, query], 1) #无论有无历史帧可保持一致形状 [B,2,Q,C]
        if value is None:
            value = self_value
        elif prev_valid is not None:
            m = prev_valid.view(B, 1, 1, 1).to(query.dtype)
            value = value.to(query.dtype) * m + self_value * (1 - m)
        if identity is None:
            identity = query
        if query_pos is not None:
            query = query + query_pos

        # ---- 官方: query = torch.cat([value[:bs], query], -1) ----
        q = torch.cat([value[:, 0], query], -1)                       # [B,Q,2C]
        # 官方: view(bs, num_query, num_heads, num_bev_queue, num_levels, num_points, 2) —— 头在前、队列在后
        off = self.sampling_offsets(q).view(B, Q, H, T, P, 2).transpose(2, 3)   # → [B,Q,T,H,P,2]
        off = off / off.new_tensor([Wb, Hb])                          # offset_normalizer
        loc = reference_points.view(1, Q, 1, 1, 1, 2) + off           # [B,Q,T,H,P,2] ∈[0,1]
        # softmax 只在每个 (头, 队列) 内的 P 个点上做；两个队列之间靠后面的 mean 合并
        attn = self.attention_weights(q).view(B, Q, H, T, P).softmax(-1).transpose(2, 3)

        v = self.value_proj(value).view(B, T, Hb, Wb, H, Ch)
        v = v.permute(0, 1, 4, 5, 2, 3).reshape(B * T * H, Ch, Hb, Wb)
        grid = (loc * 2 - 1).permute(0, 2, 3, 1, 4, 5).reshape(B * T * H, Q, P, 2)
        # grid_sample 用 fp32：反向要原子累加，bf16 慢 5 倍（见 SCA 注释）
        s = F.grid_sample(v.float(), grid.float(), mode='bilinear',
                          padding_mode='zeros', align_corners=False)  # [BTH,Ch,Q,P]
        s = s.view(B, T, H, Ch, Q, P)
        a = attn.permute(0, 2, 3, 1, 4).unsqueeze(3).float()          # [B,T,H,1,Q,P]
        out = (s * a).sum(-1).mean(1)                                 # 官方: output.mean(-1) 对队列平均
        out = out.permute(0, 3, 1, 2).reshape(B, Q, C)
        return self.dropout(self.output_proj(out)) + identity


# ==================== 空间交叉注意力 SCA ====================
class MSDeformableAttention3D(nn.Module):
    """
    源码 spatial_cross_attention.py MSDeformableAttention3D（num_points=8, num_Z_anchors=4）
    —— 只负责「单相机内」的可变形采样；没有 output_proj，也没有残差（都在外层 SCA 里）

    每个 BEV query 有 Z 个 3D 参考点（柱子），投影到相机后得到 Z 个 2D 参考点；
    num_points=8 个采样点平均分给 Z=4 个参考点 → 每个参考点周围 2 个偏移；
    注意力权重在全部 8 个点上做 softmax（不是每个 Z 单独 softmax）

    learnable=False → 偏移恒为 0、权重均匀 —— 即最简版「只在投影点采样再平均」
    """

    def __init__(self, embed_dims=256, num_heads=8, num_Z_anchors=4,
                 num_points=8, learnable=True):
        super().__init__()
        assert embed_dims % num_heads == 0 and num_points % num_Z_anchors == 0
        self.C, self.H, self.Z = embed_dims, num_heads, num_Z_anchors
        self.learnable = learnable
        self.num_points = num_points if learnable else num_Z_anchors

        if learnable:
            self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_points * 2) #*2是因为偏移有两个量(u',v')
            self.attention_weights = nn.Linear(embed_dims, num_heads * num_points)
            _init_deform_offsets(self.sampling_offsets, num_heads, 1, num_points)
            nn.init.zeros_(self.attention_weights.weight)
            nn.init.zeros_(self.attention_weights.bias)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        nn.init.xavier_uniform_(self.value_proj.weight); nn.init.zeros_(self.value_proj.bias)

    def forward(self, query, value, reference_points, spatial_shape):
        """
        query            [M,L,C]      M = B×相机数（rebatch 后）, L = 该相机可见的 query 数
        value            [M,h*w,C]
        reference_points [M,L,Z,2]    归一化 [0,1] 
        """
        M, L, C = query.shape
        h, w = spatial_shape
        H, Z, NP = self.H, self.Z, self.num_points
        Ch = C // H #拆头

        v = self.value_proj(value).view(M, h, w, H, Ch)
        v = v.permute(0, 3, 4, 1, 2).reshape(M * H, Ch, h, w) # M*H 张 Ch 通道的图

        ref = reference_points[:, :, None, None, :, :]               # [M,L,1,1,Z,2]
        if self.learnable:
            # 官方: view(bs, num_query, num_heads, num_levels, num_all_points // num_Z_anchors, num_Z_anchors, 2)
            off = self.sampling_offsets(query).view(M, L, H, NP // Z, Z, 2) #每个参考高度点的采样点的偏移(delta_u,delta_v)
            off = off / off.new_tensor([w, h]) #归一化
            loc = (ref + off).reshape(M, L, H, NP, 2) #加上参考点坐标得到采样点坐标
            attn = self.attention_weights(query).view(M, L, H, NP).softmax(-1) #softmax(W*Query)
        else:
            loc = ref.expand(M, L, H, 1, Z, 2).reshape(M, L, H, NP, 2)
            attn = query.new_full((M, L, H, NP), 1.0 / NP)

        grid = (loc * 2 - 1).permute(0, 2, 1, 3, 4).reshape(M * H, L, NP, 2)
        # 强制 fp32：反向要把几百万个采样点原子累加回很小的特征图（28×16），
        # bf16 原子加没有硬件支持，实测比 fp32 慢 5 倍
        s = F.grid_sample(v.float(), grid.float(), mode='bilinear',
                          padding_mode='zeros', align_corners=False)  # [MH,Ch,L,NP]双线性采样出点特征值
        s = s.view(M, H, Ch, L, NP) 
        a = attn.permute(0, 2, 1, 3).unsqueeze(2).float()             # [M,H,1,L,NP] NP个采样点权重，各占多少比例，学的
        out = (s * a).sum(-1)                                         # [M,H,Ch,L]
        return out.permute(0, 3, 1, 2).reshape(M, L, C) #合并头


class SpatialCrossAttention(nn.Module):
    """
    源码 spatial_cross_attention.py SpatialCrossAttention
        1. rebatch：每路相机只取「被它看见」的 query（bev_mask），省 3~4 倍计算
        2. 每路相机内做 MSDeformableAttention3D
        3. 写回 slots，按「看见该格的相机数」平均
        4. output_proj → dropout → + 残差

    注意：官方 encoder 调用 cross_attn 时 query_pos=None（只有 TSA 用 bev_pos），这里保持一致
    """

    def __init__(self, embed_dims=256, num_Z_anchors=4, num_points=8,
                 learnable=True, dropout=0.1):
        super().__init__()
        self.deformable_attention = MSDeformableAttention3D(
            embed_dims, 8, num_Z_anchors, num_points, learnable)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.output_proj.weight); nn.init.zeros_(self.output_proj.bias)

    def forward(self, query, value, residual=None, query_pos=None,
                cam_meta=None, spatial_shape=None):
        """
        query    [B,Q,C]        value [B,N,h*w,C]
        cam_meta BEVFormerEncoder.rebatch() 的输出:
                 idx [B,N,L]  keep [B,N,L]  ref [B,N,L,Z,2]  count [B,Q]
        """
        inp_residual = query if residual is None else residual
        if query_pos is not None:
            query = query + query_pos
        B, Q, C = query.shape
        N = value.shape[1]
        idx, keep, ref, count = (cam_meta[k] for k in ('idx', 'keep', 'ref', 'count'))
        L = idx.shape[-1]

        # ---- queries_rebatch ----
        q = query.unsqueeze(1).expand(-1, N, -1, -1)
        q = q.gather(2, idx[..., None].expand(-1, -1, -1, C))         # [B,N,L,C]
        out = self.deformable_attention(q.reshape(B * N, L, C), value.flatten(0, 1),
                                        ref.flatten(0, 1), spatial_shape).view(B, N, L, C)
        out = out * keep[..., None].to(out.dtype)

        # ---- 官方: slots[j, index_query_per_img] += queries[j, i, :len(index)] ; slots / count ----
        slots = out.new_zeros(B, Q, C)
        slots.scatter_add_(1, idx.reshape(B, N * L, 1).expand(-1, -1, C),
                           out.reshape(B, N * L, C))
        slots = slots / count[..., None].to(slots.dtype) #平均融合多相机特征
        return self.dropout(self.output_proj(slots)) + inp_residual


# ==================== Encoder 层 ====================
class BEVFormerLayer(nn.Module):
    """
    源码 encoder.py BEVFormerLayer.forward —— 按 operation_order 依次执行

    官方配置 operation_order = ('self_attn', 'norm', 'cross_attn', 'norm', 'ffn', 'norm')
      · 第一个不是 'norm' → post-norm：先算子层（内部已加残差），再 LayerNorm
      · 若写成 ('norm', 'self_attn', 'norm', 'cross_attn', 'norm', 'ffn') → pre-norm，
        此时残差用 identity（进 norm 之前的值）传给各模块
    """

    VALID_OPS = {'self_attn', 'norm', 'cross_attn', 'ffn'}

    def __init__(self, attentions, embed_dims=256, feedforward_channels=512,
                 ffn_drop=0.1,
                 operation_order=('self_attn', 'norm', 'cross_attn', 'norm', 'ffn', 'norm')):
        super().__init__()
        assert set(operation_order) <= self.VALID_OPS, operation_order
        n_attn = sum(op in ('self_attn', 'cross_attn') for op in operation_order)
        assert len(attentions) == n_attn, f"需要 {n_attn} 个 attention，给了 {len(attentions)}"
        self.operation_order = tuple(operation_order)
        self.pre_norm = operation_order[0] == 'norm'
        self.attentions = nn.ModuleList(attentions)
        self.norms = nn.ModuleList([nn.LayerNorm(embed_dims)
                                    for _ in range(operation_order.count('norm'))])
        self.ffns = nn.ModuleList([FFN(embed_dims, feedforward_channels, ffn_drop)
                                   for _ in range(operation_order.count('ffn'))])

    def forward(self, query, value, bev_pos=None, ref_2d=None, prev_bev=None,
                prev_valid=None, cam_meta=None, bev_hw=None, feat_hw=None):
        norm_index = attn_index = ffn_index = 0
        identity = query
        for layer in self.operation_order:
            if layer == 'self_attn':
                query = self.attentions[attn_index](
                    query, prev_bev, identity if self.pre_norm else None,
                    query_pos=bev_pos, reference_points=ref_2d,
                    spatial_shape=bev_hw, prev_valid=prev_valid)
                attn_index += 1
                identity = query
            elif layer == 'norm':
                query = self.norms[norm_index](query)
                norm_index += 1
            elif layer == 'cross_attn':
                query = self.attentions[attn_index](
                    query, value, identity if self.pre_norm else None,
                    query_pos=None, cam_meta=cam_meta, spatial_shape=feat_hw)
                attn_index += 1
                identity = query
            elif layer == 'ffn':
                query = self.ffns[ffn_index](query, identity if self.pre_norm else None)
                ffn_index += 1
        return query


# ==================== Encoder ====================
class BEVFormerEncoder(nn.Module):
    """
    源码 encoder.py BEVFormerEncoder
        · get_reference_points：ref_3d（柱子上 Z 个点）与 ref_2d（格子中心）—— 固定，作为 buffer
        · point_sampling：ref_3d 用 lidar2img 投到各相机 → reference_points_cam + bev_mask
          （每次前向只算一次，所有层共用）
        · 有 prev_bev 时拼成 hybrid value = [prev_bev, bev_query] 交给每层 TSA
    """

    def __init__(self, layers, bev_coords, bev_hw, pc_range,
                 z_range=(-2.0, 4.0), num_points_in_pillar=4):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.bev_h, self.bev_w = bev_hw
        ref_3d, ref_2d = self.get_reference_points(bev_coords, pc_range,
                                                   z_range, num_points_in_pillar)
        self.register_buffer('ref_3d', ref_3d, persistent=False)   # [Q,Z,3] 米
        self.register_buffer('ref_2d', ref_2d, persistent=False)   # [Q,2]   [0,1]

    @staticmethod
    def get_reference_points(bev_coords, pc_range, z_range, num_points_in_pillar):
        """
        官方 3d: zs = linspace(0.5, Z-0.5, n) / Z → 再映射到 pc_range 的 z 区间（取等分区间的中心）
        官方 2d: 格子中心 (i+0.5)/H, (j+0.5)/W
        """
        Q = bev_coords.shape[0]
        z0, z1 = z_range
        n = num_points_in_pillar
        zs = z0 + (z1 - z0) * (torch.arange(n, dtype=torch.float32) + 0.5) / n
        ref_3d = torch.cat([bev_coords[:, None, :].expand(Q, n, 2),
                            zs[None, :, None].expand(Q, n, 1)], dim=-1)
        # 自车系 (x 前, y 右) → 图像坐标 (u 列, v 行)，行 0 = 最前方
        ref_2d = torch.stack([(bev_coords[:, 1] / pc_range + 1) / 2,
                              (-bev_coords[:, 0] / pc_range + 1) / 2], dim=-1)
        return ref_3d, ref_2d

    def point_sampling(self, lidar2img, img_hw):
        """→ reference_points_cam [B,N,Q,Z,2] ∈[0,1] , bev_mask [B,N,Q,Z]"""
        Q, Z, _ = self.ref_3d.shape
        ref = torch.cat([self.ref_3d, self.ref_3d.new_ones(Q, Z, 1)], -1)
        pts = torch.einsum('bnij,qzj->bnqzi', lidar2img.float(), ref)
        eps = 1e-5
        depth = pts[..., 2]
        uv = pts[..., :2] / depth.clamp(min=eps).unsqueeze(-1)
        img_h, img_w = img_hw
        uv = uv / uv.new_tensor([img_w, img_h])
        bev_mask = ((depth > eps) & (uv[..., 0] > 0) & (uv[..., 0] < 1)
                    & (uv[..., 1] > 0) & (uv[..., 1] < 1))
        return uv, bev_mask

    @staticmethod
    def rebatch(reference_points_cam, bev_mask):
        """
        官方在 SCA 里做: index_query_per_img = mask_per_img[0].sum(-1).nonzero()
        这里向量化 + 逐样本：按「命中」排序，取前 L 个（L = 各相机命中数最大值）
        """
        hit = bev_mask.any(-1)                                         # [B,N,Q]
        L = max(int(hit.sum(-1).max()), 1)
        idx = torch.argsort(hit.to(torch.int8), dim=-1, descending=True,
                            stable=True)[..., :L]                      # [B,N,L]
        Z = reference_points_cam.shape[-2]
        return {
            'idx': idx,
            'keep': hit.gather(-1, idx),
            'ref': reference_points_cam.gather(2, idx[..., None, None].expand(-1, -1, -1, Z, 2)),
            'count': hit.sum(1).clamp(min=1),                          # [B,Q] 看见该格的相机数
        }

    def forward(self, bev_query, value, bev_pos, lidar2img, img_hw, feat_hw,
                prev_bev=None, prev_valid=None):
        ref_cam, bev_mask = self.point_sampling(lidar2img, img_hw)
        cam_meta = self.rebatch(ref_cam, bev_mask)

        # 官方: prev_bev = torch.stack([prev_bev, bev_query], 1)
        if prev_bev is not None:
            prev_bev = torch.stack([prev_bev.to(bev_query.dtype), bev_query], 1)

        output = bev_query
        for layer in self.layers:
            output = layer(output, value, bev_pos=bev_pos, ref_2d=self.ref_2d,
                           prev_bev=prev_bev, prev_valid=prev_valid,
                           cam_meta=cam_meta, bev_hw=(self.bev_h, self.bev_w),
                           feat_hw=feat_hw)
        return output


# ==================== 完整模型 ====================
class MiniBEVFormerST(nn.Module):

    def __init__(self, bev_size=(128, 128), pc_range=51.2, embed_dims=256,
                 num_layers=3, num_classes=4, pretrained=True,
                 sca_type='deform', use_temporal=True,
                 freeze_bn=True, frozen_stages=1,
                 num_cams=6, use_cams_embeds=True,
                 use_can_bus=True, can_bus_dims=9,
                 z_range=(-2.0, 4.0), num_points_in_pillar=4,
                 sca_num_points=8, tsa_num_points=4, ffn_dims=512,
                 operation_order=None, with_velocity=False,
                 backbone='r50', backbone_ckpt=None, vit_config=None, vit_grad_ckpt=False):
        super().__init__()
        self.bev_h, self.bev_w = bev_size
        self.pc_range = pc_range
        self.embed_dims = embed_dims
        self.use_temporal = use_temporal
        self.freeze_bn = freeze_bn
        self.use_cams_embeds = use_cams_embeds
        self.use_can_bus = use_can_bus

        # ---- 图像骨干 ----
        #   r50     : torchvision ResNet-50（pretrained=ImageNet）到 layer3，1/16
        #   mae_vit : MAEpre 的 ViT 编码器（backbone_ckpt=MAE 预训练；只给 vit_config=随机初始化），1/16
        self.backbone_type = backbone
        if backbone == 'r50':
            self.backbone = ImageBackbone(embed_dims, pretrained)
            self._freeze_backbone(frozen_stages)
        elif backbone == 'mae_vit':
            from vit_backbone import MAEViTBackbone
            self.backbone = MAEViTBackbone(embed_dims, checkpoint=backbone_ckpt,
                                           model_config=None if backbone_ckpt else vit_config,
                                           grad_ckpt=vit_grad_ckpt)
        else:
            raise ValueError(backbone)

        # ---- PerceptionTransformer 里的几样东西 ----
        self.bev_embedding = nn.Embedding(self.bev_h * self.bev_w, embed_dims)
        self.pos_embed = LearnedPosEncoding(embed_dims, self.bev_h, self.bev_w)
        if use_cams_embeds:
            self.cams_embeds = nn.Parameter(torch.empty(num_cams, embed_dims))
            nn.init.normal_(self.cams_embeds)
        if use_can_bus:
            self.can_bus_mlp = nn.Sequential(
                nn.Linear(can_bus_dims, embed_dims // 2), nn.ReLU(inplace=True),
                nn.Linear(embed_dims // 2, embed_dims), nn.ReLU(inplace=True),
                nn.LayerNorm(embed_dims))

        # ---- Encoder ----
        coords = self._make_coords()
        self.register_buffer('bev_coords', coords, persistent=False)
        if operation_order is None:
            operation_order = (('self_attn', 'norm', 'cross_attn', 'norm', 'ffn', 'norm')
                               if use_temporal else ('cross_attn', 'norm', 'ffn', 'norm'))
        assert ('self_attn' in operation_order) == use_temporal

        def make_layer():
            attns = []
            for op in operation_order:
                if op == 'self_attn':
                    attns.append(TemporalSelfAttention(embed_dims, num_points=tsa_num_points))
                elif op == 'cross_attn':
                    attns.append(SpatialCrossAttention(
                        embed_dims, num_points_in_pillar, sca_num_points,
                        learnable=(sca_type == 'deform')))
            return BEVFormerLayer(attns, embed_dims, ffn_dims, 0.1, operation_order)

        self.encoder = BEVFormerEncoder([make_layer() for _ in range(num_layers)],
                                        coords, (self.bev_h, self.bev_w), pc_range,
                                        z_range, num_points_in_pillar)
        self.head = CenterHead(embed_dims, num_classes, reg_channels=10 if with_velocity else 8)

    # ---------- 骨干冻结（官方 norm_eval=True, frozen_stages=1）----------
    def _freeze_backbone(self, frozen_stages):
        """
        stem 结构: [conv1, bn1, relu, maxpool, layer1, layer2, layer3]
        frozen_stages=1 → 冻结 conv1/bn1 + layer1；freeze_bn → 所有 BN 不训练、不更新统计量
        """
        stem = self.backbone.stem
        frozen = [stem[0], stem[1]] + [stem[4]] * (frozen_stages >= 1)
        for m in frozen:
            for p in m.parameters():
                p.requires_grad_(False)
        if self.freeze_bn:
            for m in self.backbone.modules():
                if isinstance(m, nn.BatchNorm2d):
                    for p in m.parameters():
                        p.requires_grad_(False)

    def train(self, mode=True):
        """model.train() 会把 BN 切回训练模式，这里再按回 eval（mmdet 的 norm_eval）"""
        super().train(mode)
        if mode and self.freeze_bn:
            for m in self.backbone.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    # ---------- BEV 网格 ----------
    def _make_coords(self):
        """
        BEV 格子中心的自车系坐标 [H*W, 2]；行 0 = 最前方，列 0 = 最左
        第 j 格中心 = -R + v(j+0.5)，与 bev_target.encode_targets 一致
        （修正了 mini_bevformer.py 用 linspace(±R) 造成的半格错位）
        """
        R = self.pc_range
        vx, vy = 2 * R / self.bev_h, 2 * R / self.bev_w
        xs = torch.linspace(R - vx / 2, -R + vx / 2, self.bev_h)
        ys = torch.linspace(-R + vy / 2, R - vy / 2, self.bev_w)
        gx, gy = torch.meshgrid(xs, ys, indexing='ij')
        return torch.stack([gx.flatten(), gy.flatten()], dim=1)

    def _coords_to_grid(self, xy):
        """自车系 (x,y) → grid_sample 坐标 [-1,1]（align_corners=False，±1 = 外边缘 ±R）"""
        return torch.stack([xy[..., 1] / self.pc_range, -xy[..., 0] / self.pc_range], -1)

    # ---------- 上一帧 BEV 对齐 ----------
    def align_prev_bev(self, prev_bev, cur2prev):
        """
        对当前每个格子中心 p，去上一帧 BEV 的 cur2prev·p 处双线性取值
        （官方：rotate(prev_bev, Δyaw) + TSA 参考点加 shift；这里一步完成）
        prev_bev [B,Q,C]  cur2prev [B,4,4]
        """
        B, Q, C = prev_bev.shape
        R = cur2prev[:, :2, :2].float()
        t = cur2prev[:, :2, 3].float()
        xy_prev = torch.einsum('bij,qj->bqi', R, self.bev_coords) + t[:, None, :]
        grid = self._coords_to_grid(xy_prev).view(B, self.bev_h, self.bev_w, 2)
        fmap = prev_bev.transpose(1, 2).reshape(B, C, self.bev_h, self.bev_w)
        out = F.grid_sample(fmap, grid.to(fmap.dtype), mode='bilinear',
                            padding_mode='zeros', align_corners=False)
        return out.flatten(2).transpose(1, 2)

    # ---------- PerceptionTransformer.get_bev_features ----------
    def get_bev_features(self, imgs, lidar2img, prev_bev=None, cur2prev=None,
                         prev_valid=None, can_bus=None):
        """单帧 → BEV 特征 [B,Q,C]；prev_bev=None 表示没有历史"""
        B = imgs.shape[0]
        img_feats = self.backbone(imgs)                               # [B,N,C,h,w]
        h, w = img_feats.shape[-2:]

        # ① bev_queries / bev_pos
        bev_queries = self.bev_embedding.weight.unsqueeze(0).repeat(B, 1, 1)
        bev_pos = self.pos_embed().unsqueeze(0).to(bev_queries.dtype)

        # ② 上一帧 BEV 对齐到当前自车系
        if self.use_temporal and prev_bev is not None:
            prev_bev = self.align_prev_bev(prev_bev, cur2prev)
        else:
            prev_bev = None

        # ③ CAN bus：自车运动状态加到所有 query 上
        if self.use_can_bus:
            assert can_bus is not None, "use_can_bus=True 时必须传入 can_bus"
            bev_queries = bev_queries + self.can_bus_mlp(can_bus.to(bev_queries.dtype))[:, None, :]

        # ④ 图像特征展平 + 相机编码（官方还有 level_embeds，单尺度时省略）
        feat = img_feats.flatten(3).transpose(2, 3)                   # [B,N,h*w,C]
        if self.use_cams_embeds:
            feat = feat + self.cams_embeds[None, :, None, :].to(feat.dtype)

        # ⑤ Encoder
        return self.encoder(bev_queries, feat, bev_pos, lidar2img,
                            img_hw=imgs.shape[-2:], feat_hw=(h, w),
                            prev_bev=prev_bev, prev_valid=prev_valid)

    extract_bev = get_bev_features          # 兼容 train_bev_st.py 的旧名字

    def decode(self, bev):
        B = bev.shape[0]
        bev = bev.permute(0, 2, 1).reshape(B, self.embed_dims, self.bev_h, self.bev_w)
        return self.head(bev)

    def forward(self, imgs, lidar2img, prev_bev=None, cur2prev=None,
                prev_valid=None, can_bus=None):
        bev = self.get_bev_features(imgs, lidar2img, prev_bev, cur2prev, prev_valid, can_bus)
        out = self.decode(bev)
        out['bev'] = bev
        return out


# ==================== 自测 ====================
if __name__ == '__main__':
    torch.manual_seed(0)
    print("=== MiniBEVFormer-ST 自测 ===")

    # 0) 结构
    model = MiniBEVFormerST(bev_size=(64, 64), num_layers=2, pretrained=False)
    n = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n/1e6:.1f} M")
    lay = model.encoder.layers[0]
    print(f"operation_order: {' → '.join(lay.operation_order)}  "
          f"({'pre' if lay.pre_norm else 'post'}-norm)")
    print(f"  attentions: {[type(a).__name__ for a in lay.attentions]}, "
          f"norms: {len(lay.norms)}, ffns: {len(lay.ffns)}")

    # 1) 格子坐标与训练目标一致
    from bev_target import encode_targets
    m = MiniBEVFormerST(bev_size=(128, 128), pc_range=51.2, num_layers=1, pretrained=False)
    idx = torch.randint(0, 128 * 128, (200,)).tolist() + [0, 127, 128 * 127, 128 * 128 - 1]
    bad = 0
    for q in idx:
        x, y = m.bev_coords[q].tolist()
        _, _, mask = encode_targets(torch.tensor([[x, y, 0, 4, 2, 1.5, 0]]).numpy(),
                                    torch.tensor([0]).numpy(), bev_size=128, pc_range=51.2)
        bad += int(mask.flatten().argmax()) != q
    print(f"格子↔真值 对齐: {len(idx)} 个格子错位 {bad} 个  {'✓' if bad == 0 else '✗'}")

    # 2) ref_2d 与 grid 定义一致：用 ref_2d 在一张「格子编号图」上采样，应取回自己的编号
    ids = torch.arange(128 * 128, dtype=torch.float32).view(1, 1, 128, 128)
    g = (m.encoder.ref_2d * 2 - 1).view(1, 1, -1, 2)
    got = F.grid_sample(ids, g, align_corners=False).flatten()
    ok2 = torch.allclose(got, torch.arange(128 * 128, dtype=torch.float32))
    print(f"ref_2d 自采样: {'✓' if ok2 else '✗'}")

    # 3) warp：向前 0.8 m → BEV 下移一格
    fmap = torch.zeros(1, 1, 128, 128); fmap[0, 0, 60, 70] = 1.0
    T = torch.eye(4).unsqueeze(0); T[0, 0, 3] = 0.8
    out = m.align_prev_bev(fmap.flatten(2).transpose(1, 2), T)
    r, c = divmod(int(out.argmax()), 128)
    print(f"warp 平移: (60,70) → ({r},{c}) 值 {out.max():.3f}  "
          f"{'✓' if (r, c) == (61, 70) and out.max() > 0.999 else '✗'}")

    # 4) 前向 / 时序前向 / 反传
    B, N, H, W = 2, 6, 256, 448
    imgs = torch.randn(B, N, 3, H, W)
    f = W / (2 * math.tan(math.radians(70) / 2))
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    R = torch.tensor([[0., 1., 0.], [0., 0., -1.], [1., 0., 0.]])
    l2i = torch.eye(4).repeat(B, N, 1, 1); l2i[:, :, :3, :3] = K @ R
    can = torch.randn(B, 9)

    model.eval()
    with torch.no_grad():
        o1 = model(imgs, l2i, can_bus=can)
    print(f"无历史  heatmap {tuple(o1['heatmap'].shape)} reg {tuple(o1['reg'].shape)}")

    model.train()
    o2 = model(imgs, l2i, prev_bev=o1['bev'], cur2prev=torch.eye(4).repeat(B, 1, 1),
               prev_valid=torch.tensor([True, False]), can_bus=can)
    tgt = torch.zeros_like(o2['heatmap']); tgt[0, 0, 30, 30] = 1.0
    loss = focal_loss(o2['heatmap'], tgt)
    loss.backward()
    checks = [('TSA  sampling_offsets', 'attentions.0.sampling_offsets'),
              ('TSA  attention_weights', 'attentions.0.attention_weights'),
              ('SCA  sampling_offsets', 'attentions.1.deformable_attention.sampling_offsets'),
              ('SCA  attention_weights', 'attentions.1.deformable_attention.attention_weights'),
              ('FFN', 'ffns.0'), ('cams_embeds', 'cams_embeds'), ('can_bus_mlp', 'can_bus_mlp')]
    for label, key in checks:
        gsum = sum(p.grad.abs().sum().item() for k, p in model.named_parameters()
                   if key in k and p.grad is not None)
        print(f"  grad {label:24s}: {gsum:.3e} {'✓' if gsum > 0 else '✗'}")

    # 5) pre-norm 也能搭（源码里改 operation_order 即可切换）
    pre = MiniBEVFormerST(bev_size=(32, 32), num_layers=1, pretrained=False,
                          operation_order=('norm', 'self_attn', 'norm', 'cross_attn',
                                           'norm', 'ffn'))
    pre.eval()
    with torch.no_grad():
        o = pre(imgs[:, :, :, :128, :224], l2i, can_bus=can)
    print(f"pre-norm 变体: {' → '.join(pre.encoder.layers[0].operation_order)}  "
          f"输出 {tuple(o['heatmap'].shape)} ✓")
