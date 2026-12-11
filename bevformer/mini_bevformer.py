#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MiniBEVFormer: a compact BEVFormer implemented from scratch (first version).

Differences from the paper:
  - spatial cross-attention uses fixed sampling points instead of learned deformable offsets
  - CenterPoint-style heatmap head instead of DETR queries (converges more easily)
  - temporal fusion is optional
See mini_bevformer_st.py for the full spatiotemporal version used in the experiments.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


# ==================== 图像骨干 ====================
class ImageBackbone(nn.Module):
    """ResNet 提取多相机图像特征"""

    def __init__(self, out_channels=256, pretrained=True):
        super().__init__()
        net = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.DEFAULT
            if pretrained else None)
        # 
        self.stem = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool,
            net.layer1, net.layer2, net.layer3)
        self.proj = nn.Conv2d(1024, out_channels, 1)

    def forward(self, imgs):
        """imgs [B,N,3,H,W] → [B,N,C,H/16,W/16]"""
        B, N = imgs.shape[:2]
        x = imgs.flatten(0, 1)              # [B*N,3,H,W]
        x = self.stem(x)
        x = self.proj(x)
        _, C, h, w = x.shape
        return x.view(B, N, C, h, w)


# ==================== 空间交叉注意力（核心）====================
class SpatialCrossAttention(nn.Module):
    """
    BEV 格子 → 多相机图像 的特征采样

    这是 BEVFormer 论文第 4 节的核心机制:
      1. 每个 BEV 格子对应一根「柱子」，在柱子上取 Z 个高度点
      2. 把这些 3D 点用 lidar2img 投影到 6 路相机
      3. 在投影落点处采样图像特征
      4. 对所有有效采样求平均，得到该格子的特征
    """

    def __init__(self, embed_dims=256, num_heights=4,
                 z_range=(-2.0, 4.0)):
        super().__init__()
        self.embed_dims = embed_dims 
        self.num_heights = num_heights
        self.z_range = z_range
        self.output_proj = nn.Linear(embed_dims, embed_dims)

    def forward(self, bev_query, img_feats, lidar2img, bev_coords):
        """
        bev_query  : [B, X*Y, C]
        img_feats  : [B, N, C, h, w]
        lidar2img  : [B, N, 4, 4]
        bev_coords : [X*Y, 2]   每格的 (x,y) 自车系坐标
        """
        B, N, C, h, w = img_feats.shape
        num_query = bev_coords.shape[0]
        Z = self.num_heights
        device = bev_query.device

        # ---- 1) 构造 3D 参考点（柱子上的 Z 个高度）----
        zs = torch.linspace(self.z_range[0], self.z_range[1], Z,
                            device=device)
        ref = torch.zeros(num_query, Z, 3, device=device)
        ref[:, :, 0] = bev_coords[:, 0:1]
        ref[:, :, 1] = bev_coords[:, 1:2]
        ref[:, :, 2] = zs.unsqueeze(0)

        ref_h = torch.cat(
            [ref.reshape(-1, 3),
             torch.ones(num_query * Z, 1, device=device)], dim=1)

        # ---- 2) 投影到各相机（一次 einsum 搞定 6 相机 × 所有点）----
        pts = torch.einsum('bnij,pj->bnpi', lidar2img, ref_h)

        depth = pts[..., 2]                          # [B,N,P]
        eps = 1e-5
        uv = pts[..., :2] / torch.clamp(depth.unsqueeze(-1), min=eps)

        # ---- 3) 有效性掩码：深度为正 且 落在图像内 ----
        img_w, img_h = w * 16, h * 16          # 骨干下采样 16 倍
        u_norm = uv[..., 0] / img_w * 2 - 1
        v_norm = uv[..., 1] / img_h * 2 - 1
        valid = ((depth > eps) &
                 (u_norm > -1) & (u_norm < 1) &
                 (v_norm > -1) & (v_norm < 1))

        grid = torch.stack([u_norm, v_norm], dim=-1)   # [B,N,P,2]

        # ---- 4) 采样图像特征 ----
        feats = img_feats.flatten(0, 1)               # [B*N,C,h,w]
        g = grid.flatten(0, 1).unsqueeze(2)           # [B*N,P,1,2]
        sampled = F.grid_sample(feats, g, mode='bilinear',
                                padding_mode='zeros',
                                align_corners=False)      # [B*N,C,P,1]
        sampled = sampled.squeeze(-1).permute(0, 2, 1)
        sampled = sampled.view(B, N, num_query, Z, C)

        # ---- 5) 按有效性加权平均 ----
        m = valid.view(B, N, num_query, Z, 1).float()
        summed = (sampled * m).sum(dim=(1, 3))          # [B,P,C]
        count = m.sum(dim=(1, 3)).clamp(min=1.0)
        out = summed / count

        # 残差连接（Transformer 标配，见论文①第 7 节）
        return self.output_proj(out) + bev_query


# ==================== BEV 编码器 ====================
class BEVEncoder(nn.Module):
    def __init__(self, embed_dims=256, num_layers=3, num_heights=4):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                'sca': SpatialCrossAttention(embed_dims, num_heights),
                'norm1': nn.LayerNorm(embed_dims),
                'ffn': nn.Sequential(
                    nn.Linear(embed_dims, embed_dims * 2),
                    nn.ReLU(inplace=True),
                    nn.Linear(embed_dims * 2, embed_dims)),
                'norm2': nn.LayerNorm(embed_dims),
            }))

    def forward(self, bev_query, img_feats, lidar2img, bev_coords):
        x = bev_query
        for layer in self.layers:
            x = layer['norm1'](
                layer['sca'](x, img_feats, lidar2img, bev_coords))
            x = layer['norm2'](x + layer['ffn'](x))
        return x


# ==================== 检测头 ====================
class CenterHead(nn.Module):
    """
    热力图检测头 —— 比 DETR 风格的 query 头更容易训练收敛

    输出:
        heatmap : [B, num_cls, Y, X]  每类的中心点热力图
        reg     : [B, 8, Y, X]  offset(2)+z(1)+logsize(3)+sincos(2)
                  [B,10, Y, X]  … + velocity(2)  （with_velocity，nuScenes NDS 需要）
    """

    def __init__(self, in_channels=256, num_classes=4, reg_channels=8):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.hm_head = nn.Conv2d(128, num_classes, 1)
        self.reg_head = nn.Conv2d(128, reg_channels, 1)   # 8 = 原版；10 = + 速度 (vx, vy)
        # 热力图偏置初始化为负，避免训练初期大量假正例（CenterNet 惯例）
        self.hm_head.bias.data.fill_(-2.19)

    def forward(self, bev_feat):
        x = self.shared(bev_feat)
        return {'heatmap': self.hm_head(x), 'reg': self.reg_head(x)}


# ==================== 完整模型 ====================
class MiniBEVFormer(nn.Module):

    def __init__(self, bev_size=(128, 128), pc_range=51.2,
                 embed_dims=256, num_layers=3,
                 num_classes=4, pretrained=True):
        super().__init__()
        self.bev_h, self.bev_w = bev_size
        self.pc_range = pc_range
        self.embed_dims = embed_dims

        self.backbone = ImageBackbone(embed_dims, pretrained)
        # BEV query：可学习参数，这是 BEVFormer 的精髓（论文第 3 节）
        self.bev_embedding = nn.Embedding(
            self.bev_h * self.bev_w, embed_dims)
        self.encoder = BEVEncoder(embed_dims, num_layers)
        self.head = CenterHead(embed_dims, num_classes)

        # 预计算每格的自车系坐标（不参与训练）
        self.register_buffer('bev_coords', self._make_coords())

    def _make_coords(self):
        """生成 BEV 网格中心点的自车系坐标 [X*Y, 2]"""
        # x 向前（图像上方），y 向右
        xs = torch.linspace(self.pc_range, -self.pc_range, self.bev_h)
        ys = torch.linspace(-self.pc_range, self.pc_range, self.bev_w)
        gx, gy = torch.meshgrid(xs, ys, indexing='ij')
        return torch.stack([gx.flatten(), gy.flatten()], dim=1)

    def forward(self, imgs, lidar2img):
        B = imgs.shape[0]
        img_feats = self.backbone(imgs)

        bev_q = self.bev_embedding.weight.unsqueeze(0).repeat(B, 1, 1)
        bev = self.encoder(bev_q, img_feats, lidar2img, self.bev_coords)

        # [B, X*Y, C] → [B, C, Y, X]
        bev = bev.permute(0, 2, 1).reshape(
            B, self.embed_dims, self.bev_h, self.bev_w)
        return self.head(bev)


# ==================== 损失函数 ====================
def focal_loss(pred, target, alpha=2.0, beta=4.0):
    """CenterNet 风格的 focal loss（处理正负样本极度不平衡）"""
    pred = torch.clamp(torch.sigmoid(pred), 1e-4, 1 - 1e-4)
    pos_mask = target.eq(1).float()
    neg_mask = 1 - pos_mask

    pos_loss = -torch.log(pred) * torch.pow(1 - pred, alpha) * pos_mask
    neg_loss = (-torch.log(1 - pred) * torch.pow(pred, alpha)
                * torch.pow(1 - target, beta) * neg_mask)

    n_pos = pos_mask.sum()
    if n_pos == 0:
        return neg_loss.sum()
    return (pos_loss.sum() + neg_loss.sum()) / n_pos


# ==================== 自测 ====================
if __name__ == '__main__':
    print("=== MiniBEVFormer 形状与前向测试 ===")
    model = MiniBEVFormer(bev_size=(64, 64), num_layers=2,
                          pretrained=False)
    n = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n/1e6:.1f} M")

    B, N, H, W = 2, 6, 256, 448
    imgs = torch.randn(B, N, 3, H, W)
    l2i = torch.eye(4).repeat(B, N, 1, 1)
    f = W / (2 * math.tan(math.radians(70) / 2))
    K = torch.tensor([[f, 0, W/2], [0, f, H/2], [0, 0, 1]])
    R = torch.tensor([[0., 1., 0.], [0., 0., -1.], [1., 0., 0.]])
    l2i[:, :, :3, :3] = K @ R

    model.eval()
    with torch.no_grad():
        out = model(imgs, l2i)
    print(f"heatmap: {tuple(out['heatmap'].shape)}")
    print(f"reg    : {tuple(out['reg'].shape)}")

    model.train()
    out = model(imgs, l2i)
    tgt = torch.zeros_like(out['heatmap']); tgt[0, 0, 30, 30] = 1.0
    loss = focal_loss(out['heatmap'], tgt)
    loss.backward()
    g = sum(p.grad.abs().sum().item() for p in model.parameters()
            if p.grad is not None)
    print(f"loss: {loss.item():.4f} | 梯度总量: {g:.1f} "
          f"{'✓' if g > 0 else '✗'}")