#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3D box ground truth -> heatmap + regression targets."""

import numpy as np
import torch


def gaussian_2d(shape, sigma=1.0):
    m, n = [(s - 1.) / 2. for s in shape]
    y, x = np.ogrid[-m:m+1, -n:n+1]
    g = np.exp(-(x*x + y*y) / (2 * sigma * sigma))
    g[g < np.finfo(g.dtype).eps * g.max()] = 0
    return g


def draw_gaussian(heatmap, center, radius):
    """在热力图上画高斯核（CenterNet 标准做法）"""
    diameter = 2 * radius + 1
    g = gaussian_2d((diameter, diameter), sigma=diameter / 6)
    cx, cy = int(center[0]), int(center[1])
    H, W = heatmap.shape

    left, right = min(cx, radius), min(W - cx, radius + 1)
    top, bottom = min(cy, radius), min(H - cy, radius + 1)
    if left + right <= 0 or top + bottom <= 0:
        return

    masked_hm = heatmap[cy-top:cy+bottom, cx-left:cx+right]
    masked_g = g[radius-top:radius+bottom, radius-left:radius+right]
    # 取最大值：多个目标重叠时保留更强的响应
    np.maximum(masked_hm, masked_g, out=masked_hm)


def encode_targets(gt_boxes, gt_labels, bev_size=128,
                    pc_range=51.2, num_classes=4, min_radius=2, gt_velocity=None):
    """
    gt_boxes  : [M, 7]  (x, y, z, l, w, h, yaw) 自车系
    返回:
        heatmap  [num_classes, H, W]
        reg      [8, H, W]   （传入 gt_velocity [M,2] 时为 [10, H, W]，最后两维 = vx, vy）
        reg_mask [H, W]     哪些位置有真值（只在这些位置算回归损失）
    """
    H = W = bev_size
    heatmap = np.zeros((num_classes, H, W), dtype=np.float32)
    reg = np.zeros((8 if gt_velocity is None else 10, H, W), dtype=np.float32)
    mask = np.zeros((H, W), dtype=np.float32)

    # 自车系 → BEV 像素坐标
    # 注意与模型 _make_coords 的定义保持一致：
    #   x 向前 → 行索引从下往上；y 向右 → 列索引从左往右
    voxel = 2 * pc_range / bev_size

    for i, (box, label) in enumerate(zip(gt_boxes, gt_labels)):
        x, y, z, l, w, h, yaw = box
        if abs(x) >= pc_range or abs(y) >= pc_range:
            continue

        col_f = (y + pc_range) / voxel
        row_f = (pc_range - x) / voxel
        col, row = int(col_f), int(row_f)
        if not (0 <= col < W and 0 <= row < H):
            continue

        # 高斯半径与物体尺寸相关（大物体半径大）
        radius = max(min_radius, int(max(l, w) / voxel / 2))
        draw_gaussian(heatmap[int(label)], (col, row), radius)

        # 回归目标（在中心格子上）
        reg[0, row, col] = col_f - col          # 亚像素 offset x
        reg[1, row, col] = row_f - row          # 亚像素 offset y
        reg[2, row, col] = z
        reg[3, row, col] = np.log(max(l, 0.1))    # log 尺寸更稳定
        reg[4, row, col] = np.log(max(w, 0.1))
        reg[5, row, col] = np.log(max(h, 0.1))
        reg[6, row, col] = np.sin(yaw)          # 用 sin/cos 避免角度突变
        reg[7, row, col] = np.cos(yaw)
        if gt_velocity is not None:
            reg[8:10, row, col] = gt_velocity[i]
        mask[row, col] = 1

    return (torch.from_numpy(heatmap),
            torch.from_numpy(reg),
            torch.from_numpy(mask))