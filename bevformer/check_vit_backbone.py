#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Checks for the MAE ViT backbone adapter (CPU is enough):
  1. Equivalence: on the same image, adapter tokens == mae/ SharedMAEEncoder tokens (no masking).
     ImageNet normalization -> de-normalization must exactly recover MAE's [0, 1] input.
  2. Any resolution: a 224-pretrained checkpoint runs at 256x448 and outputs a 1/16 feature map.
  3. Random init (--vit-config) works.
  4. Plugged into MiniBEVFormerST: forward / backward, gradients reach the ViT blocks.
"""

import argparse
import json
import math
import os

import torch

from vit_backbone import MAEViTBackbone, IMG_MEAN, IMG_STD, _mae_module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--vit-config', required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    ok = []

    # 1) 等价性
    bb = MAEViTBackbone(256, checkpoint=a.ckpt).eval()
    _mae_module()
    from src.spatiotemporal.model import SharedMAEEncoder
    state = torch.load(os.path.expanduser(a.ckpt), map_location='cpu', weights_only=False)
    ref = SharedMAEEncoder(state['metadata']['identity']['config']['model']).eval()
    ref.mae.load_state_dict(state['model'])
    hw = bb.model_config['image_size']
    hw = (hw, hw) if isinstance(hw, int) else tuple(hw)
    x01 = torch.rand(2, 3, *hw)
    mean, std = torch.tensor(IMG_MEAN).view(1, 3, 1, 1), torch.tensor(IMG_STD).view(1, 3, 1, 1)
    with torch.no_grad():
        ours, _ = bb.encode(((x01 - mean) / std) * std + mean)
        theirs = ref(x01)[:, 1:]
    err = (ours - theirs).abs().max().item()
    ok.append(err < 1e-4)
    print(f"[1] 适配层 vs MAEpre 编码器（{hw[0]}×{hw[1]}）: 最大差 {err:.2e}  {'✓' if ok[-1] else '✗'}")

    # 2) 任意分辨率
    with torch.no_grad():
        f = bb(torch.randn(1, 6, 3, 256, 448))
    ok.append(tuple(f.shape) == (1, 6, 256, 16, 28) and torch.isfinite(f).all().item())
    print(f"[2] 256×448 输入 → 特征 {tuple(f.shape)}  {'✓' if ok[-1] else '✗'}")

    # 3) 随机初始化 ViT-S
    cfg = json.load(open(os.path.expanduser(a.vit_config)))['model']
    rnd = MAEViTBackbone(256, model_config=cfg)
    n = sum(p.numel() for p in rnd.parameters())
    ok.append(rnd.embed_dim == cfg['encoder_embed_dim'])
    print(f"[3] 随机初始化 ViT（{cfg['encoder_embed_dim']} 维 × {cfg['encoder_depth']} 层）: "
          f"骨干参数 {n/1e6:.1f} M  {'✓' if ok[-1] else '✗'}")

    # 4) 接入 MiniBEVFormerST
    from mini_bevformer_st import MiniBEVFormerST, focal_loss
    model = MiniBEVFormerST(bev_size=(32, 32), num_layers=1, num_classes=10, with_velocity=True,
                            backbone='mae_vit', backbone_ckpt=a.ckpt)
    B, N, H, W = 1, 6, 128, 224
    imgs = torch.randn(B, N, 3, H, W)
    fx = W / (2 * math.tan(math.radians(70) / 2))
    K = torch.tensor([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]])
    R = torch.tensor([[0., 1., 0.], [0., 0., -1.], [1., 0., 0.]])
    l2i = torch.eye(4).repeat(B, N, 1, 1); l2i[:, :, :3, :3] = K @ R
    out = model(imgs, l2i, can_bus=torch.randn(B, 9))
    tgt = torch.zeros_like(out['heatmap']); tgt[0, 0, 10, 10] = 1
    (focal_loss(out['heatmap'], tgt) + out['reg'].abs().mean()).backward()
    g = sum(p.grad.abs().sum().item() for n_, p in model.named_parameters()
            if n_.startswith('backbone.blocks') and p.grad is not None)
    ok.append(out['reg'].shape[1] == 10 and g > 0)
    print(f"[4] MiniBEVFormerST + mae_vit: heatmap {tuple(out['heatmap'].shape)}, "
          f"ViT blocks 梯度 {g:.3e}  {'✓' if ok[-1] else '✗'}")
    print('\n全部通过 ✓' if all(ok) else '\n存在失败项 ✗')


if __name__ == '__main__':
    main()
