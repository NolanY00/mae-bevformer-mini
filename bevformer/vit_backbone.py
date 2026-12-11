#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MAE ViT encoder as the BEVFormer image backbone (same interface as mini_bevformer.ImageBackbone).

  imgs [B,N,3,H,W] (ImageNet mean/std normalized, as in the BEV datasets)
    -> de-normalize back to [0, 1] (MAE's pretraining input domain)
    -> patch_embed (16x16) + sin-cos position encoding generated for the actual grid (any resolution)
    -> all tokens (no masking) through the encoder blocks + encoder_norm, CLS dropped
    -> reshape to [B*N, D, H/16, W/16] -> 1x1 conv to out_channels
    -> [B,N,C,H/16,W/16]   (single scale at 1/16, a drop-in replacement for ResNet-50 layer3)

The model definition is imported from ../mae (src/models/mae.py), not copied.
Set MAEPRE_ROOT to point elsewhere.

Usage:
    MAEViTBackbone(256, checkpoint='../mae/runs/xxx/best.pt')         # MAE pretrained
    MAEViTBackbone(256, model_config={...mae config['model']...})     # random init (control)
"""

import os
import sys

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as _ckpt

MAEPRE_ROOT = os.path.expanduser(os.environ.get(
    'MAEPRE_ROOT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'mae')))

IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)


def _mae_module():
    if MAEPRE_ROOT not in sys.path:
        sys.path.insert(0, MAEPRE_ROOT)
    from src.models import mae
    return mae


class MAEViTBackbone(nn.Module):

    def __init__(self, out_channels=256, checkpoint=None, model_config=None, grad_ckpt=False):
        super().__init__()
        if (checkpoint is None) == (model_config is None):
            raise ValueError('给 checkpoint（MAE 预训练）或 model_config（随机初始化）其中之一')
        mae_lib = _mae_module()
        self._sincos = mae_lib.sincos_2d
        # input_norm: 'unit' = 我们的 MAE 吃 [0,1] 像素；'imagenet' = 官方 MAE 等外部权重吃 ImageNet 标准化输入
        self.input_norm = 'unit'
        self.grad_ckpt = grad_ckpt
        if checkpoint is not None:
            state = torch.load(os.path.expanduser(checkpoint), map_location='cpu', weights_only=False)
            model_config = state['metadata']['identity']['config']['model']
            self.input_norm = state['metadata'].get('input_norm', 'unit')
            if self.input_norm not in ('unit', 'imagenet'):
                raise ValueError(f'unknown input_norm {self.input_norm}')
        mae = mae_lib.SmallMAE(**model_config)
        if checkpoint is not None:
            mae.load_state_dict(state['model'], strict=True)
        self.model_config = dict(model_config)
        self.patch_size = mae.patch_size
        self.embed_dim = model_config['encoder_embed_dim']
        # 只保留编码器；解码器、mask_token 不进 BEVFormer
        self.patch_embed = mae.patch_embed
        self.cls_token = mae.cls_token
        self.blocks = mae.encoder
        self.norm = mae.encoder_norm
        self.proj = nn.Conv2d(self.embed_dim, out_channels, 1)
        self.register_buffer('mean', torch.tensor(IMG_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(IMG_STD).view(1, 3, 1, 1), persistent=False)
        self._pos_cache = {}

    def pos(self, h, w, device):
        key = (h, w, device)
        if key not in self._pos_cache:
            self._pos_cache[key] = self._sincos(h, w, self.embed_dim).to(device)
        return self._pos_cache[key]

    def encode(self, x):
        """x [M,3,H,W]（input_norm 规定的尺度）→ tokens [M, h*w, D]（不含 CLS）, (h, w)"""
        if x.shape[-2] % self.patch_size or x.shape[-1] % self.patch_size:
            raise ValueError(f'H, W 必须是 {self.patch_size} 的倍数，得到 {tuple(x.shape[-2:])}')
        t = self.patch_embed(x)
        h, w = t.shape[-2:]
        pos = self.pos(h, w, x.device).to(t.dtype)
        t = t.flatten(2).transpose(1, 2) + pos[:, 1:]
        cls = (self.cls_token + pos[:, :1]).expand(t.shape[0], -1, -1)
        t = torch.cat([cls, t], 1)
        for blk in self.blocks:
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                t = _ckpt(blk, t, use_reentrant=False)
            else:
                t = blk(t)
        return self.norm(t)[:, 1:], (h, w)

    def forward(self, imgs):
        """imgs [B,N,3,H,W]（ImageNet 标准化）→ [B,N,C,H/16,W/16]"""
        B, N = imgs.shape[:2]
        x = imgs.flatten(0, 1)
        if self.input_norm == 'unit':
            x = x * self.std + self.mean
        tokens, (h, w) = self.encode(x)
        fmap = tokens.transpose(1, 2).reshape(B * N, self.embed_dim, h, w)
        out = self.proj(fmap)
        return out.view(B, N, out.shape[1], h, w)
