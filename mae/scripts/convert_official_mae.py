"""Convert the official MAE ViT-B/16 pre-trained encoder (facebookresearch/mae) to a SmallMAE checkpoint.

Only the encoder exists in mae_pretrain_vit_base.pth; the SmallMAE decoder stays randomly
initialised (BEVFormer discards it). The output records input_norm='imagenet' because the
official model expects ImageNet-normalised input, unlike our MAE ([0,1] pixels).

Verified on save: (1) the official fixed pos_embed equals our sincos_2d(14, 14, 768);
(2) our encoder reproduces an independent timm-style ViT forward on 224x224 input.

  python -m scripts.convert_official_mae
"""
import argparse
import hashlib
from pathlib import Path

import torch

from src.models.mae import SmallMAE, sincos_2d

URL = 'https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth'
CFG = {'image_size': [256, 448], 'patch_size': 16,
       'encoder_embed_dim': 768, 'encoder_depth': 12, 'encoder_num_heads': 12,
       'decoder_embed_dim': 512, 'decoder_depth': 8, 'decoder_num_heads': 16,   # official MAE decoder shape
       'mask_ratio': 0.75, 'norm_pix_loss': True}


def convert(src):
    tgt = {'patch_embed.weight': src['patch_embed.proj.weight'], 'patch_embed.bias': src['patch_embed.proj.bias'],
           'cls_token': src['cls_token'],
           'encoder_norm.weight': src['norm.weight'], 'encoder_norm.bias': src['norm.bias']}
    for i in range(CFG['encoder_depth']):
        a, b = f'blocks.{i}.', f'encoder.{i}.'
        # timm qkv = Linear(D, 3D) split as (q, k, v) -- same layout as MultiheadAttention.in_proj
        pairs = {'attn.qkv.weight': 'self_attn.in_proj_weight', 'attn.qkv.bias': 'self_attn.in_proj_bias',
                 'attn.proj.weight': 'self_attn.out_proj.weight', 'attn.proj.bias': 'self_attn.out_proj.bias',
                 'mlp.fc1.weight': 'linear1.weight', 'mlp.fc1.bias': 'linear1.bias',
                 'mlp.fc2.weight': 'linear2.weight', 'mlp.fc2.bias': 'linear2.bias',
                 'norm1.weight': 'norm1.weight', 'norm1.bias': 'norm1.bias',
                 'norm2.weight': 'norm2.weight', 'norm2.bias': 'norm2.bias'}
        tgt.update({b + v: src[a + k] for k, v in pairs.items()})
    used = {'pos_embed'} | {k for k in src if not k.startswith('blocks.')} | {k for k in src if k.startswith('blocks.')}
    assert used == set(src), set(src) - used
    return tgt


@torch.no_grad()
def reference_vit(src, x, heads=12):
    """Independent timm-style ViT forward (pre-norm blocks, fused qkv), official pos_embed."""
    t = torch.nn.functional.conv2d(x, src['patch_embed.proj.weight'], src['patch_embed.proj.bias'], stride=16)
    t = t.flatten(2).transpose(1, 2) + src['pos_embed'][:, 1:]
    t = torch.cat([(src['cls_token'] + src['pos_embed'][:, :1]).expand(len(x), -1, -1), t], 1)
    ln = lambda z, p: torch.nn.functional.layer_norm(z, z.shape[-1:], src[p + '.weight'], src[p + '.bias'], 1e-6)
    lin = lambda z, p: torch.nn.functional.linear(z, src[p + '.weight'], src[p + '.bias'])
    B, N, D = t.shape
    for i in range(12):
        p = f'blocks.{i}.'
        qkv = lin(ln(t, p + 'norm1'), p + 'attn.qkv').reshape(B, N, 3, heads, D // heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        a = (q @ k.transpose(-2, -1) * (D // heads) ** -0.5).softmax(-1)
        t = t + lin((a @ v).transpose(1, 2).reshape(B, N, D), p + 'attn.proj')
        t = t + lin(torch.nn.functional.gelu(lin(ln(t, p + 'norm2'), p + 'mlp.fc1')), p + 'mlp.fc2')
    return ln(t, 'norm')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='pretrained/mae_pretrain_vit_base.pth')
    ap.add_argument('--out', default='pretrained/official_mae_vitb16_256x448.pt')
    args = ap.parse_args()
    raw = Path(args.src).read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    src = torch.load(args.src, map_location='cpu', weights_only=False)['model']

    pos_err = (src['pos_embed'] - sincos_2d(14, 14, 768)).abs().max().item()
    assert pos_err < 1e-5, f'official pos_embed differs from sincos_2d: {pos_err}'

    model = SmallMAE(**CFG).eval()
    missing, unexpected = model.load_state_dict(convert(src), strict=False)
    assert not unexpected, unexpected
    assert all(k.startswith('decoder') or k in ('mask_token', 'encoder_pos', 'decoder_pos') for k in missing), missing

    torch.manual_seed(0)
    x = torch.randn(2, 3, 224, 224)
    ref = reference_vit(src, x)
    with torch.no_grad():
        t = model.patch_embed(x).flatten(2).transpose(1, 2) + sincos_2d(14, 14, 768)[:, 1:]
        t = torch.cat([(model.cls_token + 0).expand(2, -1, -1), t], 1)
        for blk in model.encoder:
            t = blk(t)
        ours = model.encoder_norm(t)
    err = (ours - ref).abs().max().item()
    print(f'md5 {md5}  pos_embed max err {pos_err:.2e}  encoder forward max err {err:.2e} (|ref| max {ref.abs().max():.1f})')
    assert err < 1e-3, err

    torch.save({'model': model.state_dict(),
                'metadata': {'identity': {'config': {'model': CFG}}, 'input_norm': 'imagenet',
                             'source': URL, 'source_md5': md5,
                             'note': 'official MAE ViT-B/16 IN-1k 1600ep encoder; decoder random (unused downstream)'}},
               args.out)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
