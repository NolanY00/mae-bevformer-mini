"""Architecture figure for the NEW MAE: ViT-S, 256x448 input, built to feed BEVFormer.

Structure numbers are read from configs/trainval_vits_256x448.json (and BEVFormer
defaults from Bevformer/train_bev_st.py). The input image and random mask are real;
the reconstruction panel is a placeholder until ViT-S is trained (pass --ckpt then).

  CUDA_VISIBLE_DEVICES="" python -m scripts.draw_architecture_vits
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from PIL import Image

from src.models.mae import SmallMAE
from scripts.draw_architecture import (ENC, ENC_D, DEC, DEC_D, MSK, CLS, INK,
                                       box, arrow, image, token_column, transformer_block)

BEV, BEV_D = '#e3f0e0', '#4c8a43'


def run(cfg, ckpt, path):
    model = SmallMAE(**cfg).eval()
    trained = ckpt is not None
    if trained:
        state = torch.load(ckpt, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'] if 'model' in state else state)
    h, w = model.image_size
    raw = Image.open(path).convert('RGB')
    x = torch.from_numpy(np.asarray(raw.resize((w, h), Image.Resampling.BICUBIC),
                                    dtype=np.float32) / 255.).permute(2, 0, 1)[None]
    with torch.no_grad():
        _, pred, mask = model(x, generator=torch.Generator().manual_seed(3))
    target = model.patchify(x)
    m = mask[0].bool()
    gray = torch.tensor([.74, .74, .74]).repeat(model.patch_size ** 2)
    to_img = lambda p: model.unpatchify(p[None])[0].permute(1, 2, 0).clamp(0, 1).numpy()
    masked = to_img(torch.where(m[:, None], gray, target[0]))
    recon = None
    if trained:
        if model.norm_pix_loss:
            pred = pred * (target.var(-1, keepdim=True, unbiased=True) + 1e-6).sqrt() + target.mean(-1, keepdim=True)
        recon = to_img(torch.where(m[:, None], pred[0], target[0]))
    patches = [target[0, i].reshape(model.patch_size, model.patch_size, 3).numpy() for i in range(len(m))]
    return model, to_img(target[0]), masked, recon, m.numpy(), patches


def params(model):
    enc = sum(t.numel() for n, t in model.named_parameters() if not n.startswith('decoder') and n != 'mask_token')
    return enc, sum(t.numel() for t in model.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/trainval_vits_256x448.json')
    ap.add_argument('--ckpt', default=None, help='trained ViT-S MAE checkpoint (optional)')
    ap.add_argument('--image', default=str(Path.home() / 'data/nuscenes/samples/CAM_FRONT/'
                                           'n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151481612404.jpg'))
    ap.add_argument('--out', default='docs/mae_vits_bevformer_architecture')
    args = ap.parse_args()

    full = json.loads(Path(args.config).read_text())
    cfg, tr = full['model'], full['train']
    model, img, masked, recon, m, patches = run(cfg, args.ckpt, args.image)
    (H, W), p, (gh, gw) = model.image_size, model.patch_size, model.grid_hw
    N, nv = gh * gw, int((~m).sum())
    D, Dd = cfg['encoder_embed_dim'], cfg['decoder_embed_dim']
    n_enc, n_all = params(model)
    v5 = SmallMAE(**json.loads(Path('configs/trainval.json').read_text())['model'])
    v5_enc, v5_all = params(v5)

    plt.rcParams.update({'font.family': ['DejaVu Sans', 'Noto Sans CJK SC'], 'mathtext.fontset': 'dejavusans'})
    fig = plt.figure(figsize=(17, 10.6))
    ax = fig.add_axes((0, 0, 1, 1)); ax.set_xlim(0, 170); ax.set_ylim(-4, 102); ax.axis('off')

    ax.text(3, 98.6, f'MAEpre · ViT-S MAE at {H}×{W} — pre-training for the BEVFormer image backbone',
            fontsize=15, weight='bold')
    ax.text(3, 95.6, f'{Path(args.config).name}  ·  nuScenes trainval 6-cam keyframes  ·  {n_all / 1e6:.1f} M params '
                     f'(encoder {n_enc / 1e6:.1f} M = ViT-S/16)  ·  example: val scene-0100 CAM_FRONT, real {cfg["mask_ratio"]:.0%} mask'
                     + ('' if recon is not None else '  ·  status: not trained yet'),
            fontsize=9.5, color='#555555')

    # ---------------- (a) pre-training ----------------
    ax.text(3, 91, '(a) Pre-training forward pass', fontsize=11.5, weight='bold')
    IW = 25; IH = IW * H / W; mid = 64
    yt, yb = mid + 2, mid - 2 - IH                      # top / bottom image rows
    image(ax, img, 2, yt, IH, sw=IW)
    ax.text(2 + IW / 2, yt + IH + 1.2, f'input {H}×{W}  (1600×900 resized,\naspect 1.78→1.75: ≈ undistorted)',
            ha='center', fontsize=8.2)
    arrow(ax, (2 + IW / 2, yt - .2), (2 + IW / 2, yb + IH + .3))
    ax.text(2 + IW / 2 + 1, mid, f'patchify {p}×{p}\n→ {gh}×{gw} = {N}\nmask {cfg["mask_ratio"]:.0%}',
            fontsize=7.6, va='center', color='#a33')
    image(ax, masked, 2, yb, IH, sw=IW, grid=(gh, gw))
    ax.text(2 + IW / 2, yb - 2.6, f'visible {nv} · masked {N - nv}\n(train: random-resized crop ~16:9 + flip)',
            ha='center', fontsize=8, color='#555')

    ts = 2.2
    col_top = mid + (7 * ts + 6 * .45) / 2
    vis_idx = np.flatnonzero(~m)
    pick = [patches[i] for i in vis_idx[np.linspace(0, len(vis_idx) - 1, 6).astype(int)]]
    tx = 30.5
    arrow(ax, (2 + IW + .4, yb + IH / 2), (tx - .4, mid - 3), rad=.15)
    token_column(ax, tx, col_top, ['vis'] * 3 + ['dots'] + ['vis'] * 3, pick, s=ts)
    ax.text(tx + 1.1, mid - 13, f'{nv}\nvisible', ha='center', fontsize=8.2)

    ex, ew = 34.6, 8.8
    box(ax, ex, mid - 10, ew, 20, '#f3f3f3', INK)
    ax.text(ex + ew / 2, mid, f'Patch embed\nConv{p}×{p} s{p}\n{3 * p * p} → {D}\n\n+ 2-D sin-cos\npos. embed\n'
                              f'({gh}×{gw}, fixed)\n\nprepend\n[CLS]', ha='center', va='center', fontsize=7.3)
    arrow(ax, (tx + ts + .2, mid), (ex - .3, mid))

    cx = 45.8
    token_column(ax, cx, col_top, ['cls', 'enc', 'enc', 'dots', 'enc', 'enc', 'enc'], s=ts)
    arrow(ax, (ex + ew + .2, mid), (cx - .3, mid))
    EX, EW = 50.4, 14
    box(ax, EX, mid - 13, EW, 26, ENC, ENC_D, lw=1.8, r=1)
    ax.text(EX + EW / 2, mid, f'Encoder\nViT-S/16\n\n{cfg["encoder_depth"]} × Transformer\nblock\nD = {D}\n'
                              f'{cfg["encoder_num_heads"]} heads\nMLP {4 * D}\n\n+ LayerNorm',
            ha='center', va='center', fontsize=9.2)
    ax.text(EX + EW / 2, mid - 15.6, f'sees only {nv + 1} of {N + 1} tokens', ha='center', fontsize=8, color=ENC_D)
    arrow(ax, (cx + ts + .2, mid), (EX - .2, mid))

    lx = 66.9
    token_column(ax, lx, col_top, ['cls', 'enc', 'enc', 'dots', 'enc', 'enc', 'enc'], s=ts)
    arrow(ax, (EX + EW + .2, mid), (lx - .3, mid))
    ax.text(lx + 1.1, mid - 13, f'latent\n{nv + 1}×{D}', ha='center', fontsize=8.2)

    dx, dw = 71.6, 9.2
    box(ax, dx, mid - 10, dw, 20, '#f3f3f3', INK)
    ax.text(dx + dw / 2, mid, f'Linear {D}→{Dd}\n\nappend {N - nv}\nshared [M]\n\nunshuffle to\ngrid order\n\n'
                              f'+ sin-cos\npos. embed', ha='center', va='center', fontsize=7.3)
    arrow(ax, (lx + ts + .2, mid), (dx - .3, mid))

    fx = 83.3
    token_column(ax, fx, mid + (9 * 1.75 + 8 * .42) / 2,
                 ['cls', 'mask', 'enc', 'mask', 'mask', 'dots', 'enc', 'mask', 'mask'], s=1.75, gap=.42)
    arrow(ax, (dx + dw + .2, mid), (fx - .3, mid))
    ax.text(fx + .9, mid - 13, f'full set\n{N + 1}×{Dd}', ha='center', fontsize=8.2)

    DX, DW = 87.6, 11.6
    box(ax, DX, mid - 10, DW, 20, DEC, DEC_D, lw=1.8, r=1)
    ax.text(DX + DW / 2, mid, f'Decoder\n(light)\n\n{cfg["decoder_depth"]} × Transformer\nblock\nD = {Dd}\n'
                              f'{cfg["decoder_num_heads"]} heads\nMLP {4 * Dd}', ha='center', va='center', fontsize=9)
    arrow(ax, (fx + 2.1, mid), (DX - .2, mid))

    hx, hw = 101.6, 6.8
    box(ax, hx, mid - 7, hw, 14, '#f3f3f3', INK)
    ax.text(hx + hw / 2, mid, f'LN\n\nLinear\n{Dd}→{3 * p * p}\n\ndrop\n[CLS]', ha='center', va='center', fontsize=7.3)
    arrow(ax, (DX + DW + .2, mid), (hx - .2, mid))

    rx = 112
    if recon is not None:
        image(ax, recon, rx, yt, IH, sw=IW, grid=(gh, gw))
    else:
        image(ax, masked, rx, yt, IH, sw=IW, grid=(gh, gw))
        ax.add_patch(Rectangle((rx, yt), IW, IH, fc='white', alpha=.55, ec='none', zorder=4))
        ax.text(rx + IW / 2, yt + IH / 2, 'prediction fills the\ngrey patches\n(ViT-S not trained yet)',
                ha='center', va='center', fontsize=8.4, color=DEC_D, zorder=5, weight='bold',
                bbox=dict(fc='white', ec=DEC_D, lw=.8, boxstyle='round,pad=0.4'))
    ax.text(rx + IW / 2, yt + IH + 1.2, 'unpatchify → reconstruction', ha='center', fontsize=8.4)
    arrow(ax, (hx + hw + .2, mid), (rx - .3, yt + IH / 2), rad=.2)
    image(ax, img, rx, yb, IH, sw=IW, grid=(gh, gw))
    ax.text(rx + IW / 2, yb - 2, 'target (= input)', ha='center', fontsize=8.4)

    lbx = 139.8
    box(ax, lbx, mid - 7, 28.4, 14, '#fff6d6', '#b08a00')
    ax.text(lbx + 14.2, mid, 'Loss = MSE on\nmasked patches only\n\ntarget = per-patch\nnormalised pixels\n'
                             r'$(x-\mu_{patch})\,/\,\sqrt{\sigma^2_{patch}+10^{-6}}$',
            ha='center', va='center', fontsize=8.4)
    arrow(ax, (rx + IW + .3, yt + IH / 2), (lbx - .3, mid + 3))
    arrow(ax, (rx + IW + .3, yb + IH / 2), (lbx - .3, mid - 3))

    lgy = 39.5
    for lgx, fc, name in [(3, CLS, '[CLS] token'), (16, '#ffffff', 'visible patch (pixels)'), (37, ENC, 'encoded token'),
                          (52, MSK, 'shared learnable mask token [M]'), (78, DEC, 'decoder (pre-training only)'),
                          (104, BEV, 'BEVFormer (downstream)')]:
        ax.add_patch(Rectangle((lgx, lgy), 1.8, 1.8, fc=fc, ec=INK, lw=.7))
        ax.text(lgx + 2.6, lgy + .9, name, va='center', fontsize=8.2)
    ax.plot([2, 168], [35.5, 35.5], color='#cccccc', lw=1)

    # ---------------- (b) block ----------------
    ax.text(3, 32, '(b) Transformer block (pre-LN)', fontsize=11.5, weight='bold')
    transformer_block(ax, 15, 4, f'× {cfg["encoder_depth"]} (enc)\n× {cfg["decoder_depth"]} (dec)')
    ax.text(19.5, 0.6, 'nn.TransformerEncoderLayer · norm_first=True\ndropout 0 · LN eps 1e-6 · same in enc & dec',
            ha='center', fontsize=7.6, color='#555', va='top')

    # ---------------- (c) downstream ----------------
    ax.text(37, 32, '(c) Fine-tuning: MAE encoder as the BEVFormer image backbone', fontsize=11.5, weight='bold')
    by, bh = 17.5, 10
    box(ax, 37, by, 10.5, bh, '#eeeeee', INK, f'6 cameras\n× queue 3\n{H}×{W}\nfull image', fs=8)
    box(ax, 50.5, by - 1, 14, bh + 2, ENC, ENC_D,
        f'ViT-S encoder\n(from MAE, all\n{N} tokens, no mask)\nshared by 6 cams', fs=8, lw=1.8)
    box(ax, 67.5, by, 11.5, bh, '#f3f3f3', INK, f'drop [CLS]\nreshape {gh}×{gw}\n1×1 conv\n{D} → 256', fs=8)
    box(ax, 82, by - 1, 14, bh + 2, BEV, BEV_D,
        'BEVFormer enc ×3\nTSA (prev BEV)\nSCA (deformable,\n6-cam projection)', fs=8, lw=1.5)
    box(ax, 99, by, 9, bh, BEV, BEV_D, 'Center\nHead\n10 cls\n+ velocity', fs=8)
    for a, b in ((47.5, 50.5), (64.5, 67.5), (79, 82), (96, 99)):
        arrow(ax, (a + .2, by + bh / 2), (b - .2, by + bh / 2))
    ax.text(73.25, by + bh + 1.3, f'[B,6,256,{gh},{gw}]  (stride 16 = R50 layer3)', ha='center', fontsize=7.4, color='#555')
    ax.text(89, by - 3, 'BEV 128×128, 0.8 m/cell (±51.2 m)', ha='center', fontsize=7.4, color='#555')
    box(ax, 50.5, by - 13.5, 14, 6.5, '#fdf1e4', '#e0b88f', 'Decoder + [M]\ndiscarded', fs=8.2, lw=1)
    ax.plot([51, 64], [by - 13, by - 7.5], color='#c33', lw=1, alpha=.45)
    ax.plot([51, 64], [by - 7.5, by - 13], color='#c33', lw=1, alpha=.45)
    ax.text(67.5, by - 7.5, 'Bevformer/vit_backbone.py · MAEViTBackbone\n'
                            'train_bev_st.py --backbone mae_vit --backbone-ckpt best.pt\n'
                            'backbone lr = 0.1 × head lr · 12 ep · eval: mAP / NDS',
            fontsize=7.6, color='#555', va='top')
    ax.text(37, 1.0, 'Comparison arms, identical recipe:  R50-ImageNet (running)  ·  ViT-S random init  ·  ViT-S MAE (this)',
            fontsize=8, color=INK, va='top')

    # ---------------- (d) config ----------------
    ax.text(112, 32, '(d) Configuration', fontsize=11.5, weight='bold')
    rows = [('', 'ViT-S (this)', 'v5 (old, 224²)'),
            ('input H×W', f'{H}×{W}', f'{v5.image_size[0]}×{v5.image_size[1]}'),
            ('patch / grid', f'{p} / {gh}×{gw} = {N}', f'{v5.patch_size} / {v5.grid_hw[0]}×{v5.grid_hw[1]} = {v5.num_patches}'),
            ('enc D / depth / heads', f'{D} / {cfg["encoder_depth"]} / {cfg["encoder_num_heads"]}', '192 / 6 / 3'),
            ('dec D / depth / heads', f'{Dd} / {cfg["decoder_depth"]} / {cfg["decoder_num_heads"]}', '128 / 2 / 4'),
            ('mask · norm_pix', f'{cfg["mask_ratio"]:.0%} · {cfg["norm_pix_loss"]}', '75% · True'),
            ('params enc / total', f'{n_enc / 1e6:.1f} M / {n_all / 1e6:.1f} M', f'{v5_enc / 1e6:.2f} M / {v5_all / 1e6:.2f} M'),
            ('optimizer', f'AdamW, bs {tr["batch_size"]}', 'AdamW, bs 256'),
            ('lr', f'{tr["lr"]:g} (to be scanned)', '2e-3 (scanned)'),
            ('schedule', f'{tr["epochs"]} ep, warmup {tr["warmup_epochs"]:g}, cosine', '50 ep, warmup 5'),
            ('reg. / precision', f'wd {tr["weight_decay"]:g}, clip {tr["grad_clip"]:g}, {tr["amp"]}', 'same')]
    cxs, ty = (112, 133.5, 154), 28
    for i, r in enumerate(rows):
        if i:
            ax.plot([112, 168], [ty + 1.45, ty + 1.45], color='#dddddd', lw=.7)
        for j, c in enumerate(r):
            ax.text(cxs[j], ty, c, fontsize=8.1, va='center', weight='bold' if i == 0 or j == 0 else 'normal',
                    color=(ENC_D if j == 1 and i else '#888888' if j == 2 and i else INK))
        ty -= 2.85

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(out.with_suffix('.' + ext), dpi=220 if ext == 'png' else None)
    print('wrote', *[str(out.with_suffix('.' + e)) for e in ('png', 'pdf', 'svg')])


if __name__ == '__main__':
    main()
