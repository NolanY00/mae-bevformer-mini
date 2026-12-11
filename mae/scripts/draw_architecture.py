"""Draw the MAEpre SmallMAE architecture figure (MAE-paper style).

Uses a real nuScenes val CAM_FRONT frame, a real random mask, and the real
reconstruction of the trained checkpoint, so the figure shows what the model
actually does. Runs on CPU.

  CUDA_VISIBLE_DEVICES="" python -m scripts.draw_architecture
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import numpy as np
import torch
from PIL import Image

from src.models.mae import SmallMAE

ENC, ENC_D = '#cfe0f5', '#3a6ea5'      # encoder: blue
DEC, DEC_D = '#fbe0c3', '#c7701e'      # decoder: orange
MSK = '#bdbdbd'                         # mask token: grey
CLS = '#b9dfb0'                         # [CLS]: green
INK = '#222222'


def load(ckpt, image):
    state = torch.load(ckpt, map_location='cpu', weights_only=False)
    cfg = json.loads((Path(ckpt).parent / 'config.json').read_text())['config']['model']
    model = SmallMAE(**cfg).eval()
    model.load_state_dict(state['model'] if 'model' in state else state)
    h, w = model.image_size
    raw = Image.open(image).convert('RGB')
    x = torch.from_numpy(np.asarray(raw.resize((w, h), Image.Resampling.BICUBIC),
                                    dtype=np.float32) / 255.).permute(2, 0, 1)[None]
    with torch.no_grad():
        _, pred, mask = model(x, generator=torch.Generator().manual_seed(3))
    target = model.patchify(x)
    if model.norm_pix_loss:
        pred = pred * (target.var(-1, keepdim=True, unbiased=True) + 1e-6).sqrt() + target.mean(-1, keepdim=True)
    m = mask[0].bool()
    gray = torch.tensor([.74, .74, .74]).repeat(model.patch_size ** 2)
    masked = torch.where(m[:, None], gray, target[0])
    comp = torch.where(m[:, None], pred[0], target[0])
    to_img = lambda p: model.unpatchify(p[None])[0].permute(1, 2, 0).clamp(0, 1).numpy()
    patches = [target[0, i].reshape(model.patch_size, model.patch_size, 3).numpy() for i in range(len(m))]
    return model, cfg, np.asarray(raw), to_img(target[0]), to_img(masked), to_img(comp), m.numpy(), patches


def box(ax, x, y, w, h, fc, ec, text=None, fs=9, r=0.6, lw=1.2, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                                fc=fc, ec=ec, lw=lw, **kw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=INK)


def arrow(ax, a, b, color=INK, lw=1.3, ls='-', rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=11, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f'arc3,rad={rad}'))


def image(ax, img, x, y, s, grid=None, sw=None):
    sw = sw or s
    ax.imshow(img, extent=(x, x + sw, y, y + s), zorder=2, interpolation='lanczos')
    ax.add_patch(Rectangle((x, y), sw, s, fill=False, ec=INK, lw=0.8, zorder=3))
    if grid:
        gh, gw = grid
        for i in range(1, gw):
            ax.plot([x + sw * i / gw] * 2, [y, y + s], color='white', lw=0.35, zorder=3)
        for j in range(1, gh):
            ax.plot([x, x + sw], [y + s * j / gh] * 2, color='white', lw=0.35, zorder=3)


def token_column(ax, x, ytop, kinds, patches=None, s=2.3, gap=0.45):
    """Vertical stack of token squares. kinds: 'cls' | 'vis' | 'enc' | 'mask' | 'dec' | 'dots'."""
    y = ytop
    pi = iter(patches or [])
    for k in kinds:
        if k == 'dots':
            ax.text(x + s / 2, y - s / 2 + .3, '⋮', ha='center', va='center', fontsize=11, color=INK)
        elif k == 'vis' and patches:
            ax.imshow(next(pi), extent=(x, x + s, y - s, y), zorder=2, interpolation='nearest')
            ax.add_patch(Rectangle((x, y - s), s, s, fill=False, ec=INK, lw=0.7, zorder=3))
        else:
            fc = {'cls': CLS, 'enc': ENC, 'mask': MSK, 'dec': DEC, 'vis': '#eeeeee'}[k]
            ax.add_patch(Rectangle((x, y - s), s, s, fc=fc, ec=INK, lw=0.7, zorder=3))
        y -= s + gap
    return y


def transformer_block(ax, x, y, label='× 6 (enc)\n× 2 (dec)'):
    """Pre-LN block, bottom-to-top, as in nn.TransformerEncoderLayer(norm_first=True)."""
    w = 11; cx = x + w / 2
    box(ax, x - 1.4, y + .5, w + 3.6, 19.3, 'none', '#888888', lw=.9, ls='--')
    box(ax, x, y + 2, w, 2, '#eeeeee', INK, 'LayerNorm', fs=7.8, r=.35, lw=.8)
    box(ax, x, y + 5.2, w, 3, '#e8def5', INK, 'Multi-Head\nSelf-Attention', fs=7.8, r=.35, lw=.8)
    box(ax, x, y + 11.2, w, 2, '#eeeeee', INK, 'LayerNorm', fs=7.8, r=.35, lw=.8)
    box(ax, x, y + 14.4, w, 2, '#def0dc', INK, 'MLP (×4, GELU)', fs=7.8, r=.35, lw=.8)
    for py in (y + 9.6, y + 17.8):
        ax.text(cx, py, '⊕', ha='center', va='center', fontsize=13)
    for a, b in ((0, 2), (4, 5.2), (8.2, 9.0), (10.2, 11.2), (13.2, 14.4), (16.4, 17.2), (18.4, 21)):
        arrow(ax, (cx, y + a), (cx, y + b), lw=.9)
    for src, dst in ((1, 9.6), (10.6, 17.8)):
        ax.plot([cx, x + w + 1, x + w + 1], [y + src, y + src, y + dst], color='#666666', lw=.8)
        arrow(ax, (x + w + 1, y + dst), (cx + .75, y + dst), color='#666666', lw=.8)
    ax.text(x - 2.2, y + 10, label, ha='right', va='center', fontsize=8.2, color='#555')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/trainval_mae_v5/best.pt')
    ap.add_argument('--image', default=str(Path.home() / 'data/nuscenes/samples/CAM_FRONT/'
                                           'n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151481612404.jpg'))
    ap.add_argument('--out', default='docs/mae_architecture')
    args = ap.parse_args()

    model, cfg, raw, img, masked, recon, m, patches = load(args.ckpt, args.image)
    (H, W), p, (gh, gw) = model.image_size, model.patch_size, model.grid_hw
    N, n_vis = gh * gw, int((~m).sum())
    D, Dd = cfg['encoder_embed_dim'], cfg['decoder_embed_dim']
    n_enc = sum(t.numel() for n_, t in model.named_parameters() if not n_.startswith('decoder') and n_ != 'mask_token')
    n_all = sum(t.numel() for t in model.parameters())

    plt.rcParams.update({'font.family': ['DejaVu Sans', 'Noto Sans CJK SC'], 'mathtext.fontset': 'dejavusans'})
    fig = plt.figure(figsize=(17, 10.6))
    ax = fig.add_axes((0, 0, 1, 1)); ax.set_xlim(0, 170); ax.set_ylim(-4, 102); ax.axis('off')

    # ---------------- title ----------------
    ax.text(3, 98.6, 'MAEpre · SmallMAE (masked autoencoder) — pre-training architecture', fontsize=15, weight='bold')
    ax.text(3, 95.6, f'current trained model: runs/trainval_mae_v5  ·  nuScenes trainval 6-cam keyframes  ·  '
                     f'{n_all / 1e6:.2f} M params (encoder {n_enc / 1e6:.2f} M)  ·  example = val scene-0100 CAM_FRONT, '
                     f'real mask & real reconstruction', fontsize=9.5, color='#555555')

    # ---------------- (a) main pipeline ----------------
    ax.text(3, 91, '(a) Pre-training forward pass', fontsize=11.5, weight='bold')
    Y, S = 50, 19                                         # image row: bottom y, side
    mid = Y + S / 2
    rh = S * raw.shape[0] / raw.shape[1]
    image(ax, raw, 2, 75.5, rh, sw=S)
    ax.text(S + 3.5, 75.5 + rh / 2, 'nuScenes CAM_FRONT\n1600×900 (16:9)', va='center', fontsize=8.4)
    arrow(ax, (2 + S / 2, 75.2), (2 + S / 2, Y + S + .4))
    ax.text(2 + S / 2 + 1, 72.3, f'resize → {H}×{W}', fontsize=7.8, color='#a33', va='center')
    image(ax, img, 2, Y, S)
    ax.text(2 + S / 2, Y - 2.6, f'input {H}×{W}\n(squashed 16:9 → 1:1)', ha='center', fontsize=8.2)

    x0 = 25
    image(ax, masked, x0, Y, S, grid=(gh, gw))
    arrow(ax, (2 + S + .4, mid), (x0 - .4, mid))
    ax.text(x0 + S / 2, Y + S + 1.4, f'patchify {p}×{p} → {gh}×{gw} = {N}\nrandom mask {cfg["mask_ratio"]:.0%}',
            ha='center', fontsize=8.4)
    ax.text(x0 + S / 2, Y - 2.6, f'visible {n_vis} · masked {N - n_vis}\n(new random mask every step)',
            ha='center', fontsize=8.2, color='#555')

    vis_idx = np.flatnonzero(~m)
    pick = [patches[i] for i in vis_idx[np.linspace(0, len(vis_idx) - 1, 6).astype(int)]]
    tx, ts = 47.5, 2.2
    arrow(ax, (x0 + S + .4, mid), (tx - .4, mid))
    token_column(ax, tx, Y + S + .2, ['vis'] * 3 + ['dots'] + ['vis'] * 3, pick, s=ts, gap=.45)
    ax.text(tx + 1.1, Y - 2.6, f'{n_vis}\nvisible', ha='center', fontsize=8.2)

    ex, ew = 51.8, 8.6
    box(ax, ex, Y, ew, S, '#f3f3f3', INK)
    ax.text(ex + ew / 2, mid, f'Patch embed\nConv{p}×{p} s{p}\n{3 * p * p} → {D}\n\n+ 2-D sin-cos\npos. embed\n(fixed)\n\n'
                               f'prepend\n[CLS]', ha='center', va='center', fontsize=7.3)
    arrow(ax, (tx + ts + .3, mid), (ex - .3, mid))

    cx = 62.5
    token_column(ax, cx, Y + S + .2, ['cls', 'enc', 'enc', 'dots', 'enc', 'enc', 'enc'], s=ts)
    arrow(ax, (ex + ew + .2, mid), (cx - .3, mid))
    EX, EW = 67, 13
    box(ax, EX, Y - 3, EW, S + 6, ENC, ENC_D, lw=1.8, r=1)
    ax.text(EX + EW / 2, mid, f'Encoder\n\n{cfg["encoder_depth"]} × Transformer\nblock\nD = {D}\n'
                               f'{cfg["encoder_num_heads"]} heads\nMLP {4 * D}\n\n+ LayerNorm',
            ha='center', va='center', fontsize=9.2)
    ax.text(EX + EW / 2, Y - 6.6, f'sees only {n_vis + 1} tokens (≈¼ cost)', ha='center', fontsize=8, color=ENC_D)
    arrow(ax, (cx + ts + .2, mid), (EX - .2, mid))

    lx = 83.3
    token_column(ax, lx, Y + S + .2, ['cls', 'enc', 'enc', 'dots', 'enc', 'enc', 'enc'], s=ts)
    arrow(ax, (EX + EW + .2, mid), (lx - .3, mid))
    ax.text(lx + 1.1, Y - 2.6, f'latent\n{n_vis + 1}×{D}', ha='center', fontsize=8.2)

    dx, dw = 87.8, 9
    box(ax, dx, Y, dw, S, '#f3f3f3', INK)
    ax.text(dx + dw / 2, mid, f'Linear {D}→{Dd}\n\nappend {N - n_vis}\nshared [M]\n\nunshuffle to\ngrid order\n\n'
                               f'+ sin-cos\npos. embed', ha='center', va='center', fontsize=7.3)
    arrow(ax, (lx + ts + .2, mid), (dx - .3, mid))

    fx = 99.3
    token_column(ax, fx, Y + S + .2, ['cls', 'mask', 'enc', 'mask', 'mask', 'dots', 'enc', 'mask', 'mask'], s=1.75, gap=.42)
    arrow(ax, (dx + dw + .2, mid), (fx - .3, mid))
    ax.text(fx + .9, Y - 2.6, f'full set\n{N + 1}×{Dd}', ha='center', fontsize=8.2)

    DX, DW = 103.6, 11
    box(ax, DX, Y, DW, S, DEC, DEC_D, lw=1.8, r=1)
    ax.text(DX + DW / 2, mid, f'Decoder\n(light)\n\n{cfg["decoder_depth"]} × Transformer\nblock\nD = {Dd}\n'
                               f'{cfg["decoder_num_heads"]} heads\nMLP {4 * Dd}', ha='center', va='center', fontsize=9)
    arrow(ax, (fx + 2.1, mid), (DX - .2, mid))

    hx, hw = 117, 6.6
    box(ax, hx, Y + 3, hw, S - 6, '#f3f3f3', INK)
    ax.text(hx + hw / 2, mid, f'LN\n\nLinear\n{Dd}→{3 * p * p}\n\ndrop\n[CLS]', ha='center', va='center', fontsize=7.3)
    arrow(ax, (DX + DW + .2, mid), (hx - .2, mid))

    rx = 126.5
    image(ax, recon, rx, Y, S, grid=(gh, gw))
    arrow(ax, (hx + hw + .2, mid), (rx - .3, mid))
    ax.text(rx + S / 2, Y + S + 1.4, 'unpatchify → reconstruction\n(masked = prediction)', ha='center', fontsize=8.4)
    tx2 = rx + S + 2
    image(ax, img, tx2, Y, S, grid=(gh, gw))
    ax.text(tx2 + S / 2, Y + S + 1.4, 'target\n(= input)', ha='center', fontsize=8.4)
    ax.text(rx + S + 1, mid, 'vs', ha='center', va='center', fontsize=9, color='#555')

    box(ax, rx, Y - 12.5, 2 * S + 2, 8.6, '#fff6d6', '#b08a00')
    ax.text(rx + S + 1, Y - 8.2,
            'Loss = MSE on masked patches only\n'
            'target = per-patch normalised pixels (norm_pix_loss)\n'
            r'$(x-\mu_{patch})\,/\,\sqrt{\sigma^2_{patch}+10^{-6}}$',
            ha='center', va='center', fontsize=8.4)
    arrow(ax, (rx + S + 1, Y - .4), (rx + S + 1, Y - 3.7))

    lgy = 39.5
    for lgx, fc, name in [(3, CLS, '[CLS] token'), (16, '#ffffff', 'visible patch (pixels)'), (37, ENC, 'encoded token'),
                          (52, MSK, 'shared learnable mask token [M]'), (78, DEC, 'decoder')]:
        ax.add_patch(Rectangle((lgx, lgy), 1.8, 1.8, fc=fc, ec=INK, lw=.7))
        ax.text(lgx + 2.6, lgy + .9, name, va='center', fontsize=8.2)

    ax.plot([2, 168], [35.5, 35.5], color='#cccccc', lw=1)

    # ---------------- (b) transformer block ----------------
    ax.text(3, 32, '(b) Transformer block (pre-LN)', fontsize=11.5, weight='bold')
    transformer_block(ax, 15, 4)
    ax.text(19.5, 0.6, 'nn.TransformerEncoderLayer · norm_first=True\ndropout 0 · LN eps 1e-6 · same in enc & dec',
            ha='center', fontsize=7.6, color='#555', va='top')

    # ---------------- (c) downstream ----------------
    ax.text(38, 32, '(c) After pre-training → BEVFormer backbone', fontsize=11.5, weight='bold')
    by = 19
    box(ax, 38, by, 12, 9, '#eeeeee', INK, '6 cameras\n256×448 each\n(no squash)', fs=8.2)
    box(ax, 54, by - 1, 15, 11, ENC, ENC_D, 'pre-trained\nEncoder\n(kept, no masking)\npos. embed\nregenerated 16×28',
        fs=8.2, lw=1.8)
    box(ax, 73, by, 12.5, 9, '#f3f3f3', INK, 'drop [CLS]\nreshape 16×28\n1×1 conv → 256\n(stride 16)', fs=8)
    box(ax, 89.5, by, 13.5, 9, '#e3f0e0', '#4c8a43', 'BEVFormer\nspatial cross-attn\n+ temporal self-attn\n→ 3-D det head', fs=8)
    for a, b in ((50, 54), (69, 73), (85.5, 89.5)):
        arrow(ax, (a + .2, by + 4.5), (b - .2, by + 4.5))
    box(ax, 54, by - 13, 15, 7, '#fdf1e4', '#e0b88f', 'Decoder + [M]\ndiscarded', fs=8.2, lw=1)
    ax.plot([54.5, 68.5], [by - 12.5, by - 6.5], color='#c33', lw=1, alpha=.45)
    ax.plot([54.5, 68.5], [by - 6.5, by - 12.5], color='#c33', lw=1, alpha=.45)
    ax.text(38, 1.6, 'Bevformer/vit_backbone.py · MAEViTBackbone loads MAEpre best.pt directly;\n'
                     'any H×W (multiple of 16) works because the sin-cos pos. embed is analytic.',
            fontsize=7.8, color='#555', va='top')

    # ---------------- (d) config table ----------------
    ax.text(107, 32, '(d) Configurations', fontsize=11.5, weight='bold')
    vits = json.loads(Path('configs/trainval_vits_256x448.json').read_text())['model']
    vm = SmallMAE(**vits)
    v_enc = sum(t.numel() for n_, t in vm.named_parameters() if not n_.startswith('decoder') and n_ != 'mask_token')
    v_all = sum(t.numel() for t in vm.parameters())
    vh, vw = vm.image_size
    rows = [('', 'v5 (trained)', 'ViT-S (next)'),
            ('input H×W', f'{H}×{W}', f'{vh}×{vw}'),
            ('patch / grid', f'{p} / {gh}×{gw} = {N}', f'{vm.patch_size} / {vm.grid_hw[0]}×{vm.grid_hw[1]} = {vm.num_patches}'),
            ('encoder  D / depth / heads', f'{D} / {cfg["encoder_depth"]} / {cfg["encoder_num_heads"]}',
             f'{vits["encoder_embed_dim"]} / {vits["encoder_depth"]} / {vits["encoder_num_heads"]}'),
            ('decoder  D / depth / heads', f'{Dd} / {cfg["decoder_depth"]} / {cfg["decoder_num_heads"]}',
             f'{vits["decoder_embed_dim"]} / {vits["decoder_depth"]} / {vits["decoder_num_heads"]}'),
            ('mask ratio · norm_pix', f'{cfg["mask_ratio"]:.0%} · {cfg["norm_pix_loss"]}',
             f'{vits["mask_ratio"]:.0%} · {vits["norm_pix_loss"]}'),
            ('params  encoder / total', f'{n_enc / 1e6:.2f} M / {n_all / 1e6:.2f} M', f'{v_enc / 1e6:.1f} M / {v_all / 1e6:.1f} M'),
            ('recipe', 'AdamW lr 2e-3, bs 256', 'lr to be scanned, bs 256'),
            ('', '50 ep, warmup 5, cosine', '50 ep, warmup 5, cosine'),
            ('', 'wd .05, clip 1, bf16', 'wd .05, clip 1, bf16')]
    cxs, ty = (107, 131, 151), 28
    for i, r in enumerate(rows):
        if i in (1,) or (i > 1 and r[0]):
            ax.plot([107, 168], [ty + 1.5, ty + 1.5], color='#dddddd', lw=.7)
        for j, c in enumerate(r):
            ax.text(cxs[j], ty, c, fontsize=8.4, va='center',
                    weight='bold' if i == 0 or j == 0 else 'normal',
                    color=(ENC_D if j == 1 and i else '#7a4a12' if j == 2 and i else INK))
        ty -= 3.0

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(out.with_suffix('.' + ext), dpi=220 if ext == 'png' else None)
    print('wrote', *[str(out.with_suffix('.' + e)) for e in ('png', 'pdf', 'svg')])


if __name__ == '__main__':
    main()
