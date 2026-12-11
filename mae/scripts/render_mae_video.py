"""MAE reconstruction video on nuScenes val scenes (never seen in pre-training).

Rows: input / 75 % random mask / reconstruction; columns: front-left, front, front-right.
Keyframes (2 Hz); every frame gets a fresh random mask. The reconstruction pastes visible
patches back and, because the model predicts per-patch *normalised* pixels (norm_pix),
de-normalises masked patches with their true mean/std (same as the training recon plots).

  python -m scripts.render_mae_video \
      --ckpt runs/trainval_vits_mae/best.pt --scene scene-0103 scene-1073
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from nuscenes.nuscenes import NuScenes
from PIL import Image

from src.models.mae import SmallMAE

CAMS = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT']
BG = (24, 24, 28)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(img, text, org, scale=0.55, color=(235, 235, 235)):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, 1, cv2.LINE_AA)


def load(ckpt, device):
    state = torch.load(ckpt, map_location='cpu', weights_only=False)
    cfg = state['metadata']['identity']['config']['model']
    model = SmallMAE(**cfg)
    model.load_state_dict(state['model'])
    return model.eval().to(device)


@torch.no_grad()
def reconstruct(model, imgs, gen):
    """imgs [B,3,H,W] in [0,1] → (masked, recon) uint8 RGB [B,H,W,3]"""
    _, pred, mask = model(imgs, generator=gen)
    target = model.patchify(imgs).float()
    pred = pred.float()
    if model.norm_pix_loss:
        pred = pred * (target.var(-1, keepdim=True, unbiased=True) + 1e-6).sqrt() \
            + target.mean(-1, keepdim=True)
    m = mask.bool()[..., None]
    gray = torch.full_like(target, 0.45)
    to = lambda p: (model.unpatchify(p).clamp(0, 1).permute(0, 2, 3, 1) * 255).byte().cpu().numpy()
    return to(torch.where(m, gray, target)), to(torch.where(m, pred, target))


def scene_tokens(nusc, name):
    s = next(s for s in nusc.scene if s['name'] == name)
    toks, t = [], s['first_sample_token']
    while t:
        toks.append(t)
        t = nusc.get('sample', t)['next']
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/trainval_vits_mae/best.pt')
    ap.add_argument('--scene', nargs='+', required=True)
    ap.add_argument('--data-root', default='~/data/nuscenes')
    ap.add_argument('--fps', type=float, default=3)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--out-dir', default='docs/demo')
    ap.add_argument('--gif-width', type=int, default=0)
    a = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load(a.ckpt, device)
    h, w = model.image_size
    nusc = NuScenes('v1.0-trainval', os.path.expanduser(a.data_root), verbose=False)
    gen = torch.Generator(device=device).manual_seed(0)
    os.makedirs(a.out_dir, exist_ok=True)
    for name in a.scene:
        desc = next(s for s in nusc.scene if s['name'] == name)['description']
        frames = []
        toks = scene_tokens(nusc, name)
        for i, tok in enumerate(toks):
            smp = nusc.get('sample', tok)
            ims = [np.asarray(Image.open(os.path.join(nusc.dataroot, nusc.get(
                'sample_data', smp['data'][c])['filename'])).convert('RGB').resize(
                (w, h), Image.Resampling.BICUBIC)) for c in CAMS]
            x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).float().div(255).to(device)
            masked, recon = reconstruct(model, x, gen)
            rows = []
            for label, row in (('input', np.stack(ims)), ('75% masked (encoder sees only these)', masked),
                               ('MAE reconstruction', recon)):
                r = cv2.cvtColor(np.hstack(list(row)), cv2.COLOR_RGB2BGR)
                if a.scale != 1:
                    r = cv2.resize(r, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_CUBIC)
                put(r, label, (10, 24), 0.6)
                rows.append(r)
            body = np.vstack(rows)
            head = np.full((44 + (-(44 + body.shape[0])) % 16, body.shape[1], 3), BG, np.uint8)
            put(head, f'ViT-S/16 MAE pre-trained on nuScenes  |  val {name} (unseen): '
                      f'{desc[:48]}', (12, 29), 0.6)
            put(head, f'{i + 1:02d}/{len(toks)}', (body.shape[1] - 80, 29), 0.6, (180, 180, 180))
            frames.append(np.vstack([head, body]))
        out = os.path.join(a.out_dir, f'mae_recon_{name}.mp4')
        with imageio.get_writer(out, fps=a.fps, codec='libx264', quality=8,
                                macro_block_size=16, pixelformat='yuv420p') as wr:
            for f in frames:
                wr.append_data(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cv2.imwrite(os.path.join(a.out_dir, f'mae_recon_{name}.jpg'), frames[len(frames) // 2])
        print('wrote', out, flush=True)
        if a.gif_width:
            ims = []
            for f in frames:
                hh = int(f.shape[0] * a.gif_width / f.shape[1])
                ims.append(Image.fromarray(cv2.cvtColor(cv2.resize(
                    f, (a.gif_width, hh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                ).quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
            g = os.path.splitext(out)[0] + '.gif'
            ims[0].save(g, save_all=True, append_images=ims[1:], duration=int(1000 / a.fps),
                        loop=0, optimize=True)
            print('wrote', g, f'{os.path.getsize(g) / 1e6:.1f} MB', flush=True)


if __name__ == '__main__':
    main()
