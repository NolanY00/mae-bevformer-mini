#!/usr/bin/env python3
"""
BEVFormer detection animations (nuScenes val keyframes, 2 Hz).

Layouts:
  surround: ego at the center, 6 cameras placed around the BEV by their real headings (main demo)
  single  : 6 cameras (predicted boxes projected) + BEV (lidar background, GT gray, predictions in color, velocity arrows)
  compare : 3 front cameras + the BEV of all 4 backbones side by side

Predictions come from viz/cache/preds.pkl written by viz/extract_preds.py (the same boxes submitted for evaluation).

Usage (from bevformer/):
  python viz/render_demo.py single  --arm vitb_mae_official --scene scene-0103
  python viz/render_demo.py compare --scene scene-0103
"""
import argparse
import os
import pickle

import cv2
import imageio.v2 as imageio
import numpy as np
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import Box, LidarPointCloud
from pyquaternion import Quaternion

ARM_INFO = {  # 名称, mAP, NDS（eval_last.log）
    'r50_imagenet':      ('R50 / ImageNet supervised', 0.224, 0.311),
    'vits_random':       ('ViT-S / random init',       0.080, 0.177),
    'vits_mae_ours':     ('ViT-S / our nuScenes MAE',  0.143, 0.252),
    'vitb_mae_official': ('ViT-B / official MAE',      0.218, 0.341),
}
COMPARE_ORDER = ['vits_random', 'vits_mae_ours', 'vitb_mae_official', 'r50_imagenet']
CAMS_TOP = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT']
CAMS_BOT = ['CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
CLASS_COLOR = {  # BGR
    'car': (0, 140, 255), 'truck': (0, 215, 255), 'bus': (0, 90, 220),
    'trailer': (60, 180, 200), 'construction_vehicle': (40, 120, 160),
    'pedestrian': (255, 120, 30), 'motorcycle': (200, 60, 230), 'bicycle': (240, 120, 255),
    'traffic_cone': (60, 220, 60), 'barrier': (170, 170, 60),
}
GT_COLOR = (200, 200, 200)
BG = (24, 24, 28)
FONT = cv2.FONT_HERSHEY_SIMPLEX
R = 51.2   # BEV 范围（与训练 pc_range 一致）


def put(img, text, org, scale=0.55, color=(235, 235, 235), thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def to_box(d):
    b = Box(d['translation'], d['size'], Quaternion(d['rotation']), name=d['detection_name'],
            score=d.get('detection_score', 1.0), velocity=(*d.get('velocity', (0, 0)), 0.0))
    return b


def global_to_frame(box, pose, calib=None):
    b = box.copy()
    b.translate(-np.array(pose['translation']))
    b.rotate(Quaternion(pose['rotation']).inverse)
    if calib is not None:
        b.translate(-np.array(calib['translation']))
        b.rotate(Quaternion(calib['rotation']).inverse)
    return b


class Scene:
    def __init__(self, nusc, cache, name):
        self.nusc, self.name = nusc, name
        self.tokens = cache['scenes'][name]
        self.preds = cache['preds']

    def gt(self, tok):
        out = []
        for at in self.nusc.get('sample', tok)['anns']:
            a = self.nusc.get('sample_annotation', at)
            cls = category_to_detection_name(a['category_name'])
            if cls is None or a['num_lidar_pts'] + a['num_radar_pts'] == 0:
                continue
            out.append(dict(translation=a['translation'], size=a['size'],
                            rotation=a['rotation'], detection_name=cls))
        return out

    def pred(self, arm, tok, thr):
        return [d for d in self.preds[arm][tok] if d['detection_score'] >= thr]


# ---------------------------------------------------------------- camera panel
def draw_camera(nusc, sample, cam, boxes, size):
    sd = nusc.get('sample_data', sample['data'][cam])
    img = cv2.imread(os.path.join(nusc.dataroot, sd['filename']))
    H0, W0 = img.shape[:2]
    W, H = size
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    pose = nusc.get('ego_pose', sd['ego_pose_token'])
    calib = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
    K = np.array(calib['camera_intrinsic']) * np.array([[W / W0], [H / H0], [1]])
    # 远的先画，近的盖在上面
    cam_boxes = [global_to_frame(to_box(d), pose, calib) for d in boxes]
    cam_boxes.sort(key=lambda b: -b.center[2])
    for b in cam_boxes:
        c = b.corners()                                      # 3x8，前 4 个点 = 车头面
        if (c[2] < 0.5).any() or b.center[2] > 60:
            continue
        p = K @ c
        p = (p[:2] / p[2]).T
        if (p[:, 0] < -W).all() or (p[:, 0] > 2 * W).all():
            continue
        col = CLASS_COLOR[b.name]
        pts = p.astype(np.int32)
        for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                     (0, 4), (1, 5), (2, 6), (3, 7)]:
            cv2.line(img, tuple(pts[i]), tuple(pts[j]), col, 2 if i < 4 and j < 4 else 1,
                     cv2.LINE_AA)
        cv2.line(img, tuple(pts[0]), tuple(pts[2]), col, 1, cv2.LINE_AA)  # 车头面打叉
        cv2.line(img, tuple(pts[1]), tuple(pts[3]), col, 1, cv2.LINE_AA)
    put(img, cam.replace('CAM_', '').replace('_', ' '), (8, 22), 0.55)
    return img


# ---------------------------------------------------------------- BEV panel
def bev_canvas(nusc, sample, S, lidar=True):
    img = np.full((S, S, 3), BG, np.uint8)
    s = S / (2 * R)
    for r in (10, 20, 30, 40, 50):                                 # 距离环
        cv2.circle(img, (S // 2, S // 2), int(r * s), (52, 52, 58), 1, cv2.LINE_AA)
    sd = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    pose = nusc.get('ego_pose', sd['ego_pose_token'])
    if lidar:
        pc = LidarPointCloud.from_file(os.path.join(nusc.dataroot, sd['filename']))
        calib = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
        pc.rotate(Quaternion(calib['rotation']).rotation_matrix)
        pc.translate(np.array(calib['translation']))
        x, y, z = pc.points[:3]
        m = (np.abs(x) < R) & (np.abs(y) < R) & (z > -1.0) & (z < 3.0)
        u = (S / 2 - y[m] * s).astype(np.int32)
        v = (S / 2 - x[m] * s).astype(np.int32)
        ok = (u >= 0) & (u < S) & (v >= 0) & (v < S)
        img[v[ok], u[ok]] = (135, 135, 145)
    # 自车（约 4.1 x 1.8 m）
    ex, ey = int(2.05 * s), int(0.9 * s)
    cv2.rectangle(img, (S // 2 - ey, S // 2 - ex), (S // 2 + ey, S // 2 + ex), (255, 255, 255), -1)
    cv2.arrowedLine(img, (S // 2, S // 2), (S // 2, S // 2 - int(4 * s)), (255, 255, 255), 1,
                    cv2.LINE_AA, tipLength=0.4)
    return img, pose, s


def bev_poly(b, S, s):
    c = b.bottom_corners()[:2]                                    # 2x4（前两个是车头）
    return np.stack([S / 2 - c[1] * s, S / 2 - c[0] * s], 1).astype(np.int32)


def draw_bev(nusc, sample, gt, pred, S, lidar=True, vel=True, fov=False):
    img, pose, s = bev_canvas(nusc, sample, S, lidar)
    if fov:
        draw_fov(img, nusc, sample, s)
    for d in gt:
        b = global_to_frame(to_box(d), pose)
        cv2.polylines(img, [bev_poly(b, S, s)], True, GT_COLOR, 1, cv2.LINE_AA)
    for d in sorted(pred, key=lambda d: d['detection_score']):
        b = global_to_frame(to_box(d), pose)
        if max(abs(b.center[0]), abs(b.center[1])) > R:
            continue
        col = CLASS_COLOR[b.name]
        poly = bev_poly(b, S, s)
        cv2.polylines(img, [poly], True, col, 2, cv2.LINE_AA)
        cv2.line(img, tuple(poly[0]), tuple(poly[1]), (255, 255, 255), 2, cv2.LINE_AA)  # 车头边
        if vel and b.name not in ('traffic_cone', 'barrier'):
            v = Quaternion(pose['rotation']).inverse.rotate(np.array([*d['velocity'], 0.0]))
            if np.hypot(v[0], v[1]) > 0.5:                          # 画 1 秒位移
                c0 = (int(S / 2 - b.center[1] * s), int(S / 2 - b.center[0] * s))
                c1 = (int(c0[0] - v[1] * s), int(c0[1] - v[0] * s))
                cv2.arrowedLine(img, c0, c1, col, 1, cv2.LINE_AA, tipLength=0.3)
    return img


def legend(img, x, y, compact=False):
    items = list(CLASS_COLOR.items())
    for i, (n, c) in enumerate(items):
        yy = y + i * 18
        cv2.rectangle(img, (x, yy - 9), (x + 12, yy + 1), c, -1)
        put(img, n.replace('_', ' '), (x + 18, yy), 0.42)
    yy = y + len(items) * 18
    cv2.rectangle(img, (x, yy - 9), (x + 12, yy + 1), GT_COLOR, 1)
    put(img, 'ground truth', (x + 18, yy), 0.42)


def pad16(img):
    H, W = img.shape[:2]
    return cv2.copyMakeBorder(img, 0, (-H) % 16, 0, (-W) % 16, cv2.BORDER_CONSTANT, value=BG)


# ---------------------------------------------------------------- layouts
def frame_single(sc, i, arm, thr):
    nusc, tok = sc.nusc, sc.tokens[i]
    sample = nusc.get('sample', tok)
    pred = sc.pred(arm, tok, thr)
    cw, ch = 480, 270
    top = np.hstack([draw_camera(nusc, sample, c, pred, (cw, ch)) for c in CAMS_TOP])
    bot = np.hstack([draw_camera(nusc, sample, c, pred, (cw, ch)) for c in CAMS_BOT])
    S = 2 * ch
    bev = draw_bev(nusc, sample, sc.gt(tok), pred, S)
    legend(bev, S - 175, 22)
    body = np.hstack([np.vstack([top, bot]), bev])
    head = np.full((44, body.shape[1], 3), BG, np.uint8)
    name, mAP, nds = ARM_INFO[arm]
    put(head, f'Mini-BEVFormer  |  backbone: {name}  (val mAP {mAP:.3f} / NDS {nds:.3f})',
        (12, 29), 0.7)
    put(head, f'{sc.name}  frame {i + 1:02d}/{len(sc.tokens)}  score>{thr}',
        (body.shape[1] - 420, 29), 0.6, (180, 180, 180))
    return pad16(np.vstack([head, body]))


def draw_fov(img, nusc, sample, s):
    """BEV 上画 6 路相机的水平视场边界（淡线），把相机和俯视图对应起来"""
    S = img.shape[0]
    for cam in CAMS_TOP + CAMS_BOT:
        sd = nusc.get('sample_data', sample['data'][cam])
        cal = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
        K = np.array(cal['camera_intrinsic'])
        half = np.arctan2(sd['width'] / 2, K[0, 0])
        rot = Quaternion(cal['rotation']).rotation_matrix
        t = np.array(cal['translation'])
        o = (int(S / 2 - t[1] * s), int(S / 2 - t[0] * s))
        for sgn in (-1, 1):
            d = rot @ np.array([sgn * np.tan(half), 0.0, 1.0])     # 相机系 z 前 x 右
            d = d[:2] / np.linalg.norm(d[:2]) * 1.45 * R
            cv2.line(img, o, (int(o[0] - d[1] * s), int(o[1] - d[0] * s)), (70, 70, 78), 1,
                     cv2.LINE_AA)


def frame_surround(sc, i, arm, thr):
    """自车居中的环视版式：相机按真实方位摆在 BEV 四周"""
    nusc, tok = sc.nusc, sc.tokens[i]
    sample = nusc.get('sample', tok)
    pred = sc.pred(arm, tok, thr)
    sw, sh = 512, 288          # 侧面 4 路
    S = 2 * sh                 # BEV 576
    cw, ch = S, S * 9 // 16    # 前/后 576x324
    cam = lambda c, w, h: draw_camera(nusc, sample, c, pred, (w, h))
    bev = draw_bev(nusc, sample, sc.gt(tok), pred, S, fov=True)
    left = np.vstack([cam('CAM_FRONT_LEFT', sw, sh), cam('CAM_BACK_LEFT', sw, sh)])
    right = np.vstack([cam('CAM_FRONT_RIGHT', sw, sh), cam('CAM_BACK_RIGHT', sw, sh)])
    mid = np.hstack([left, bev, right])
    W = mid.shape[1]
    top = np.full((ch, W, 3), BG, np.uint8)
    bot = np.full((ch, W, 3), BG, np.uint8)
    top[:, sw:sw + cw] = cam('CAM_FRONT', cw, ch)
    bot[:, sw:sw + cw] = cam('CAM_BACK', cw, ch)
    name, mAP, nds = ARM_INFO[arm]
    put(top, 'Mini-BEVFormer', (20, 46), 1.0, (255, 255, 255), 2)
    put(top, '3D detection from 6 cameras', (20, 82), 0.65)
    put(top, f'backbone: {name}', (20, 130), 0.62, (180, 220, 255))
    put(top, f'nuScenes val  mAP {mAP:.3f}  NDS {nds:.3f}', (20, 160), 0.62, (180, 220, 255))
    put(top, 'single-scale ViT/R50 -> 128x128 BEV (+-51.2 m)', (20, 205), 0.5, (170, 170, 170))
    put(top, 'temporal queue 3, CenterPoint-style head', (20, 230), 0.5, (170, 170, 170))
    legend(top, sw + cw + 30, 40)
    put(bot, sc.name, (20, 46), 0.7)
    put(bot, f'keyframe {i + 1:02d}/{len(sc.tokens)}  (2 Hz)', (20, 78), 0.55, (180, 180, 180))
    put(bot, f'boxes: score > {thr}', (20, 106), 0.55, (180, 180, 180))
    put(bot, 'BEV: lidar points for reference only', (sw + cw + 20, 46), 0.5, (170, 170, 170))
    put(bot, '(not used by the model)', (sw + cw + 20, 70), 0.5, (170, 170, 170))
    put(bot, 'arrows: predicted velocity (1 s)', (sw + cw + 20, 102), 0.5, (170, 170, 170))
    put(bot, 'white edge: predicted heading', (sw + cw + 20, 126), 0.5, (170, 170, 170))
    return pad16(np.vstack([top, mid, bot]))


def frame_compare(sc, i, thr, arms=COMPARE_ORDER):
    nusc, tok = sc.nusc, sc.tokens[i]
    sample = nusc.get('sample', tok)
    gt = sc.gt(tok)
    S = 480
    cw = S * len(arms) // 3
    cams = np.hstack([draw_camera(nusc, sample, c, [], (cw, cw * 9 // 16)) for c in CAMS_TOP])
    panels = []
    for arm in arms:
        p = draw_bev(nusc, sample, gt, sc.pred(arm, tok, thr), S)
        name, mAP, nds = ARM_INFO[arm]
        t = np.full((52, S, 3), BG, np.uint8)
        put(t, name, (10, 22), 0.6)
        put(t, f'mAP {mAP:.3f}   NDS {nds:.3f}', (10, 44), 0.55, (180, 220, 255))
        panels.append(np.vstack([t, p]))
    bevs = np.hstack(panels)
    for k in range(1, len(arms)):
        cv2.line(bevs, (k * S, 0), (k * S, bevs.shape[0]), (80, 80, 86), 1)
    legend(bevs, len(arms) * S - 175, 76)
    head = np.full((44, bevs.shape[1], 3), BG, np.uint8)
    put(head, 'Same detector, same 12-epoch recipe, different backbone pretraining  '
              '(gray = ground truth)', (12, 29), 0.65)
    put(head, f'{sc.name}  {i + 1:02d}/{len(sc.tokens)}', (bevs.shape[1] - 210, 29), 0.6,
        (180, 180, 180))
    return pad16(np.vstack([head, cams, bevs]))


def write(frames, path, fps, gif_width=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec='libx264', quality=8,
                            macro_block_size=16, pixelformat='yuv420p') as w:
        for f in frames:
            w.append_data(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    print('wrote', path, flush=True)
    if gif_width:
        from PIL import Image
        ims = []
        for f in frames:
            h = int(f.shape[0] * gif_width / f.shape[1])
            ims.append(Image.fromarray(cv2.cvtColor(
                cv2.resize(f, (gif_width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            ).quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        g = os.path.splitext(path)[0] + '.gif'
        ims[0].save(g, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0,
                    optimize=True)
        print('wrote', g, f'{os.path.getsize(g) / 1e6:.1f} MB', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['surround', 'single', 'compare'])
    ap.add_argument('--scene', nargs='+', required=True)
    ap.add_argument('--arm', default='vitb_mae_official', choices=list(ARM_INFO))
    ap.add_argument('--thr', type=float, default=0.3)
    ap.add_argument('--fps', type=float, default=4, help='关键帧 2 Hz，4 fps = 2 倍速')
    ap.add_argument('--frames', type=int, default=0, help='只渲染前 N 帧（调试）')
    ap.add_argument('--gif-width', type=int, default=0)
    ap.add_argument('--cache', default='viz/cache/preds.pkl')
    ap.add_argument('--data-root', default='~/data/nuscenes')
    ap.add_argument('--out-dir', default='demo')
    a = ap.parse_args()
    nusc = NuScenes('v1.0-trainval', os.path.expanduser(a.data_root), verbose=False)
    cache = pickle.load(open(a.cache, 'rb'))
    for name in a.scene:
        sc = Scene(nusc, cache, name)
        n = a.frames or len(sc.tokens)
        if a.mode == 'surround':
            frames = [frame_surround(sc, i, a.arm, a.thr) for i in range(n)]
            out = os.path.join(a.out_dir, f'{name}_{a.arm}_surround.mp4')
        elif a.mode == 'single':
            frames = [frame_single(sc, i, a.arm, a.thr) for i in range(n)]
            out = os.path.join(a.out_dir, f'{name}_{a.arm}.mp4')
        else:
            frames = [frame_compare(sc, i, a.thr) for i in range(n)]
            out = os.path.join(a.out_dir, f'{name}_compare.mp4')
        if a.frames:
            cv2.imwrite(os.path.splitext(out)[0] + '_preview.jpg', frames[min(n - 1, n // 2)])
        write(frames, out, a.fps, a.gif_width or None)


if __name__ == '__main__':
    main()
