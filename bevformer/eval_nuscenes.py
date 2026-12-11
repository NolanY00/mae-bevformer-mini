#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Official nuScenes detection evaluation (mAP / NDS):
heatmap decoding -> 3D boxes in the global frame -> nuscenes-devkit DetectionEval.

Decoding is the inverse of bev_target.encode_targets:
  encode: col_f = (y + R) / v,  row_f = (R - x) / v
  decode: x = R - (row + reg[1]) * v,  y = (col + reg[0]) * v - R,  z = reg[2]
          l, w, h = exp(reg[3:6]),  yaw = atan2(reg[6], reg[7])
  Peaks: 3x3 max-pool keeps local maxima (as in CenterPoint); top-K per frame (official limit 500).

Velocity: with a velocity head, reg[8:10] is ego-frame (vx, vy), rotated to the global frame;
otherwise 0. Attributes: no attribute branch; chosen from predicted speed as in CenterPoint
(> 0.2 m/s -> moving / with_rider), or class defaults as in mmdet3d.

Usage:
    python eval_nuscenes.py --ckpt work_dir/nus_st/best.pth --info data_nuscenes/nuscenes_infos_v1.0-mini.pkl
"""

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

SPLITS = {'v1.0-mini': ('mini_train', 'mini_val'), 'v1.0-trainval': ('train', 'val')}
DEFAULT_ATTR = {'car': 'vehicle.parked', 'truck': 'vehicle.parked',
                'construction_vehicle': 'vehicle.parked', 'bus': 'vehicle.moving',
                'trailer': 'vehicle.parked', 'barrier': '', 'motorcycle': 'cycle.without_rider',
                'bicycle': 'cycle.without_rider', 'pedestrian': 'pedestrian.moving',
                'traffic_cone': ''}


@torch.no_grad()
def decode(heatmap, reg, pc_range, topk=300):
    """heatmap [B,C,H,W] (logits), reg [B,8|10,H,W] → 每帧 ndarray [K, 9|11]:
       x y z l w h yaw score cls [vx vy]"""
    B, C, H, W = heatmap.shape
    if H != W:
        raise ValueError('encode_targets 假设方形 BEV')
    v = 2 * pc_range / H
    heat = heatmap.float().sigmoid()
    heat = heat * (F.max_pool2d(heat, 3, 1, 1) == heat)
    scores, idx = heat.reshape(B, -1).topk(min(topk, C * H * W))
    cls, pos = idx // (H * W), idx % (H * W)
    row, col = (pos // W).float(), (pos % W).float()
    r = reg.float().reshape(B, reg.shape[1], H * W).gather(
        2, pos[:, None, :].expand(-1, reg.shape[1], -1))           # [B,8,K]
    x = pc_range - (row + r[:, 1]) * v
    y = (col + r[:, 0]) * v - pc_range
    lwh = r[:, 3:6].clamp(max=5).exp()                              # 防止未训练模型的溢出
    yaw = torch.atan2(r[:, 6], r[:, 7])
    cols = [x, y, r[:, 2], lwh[:, 0], lwh[:, 1], lwh[:, 2], yaw, scores, cls.float()]
    if reg.shape[1] >= 10:
        cols += [r[:, 8], r[:, 9]]
    out = torch.stack(cols, -1)
    return [o.cpu().numpy() for o in out]


def attribute(name, speed):
    if speed is None:
        return DEFAULT_ATTR[name]
    moving = speed > 0.2
    if name in ('car', 'truck', 'construction_vehicle', 'bus', 'trailer'):
        if moving:
            return 'vehicle.moving'
        return 'vehicle.stopped' if name == 'bus' else 'vehicle.parked'   # 静止公交 = 停站
    if name in ('bicycle', 'motorcycle'):
        return 'cycle.with_rider' if moving else 'cycle.without_rider'
    if name == 'pedestrian':
        return 'pedestrian.moving' if moving else 'pedestrian.standing'
    return ''


def to_nusc_boxes(dets, sample_token, ego2global, classes):
    """参考自车系检测 → nuScenes 提交格式（全局系）"""
    from pyquaternion import Quaternion
    q_ego = Quaternion(matrix=ego2global[:3, :3])
    boxes = []
    for d in dets:
        x, y, z, l, w, h, yaw, score, c = d[:9]
        center = ego2global @ np.array([x, y, z, 1.0])
        q = q_ego * Quaternion(axis=[0, 0, 1], radians=float(yaw))
        name = classes[int(c)]
        if len(d) >= 11:
            v = ego2global[:3, :3] @ np.array([d[9], d[10], 0.0])
            vel, speed = [float(v[0]), float(v[1])], float(np.hypot(d[9], d[10]))
        else:
            vel, speed = [0.0, 0.0], None
        boxes.append(dict(sample_token=sample_token, translation=center[:3].tolist(),
                          size=[float(w), float(l), float(h)], rotation=q.elements.tolist(),
                          velocity=vel, detection_name=name,
                          detection_score=float(score), attribute_name=attribute(name, speed)))
    return boxes


def run_official_eval(results, version, data_root, out_dir, verbose=False):
    """results: {sample_token: [box, ...]}，必须覆盖评估集合的全部 sample"""
    from nuscenes.nuscenes import NuScenes
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'results_nusc.json')
    with open(path, 'w') as f:
        json.dump({'meta': dict(use_camera=True, use_lidar=False, use_radar=False,
                                use_map=False, use_external=False),
                   'results': results}, f)
    nusc = NuScenes(version=version, dataroot=os.path.expanduser(data_root), verbose=False)
    ev = DetectionEval(nusc, config_factory('detection_cvpr_2019'), path,
                       eval_set=SPLITS[version][1], output_dir=out_dir, verbose=verbose)
    summary = ev.main(plot_examples=0, render_curves=False)
    print(f"mAP {summary['mean_ap']:.4f} | NDS {summary['nd_score']:.4f}")
    for name, aps in summary['mean_dist_aps'].items():
        print(f"  {name:22s} AP {aps:.3f}")
    print('  TP errors: ' + ', '.join(f"{k} {v:.3f}" for k, v in summary['tp_errors'].items()))
    return summary


def main():
    from bev_dataset_nuscenes import NuScenesTemporalBEVDataset, nuscenes_collate_fn
    from train_bev_st import build_model, forward_clip
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--info', required=True)
    ap.add_argument('--data-root', default='~/data/nuscenes')
    ap.add_argument('--out', help='默认 = ckpt 所在目录/eval_<ckpt 名>')
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--topk', type=int, default=300)
    a = ap.parse_args()

    ckpt = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    args = SimpleNamespace(**ckpt['args'])
    ds = NuScenesTemporalBEVDataset(a.info, a.data_root, 'val', queue_len=args.queue_len,
                                    frame_stride=args.frame_stride,
                                    img_size=(args.img_w, args.img_h),
                                    pc_range=args.pc_range, augment=False)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                    collate_fn=nuscenes_collate_fn)
    device = torch.device('cuda')
    model = build_model(args, ds.CAN_DIMS).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    results = {}
    with torch.no_grad():
        for batch in tqdm(dl, desc='Eval'):
            out = forward_clip(model, batch, device, args)
            for dets, meta in zip(decode(out['heatmap'], out['reg'], args.pc_range, a.topk),
                                  batch['meta']):
                results[meta['sample_token']] = to_nusc_boxes(
                    dets, meta['sample_token'], meta['ego2global'], ds.classes)
    out_dir = a.out or os.path.join(os.path.dirname(a.ckpt),
                                    'eval_' + os.path.splitext(os.path.basename(a.ckpt))[0])
    run_official_eval(results, ds.version, a.data_root, out_dir)


if __name__ == '__main__':
    main()
