#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Correctness checks for the nuScenes adapter:
  1. Projection: boxes from the info file projected with lidar2img match the official
     nuscenes-devkit chain (get_sample_data -> camera frame -> K), box by box.
  2. Augmentation: with BEV augmentation on, augmented boxes + augmented lidar2img still
     land on the same pixels.
  3. Temporal alignment: a static object's center mapped through cur2prev matches its
     center in the previous frame.
  4. Oracle: encode GT as a perfect heatmap/regression, decode, and run the official
     DetectionEval. Validates decoding, coordinate transforms, submission format and
     evaluation end to end (mAP should be near the upper bound).
  5. Visualization: draws 3D boxes on the 6 cameras (data_nuscenes/verify_projection.jpg).

Usage:
    python check_nuscenes_adapter.py --info data_nuscenes/nuscenes_infos_v1.0-mini.pkl
"""

import argparse
import os

import cv2
import numpy as np
import torch

from bev_dataset_nuscenes import NuScenesTemporalBEVDataset, IMG_MEAN, IMG_STD


def corners(box):
    x, y, z, l, w, h, yaw = box
    dx = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * l / 2
    dy = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
    dz = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * h / 2
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([x + c * dx - s * dy, y + s * dx + c * dy, z + dz], 1)


def project(M, pts):
    p = (M @ np.c_[pts, np.ones(len(pts))].T).T
    return p[:, :2] / p[:, 2:3], p[:, 2]


def check_projection(ds, nusc, n_frames=20):
    from nuscenes.eval.detection.utils import category_to_detection_name
    from nuscenes.utils.geometry_utils import view_points, BoxVisibility
    errs = []
    frames = [f for frs in ds.scene_frames.values() for f in frs][:n_frames]
    for fr in frames:
        l2i = ds.lidar2img(fr)
        sample = nusc.get('sample', fr['token'])
        det = [category_to_detection_name(nusc.get('sample_annotation', a)['category_name'])
               for a in sample['anns']]
        for v, cam in enumerate(fr['cams']):
            _, boxes, K = nusc.get_sample_data(cam['token'], box_vis_level=BoxVisibility.NONE)
            ref = [b for b, d in zip(boxes, det) if d is not None]     # 与 info 同序
            assert len(ref) == len(fr['gt_boxes'])
            sx, sy = ds.img_w / cam['width'], ds.img_h / cam['height']
            for b, g in zip(ref, fr['gt_boxes']):
                if b.center[2] < 1.0:
                    continue
                uv_dev = view_points(b.center[:, None], np.asarray(K), True)[:2, 0]
                expect = np.array([sx * (uv_dev[0] + 0.5), sy * (uv_dev[1] + 0.5)])
                ours, _ = project(l2i[v], g[None, :3].astype(np.float64))
                errs.append(np.abs(ours[0] - expect).max())
    errs = np.array(errs)
    ok = errs.max() < 0.05     # float32 存储的框中心带来 ~1e-3 px 级误差
    print(f"[1] 投影 vs devkit: {len(errs)} 个框·相机, 最大误差 {errs.max():.4f} px  {'✓' if ok else '✗'}")
    return ok


def check_augmentation(info, root, n=30):
    plain = NuScenesTemporalBEVDataset(info, root, 'train', load_images=False)
    aug = NuScenesTemporalBEVDataset(info, root, 'train', load_images=False, augment=True)
    worst = 0.0
    np.random.seed(0)
    for i in range(0, len(plain), max(1, len(plain) // n)):
        a, b = plain[i], aug[i]
        for v in range(6):
            pa, za = project(a['lidar2img'][-1, v].double().numpy(), a['gt_boxes'][:, :3].double().numpy())
            pb, _ = project(b['lidar2img'][-1, v].double().numpy(), b['gt_boxes'][:, :3].double().numpy())
            m = za > 1.0
            if m.any():
                worst = max(worst, np.abs(pa[m] - pb[m]).max())
        # cur2prev 在增强空间里也要成立：A·c2p·A⁻¹
        assert a['prev_valid'].tolist() == b['prev_valid'].tolist()
    ok = worst < 0.05
    print(f"[2] 增强一致性: 增强前后同一框的投影最大偏差 {worst:.4f} px  {'✓' if ok else '✗'}")
    return ok


def check_temporal(ds):
    comp, raw, ego_motion = [], [], []
    for frs in ds.scene_frames.values():
        for p in range(1, len(frs)):
            prev, cur = frs[p - 1], frs[p]
            c2p = np.linalg.inv(prev['ego2global']) @ cur['ego2global']
            if np.linalg.norm(c2p[:2, 3]) < 1.0:
                continue
            pv = {t: b for t, b, v in zip(prev['gt_instance'], prev['gt_boxes'], prev['gt_velocity'])}
            for t, b, v in zip(cur['gt_instance'], cur['gt_boxes'], cur['gt_velocity']):
                if t in pv and np.all(np.isfinite(v)) and np.linalg.norm(v) < 0.05:
                    c = c2p @ np.r_[b[:3], 1.0]
                    comp.append(np.linalg.norm(c[:2] - pv[t][:2]))
                    raw.append(np.linalg.norm(b[:2] - pv[t][:2]))
                    ego_motion.append(np.linalg.norm(c2p[:2, 3]))
    comp, raw = np.array(comp), np.array(raw)
    ok = len(comp) > 50 and np.median(comp) < 0.1 and np.median(raw) > 1.0
    print(f"[3] 时序对齐（{len(comp)} 个静止目标，自车位移中位 {np.median(ego_motion):.2f} m）: "
          f"补偿后误差中位 {np.median(comp):.3f} m / 不补偿 {np.median(raw):.2f} m  {'✓' if ok else '✗'}")
    return ok


def check_oracle(info, root, out_dir, bev_size=128, pc_range=51.2):
    from bev_target import encode_targets
    from eval_nuscenes import decode, to_nusc_boxes, run_official_eval
    ds = NuScenesTemporalBEVDataset(info, root, 'val', load_images=False, queue_len=1)
    results, n_gt, n_enc = {}, 0, 0
    rng = np.random.default_rng(0)
    for i in range(len(ds)):
        s = ds[i]
        hm, reg, mask = encode_targets(s['gt_boxes'].numpy(), s['gt_labels'].numpy(),
                                       bev_size=bev_size, pc_range=pc_range,
                                       num_classes=len(ds.classes),
                                       gt_velocity=s['gt_velocity'].numpy())
        n_gt += len(s['gt_boxes']); n_enc += int(mask.sum())
        logit = torch.logit(hm.clamp(1e-4, 1 - 1e-4))[None]
        dets = decode(logit, reg[None], pc_range, topk=500)[0]
        # 真值峰值全是同一个分数；devkit 的 TP 误差按置信度插值，分数全相同时会退化成只看第一个框
        # → 给真正的峰值随机打散分数（真实模型的分数天然各不相同）
        hit = dets[:, 7] > 0.5
        dets[hit, 7] = rng.uniform(0.5, 1.0, hit.sum())
        results[s['meta']['sample_token']] = to_nusc_boxes(
            dets, s['meta']['sample_token'], s['meta']['ego2global'], ds.classes)
    print(f"[4] Oracle: {n_gt} 个有效真值框，编码进热力图 {n_enc} 个"
          f"（同一 0.8 m 格子里的框只保留一个）")
    summary = run_official_eval(results, ds.version, root, out_dir)
    # 评估集里没有真值的类别，devkit 记 AP=0（mini_val 没有 barrier/trailer/construction_vehicle）
    present = sorted({ds.classes[int(l)] for i in range(len(ds)) for l in ds[i]['gt_labels']})
    ap = np.mean([summary['mean_dist_aps'][c] for c in present])
    ok = ap > 0.9
    print(f"    Oracle：有真值的 {len(present)} 类平均 AP {ap:.3f}（官方 mAP {summary['mean_ap']:.3f} 含无真值类的 0）"
          f"  {'✓' if ok else '✗'}")
    return ok


def visualize(info, root, path):
    ds = NuScenesTemporalBEVDataset(info, root, 'val', queue_len=1)
    s = ds[10]
    tiles = []
    for v in range(6):
        img = (s['imgs'][0, v].numpy().transpose(1, 2, 0) * IMG_STD + IMG_MEAN)
        img = np.ascontiguousarray((img.clip(0, 1) * 255).astype(np.uint8)[..., ::-1])
        M = s['lidar2img'][0, v].double().numpy()
        for b in s['gt_boxes'].numpy():
            uv, z = project(M, corners(b))
            if (z < 0.5).any():
                continue
            uv = uv.round().astype(int)
            for a, c in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                         (0, 4), (1, 5), (2, 6), (3, 7)]:
                cv2.line(img, tuple(uv[a]), tuple(uv[c]), (0, 255, 0) if a < 4 or c < 4 else (0, 0, 255), 1)
        cv2.putText(img, ds.cam_names[v], (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        tiles.append(img)
    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    cv2.imwrite(path, sheet)
    print(f"[5] 可视化 → {path}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--info', required=True)
    ap.add_argument('--data-root', default='~/data/nuscenes')
    ap.add_argument('--skip-oracle', action='store_true')
    a = ap.parse_args()
    from nuscenes.nuscenes import NuScenes
    out_dir = os.path.join(os.path.dirname(a.info), 'checks')
    os.makedirs(out_dir, exist_ok=True)
    ds = NuScenesTemporalBEVDataset(a.info, a.data_root, 'val', load_images=False)
    nusc = NuScenes(version=ds.version, dataroot=os.path.expanduser(a.data_root), verbose=False)
    results = [check_projection(ds, nusc), check_augmentation(a.info, a.data_root), check_temporal(ds)]
    if not a.skip_oracle:
        results.append(check_oracle(a.info, a.data_root, os.path.join(out_dir, 'oracle')))
    visualize(a.info, a.data_root, os.path.join(out_dir, 'verify_projection.jpg'))
    print('\n全部通过 ✓' if all(results) else '\n存在失败项 ✗')
