#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nuScenes -> info file (same role as mmdet3d's nuscenes_infos_*.pkl, without mmcv / mmdet3d).

Per keyframe (sample):
  token / timestamp / ego2global   reference = ego frame at the LIDAR_TOP keyframe time
  cams[6]: path, K, ref2cam, width, height
      ref2cam = cam2ego^-1 @ ego2global(camera exposure)^-1 @ ego2global(reference)
      -> compensates ego motion between the 6 cameras' exposure times
  gt_boxes [M,7]     reference ego frame (x, y, z, l, w, h, yaw), z = box center
  gt_names [M]       the 10 nuScenes detection classes
  gt_velocity [M,2]  reference ego frame (vx, vy); nan when unavailable
  num_lidar_pts / num_radar_pts   for valid_flag (boxes with no points are not trained on)
  gt_instance [M]    instance_token (same object across frames)

Splits: official nuscenes.utils.splits (trainval: train/val; mini: mini_train/mini_val).

Usage (requires nuscenes-devkit):
    python nuscenes_infos.py --version v1.0-mini     --out data_nuscenes
    python nuscenes_infos.py --version v1.0-trainval --out data_nuscenes
"""

import argparse
import os
import pickle
import time

import numpy as np

NUSC_CLASSES = ('car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone')
# 官方 BEVFormer / mmdet3d 的相机顺序（cams_embeds 依赖顺序固定）
CAMS = ('CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
        'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')
SPLITS = {'v1.0-mini': ('mini_train', 'mini_val'), 'v1.0-trainval': ('train', 'val')}


def pose_matrix(rec):
    from pyquaternion import Quaternion
    T = np.eye(4)
    T[:3, :3] = Quaternion(rec['rotation']).rotation_matrix
    T[:3, 3] = rec['translation']
    return T


def build_infos(root, version):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes
    from nuscenes.eval.detection.utils import category_to_detection_name
    from pyquaternion import Quaternion

    nusc = NuScenes(version=version, dataroot=root, verbose=False)
    official = create_splits_scenes()
    tr, va = SPLITS[version]
    split_of = {s: 'train' for s in official[tr]} | {s: 'val' for s in official[va]}
    if {s['name'] for s in nusc.scene} != set(split_of):
        raise ValueError('scene 集合与官方划分不一致，检查 metadata 是否完整')

    scenes = []
    for scene in sorted(nusc.scene, key=lambda s: s['name']):
        frames, tok = [], scene['first_sample_token']
        while tok:
            s = nusc.get('sample', tok)
            lidar = nusc.get('sample_data', s['data']['LIDAR_TOP'])
            ego_rec = nusc.get('ego_pose', lidar['ego_pose_token'])
            E_ref = pose_matrix(ego_rec)
            q_ref = Quaternion(ego_rec['rotation'])

            cams = []
            for name in CAMS:
                sd = nusc.get('sample_data', s['data'][name])
                if not sd['is_key_frame']:
                    raise ValueError(f'{name} 不是关键帧: {sd["token"]}')
                cs = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
                C = pose_matrix(cs)
                E_cam = pose_matrix(nusc.get('ego_pose', sd['ego_pose_token']))
                cams.append(dict(
                    name=name, path=sd['filename'], token=sd['token'],
                    K=np.asarray(cs['camera_intrinsic'], dtype=np.float64),
                    ref2cam=np.linalg.inv(C) @ np.linalg.inv(E_cam) @ E_ref,
                    width=sd['width'], height=sd['height'], timestamp=sd['timestamp']))

            boxes, names, vels, n_lidar, n_radar, inst = [], [], [], [], [], []
            for at in s['anns']:
                ann = nusc.get('sample_annotation', at)
                det = category_to_detection_name(ann['category_name'])
                if det is None:
                    continue
                box = nusc.get_box(at)                         # 全局系
                v = nusc.box_velocity(at)                      # 全局系 (3,)，可能为 nan
                box.translate(-E_ref[:3, 3])
                box.rotate(q_ref.inverse)                      # → 参考自车系
                w, l, h = box.wlh
                boxes.append([*box.center, l, w, h, box.orientation.yaw_pitch_roll[0]])
                names.append(det)
                vels.append((E_ref[:3, :3].T @ v)[:2])
                n_lidar.append(ann['num_lidar_pts'])
                n_radar.append(ann['num_radar_pts'])
                inst.append(ann['instance_token'])

            frames.append(dict(
                token=tok, timestamp=s['timestamp'], prev=s['prev'], next=s['next'],
                ego2global=E_ref, cams=cams,
                gt_boxes=np.asarray(boxes, np.float32).reshape(-1, 7),
                gt_names=np.asarray(names, dtype='<U20'),
                gt_velocity=np.asarray(vels, np.float32).reshape(-1, 2),
                num_lidar_pts=np.asarray(n_lidar, np.int64),
                num_radar_pts=np.asarray(n_radar, np.int64),
                gt_instance=np.asarray(inst, dtype='<U32')))
            tok = s['next']

        if len(frames) != scene['nbr_samples']:
            raise ValueError(f'{scene["name"]} 关键帧链不完整')
        scenes.append(dict(name=scene['name'], split=split_of[scene['name']], frames=frames))

    return dict(version=version, classes=NUSC_CLASSES, cams=CAMS, scenes=scenes)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='~/data/nuscenes')
    ap.add_argument('--version', choices=sorted(SPLITS), default='v1.0-mini')
    ap.add_argument('--out', default='data_nuscenes')
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    t0 = time.time()
    info = build_infos(root, a.version)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f'nuscenes_infos_{a.version}.pkl')
    if os.path.exists(path):
        raise FileExistsError(f'{path} 已存在；删除后重建')
    with open(path + '.tmp', 'wb') as f:
        pickle.dump(info, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(path + '.tmp', path)
    for split in ('train', 'val'):
        sc = [s for s in info['scenes'] if s['split'] == split]
        nf = sum(len(s['frames']) for s in sc)
        nb = sum(len(f['gt_boxes']) for s in sc for f in s['frames'])
        print(f'{split}: {len(sc)} scenes, {nf} samples, {nb} boxes')
    print(f'→ {path}  ({time.time() - t0:.0f} s)')
