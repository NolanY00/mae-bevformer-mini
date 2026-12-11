#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nuScenes temporal BEV dataset. Same output format as bev_dataset_temporal.TemporalBEVDataset,
so MiniBEVFormerST / train_bev_st.py work without changes.

Notes:
  - Frame: ego frame at the LIDAR_TOP keyframe time (x forward, y left, z up, right-handed).
    The model only needs lidar2img / GT / cur2prev in one consistent frame.
  - Keyframes only (2 Hz): frame_stride=1 means 0.5 s between frames, as in official BEVFormer.
  - lidar2img = S @ K @ ref2cam. ref2cam already compensates ego motion between the 6 camera
    exposure times. S rescales to the model input and converts nuScenes' pixel-center K to the
    pixel-edge convention used by grid_sample(align_corners=False): u_edge = sx * (u_center + 0.5).
  - CAN bus: 9-d vector derived from ego-pose differences using real timestamps.
  - Classes: the 10 nuScenes detection classes; valid_flag as in mmdet3d (lidar + radar points > 0).
"""

import math
import os
import pickle

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def yaw_of(T):
    return math.atan2(T[1, 0], T[0, 0])


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class NuScenesTemporalBEVDataset(Dataset):
    CAN_DIMS = 9

    def __init__(self, info_path, data_root='~/data/nuscenes', split='train',
                 queue_len=3, frame_stride=1, img_size=(448, 256), pc_range=51.2,
                 augment=False, use_valid_flag=True, load_images=True):
        """
        img_size : (W, H)，与 CARLA 版一致
        load_images=False 只返回几何与真值（用于检查/oracle 测试，跳过 JPEG 解码）
        """
        if split not in ('train', 'val'):
            raise ValueError(split)
        with open(info_path, 'rb') as f:
            info = pickle.load(f)
        self.version = info['version']
        self.classes = tuple(info['classes'])
        self.cam_names = list(info['cams'])
        self.root = os.path.expanduser(data_root)
        self.img_w, self.img_h = img_size
        self.pc_range = pc_range
        self.augment = augment
        self.use_valid_flag = use_valid_flag
        self.load_images = load_images
        self.T, self.stride = queue_len, frame_stride
        if queue_len < 1 or frame_stride < 1:
            raise ValueError('queue_len / frame_stride 必须 ≥ 1')

        self.scene_frames = {s['name']: s['frames'] for s in info['scenes'] if s['split'] == split}
        self.items = [(sc, i) for sc, frs in self.scene_frames.items() for i in range(len(frs))]
        if not self.items:
            raise ValueError(f'{split} 为空')
        print(f"[nuScenes {self.version} {split}] {len(self.scene_frames)} 场景, {len(self.items)} 帧")

    def __len__(self):
        return len(self.items)

    # ---------- 单帧 ----------
    def _load_imgs(self, frame):
        imgs = []
        for c in frame['cams']:
            path = os.path.join(self.root, c['path'])
            # libjpeg DCT 域 1/2 解码（1600×900 → 800×450），比全尺寸解码再缩小快得多
            img = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2)
            if img is None:
                raise FileNotFoundError(path)
            img = cv2.resize(img, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            imgs.append(((img - IMG_MEAN) / IMG_STD).transpose(2, 0, 1))
        return np.stack(imgs)

    def lidar2img(self, frame):
        """参考自车系 → 缩放后图像的像素（边缘约定），[6,4,4]"""
        mats = []
        for c in frame['cams']:
            sx, sy = self.img_w / c['width'], self.img_h / c['height']
            S = np.array([[sx, 0, 0.5 * sx], [0, sy, 0.5 * sy], [0, 0, 1]])
            P = np.eye(4)
            P[:3, :3] = S @ c['K']
            mats.append(P @ c['ref2cam'])
        return np.stack(mats)

    def gt(self, frame):
        keep = np.isin(frame['gt_names'], self.classes)
        if self.use_valid_flag:
            keep &= (frame['num_lidar_pts'] + frame['num_radar_pts']) > 0
        boxes = frame['gt_boxes'][keep].copy()
        labels = np.array([self.classes.index(n) for n in frame['gt_names'][keep]], np.int64)
        vel = np.nan_to_num(frame['gt_velocity'][keep], nan=0.0)   # 首尾帧无法差分 → 0（同 mmdet3d）
        return boxes, labels, vel

    @staticmethod
    def _sample_aug():
        """整段 clip 共用一个增强矩阵 A（与 CARLA 版相同：绕 z ±15°，缩放 0.95~1.05）"""
        angle = np.random.uniform(-np.pi / 12, np.pi / 12)
        scale = np.random.uniform(0.95, 1.05)
        c, s = np.cos(angle), np.sin(angle)
        A = np.eye(4)
        A[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) * scale
        return A, angle, scale

    # ---------- CAN bus（9 维，定义同 bev_dataset_temporal._can_bus）----------
    def _velocity(self, frs, i):
        """全局系速度与偏航角速度：后向差分，场景第一帧用前向差分"""
        if len(frs) == 1:
            return np.zeros(3), 0.0
        j = i - 1 if i > 0 else i + 1
        a, b = (frs[j], frs[i]) if j < i else (frs[i], frs[j])
        dt = (b['timestamp'] - a['timestamp']) / 1e6
        v = (b['ego2global'][:3, 3] - a['ego2global'][:3, 3]) / dt
        return v, wrap(yaw_of(b['ego2global']) - yaw_of(a['ego2global'])) / dt

    def _can_bus(self, frs, p, A, c2p, valid):
        Ecur = frs[p]['ego2global']
        v_world, yaw_rate = self._velocity(frs, p)
        speed = float(np.linalg.norm(v_world[:2]))
        if p >= 1:
            v_prev, _ = self._velocity(frs, p - 1)
            dt = (frs[p]['timestamp'] - frs[p - 1]['timestamp']) / 1e6
            accel = (speed - float(np.linalg.norm(v_prev[:2]))) / dt
        else:
            accel = 0.0
        v_ego = A[:2, :2] @ (Ecur[:3, :3].T @ v_world)[:2]          # 世界 → 自车 → 增强
        if valid:
            dx, dy, dyaw = c2p[0, 3], c2p[1, 3], math.atan2(c2p[1, 0], c2p[0, 0])
        else:
            dx = dy = dyaw = 0.0
        return np.array([v_ego[0] / 10, v_ego[1] / 10, yaw_rate, accel / 5,
                         dx / 5, dy / 5, dyaw * 10, speed / 10, float(valid)], np.float32)

    # ---------- 核心 ----------
    def __getitem__(self, i):
        scene, pos = self.items[i]
        frs = self.scene_frames[scene]
        raw = [pos - k * self.stride for k in range(self.T - 1, -1, -1)]
        poss = [max(p, 0) for p in raw]

        A, angle, scale = self._sample_aug() if self.augment else (np.eye(4), 0.0, 1.0)
        A_inv = np.linalg.inv(A)

        imgs, l2is, c2ps, valid, cans = [], [], [], [], []
        for k, p in enumerate(poss):
            fr = frs[p]
            if self.load_images:
                imgs.append(self._load_imgs(fr))
            l2is.append(self.lidar2img(fr) @ A_inv)        # 增强后的自车系 p' = A p
            if k == 0:
                c2ps.append(np.eye(4)); valid.append(False)
            else:
                E_prev = frs[poss[k - 1]]['ego2global']
                c2ps.append(A @ np.linalg.inv(E_prev) @ fr['ego2global'] @ A_inv)
                valid.append(poss[k - 1] != p)
            cans.append(self._can_bus(frs, p, A, c2ps[-1], valid[-1]))

        cur = frs[poss[-1]]
        boxes, labels, vel = self.gt(cur)
        if self.augment and len(boxes):
            boxes[:, :3] = (A[:3, :3] @ boxes[:, :3].T).T
            boxes[:, 3:6] *= scale
            boxes[:, 6] = np.arctan2(np.sin(boxes[:, 6] + angle), np.cos(boxes[:, 6] + angle))
            vel = (A[:2, :2] @ vel.T).T

        out = {
            "lidar2img": torch.from_numpy(np.stack(l2is).astype(np.float32)),
            "cur2prev": torch.from_numpy(np.stack(c2ps).astype(np.float32)),
            "prev_valid": torch.tensor(valid),
            "can_bus": torch.from_numpy(np.stack(cans)),
            "points": torch.zeros(0, 4),
            "gt_boxes": torch.from_numpy(boxes),
            "gt_labels": torch.from_numpy(labels),
            "gt_velocity": torch.from_numpy(vel),
            "meta": {"scene": scene, "sample_token": cur['token'],
                     "ego2global": cur['ego2global'], "augmented": self.augment},
        }
        if self.load_images:
            out["imgs"] = torch.from_numpy(np.stack(imgs))
        return out


def nuscenes_collate_fn(batch):
    keys = ["lidar2img", "cur2prev", "prev_valid", "can_bus"] + (["imgs"] if "imgs" in batch[0] else [])
    out = {k: torch.stack([b[k] for b in batch]) for k in keys}
    for k in ("points", "gt_boxes", "gt_labels", "gt_velocity", "meta"):
        out[k] = [b[k] for b in batch]
    return out
