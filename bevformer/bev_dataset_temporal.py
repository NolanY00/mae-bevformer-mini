#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Temporal BEV dataset: each sample is a clip [t-(T-1)s, ..., t-s, t].

BEVFormer training scheme (paper Sec. 3.4, official queue_length=4):
  - history frames are forward-only (no_grad) and recursively produce prev_bev
  - only the last frame gets a loss and backprop
  - ego poses give the relative transform used to align the previous BEV

Returns (BEVDataset fields with an extra time dim T):
  imgs       [T, 6, 3, H, W]
  lidar2img  [T, 6, 4, 4]
  cur2prev   [T, 4, 4]   ego frame k -> ego frame k-1 (identity for k=0, unused)
  prev_valid [T] bool    whether frame k has a real previous frame (clips are cut at scene starts)
  gt_*       last frame only
"""

import math
import os

import numpy as np
import torch

from bev_dataset import BEVDataset, CAT2ID


def ego2world_se2(pose):
    """
    CARLA ego_pose → 4×4 平面位姿（只用 x, y, yaw）
    与 collect_bev_dataset.py 里 get_inverse_matrix() 的约定一致:
        world = R(yaw) · ego + t      （CARLA 的 y 轴朝右、左手系，但矩阵形式相同）
    roll/pitch 只有零点几度，BEV 对齐忽略它们
    """
    x, y = pose["translation"][:2]
    yaw = math.radians(pose["rotation"][2])
    c, s = math.cos(yaw), math.sin(yaw)
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    M[:2, 3] = [x, y]
    return M


class TemporalBEVDataset(BEVDataset):

    def __init__(self, root, split="train", queue_len=3, frame_stride=3,
                 load_points=False, **kw):
        """
        queue_len    : clip 长度 T（含当前帧）。1 = 退化为单帧
        frame_stride : 相邻两帧间隔多少个原始帧（10Hz，3 → 0.3 s）
                       间隔太小时两帧几乎一样，时序信息很少
        """
        super().__init__(root, split=split, **kw)
        self.T, self.stride = queue_len, frame_stride
        self.load_points = load_points

        # 场景 → 按时间排好的帧列表；样本 = (场景, 帧在列表中的位置)
        self.scene_frames = {}
        for sc, fr in self.samples:
            self.scene_frames.setdefault(sc, []).append(fr)
        self.items = []
        for sc, frs in self.scene_frames.items():
            frs.sort(key=lambda f: f["index"])
            self.items += [(sc, i) for i in range(len(frs))]

    def __len__(self):
        return len(self.items)

    # ---------- 单帧读取 ----------
    def _load_imgs(self, sdir, fid):
        import cv2
        from bev_dataset import IMG_MEAN, IMG_STD
        imgs = []
        for name in self.cam_names:
            path = os.path.join(sdir, name, f"{fid:06d}.jpg")
            img = cv2.imread(path)
            if img is None:
                raise FileNotFoundError(path)
            if (img.shape[1], img.shape[0]) != (self.img_w, self.img_h):
                img = cv2.resize(img, (self.img_w, self.img_h))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            imgs.append(((img - IMG_MEAN) / IMG_STD).transpose(2, 0, 1))
        return np.stack(imgs)

    @staticmethod
    def _parse_boxes(frame):
        boxes, labels = [], []
        for b in frame["boxes"]:
            if b["category"] in CAT2ID:
                boxes.append(b["center"] + b["size"] + [b["yaw"]])
                labels.append(CAT2ID[b["category"]])
        boxes = np.array(boxes, np.float32).reshape(-1, 7)
        return boxes, np.array(labels, np.int64)

    def _sample_aug(self):
        """整段 clip 共用一个增强矩阵 A（各帧分别增强会让时序对齐失效）"""
        angle = np.random.uniform(-np.pi / 12, np.pi / 12)
        scale = np.random.uniform(0.95, 1.05)
        c, s = np.cos(angle), np.sin(angle)
        A = np.eye(4)
        A[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) * scale
        return A, angle, scale

    # ---------- CAN bus ----------
    CAN_DIMS = 9
    DT = 0.1      # 10 Hz

    def _can_bus(self, frs, p, A, c2p, valid):
        """
        自车运动状态（全部在「增强后的当前自车系」下表达，与 BEV 一致）

            [0:2] vx, vy       瞬时速度向量 (m/s)/10      ← 相邻原始帧位姿差分
            [2]   yaw_rate     偏航角速度 (rad/s)
            [3]   accel        纵向加速度 (m/s²)/5        ← ego_speed 差分
            [4:6] dx, dy       相对 clip 上一帧的位移 (m)/5  ← 直接取 cur2prev
            [6]   dyaw×10      相对 clip 上一帧的转角 (rad)
            [7]   speed/10     标量车速 (m/s)
            [8]   prev_valid   有无上一帧（没有时 [4:7] 为 0）

        官方 nuScenes 版用的是真实 CAN 总线 18 维（位姿、加速度、角速度、速度…），
        这里用位姿差分在 CARLA 上构造同类信号；除以常数是粗略归一化到 ~[-1,1]
        """
        q = p - 1 if p > 0 else p + 1            # 场景第一帧用前向差分
        a, b = (frs[q], frs[p]) if q < p else (frs[p], frs[q])
        Ea, Eb = ego2world_se2(a["ego_pose"]), ego2world_se2(b["ego_pose"])
        Ecur = ego2world_se2(frs[p]["ego_pose"])
        v_world = (Eb[:2, 3] - Ea[:2, 3]) / self.DT
        v_ego = A[:2, :2] @ (Ecur[:2, :2].T @ v_world)          # 世界 → 自车 → 增强
        dyaw_ab = math.radians(b["ego_pose"]["rotation"][2] - a["ego_pose"]["rotation"][2])
        yaw_rate = math.atan2(math.sin(dyaw_ab), math.cos(dyaw_ab)) / self.DT
        accel = (b["ego_speed"] - a["ego_speed"]) / 3.6 / self.DT  # km/h → m/s²
        speed = frs[p]["ego_speed"] / 3.6

        if valid:
            dx, dy = c2p[0, 3], c2p[1, 3]
            dyaw = math.atan2(c2p[1, 0], c2p[0, 0])
        else:
            dx = dy = dyaw = 0.0
        return np.array([v_ego[0] / 10, v_ego[1] / 10, yaw_rate, accel / 5,
                         dx / 5, dy / 5, dyaw * 10, speed / 10, float(valid)],
                        dtype=np.float32)

    # ---------- 核心 ----------
    def __getitem__(self, i):
        scene, pos = self.items[i]
        frs = self.scene_frames[scene]
        sdir = os.path.join(self.root, scene)

        # 时间顺序的帧位置；越界的截到 0（随后标记 prev_valid=False）
        raw = [pos - k * self.stride for k in range(self.T - 1, -1, -1)]
        poss = [max(p, 0) for p in raw]

        A, angle, scale = (self._sample_aug() if self.augment
                           else (np.eye(4), 0.0, 1.0))
        A_inv = np.linalg.inv(A)

        imgs, l2is, c2ps, valid, cans = [], [], [], [], []
        base_l2i = self.l2i_cache[scene]
        for k, p in enumerate(poss):
            fr = frs[p]
            imgs.append(self._load_imgs(sdir, fr["index"]))
            # 增强后的自车系 p' = A p  →  投影矩阵右乘 A⁻¹
            l2is.append(base_l2i @ A_inv)
            if k == 0:
                c2ps.append(np.eye(4)); valid.append(False)
            else:
                E_prev = ego2world_se2(frs[poss[k - 1]]["ego_pose"])
                E_cur = ego2world_se2(fr["ego_pose"])
                # cur→prev = E_prev⁻¹ · E_cur ，在增强空间里再夹一层 A
                c2ps.append(A @ np.linalg.inv(E_prev) @ E_cur @ A_inv)
                valid.append(poss[k - 1] != p)
            cans.append(self._can_bus(frs, p, A, c2ps[-1], valid[-1]))

        # ---- 当前帧真值（和 BEVDataset._augment 同样的变换）----
        cur = frs[poss[-1]]
        boxes, labels = self._parse_boxes(cur)
        if self.augment and len(boxes):
            boxes[:, :3] = (A[:3, :3] @ boxes[:, :3].T).T
            boxes[:, 3:6] *= scale
            boxes[:, 6] = np.arctan2(np.sin(boxes[:, 6] + angle),
                                     np.cos(boxes[:, 6] + angle))

        pts = np.zeros((0, 4), np.float32)
        if self.load_points:
            lp = os.path.join(sdir, "LIDAR_TOP", f"{cur['index']:06d}.bin")
            pts = np.fromfile(lp, dtype=np.float32).reshape(-1, 4)
            pts = pts[(np.abs(pts[:, 0]) < self.pc_range) &
                      (np.abs(pts[:, 1]) < self.pc_range)].copy()
            pts[:, :3] = (A[:3, :3] @ pts[:, :3].T).T

        return {
            "imgs": torch.from_numpy(np.stack(imgs)),
            "lidar2img": torch.from_numpy(np.stack(l2is).astype(np.float32)),
            "cur2prev": torch.from_numpy(np.stack(c2ps).astype(np.float32)),
            "prev_valid": torch.tensor(valid),
            "can_bus": torch.from_numpy(np.stack(cans).astype(np.float32)),
            "points": torch.from_numpy(pts),
            "gt_boxes": torch.from_numpy(boxes),
            "gt_labels": torch.from_numpy(labels),
            "meta": {"scene": scene, "frame": cur["index"]},
        }


def temporal_collate_fn(batch):
    out = {k: torch.stack([b[k] for b in batch])
           for k in ("imgs", "lidar2img", "cur2prev", "prev_valid", "can_bus")}
    for k in ("points", "gt_boxes", "gt_labels", "meta"):
        out[k] = [b[k] for b in batch]
    return out


# ---------------- 自测：用 actor_id 验证位姿对齐 ----------------
if __name__ == "__main__":
    """
    同一辆车在 t-s 帧和 t 帧都有框。把 t-s 帧的框中心用 prev→cur 变换到当前帧，
    与当前帧真值比较：
        · 不做自车运动补偿 → 误差 ≈ 自车位移（几米）
        · 做补偿          → 只剩目标自身运动（静止车 ≈ 0）
    补偿后误差显著变小，说明 cur2prev 的方向和约定都对。
    """
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./dataset")
    ap.add_argument("--stride", type=int, default=3)
    args = ap.parse_args()

    ds = TemporalBEVDataset(args.root, "val", queue_len=2,
                            frame_stride=args.stride, augment=False)
    err_raw, err_comp = [], []
    for sc, frs in ds.scene_frames.items():
        for p in range(args.stride, len(frs), 5):
            prev, cur = frs[p - args.stride], frs[p]
            P2C = (np.linalg.inv(ego2world_se2(cur["ego_pose"]))
                   @ ego2world_se2(prev["ego_pose"]))
            if np.linalg.norm(P2C[:2, 3]) < 0.5:     # 自车几乎没动的帧无法区分，跳过
                continue
            cb = {b["actor_id"]: np.array(b["center"][:2]) for b in cur["boxes"]}
            for b in prev["boxes"]:
                if b["actor_id"] not in cb:
                    continue
                c_prev = np.array(b["center"][:2])
                c_comp = P2C[:2, :2] @ c_prev + P2C[:2, 3]
                gt = cb[b["actor_id"]]
                err_raw.append(np.linalg.norm(c_prev - gt))
                err_comp.append(np.linalg.norm(c_comp - gt))
    # 注意：很多 NPC 与自车同向同速，它们「不补偿」误差反而小 → 不能只比中位数。
    # 正确判据：补偿后误差≈0 的目标（静止车），不补偿时的误差应≈自车位移。
    er, ec = np.array(err_raw), np.array(err_comp)
    static = ec < 0.1
    print(f"\n匹配到 {len(er)} 对同一目标（间隔 {args.stride} 帧）")
    print(f"补偿后≈0 的目标（静止）: {static.sum()} 个，"
          f"它们不补偿时误差中位 {np.median(er[static]) if static.any() else 0:.2f} m")
    print(f"不补偿≈0 的目标（与自车同速）: {(er < 0.1).sum()} 个")
    ok = static.sum() > 0 and np.median(er[static]) > 0.3
    print("✓ 对齐正确（静止目标被补偿回原位）" if ok else "✗ 对齐可能有误")

    # 再测一次增强 + 取样接口
    ds2 = TemporalBEVDataset(args.root, "train", queue_len=3,
                             frame_stride=args.stride, augment=True)
    s = ds2[5]
    print("\nclip 结构:", {k: tuple(v.shape) for k, v in s.items()
                         if torch.is_tensor(v)})
    print("prev_valid:", s["prev_valid"].tolist(), "（场景开头的样本应含 False）")
