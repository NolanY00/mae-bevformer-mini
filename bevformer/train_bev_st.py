#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MiniBEVFormer-ST training (spatiotemporal version).

Each sample is a clip:
  history frames: model.eval() + no_grad, recursively producing prev_bev (no backprop memory)
  current frame:  normal forward + loss + backward
This mirrors obtain_history_bev() in official BEVFormer.

Example (nuScenes):
  python train_bev_st.py --dataset nuscenes --info data_nuscenes/nuscenes_infos_v1.0-trainval.pkl \
      --backbone mae_vit --backbone-ckpt ../mae/runs/trainval_vits_mae/best.pt --out work_dir/vits_mae

By default the backbone BN and stem/layer1 are frozen, as in the official config.
"""

import argparse
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from bev_dataset_temporal import TemporalBEVDataset, temporal_collate_fn
from mini_bevformer_st import MiniBEVFormerST, focal_loss
from train_bev import build_batch_targets
from gpu_polite import setup_polite_gpu, report_memory


def forward_clip(model, batch, device, args):
    imgs = batch['imgs'].to(device, non_blocking=True)        # [B,T,N,3,H,W]
    l2i = batch['lidar2img'].to(device, non_blocking=True)
    c2p = batch['cur2prev'].to(device, non_blocking=True)
    valid = batch['prev_valid'].to(device, non_blocking=True)
    can = batch['can_bus'].to(device, non_blocking=True)        # [B,T,9]
    T = imgs.shape[1]

    prev = None
    if T > 1 and model.use_temporal:
        was_training = model.training
        model.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16,
                                             enabled=args.amp):
            for k in range(T - 1):
                prev = model.extract_bev(imgs[:, k], l2i[:, k], prev,
                                         c2p[:, k], valid[:, k], can[:, k])
        model.train(was_training)
        prev = prev.float()

    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp):
        out = model(imgs[:, -1], l2i[:, -1], prev, c2p[:, -1], valid[:, -1],
                    can[:, -1])
    return out


def compute_loss(out, batch, device, args):
    with_vel = getattr(args, 'velocity', False)
    gt_hm, gt_reg, gt_mask = build_batch_targets(
        batch, args.bev_size, args.pc_range, args.num_classes, device, with_vel)
    loss_hm = focal_loss(out['heatmap'].float(), gt_hm)
    m = gt_mask.unsqueeze(1)
    # CenterPoint code_weights：位置/尺寸/朝向 1.0，速度 0.2
    w = gt_reg.new_tensor([1.0] * 8 + [0.2] * (gt_reg.shape[1] - 8)).view(1, -1, 1, 1)
    loss_reg = ((out['reg'].float() - gt_reg).abs() * m * w).sum() / m.sum().clamp(min=1.0)
    return loss_hm + args.reg_weight * loss_reg, loss_hm, loss_reg


def train_one_epoch(model, loader, optimizer, scheduler, device, args, writer, epoch):
    model.train()
    total, n = 0.0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    for it, batch in enumerate(pbar):
        out = forward_clip(model, batch, device, args)
        loss, l_hm, l_reg = compute_loss(out, batch, device, args)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()                    # bf16 不需要 GradScaler
        torch.nn.utils.clip_grad_norm_(model.parameters(), 35.0)
        optimizer.step()
        scheduler.step()

        total += loss.item(); n += 1
        pbar.set_postfix(loss=f"{loss.item():.3f}", hm=f"{l_hm.item():.3f}",
                         reg=f"{l_reg.item():.3f}")
        if writer and it % 20 == 0:
            step = epoch * len(loader) + it
            writer.add_scalar('train/loss', loss.item(), step)
            writer.add_scalar('train/loss_heatmap', l_hm.item(), step)
            writer.add_scalar('train/loss_reg', l_reg.item(), step)
        if args.max_iters and it + 1 >= args.max_iters:
            break
    return total / max(n, 1)


@torch.no_grad()
def validate(model, loader, device, args):
    model.eval()
    total, n = 0.0, 0
    for it, batch in enumerate(tqdm(loader, desc="Val", leave=False)):
        out = forward_clip(model, batch, device, args)
        total += compute_loss(out, batch, device, args)[0].item(); n += 1
        if args.max_iters and it + 1 >= args.max_iters:
            break
    return total / max(n, 1)


def build_model(args, can_bus_dims):
    """train / eval 共用（eval_nuscenes.py 用 checkpoint 里保存的 args 重建同一个模型）"""
    return MiniBEVFormerST(bev_size=(args.bev_size, args.bev_size),
                           pc_range=args.pc_range, num_layers=args.num_layers,
                           num_classes=args.num_classes, sca_type=args.sca,
                           use_temporal=args.queue_len > 1, freeze_bn=args.freeze_bn,
                           frozen_stages=args.frozen_stages,
                           use_cams_embeds=args.cams_embeds,
                           use_can_bus=args.can_bus,
                           can_bus_dims=can_bus_dims,
                           with_velocity=getattr(args, 'velocity', False),
                           backbone=getattr(args, 'backbone', 'r50'),
                           backbone_ckpt=getattr(args, 'backbone_ckpt', None),
                           vit_config=_vit_config(args),
                           vit_grad_ckpt=getattr(args, 'vit_grad_ckpt', False))


def _vit_config(args):
    path = getattr(args, 'vit_config', None)
    if not path:
        return None
    import json
    return json.load(open(os.path.expanduser(path)))['model']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['carla', 'nuscenes'], default='carla')
    ap.add_argument('--info', help='nuScenes info pkl（nuscenes_infos.py 生成）')
    ap.add_argument('--data-root', default='~/data/nuscenes', help='nuScenes 根目录')
    ap.add_argument('--root', default='./dataset')
    ap.add_argument('--out', default='./work_dir/st')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--bev-size', type=int, default=128)
    ap.add_argument('--num-layers', type=int, default=3)
    ap.add_argument('--pc-range', type=float, default=51.2)
    ap.add_argument('--num-classes', type=int, default=4)
    ap.add_argument('--img-w', type=int, default=448)
    ap.add_argument('--img-h', type=int, default=256)
    ap.add_argument('--reg-weight', type=float, default=0.25)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--max-gpu-gb', type=float, default=22)
    # ---- 时空相关 ----
    ap.add_argument('--sca', choices=['deform', 'fixed'], default='deform')
    ap.add_argument('--queue-len', type=int, default=3,
                    help='clip 长度（含当前帧）；1 = 关闭时序注意力')
    ap.add_argument('--frame-stride', type=int, default=None,
                    help='相邻帧间隔；CARLA 默认 3（10Hz 原始帧），nuScenes 默认 1（2Hz 关键帧）')
    ap.add_argument('--freeze-bn', action=argparse.BooleanOptionalAction, default=True,
                    help='冻结骨干 BN（官方 norm_eval=True）；--no-freeze-bn 关闭')
    ap.add_argument('--frozen-stages', type=int, default=1,
                    help='冻结 stem+layer1（官方 frozen_stages=1）；0 = 不冻结')
    ap.add_argument('--cams-embeds', action=argparse.BooleanOptionalAction, default=True,
                    help='相机编码 cams_embeds')
    ap.add_argument('--can-bus', action=argparse.BooleanOptionalAction, default=True,
                    help='CAN bus 自车运动编码')
    ap.add_argument('--velocity', action=argparse.BooleanOptionalAction, default=None,
                    help='回归速度 (vx, vy)；nuScenes 默认开（NDS 需要），CARLA 默认关')
    ap.add_argument('--backbone', choices=['r50', 'mae_vit'], default='r50',
                    help='r50 = ImageNet ResNet-50；mae_vit = MAEpre 的 ViT 编码器')
    ap.add_argument('--backbone-ckpt', help='mae_vit：MAEpre checkpoint（best.pt/last.pt）')
    ap.add_argument('--vit-config', help='mae_vit 随机初始化：MAEpre 配置 json（取其 model 部分）')
    ap.add_argument('--vit-grad-ckpt', action='store_true',
                    help='mae_vit：逐 block 梯度检查点（省显存，结果不变，略慢）')
    ap.add_argument('--max-iters', type=int, default=0,
                    help='>0 时每个 epoch 只跑这么多步（冒烟测试用）')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    run_id = os.path.basename(os.path.normpath(args.out))
    device = torch.device('cuda')
    setup_polite_gpu(max_gb=args.max_gpu_gb)

    use_temporal = args.queue_len > 1
    if args.dataset == 'nuscenes':
        from bev_dataset_nuscenes import NuScenesTemporalBEVDataset, nuscenes_collate_fn
        if not args.info:
            raise ValueError('--dataset nuscenes 需要 --info')
        args.frame_stride = args.frame_stride or 1
        ds_kw = dict(queue_len=args.queue_len, frame_stride=args.frame_stride,
                     img_size=(args.img_w, args.img_h), pc_range=args.pc_range)
        train_ds = NuScenesTemporalBEVDataset(args.info, args.data_root, 'train', augment=True, **ds_kw)
        val_ds = NuScenesTemporalBEVDataset(args.info, args.data_root, 'val', augment=False, **ds_kw)
        args.num_classes = len(train_ds.classes)
        args.velocity = True if args.velocity is None else args.velocity
        collate = nuscenes_collate_fn
    else:
        args.frame_stride = args.frame_stride or 3
        ds_kw = dict(queue_len=args.queue_len, frame_stride=args.frame_stride,
                     img_size=(args.img_w, args.img_h), pc_range=args.pc_range)
        train_ds = TemporalBEVDataset(args.root, 'train', augment=True, **ds_kw)
        val_ds = TemporalBEVDataset(args.root, 'val', augment=False, **ds_kw)
        collate = temporal_collate_fn
        if args.velocity:
            raise ValueError('CARLA 数据集没有速度真值')
        args.velocity = False
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, collate_fn=collate,
                          pin_memory=True, drop_last=True, persistent_workers=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, collate_fn=collate)

    model = build_model(args, train_ds.CAN_DIMS).to(device)
    n_all = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {n_all/1e6:.1f} M（可训练 {n_train/1e6:.1f} M, "
          f"freeze_bn={args.freeze_bn}, frozen_stages={args.frozen_stages}, "
          f"cams_embeds={args.cams_embeds}, can_bus={args.can_bus}) | "
          f"SCA={args.sca} | TSA={'on' if use_temporal else 'off'} "
          f"(queue {args.queue_len}, stride {args.frame_stride})")

    # 冻结的参数不进优化器（否则 weight_decay 也不会动它们，但会占优化器状态）
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    others = [p for n, p in model.named_parameters()
              if not n.startswith('backbone') and p.requires_grad]
    optimizer = torch.optim.AdamW([{'params': backbone, 'lr': args.lr * 0.1},
                                   {'params': others, 'lr': args.lr}],
                                  weight_decay=0.01)
    steps = args.epochs * (args.max_iters or len(train_dl))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[args.lr * 0.1, args.lr], total_steps=steps, pct_start=0.3)
    writer = SummaryWriter(os.path.join(args.out, 'tb'))

    best = float('inf')
    for epoch in range(args.epochs):
        t0 = time.time()
        tr = train_one_epoch(model, train_dl, optimizer, scheduler, device,
                             args, writer, epoch)
        va = validate(model, val_dl, device, args)
        print(f"[{run_id}]Epoch {epoch:3d} | train {tr:.4f} | val {va:.4f} "
              f"| {(time.time()-t0)/60:.1f} min")
        report_memory(f" ep{epoch}")
        writer.add_scalar('epoch/train_loss', tr, epoch)
        writer.add_scalar('epoch/val_loss', va, epoch)

        ckpt = {'epoch': epoch, 'model': model.state_dict(),
                'args': vars(args), 'val_loss': va}
        torch.save(ckpt, os.path.join(args.out, 'last.pth'))
        if va < best:
            best = va
            torch.save(ckpt, os.path.join(args.out, 'best.pth'))
            print(f"  → 保存最佳模型 (val {va:.4f})")

    writer.close()
    print(f"\n{run_id} 训练完成，最佳 val loss: {best:.4f}")


if __name__ == '__main__':
    main()
