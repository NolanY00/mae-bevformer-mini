#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MiniBEVFormer training script (single-frame version), with shared-GPU safeguards."""

import argparse
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from bev_dataset import BEVDataset, bev_collate_fn
from bev_target import encode_targets
from mini_bevformer import MiniBEVFormer, focal_loss
from gpu_polite import setup_polite_gpu, report_memory


def build_batch_targets(batch, bev_size, pc_range, num_classes, device, with_velocity=False):
    """把一批变长真值编码成张量（with_velocity: 回归目标追加 vx, vy）"""
    hms, regs, masks = [], [], []
    vels = batch['gt_velocity'] if with_velocity else [None] * len(batch['gt_boxes'])
    for boxes, labels, vel in zip(batch['gt_boxes'], batch['gt_labels'], vels):
        hm, reg, m = encode_targets(
            boxes.numpy(), labels.numpy(),
            bev_size=bev_size, pc_range=pc_range,
            num_classes=num_classes,
            gt_velocity=None if vel is None else vel.numpy())
        hms.append(hm); regs.append(reg); masks.append(m)
    return (torch.stack(hms).to(device),
            torch.stack(regs).to(device),
            torch.stack(masks).to(device))


def train_one_epoch(model, loader, optimizer, scaler, scheduler,device,
                    args, writer, epoch):
    model.train()
    total, n_batch = 0.0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch}")

    for it, batch in enumerate(pbar):
        imgs = batch['imgs'].to(device, non_blocking=True)
        l2i = batch['lidar2img'].to(device, non_blocking=True)
        gt_hm, gt_reg, gt_mask = build_batch_targets(
            batch, args.bev_size, args.pc_range, args.num_classes, device)

        # mixed precision: bf16 is more stable than fp16
        with torch.autocast('cuda', dtype=torch.bfloat16,
                            enabled=args.amp):
            out = model(imgs, l2i)
            loss_hm = focal_loss(out['heatmap'].float(), gt_hm)

            # 回归损失只在有真值的位置计算
            m = gt_mask.unsqueeze(1)                # [B,1,H,W]
            n_pos = m.sum().clamp(min=1.0)
            loss_reg = (F.l1_loss(out['reg'].float() * m,
                                  gt_reg * m, reduction='sum') / n_pos)

            loss = loss_hm + args.reg_weight * loss_reg

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        # 梯度裁剪：BEV 模型训练初期梯度容易爆
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 35.0)
        old_scale = scaler.get_scale()

        scaler.step(optimizer)
        scaler.update()

        if scaler.get_scale() >= old_scale:
            scheduler.step()
        total += loss.item(); n_batch += 1
        pbar.set_postfix({
            'loss': f"{loss.item():.3f}",
            'hm': f"{loss_hm.item():.3f}",
            'reg': f"{loss_reg.item():.3f}",
        })

        if writer and it % 20 == 0:
            step = epoch * len(loader) + it
            writer.add_scalar('train/loss', loss.item(), step)
            writer.add_scalar('train/loss_heatmap', loss_hm.item(), step)
            writer.add_scalar('train/loss_reg', loss_reg.item(), step)

    return total / max(n_batch, 1)


@torch.no_grad()
def validate(model, loader, device, args):
    model.eval()
    total, n = 0.0, 0
    for batch in tqdm(loader, desc="Val", leave=False):
        imgs = batch['imgs'].to(device)
        l2i = batch['lidar2img'].to(device)
        gt_hm, gt_reg, gt_mask = build_batch_targets(
            batch, args.bev_size, args.pc_range, args.num_classes, device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp):
            out = model(imgs, l2i)
            l_hm = focal_loss(out['heatmap'].float(), gt_hm)
            m = gt_mask.unsqueeze(1)
            l_reg = (F.l1_loss(out['reg'].float() * m, gt_reg * m,
                               reduction='sum') / m.sum().clamp(min=1.0))
        total += (l_hm + args.reg_weight * l_reg).item(); n += 1
    return total / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='./dataset')
    ap.add_argument('--out', default='./work_dir')
    ap.add_argument('--epochs', type=int, default=24)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--bev-size', type=int, default=128)
    ap.add_argument('--num-layers', type=int, default=3)
    ap.add_argument('--pc-range', type=float, default=51.2)
    ap.add_argument('--num-classes', type=int, default=4)
    ap.add_argument('--img-w', type=int, default=448)
    ap.add_argument('--img-h', type=int, default=256)
    ap.add_argument('--reg-weight', type=float, default=0.25)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--amp', action='store_true', default=True)
    ap.add_argument('--max-gpu-gb', type=float, default=30,
                    help='per-process GPU memory cap (GB)')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    run_id = os.path.basename(os.path.normpath(args.out))
    device = torch.device('cuda')

    # cap this process's GPU memory
    setup_polite_gpu(max_gb=args.max_gpu_gb)

    # --- 数据 ---
    train_ds = BEVDataset(args.root, 'train',
                          img_size=(args.img_w, args.img_h),
                          pc_range=args.pc_range, augment=True)
    val_ds = BEVDataset(args.root, 'val',
                        img_size=(args.img_w, args.img_h),
                        pc_range=args.pc_range, augment=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size,
                          shuffle=True, num_workers=args.workers,
                          collate_fn=bev_collate_fn, pin_memory=True,
                          drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size,
                        shuffle=False, num_workers=2,
                        collate_fn=bev_collate_fn)

    # --- 模型 ---
    model = MiniBEVFormer(
        bev_size=(args.bev_size, args.bev_size),
        pc_range=args.pc_range, num_layers=args.num_layers,
        num_classes=args.num_classes).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {n_param/1e6:.1f} M")

    # 骨干用更小学习率（预训练权重，不宜大改）
    backbone_params = list(model.backbone.parameters())
    other_params = [p for n, p in model.named_parameters()
                    if not n.startswith('backbone')]
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': args.lr * 0.1},
        {'params': other_params, 'lr': args.lr},
    ], weight_decay=0.01)

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[args.lr * 0.1, args.lr],
        total_steps=args.epochs * len(train_dl), pct_start=0.3)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)
    writer = SummaryWriter(os.path.join(args.out, 'tb'))

    best = float('inf')
    for epoch in range(args.epochs):
        t0 = time.time()
        tr = train_one_epoch(model, train_dl, optimizer, scaler, scheduler, 
                             device, args, writer, epoch)
        #scheduler.step()
        va = validate(model, val_dl, device, args)
        dt = time.time() - t0

        print(f"[{run_id}]Epoch {epoch:3d} | train {tr:.4f} | val {va:.4f} "
              f"| {dt/60:.1f} min")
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
    print(f"\n{run_id}训练完成，最佳 val loss: {best:.4f}")


if __name__ == '__main__':
    main()