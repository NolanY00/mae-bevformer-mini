#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPU memory helpers: cap this process's memory and report usage. Call at the start of a training script."""

import os
import torch


def setup_polite_gpu(max_gb=30, device=0, verbose=True):
    """
    限制本进程的显存占用上限。

    参数:
        max_gb : 你允许自己最多用多少 GB
        device : GPU 编号
    
    原理:
        set_per_process_memory_fraction 设置的是「占总显存的比例」，
        超过后 PyTorch 会主动抛 OOM，而不会占满整张卡。
    """
    if not torch.cuda.is_available():
        print("[polite] CUDA 不可用，跳过")
        return

    total_b = torch.cuda.get_device_properties(device).total_memory
    total_gb = total_b / 1024**3
    free_b, _ = torch.cuda.mem_get_info(device)
    free_gb = free_b / 1024**3

    # 不要超过当前实际可用的量（留 2GB 余量）
    safe_gb = min(max_gb, max(free_gb - 2, 1))
    frac = safe_gb / total_gb

    torch.cuda.set_per_process_memory_fraction(frac, device)

    if verbose:
        print(f"[polite] GPU{device} 总显存 {total_gb:.1f}GB / 当前空闲 {free_gb:.1f}GB")
        print(f"[polite] 本进程上限设为 {safe_gb:.1f}GB (占比 {frac:.1%})")
        print(f"[polite] 超限时会抛 OOM，不会挤崩其他进程")


def report_memory(tag=""):
    """打印当前显存使用情况，训练循环里可定期调用"""
    if not torch.cuda.is_available():
        return
    alloc = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"[mem]{tag} 已分配 {alloc:.2f}GB | "
          f"已保留 {reserved:.2f}GB | 峰值 {peak:.2f}GB")


def free_cache():
    """主动归还缓存显存给系统（阶段切换时调用）"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


# ---------------- 使用示例 ----------------
if __name__ == "__main__":
    setup_polite_gpu(max_gb=30)

    # 模拟分配一块显存
    x = torch.randn(8000, 8000, device="cuda")
    report_memory(" 分配后")

    del x
    free_cache()
    report_memory(" 释放后")