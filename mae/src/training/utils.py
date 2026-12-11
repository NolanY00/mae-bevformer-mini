import csv
import json
import math
import random
from pathlib import Path
import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def get_device(name):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but torch.cuda.is_available() is false')
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Only CPU and single CUDA GPU are supported')
    if device.type == 'cuda' and device.index is not None:
        torch.cuda.set_device(device)
    return device


def amp_config(device, mode):
    if mode not in ('auto', 'off', 'bf16', 'fp16'):
        raise ValueError(f'Unknown AMP mode {mode}')
    if device.type == 'cpu':
        if mode not in ('auto', 'off'):
            raise ValueError('This project enables AMP only on CUDA')
        mode = 'off'
    elif mode == 'auto':
        mode = 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'
    if mode == 'bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('bf16 requested but unsupported')
    dtype = torch.bfloat16 if mode == 'bf16' else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=mode == 'fp16')
    return mode, dtype, scaler


def make_scheduler(optimizer, total, warmup, min_lr, base_lr):
    if total < 1 or not 0 <= warmup < total or not 0 <= min_lr <= base_lr:
        raise ValueError('Invalid scheduler configuration')
    floor = min_lr / base_lr
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1., (step - warmup) / max(1, total - warmup - 1))
        return floor + (1-floor) * (1 + math.cos(math.pi * progress)) / 2
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in state['cuda']])


def save_checkpoint(path, model, optimizer, scheduler, scaler, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                'rng': rng_state(), 'metadata': metadata}, tmp)
    tmp.replace(path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, restore_random=False):
    # Full optimizer + NumPy RNG requires pickle. Only load trusted own checkpoints.
    state = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(state['optimizer'])
    if scheduler is not None:
        scheduler.load_state_dict(state['scheduler'])
    if scaler is not None:
        scaler.load_state_dict(state['scaler'])
    if restore_random:
        restore_rng(state['rng'])
    return state['metadata']


def append_csv(path, row):
    path = Path(path)
    new = not path.exists()
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def truncate_csv(path, last_epoch):
    path = Path(path)
    if not path.exists():
        return
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = [r for r in reader if int(r['epoch']) <= last_epoch]
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
