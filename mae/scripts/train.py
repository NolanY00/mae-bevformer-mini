import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from src.data.dataset import CameraDataset
from src.models.mae import SmallMAE
from src.training.engine import train_epoch
from src.training.utils import (seed_all, get_device, amp_config, make_scheduler, save_checkpoint,
                                load_checkpoint, append_csv, truncate_csv)
from src.evaluation.reconstruction import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/mini.json')
    p.add_argument('--data-root', default='~/data/nuscenes')
    p.add_argument('--manifest', default='runs/data/manifest.csv')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='auto')
    p.add_argument('--overfit', action='store_true')
    p.add_argument('--limit', type=int, default=4, help='overfit subset size only')
    p.add_argument('--epochs', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--accum-steps', type=int)
    p.add_argument('--workers', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--warmup-epochs', type=float)
    p.add_argument('--amp', choices=['auto','off','bf16','fp16'])
    p.add_argument('--norm-pix-loss', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--augment', action='store_true', help='train-split random resized crop (scale 0.2-1, image-aspect jitter) + horizontal flip')
    p.add_argument('--overfit-run', help='passed real overfit output directory, required for fresh Mini training')
    p.add_argument('--resume', help='trusted last.pt in the same output directory')
    p.add_argument('--stop-after-epoch', type=int, help='stop cleanly early, preserving original LR schedule for resume')
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    m, t = cfg['model'], cfg['train']
    for key in ('epochs','batch_size','accum_steps','workers','lr','warmup_epochs','amp'):
        if getattr(a,key) is not None:
            t[key] = getattr(a,key)
    if a.norm_pix_loss is not None:
        m['norm_pix_loss'] = a.norm_pix_loss
    if a.augment:
        if a.overfit:
            raise ValueError('Overfit gate is a fixed held-in diagnostic; do not use --augment')
        t['augment'] = True  # key only present when enabled, so older runs still resume
    if a.overfit and a.epochs is None:
        t['epochs'] = 60
    if min(t['epochs'], t['batch_size'], t['accum_steps'], a.limit, t['viz_count']) < 1 or t['workers'] < 0 or t['lr'] <= 0 or t['grad_clip'] <= 0:
        raise ValueError('Invalid training options')
    if a.overfit:
        t['batch_size'] = min(t['batch_size'], a.limit)
    if a.stop_after_epoch is not None and not 1 <= a.stop_after_epoch <= t['epochs']:
        raise ValueError('stop-after-epoch must be within planned epochs')
    device = get_device(a.device)
    seed_all(t['seed'])
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    amp_mode, dtype, scaler = amp_config(device, t['amp'])
    out = Path(a.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.resume:
        if Path(a.resume).expanduser().resolve() != out / 'last.pt':
            raise ValueError('Resume from last.pt in the same output directory')
    elif any((out / f).exists() for f in ('last.pt','best.pt','metrics.csv','config.json','summary.json')):
        raise FileExistsError(f'Existing run: {out}; use new --out or --resume')
    root = Path(a.data_root).expanduser().resolve()
    manifest = Path(a.manifest).expanduser().resolve()
    train = CameraDataset(manifest, root, 'train', m['image_size'], augment=t.get('augment', False))
    val = CameraDataset(manifest, root, 'val', m['image_size'])
    data_id = {'root': str(root), 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()}
    if not a.overfit and not a.resume:
        if not a.overfit_run:
            raise ValueError('Run real overfit first, then supply --overfit-run')
        gate_dir = Path(a.overfit_run).expanduser()
        gate = json.loads((gate_dir/'summary.json').read_text())
        gate_cfg = json.loads((gate_dir/'config.json').read_text())
        if not (gate.get('completed') and gate.get('overfit_passed')
                and gate_cfg['data'] == data_id and gate_cfg['config']['model'] == m):
            raise ValueError('Overfit gate failed or data/model configuration differs')
    if a.overfit:
        # No validation claim: use the SAME train examples, ordered deterministically.
        train = Subset(train, list(range(min(a.limit, len(train)))))
        val = train
    common = dict(batch_size=t['batch_size'], num_workers=t['workers'], pin_memory=device.type=='cuda',
                  persistent_workers=t['workers'] > 0)
    train_loader = DataLoader(train, shuffle=not a.overfit, **common)
    val_loader = DataLoader(val, shuffle=False, **common)
    model = SmallMAE(**m).to(device)
    # Exclude biases, norm scales, and learned special tokens from weight decay.
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (no_decay if param.ndim <= 1 or name.endswith('_token') else decay).append(param)
    optimizer = torch.optim.AdamW([{'params':decay, 'weight_decay':t['weight_decay']},
                                  {'params':no_decay, 'weight_decay':0.}], lr=t['lr'], betas=(0.9,0.95))
    steps = math.ceil(len(train_loader) / t['accum_steps'])
    total = steps * t['epochs']
    scheduler = make_scheduler(optimizer, total, min(total-1, round(steps*t['warmup_epochs'])), t['min_lr'], t['lr'])
    identity = {'config': cfg, 'data': data_id, 'overfit':a.overfit,
                'train_count':len(train), 'eval_count':len(val), 'device_type':device.type, 'amp_mode':amp_mode}
    (out / 'config.json').write_text(json.dumps(identity, indent=2) + '\n') if not a.resume else None
    eval_seed = t['seed'] + 1000
    start, best, initial, elapsed_before = 1, float('inf'), None, 0.
    if a.resume:
        meta = load_checkpoint(a.resume, model, optimizer, scheduler, scaler, restore_random=True)
        if meta['identity'] != identity:
            raise ValueError('Resume requires matching resolved config, dataset, device type and AMP mode')
        start, best, initial, elapsed_before = meta['epoch']+1, meta['best_loss'], meta['initial_loss'], meta['elapsed_seconds']
        truncate_csv(out / 'metrics.csv', start-1)
        if not (out/'metrics.csv').exists():
            raise FileNotFoundError('Original metrics.csv required for resume')
    else:
        initial = evaluate(model, val_loader, device, eval_seed, out/'recon_initial.png', t['viz_count'])['loss']
        print(f'Initial fixed-mask {"held-in" if a.overfit else "validation"} loss: {initial:.6f}', flush=True)
    print(f'device={device} amp={amp_mode} train={len(train)} eval={len(val)} params={sum(p.numel() for p in model.parameters()):,}', flush=True)
    if start > t['epochs']:
        raise ValueError('Run already completed planned epochs')
    end_epoch = min(a.stop_after_epoch or t['epochs'], t['epochs'])
    if end_epoch < start:
        raise ValueError('Requested stop epoch precedes resume start')
    clock = time.perf_counter()
    for epoch in range(start, end_epoch+1):
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        tick = time.perf_counter()
        lr_used = optimizer.param_groups[0]['lr']
        result = train_epoch(model, train_loader, optimizer, scheduler, scaler, device, amp_mode, dtype,
                             t['accum_steps'], t['grad_clip'], eval_seed if a.overfit else None)
        metrics = evaluate(model, val_loader, device, eval_seed, out/'recon_latest.png', t['viz_count'])
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        is_best = metrics['loss'] < best
        best = min(best, metrics['loss'])
        elapsed = elapsed_before + time.perf_counter()-clock
        row = {'epoch':epoch, **result, 'eval_split':'held_in_train' if a.overfit else 'val', 'eval_loss':metrics['loss'],
               'zero_target_baseline_mse':metrics['zero_target_baseline_mse'], 'visible_mean_rgb_baseline_mse':metrics['visible_mean_rgb_baseline_mse'], 'masked_rgb_psnr_db':metrics['masked_rgb_psnr_db'],
               'lr_first_update':lr_used, 'lr_next':optimizer.param_groups[0]['lr'],
               'epoch_seconds':time.perf_counter()-tick, 'peak_gpu_allocated_mib':torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
               'peak_gpu_reserved_mib':torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else None}
        meta = {'identity':identity, 'epoch':epoch, 'best_loss':best, 'initial_loss':initial, 'elapsed_seconds':elapsed}
        append_csv(out/'metrics.csv', row)
        if is_best:
            save_checkpoint(out/'best.pt', model, optimizer, scheduler, scaler, meta)
            import shutil
            shutil.copyfile(out/'recon_latest.png', out/'recon_best.png')
        save_checkpoint(out/'last.pt', model, optimizer, scheduler, scaler, meta)
        print(f'Epoch {epoch:03d}/{t["epochs"]}: train={result["train_loss"]:.6f} eval={metrics["loss"]:.6f} grad={result["grad_norm_last"]:.4f} sec={row["epoch_seconds"]:.2f} peak_MiB={row["peak_gpu_allocated_mib"]} skipped={result["skipped_updates"]}', flush=True)
    improvement = (initial - best) / max(initial, 1e-12)
    completed = end_epoch == t['epochs']
    passed = bool(improvement >= 0.30 and best < metrics['zero_target_baseline_mse']) if a.overfit and completed else None
    summary = {'overfit':a.overfit,'completed':completed,'last_epoch':end_epoch,
               'initial_eval_loss':initial,'best_eval_loss':best,'last_eval_loss':metrics['loss'],
               'improvement_fraction':improvement,'overfit_passed':passed,'elapsed_seconds':elapsed,
               'device':str(device),'amp':amp_mode,'parameters':sum(p.numel() for p in model.parameters())}
    (out/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    if passed is False:
        raise SystemExit('Overfit gate failed: expected >=30% loss reduction AND better than zero-target baseline')

if __name__ == '__main__':
    main()
