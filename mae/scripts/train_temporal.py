"""Single-device training; exact epoch-boundary resume, independent of legacy runs."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from src.spatiotemporal.data import MultiViewTemporalDataset
from src.spatiotemporal.model import MultiViewSSL
from src.training.utils import seed_all, get_device, amp_config, save_checkpoint, load_checkpoint, append_csv, truncate_csv


def move(batch,device):
    return {part:{k:v.to(device) for k,v in batch[part].items()} for part in ('context','future')}


def run_epoch(model,loader,device,amp,dtype,accum,optimizer=None):
    training = optimizer is not None
    model.train(training)
    if training:
        optimizer.zero_grad(set_to_none=True)
    sums = dict(loss=0.,reconstruction=0.,future=0.,persistence=0.,matched_future=0.)
    n,group,valid_count,persistence_count = 0,0,0,0
    for i,batch in enumerate(loader):
        b = batch['context']['images'].shape[0]
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type,dtype=dtype,enabled=amp=='bf16'):
            result = model(**move(batch,device))
        if not torch.isfinite(result['loss']):
            raise FloatingPointError('Nonfinite loss')
        if training:
            (result['loss']*b).backward()
            group += b
            if (i+1)%accum == 0 or i+1 == len(loader):
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.div_(group)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                group = 0
        vc,pc = int(result['valid_count']),int(result['persistence_count'])
        for k in sums:
            weight = vc if k=='future' else pc if k in ('persistence','matched_future') else b
            sums[k] += float(result[k].detach())*weight
        valid_count += vc
        persistence_count += pc
        n += b
    return {k:v/max(1,valid_count if k=='future' else persistence_count if k in ('persistence','matched_future') else n) for k,v in sums.items()} | dict(clips=n,valid_count=valid_count,persistence_count=persistence_count)


def audit_backbone(checkpoint, source_manifest, target_manifest):
    """Reject validation contamination inherited from pretraining, even across dataset versions."""
    from src.data.manifest import read_manifest
    state = torch.load(checkpoint,map_location='cpu',weights_only=False)
    expected = state['metadata']['identity']['data']['manifest_sha256']
    actual = hashlib.sha256(Path(source_manifest).read_bytes()).hexdigest()
    if expected != actual:
        raise ValueError('Backbone source manifest does not match checkpoint provenance')
    source_scenes = {r['scene_name'] for r in read_manifest(source_manifest) if r['split']=='train'}
    doc = json.loads(Path(target_manifest).read_text())
    val_scenes = {s['name'] for s in doc['scenes'] if s['split']=='val'}
    overlap = source_scenes & val_scenes
    if overlap:
        raise ValueError(f'Backbone pretraining leaks into target validation scenes: {sorted(overlap)}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config',default='configs/temporal.json')
    p.add_argument('--manifest',required=True)
    p.add_argument('--data-root',default='~/data/nuscenes')
    p.add_argument('--out',required=True)
    p.add_argument('--backbone')
    p.add_argument('--backbone-manifest',default='runs/data/manifest.csv',help='Original MAE training CSV; hash must match checkpoint provenance')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--device',default='auto')
    p.add_argument('--amp',choices=['off','bf16'],default='off')
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--stop-after-epoch',type=int)
    p.add_argument('--limit',type=int,default=4,help='0 means full official split; deterministic prefix otherwise')
    p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--accum-steps',type=int,default=2)
    p.add_argument('--workers',type=int,default=0)
    a = p.parse_args()
    if min(a.epochs,a.batch_size,a.accum_steps)<1 or min(a.limit,a.workers)<0:
        raise ValueError('Invalid run arguments')
    cfg = json.loads(Path(a.config).read_text())
    seed_all(42)
    torch.set_num_threads(4)
    device = get_device(a.device)
    amp,dtype,scaler = amp_config(device,a.amp)
    out = Path(a.out)
    if not a.resume and out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a new run directory')
    out.mkdir(parents=True,exist_ok=True)
    identity = dict(config=cfg,manifest_sha256=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
                    root=str(Path(a.data_root).expanduser().resolve()),epochs=a.epochs,limit=a.limit,
                    batch_size=a.batch_size,accum_steps=a.accum_steps,workers=a.workers,amp=amp,device=str(device),
                    backbone_sha256=hashlib.sha256(Path(a.backbone).read_bytes()).hexdigest() if a.backbone else None)
    if a.resume and json.loads((out/'config.json').read_text()) != identity:
        raise ValueError('Resume config/data/backbone differs')
    if a.backbone:
        audit_backbone(a.backbone,a.backbone_manifest,a.manifest)
    loaders = {}
    for split in ('train','val'):
        ds = MultiViewTemporalDataset(a.manifest,a.data_root,split,cfg['mae']['image_size'])
        if a.limit:
            ds = Subset(ds,range(min(a.limit,len(ds))))
        loaders[split] = DataLoader(ds,batch_size=a.batch_size,shuffle=split=='train',num_workers=a.workers)
    model = MultiViewSSL(cfg['mae'],checkpoint=a.backbone,**cfg['ssl']).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['lr'])
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer,factor=1.)
    start = 1
    if a.resume:
        meta = load_checkpoint(out/'last.pt',model,optimizer,scheduler,scaler,restore_random=True)
        start = meta['epoch']+1
        truncate_csv(out/'metrics.csv',start-1)
    else:
        (out/'config.json').write_text(json.dumps(identity,indent=2))
    end = a.stop_after_epoch or a.epochs
    if not start <= end <= a.epochs:
        raise ValueError('Invalid epoch range')
    for epoch in range(start,end+1):
        if device.type=='cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        tick = time.perf_counter()
        train = run_epoch(model,loaders['train'],device,amp,dtype,a.accum_steps,optimizer)
        if device.type=='cuda':
            torch.cuda.synchronize()
        train_seconds = time.perf_counter()-tick
        # Deterministic validation masks without perturbing training RNG.
        from src.training.utils import rng_state, restore_rng
        random_state = rng_state()
        seed_all(1042)
        val = run_epoch(model,loaders['val'],device,amp,dtype,a.accum_steps)
        restore_rng(random_state)
        scheduler.step()
        row = dict(epoch=epoch,**{'train_'+k:v for k,v in train.items()},**{'val_'+k:v for k,v in val.items()},
                   train_seconds=train_seconds,clips_per_second=train['clips']/train_seconds,
                   images_per_second=24*train['clips']/train_seconds,
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if device.type=='cuda' else 0)
        append_csv(out/'metrics.csv',row)
        save_checkpoint(out/'last.pt',model,optimizer,scheduler,scaler,dict(epoch=epoch,identity=identity))
        print(json.dumps(row),flush=True)
    (out/'summary.json').write_text(json.dumps(dict(completed=end==a.epochs,last_epoch=end,metrics=row),indent=2))

if __name__=='__main__':
    main()
