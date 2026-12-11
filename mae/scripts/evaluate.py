import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from src.data.dataset import CameraDataset
from src.models.mae import SmallMAE
from src.training.utils import get_device
from src.evaluation.reconstruction import evaluate

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, help='trusted local checkpoint only')
    p.add_argument('--data-root', default='~/data/nuscenes')
    p.add_argument('--manifest', default='runs/data/manifest.csv')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='auto')
    p.add_argument('--workers', type=int, default=0)
    a = p.parse_args()
    device = get_device(a.device)
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    state = torch.load(Path(a.checkpoint).expanduser(), map_location='cpu', weights_only=False)
    identity = state['metadata']['identity']
    m, t = identity['config']['model'], identity['config']['train']
    model = SmallMAE(**m).to(device)
    model.load_state_dict(state['model'], strict=True)
    split = 'train' if identity['overfit'] else 'val'
    manifest = Path(a.manifest).expanduser()
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != identity['data']['manifest_sha256']:
        raise ValueError('Manifest differs from training checkpoint')
    dataset = CameraDataset(manifest, a.data_root, split, m['image_size'])
    if identity['overfit']:
        dataset = Subset(dataset, list(range(identity['eval_count'])))
    loader = DataLoader(dataset, batch_size=t['batch_size'], shuffle=False, num_workers=a.workers, pin_memory=device.type=='cuda')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    result = evaluate(model, loader, device, t['seed']+1000, out/'reconstruction.png', t['viz_count'])
    result.update({'split':'held_in_train' if identity['overfit'] else 'val',
                   'norm_pix_loss':m['norm_pix_loss'],'oracle_stats_visualization':m['norm_pix_loss'],
                   'checkpoint_epoch':state['metadata']['epoch']})
    (out/'evaluation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
