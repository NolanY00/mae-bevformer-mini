import argparse
import json
from pathlib import Path
import torch
from src.models.mae import SmallMAE
from src.training.utils import get_device, seed_all

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/mini.json')
    p.add_argument('--device', default='auto')
    a = p.parse_args()
    seed_all(42)
    device = get_device(a.device)
    model = SmallMAE(**json.loads(Path(a.config).read_text())['model']).to(device)
    images = torch.rand(2, 3, *model.image_size, device=device)
    loss, pred, mask = model(images)
    loss.backward()
    assert torch.isfinite(loss) and loss > 0
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
    assert torch.equal(model.unpatchify(model.patchify(images)), images)
    print({'device': str(device), 'parameters': sum(p.numel() for p in model.parameters()),
           'loss': loss.item(), 'prediction': list(pred.shape), 'masked_per_image': mask.sum(1).tolist(),
           'gradients_finite': True, 'patch_roundtrip_exact': True})
