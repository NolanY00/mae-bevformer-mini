import argparse
import importlib
from pathlib import Path
import platform
import sys

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='~/data/nuscenes')
    p.add_argument('--require-gpu', action='store_true')
    a = p.parse_args()
    print('Python:', sys.version, '\nExecutable:', sys.executable, '\nPlatform:', platform.platform())
    failed = []
    for name in ('torch', 'torchvision', 'numpy', 'PIL', 'pytest', 'nuscenes'):
        try:
            mod = importlib.import_module(name)
            print(name, getattr(mod, '__version__', 'import OK'))
        except Exception as exc:
            print(name, 'ERROR:', repr(exc))
            failed.append(name)
    import torch
    print('Torch CUDA build:', torch.version.cuda, 'CUDA available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print('GPU', i, torch.cuda.get_device_name(i), 'VRAM GiB:', round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2))
        print('CUDA smoke:', (torch.ones(2, device='cuda') * 2).tolist())
        print('bf16 support:', torch.cuda.is_bf16_supported())
    elif a.require_gpu:
        failed.append('CUDA unavailable')
    root = Path(a.data_root).expanduser()
    for path in (root, root / 'v1.0-mini' / 'sample.json', root / 'samples'):
        print(path, 'OK' if path.exists() else 'MISSING')
        if not path.exists():
            failed.append(str(path))
    if failed:
        raise SystemExit(f'Environment check failed: {failed}; no packages changed.')
