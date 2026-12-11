import argparse
from src.data.manifest import build_manifest

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='~/data/nuscenes')
    p.add_argument('--version', default='v1.0-mini', choices=['v1.0-mini', 'v1.0-trainval'])
    p.add_argument('--out', default='runs/data', help='use a separate directory per version, e.g. runs/data_trainval')
    p.add_argument('--workers', type=int, help='decode-check processes (default min(32, cpu count))')
    a = p.parse_args()
    build_manifest(a.data_root, a.out, a.version, a.workers)
