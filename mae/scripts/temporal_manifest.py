import argparse
from src.spatiotemporal.data import build_temporal_manifest

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='~/data/nuscenes')
    p.add_argument('--version', choices=['v1.0-mini','v1.0-trainval'], default='v1.0-mini')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    doc = build_temporal_manifest(a.root,a.version,a.out)
    print({split:sum(max(0,len(s['frames'])-3) for s in doc['scenes'] if s['split']==split) for split in ['train','val']})
