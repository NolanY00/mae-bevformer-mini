#!/usr/bin/env python3
"""Extract predictions for selected val scenes from each run's eval_last/results_nusc.json
(global frame, ~830 MB) and cache them as a small pkl.

Usage: python viz/extract_preds.py --scenes scene-0103 scene-0276 --min-score 0.05
"""
import argparse, json, os, pickle
from nuscenes.nuscenes import NuScenes

ARMS = {
    'r50_imagenet':     'work_dir/nus_r50_imagenet_e12',
    'vits_random':      'work_dir/nus_vits_random_e12',
    'vits_mae_ours':    'work_dir/nus_vits_mae_e12',
    'vitb_mae_official': 'work_dir/nus_vitb_official_mae_e12',
}


def scene_samples(nusc, name):
    s = next(s for s in nusc.scene if s['name'] == name)
    toks, t = [], s['first_sample_token']
    while t:
        toks.append(t)
        t = nusc.get('sample', t)['next']
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', nargs='+', required=True)
    ap.add_argument('--data-root', default='~/data/nuscenes')
    ap.add_argument('--min-score', type=float, default=0.05)
    ap.add_argument('--out', default='viz/cache/preds.pkl')
    a = ap.parse_args()
    nusc = NuScenes('v1.0-trainval', os.path.expanduser(a.data_root), verbose=False)
    scenes = {n: scene_samples(nusc, n) for n in a.scenes}
    wanted = {t for v in scenes.values() for t in v}
    cache = {'scenes': scenes, 'preds': {}}
    if os.path.exists(a.out):                       # 增量：保留已有场景
        old = pickle.load(open(a.out, 'rb'))
        cache['scenes'] = {**old['scenes'], **scenes}
        cache['preds'] = old['preds']
    for arm, d in ARMS.items():
        path = os.path.join(d, 'eval_last', 'results_nusc.json')
        print('loading', path, flush=True)
        res = json.load(open(path))['results']
        keep = cache['preds'].setdefault(arm, {})
        for t in wanted:
            keep[t] = [b for b in res[t] if b['detection_score'] >= a.min_score]
        del res
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pickle.dump(cache, open(a.out, 'wb'))
    print('saved', a.out, {k: sum(len(v) for v in p.values()) for k, p in cache['preds'].items()})


if __name__ == '__main__':
    main()
