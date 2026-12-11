"""Build keyframe camera manifest using the official nuScenes scene split (mini or trainval)."""
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
import json
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

CAMERAS = ('CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT', 'CAM_BACK',
           'CAM_BACK_LEFT', 'CAM_FRONT_LEFT')
FIELDS = ('scene_name', 'sample_token', 'camera_name', 'timestamp', 'image_path', 'split')
# version -> (official train split key, official val split key) in nuscenes.utils.splits
SPLITS = {'v1.0-mini': ('mini_train', 'mini_val'), 'v1.0-trainval': ('train', 'val')}


def decode_check(job):#检查图像能否完整解码
    """Fully decode one image (not just the header); return None if OK, else (index, error, detail)."""
    index, path, width, height = job
    try:
        with Image.open(path) as im:
            im.load()
            if im.mode != 'RGB' or im.size != (width, height):
                raise ValueError(f'image mode/size mismatch: {im.mode} {im.size}')
        return None
    except (FileNotFoundError, OSError, ValueError) as exc:
        return index, type(exc).__name__, str(exc)


def validate_rows(rows):#检查重复数据和Scene Leakage
    scenes = {'train': set(), 'val': set()} 
    keys, paths = set(), set()
    for r in rows:
        split = r['split']
        if split not in scenes or r['camera_name'] not in CAMERAS:
            raise ValueError(f'Invalid split/camera: {r}')
        if not r['scene_name'] or not r['sample_token'] or not r['image_path']:
            raise ValueError(f'Empty required field: {r}')
        int(r['timestamp'])
        scenes[split].add(r['scene_name'])
        key = (r['sample_token'], r['camera_name'])
        if key in keys or r['image_path'] in paths:
            raise ValueError(f'Duplicate sample/camera or image path: {r}')
        keys.add(key)
        paths.add(r['image_path'])
    overlap = scenes['train'] & scenes['val']
    if overlap:
        raise ValueError(f'Train/val scene leakage: {sorted(overlap)}')
    if not all(scenes.values()):
        raise ValueError('Both train and val must be nonempty')
    return scenes


def read_manifest(path):  #读取已经生成的CSV
    path = Path(path)
    report = path.parent / 'stats.json'
    if report.exists():
        stats = json.loads(report.read_text())
        if stats.get('status') != 'verified' or stats.get('anomaly_count') != 0:
            raise ValueError(f'Data inspection is incomplete or failed: {report}')
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f'Missing manifest columns: {FIELDS}')
        rows = list(reader)
    validate_rows(rows)
    return rows


def resolve_image(root, name): #解析和检查图像路径
    root = Path(root).expanduser().resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Image outside dataset root: {name}')
    return path


def save_previews(rows, root, out): #生成六相机预览图
    # Select two complete keyframes, prioritizing different scenes.
    groups = defaultdict(list)
    for r in rows:
        groups[(r['scene_name'], r['sample_token'])].append(r)
    complete = [g for g in groups.values() if len(g) == len(CAMERAS)]
    if len(complete) < 2:
        raise ValueError('Need two complete six-camera keyframes for previews')
    first = complete[0]
    second = next((g for g in complete[1:] if g[0]['scene_name'] != first[0]['scene_name']), complete[1])
    out.mkdir(parents=True, exist_ok=True)
    sheet = Image.new('RGB', (3 * 400, 4 * 260), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(first + second):
        with Image.open(resolve_image(root, r['image_path'])) as im:
            thumb = ImageOps.contain(im.convert('RGB'), (400, 230))
        thumb.save(out / f'{i:02d}_{r["camera_name"]}.jpg', quality=92)
        x, y = (i % 3) * 400, (i // 3) * 260
        sheet.paste(thumb, (x + (400 - thumb.width) // 2, y))
        draw.text((x + 5, y + 232), f'{r["scene_name"]} | {r["camera_name"]}', fill='black')
    sheet.save(out / 'contact_sheet.jpg', quality=92)


def build_manifest(root, out, version='v1.0-mini', workers=None): #核心函数，构建完整数据索引
    root, out = Path(root).expanduser().resolve(), Path(out).expanduser() 
    out.mkdir(parents=True, exist_ok=True)
    report = out / 'stats.json'
    report.write_text(json.dumps({'status':'pending','version':version,'root':str(root)}, indent=2))#安全检查机制
    if version not in SPLITS:
        raise ValueError(f'Unsupported version {version}; expected one of {sorted(SPLITS)}')
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes
    if not (root / version / 'sample.json').is_file():
        raise FileNotFoundError(f'Expected {root}/{version}/sample.json; check extraction/root')
    nusc = NuScenes(version=version, dataroot=str(root), verbose=False) #加载nuScenes的metadata，并建立查询接口
    official = create_splits_scenes()
    train, val = set(official[SPLITS[version][0]]), set(official[SPLITS[version][1]])
    if train & val:
        raise ValueError('Official scene split overlap') #交集必须为空
    expected = train | val #并集所有预期场景
    actual = {s['name'] for s in nusc.scene}
    split_by_scene = {s: 'train' for s in train} | {s: 'val' for s in val}
    rows, anomalies = [], []
    sizes, counts, sample_counts = Counter(), Counter(), Counter()
    samples_by_scene = Counter()
    seen_slots, jobs = set(), []
    for sample in nusc.sample: #关键帧记录
        name = nusc.get('scene', sample['scene_token'])['name'] 
        if name not in split_by_scene:
            anomalies.append({'scene': name, 'error': 'unknown_scene'})
            continue
        split = split_by_scene[name]
        sample_counts[split] += 1
        samples_by_scene[name] += 1
        for camera in CAMERAS:
            ctx = {'scene_name': name, 'sample_token': sample['token'], 'camera_name': camera}
            try:
                sd = nusc.get('sample_data', sample['data'][camera]) #对应相机的Sample Data Token
                if not sd['is_key_frame'] or sd['sample_token'] != sample['token']:
                    raise ValueError('sample_data is not the expected keyframe')
                sensor = nusc.get('sensor', nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])['sensor_token'])
                if sensor['channel'] != camera or sensor['modality'] != 'camera':
                    raise ValueError('camera channel/modality mismatch')
                path = resolve_image(root, sd['filename'])
                if not path.is_file():
                    raise FileNotFoundError(str(path))
                slot = (sample['token'], camera)
                if slot in seen_slots:
                    raise ValueError('duplicate sample/camera')
                seen_slots.add(slot)
                rows.append({**ctx, 'timestamp': sd['timestamp'], 'image_path': path.relative_to(root).as_posix(), 'split': split})
                jobs.append((len(rows) - 1, str(path), sd['width'], sd['height']))
            except (KeyError, FileNotFoundError, OSError, ValueError) as exc:
                anomalies.append({**ctx, 'error': type(exc).__name__, 'detail': str(exc)})
    # Full decode of every image (not just the header), in parallel processes.
    workers = workers or min(32, os.cpu_count() or 1)
    print(f'Decoding {len(jobs)} images with {workers} processes...', flush=True)
    with ProcessPoolExecutor(workers) as pool:
        failed = {r[0]: r for r in pool.map(decode_check, jobs, chunksize=256) if r is not None}
    for index, error, detail in failed.values():
        r = rows[index]
        anomalies.append({k: r[k] for k in ('scene_name', 'sample_token', 'camera_name')} | {'error': error, 'detail': detail})
    for index, _, w, h in jobs:
        if index not in failed:
            sizes[f'{w}x{h}'] += 1
            counts[rows[index]['split']] += 1
    rows = [r for i, r in enumerate(rows) if i not in failed]
    for scene in nusc.scene:
        if samples_by_scene[scene['name']] != scene['nbr_samples']:
            anomalies.append({'scene': scene['name'], 'error': 'sample_count_mismatch'})
    if actual != expected:
        anomalies.append({'error': 'scene_set_mismatch', 'missing': sorted(expected-actual), 'unexpected': sorted(actual-expected)})
    try:
        scenes = validate_rows(rows)
        if scenes['train'] != train or scenes['val'] != val:
            raise ValueError(f'Manifest does not contain all official {version} split scenes')
    except ValueError as exc:
        anomalies.append({'error': 'manifest_validation', 'detail': str(exc)})
    stats = {'status': 'failed' if anomalies else 'pending', 'version': version, 'root': str(root), 'samples': dict(sample_counts),
             'images': dict(counts), 'total_images': len(rows),
             'scenes': {k: len({r['scene_name'] for r in rows if r['split'] == k}) for k in ('train','val')},
             'image_sizes': dict(sizes), 'anomaly_count': len(anomalies),
             'anomalies_by_type': dict(Counter(a['error'] for a in anomalies)), 'anomalies': anomalies}
    report.write_text(json.dumps(stats, indent=2), encoding='utf-8')
    if anomalies:
        print(json.dumps({k:v for k,v in stats.items() if k != 'anomalies'}, indent=2))
        raise RuntimeError(f'Data validation failed; see {out}/stats.json. No new manifest published.')
    rows.sort(key=lambda r: (r['split'], r['scene_name'], r['timestamp'], r['camera_name']))
    save_previews(rows, root, out / 'previews')
    tmp = out / 'manifest.csv.tmp'
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / 'manifest.csv')
    stats['status'] = 'verified'
    report.write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in stats.items() if k != 'anomalies'}, indent=2))
    print('Manifest verified:', out / 'manifest.csv')
    return stats
