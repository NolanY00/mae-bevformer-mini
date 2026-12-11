"""Versioned scene-isolated temporal manifest and calibrated image transforms."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from src.data.manifest import CAMERAS, SPLITS, resolve_image
from src.models.mae import as_hw


def transform(rotation, translation):
    from pyquaternion import Quaternion
    out = np.eye(4)
    out[:3, :3] = Quaternion(rotation).rotation_matrix
    out[:3, 3] = translation
    return out.tolist()


def validate_manifest(doc):
    if doc.get('schema') != 1 or doc.get('version') not in SPLITS:
        raise ValueError('Unsupported temporal manifest schema/version')
    from nuscenes.utils.splits import create_splits_scenes
    official = create_splits_scenes()
    train, val = SPLITS[doc['version']]
    allowed = {'train': set(official[train]), 'val': set(official[val])}
    seen, paths, scenes = set(), set(), {'train': set(), 'val': set()}
    for scene in doc['scenes']:
        name, split = scene['name'], scene['split']
        if name not in allowed[split] or name in scenes['train'] | scenes['val']:
            raise ValueError('Official split violation or duplicate scene')
        scenes[split].add(name)
        frames = scene['frames']
        rigid_transforms = []
        for i, f in enumerate(frames):
            if f['token'] in seen or len(f['cameras']) != 6:
                raise ValueError('Duplicate sample or incomplete cameras')
            seen.add(f['token'])
            if f['prev'] != (frames[i-1]['token'] if i else '') or f['next'] != (frames[i+1]['token'] if i+1 < len(frames) else ''):
                raise ValueError('Broken temporal links')
            if i and f['timestamp'] <= frames[i-1]['timestamp']:
                raise ValueError('Nonmonotonic sample time')
            if i and max(c['timestamp'] for c in frames[i-1]['cameras']) >= min(c['timestamp'] for c in f['cameras']):
                raise ValueError('Overlapping camera capture windows')
            for v, c in enumerate(f['cameras']):
                if c['name'] != CAMERAS[v] or c['path'] in paths:
                    raise ValueError('Camera order or image isolation violation')
                paths.add(c['path'])
                if i and c['timestamp'] <= frames[i-1]['cameras'][v]['timestamp']:
                    raise ValueError('Nonmonotonic camera time')
                for k, shape in [('intrinsics', (3,3)), ('camera_to_ego', (4,4)), ('ego_to_global', (4,4))]:
                    a = np.asarray(c[k])
                    if a.shape != shape or not np.isfinite(a).all():
                        raise ValueError('Invalid calibration')
                    if shape == (4,4):
                        rigid_transforms.append(a)
                if c['intrinsics'][0][0] <= 0 or c['intrinsics'][1][1] <= 0:
                    raise ValueError('Invalid focal length')
        if not rigid_transforms:
            raise ValueError('Empty scene')
        matrices = np.stack(rigid_transforms)
        rotations = matrices[:,:3,:3]
        if not np.allclose(matrices[:,3], [0,0,0,1]) or not np.allclose(rotations.transpose(0,2,1) @ rotations,np.eye(3),atol=1e-5) or not np.allclose(np.linalg.det(rotations),1):
            raise ValueError('Invalid rigid transform')
    if not all(scenes.values()) or scenes['train'] & scenes['val']:
        raise ValueError('Train/val isolation failed')


def iter_json_records(path):
    """Stream a JSON array without loading sweep/annotation tables into RAM."""
    decoder = json.JSONDecoder()
    with Path(path).open() as handle:
        buffer, started, eof = '', False, False
        while True:
            buffer = buffer.lstrip()
            if not started and buffer:
                if buffer[0] != '[':
                    raise ValueError('Expected JSON array')
                buffer, started = buffer[1:], True
                continue
            if started and buffer.startswith(']'):
                return
            if started and buffer.startswith(','):
                buffer = buffer[1:]
                continue
            if started and buffer:
                try:
                    record, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    if eof:
                        raise
                else:
                    yield record
                    buffer = buffer[end:]
                    continue
            if eof:
                raise ValueError('Truncated metadata array')
            chunk = handle.read(262144)
            eof = not chunk
            buffer += chunk


class KeyframeMetadata:
    """Only camera keyframes and their poses; no annotation or sweep retention."""
    def __init__(self, root, version):
        directory = Path(root) / version
        self.tables = {}
        for table in ('scene','sample','sensor','calibrated_sensor'):
            self.tables[table] = {r['token']:r for r in iter_json_records(directory / (table+'.json'))}
        for sample in self.tables['sample'].values():
            sample['data'] = {}
        cs = self.tables['calibrated_sensor']
        sensors = self.tables['sensor']
        selected = {}
        poses = set()
        for sd in iter_json_records(directory/'sample_data.json'):
            sensor = sensors[cs[sd['calibrated_sensor_token']]['sensor_token']]
            if sd['is_key_frame'] and sensor['channel'] in CAMERAS:
                sample = self.tables['sample'][sd['sample_token']]
                if sensor['channel'] in sample['data']:
                    raise ValueError('Duplicate camera keyframe')
                sample['data'][sensor['channel']] = sd['token']
                selected[sd['token']] = sd
                poses.add(sd['ego_pose_token'])
        self.tables['sample_data'] = selected
        self.tables['ego_pose'] = {r['token']:r for r in iter_json_records(directory/'ego_pose.json') if r['token'] in poses}
        self.scene = list(self.tables['scene'].values())

    def get(self, table, token):
        return self.tables[table][token]


def build_temporal_manifest(root, version, output):
    from nuscenes.utils.splits import create_splits_scenes
    root = Path(root).expanduser()
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    nusc = KeyframeMetadata(root, version)
    splits = create_splits_scenes()
    train, val = map(lambda key: set(splits[key]), SPLITS[version])
    if {s['name'] for s in nusc.scene} != train | val:
        raise ValueError('Incomplete official scene metadata')
    doc = {'schema': 1, 'version': version, 'scenes': []}
    for s in sorted(nusc.scene, key=lambda s: s['name']):
        frames, token, visited = [], s['first_sample_token'], set()
        while token:
            if token in visited:
                raise ValueError('Cyclic sample chain')
            visited.add(token)
            sample = nusc.get('sample', token)
            if sample['scene_token'] != s['token']:
                raise ValueError('Cross-scene sample link')
            cameras = []
            for name in CAMERAS:
                sd = nusc.get('sample_data', sample['data'][name])
                cs = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
                ego = nusc.get('ego_pose', sd['ego_pose_token'])
                sensor = nusc.get('sensor', cs['sensor_token'])
                if not sd['is_key_frame'] or sd['sample_token'] != token or sensor['channel'] != name:
                    raise ValueError('Invalid camera keyframe')
                if not resolve_image(root, sd['filename']).is_file():
                    raise FileNotFoundError(sd['filename'])
                cameras.append(dict(name=name, path=sd['filename'], timestamp=sd['timestamp'],
                    intrinsics=cs['camera_intrinsic'], camera_to_ego=transform(cs['rotation'], cs['translation']),
                    ego_to_global=transform(ego['rotation'], ego['translation'])))
            frames.append(dict(token=token, prev=sample['prev'], next=sample['next'], timestamp=sample['timestamp'], cameras=cameras))
            token = sample['next']
        if len(frames) != s['nbr_samples'] or frames[-1]['token'] != s['last_sample_token']:
            raise ValueError('Incomplete scene chain')
        doc['scenes'].append(dict(name=s['name'], split='train' if s['name'] in train else 'val', frames=frames))
    validate_manifest(doc)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(doc))
    return doc


def crop_resize_intrinsics(k, box, size):
    """PIL pixel-center convention; size is (height,width)."""
    left, top, right, bottom = box
    h, w = size
    if right <= left or bottom <= top or min(h,w) <= 0:
        raise ValueError('Invalid crop/resize')
    sx, sy = w/(right-left), h/(bottom-top)
    a = k.new_tensor([[sx,0,sx*(0.5-left)-0.5], [0,sy,sy*(0.5-top)-0.5], [0,0,1]])
    return a @ k


class MultiViewTemporalDataset(Dataset):
    def __init__(self, manifest, root, split, image_size=224, crop_fraction=1.0):
        doc = json.loads(Path(manifest).read_text())
        validate_manifest(doc)  # Always validate both splits BEFORE filtering.
        if split not in ('train','val') or not 0 < crop_fraction <= 1:
            raise ValueError('Invalid split/crop')
        self.root, self.size, self.crop_fraction = root, as_hw(image_size), crop_fraction
        self.clips = [(s['name'], s['frames'][i:i+4]) for s in doc['scenes'] if s['split'] == split for i in range(len(s['frames'])-3)]
        if not self.clips:
            raise ValueError('Empty clip split')

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        scene, frames = self.clips[index]
        images, ks, extrinsics, poses, times = [], [], [], [], []
        # Deterministic central crop, shared fraction across all cameras/times; no flips.
        for f in frames:
            for c in f['cameras']:
                with Image.open(resolve_image(self.root, c['path'])) as im:
                    im = im.convert('RGB')
                    w,h = im.size
                    cw,ch = max(1,round(w*self.crop_fraction)), max(1,round(h*self.crop_fraction))
                    l,t = (w-cw)//2,(h-ch)//2
                    box = (l,t,l+cw,t+ch)
                    im = im.crop(box).resize((self.size[1],self.size[0]), Image.Resampling.BICUBIC)
                    images.append(torch.from_numpy(np.array(im, dtype=np.float32)/255).permute(2,0,1))
                ks.append(crop_resize_intrinsics(torch.tensor(c['intrinsics'], dtype=torch.float32), box, self.size))
                extrinsics.append(torch.tensor(c['camera_to_ego'], dtype=torch.float32))
                # float64 avoids precision loss for global translations before relative transform.
                poses.append(torch.tensor(c['ego_to_global'], dtype=torch.float64))
                times.append(c['timestamp'])
        arrays = dict(images=torch.stack(images).reshape(4,6,3,*self.size),
            intrinsics=torch.stack(ks).reshape(4,6,3,3), camera_to_ego=torch.stack(extrinsics).reshape(4,6,4,4),
            ego_to_global=torch.stack(poses).reshape(4,6,4,4), timestamp=torch.tensor(times).reshape(4,6))
        return {'context': {k:v[:3] for k,v in arrays.items()}, 'future': {k:v[3:] for k,v in arrays.items()},
                'scene':scene, 'sample_tokens':[f['token'] for f in frames],
                'sample_timestamp':torch.tensor([f['timestamp'] for f in frames])}
