import csv
import sys
from types import ModuleType
from pathlib import Path
import json
from PIL import Image
import pytest
from src.data.manifest import CAMERAS, FIELDS, read_manifest, build_manifest
from src.data.dataset import CameraDataset


def test_dataset_scene_disjoint_and_reject_leakage(tmp_path):
    rows = []
    for i, split in enumerate(('train','val')):
        path = f'{split}.jpg'; Image.new('RGB',(20,10),(20,30,40)).save(tmp_path/path)
        rows.append(dict(scene_name=f'scene-{i}',sample_token=f'sample-{i}',camera_name='CAM_FRONT',timestamp=i,image_path=path,split=split))
    manifest = tmp_path/'manifest.csv'
    def write():
        with manifest.open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=FIELDS); writer.writeheader(); writer.writerows(rows)
    write()
    train, val = [CameraDataset(manifest,tmp_path,s,32) for s in ('train','val')]
    assert {r['scene_name'] for r in train.rows}.isdisjoint({r['scene_name'] for r in val.rows})
    assert train[0].shape == (3,32,32)
    assert 0 <= train[0].min() <= train[0].max() <= 1
    rows[1]['scene_name'] = rows[0]['scene_name']; write()
    with pytest.raises(ValueError,match='leakage'):
        read_manifest(manifest)


def test_manifest_full_decode_six_cameras_and_fail_closed(tmp_path,monkeypatch):
    # Fake devkit API, NOT actual nuScenes or an official split verification.
    root = tmp_path/'dataset'; (root/'v1.0-mini').mkdir(parents=True)
    (root/'v1.0-mini'/'sample.json').write_text('[]')
    scenes = [{'name':s,'token':s,'nbr_samples':1} for s in ('s1','s2')]
    tables = {'scene':{s['token']:s for s in scenes},'sample_data':{},'calibrated_sensor':{},'sensor':{}}
    samples = []
    for s in scenes:
        sample = {'token':s['token']+'-sample','scene_token':s['token'],'data':{}}
        for camera in CAMERAS:
            tok = sample['token']+'-'+camera; path = tok+'.jpg'
            Image.new('RGB',(20,10)).save(root/path)
            sample['data'][camera] = tok
            tables['sample_data'][tok] = dict(is_key_frame=True,sample_token=sample['token'],calibrated_sensor_token=camera,filename=path,width=20,height=10,timestamp=42)
            tables['calibrated_sensor'][camera] = {'sensor_token':camera}
            tables['sensor'][camera] = {'channel':camera,'modality':'camera'}
        samples.append(sample)
    class FakeNuScenes:
        def __init__(self,**kwargs): self.scene=scenes; self.sample=samples
        def get(self,table,token): return tables[table][token]
    for name in ('nuscenes','nuscenes.nuscenes','nuscenes.utils','nuscenes.utils.splits'):
        monkeypatch.setitem(sys.modules,name,ModuleType(name))
    sys.modules['nuscenes.nuscenes'].NuScenes=FakeNuScenes
    sys.modules['nuscenes.utils.splits'].create_splits_scenes=lambda: {'mini_train':['s1'],'mini_val':['s2']}
    out = tmp_path/'good'; stats=build_manifest(root,out)
    assert stats['images']=={'train':6,'val':6} and stats['anomaly_count']==0
    assert len(read_manifest(out/'manifest.csv'))==12
    assert len(list((out/'previews').glob('*.jpg')))==13
    (root/(samples[0]['data'][CAMERAS[0]]+'.jpg')).write_bytes(b'bad jpeg')
    bad=tmp_path/'bad'
    with pytest.raises(RuntimeError,match='Data validation failed'):
        build_manifest(root,bad)
    assert not (bad/'manifest.csv').exists()
    assert json.loads((bad/'stats.json').read_text())['anomaly_count']==1


def test_train_augmentation_crop_flip_and_reproducible(tmp_path):
    import numpy as np, torch
    # left half red, right half blue: flip and crops are visible in channel means
    a = np.zeros((90,160,3),dtype=np.uint8); a[:,:80,0]=255; a[:,80:,2]=255
    Image.fromarray(a).save(tmp_path/'x.jpg', quality=100)
    Image.fromarray(a).save(tmp_path/'v.jpg', quality=100)
    rows=[dict(scene_name='s',sample_token='t',camera_name='CAM_FRONT',timestamp=0,image_path='x.jpg',split='train'),
          dict(scene_name='v',sample_token='u',camera_name='CAM_FRONT',timestamp=0,image_path='v.jpg',split='val')]
    manifest=tmp_path/'manifest.csv'
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    plain=CameraDataset(manifest,tmp_path,'train',32)
    aug=CameraDataset(manifest,tmp_path,'train',32,augment=True)
    torch.manual_seed(0); x1=[aug[0] for _ in range(20)]
    torch.manual_seed(0); x2=[aug[0] for _ in range(20)]
    assert all(torch.equal(p,q) for p,q in zip(x1,x2))            # seeded -> reproducible
    assert all(x.shape==(3,32,32) and 0<=x.min()<=x.max()<=1 for x in x1)
    assert len({tuple(x.flatten()[:64].tolist()) for x in x1})>1   # actually random
    assert any(x[2,:,:4].mean()>0.8 for x in x1)                   # some flipped (blue on left)
    assert torch.equal(plain[0],plain[0]) and plain[0][0,:,:4].mean()>0.8  # no aug: deterministic, red left
    for _ in range(200):
        l,t,r,b=aug.crop_box(1600,900)
        assert 0<=l<r<=1600 and 0<=t<b<=900
        assert 0.19*1600*900 <= (r-l)*(b-t) <= 1600*900
        assert 1600/900*0.74 <= (r-l)/(b-t) <= 1600/900*1.35
