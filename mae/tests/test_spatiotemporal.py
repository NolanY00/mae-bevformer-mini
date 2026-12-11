import copy
import json
import pytest
import torch
import os
from src.spatiotemporal.data import crop_resize_intrinsics, validate_manifest, MultiViewTemporalDataset
from src.spatiotemporal.model import SharedMAEEncoder, MultiViewSSL, make_masks, project, GeometryFusion, latent_loss

CFG = dict(image_size=32,patch_size=8,encoder_embed_dim=24,encoder_depth=1,encoder_num_heads=3,decoder_embed_dim=16,decoder_depth=1,decoder_num_heads=4)


def frames(t,offset=0):
    # Camera points down onto ground from z=4 (proper 180 degree x rotation).
    ex = torch.eye(4).repeat(1,t,6,1,1)
    ex[...,1,1] = -1
    ex[...,2,2] = -1
    ex[...,2,3] = 4
    return dict(images=torch.rand(1,t,6,3,32,32),
        intrinsics=torch.tensor([[8.,0,15.5],[0,8.,15.5],[0,0,1.]]).repeat(1,t,6,1,1),
        camera_to_ego=ex,ego_to_global=torch.eye(4,dtype=torch.float64).repeat(1,t,6,1,1),
        timestamp=(torch.arange(offset,offset+t)*500000).reshape(1,t,1).expand(1,t,6))


def test_projection_and_ego_motion():
    f = frames(1)
    reference = torch.eye(4).unsqueeze(0)
    points = torch.tensor([[0.,0,0,1],[1,0,0,1],[0,0,5,1]])
    uv,z = project(points,f['intrinsics'],f['camera_to_ego'],f['ego_to_global'],reference)
    torch.testing.assert_close(uv[0,0,0,:2],torch.tensor([[15.5,15.5],[17.5,15.5]]))
    assert z[0,0,0,2]<0
    f['ego_to_global'][...,0,3] = 1
    uv2,_ = project(points,f['intrinsics'],f['camera_to_ego'],f['ego_to_global'],reference)
    torch.testing.assert_close(uv2[...,:2,0],uv[...,:2,0]-2)
    # Common world transform must cancel.
    reference[:,0,3] += 1000000
    f['ego_to_global'][...,0,3] += 1000000
    uv3,_ = project(points,f['intrinsics'],f['camera_to_ego'],f['ego_to_global'],reference)
    torch.testing.assert_close(uv2,uv3)


def test_intrinsics_crop_resize():
    k = torch.tensor([[100.,0,50],[0,100,40],[0,0,1]])
    adjusted = crop_resize_intrinsics(k,(10,20,90,60),(80,160))
    p = torch.tensor([.1,.2,1.])
    uv = k@p
    expected = (uv[:2]-torch.tensor([10.,20.])+.5)*2-.5
    torch.testing.assert_close((adjusted@p)[:2],expected)


def test_masks_and_full_features(tmp_path):
    mask,drop = make_masks(4,3,6,16,'cpu',spatial=0,tube=.7,view=0)
    assert torch.equal(mask[:,0],mask[:,1]) and torch.equal(mask[:,1],mask[:,2])
    mask,drop = make_masks(4,3,6,16,'cpu',spatial=0,tube=0,view=.9)
    assert mask[drop.expand_as(mask)].all()
    enc = SharedMAEEncoder(CFG)
    images = torch.rand(2,3,32,32)
    assert enc(images).shape == (2,17,24)
    path = tmp_path/'backbone.pt'
    torch.save({'model':enc.mae.state_dict()},path)
    other = SharedMAEEncoder(CFG,path)
    torch.testing.assert_close(enc(images),other(images))
    mask = torch.zeros(2,16,dtype=torch.bool)
    mask[:,0] = True
    changed = images.clone()
    changed[:,:,:8,:8] += 20
    torch.testing.assert_close(enc(images,mask),enc(changed,mask))


def test_fusion_validity_and_gradients():
    fusion = GeometryFusion(24,grid=4,extent=4)
    f = frames(1)
    x = torch.ones(1,1,6,16,24,requires_grad=True)
    y,valid,cvalid = fusion(x,f,f['ego_to_global'][:,0,0],(32,32),(4,4))
    assert valid.all() and cvalid.all() and torch.isfinite(y).all()
    y.square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    dropped = torch.ones(1,1,6,1,dtype=torch.bool)
    y,valid,_ = fusion(x,f,f['ego_to_global'][:,0,0],(32,32),(4,4),dropped)
    assert not valid.any() and (y==0).all()


def test_no_future_leak_teacher_frozen_and_gradients():
    torch.manual_seed(10)
    m = MultiViewSSL(CFG,grid=4,extent=4)
    m.train()
    assert not m.teacher.training
    context,future = frames(3),frames(1,3)
    future['images'].requires_grad_()
    rng = torch.get_rng_state()
    a = m(context,future)
    altered = dict(future,images=future['images']+10)
    torch.set_rng_state(rng)
    b = m(context,altered)
    torch.testing.assert_close(a['prediction'],b['prediction'])
    assert a['future'] != b['future']
    a['loss'].backward()
    assert future['images'].grad is None
    assert all(p.grad is None for p in m.teacher.parameters())
    for module in [m.encoder,m.fusion,m.temporal,m.predictor]:
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters())
        assert all(torch.isfinite(p.grad).all() for p in module.parameters() if p.grad is not None)
    with pytest.raises(ValueError):
        m(context,frames(1,1))
    assert latent_loss(a['prediction'],a['prediction'],torch.ones(1,16,dtype=torch.bool))==0


def test_real_mini_index_and_isolation():
    from pathlib import Path
    path = Path('runs/temporal_data_mini/manifest.json')
    if not path.exists():
        pytest.skip('Build real Mini manifest first')
    doc = json.loads(path.read_text())
    validate_manifest(doc)
    broken = copy.deepcopy(doc)
    broken['scenes'][0]['split'] = 'val' if broken['scenes'][0]['split']=='train' else 'train'
    with pytest.raises(ValueError):
        validate_manifest(broken)
    broken = copy.deepcopy(doc)
    broken['scenes'][0]['frames'][1]['prev'] = 'wrong'
    with pytest.raises(ValueError):
        validate_manifest(broken)
    ds = MultiViewTemporalDataset(path,os.path.expanduser(os.environ.get('NUSCENES_ROOT', '~/data/nuscenes')),'train',32)
    vs = MultiViewTemporalDataset(path,os.path.expanduser(os.environ.get('NUSCENES_ROOT', '~/data/nuscenes')),'val',32)
    assert not {s for s,_ in ds.clips} & {s for s,_ in vs.clips}
    for scene,frames_ in ds.clips+vs.clips:
        assert len(frames_)==4
        assert all(frames_[i]['next']==frames_[i+1]['token'] for i in range(3))
    sample = ds[0]
    assert sample['context']['images'].shape==(3,6,3,32,32)
    assert sample['future']['images'].shape==(1,6,3,32,32)
    assert (sample['context']['images']>=0).all() and (sample['context']['images']<=1).all()


def test_all_invalid_temporal_is_finite():
    from src.spatiotemporal.model import TemporalTransformer
    m = TemporalTransformer(24,3)
    x = torch.randn(2,3,16,24,requires_grad=True)
    y = m(x,torch.zeros(2,3,16,dtype=torch.bool),torch.arange(3).expand(2,-1))
    assert torch.isfinite(y).all() and (y==0).all()
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_epoch_resume_exact_and_accumulation_tail(tmp_path):
    from scripts.train_temporal import run_epoch
    from src.training.utils import save_checkpoint,load_checkpoint,seed_all
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(1.))
        def forward(self,context,future):
            loss = ((self.w*context['images']-future['images'])**2).mean()
            return {k:loss for k in ('loss','reconstruction','future','persistence','matched_future')} | dict(valid_count=torch.tensor(1),persistence_count=torch.tensor(1))
    loader = [{'context':dict(images=torch.tensor([float(i)])), 'future':dict(images=torch.tensor([0.]))} for i in (1,2,3)]
    device = torch.device('cpu')
    m = Tiny()
    opt = torch.optim.SGD(m.parameters(),lr=.1)
    run_epoch(m,loader,device,'off',torch.float32,2,opt)
    # Gradient clipping to 1 makes two updates, including the incomplete last group.
    assert m.w.item()==pytest.approx(.8)
    scheduler = torch.optim.lr_scheduler.ConstantLR(opt,factor=1.)
    scaler = torch.amp.GradScaler('cuda',enabled=False)
    seed_all(12)
    save_checkpoint(tmp_path/'last.pt',m,opt,scheduler,scaler,{'epoch':1})
    expected_random = torch.rand(3)
    run_epoch(m,loader,device,'off',torch.float32,2,opt)
    expected = m.w.detach().clone()
    fresh = Tiny()
    fresh_opt = torch.optim.SGD(fresh.parameters(),lr=.1)
    fresh_scheduler = torch.optim.lr_scheduler.ConstantLR(fresh_opt,factor=1.)
    load_checkpoint(tmp_path/'last.pt',fresh,fresh_opt,fresh_scheduler,scaler,restore_random=True)
    torch.testing.assert_close(torch.rand(3),expected_random)
    run_epoch(fresh,loader,device,'off',torch.float32,2,fresh_opt)
    torch.testing.assert_close(fresh.w,expected)


def test_streaming_metadata(tmp_path):
    from src.spatiotemporal.data import iter_json_records
    records = [{'token':str(i),'payload':'x'*300000} for i in range(3)]
    path = tmp_path/'table.json'
    path.write_text(json.dumps(records))
    assert list(iter_json_records(path))==records
    path.write_text('[{"bad":')
    with pytest.raises((ValueError,json.JSONDecodeError)):
        list(iter_json_records(path))


def test_grid_sample_pixel_centers():
    fusion = GeometryFusion(1,grid=1,extent=0)
    fusion.output = torch.nn.Identity()
    fusion.points.copy_(torch.tensor([[1.,0,0,1]]))
    f = frames(1)
    # u=17.5, between feature centers 11.5 and 19.5 => interpolated column 1.75.
    features = torch.arange(4.).expand(4,4).reshape(1,1,1,16,1).expand(1,1,6,16,1)
    y,valid,_ = fusion(features,f,f['ego_to_global'][:,0,0],(32,32),(4,4))
    torch.testing.assert_close(y,torch.tensor([[[[1.75]]]]))
    assert valid.all()


def test_pretrained_mini_trainval_leakage_rejected(tmp_path):
    import csv
    import hashlib
    from scripts.train_temporal import audit_backbone
    from src.data.manifest import FIELDS
    source = tmp_path/'source.csv'
    with source.open('w') as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        for i,(scene,split) in enumerate([('scene-0553','train'),('scene-0103','val')]):
            writer.writerow(dict(scene_name=scene,split=split,sample_token=str(i),camera_name='CAM_FRONT',timestamp=i,image_path=f'{i}.jpg'))
    ckpt = tmp_path/'model.pt'
    torch.save({'metadata':{'identity':{'data':{'manifest_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}}}},ckpt)
    target = tmp_path/'target.json'
    target.write_text(json.dumps({'scenes':[{'name':'scene-0553','split':'val'}]}))
    with pytest.raises(ValueError,match='pretraining leaks'):
        audit_backbone(ckpt,source,target)
    target.write_text(json.dumps({'scenes':[{'name':'scene-0103','split':'val'}]}))
    audit_backbone(ckpt,source,target)
    source.write_text(source.read_text()+'\n')
    with pytest.raises(ValueError,match='provenance'):
        audit_backbone(ckpt,source,target)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_bf16_forward_backward():
    if not torch.cuda.is_bf16_supported():
        pytest.skip('BF16 unsupported')
    m = MultiViewSSL(CFG,grid=4,extent=4).cuda()
    context = {k:v.cuda() for k,v in frames(3).items()}
    future = {k:v.cuda() for k,v in frames(1,3).items()}
    with torch.autocast('cuda',dtype=torch.bfloat16):
        out = m(context,future)
    assert torch.isfinite(out['loss'])
    out['loss'].backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
