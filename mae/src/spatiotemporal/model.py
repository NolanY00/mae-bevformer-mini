"""Calibrated ground-plane SSL baseline, not a reproduction of MIM4D/J EPA."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from src.models.mae import SmallMAE


def make_masks(b, t, v, l, device, spatial=.3, tube=.3, view=.15):
    if any(not 0 <= x < 1 for x in (spatial,tube,view)):
        raise ValueError('Mask probabilities must lie in [0,1)')
    masks = torch.rand(b,t,v,l,device=device) < spatial
    masks |= (torch.rand(b,1,v,l,device=device) < tube).expand_as(masks)
    dropped = torch.rand(b,1,v,1,device=device) < view
    dropped[:,:,0] = False  # Keep at least one camera throughout each clip.
    masks |= dropped.expand_as(masks)
    masks[:,:,0,0] = False
    if spatial+tube+view > 0:
        masks[:,:,0,-1] = True
    return masks, dropped.expand(b,t,v,1)


class SharedMAEEncoder(nn.Module):
    def __init__(self, config, checkpoint=None):
        super().__init__()
        self.mae = SmallMAE(**config)
        if checkpoint:
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)
            self.mae.load_state_dict(state['model'], strict=True)
        self.hidden_token = nn.Parameter(torch.zeros(1,1,config['encoder_embed_dim']))

    def forward(self, images, mask=None):
        """Dense complete-image tokens; masked pixels removed BEFORE attention."""
        m = self.mae
        m._validate_images(images)
        x = m.patch_embed(images).flatten(2).transpose(1,2)
        if mask is not None:
            x = torch.where(mask[...,None], self.hidden_token.to(x.dtype), x)
        x = x + m.encoder_pos[:,1:].to(x.dtype)
        cls = (m.cls_token+m.encoder_pos[:,:1]).to(x.dtype).expand(x.shape[0],-1,-1)
        x = torch.cat([cls,x],1)
        for block in m.encoder:
            x = block(x)
        return m.encoder_norm(x)


def project(points, intrinsics, camera_to_ego, ego_to_global, reference):
    """Reference ego points -> camera pixels. Pose maps ego to global; extrinsics camera to ego."""
    # Disable AMP for geometric inverses and projection; subtract global translations in fp64.
    with torch.autocast(device_type=intrinsics.device.type, enabled=False):
        relative = torch.linalg.inv(ego_to_global.double()) @ reference[:,None,None].double()
        camera = torch.linalg.inv(camera_to_ego.float()) @ relative.float()
        xyz = torch.einsum('btvij,nj->btvni', camera, points.float())[...,:3]
        uvz = torch.einsum('btvij,btvnj->btvni', intrinsics.float(), xyz)
        uv = uvz[...,:2]/uvz[...,2:].clamp_min(1e-6)
    return uv, xyz[...,2]


class GeometryFusion(nn.Module):
    def __init__(self, dim, grid=8, extent=32.):
        super().__init__()
        y,x = torch.meshgrid(torch.linspace(-extent,extent,grid),torch.linspace(-extent,extent,grid),indexing='ij')
        self.register_buffer('points',torch.stack([x.flatten(),y.flatten(),torch.zeros(grid*grid),torch.ones(grid*grid)],-1))
        self.output = nn.Sequential(nn.Linear(dim,dim), nn.LayerNorm(dim))

    def forward(self, features, meta, reference, image_size, grid_hw, dropped=None):
        """image_size, grid_hw: (H, W) of the images and of the token grid."""
        b,t,v,l,d = features.shape
        gh,gw = grid_hw
        if gh*gw != l:
            raise ValueError('Token grid does not match feature length')
        uv,z = project(self.points, meta['intrinsics'],meta['camera_to_ego'],meta['ego_to_global'],reference)
        # Feature cells are centered at (p-1)/2 + p*i. align_corners=False respects those centers.
        grid = 2*(uv+.5)/uv.new_tensor([image_size[1],image_size[0]])-1
        valid = (z>1e-4) & (grid.abs()<=1).all(-1) & torch.isfinite(grid).all(-1)
        if dropped is not None:
            valid &= ~dropped
        with torch.autocast(device_type=features.device.type, enabled=False):
            maps = features.float().reshape(b*t*v,gh,gw,d).permute(0,3,1,2)
            sampled = F.grid_sample(maps,grid.reshape(b*t*v,-1,1,2),align_corners=False,padding_mode='zeros')
            sampled = sampled.squeeze(-1).transpose(1,2).reshape(b,t,v,-1,d)
            fused = (sampled*valid[...,None]).sum(2)/valid.sum(2).clamp_min(1)[...,None]
        spatial_valid = valid.any(2)
        return self.output(fused)*spatial_valid[...,None], spatial_valid, valid


class TemporalTransformer(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.time = nn.Linear(1,dim)
        self.block = nn.TransformerEncoderLayer(dim,heads,dim*2,dropout=0.,batch_first=True,norm_first=True)

    def forward(self, x, valid, timestamp):
        b,t,n,d = x.shape
        seconds = ((timestamp-timestamp[:,-1:]).float()/1e6).unsqueeze(-1)
        x = x+self.time(seconds)[:,:,None]
        x = x.permute(0,2,1,3).reshape(b*n,t,d)
        pad = ~valid.permute(0,2,1).reshape(b*n,t)
        absent = pad.all(1)
        # Avoid all-masked attention NaNs; suppress output at unsupported anchors afterwards.
        pad = pad.clone()
        pad[absent,-1] = False
        x = self.block(x,src_key_padding_mask=pad)[:,-1].reshape(b,n,d)
        return x*valid.any(1)[...,None]


class FutureLatentPredictor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,2*dim),nn.GELU(),nn.Linear(2*dim,dim))

    def forward(self,x):
        return self.net(x)


def latent_loss(pred, target, valid):
    error = (F.normalize(pred.float(),dim=-1)-F.normalize(target.detach().float(),dim=-1)).square().sum(-1)
    return (error*valid).sum()/valid.sum().clamp_min(1)


class MultiViewSSL(nn.Module):
    def __init__(self, mae_config, checkpoint=None, grid=8, extent=32., masking=None, future_weight=1.):
        super().__init__()
        d = mae_config['encoder_embed_dim']
        self.encoder = SharedMAEEncoder(mae_config,checkpoint)
        self.fusion = GeometryFusion(d,grid,extent)
        self.temporal = TemporalTransformer(d,mae_config['encoder_num_heads'])
        self.predictor = FutureLatentPredictor(d)
        self.teacher = copy.deepcopy(self.encoder).requires_grad_(False).eval()
        # Teacher targets stay in the frozen backbone space: geometric averaging, no learned projection.
        self.teacher_fusion = copy.deepcopy(self.fusion).requires_grad_(False).eval()
        self.teacher_fusion.output = nn.Identity()
        self.masking = masking or dict(spatial=.3,tube=.3,view=.15)
        self.future_weight = future_weight

    def train(self,mode=True):
        super().train(mode)
        self.teacher.eval()
        self.teacher_fusion.eval()
        return self

    def encode_context(self, context, masked=True):
        images = context['images']
        b,t,v,c,h,w = images.shape
        if t != 3 or v != 6:
            raise ValueError('Context requires exactly three six-camera frames')
        m = self.encoder.mae
        mask,dropped = make_masks(b,t,v,m.num_patches,images.device,**(self.masking if masked else dict(spatial=0,tube=0,view=0)))
        latent = self.encoder(images.reshape(-1,c,h,w),mask.reshape(-1,m.num_patches))
        reference = context['ego_to_global'][:,-1,0]
        fused,valid,camera_valid = self.fusion(latent[:,1:].reshape(b,t,v,m.num_patches,-1),context,reference,(h,w),m.grid_hw,dropped)
        temporal = self.temporal(fused,valid,context['timestamp'][:,:,0])
        return self.predictor(temporal), valid.any(1), latent, mask, camera_valid

    @torch.no_grad()
    def teacher_targets(self, frames, reference):
        images = frames['images']
        b,t,v,c,h,w = images.shape
        x = self.teacher(images.reshape(-1,c,h,w))[:,1:]
        return self.teacher_fusion(x.reshape(b,t,v,x.shape[1],x.shape[2]),frames,reference,(h,w),self.encoder.mae.grid_hw)[:2]

    def forward(self, context, future):
        if future['images'].shape[1:3] != (1,6) or not (future['timestamp'][:,0] > context['timestamp'][:,-1]).all():
            raise ValueError('Future must follow every context camera')
        pred,valid,latent,mask,camera_valid = self.encode_context(context)
        reference = context['ego_to_global'][:,-1,0]
        target,tvalid = self.teacher_targets(future,reference)
        valid = valid & tvalid[:,0]
        if not valid.any():
            raise ValueError('No shared valid geometry for future loss')
        loss_future = latent_loss(pred,target[:,0],valid)
        m = self.encoder.mae
        restore = torch.arange(m.num_patches,device=latent.device).expand(latent.shape[0],-1)
        reconstruction = m.forward_decoder(latent,restore)
        imgs = context['images'].flatten(0,2)
        loss_recon = m.forward_loss(imgs,reconstruction,mask.flatten(0,2))
        with torch.no_grad():
            last = {k:v[:,-1:] for k,v in context.items()}
            persistence,pvalid = self.teacher_targets(last,reference)
            common = valid & pvalid[:,0]
            baseline = latent_loss(persistence[:,0],target[:,0],common)
            matched = latent_loss(pred,target[:,0],common)
        return dict(loss=loss_recon+self.future_weight*loss_future, reconstruction=loss_recon,
                    future=loss_future, persistence=baseline, matched_future=matched,
                    valid_count=valid.sum(), persistence_count=common.sum(), prediction=pred,
                    camera_valid=camera_valid)
