import pytest
import torch
from src.models.mae import random_masking


def test_patchify_roundtrip_and_spatial_order(model):
    x = torch.arange(2*3*32*32).reshape(2,3,32,32)
    patches = model.patchify(x)
    assert patches.shape == (2,16,192)
    assert torch.equal(patches[0,1], x[0,:,0:8,8:16].permute(1,2,0).reshape(-1))
    assert torch.equal(patches[0,4], x[0,:,8:16,0:8].permute(1,2,0).reshape(-1))
    assert torch.equal(model.unpatchify(patches), x)


def test_random_masking_ratio_and_inverse_permutation():
    x = torch.arange(3*196*2).reshape(3,196,2)
    visible, mask, restore = random_masking(x, .75, torch.Generator().manual_seed(11))
    assert visible.shape == (3,49,2)
    assert mask.dtype == torch.bool
    assert torch.equal(mask.sum(1), torch.full((3,),147))
    assert not torch.equal(mask[0], mask[1])
    full = torch.cat([visible, torch.full((3,147,2),-1)],1).gather(1,restore[...,None].expand(-1,-1,2))
    assert torch.equal(full[~mask],x[~mask])
    assert (full[mask] == -1).all()
    with pytest.raises(ValueError):
        random_masking(x, 1.0)


def test_forward_and_visible_encoder(model):
    x = torch.rand(2,3,32,32)
    captured = []
    hook = model.encoder[0].register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0].shape))
    loss, pred, mask = model(x)
    hook.remove()
    assert captured == [torch.Size([2,5,48])]
    assert pred.shape == (2,16,192) and mask.shape == (2,16)
    assert torch.isfinite(loss) and loss > 0
    assert torch.isfinite(pred).all()


def test_masked_pixels_do_not_enter_encoder(model):
    model.eval()
    x = torch.rand(2,3,32,32)
    def enc(images):
        return model.forward_encoder(images, generator=torch.Generator().manual_seed(5))
    latent, mask, restore = enc(x)
    patches = model.patchify(x).clone()
    patches[mask] = 100.0 * torch.randn_like(patches[mask])
    latent2, mask2, restore2 = enc(model.unpatchify(patches))
    torch.testing.assert_close(latent,latent2,rtol=0,atol=0)
    assert torch.equal(mask,mask2) and torch.equal(restore,restore2)


def test_masked_loss_numeric_and_visible_gradient(model):
    x = torch.zeros(1,3,32,32)
    mask = torch.zeros(1,16,dtype=torch.bool); mask[:, :2] = True
    pred = torch.full((1,16,192),100.0)
    pred[:,0] = 2.; pred[:,1] = 4.; pred.requires_grad_()
    loss = model.forward_loss(x,pred,mask)
    assert loss.item() == pytest.approx((4+16)/2)
    loss.backward()
    assert (pred.grad[~mask] == 0).all()
    assert (pred.grad[mask] > 0).all()


def test_normalized_targets_and_reconstruction(model):
    model.norm_pix_loss = True
    x = torch.rand(2,3,32,32)
    target = model.targets(x)
    torch.testing.assert_close(target.mean(-1), torch.zeros(2,16), atol=1e-6,rtol=0)
    torch.testing.assert_close(target.var(-1),torch.ones(2,16),atol=3e-5,rtol=0)
    mask = torch.ones(2,16,dtype=torch.bool); mask[:,0] = False
    assert model.forward_loss(x,target,mask).item() == 0
    masked, recon = model.reconstruction(x,target,mask)
    torch.testing.assert_close(recon,x,atol=1e-6,rtol=0)
    assert (model.patchify(masked)[mask] == 0).all()
    assert torch.isfinite(model.targets(torch.ones_like(x))).all()


def test_backward_gradients(model):
    x = torch.rand(2,3,32,32)
    loss,_,_ = model(x); loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    for p in (model.patch_embed.weight, model.encoder[0].self_attn.in_proj_weight, model.mask_token, model.decoder_pred.weight):
        assert p.grad.abs().sum().item() > 0
