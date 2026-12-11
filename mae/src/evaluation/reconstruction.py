import math
from pathlib import Path
from PIL import Image, ImageDraw
import torch


def save_reconstructions(path, model, images, pred, mask, count=4):
    masked, recon = model.reconstruction(images, pred, mask)
    n = min(count, images.shape[0]); size = images.shape[-1]
    tile = max(size, 180)  # keep column labels readable for small inputs
    canvas = Image.new('RGB', (3*tile, n*tile + 28), 'white')
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(('Original', 'Masked input', 'Composite prediction')):
        draw.text((j*tile + 2, 5), label, fill='black')
    for i in range(n):
        for j, image in enumerate((images[i], masked[i], recon[i])):
            array = (image.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype('uint8')
            frame = Image.fromarray(array)
            if tile != size:
                frame = frame.resize((tile,tile), Image.Resampling.NEAREST)
            canvas.paste(frame, (j*tile, 28 + i*tile))
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def masked_patch_pearson(pred, raw_patches, eps=1e-6):
    """Per-patch Pearson correlation [B,L] between prediction and raw RGB patch (all 768 values).

    Invariant to each patch's brightness offset and contrast scale, so it is comparable between
    raw-pixel and norm_pix_loss models (both predictions are an affine map of the patch away
    from the target). A constant (e.g. visible-mean) prediction scores 0; flat target patches ~0.
    It measures within-patch structure only, which is what norm_pix_loss optimizes.
    """
    p = pred - pred.mean(-1, keepdim=True)
    t = raw_patches - raw_patches.mean(-1, keepdim=True)
    return (p * t).mean(-1) / ((p.square().mean(-1) + eps) * (t.square().mean(-1) + eps)).sqrt()


@torch.no_grad()
def evaluate(model, loader, device, seed, viz_path=None, viz_count=4):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    count, loss_sum, pixel_sum, baseline_sum, pixel_count = 0, 0., 0., 0., 0
    visible_mean_sum, corr_sum = 0., 0.
    for i, images in enumerate(loader):
        images = images.to(device, non_blocking=True)
        loss, pred, mask = model(images, generator=generator)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite evaluation loss')
        target = model.targets(images)
        # Compare to constant zero prediction in target space, masked patches only.
        baseline_sum += (target.square().mean(-1) * mask).sum().item()
        if not model.norm_pix_loss:
            rgb = target.reshape(images.shape[0], model.num_patches, -1, 3)
            visible = (~mask)[..., None, None]
            mean_rgb = (rgb * visible).sum(dim=(1,2), keepdim=True) / ((~mask).sum(1)[:,None,None,None] * rgb.shape[2])
            visible_mean_sum += ((rgb - mean_rgb).square().mean(dim=(2,3)) * mask).sum().item()
        loss_sum += loss.item() * images.shape[0]
        count += images.shape[0]
        pixel_sum += ((pred.float() - target).square().mean(-1) * mask).sum().item()
        pixel_count += mask.sum().item()
        corr_sum += (masked_patch_pearson(pred.float(), model.patchify(images).float()) * mask).sum().item()
        if i == 0 and viz_path is not None:
            save_reconstructions(viz_path, model, images, pred, mask, viz_count)
    if count == 0:
        raise ValueError('Empty evaluation loader')
    mse = pixel_sum / pixel_count
    return {'loss': loss_sum / count, 'masked_target_mse': mse,
            'zero_target_baseline_mse': baseline_sum / pixel_count,
            'visible_mean_rgb_baseline_mse': None if model.norm_pix_loss else visible_mean_sum / pixel_count,
            'masked_rgb_psnr_db': (None if model.norm_pix_loss else -10 * math.log10(max(mse, 1e-12))),
            'masked_patch_pearson': corr_sum / pixel_count,
            'images': count}
