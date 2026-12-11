"""Small image MAE: asymmetric encoder/decoder, visible-only encoder."""
import math
import torch
from torch import nn


def as_hw(size):
    """image_size: int (square, legacy) or [H, W] -> (H, W)."""
    if isinstance(size, int):
        return size, size
    if len(size) != 2:
        raise ValueError(f'image_size must be int or [H, W], got {size}')
    return int(size[0]), int(size[1])


def sincos_2d(grid_h, grid_w, dim):
    """Fixed 2D positions, raster order (row-major); prepend zero CLS position.
    Square grids give exactly the legacy table, so old checkpoints load unchanged."""
    if dim % 4:
        raise ValueError('Position dimension must be divisible by 4')
    y, x = torch.meshgrid(torch.arange(grid_h), torch.arange(grid_w), indexing='ij')
    freq = 10000.0 ** (-torch.arange(dim // 4, dtype=torch.float32) / (dim // 4))
    def encode(a):
        phase = a.flatten().float()[:, None] * freq[None, :]
        return torch.cat([phase.sin(), phase.cos()], dim=-1)
    pos = torch.cat([encode(x), encode(y)], dim=-1)
    return torch.cat([torch.zeros(1, dim), pos], dim=0).unsqueeze(0)


def random_masking(x, mask_ratio, generator=None):
    """[B,L,D] -> visible [B,K,D], original-order mask, inverse permutation."""
    b, l, d = x.shape
    if not 0 < mask_ratio < 1:
        raise ValueError('mask_ratio must be strictly between 0 and 1')
    k = int(l * (1 - mask_ratio))
    if not 0 < k < l:
        raise ValueError('Need at least one visible and one masked patch')
    noise = torch.rand(b, l, device=x.device, generator=generator)
    shuffled = noise.argsort(dim=1)
    restore = shuffled.argsort(dim=1)
    keep = shuffled[:, :k]
    visible = x.gather(1, keep.unsqueeze(-1).expand(-1, -1, d))
    mask = torch.ones(b, l, dtype=torch.bool, device=x.device)
    mask[:, :k] = False
    mask = mask.gather(1, restore)
    return visible, mask, restore


class SmallMAE(nn.Module):
    def __init__(self, image_size=224, patch_size=16, encoder_embed_dim=192,
                 encoder_depth=6, encoder_num_heads=3, decoder_embed_dim=128,
                 decoder_depth=2, decoder_num_heads=4, mask_ratio=0.75,
                 norm_pix_loss=False):
        super().__init__()
        h, w = as_hw(image_size)
        if min(h, w, patch_size) <= 0 or h % patch_size or w % patch_size:
            raise ValueError('Image height and width must be positive multiples of patch size')
        if encoder_depth < 1 or decoder_depth < 1:
            raise ValueError('Both depths must be positive')
        if not 0 < mask_ratio < 1:
            raise ValueError('Invalid mask ratio')
        self.image_size = (h, w)
        self.patch_size = patch_size
        self.grid_hw = (h // patch_size, w // patch_size)
        self.num_patches = self.grid_hw[0] * self.grid_hw[1]
        if not 0 < int(self.num_patches * (1 - mask_ratio)) < self.num_patches:
            raise ValueError('Masking must leave at least one visible and one masked patch')
        self.patch_dim = 3 * patch_size ** 2
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss
        self.patch_embed = nn.Conv2d(3, encoder_embed_dim, patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.empty(1, 1, encoder_embed_dim))
        self.register_buffer('encoder_pos', sincos_2d(*self.grid_hw, encoder_embed_dim))
        self.register_buffer('decoder_pos', sincos_2d(*self.grid_hw, decoder_embed_dim))
        def blocks(dim, heads, depth):
            return nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, 4 * dim,
                                  dropout=0.0, activation='gelu', batch_first=True,
                                  norm_first=True, layer_norm_eps=1e-6) for _ in range(depth)])
        self.encoder = blocks(encoder_embed_dim, encoder_num_heads, encoder_depth)
        self.encoder_norm = nn.LayerNorm(encoder_embed_dim, eps=1e-6)
        self.decoder_embed = nn.Linear(encoder_embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.empty(1, 1, decoder_embed_dim))
        self.decoder = blocks(decoder_embed_dim, decoder_num_heads, decoder_depth)
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim, eps=1e-6)
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.patch_dim)
        self.apply(self._init_module)
        for m in self.modules():
            if isinstance(m, nn.MultiheadAttention):
                nn.init.xavier_uniform_(m.in_proj_weight)
                if m.in_proj_bias is not None:
                    nn.init.zeros_(m.in_proj_bias)
        nn.init.xavier_uniform_(self.patch_embed.weight.flatten(1))
        nn.init.zeros_(self.patch_embed.bias)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)

    @staticmethod
    def _init_module(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def _validate_images(self, imgs):
        if imgs.ndim != 4 or imgs.shape[1:] != (3, *self.image_size):
            raise ValueError(f'Expected [B,3,{self.image_size[0]},{self.image_size[1]}], got {tuple(imgs.shape)}')

    def patchify(self, imgs):
        self._validate_images(imgs)
        b, _, _, _ = imgs.shape
        (gh, gw), p = self.grid_hw, self.patch_size
        return imgs.reshape(b, 3, gh, p, gw, p).permute(0, 2, 4, 3, 5, 1).reshape(b, gh*gw, p*p*3)

    def unpatchify(self, patches):
        if patches.ndim != 3 or patches.shape[1:] != (self.num_patches, self.patch_dim):
            raise ValueError(f'Invalid patch shape: {tuple(patches.shape)}')
        b = patches.shape[0]
        (gh, gw), p = self.grid_hw, self.patch_size
        return patches.reshape(b, gh, gw, p, p, 3).permute(0, 5, 1, 3, 2, 4).reshape(b, 3, gh*p, gw*p)

    def forward_encoder(self, imgs, mask_ratio=None, generator=None):
        self._validate_images(imgs)
        x = self.patch_embed(imgs).flatten(2).transpose(1, 2)
        x = x + self.encoder_pos[:, 1:].to(x.dtype)
        x, mask, restore = random_masking(x, self.mask_ratio if mask_ratio is None else mask_ratio, generator)
        cls = (self.cls_token + self.encoder_pos[:, :1]).to(x.dtype).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for block in self.encoder:
            x = block(x)
        return self.encoder_norm(x), mask, restore

    def forward_decoder(self, latent, restore):
        x = self.decoder_embed(latent)
        b, l = restore.shape
        n_masked = l - (x.shape[1] - 1)
        masks = self.mask_token.to(x.dtype).expand(b, n_masked, -1)
        shuffled = torch.cat([x[:, 1:], masks], dim=1)
        patches = shuffled.gather(1, restore.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        x = torch.cat([x[:, :1], patches], dim=1) + self.decoder_pos.to(x.dtype)
        for block in self.decoder:
            x = block(x)
        return self.decoder_pred(self.decoder_norm(x[:, 1:]))

    def targets(self, imgs):
        target = self.patchify(imgs).float()
        if self.norm_pix_loss:
            # Per-patch statistics across RGB pixels; sample variance as in original MAE.
            target = (target - target.mean(-1, keepdim=True)) / (target.var(-1, keepdim=True, unbiased=True) + 1e-6).sqrt()
        return target

    def forward_loss(self, imgs, pred, mask):
        target = self.targets(imgs)
        if pred.shape != target.shape or mask.shape != target.shape[:2]:
            raise ValueError('Prediction/mask shape mismatch')
        # Random masking guarantees >=1 masked patch per example; no divide by zero.
        # The clamp is defensive for externally supplied all-visible masks.
        errors = (pred.float() - target).square().mean(dim=-1)
        return (errors * mask).sum() / mask.sum().clamp_min(1)

    def forward(self, imgs, mask_ratio=None, generator=None):
        latent, mask, restore = self.forward_encoder(imgs, mask_ratio, generator)
        pred = self.forward_decoder(latent, restore)
        return self.forward_loss(imgs, pred, mask), pred, mask

    def reconstruction(self, imgs, pred, mask):
        """RGB masked input and composite prediction. Norm mode uses oracle GT patch stats."""
        target = self.patchify(imgs).float()
        pred = pred.float()
        if self.norm_pix_loss:
            pred = pred * (target.var(-1, keepdim=True, unbiased=True) + 1e-6).sqrt() + target.mean(-1, keepdim=True)
        masked = torch.where(mask[..., None], torch.zeros_like(target), target)
        composite = torch.where(mask[..., None], pred, target)
        return self.unpatchify(masked), self.unpatchify(composite)
