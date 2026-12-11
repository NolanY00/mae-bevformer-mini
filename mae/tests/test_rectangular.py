"""Non-square inputs ([H, W], e.g. 256x448 for the BEVFormer downstream) and legacy-square compatibility."""
import csv
import numpy as np
import torch
from PIL import Image
from src.models.mae import SmallMAE, sincos_2d, as_hw
from src.data.manifest import FIELDS
from src.data.dataset import CameraDataset
from src.spatiotemporal.model import GeometryFusion, MultiViewSSL
from tests.test_spatiotemporal import frames

RECT = dict(image_size=[16, 32], patch_size=8, encoder_embed_dim=48, encoder_depth=1,
            encoder_num_heads=3, decoder_embed_dim=32, decoder_depth=1, decoder_num_heads=4)


def legacy_sincos(grid, dim):
    """Verbatim copy of the pre-[H, W] implementation."""
    y, x = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing='ij')
    freq = 10000.0 ** (-torch.arange(dim // 4, dtype=torch.float32) / (dim // 4))
    def encode(a):
        phase = a.flatten().float()[:, None] * freq[None, :]
        return torch.cat([phase.sin(), phase.cos()], dim=-1)
    pos = torch.cat([encode(x), encode(y)], dim=-1)
    return torch.cat([torch.zeros(1, dim), pos], dim=0).unsqueeze(0)


def test_square_positions_identical_to_legacy():
    assert as_hw(224) == (224, 224) and as_hw([256, 448]) == (256, 448)
    assert torch.equal(sincos_2d(14, 14, 192), legacy_sincos(14, 192))
    m = SmallMAE(image_size=32, patch_size=8, encoder_embed_dim=48, encoder_num_heads=3,
                 decoder_embed_dim=32, decoder_num_heads=4)
    assert m.image_size == (32, 32) and m.grid_hw == (4, 4) and m.num_patches == 16


def test_rect_positions_row_major():
    pos = sincos_2d(2, 4, 8)[0, 1:]                     # 8 tokens: row-major over (2 rows, 4 cols)
    assert pos.shape == (8, 8)
    x_part, y_part = pos[:, :4], pos[:, 4:]
    torch.testing.assert_close(x_part[1], x_part[5])     # same column (x=1) on both rows
    torch.testing.assert_close(y_part[0], y_part[3])     # same row (y=0) across columns
    assert not torch.allclose(y_part[0], y_part[4])


def test_rect_patchify_roundtrip_forward_backward():
    m = SmallMAE(**RECT)
    assert m.grid_hw == (2, 4) and m.num_patches == 8
    x = torch.arange(2 * 3 * 16 * 32).reshape(2, 3, 16, 32)
    p = m.patchify(x)
    assert p.shape == (2, 8, 192)
    assert torch.equal(p[0, 1], x[0, :, 0:8, 8:16].permute(1, 2, 0).reshape(-1))
    assert torch.equal(p[0, 4], x[0, :, 8:16, 0:8].permute(1, 2, 0).reshape(-1))
    assert torch.equal(m.unpatchify(p), x)
    loss, pred, mask = m(torch.rand(2, 3, 16, 32))
    assert torch.isfinite(loss) and pred.shape == (2, 8, 192) and mask.sum(1).eq(6).all()
    loss.backward()
    assert m.patch_embed.weight.grad.abs().sum() > 0
    try:
        m(torch.rand(2, 3, 32, 16))
        raise AssertionError('transposed input must be rejected')
    except ValueError:
        pass


def test_dataset_rect_output(tmp_path):
    a = np.zeros((90, 160, 3), dtype=np.uint8); a[:, :80, 0] = 255
    for name in ('x.jpg', 'v.jpg'):
        Image.fromarray(a).save(tmp_path / name, quality=100)
    rows = [dict(scene_name='s', sample_token='t', camera_name='CAM_FRONT', timestamp=0, image_path='x.jpg', split='train'),
            dict(scene_name='v', sample_token='u', camera_name='CAM_FRONT', timestamp=0, image_path='v.jpg', split='val')]
    manifest = tmp_path / 'manifest.csv'
    with manifest.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    plain = CameraDataset(manifest, tmp_path, 'val', [16, 32])
    aug = CameraDataset(manifest, tmp_path, 'train', [16, 32], augment=True)
    assert plain[0].shape == (3, 16, 32) and aug[0].shape == (3, 16, 32)
    # no aug: left half red, right half black (H, W not swapped)
    assert plain[0][0, :, :12].mean() > 0.9 and plain[0][0, :, 20:].mean() < 0.1


def test_fusion_rect_pixel_centers():
    fusion = GeometryFusion(1, grid=1, extent=0)
    fusion.output = torch.nn.Identity()
    fusion.points.copy_(torch.tensor([[1., 0, 0, 1]]))
    f = frames(1)
    f['intrinsics'][..., 0, 2] = 31.5                     # 32 high x 64 wide image
    # u = 8*1/4 + 31.5 = 33.5 -> feature column (33.5-3.5)/8 = 3.75 ; v = 15.5 -> row 1.5
    features = torch.arange(8.).expand(4, 8).reshape(1, 1, 1, 32, 1).expand(1, 1, 6, 32, 1)
    y, valid, _ = fusion(features, f, f['ego_to_global'][:, 0, 0], (32, 64), (4, 8))
    torch.testing.assert_close(y, torch.tensor([[[[3.75]]]]))
    assert valid.all()


def test_multiview_ssl_rect():
    torch.manual_seed(0)
    cfg = dict(RECT, image_size=[32, 64])
    m = MultiViewSSL(cfg, grid=4, extent=4)
    def rect(t, offset=0):
        f = frames(t, offset)
        f['images'] = torch.rand(1, t, 6, 3, 32, 64)
        f['intrinsics'][..., 0, 2] = 31.5
        return f
    out = m(rect(3), rect(1, 3))
    assert torch.isfinite(out['loss']) and out['valid_count'] > 0
    out['loss'].backward()
