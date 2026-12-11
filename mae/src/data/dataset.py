from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from .manifest import read_manifest, resolve_image
from src.models.mae import as_hw


class CameraDataset(Dataset):
    """Each keyframe camera image is one independent training example."""
    def __init__(self, manifest, root, split, image_size, augment=False,
                 crop_scale=(0.2, 1.0), ratio_jitter=(3/4, 4/3), hflip=True):
        self.rows = [r for r in read_manifest(manifest) if r['split'] == split]
        if not self.rows:
            raise ValueError(f'Empty split: {split}')
        self.paths = [resolve_image(root, r['image_path']) for r in self.rows]
        missing = [str(p) for p in self.paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} missing images, first: {missing[0]}')
        self.image_size = as_hw(image_size)   # (H, W); int = square (legacy)
        self.augment = augment
        self.crop_scale, self.ratio_jitter, self.hflip = crop_scale, ratio_jitter, hflip

    def __len__(self):
        return len(self.paths)

    def crop_box(self, width, height):
        """Random-resized-crop box (left, top, right, bottom) for training augmentation.

        Area fraction ~ U(crop_scale); aspect ratio is log-uniform around the image's OWN
        aspect (e.g. 16:9), not around the output aspect. After resizing to (H, W), augmented
        crops are thus deformed exactly like the full validation images (none for 16:9-like
        outputs, 1.78x for legacy squares), keeping geometry statistics aligned.
        Uses the torch RNG, which DataLoader seeds per worker, so runs and resumes are reproducible.
        """
        area, base = width * height, width / height
        lo, hi = np.log(base * self.ratio_jitter[0]), np.log(base * self.ratio_jitter[1])
        for _ in range(10):
            target = area * float(torch.empty(1).uniform_(*self.crop_scale))
            ratio = float(np.exp(float(torch.empty(1).uniform_(lo, hi))))
            w, h = round((target * ratio) ** 0.5), round((target / ratio) ** 0.5)
            if 0 < w <= width and 0 < h <= height:
                left = int(torch.randint(0, width - w + 1, (1,)))
                top = int(torch.randint(0, height - h + 1, (1,)))
                return left, top, left + w, top + h
        return 0, 0, width, height  # fallback: full image

    def __getitem__(self, index):
        size = (self.image_size[1], self.image_size[0])   # PIL takes (W, H)
        with Image.open(self.paths[index]) as im:
            im = im.convert('RGB')
            if self.augment:
                im = im.resize(size, Image.Resampling.BICUBIC, box=self.crop_box(*im.size))
                if self.hflip and float(torch.rand(1)) < 0.5:
                    im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            else:
                im = im.resize(size, Image.Resampling.BICUBIC)
            a = np.array(im, dtype=np.float32) / 255.0
        return torch.from_numpy(a).permute(2, 0, 1).contiguous()

