# MAE pretraining on nuScenes

A minimal [MAE](https://arxiv.org/abs/2111.06377) (Masked Autoencoder) in plain PyTorch, pretrained on nuScenes camera images. The encoder is later used as the image backbone of Mini-BEVFormer (`../bevformer`). See the [top-level README](../README.md) for results.

## Model

- ViT encoder that sees only the visible patches; a lightweight decoder reconstructs the masked ones
- 75% random masking per image, loss on masked patches only (optional per-patch normalized target, `norm_pix_loss`)
- Fixed 2D sin-cos position encodings, so square (`224`) and rectangular (`[256, 448]`) inputs both work
- Code: `src/models/mae.py`

| Config | Encoder | Input | Use |
|---|---|---|---|
| `configs/mini.json` | 192-d × 6 layers | 224×224 | quick experiments on v1.0-mini |
| `configs/trainval.json` | 192-d × 6 layers | 224×224 | trainval baseline |
| `configs/trainval_vits_256x448.json` | ViT-S: 384-d × 12 layers | 256×448 | **backbone used for BEVFormer** |

## Usage

Run all commands from this `mae/` directory. Data is expected at `~/data/nuscenes` (change it with `--data-root`).

```bash
# 1. check the environment and build a verified image list
python -m scripts.check_env --require-gpu --data-root ~/data/nuscenes
python -m scripts.inspect_data --version v1.0-trainval --out runs/data_trainval

# 2. unit tests (CPU, no dataset needed) and a model smoke test
python -m pytest -q
python -m scripts.smoke_test --config configs/mini.json --device cuda

# 3. 4-image overfit check (required before a full training run)
python -m scripts.train --config configs/trainval_vits_256x448.json \
  --manifest runs/data_trainval/manifest.csv --out runs/overfit_vits \
  --overfit --limit 4 --epochs 500 --batch-size 4 --accum-steps 2 --lr 3e-4 --warmup-epochs 2 --workers 0

# 4. pretraining (resume with --resume runs/trainval_vits_mae/last.pt)
python -m scripts.train --config configs/trainval_vits_256x448.json \
  --manifest runs/data_trainval/manifest.csv --out runs/trainval_vits_mae \
  --overfit-run runs/overfit_vits --augment

# 5. reconstruction metrics and images on the val split
python -m scripts.evaluate --checkpoint runs/trainval_vits_mae/best.pt \
  --manifest runs/data_trainval/manifest.csv --out runs/trainval_vits_mae/evaluation
```

Other scripts:
- `scripts/convert_official_mae.py`: converts the official MAE ViT-B/16 weights to this code's format
- `scripts/render_mae_video.py`: the reconstruction animation in `../docs`
- `scripts/draw_architecture*.py`: the diagrams in `docs/`

## Exploratory: multi-view temporal SSL

`src/spatiotemporal/`, `scripts/temporal_manifest.py` and `scripts/train_temporal.py` hold an unfinished experiment: predicting the next frame's features in a shared ego-centric BEV grid from 3 past multi-camera frames. It runs end to end, but it does not yet beat a simple "copy the current frame" baseline, and it is **not** used in the main results.

## References

- K. He et al., *Masked Autoencoders Are Scalable Vision Learners*, CVPR 2022. https://github.com/facebookresearch/mae
- nuScenes devkit and official splits: https://github.com/nutonomy/nuscenes-devkit
