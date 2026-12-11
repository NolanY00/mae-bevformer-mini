# MAE Pretraining on nuScenes + Mini-BEVFormer

Self-supervised **MAE** pretraining of a ViT on nuScenes camera images, then using that ViT as the image backbone of **Mini-BEVFormer**, a from-scratch, pure-PyTorch re-implementation of BEVFormer (no mmcv / mmdet3d), for multi-camera 3D object detection.

> **Note:** This is a small-scale personal learning project in autonomous-driving perception, built out of personal interest. The goal was to understand these methods by implementing them, not to reach state-of-the-art accuracy. Models are small, training is short (12 epochs, one GPU), and the absolute numbers are well below the official full-scale BEVFormer (BEVFormer-Base: 0.517 NDS). The useful part is the **controlled comparison** between backbones.

![Surround-view detection](docs/demo_surround.gif)

## What I practiced

- **Self-supervised learning**: MAE (random masking, asymmetric encoder/decoder, masked-pixel loss), pretraining on unlabeled driving images, and transfer to a downstream task
- **Vision Transformers**: ViT encoders, position encodings at arbitrary resolution, loading and converting official pretrained weights
- **Multi-camera geometry**: intrinsics/extrinsics, 3D-to-image projection, ego-motion compensation across cameras and frames
- **BEV perception**: BEV queries, deformable spatial cross-attention, temporal self-attention with BEV alignment
- **3D object detection**: CenterPoint-style heatmap head, box encoding/decoding, official nuScenes evaluation (mAP / NDS)
- **Experiment practice**: ablations that change one factor at a time, sanity checks (overfit tests, oracle evaluation), learning-rate scans
- **PyTorch engineering**: mixed precision (bf16), gradient accumulation and checkpointing, resumable training, per-process GPU memory limits, visualization

## What this project does

1. **MAE pretraining (`mae/`)**: a minimal MAE (ViT encoder + lightweight decoder, masked-patch reconstruction, 75% masking), pretrained on the 168,780 camera images of the nuScenes *train* split at 256×448. No labels are used.
2. **Mini-BEVFormer (`bevformer/`)**: BEVFormer's core structure, re-written in plain PyTorch:
   - BEV queries + **Spatial Cross-Attention** (deformable sampling into the 6 camera views)
   - **Temporal Self-Attention** over the previous BEV, with ego-motion alignment
   - a CenterPoint-style heatmap head (10 classes + velocity), evaluated with the **official nuScenes mAP / NDS**
3. **Backbone comparison**: the same detector and 12-epoch recipe, with only the image backbone changed.

All experiments (MAE pretraining and detection) ran on a **single NVIDIA RTX A5000 (24 GB)**.

![MAE reconstruction](docs/demo_mae_recon.gif)

## Results

nuScenes **val** (6,019 samples), 12 epochs, 256×448 input, single GPU, batch size 4. Only the backbone differs between rows.

| Backbone | Pretraining | mAP | NDS |
|---|---|---|---|
| ResNet-50 | ImageNet, supervised (labels) | **0.224** | 0.311 |
| ViT-B/16 | official MAE (ImageNet-1k, self-supervised) | 0.218 | **0.341** |
| ViT-S/16 | **our MAE on nuScenes** (self-supervised) | 0.143 | 0.252 |
| ViT-S/16 | none (random init) | 0.080 | 0.177 |

Takeaways:
- **MAE pretraining matters a lot.** For the same ViT-S, our nuScenes MAE nearly doubles mAP over random init (0.080 → 0.143) and gains +0.075 NDS.
- **Self-supervised can match supervised.** The official MAE ViT-B gets the best NDS, ahead of the label-supervised ResNet-50, at almost the same mAP.
- **Remaining gap.** Our ViT-S is ~4× smaller than ViT-B (22M vs 86M parameters) and was pretrained for 50 epochs on one driving dataset, versus 1600 epochs on ImageNet. Model size and data diversity are the most likely causes of the gap.

![BEV comparison of the four backbones](docs/demo_compare.gif)

## Repository layout

```
mae/          MAE model, training and evaluation (run commands from mae/)
  src/          model (src/models/mae.py), data, training engine
  scripts/      inspect_data, train, evaluate, convert_official_mae, ...
  configs/      trainval_vits_256x448.json = the ViT-S used above
bevformer/    Mini-BEVFormer (run commands from bevformer/)
  mini_bevformer_st.py   model: TSA + SCA + detection head
  vit_backbone.py        loads an MAE checkpoint as the image backbone
  nuscenes_infos.py      builds the dataset info file (replaces mmdet3d's)
  train_bev_st.py        training
  eval_nuscenes.py       official nuScenes mAP / NDS
  viz/                   the animations above
docs/         GIFs used in this README
```

`mae/src/spatiotemporal/` contains an exploratory multi-view temporal SSL experiment. It is **not** used for the results above.

## Quick start

### 1. Environment

Python 3.9+, PyTorch ≥ 2.3 with CUDA. The experiments above used one 24 GB GPU.

```bash
git clone git@github.com:NolanY00/mae-bevformer-mini.git
cd mae-bevformer-mini
# install PyTorch for your CUDA version first: https://pytorch.org
pip install numpy Pillow nuscenes-devkit pyquaternion tqdm tensorboard opencv-python imageio pytest
```

### 2. Data

Download **nuScenes v1.0-trainval** (camera images + metadata) from https://www.nuscenes.org/ and place it at `~/data/nuscenes` (or pass `--data-root` / `--root` to each script):

```
~/data/nuscenes/
  v1.0-trainval/   samples/   sweeps/
```

### 3. MAE pretraining (optional: skip it to use the official MAE ViT-B)

```bash
cd mae
# build and verify the image list
python -m scripts.inspect_data --version v1.0-trainval --out runs/data_trainval
# a 4-image overfit sanity check is required before a full run
python -m scripts.train --config configs/trainval_vits_256x448.json \
  --manifest runs/data_trainval/manifest.csv --out runs/overfit_vits \
  --overfit --limit 4 --epochs 500 --batch-size 4 --accum-steps 2 --lr 3e-4 --warmup-epochs 2 --workers 0
# full pretraining (50 epochs)
python -m scripts.train --config configs/trainval_vits_256x448.json \
  --manifest runs/data_trainval/manifest.csv --out runs/trainval_vits_mae \
  --overfit-run runs/overfit_vits --augment
```

To use the **official MAE ViT-B** instead, download `mae_pretrain_vit_base.pth` from [facebookresearch/mae](https://github.com/facebookresearch/mae) into `mae/pretrained/`, then convert it:

```bash
python -m scripts.convert_official_mae   # -> pretrained/official_mae_vitb16_256x448.pt
```

### 4. 3D detection with Mini-BEVFormer

```bash
cd bevformer
# build the info file (once)
python nuscenes_infos.py --version v1.0-trainval --out data_nuscenes

COMMON="--dataset nuscenes --info data_nuscenes/nuscenes_infos_v1.0-trainval.pkl --epochs 12 --batch-size 4"

# pick one backbone:
python train_bev_st.py $COMMON --backbone r50 --out work_dir/r50                       # ImageNet ResNet-50
python train_bev_st.py $COMMON --backbone mae_vit \
  --backbone-ckpt ../mae/runs/trainval_vits_mae/best.pt --out work_dir/vits_mae       # our MAE ViT-S
python train_bev_st.py $COMMON --backbone mae_vit \
  --vit-config ../mae/configs/trainval_vits_256x448.json --out work_dir/vits_random    # random init
python train_bev_st.py $COMMON --backbone mae_vit \
  --backbone-ckpt ../mae/pretrained/official_mae_vitb16_256x448.pt --out work_dir/vitb_mae  # official MAE ViT-B

# evaluate (official nuScenes metrics)
python eval_nuscenes.py --ckpt work_dir/vits_mae/last.pth \
  --info data_nuscenes/nuscenes_infos_v1.0-trainval.pkl
```

Add `--vit-grad-ckpt` if ViT-B runs out of memory. It saves memory and gives identical results.

## License

- **Code**: [MIT](LICENSE).
- **nuScenes** data is licensed under [CC BY-NC-SA 4.0](https://www.nuscenes.org/terms-of-use). The GIFs in `docs/` are made from nuScenes images and are therefore also under **CC BY-NC-SA 4.0**. Models trained on nuScenes are for **non-commercial use only**.
- The **official MAE weights** are released under [CC BY-NC 4.0](https://github.com/facebookresearch/mae/blob/main/LICENSE). Checkpoints converted from them are non-commercial as well.

## Acknowledgements

This project re-implements or builds on ideas from the following works:

- **MAE**: K. He et al., *Masked Autoencoders Are Scalable Vision Learners*, CVPR 2022. [paper](https://arxiv.org/abs/2111.06377) · [code](https://github.com/facebookresearch/mae)
- **BEVFormer**: Z. Li et al., *BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers*, ECCV 2022. [paper](https://arxiv.org/abs/2203.17270) · [code](https://github.com/fundamentalvision/BEVFormer)
- **Deformable DETR**: X. Zhu et al., *Deformable DETR: Deformable Transformers for End-to-End Object Detection*, ICLR 2021. [paper](https://arxiv.org/abs/2010.04159)
- **CenterPoint**: T. Yin et al., *Center-based 3D Object Detection and Tracking*, CVPR 2021. [paper](https://arxiv.org/abs/2006.11275)
- **ViT**: A. Dosovitskiy et al., *An Image is Worth 16x16 Words*, ICLR 2021. [paper](https://arxiv.org/abs/2010.11929)
- **ResNet**: K. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016. [paper](https://arxiv.org/abs/1512.03385)
- **nuScenes**: H. Caesar et al., *nuScenes: A Multimodal Dataset for Autonomous Driving*, CVPR 2020. [paper](https://arxiv.org/abs/1903.11027) · [devkit](https://github.com/nutonomy/nuscenes-devkit)
