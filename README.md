## 🚀 Training

### 1. I2SB (Image-to-Image Schrödinger Bridge)
The training for I2SB was conducted in two phases: pretraining and additional training.

**Phase 1: Pretraining**
```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
        --dataset-dir ... \
        --src ... --trg ... --image-size ... \
        --name ... --n-gpu-per-node ... --log-dir ... \
        --batch-size ... --microbatch ... --cond-x1 --clip-denoise --num-itr ...
```

**Phase 2: Additional Training**
<br>Continued additional training starting from the pretrained checkpoints.
```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
        --dataset-dir ... \
        --src ... --trg ... --image-size ... \
        --name ... --ckpt ... --start-itr ... \
        --n-gpu-per-node ... --log-dir ... \
        --batch-size ... --microbatch ... --cond-x1 --clip-denoise --num-itr ...
```
### 2. Other Baseline Models
For the other comparative models (CUT, UNSB, and pix2pixHD), we utilized the default configurations provided in their respective official repositories without further modifications.

For detailed environment setups and baseline codes, please refer to the official links below:

[CUT](https://github.com/taesungp/contrastive-unpaired-translation)

[UNSB](https://github.com/cyclomon/UNSB)

[pix2pixHD](https://github.com/NVIDIA/pix2pixHD)

[I2SB](https://github.com/NVlabs/I2SB)
