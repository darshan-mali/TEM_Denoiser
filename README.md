# CNN based denoiser for TEM images

**MATSCI 176 — Final Project, Group Q**  
Darshan M. Mali · Prasanna Sarkar — Stanford University, Winter 2026

CNN-based denoising of Transmission Electron Microscopy (TEM) images using a DnCNN-style residual network trained on six paired noisy/clean TEM datasets. The model achieves a mean PSNR of 19.17 dB and mean SSIM of 0.732 across all datasets, outperforming classical baselines (Gaussian, PCA, Wiener, Radial Difference) on every dataset.

---

## Dataset

Paired noisy/clean TEM images across 6 material types. Noisy images are single-frame acquisitions (16-bit); clean references are multi-frame averages (32-bit float).

```
data/
├── clTEM/       &  clTEM_gt/        # Simulated HRTEM nanoparticle sequences
├── LCTEM/       &  LCTEM_gt/        # Experimental liquid-cell TEM
├── Pt_Ceria/    &  Pt_Ceria_gt/
├── dset1/       &  dset1_gt/
├── dset2/       &  dset2_gt/
├── dset3/       &  dset3_gt/
└── splits/                          # train.txt / val.txt / test.txt (80/10/10)
```

Data sourced from:
- J. Kim et al., "Self-supervised machine learning framework for high-throughput electron microscopy," *Science Advances*, vol. 11, no. 14, 2025.
- P. A. Crozier et al., "Visualizing nanoparticle surface dynamics and instabilities enabled by deep denoising," *Science*, vol. 387, no. 6737, 2025.

---

## Project Structure

```
tem_denoiser/
├── src/
│   ├── utils.py          # TIFF loading, normalization, patch extraction
│   ├── dataset.py        # Paired patch dataset (pre-stacked tensors for fast GPU transfer)
│   └── model.py          # DenoiseCNN — DnCNN-style residual CNN (186,625 params)
├── baselines/
│   └── methods.py        # Gaussian, PCA, Radial Wiener, Radial Difference
├── notebooks/
│   ├── 1_explore_data    # EDA: image statistics, noise histograms, dataset overview
│   ├── 2_baselines       # Classical baseline comparison with PSNR/SSIM evaluation
│   ├── 3_train_cnn       # Training, loss curves, CNN vs baselines comparison
│   └── 4_inference       # Inference on new experimental images
├── generate_splits.py    # Generates train/val/test split files
├── config.yaml           # All hyperparameters in one place
├── requirements.txt
└── README.md
```

---

## Setup

**Requirements:** Python 3.10+, CUDA-capable GPU (tested on RTX 5090, 32 GB VRAM)

```bash
# Create and activate virtual environment
python -m venv temdenoiser
temdenoiser\Scripts\activate          # Windows
# source temdenoiser/bin/activate     # macOS/Linux

# Install PyTorch (RTX 5090 requires nightly build + CUDA 12.8)
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128

# Install remaining dependencies
pip install -r requirements.txt
```

For older GPUs, replace the PyTorch install with the standard release from [pytorch.org](https://pytorch.org).

---

## Usage

```bash
# 1. Place data folders under data/ (see Dataset section above)

# 2. Generate train/val/test splits
python generate_splits.py

# 3. Run notebooks in order
#    notebooks/1_explore_data.ipynb   — explore and visualize the data
#    notebooks/2_baselines.ipynb      — run and compare classical baselines
#    notebooks/3_train_cnn.ipynb      — train the CNN and evaluate vs baselines
#    notebooks/4_inference.ipynb      — denoise new experimental images
```

All hyperparameters (patch size, learning rate, loss weights, etc.) are controlled via `config.yaml`.

---

## Model

The model is a 7-layer DnCNN-style residual CNN (186,625 parameters) trained with a combined MSE + SSIM loss:

```
L = 0.75 * L_MSE + 0.25 * (1 - SSIM)
```

Rather than predicting the clean image directly, the network predicts the noise residual and subtracts it from the input. Training uses Adam with cosine annealing (lr: 1e-3 → 1e-6) over 50 epochs.

The model is trained on **bright-field (BF)** and **high-resolution TEM** images and works best on similar inputs. Performance on dark-field (DF) images may differ.

---

## Results

| Method         | Mean PSNR (dB) | Mean SSIM |
|----------------|---------------|-----------|
| Noisy          | 8.34          | 0.0870    |
| Gaussian       | 11.04         | 0.1546    |
| PCA            | 10.91         | 0.2017    |
| Wiener         | 8.98          | 0.0852    |
| Radial Diff    | 9.41          | 0.0554    |
| **CNN (ours)** | **19.17**     | **0.7319** |

Classical baselines are reported at their best hyperparameter per image (optimistic upper bound). See the paper for per-dataset results.

---

## Reference

The residual CNN architecture is based on:

> K. Zhang et al., "Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising," IEEE TIP, 2017.