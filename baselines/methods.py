"""Classical denoising baselines."""

import gc
import numpy as np
from skimage.filters import gaussian
from sklearn.decomposition import PCA
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn


def compute_metrics(denoised, clean, noisy):
    """Return PSNR and SSIM for both the noisy input and denoised output."""
    return {
        "psnr_noisy":    float(psnr_fn(clean, noisy,    data_range=1.0)),
        "psnr_denoised": float(psnr_fn(clean, denoised, data_range=1.0)),
        "ssim_noisy":    float(ssim_fn(clean, noisy,    data_range=1.0)),
        "ssim_denoised": float(ssim_fn(clean, denoised, data_range=1.0)),
    }


# ── Gaussian ──────────────────────────────────────────────────────────────

def gaussian_denoise(img, sigma=1.0):
    return gaussian(img, sigma=sigma).astype(np.float32)


def best_gaussian(noisy, clean, sigmas=[0.5, 1.0, 1.5, 2.0]):
    """Run Gaussian denoising at each sigma and return the best result by PSNR."""
    best, best_m = None, None
    for s in sigmas:
        d = gaussian_denoise(noisy, s)
        m = compute_metrics(d, clean, noisy)
        if best is None or m["psnr_denoised"] > best_m["psnr_denoised"]:
            if best is not None:
                del best
            best, best_m = d, m
        else:
            del d
        gc.collect()
    return best, best_m


# ── PCA ───────────────────────────────────────────────────────────────────

def pca_denoise(img, patch_size=8, stride=4, n_components=20):
    h, w = img.shape
    patches, positions = [], []

    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            patches.append(img[y:y+patch_size, x:x+patch_size].flatten())
            positions.append((y, x))

    patches = np.array(patches)
    n_components = min(n_components, *patches.shape)

    pca = PCA(n_components=n_components)
    reconstructed = pca.inverse_transform(pca.fit_transform(patches))

    del patches, pca
    gc.collect()

    output = np.zeros((h, w), dtype=np.float64)
    count  = np.zeros((h, w), dtype=np.float64)
    for idx, (y, x) in enumerate(positions):
        patch = reconstructed[idx].reshape(patch_size, patch_size)
        output[y:y+patch_size, x:x+patch_size] += patch
        count[y:y+patch_size, x:x+patch_size] += 1

    del reconstructed
    gc.collect()

    result = (output / np.maximum(count, 1)).astype(np.float32)
    del output, count
    gc.collect()
    return result


def best_pca(noisy, clean, components_list=[10, 20, 40]):
    """Run PCA denoising at each component count and return the best result by PSNR."""
    best, best_m = None, None
    for n in components_list:
        d = pca_denoise(noisy, n_components=n)
        m = compute_metrics(d, clean, noisy)
        if best is None or m["psnr_denoised"] > best_m["psnr_denoised"]:
            if best is not None:
                del best
            best, best_m = d, m
        else:
            del d
        gc.collect()
    return best, best_m


# ── Radial Wiener ─────────────────────────────────────────────────────────

def radial_wiener(img, noise_power=0.01):
    h, w = img.shape
    fft = np.fft.fftshift(np.fft.fft2(img))
    power = np.abs(fft) ** 2

    cy, cx = h // 2, w // 2
    y_idx, x_idx = np.indices((h, w))
    radii = np.sqrt((x_idx - cx)**2 + (y_idx - cy)**2).astype(int)
    del y_idx, x_idx
    gc.collect()

    max_r = min(cx, cy)

    radial_power = np.zeros(max_r + 1)
    for r in range(max_r + 1):
        mask = radii == r
        if mask.sum() > 0:
            radial_power[r] = power[mask].mean()

    wiener = np.zeros((h, w), dtype=np.float64)
    for r in range(max_r + 1):
        mask = radii == r
        s = radial_power[r]
        wiener[mask] = s / (s + noise_power + 1e-10)

    del radii, radial_power
    gc.collect()

    result = np.fft.ifft2(np.fft.ifftshift(fft * wiener))
    del fft, wiener, power
    gc.collect()

    return np.clip(np.real(result), 0, 1).astype(np.float32)


def best_wiener(noisy, clean, noise_powers=[0.001, 0.01, 0.05]):
    """Run the radial Wiener filter at each noise power and return the best result by PSNR."""
    best, best_m = None, None
    for np_ in noise_powers:
        d = radial_wiener(noisy, np_)
        m = compute_metrics(d, clean, noisy)
        if best is None or m["psnr_denoised"] > best_m["psnr_denoised"]:
            if best is not None:
                del best
            best, best_m = d, m
        else:
            del d
        gc.collect()
    return best, best_m


# ── Radial Difference ─────────────────────────────────────────────────────

def radial_difference(img, strength=0.5):
    h, w = img.shape
    fft = np.fft.fftshift(np.fft.fft2(img))
    power = np.abs(fft) ** 2

    cy, cx = h // 2, w // 2
    y_idx, x_idx = np.indices((h, w))
    radii = np.sqrt((x_idx - cx)**2 + (y_idx - cy)**2).astype(int)
    del y_idx, x_idx
    gc.collect()

    max_r = min(cx, cy)

    radial_mean = np.zeros(max_r + 1)
    for r in range(max_r + 1):
        mask = radii == r
        if mask.sum() > 0:
            radial_mean[r] = power[mask].mean()

    filt = np.ones((h, w), dtype=np.float64)
    for r in range(max_r + 1):
        mask = radii == r
        ratio = power[mask] / (radial_mean[r] + 1e-10)
        filt[mask] = np.exp(-strength * np.abs(ratio - 1.0))

    del radii, radial_mean, power
    gc.collect()

    result = np.fft.ifft2(np.fft.ifftshift(fft * filt))
    del fft, filt
    gc.collect()

    return np.clip(np.real(result), 0, 1).astype(np.float32)


def best_radial_diff(noisy, clean, strengths=[0.1, 0.5, 1.0]):
    """Run the radial difference filter at each strength and return the best result by PSNR."""
    best, best_m = None, None
    for s in strengths:
        d = radial_difference(noisy, s)
        m = compute_metrics(d, clean, noisy)
        if best is None or m["psnr_denoised"] > best_m["psnr_denoised"]:
            if best is not None:
                del best
            best, best_m = d, m
        else:
            del d
        gc.collect()
    return best, best_m