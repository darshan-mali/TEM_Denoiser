import gc
import numpy as np
import torch
from skimage import io


def load_tiff(path):
    """Load a TIFF image as a 2D float32 numpy array.

    Handles both single-frame (H, W) and multi-frame (N, H, W) TIFFs.
    Multi-frame stacks are averaged across frames as the field of view is same for all frames.
    """
    img = io.imread(str(path)).astype(np.float32)
    if img.ndim == 3:
        img = img.mean(axis=0)  # (N, H, W) → (H, W)
    elif img.ndim > 3:
        raise ValueError(f"Unexpected TIFF shape {img.shape} in {path}")
    return img


def normalize(img, low=1.0, high=99.0):
    """Percentile-clip then scale to [0, 1]."""
    p_low = np.percentile(img, low)
    p_high = np.percentile(img, high)
    img = np.clip(img, p_low, p_high)
    mn, mx = img.min(), img.max()
    if mx - mn == 0:
        return np.zeros_like(img)
    return (img - mn) / (mx - mn)


def extract_patches(img, patch_size=128, stride=64):
    """Extract overlapping square patches from a 2D image."""
    h, w = img.shape
    patches = []
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            patches.append(img[y:y + patch_size, x:x + patch_size])
    return patches


def to_tensor(img):
    """2D numpy → (1, H, W) float32 tensor."""
    return torch.from_numpy(img).unsqueeze(0).float()


def to_numpy(tensor):
    """(1, H, W) tensor → 2D numpy array."""
    return tensor.squeeze(0).cpu().numpy()


def collect():
    """Run Python GC and release cached CUDA memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()