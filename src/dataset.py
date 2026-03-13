import gc
import random
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset
from src.utils import load_tiff, normalize, extract_patches

# Fraction of VRAM reserved for the dataset
_GPU_HEADROOM = 0.5


class TEMDataset(Dataset):
    """
    Dataset for paired noisy/clean TEM images.

    Split file format: one entry per line as material/filename.tif
    Clean counterparts are read from the corresponding material_gt/ folder.

    Patches are stored as float16 tensors (halves memory, negligible precision
    loss for data normalised to [0, 1]). If the full dataset fits in VRAM it
    is moved to GPU at load time, otherwise it stays on CPU. Either way,
    num_workers=0 is used in the DataLoader -- with data already in contiguous
    memory the bottleneck is GPU transfer, and spawning workers would just
    duplicate the dataset in RAM once per worker.
    """

    def __init__(self, split_file, data_dir, patch_size=128, stride=64, augment=False):
        self.patch_size = patch_size
        self.augment    = augment
        data_dir        = Path(data_dir)

        with open(split_file) as f:
            lines = [l.strip() for l in f if l.strip()]

        # Build list of (noisy, clean) path pairs, skip any that are missing
        pairs = []
        for rel in lines:
            material, filename = rel.split("/")
            noisy_path = data_dir / material / filename
            clean_path = data_dir / f"{material}_gt" / filename
            if noisy_path.exists() and clean_path.exists():
                pairs.append((noisy_path, clean_path))
            else:
                print(f"Warning: missing pair for {rel}, skipping.")

        # Count total patches with a dry run so we can preallocate contiguous
        # arrays upfront rather than appending to a list
        def count_patches(img_shape):
            h, w = img_shape
            nh = (h - patch_size) // stride + 1
            nw = (w - patch_size) // stride + 1
            return max(nh, 0) * max(nw, 0)

        total = 0
        for noisy_path, _ in pairs:
            img = load_tiff(noisy_path)
            total += count_patches(img.shape)
            del img

        gc.collect()

        # Preallocate float16 -- halves memory footprint vs float32
        noisy_arr = np.empty((total, 1, patch_size, patch_size), dtype=np.float16)
        clean_arr = np.empty((total, 1, patch_size, patch_size), dtype=np.float16)

        idx = 0
        for noisy_path, clean_path in pairs:
            noisy = normalize(load_tiff(noisy_path)).astype(np.float16)
            clean = normalize(load_tiff(clean_path)).astype(np.float16)

            noisy_patches = extract_patches(noisy, patch_size, stride)
            clean_patches = extract_patches(clean, patch_size, stride)

            for np_, cp_ in zip(noisy_patches, clean_patches):
                noisy_arr[idx, 0] = np_
                clean_arr[idx, 0] = cp_
                idx += 1

            del noisy, clean, noisy_patches, clean_patches
            gc.collect()

        # from_numpy shares memory with the underlying array -- no copy
        noisy_cpu = torch.from_numpy(noisy_arr)
        clean_cpu = torch.from_numpy(clean_arr)
        del noisy_arr, clean_arr
        gc.collect()

        # Move to GPU if there is enough headroom, otherwise stay on CPU
        self.on_gpu = False
        if torch.cuda.is_available():
            dataset_bytes = noisy_cpu.nbytes + clean_cpu.nbytes
            free_vram, _ = torch.cuda.mem_get_info()
            if dataset_bytes < free_vram * _GPU_HEADROOM:
                self.noisy = noisy_cpu.cuda()
                self.clean = clean_cpu.cuda()
                self.on_gpu = True
                del noisy_cpu, clean_cpu
                gc.collect()
                torch.cuda.empty_cache()
                print(f"Loaded {len(pairs)} image pairs → {total} patches "
                      f"[{dataset_bytes / 1024**3:.2f} GB on GPU]")
            else:
                self.noisy = noisy_cpu
                self.clean = clean_cpu
                del noisy_cpu, clean_cpu
                gc.collect()
                print(f"Loaded {len(pairs)} image pairs → {total} patches "
                      f"[{dataset_bytes / 1024**3:.2f} GB on CPU]")
        else:
            self.noisy = noisy_cpu
            self.clean = clean_cpu
            del noisy_cpu, clean_cpu
            gc.collect()
            print(f"Loaded {len(pairs)} image pairs → {total} patches [CPU]")

    def __len__(self):
        return len(self.noisy)

    def __getitem__(self, idx):
        # Cast to float32 here -- float16 is fine for storage but not for
        # gradient computation during training
        noisy = self.noisy[idx].float()
        clean = self.clean[idx].float()

        if self.augment:
            if random.random() > 0.5:
                noisy = noisy.flip(-1)
                clean = clean.flip(-1)
            if random.random() > 0.5:
                noisy = noisy.flip(-2)
                clean = clean.flip(-2)
            k = random.randint(0, 3)
            if k > 0:
                noisy = torch.rot90(noisy, k, [-2, -1])
                clean = torch.rot90(clean, k, [-2, -1])

        return noisy, clean