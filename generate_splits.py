"""Generate train/val/test split files for all materials."""

import random
from pathlib import Path

DATA_DIR  = Path("data")
MATERIALS = ["clTEM", "LCTEM", "Pt_Ceria", "dset1", "dset2", "dset3"]
SEED      = 42

random.seed(SEED)
all_files = []

for material in MATERIALS:
    folder    = DATA_DIR / material
    gt_folder = DATA_DIR / f"{material}_gt"

    if not folder.exists() or not gt_folder.exists():
        print(f"Skipping {material}: folder not found")
        continue

    gt_names = set(f.name for f in gt_folder.glob("*.tif"))
    matched  = sorted(f.name for f in folder.glob("*.tif") if f.name in gt_names)
    all_files += [f"{material}/{name}" for name in matched]
    print(f"{material}: {len(matched)} matched pairs")

print(f"\nTotal: {len(all_files)} images")

random.shuffle(all_files)
n = len(all_files)
n_train = int(n * 0.8)
n_val   = int(n * 0.1)

train = all_files[:n_train]
val   = all_files[n_train:n_train + n_val]
test  = all_files[n_train + n_val:]

print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")

splits_dir = DATA_DIR / "splits"
splits_dir.mkdir(exist_ok=True)

for name, split in [("train", train), ("val", val), ("test", test)]:
    path = splits_dir / f"{name}.txt"
    path.write_text("\n".join(split))
    print(f"Saved {path}")