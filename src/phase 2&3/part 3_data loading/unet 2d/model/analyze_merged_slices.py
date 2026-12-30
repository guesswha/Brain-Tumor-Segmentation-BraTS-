import torch
import sys
from pathlib import Path

# =====================================
# PROJECT PATHS
# =====================================

# Root directory: code/
PROJECT_ROOT = Path(__file__).resolve().parents[5]

# Data loading directory
DATA_LOADING_DIR = (
    PROJECT_ROOT
    / "src"
    / "phase 2"
    / "part 3_data loading"
)

# Add module search path
sys.path.insert(0, str(DATA_LOADING_DIR))

# IMPORT MODULES

assert DATA_LOADING_DIR.exists(), "Data loading directory not found!"

assert (
    DATA_LOADING_DIR / "data_loading.py"
).exists(), "data_loading.py not found!"

from data_loading import create_merged_dataloaders

from slice_dataset import BraTSSliceDataset

print("Modules imported successfully!")

PROJECT_ROOT = Path(__file__).resolve().parents[5]

PROCESSED_DIR = PROJECT_ROOT / "processed_dataset"
RAW_DIR = PROJECT_ROOT / "dataset"
SPLITS_DIR = PROJECT_ROOT / "dataset_splitting"

# Load all 5 parts
train_loader, validation_loader, test_loader = (
    create_merged_dataloaders(
        processed_dir=PROCESSED_DIR,
        raw_dir=RAW_DIR,
        splits_dir=SPLITS_DIR,
        batch_size=1,
        num_workers=0,
        num_parts=5
    )
)

# Convert merged patient datasets into 2D slices
train_slice_dataset = BraTSSliceDataset(
    patient_dataset=train_loader.dataset,
    slice_axis=2,
    tumor_only=False,
    cache_size=1
)

validation_slice_dataset = BraTSSliceDataset(
    patient_dataset=validation_loader.dataset,
    slice_axis=2,
    tumor_only=False,
    cache_size=1
)

test_slice_dataset = BraTSSliceDataset(
    patient_dataset=test_loader.dataset,
    slice_axis=2,
    tumor_only=False,
    cache_size=1
)

# print("\n===== MERGED SLICE SUMMARY =====")

# print("Train slices:", len(train_slice_dataset))
# print("Validation slices:", len(validation_slice_dataset))
# print("Test slices:", len(test_slice_dataset))

# print("\n===== DATASET READY =====")


# print("\n===== POSITIVE SLICE TEST =====")

found_positive = False

# Check slices from the first patient
for idx in range(min(155, len(train_slice_dataset))):

    sample = train_slice_dataset[idx]

    image = sample["image"]
    mask = sample["mask"]

    if mask.sum() > 0:

        print("Positive slice found!")
        print("Index:", idx)
        print("Image shape:", image.shape)
        print("Mask shape:", mask.shape)
        print("Mask labels:", torch.unique(mask))
        print("Tumor pixels:", mask.sum().item())

        found_positive = True
        break

if not found_positive:
    print("No positive slice found in the first patient.")
