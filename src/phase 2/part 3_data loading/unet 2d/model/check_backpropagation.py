from torch.utils.data import DataLoader
from slice_dataset import BraTSSliceDataset
import sys
import torch
import torch.nn as nn
from pathlib import Path

from unet2d import UNet2D

# PROJECT ROOT

PROJECT_ROOT = Path(__file__).resolve().parents[5]

# DATA LOADING DIRECTORY

DATA_LOADING_DIR = Path(__file__).resolve().parents[2]

# CHECK PATH

assert PROJECT_ROOT.exists()

assert DATA_LOADING_DIR.exists()

assert (DATA_LOADING_DIR / "data_loading.py").exists()

# IMPORT DATALOADER

sys.path.insert(0, str(DATA_LOADING_DIR))

from data_loading import create_dataloaders

# DATASET PATHS

PROCESSED_DIR = PROJECT_ROOT / "processed_dataset"
RAW_DIR = PROJECT_ROOT / "dataset"
SPLITS_DIR = PROJECT_ROOT / "dataset_splitting"

# Select one dataset part
part_run = int(input("Which part of the dataset do you want the code to run on?\nEnter 1 for part_1, 2 for part_2, 3 for part_3, 4 for part_4, 5 for part_5\n"))
PART = f"part_{part_run}"

train_loader, validation_loader, test_loader = create_dataloaders(
    part=PART,
    processed_dir=PROCESSED_DIR,
    raw_dir=RAW_DIR,
    splits_dir=SPLITS_DIR,
    batch_size=1,
    num_workers=0
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# Get one real batch
batch = next(iter(train_loader))

images = batch["image"]
masks = batch["mask"]

print("Original images:", images.shape)
print("Original masks:", masks.shape)

# Find slices containing tumor
tumor_slices = torch.where(
    (masks[0] > 0).any(dim=(0, 1))
)[0]

if len(tumor_slices) > 0:
    slice_idx = tumor_slices[
        len(tumor_slices) // 2
    ].item()
else:
    slice_idx = masks.shape[-1] // 2

# Extract 2D slice
images_2d = images[..., slice_idx]
masks_2d = masks[..., slice_idx].unsqueeze(1)

# Binary mask
masks_2d = (masks_2d > 0).float()

print("Selected slice:", slice_idx)
print("2D images:", images_2d.shape)
print("2D masks:", masks_2d.shape)

images = images_2d.float().to(device)
masks = masks_2d.float().to(device)

# Initialize model
model = UNet2D().to(device)

# Loss function
criterion = nn.BCEWithLogitsLoss()

# Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)

# Forward
model.train()

optimizer.zero_grad()

logits = model(images)

assert logits.shape == masks.shape

# Calculate loss
loss = criterion(logits, masks)

# Backward
loss.backward()

# Update parameters
optimizer.step()

print("Output:", logits.shape)
print("Loss:", loss.item())

print("Backpropagation successful!")

# TEST SLICE DATASET

slice_dataset = BraTSSliceDataset(
    patient_dataset=train_loader.dataset,
    slice_axis=2,
    tumor_only=False,
    cache_size=1
)

slice_loader = DataLoader(
    slice_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0
)

# Get one batch
batch = next(iter(slice_loader))

images = batch["image"]
masks = batch["mask"]

print("\n===== SLICE DATASET TEST =====")

print("Images shape:", images.shape)
print("Masks shape:", masks.shape)

print("Image dtype:", images.dtype)
print("Mask dtype:", masks.dtype)

print("Mask labels:", torch.unique(masks))

print("Patient IDs:", batch["patient_id"])
print("Slice indices:", batch["slice_idx"])

# Assertions
assert images.ndim == 4
assert images.shape[1] == 4

assert masks.ndim == 4
assert masks.shape[1] == 1

assert images.shape[0] == masks.shape[0]
assert images.shape[2:] == masks.shape[2:]

assert set(torch.unique(masks).tolist()).issubset({0.0, 1.0})

print("\nSlice Dataset: SUCCESS")
