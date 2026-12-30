import matplotlib.pyplot as plt
from pathlib import Path
from data_loading import create_dataloaders

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SPLITS_DIR = PROJECT_ROOT / "dataset_splitting"

RAW_DIR = PROJECT_ROOT / "dataset"

PROCESSED_DIR = PROJECT_ROOT / "processed_dataset"

part_run = int(input("Which part of the dataset do you want the code to run on?\nEnter 1 for part_1, 2 for part_2, 3 for part_3, 4 for part_4, 5 for part_5\n"))
part = f"part_{part_run}"

train_loader, val_loader, test_loader = (
    create_dataloaders(
        part,
        processed_dir=PROCESSED_DIR,
        raw_dir=RAW_DIR,
        splits_dir=SPLITS_DIR,
        batch_size=10,
        num_workers=0
    )
)

# Get one batch
batch = next(iter(train_loader))

images = batch["image"]
masks = batch["mask"]
patient_ids = batch["patient_id"]

print("Patient IDs:", patient_ids)

print("Image shape:", images.shape)
print("Mask shape:", masks.shape)

print("Image dtype:", images.dtype)
print("Mask dtype:", masks.dtype)

print("Image min:", images.min().item())
print("Image max:", images.max().item())

print("Mask labels:", masks.unique())
