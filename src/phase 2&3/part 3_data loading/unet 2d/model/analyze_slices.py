import sys
from collections import Counter
from pathlib import Path
from slice_dataset import BraTSSliceDataset

PROJECT_ROOT = Path(__file__).resolve().parents[5]

DATA_LOADING_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(DATA_LOADING_DIR))

from data_loading import create_dataloaders

PROCESSED_DIR = PROJECT_ROOT / "processed_dataset"
RAW_DIR = PROJECT_ROOT / "dataset"
SPLITS_DIR = PROJECT_ROOT / "dataset_splitting"

part_run = int(input("Select dataset part (1-5): "))
PART = f"part_{part_run}"

train_loader, validation_loader, test_loader = create_dataloaders(
    part=PART,
    processed_dir=PROCESSED_DIR,
    raw_dir=RAW_DIR,
    splits_dir=SPLITS_DIR,
    batch_size=1,
    num_workers=0
)

# CHECK PATH

assert DATA_LOADING_DIR.exists()

assert (DATA_LOADING_DIR / "data_loading.py").exists()

slice_dataset = BraTSSliceDataset(
    patient_dataset=train_loader.dataset,
    slice_axis=2,
    tumor_only=False,
    cache_size=1
)

# Count slices per patient
patient_counts = Counter()

positive_count = 0
negative_count = 0

for i in range(len(slice_dataset)):

    sample = slice_dataset[i]

    patient_id = sample["patient_id"]
    mask = sample["mask"]

    patient_counts[patient_id] += 1

    if mask.any():
        positive_count += 1
    else:
        negative_count += 1

print("Total slices:", len(slice_dataset))
print("Positive slices:", positive_count)
print("Negative slices:", negative_count)

print("Positive ratio:",
      positive_count / len(slice_dataset))

print("Negative ratio:",
      negative_count / len(slice_dataset))

print("Patients:", len(patient_counts))
