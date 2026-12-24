
from pathlib import Path
import nibabel as nib
import numpy as np
from collections import Counter

#use your own path
DATA_DIR = Path(
    r"E:\Methodology\project 2\code\dataset\BraTS2021_Training_Data"
)

suffixes = [
    "_t1.nii.gz",
    "_t1ce.nii.gz",
    "_t2.nii.gz",
    "_flair.nii.gz",
    "_seg.nii.gz"
]

patients = sorted(
    p for p in DATA_DIR.iterdir() if p.is_dir()
)

missing = []
shapes = Counter()
invalid_labels = []

for i, patient in enumerate(patients, start=1):

    files = {}

    for suffix in suffixes:
        matches = list(patient.glob(f"*{suffix}"))

        if not matches:
            missing.append((patient.name, suffix))
        else:
            files[suffix] = matches[0]

    if len(files) != 5:
        continue

    # Load segmentation only once
    seg = nib.load(str(files["_seg.nii.gz"]))

    shapes[seg.shape] += 1

    # Sample voxel labels
    data = np.asanyarray(seg.dataobj)

    labels = set(np.unique(data))

    if not labels.issubset({0, 1, 2, 4}):
        invalid_labels.append(patient.name)

    # Progress indicator
    if i % 50 == 0:
        print(f"Checked {i}/{len(patients)} patients")

print("\n===== DATASET REPORT =====")

print("Total patients:", len(patients))

print("\nSegmentation shapes:")
for shape, count in shapes.items():
    print(shape, ":", count)

print("\nMissing files:", len(missing))
print("Invalid labels:", len(invalid_labels))
