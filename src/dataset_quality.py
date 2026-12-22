
from pathlib import Path
import nibabel as nib
import numpy as np
from collections import Counter

#use your own path
DATA_DIR = Path(
    r"E:\Methodology\project 2\code\dataset\BraTS2021_Training_Data"
)

patients = sorted(
    p for p in DATA_DIR.iterdir() if p.is_dir()
)

spacing_counts = Counter()
orientation_counts = Counter()
region_totals = Counter()

for i, patient in enumerate(patients, start=1):

    seg_path = next(patient.glob("*_seg.nii.gz"))
    seg_img = nib.load(str(seg_path))

    # 1. Voxel spacing
    spacing = tuple(
        round(float(x), 3)
        for x in seg_img.header.get_zooms()[:3]
    )
    spacing_counts[spacing] += 1

    # 2. Image orientation
    orientation = tuple(
        nib.aff2axcodes(seg_img.affine)
    )
    orientation_counts[orientation] += 1

    # 3. Segmentation regions
    seg = np.asanyarray(seg_img.dataobj)

    region_totals["WT"] += np.count_nonzero(seg > 0)
    region_totals["TC"] += np.count_nonzero(
        (seg == 1) | (seg == 4)
    )
    region_totals["ET"] += np.count_nonzero(seg == 4)

    if i % 100 == 0:
        print(f"Checked {i}/{len(patients)}")

print("\n===== VOXEL SPACING =====")
for spacing, count in spacing_counts.items():
    print(spacing, ":", count)

print("\n===== ORIENTATION =====")
for orientation, count in orientation_counts.items():
    print(orientation, ":", count)

print("\n===== TOTAL TUMOR VOXELS =====")
for region, count in region_totals.items():
    print(region, ":", count)
