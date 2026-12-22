import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

#use your own path
patient = Path(
    r"E:\Methodology\project 2\code\dataset\BraTS2021_Training_Data\BraTS2021_00000"
)

# Load FLAIR and segmentation
flair_path = next(patient.glob("*_flair.nii.gz"))
seg_path = next(patient.glob("*_seg.nii.gz"))

flair = nib.load(str(flair_path)).get_fdata()
seg = nib.load(str(seg_path)).get_fdata()

# Select middle slice
z = seg.shape[2] // 2

image = flair[:, :, z].T
mask = seg[:, :, z].T

# Create tumor regions
WT = mask > 0
TC = (mask == 1) | (mask == 4)
ET = mask == 4

# Plot
fig, axes = plt.subplots(1, 4, figsize=(18, 5))

axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original FLAIR")

axes[1].imshow(image, cmap="gray")
axes[1].imshow(WT, cmap="Reds", alpha=0.5)
axes[1].set_title("Whole Tumor (WT)")

axes[2].imshow(image, cmap="gray")
axes[2].imshow(TC, cmap="Greens", alpha=0.5)
axes[2].set_title("Tumor Core (TC)")

axes[3].imshow(image, cmap="gray")
axes[3].imshow(ET, cmap="Blues", alpha=0.5)
axes[3].set_title("Enhancing Tumor (ET)")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
