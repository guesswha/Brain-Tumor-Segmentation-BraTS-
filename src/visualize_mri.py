import nibabel as nib
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

#use your own path
seg = nib.load(
    r"E:\Methodology\project 2\code\dataset\BraTS2021_Training_Data\BraTS2021_00000\BraTS2021_00000_seg.nii.gz"
)

data = np.asanyarray(seg.dataobj)

print("Shape:", data.shape)
print("Unique labels:", np.unique(data))

patient = Path(
    r"E:\Methodology\project 2\code\dataset\BraTS2021_Training_Data\BraTS2021_00000"
)

modalities = {
    "T1": "_t1.nii.gz",
    "T1Gd": "_t1ce.nii.gz",
    "T2": "_t2.nii.gz",
    "FLAIR": "_flair.nii.gz",
    "Segmentation": "_seg.nii.gz"
}

fig, axes = plt.subplots(1, 5, figsize=(18, 5))

for ax, (name, suffix) in zip(axes, modalities.items()):

    file = next(patient.glob(f"*{suffix}"))

    image = nib.load(str(file))
    volume = image.get_fdata()

    # Lấy lát cắt chính giữa
    middle = volume.shape[2] // 2

    ax.imshow(volume[:, :, middle].T, cmap="gray")
    ax.set_title(name)
    ax.axis("off")

plt.tight_layout()
plt.show()