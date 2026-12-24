
from pathlib import Path
import nibabel as nib
import numpy as np

#use your own path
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

reference_affine = None
reference_shape = None

for name, suffix in modalities.items():

    file = next(patient.glob(f"*{suffix}"))
    img = nib.load(str(file))

    print(f"\n{name}")
    print("Shape:", img.shape)
    print("Spacing:", img.header.get_zooms()[:3])
    print("Orientation:", nib.aff2axcodes(img.affine))

    if reference_affine is None:
        reference_affine = img.affine
        reference_shape = img.shape
    else:
        print(
            "Same shape:",
            img.shape == reference_shape
        )

        print(
            "Same affine:",
            np.allclose(img.affine, reference_affine)
        )
