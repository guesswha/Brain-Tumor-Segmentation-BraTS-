from pathlib import Path

#use your own path
DATA_DIR = Path(r"E:\Methodology\project 2\code\dataset\BraTS2021_Training_Data")

modalities = [
    "_t1.nii.gz",
    "_t1ce.nii.gz",
    "_t2.nii.gz",
    "_flair.nii.gz",
    "_seg.nii.gz"
]

patients = sorted(
    p for p in DATA_DIR.iterdir()
    if p.is_dir()
)

print("Total patients:", len(patients))

for patient in patients[:5]:
    print(f"\nPatient: {patient.name}")

    for modality in modalities:
        files = list(patient.glob(f"*{modality}"))

        if files:
            print(f"  {modality}: Found")
        else:
            print(f"  {modality}: Missing")