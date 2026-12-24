import numpy as np
import nibabel as nib
import torch

from torch.utils.data import Dataset
from pathlib import Path
from torch.utils.data import DataLoader

part_run = int(input("Which part of the dataset do you want the code to run on?\nEnter 1 for part_1, 2 for part_2, 3 for part_3, 4 for part_4, 5 for part_5\n"))
part = f"part_{part_run}"

#read patient list
def load_patient_ids(split_file):

    with open(split_file, "r") as f:
        patient_ids = [
            line.strip()
            for line in f
            if line.strip()
        ]

    return patient_ids

#load samples
def load_nifti(file_path):

    img = nib.load(str(file_path))

    volume = img.get_fdata(
        dtype=np.float32
    )

    return volume

PROJECT_ROOT = Path(__file__).resolve().parents[3]

train_ids = load_patient_ids(
    PROJECT_ROOT / "dataset_splitting" / "train" / part / "patient_ids.txt"
)

val_ids = load_patient_ids(
    PROJECT_ROOT / "dataset_splitting" / "validation" / part / "patient_ids.txt"
)

test_ids = load_patient_ids(
    PROJECT_ROOT / "dataset_splitting" / "test" / part / "patient_ids.txt"
)

#build dataset class
class BraTSDataset(Dataset):

    def __init__(
        self,
        patient_ids,
        processed_dir,
        raw_dir
    ):

        self.patient_ids = patient_ids
        self.processed_dir = Path(processed_dir)
        self.raw_dir = Path(raw_dir)

    def __len__(self):

        return len(self.patient_ids)

    def __getitem__(self, index):

        patient_id = self.patient_ids[index]

        patient_processed_dir = (
            self.processed_dir / patient_id
        )

        patient_raw_dir = (
            self.raw_dir / patient_id
        )

        # Load MRI modalities
        modalities = ["t1", "t1ce", "t2", "flair"]

        volumes = []

        for modality in modalities:

            file_path = (
                patient_processed_dir / f"{patient_id}_{modality}.nii.gz"
            )

            volume = load_nifti(file_path)

            volumes.append(volume)

        # Load segmentation mask
        mask_path = (
            patient_raw_dir
            / f"{patient_id}_seg.nii.gz"
        )

        mask = load_nifti(mask_path)

        return volumes, mask   


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_DIR = PROJECT_ROOT / "dataset"

PROCESSED_DIR = DATASET_DIR / "train"

RAW_DIR = DATASET_DIR / "train"

PART_PROCESSED_DIR = PROCESSED_DIR / part

train_dataset = BraTSDataset(
    patient_ids=train_ids,
    processed_dir=PART_PROCESSED_DIR,
    raw_dir=RAW_DIR
)
sample = train_dataset[0]
print(sample)

